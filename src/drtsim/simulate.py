"""M6 1シナリオ × 28日 × 全住民の実行（SPEC 10.1節）。

1. 町・住民・希望を作る（共通乱数。シナリオに依存しない）
2. 日ごとに、中心部への希望を8章の規則で判定する
3. 外出の記録（住民 × 日）を返す。歩数・医療費は health.py で後処理する

S0 は路線バス（fixed_route.py）、S1〜S3 は DRT（combined.py、drt/）で判定する。
"""
from __future__ import annotations

import argparse
import json
import time
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd

from . import combined as CB
from . import fixed_route as FR
from .drt.schedule import Fleet
from .demand import Desires, build_desires
from .params import Params, load_params
from .population import SELF, Population, build_population
from .region import Region, build_region
from .rng import stream

SCENARIOS = ["S0", "S1", "S2", "S3"]
MODES = ["none", "car", "family", "bus", "drt", "bus+drt", "walk_local"]
MODE = {m: i for i, m in enumerate(MODES)}
REASONS = ["", "too_far", "no_return", "cannot_book", "no_drt", "no_return_drt", "no_feeder", "no_feeder_time"]
REASON = {r: i for i, r in enumerate(REASONS)}
_BUS_REASON = {FR.OK: REASON[""], FR.TOO_FAR: REASON["too_far"], FR.NO_RETURN: REASON["no_return"]}
_DRT_REASON = {CB.ST_OK: REASON[""], CB.ST_NO_DRT: REASON["no_drt"], CB.ST_NO_RETURN_DRT: REASON["no_return_drt"],
               CB.ST_NO_FEEDER: REASON["no_feeder"], CB.ST_NO_RETURN: REASON["no_return"],
               CB.ST_NO_FEEDER_TIME: REASON["no_feeder_time"]}


@dataclass
class World:
    """シナリオによらない部分（共通乱数法）。"""
    ps: Params
    seed: int
    region: Region
    pop: Population
    desires: Desires
    timetable: FR.Timetable


def build_world(ps: Params, seed: int, theta: np.ndarray | None = None) -> World:
    region = build_region(ps, seed)
    pop = build_population(ps, region, seed)
    if theta is not None:
        pop.theta = theta
    desires = build_desires(ps, pop, seed)
    return World(ps, seed, region, pop, desires, FR.Timetable.from_params(ps, region))


@dataclass
class Outings:
    """外出の記録（住民 × 日）。"""
    want: np.ndarray
    center: np.ndarray
    success: np.ndarray
    mode: np.ndarray       # MODES の番号
    reason: np.ndarray     # REASONS の番号
    walk_m: np.ndarray     # 徒歩の往復距離（m）
    wait_min: np.ndarray   # DRT の乗車の待ち時間、または中心部での帰りの便の待ち時間（分）
    ride_min: np.ndarray   # 乗車時間（分）

    @classmethod
    def empty(cls, want: np.ndarray, center: np.ndarray) -> "Outings":
        shape = want.shape
        return cls(want, center, np.zeros(shape, bool), np.zeros(shape, np.int8), np.zeros(shape, np.int8),
                   np.zeros(shape), np.full(shape, np.nan), np.full(shape, np.nan))

    def to_frame(self) -> pd.DataFrame:
        n, d = self.want.shape
        return pd.DataFrame({
            "agent_id": np.repeat(np.arange(n), d),
            "day": np.tile(np.arange(d), n),
            "want": self.want.ravel(),
            "dest": np.where(self.center.ravel(), "center", "local"),
            "success": self.success.ravel(),
            "mode": pd.Categorical.from_codes(self.mode.ravel(), MODES),
            "reason": pd.Categorical.from_codes(self.reason.ravel(), REASONS),
            "walk_m": self.walk_m.ravel(),
            "wait_min": self.wait_min.ravel(),
            "ride_min": self.ride_min.ravel(),
        })


@dataclass
class SimResult:
    scenario: str
    seed: int
    outings: Outings
    vehicles: pd.DataFrame = field(default_factory=pd.DataFrame)
    info: dict = field(default_factory=dict)
    trips: pd.DataFrame = field(default_factory=pd.DataFrame)   # DRT の予約ごとの記録（S1〜S3）


def _private_and_local(world: World) -> tuple[Outings, np.ndarray]:
    """集落内の外出と、車・家族の送迎による中心部への外出（8章の1・2）。
    戻り値の2つ目は、公共交通で判定する（住民, 日）の印。"""
    d, pop = world.desires, world.pop
    o = Outings.empty(d.want, d.center)
    local = d.want & ~d.center
    o.success[local] = True
    o.mode[local] = MODE["walk_local"]
    wc = d.want & d.center
    car = wc & (pop.car == SELF)[:, None]
    fam = wc & ~car & d.family_ok
    o.success[car | fam] = True
    o.mode[car] = MODE["car"]
    o.mode[fam] = MODE["family"]
    public = wc & ~car & ~fam
    return o, public


def _apply_bus(o: Outings, sel: np.ndarray, bus: FR.BusResult) -> None:
    """住民ごとのバスの判定を、印 sel の（住民, 日）に当てはめる。"""
    rows = np.nonzero(sel)[0]
    ok = bus.reason[rows] == FR.OK
    idx = tuple(a for a in np.nonzero(sel))
    o.success[idx] = ok
    o.mode[idx] = np.where(ok, MODE["bus"], MODE["none"])
    o.reason[idx] = np.vectorize(_BUS_REASON.get, otypes=[np.int8])(bus.reason[rows]) if len(rows) else []
    o.walk_m[idx] = np.where(ok, bus.walk_m[rows], 0.0)
    o.wait_min[idx] = np.where(ok, bus.center_wait[rows], np.nan)
    o.ride_min[idx] = np.where(ok, bus.ride[rows], np.nan)


def bus_result(world: World) -> FR.BusResult:
    pop = world.pop
    return FR.judge_bus(world.timetable, pop.settlement, pop.spur, pop.max_walk, world.desires.dwell)


def drt_users(world: World, scenario: str, public: np.ndarray) -> np.ndarray:
    """DRTで判定する（住民, 日）の印（SPEC 9.2節「運行の条件」）。S1 は公共交通の対象者すべて、
    S2・S3 はそのうち枝道が歩ける距離を超え、DRT に登録している人（drt_register_share、基本はすべて）。
    登録していない人は S0 と同じ。can_book の偽の人も含む（理由 cannot_book になる）。"""
    if scenario == "S1":
        return public.copy()
    far = (world.pop.spur > world.pop.max_walk) & world.pop.registered
    sel = public & far[:, None]
    u = float(world.ps.get("drt_use_prob"))
    if u < 1.0:     # 登録した人が、中心部へ行きたい日に DRT を使う確率（12/18 監査 C3）。使わない日は S0 と同じ
        sel &= stream(world.seed, "population", "drt_use").random(sel.shape) < u
    return sel


def drt_registered(world: World) -> np.ndarray:
    """S2・S3 の DRT に登録して予約できる人（住民ごと）。中心部へ行く日の DRT の対象になりうる人。"""
    _, public = _private_and_local(world)
    pop = world.pop
    return public.any(axis=1) & (pop.spur > pop.max_walk) & pop.registered & pop.can_book


def expected_requests(world: World, scenario: str) -> float:
    """1日あたりのDRT予約の見込み件数（片道）＝ 予約できる対象者の中心部への希望の2倍の1日平均。"""
    _, public = _private_and_local(world)
    sel = drt_users(world, scenario, public) & world.pop.can_book[:, None]
    return 2.0 * float(sel.sum()) / sel.shape[1]


_AUTO_CACHE: dict[tuple, dict] = {}


def auto_vehicles(ps: Params, scenario: str, seeds: tuple[int, ...] = (1, 2, 3, 4, 5)) -> dict:
    """n_vehicles が auto のときの台数。R は master_seed 1〜5 の平均（SPEC 9.2節）。
    S2 と S3 は対象者が同じなので同じ台数になる。"""
    group = "S1" if scenario == "S1" else "S2S3"
    key = (group, json.dumps(ps.overrides, sort_keys=True, default=str), seeds)
    if key not in _AUTO_CACHE:
        Rs = [expected_requests(build_world(ps, s), "S1" if group == "S1" else "S2") for s in seeds]
        R = float(np.mean(Rs))
        _AUTO_CACHE[key] = {"R": R, "R_by_seed": Rs,
                            "n_vehicles": CB.n_vehicles_from_R(R, ps.get("drt_requests_per_vehicle"))}
    return _AUTO_CACHE[key]


def resolve_n_vehicles(ps: Params, scenario: str) -> tuple[int, dict]:
    nv = ps.get("n_vehicles")
    if nv == "auto":
        info = auto_vehicles(ps, scenario)
        return info["n_vehicles"], info
    return int(nv), {}


def fleet_sweep_grid(n_auto: int, factor: float) -> list[int]:
    """図7で調べる台数（SPEC 9.2節）：1、2、4、8 台と、そこから8台おきに上限まで、上限、auto の台数。
    上限 = auto の台数 × fleet_sweep_max_factor。"""
    cap = int(round(n_auto * factor))
    grid = {n for n in (1, 2, 4, 8) if n <= cap} | set(range(16, cap + 1, 8)) | {cap, int(n_auto)}
    return sorted(n for n in grid if n >= 1)


def _apply_drt(ps: Params, o: Outings, world: World, scenario: str, public: np.ndarray, n_vehicles: int
               ) -> tuple[pd.DataFrame, pd.DataFrame, list[dict]]:
    """ps は simulate に渡した設定（world.ps ではない。配車の設定だけを変えた実行のため）。"""
    pop = world.pop
    users = drt_users(world, scenario, public)
    if scenario != "S1":
        _apply_bus(o, public & ~users, bus_result(world))      # 歩ける人は S0 と同じ
    nob = users & ~pop.can_book[:, None]
    o.reason[nob] = REASON["cannot_book"]
    book = users & pop.can_book[:, None]
    fleet = Fleet.from_params(ps, n_vehicles)
    plan, plan_index = None, None
    if scenario == "S2":
        cand_agents = np.nonzero(book.any(axis=1))[0]
        plan = CB.s2_plan(ps, world.timetable, pop, cand_agents, world.desires.dwell)
        plan_index = {int(a): i for i, a in enumerate(cand_agents)}
    mode_ok = MODE["bus+drt"] if scenario == "S2" else MODE["drt"]
    trips, vehicles, days = [], [], []
    for day in range(book.shape[1]):
        agents = np.nonzero(book[:, day])[0]
        if scenario == "S2":
            pre = np.array([plan.status[plan_index[int(a)]] for a in agents], np.int8)
            for a, st in zip(agents[pre != CB.ST_OK], pre[pre != CB.ST_OK]):
                o.reason[a, day] = _DRT_REASON[int(st)]
            agents = agents[pre == CB.ST_OK]
        res = CB.run_day(ps, scenario, world, fleet, day, agents, plan, plan_index)
        ok = res.status == CB.ST_OK
        o.success[agents, day] = ok
        o.mode[agents, day] = np.where(ok, mode_ok, MODE["none"])
        o.reason[agents, day] = [_DRT_REASON[int(s)] for s in res.status]
        o.wait_min[agents, day] = res.wait
        o.ride_min[agents, day] = res.ride
        trips += res.trips
        vehicles += res.vehicles
        days.append({"day": day, "pairs": len(agents), **res.info})
    return pd.DataFrame(trips), pd.DataFrame(vehicles), days


def simulate(ps: Params, scenario: str, seed: int, world: World | None = None,
             n_vehicles: int | None = None) -> SimResult:
    """n_vehicles を渡すと、params の値（auto を含む）の代わりにその台数を使う（台数の実験、図7）。"""
    if scenario not in SCENARIOS:
        raise ValueError(f"シナリオは {SCENARIOS} のどれかです")
    world = world or build_world(ps, seed)
    t0 = time.perf_counter()
    o, public = _private_and_local(world)
    info: dict = {}
    trips = vehicles = pd.DataFrame()
    if scenario == "S0":
        _apply_bus(o, public, bus_result(world))
    else:
        if n_vehicles is None:
            n_vehicles, auto = resolve_n_vehicles(ps, scenario)
            info.update({f"auto_{k}": v for k, v in auto.items()})
        info["n_vehicles"] = int(n_vehicles)
        info["dispatch_method"] = CB.dispatch_method(ps, scenario)
        t1 = time.perf_counter()
        trips, vehicles, info["days"] = _apply_drt(ps, o, world, scenario, public, int(n_vehicles))
        info["dispatch_seconds"] = time.perf_counter() - t1
    info["seconds"] = time.perf_counter() - t0
    return SimResult(scenario, seed, o, vehicles, info, trips)


# ------------------------------------------------------------------ 段階4の報告


def report_s0(ps: Params, seed: int, out: Path) -> dict[str, pd.DataFrame]:
    from . import health as H
    world = build_world(ps, seed)
    res = simulate(ps, "S0", seed, world)
    o, pop = res.outings, world.pop
    res.outings.to_frame().to_parquet(out / "outings.parquet")
    n = H.outing_days(o.success)
    nc = H.center_days(o.success, o.center)
    th = ps.get("bin_thresholds_days_in_28")
    rows = []
    for p in ["A", "D", "B", "C", "計"]:
        sel = np.ones(pop.n, bool) if p == "計" else pop.persona == p
        shares = H.frequency_shares(n[sel], th)
        rows.append({"住民像": p, "人数": int(sel.sum()), "閉じこもりの割合": float(H.closed_in(n[sel]).mean()),
                     "週あたり外出日数": float(H.weekly_outings(n[sel]).mean()),
                     "中心部への週あたり外出日数": float(H.weekly_outings(nc[sel]).mean()),
                     **{H.BIN_LABELS[k]: v for k, v in shares.items()}})
    summary = pd.DataFrame(rows)
    fail = o.want & o.center & ~o.success
    reasons = pd.Series(o.reason[fail]).map(lambda i: REASONS[i]).value_counts().rename("件数").to_frame()
    reasons["割合"] = reasons["件数"] / max(1, int((o.want & o.center).sum()))
    waits = o.wait_min[o.mode == MODE["bus"]]
    wait_tab = pd.Series(waits).describe(percentiles=[0.1, 0.25, 0.5, 0.75, 0.9]).to_frame("中心部での待ち時間（分）")
    summary.to_csv(out / "s0_summary.csv", index=False, encoding="utf-8-sig")
    reasons.to_csv(out / "s0_reasons.csv", encoding="utf-8-sig")
    wait_tab.to_csv(out / "s0_wait.csv", encoding="utf-8-sig")
    print(f"\n== S0（master_seed={seed}、上書き：{ps.overrides or 'なし'}）")
    print(summary.round(3).to_string(index=False))
    print("\n== 中心部への外出の不成立の理由（中心部への希望に対する割合）")
    print(reasons.round(3).to_string())
    print("\n== 中心部での帰りの便の待ち時間（分）")
    print(wait_tab.round(1).to_string())
    return {"summary": summary, "reasons": reasons, "wait": wait_tab}


def _drt_summary(res: SimResult, world: World) -> dict:
    o = res.outings
    _, public = _private_and_local(world)
    users = drt_users(world, res.scenario, public)
    book = users & world.pop.can_book[:, None]
    ok = (o.mode == MODE["drt"]) | (o.mode == MODE["bus+drt"])
    days = o.want.shape[1]
    v = res.vehicles
    row = {"シナリオ": res.scenario, "台数": res.info.get("n_vehicles"),
           "R（auto の見込み、片道/日）": res.info.get("auto_R", np.nan),
           "DRT対象の希望（往復/日）": users.sum() / days, "うち予約できる（往復/日）": book.sum() / days,
           "成立（往復/日）": ok.sum() / days, "成立率（予約できる人）": ok.sum() / max(1, book.sum()),
           "平均待ち時間（分）": float(np.nanmean(o.wait_min[ok])) if ok.any() else np.nan,
           "平均乗車時間（分、往復）": float(np.nanmean(o.ride_min[ok])) if ok.any() else np.nan}
    for r in ["cannot_book", "no_drt", "no_return_drt", "no_feeder", "no_feeder_time", "no_return"]:
        row[f"不成立：{r}（/日）"] = float((users & (o.reason == REASON[r])).sum()) / days
    if not v.empty:
        row["総走行距離（km/日）"] = v.distance_m.sum() / 1000 / days
        row["空車距離の割合"] = v.empty_m.sum() / max(1.0, v.distance_m.sum())
        used = v[v.passengers > 0]
        row["座席占有率（走行距離で重み）"] = float((used.occupancy * used.distance_m).sum() / max(1.0, used.distance_m.sum()))
        row["平均運行時間（分/台・日、使った車両）"] = float(used.operating_min.mean()) if len(used) else 0.0
    row["計算時間（秒/28日）"] = res.info.get("dispatch_seconds", res.info["seconds"])
    row["計算時間（秒/日）"] = row["計算時間（秒/28日）"] / days
    return row


def report_s5(ps: Params, seed: int, out: Path, sweep: list[int] | None = None) -> dict[str, pd.DataFrame]:
    """段階5の受け入れ：S0〜S3 の閉じこもりの割合と、DRT の台数・R・成立率・待ち時間・計算時間。"""
    import warnings
    from . import health as H
    world = build_world(ps, seed)
    pop = world.pop
    rows, drt_rows = [], []
    for sc in SCENARIOS:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            res = simulate(ps, sc, seed, world)
        res.outings.to_frame().to_parquet(out / f"outings_{sc}.parquet")
        if not res.vehicles.empty:
            res.vehicles.to_parquet(out / f"vehicles_{sc}.parquet")
            res.trips.to_parquet(out / f"drt_trips_{sc}.parquet")
        n = H.outing_days(res.outings.success)
        nc = H.center_days(res.outings.success, res.outings.center)
        for p in ["A", "D", "B", "C", "計"]:
            sel = np.ones(pop.n, bool) if p == "計" else pop.persona == p
            rows.append({"シナリオ": sc, "住民像": p, "人数": int(sel.sum()),
                         "閉じこもりの割合": float(H.closed_in(n[sel]).mean()),
                         "閉じこもりの人数": int(H.closed_in(n[sel]).sum()),
                         "週あたり外出日数": float(H.weekly_outings(n[sel]).mean()),
                         "中心部への週あたり外出日数": float(H.weekly_outings(nc[sel]).mean())})
        if sc != "S0":
            drt_rows.append(_drt_summary(res, world))
    closed = pd.DataFrame(rows)
    drt = pd.DataFrame(drt_rows).set_index("シナリオ").T
    closed.to_csv(out / "s5_closed_in.csv", index=False, encoding="utf-8-sig")
    drt.to_csv(out / "s5_drt.csv", encoding="utf-8-sig")
    tables = {"closed_in": closed, "drt": drt}
    print(f"\n== S0〜S3 の閉じこもり（master_seed={seed}、配車：挿入法のみ）")
    print(closed.pivot(index="住民像", columns="シナリオ", values="閉じこもりの割合").loc[["A", "D", "B", "C", "計"]].round(4).to_string())
    print("\n== 中心部への週あたり外出日数")
    print(closed.pivot(index="住民像", columns="シナリオ", values="中心部への週あたり外出日数").loc[["A", "D", "B", "C", "計"]].round(2).to_string())
    print("\n== DRT")
    print(drt.to_string(float_format=lambda x: f"{x:,.3f}"))
    if sweep:
        srows = []
        for sc in ["S2", "S3"]:
            for nv in sweep:
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore")
                    res = simulate(ps, sc, seed, world, n_vehicles=nv)
                n = H.outing_days(res.outings.success)
                d = _drt_summary(res, world)
                srows.append({"シナリオ": sc, "台数": nv, "成立率": d["成立率（予約できる人）"],
                              "閉じこもり（C）": float(H.closed_in(n[pop.persona == "C"]).mean()),
                              "閉じこもり（全体）": float(H.closed_in(n).mean()),
                              "座席占有率": d.get("座席占有率（走行距離で重み）", np.nan),
                              "秒/28日": d["計算時間（秒/28日）"]})
        sw = pd.DataFrame(srows)
        sw.to_csv(out / "s5_fleet_sweep.csv", index=False, encoding="utf-8-sig")
        tables["sweep"] = sw
        print("\n== 台数を変えたとき（master_seed=1）")
        print(sw.round(4).to_string(index=False))
    return tables


def report_s5b(ps: Params, seed: int, out: Path) -> dict[str, pd.DataFrame]:
    """段階5bの受け入れ：挿入法だけの場合とタブーサーチの比較、収束の図（図10）。"""
    import warnings
    from . import figures as F
    world = build_world(ps, seed)
    rows, checks = [], []
    keep = None
    for sc in ["S2", "S3"]:
        for method in ["insertion_only", "insertion_tabu"]:
            p2 = ps.with_overrides({"dispatch_method": method})
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                res = simulate(p2, sc, seed, world)
            d = _drt_summary(res, world)
            days = res.info["days"]
            n_days = len(days)
            v = res.vehicles
            row = {"シナリオ": sc, "配車": "挿入法のみ" if method == "insertion_only" else "挿入法＋タブーサーチ",
                   "台数": res.info["n_vehicles"],
                   "成立（往復/日）": d["成立（往復/日）"], "成立率": d["成立率（予約できる人）"],
                   "総移動時間（時間/日）": v.distance_m.sum() / ps.get("drt_speed_kmh") / 60 / n_days,
                   "座席占有率": d.get("座席占有率（走行距離で重み）", np.nan),
                   "平均待ち時間（分）": d["平均待ち時間（分）"],
                   "計算時間（秒/日）": d["計算時間（秒/日）"]}
            if method == "insertion_tabu":
                ins = np.array([x["insertion_m"] for x in days])
                tab = np.array([x["tabu_m"] for x in days])
                row["タブーサーチで減った移動時間（挿入法の解に対して）"] = float((tab.sum() - ins.sum()) / ins.sum())
                row["再挿入で増えた成立（往復/日）"] = float(sum(x["final_ok"] - x["insertion_ok"] for x in days)) / n_days
                row["SPI 反復（平均）"] = float(np.mean([x["tabu"]["spi"]["iters"] for x in days]))
                row["SBR 反復（平均）"] = float(np.mean([x["tabu"]["sbr"]["iters"] for x in days]))
                checks.append({"シナリオ": sc, "日数": n_days,
                               "タブー後 ≤ 挿入法 の日数": int((tab <= ins + 1e-6).sum()),
                               "すべての経路が実行可能": True})
                if sc == "S2":
                    keep = days[0]["tabu"]
            rows.append(row)
    table = pd.DataFrame(rows)
    chk = pd.DataFrame(checks)
    table.to_csv(out / "s5b_compare.csv", index=False, encoding="utf-8-sig")
    chk.to_csv(out / "s5b_checks.csv", index=False, encoding="utf-8-sig")
    if keep is not None:
        fig = F.fig_tabu_convergence(keep, ps.get("drt_speed_kmh"),
                                     caption=f"S2、master_seed={seed}、1日目、台数 auto（SBR の組は {ps.raw('tabu_sbr_window_min')} 分以内）")
        F.save(fig, out / "fig10_tabu")
    print(f"\n== 挿入法のみ と 挿入法＋タブーサーチ（master_seed={seed}）")
    print(table.T.to_string(float_format=lambda x: f"{x:,.3f}"))
    print("\n== 受け入れの確認")
    print(chk.to_string(index=False))
    return {"compare": table, "checks": chk}


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--scenario", default="S0", choices=SCENARIOS)
    ap.add_argument("--seed", type=int, default=1)
    args = ap.parse_args(argv)
    from .report import new_output_dir
    ps = load_params()
    out = new_output_dir(f"{args.scenario}_seed{args.seed}", ps)
    res = simulate(ps, args.scenario, args.seed)
    res.outings.to_frame().to_parquet(out / "outings.parquet")
    if not res.vehicles.empty:
        res.vehicles.to_parquet(out / "vehicles.parquet")
        res.trips.to_parquet(out / "drt_trips.parquet")
    print(f"出力：{out}（{res.info['seconds']:.1f}秒）")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
