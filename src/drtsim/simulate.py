"""M6 1シナリオ × 28日 × 全住民の実行（SPEC 10.1節）。

1. 町・住民・希望を作る（共通乱数。シナリオに依存しない）
2. 日ごとに、中心部への希望を8章の規則で判定する
3. 外出の記録（住民 × 日）を返す。歩数・医療費は health.py で後処理する

段階4では S0 を実装する。S1〜S3 は段階5で加える。
"""
from __future__ import annotations

import argparse
import time
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd

from . import fixed_route as FR
from .demand import Desires, build_desires
from .params import Params, load_params
from .population import SELF, Population, build_population
from .region import Region, build_region

SCENARIOS = ["S0", "S1", "S2", "S3"]
MODES = ["none", "car", "family", "bus", "drt", "bus+drt", "walk_local"]
MODE = {m: i for i, m in enumerate(MODES)}
REASONS = ["", "too_far", "no_return", "cannot_book", "no_drt", "no_return_drt", "no_feeder"]
REASON = {r: i for i, r in enumerate(REASONS)}
_BUS_REASON = {FR.OK: REASON[""], FR.TOO_FAR: REASON["too_far"], FR.NO_RETURN: REASON["no_return"]}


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


def simulate(ps: Params, scenario: str, seed: int, world: World | None = None) -> SimResult:
    if scenario not in SCENARIOS:
        raise ValueError(f"シナリオは {SCENARIOS} のどれかです")
    world = world or build_world(ps, seed)
    t0 = time.perf_counter()
    o, public = _private_and_local(world)
    if scenario == "S0":
        _apply_bus(o, public, bus_result(world))
        vehicles = pd.DataFrame()
    else:
        raise NotImplementedError("S1〜S3 は段階5で実装する")
    return SimResult(scenario, seed, o, vehicles, {"seconds": time.perf_counter() - t0})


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
    print(f"出力：{out}（{res.info['seconds']:.1f}秒）")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
