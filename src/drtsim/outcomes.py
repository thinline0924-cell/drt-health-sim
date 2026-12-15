"""シナリオ間の差（SPEC 11.2節）、住民像の代表者（6.3節）、表1。

simulate.py の外出の記録と health.py の式を組み合わせて、結果の表を作る。
段階6の報告と、段階7の実験（experiment.py）の両方から使う。
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from . import health as H
from .params import Params
from .population import AGE_LABELS, CAR_KEYS, NONE, FAMILY, persona_table

SCENARIOS = ["S0", "S1", "S2", "S3"]
PERSONA_ORDER = ["A", "D", "B", "C"]
STAGES = ["前期（65〜74歳）", "後期（75歳以上）"]

# 代表者の4週間（図9）の日ごとの区分
DAY_NONE, DAY_LOCAL, DAY_CENTER, DAY_FAILED = 0, 1, 2, 3


@dataclass
class Metrics:
    """住民ごとの指標（シナリオごと）。"""
    n_out: dict[str, np.ndarray]      # 外出日数（28日）
    n_center: dict[str, np.ndarray]   # 中心部への外出日数（28日）
    steps: dict[str, np.ndarray]      # 1日あたり平均歩数
    w_bar: float                      # S0 のバスの日の徒歩の歩数の平均


def metrics(ps: Params, world, results: dict) -> Metrics:
    """results はシナリオ名 → SimResult。S0 は必ず含める（差の基準と W̄ のため）。"""
    from .simulate import MODE, MODES
    pop = world.pop
    o0 = results["S0"].outings
    w_bar = H.mean_bus_walk_steps(o0.success, o0.mode, o0.walk_m, pop.walk_speed,
                                  float(ps.get("steps_per_min")), MODE["bus"])
    n_out, n_center, steps = {}, {}, {}
    for sc, res in results.items():
        o = res.outings
        n_out[sc] = H.outing_days(o.success)
        n_center[sc] = H.center_days(o.success, o.center)
        steps[sc] = H.steps_from_params(ps, o, pop, MODES, w_bar).mean(axis=1)
    return Metrics(n_out, n_center, steps, w_bar)


def _groups(pop) -> list[tuple[str, str, np.ndarray]]:
    """（住民像, 区分, 印）。住民像4つ × 前期・後期・計、と全体。"""
    stage = np.where(pop.is_old, STAGES[1], STAGES[0])
    out = []
    for p in PERSONA_ORDER + ["計"]:
        base = np.ones(pop.n, bool) if p == "計" else pop.persona == p
        out.append((p, "計", base))
        for s in STAGES:
            out.append((p, s, base & (stage == s)))
    return out


def persona_summary(ps: Params, world, m: Metrics, coef: float | None = None) -> pd.DataFrame:
    """住民像ごとの結果（SPEC 11.2節の最後の項目）。coef は医療費の係数（省略時は基本の1つ目）。"""
    pop = world.pop
    coef = float(ps.get("med_coef_base")[0]) if coef is None else coef
    scs = [s for s in SCENARIOS if s in m.n_out]
    rows = []
    for p, stage, sel in _groups(pop):
        n = int(sel.sum())
        row = {"住民像": p, "区分": stage, "人数": n}
        for sc in scs:
            row[f"閉じこもりの割合 {sc}"] = float(H.closed_in(m.n_out[sc][sel]).mean()) if n else np.nan
        for sc in scs:
            row[f"中心部への週あたり外出日数 {sc}"] = float(H.weekly_outings(m.n_center[sc][sel]).mean()) if n else np.nan
        for sc in scs:
            row[f"1日の平均歩数 {sc}"] = float(m.steps[sc][sel].mean()) if n else np.nan
        for sc in scs[1:]:
            esc, bec = H.escaped_and_became(m.n_out["S0"][sel], m.n_out[sc][sel])
            sav = H.yearly_saving(m.steps[sc][sel], m.steps["S0"][sel], coef)
            row[f"閉じこもりから抜け出した人数 {sc}"] = int(esc.sum())
            row[f"閉じこもりになった人数 {sc}"] = int(bec.sum())
            row[f"1人あたり年間医療費抑制額（円） {sc}"] = float(sav.mean()) if n else np.nan
            row[f"町全体への寄与（円/年） {sc}"] = float(sav.sum())
        rows.append(row)
    return pd.DataFrame(rows)


def town_saving(ps: Params, world, m: Metrics) -> pd.DataFrame:
    """町全体の年間医療費抑制額（係数4通り × S1〜S3 × 前期・後期・計）。"""
    pop = world.pop
    stage = np.where(pop.is_old, STAGES[1], STAGES[0])
    rows = []
    for kind, c in H.coefficients(ps):
        for sc in [s for s in SCENARIOS[1:] if s in m.steps]:
            sav = H.yearly_saving(m.steps[sc], m.steps["S0"], c)
            rows.append({"系統": kind, "係数（円/歩/日）": c, "シナリオ": sc,
                         STAGES[0]: float(sav[stage == STAGES[0]].sum()),
                         STAGES[1]: float(sav[stage == STAGES[1]].sum()),
                         "計": float(sav.sum())})
    return pd.DataFrame(rows)


def agent_frame(world, m: Metrics) -> pd.DataFrame:
    """住民ごとの指標の表（段階7で seed をまたいで集めるための形）。"""
    pop = world.pop
    df = pd.DataFrame({"agent_id": np.arange(pop.n), "persona": pop.persona,
                       "old": pop.is_old, "can_book": pop.can_book})
    for sc in m.n_out:
        df[f"n_out_{sc}"] = m.n_out[sc]
        df[f"n_center_{sc}"] = m.n_center[sc]
        df[f"steps_{sc}"] = m.steps[sc]
    return df


# ------------------------------------------------------------------ 代表者（SPEC 6.3節）


def road_distance(world) -> np.ndarray:
    """住民ごとの中心部までの道路距離（集落の地点まで。枝道は含めない。m）。"""
    return world.region.r[world.pop.settlement]


def representatives(world, n_out_s0: np.ndarray) -> dict[str, int]:
    pop = world.pop
    road = road_distance(world)
    reps = {}
    for p in PERSONA_ORDER:
        cand = pop.persona == p
        if p == "C":
            cand &= pop.can_book     # DRT の効果を示すため、予約できる人から選ぶ
        ids = np.nonzero(cand)[0]
        if len(ids):
            reps[p] = H.pick_representative(ids, n_out_s0, road)
    return reps


def day_codes(o, i: int) -> np.ndarray:
    """住民 i の28日の区分（外出の希望なし、集落内、中心部へ行けた、中心部へ行けなかった）。"""
    want, center, ok = o.want[i], o.center[i], o.success[i]
    code = np.full(len(want), DAY_NONE, np.int8)
    code[want & ~center] = DAY_LOCAL
    code[want & center & ok] = DAY_CENTER
    code[want & center & ~ok] = DAY_FAILED
    return code


def representative_table(world, reps: dict[str, int], results: dict, m: Metrics) -> pd.DataFrame:
    from .simulate import MODES, REASONS
    pop, road = world.pop, road_distance(world)
    rows = []
    for p, i in reps.items():
        row = {"住民像": p, "住民ID": i, "年齢階級": AGE_LABELS[pop.age_class[i]],
               "中心部までの道路距離（km）": road[i] / 1000, "枝道の長さ（m）": float(pop.spur[i]),
               "歩ける距離（m）": float(pop.max_walk[i]), "車の利用": CAR_KEYS[pop.car[i]],
               "予約できる": bool(pop.can_book[i])}
        for sc, res in results.items():
            o = res.outings
            row[f"外出日数 {sc}"] = int(m.n_out[sc][i])
            row[f"中心部への外出日数 {sc}"] = int(m.n_center[sc][i])
            row[f"1日の平均歩数 {sc}"] = float(m.steps[sc][i])
            fail = o.want[i] & o.center[i] & ~o.success[i]
            reasons = pd.Series([REASONS[r] for r in o.reason[i][fail]]).value_counts()
            row[f"行けなかった理由 {sc}"] = "、".join(f"{k}×{v}" for k, v in reasons.items())
            modes = pd.Series([MODES[x] for x in o.mode[i][o.want[i] & o.center[i] & o.success[i]]]).value_counts()
            row[f"中心部への手段 {sc}"] = "、".join(f"{k}×{v}" for k, v in modes.items())
        rows.append(row)
    return pd.DataFrame(rows)


def representative_records(world, reps: dict[str, int], results: dict) -> pd.DataFrame:
    """代表者の28日の記録（図9の元データ）。"""
    from .simulate import MODES, REASONS
    rows = []
    for p, i in reps.items():
        for sc, res in results.items():
            o = res.outings
            codes = day_codes(o, i)
            for d in range(len(codes)):
                rows.append({"住民像": p, "住民ID": i, "シナリオ": sc, "日": d + 1, "区分": int(codes[d]),
                             "手段": MODES[o.mode[i, d]], "理由": REASONS[o.reason[i, d]]})
    return pd.DataFrame(rows)


# ------------------------------------------------------------------ 表1（SPEC 6.3節、14章）


def table1(world) -> pd.DataFrame:
    """住民像ごとの人数と割合（前期・後期の8区分）に、DRT の対象となる人数を添える。
    DRT の対象（S2・S3）：住民像Cと、住民像Dのうち枝道が歩ける距離を超える人。"""
    pop = world.pop
    t = persona_table(pop)
    target = np.isin(pop.car, (NONE, FAMILY)) & (pop.spur > pop.max_walk)
    rows = {}
    for p in list(t.index):
        sel = np.ones(pop.n, bool) if p == "計" else pop.persona == p
        rows[p] = {"DRTの対象（予約できる）": int((sel & target & pop.can_book).sum()),
                   "DRTの対象（予約できない）": int((sel & target & ~pop.can_book).sum())}
    extra = pd.DataFrame.from_dict(rows, orient="index")
    t = t.join(extra)
    order = [p for p in PERSONA_ORDER + ["計"] if p in t.index]
    return t.loc[order]


def save_tables(out: Path, tables: dict[str, pd.DataFrame]) -> None:
    for name, t in tables.items():
        t.to_csv(out / f"{name}.csv", index=not isinstance(t.index, pd.RangeIndex), encoding="utf-8-sig")


# ------------------------------------------------------------------ 段階6の報告


def run_all(ps: Params, seed: int, world=None) -> tuple[object, dict]:
    import warnings
    from .simulate import build_world, simulate
    world = world or build_world(ps, seed)
    results = {}
    for sc in SCENARIOS:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            results[sc] = simulate(ps, sc, seed, world)
    return world, results


def report_s6(ps: Params, seed: int, out: Path) -> dict[str, pd.DataFrame]:
    """段階6の受け入れ：住民像別の医療費抑制額の表、町全体の額、代表者（図9）、表1。"""
    from . import figures as F
    world, results = run_all(ps, seed)
    for sc, res in results.items():
        res.outings.to_frame().to_parquet(out / f"outings_{sc}.parquet")
    m = metrics(ps, world, results)
    summary = persona_summary(ps, world, m)
    town = town_saving(ps, world, m)
    reps = representatives(world, m.n_out["S0"])
    rep_tab = representative_table(world, reps, results, m)
    rec = representative_records(world, reps, results)
    t1 = table1(world)
    agent_frame(world, m).to_parquet(out / "agents_metrics.parquet")
    save_tables(out, {"s6_persona_summary": summary, "s6_town_saving": town, "s6_representatives": rep_tab,
                      "s6_representative_days": rec, "table1_personas": t1})
    fig = F.fig_representatives(rep_tab, rec, caption=f"master_seed={seed}。右の数字は28日間に中心部へ行けた日数")
    F.save(fig, out / "fig9_representatives")
    secs = {sc: r.info["seconds"] for sc, r in results.items()}
    pd.set_option("display.width", 200)
    print(f"\n== 住民像別（master_seed={seed}、係数 {ps.get('med_coef_base')[0]}、W̄={m.w_bar:.0f}歩）")
    main = summary[summary["区分"] == "計"].set_index("住民像").drop(columns="区分")
    print(main.T.to_string(float_format=lambda x: f"{x:,.3f}"))
    print("\n== 町全体の年間医療費抑制額（円/年）")
    print(town.to_string(index=False, float_format=lambda x: f"{x:,.4g}"))
    print("\n== 代表者")
    print(rep_tab.T.to_string())
    print("\n== 表1")
    print(t1.to_string(float_format=lambda x: f"{x:.3f}"))
    print("\n計算時間（秒）：", {k: round(v, 1) for k, v in secs.items()})
    return {"summary": summary, "town": town, "reps": rep_tab, "table1": t1}
