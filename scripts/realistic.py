"""現実的な規模のシナリオ（12/18、PLAN 10章）。

基本実験は、DRT の対象者（枝道を歩けない人）が中心部に行きたい日には毎回 DRT を使う「潜在需要の上限」。
ここでは対象者のうち登録して使う人の割合（drt_register_share）を下げ、台数は今のルール（auto：見込みの
予約件数 ÷ 1台あたり 26.3件）と、1〜10台のそれぞれで回して S0 との差を測る。登録した人は今と同じ頻度で使う。
少ない台数では朝の予約の集中で断られる人が多くなるため、現実の運行に合わせ、予約の大半（成立率 90% 以上、
30の町の平均）に応えられる最も少ない台数を「現実的な台数」とする。

    uv run python scripts/realistic.py --seeds 1-30 --jobs 4

登録の割合ごとに、町全体の年間利用回数（片道）÷ 人口も出す。実績の人口あたり利用回数に合う割合を、
現実的な規模の基本として選ぶ。結果は outputs/realistic/ に、1回ずつの json（止めても続きから）と、まとめを書く。
"""
from __future__ import annotations

import argparse
import json
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "outputs" / "realistic"
SHARES = [0.01, 0.02, 0.03, 0.05, 0.10, 0.20]
VEHICLES = list(range(1, 11))
TARGET_SUCCESS = 0.90


def one(scenario: str, seed: int, share: float, nv: int | None = None) -> dict:
    from drtsim import health as H
    from drtsim.params import load_params
    from drtsim.simulate import MODE, MODES, _drt_summary, _private_and_local, build_world, drt_users, simulate

    path = OUT / "runs" / f"{scenario}_{seed}_{share:.3f}_{'auto' if nv is None else nv}.json"
    if path.exists():
        return json.loads(path.read_text(encoding="utf-8"))
    ps = load_params(overrides={"drt_register_share": share})
    world = build_world(ps, seed)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        r0 = simulate(ps, "S0", seed, world)
        t0 = time.perf_counter()
        res = simulate(ps, scenario, seed, world, nv)
        sec = time.perf_counter() - t0
    pop = world.pop
    o0, o = r0.outings, res.outings
    days = o.success.shape[1]
    yr = 365.0 / days
    wb = H.mean_bus_walk_steps(o0.success, o0.mode, o0.walk_m, pop.walk_speed, float(ps.get("steps_per_min")),
                               MODE["bus"])
    s0 = H.steps_from_params(ps, o0, pop, MODES, wb).mean(axis=1)
    s = H.steps_from_params(ps, o, pop, MODES, wb).mean(axis=1)
    n0, n = H.outing_days(o0.success), H.outing_days(o.success)
    _, public = _private_and_local(world)
    user = drt_users(world, scenario, public).any(axis=1) & pop.can_book     # 登録して予約できる対象者
    ok = (o.mode == MODE["drt"]) | (o.mode == MODE["bus+drt"])
    d = _drt_summary(res, world)
    esc, bec = H.escaped_and_became(n0, n)
    rides_yr = float(ok.sum()) * 2 * yr                                     # 片道の回数
    row = {"シナリオ": scenario, "master_seed": seed, "登録の割合": share, "台数の決め方": "auto" if nv is None else "指定",
           "台数": res.info.get("n_vehicles"),
           "登録して予約できる対象者（人）": int(user.sum()),
           "成立（往復/日）": d["成立（往復/日）"], "成立率": d["成立率（予約できる人）"],
           "年間利用回数（片道）": rides_yr,
           "人口あたり年間利用回数": rides_yr / float(ps.get("population_total")),
           "1台あたり利用（片道/日）": float(ok.sum()) * 2 / days / max(1, res.info.get("n_vehicles") or 1),
           "総走行距離（km/日）": d.get("総走行距離（km/日）", 0.0),
           "週あたり外出日数の変化（高齢者全体）": float(H.weekly_outings(n - n0, days).mean()),
           "週あたり外出日数の変化（登録者）": float(H.weekly_outings(n - n0, days)[user].mean()) if user.any() else 0.0,
           "外出日数の増加（町全体、日/年）": float((n - n0).sum() * yr),
           "閉じこもりの割合の変化（ポイント）": float(H.closed_in(n).mean() - H.closed_in(n0).mean()) * 100,
           "閉じこもりから抜け出した人数": int(esc.sum()), "閉じこもりになった人数": int(bec.sum()),
           "計算時間（秒）": sec}
    for kind, c in H.coefficients(ps):
        v = float(H.yearly_saving(s, s0, c).sum())
        row[f"医療費抑制額（万円/年、{kind}{c}）"] = v / 1e4
        row[f"利用1回あたり抑制額（円、{kind}{c}）"] = v / rides_yr if rides_yr > 0 else np.nan
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(row, ensure_ascii=False), encoding="utf-8")
    return row


def summarize(df: pd.DataFrame, keys=("シナリオ", "登録の割合", "台数の決め方", "台数")) -> pd.DataFrame:
    g = df.groupby(list(keys))
    m = g.mean(numeric_only=True).drop(columns=["master_seed"])
    lo = g.quantile(0.025, numeric_only=True).drop(columns=["master_seed"]).add_suffix("_lo")
    hi = g.quantile(0.975, numeric_only=True).drop(columns=["master_seed"]).add_suffix("_hi")
    m["回数"] = g.size()
    return pd.concat([m, lo, hi], axis=1)


def main() -> None:
    from joblib import Parallel, delayed
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", default="1-30")
    ap.add_argument("--jobs", type=int, default=4)
    ap.add_argument("--shares", default=",".join(str(x) for x in SHARES))
    a = ap.parse_args()
    lo, hi = (int(x) for x in a.seeds.split("-"))
    shares = [float(x) for x in a.shares.split(",")]
    todo = [(sc, s, p, nv) for p in sorted(shares, reverse=True) for nv in [None] + VEHICLES[::-1]
            for sc in ("S3", "S2") for s in range(lo, hi + 1)]
    print(f"{len(todo)} 件（並列 {a.jobs}）", flush=True)
    rows = []
    for r in Parallel(n_jobs=a.jobs, return_as="generator_unordered")(delayed(one)(*t) for t in todo):
        rows.append(r)
        if len(rows) % 100 and len(rows) != len(todo):
            continue
        print(f"[{len(rows)}/{len(todo)}] {r['シナリオ']} seed {r['master_seed']:2d} 登録 {r['登録の割合']:.2f}："
              f"{r['台数']}台、成立率 {r['成立率']:.3f}、抑制額 {r['医療費抑制額（万円/年、基本0.065）']:.0f}万円、"
              f"{r['計算時間（秒）']:.0f}秒", flush=True)
    df = pd.DataFrame(rows).sort_values(["シナリオ", "登録の割合", "台数の決め方", "台数", "master_seed"])
    df.to_csv(OUT / "runs.csv", index=False, encoding="utf-8-sig")
    sm = summarize(df)
    sm.to_csv(OUT / "by_vehicles.csv", encoding="utf-8-sig")
    # 現実的な台数：成立率（平均）が TARGET_SUCCESS 以上になる最も少ない台数
    pick = []
    for (sc, p), g in sm.xs("指定", level="台数の決め方").groupby(level=["シナリオ", "登録の割合"]):
        okv = g[g["成立率"] >= TARGET_SUCCESS]
        pick.append(okv.iloc[[0]] if len(okv) else g.iloc[[-1]])
    sm = pd.concat(pick).reset_index(level="台数")
    sm.to_csv(OUT / "summary.csv", encoding="utf-8-sig")
    keep = ["台数", "登録して予約できる対象者（人）", "成立率", "人口あたり年間利用回数", "1台あたり利用（片道/日）",
            "週あたり外出日数の変化（登録者）", "外出日数の増加（町全体、日/年）", "閉じこもりから抜け出した人数",
            "医療費抑制額（万円/年、基本0.065）", "利用1回あたり抑制額（円、基本0.065）"]
    (OUT / "summary.md").write_text("# 現実的な規模のシナリオ（登録の割合別、成立率 90% 以上の最も少ない台数、30の町の平均）\n\n"
                                    + "```\n" + sm[keep].round(3).to_string() + "\n```\n", encoding="utf-8")
    print(sm[keep].round(3).to_string())


if __name__ == "__main__":
    main()
