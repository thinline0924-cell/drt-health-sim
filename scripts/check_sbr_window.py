"""タブーサーチの近傍を絞った影響の確認（PLAN 3章13）。

SBR で入れ替えを調べる予約の組を「乗車の時間枠の開始の差が30分以内」に限った基本の設定と、
すべての組を調べる設定（窓 100,000分 ＝ 実質すべて）を、同じ町・同じ台数で28日間回して比べる。

    uv run python scripts/check_sbr_window.py --seeds 1-5 --jobs 4

結果は outputs/check_sbr_window/ に、1回ずつの json（止めても続きから）と、まとめの csv・md を書く。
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
OUT = ROOT / "outputs" / "check_sbr_window"
WINDOWS = {"30分以内（基本）": 30.0, "すべての組": 100000.0}


def one(scenario: str, seed: int, label: str, window: float, n_vehicles: int) -> dict:
    from drtsim import health as H
    from drtsim.params import load_params
    from drtsim.simulate import MODE, MODES, _drt_summary, build_world, simulate

    path = OUT / "runs" / f"{scenario}_{seed}_{int(window)}.json"
    if path.exists():
        return json.loads(path.read_text(encoding="utf-8"))
    ps = load_params(overrides={"tabu_sbr_window_min": window, "dispatch_method": "insertion_tabu"})
    world = build_world(ps, seed)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        r0 = simulate(ps, "S0", seed, world)
        t0 = time.perf_counter()
        res = simulate(ps, scenario, seed, world, n_vehicles)
        sec = time.perf_counter() - t0
    pop = world.pop
    o0, o = r0.outings, res.outings
    wb = H.mean_bus_walk_steps(o0.success, o0.mode, o0.walk_m, pop.walk_speed, float(ps.get("steps_per_min")),
                               MODE["bus"])
    s0 = H.steps_from_params(ps, o0, pop, MODES, wb).mean(axis=1)
    s = H.steps_from_params(ps, o, pop, MODES, wb).mean(axis=1)
    n0, n = H.outing_days(o0.success), H.outing_days(o.success)
    d = _drt_summary(res, world)
    days = res.info.get("days", [])
    row = {"シナリオ": scenario, "master_seed": seed, "SBRの組": label, "台数": n_vehicles,
           "成立（往復/日）": d["成立（往復/日）"], "成立率": d["成立率（予約できる人）"],
           "総走行距離（km/日）": d["総走行距離（km/日）"],
           "タブー前の距離（km/日）": sum(x.get("insertion_m", 0) for x in days) / 1000 / max(1, len(days)),
           "週あたり外出日数のS0との差": float(H.weekly_outings(n).mean() - H.weekly_outings(n0).mean()),
           "閉じこもりの割合のS0との差（ポイント）": float(H.closed_in(n).mean() - H.closed_in(n0).mean()) * 100,
           "医療費抑制額（万円/年、係数0.065）": float(H.yearly_saving(s, s0, 0.065).sum()) / 1e4,
           "計算時間（秒/28日）": sec}
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(row, ensure_ascii=False), encoding="utf-8")
    return row


def main() -> None:
    from joblib import Parallel, delayed
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", default="1-5")
    ap.add_argument("--jobs", type=int, default=4)
    ap.add_argument("--vehicles", type=int, default=32, help="基本実験の S2・S3 の台数（auto）")
    a = ap.parse_args()
    lo, hi = (int(x) for x in a.seeds.split("-"))
    todo = [(sc, s, lab, w) for sc in ("S3", "S2") for s in range(lo, hi + 1) for lab, w in WINDOWS.items()]
    todo.sort(key=lambda t: (t[3] < 1000, t[0] != "S3"))         # 重い（すべての組の S3）を先に
    print(f"{len(todo)} 件（並列 {a.jobs}）", flush=True)
    rows = []
    for r in Parallel(n_jobs=a.jobs, return_as="generator_unordered")(
            delayed(one)(sc, s, lab, w, a.vehicles) for sc, s, lab, w in todo):
        rows.append(r)
        print(f"[{len(rows)}/{len(todo)}] {r['シナリオ']} seed {r['master_seed']:2d} {r['SBRの組']}："
              f"距離 {r['総走行距離（km/日）']:.1f} km/日、成立率 {r['成立率']:.4f}、{r['計算時間（秒/28日）']:.0f}秒", flush=True)
    df = pd.DataFrame(rows).sort_values(["シナリオ", "master_seed", "SBRの組"])
    df.to_csv(OUT / "runs.csv", index=False, encoding="utf-8-sig")
    keys = ["シナリオ", "master_seed"]
    b = df[df["SBRの組"] == "30分以内（基本）"].set_index(keys)
    f = df[df["SBRの組"] == "すべての組"].set_index(keys)
    cols = ["成立率", "総走行距離（km/日）", "週あたり外出日数のS0との差", "閉じこもりの割合のS0との差（ポイント）",
            "医療費抑制額（万円/年、係数0.065）", "計算時間（秒/28日）"]
    diff = (b[cols] - f[cols]).add_suffix("（30分以内 − すべて）")
    rel = ((b["総走行距離（km/日）"] / f["総走行距離（km/日）"] - 1) * 100).rename("距離の差（%）")
    cmp_ = pd.concat([b[cols].add_suffix("（30分以内）"), f[cols].add_suffix("（すべて）"), diff, rel], axis=1)
    cmp_.to_csv(OUT / "compare.csv", encoding="utf-8-sig")
    summ = cmp_.groupby("シナリオ").mean(numeric_only=True).T
    summ.to_csv(OUT / "summary.csv", encoding="utf-8-sig")
    (OUT / "summary.md").write_text("# SBR の組を30分以内に限った影響（シナリオ別の平均）\n\n"
                                    + "```\n" + summ.round(4).to_string() + "\n```\n", encoding="utf-8")
    print(summ.round(4).to_string())


if __name__ == "__main__":
    main()
