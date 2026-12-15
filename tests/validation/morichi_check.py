"""V5 森地ら（2022）との比較（SPEC 13章）。

仮想の町（基本値、master_seed=1）で、森地らの石岡市の条件に近い設定の配車（挿入法＋タブーサーチ）を動かし、
成立件数・座席占有率・希望時刻とのずれを森地らの値と並べる。道路網と予約の分布は再現できないため、
桁と傾向の確認にとどめる。

設定（SPEC 13章 V5）：
- 車庫は中心部の1か所、車両9台、運行 8:00〜18:30（車両ごとの終わりの違いと休憩は扱わない）、時間枠30分
- 予約275件：住民から一様に選んだ人の住居と中心部の間の片道（行きと帰りを半数ずつ）、乗車指定、
  希望時刻は 8:00〜17:00 の一様分布
- 定員：本研究の配車は全車同じ定員を前提にしているため、全車8人と全車12人の両方で解く。
  二つの結果が同じで、どの車両も8人を超えて乗せていなければ、定員8人5台・12人4台の場合と同じ解になる。

使い方：uv run python tests/validation/morichi_check.py [--reps 10]
"""
from __future__ import annotations

import argparse
import sys
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

from drtsim import combined as CB
from drtsim.drt import insertion as IN
from drtsim.drt.requests import RequestBuilder
from drtsim.drt.schedule import Fleet
from drtsim.params import load_params
from drtsim.rng import stream
from drtsim.simulate import build_world

MASTER_SEED = 1


def conditions(ps) -> dict:
    return ps.get("morichi_2022_conditions")


def make_requests(ps, world, rep: int, n_req: int):
    """予約 n_req 件。rep ごとに違う乱数の列を使う。"""
    rng = stream(MASTER_SEED, "drt", "morichi_check", rep)
    pop = world.pop
    agents = rng.choice(pop.n, size=n_req, replace=False)
    t = rng.uniform(8 * 60, 17 * 60, size=n_req)
    outbound = np.zeros(n_req, bool)
    outbound[rng.permutation(n_req)[: n_req // 2]] = True   # 行き137件、帰り138件
    b = RequestBuilder.from_params(ps, world.region)
    for a, ti, ob in zip(agents, t, outbound):
        a = int(a)
        if ob:
            b.add_pickup(CB.home(pop, a), CB.CENTER, float(ti), a)
        else:
            b.add_pickup(CB.CENTER, CB.home(pop, a), float(ti), a)
    return b.build(), t


def solve(ps, world, reqs, t, tabu: bool) -> dict:
    fleet = Fleet.from_params(ps, int(ps.get("n_vehicles")))
    disp = IN.Dispatcher(reqs, world.region, fleet)
    order = np.lexsort((np.arange(reqs.n), t))
    t0 = time.perf_counter()
    ok = np.zeros(reqs.n, bool)
    for q in order:
        ok[q] = disp.insert_one(int(q))
    ins_ok = int(ok.sum())
    if tabu:
        win = ps.get("tabu_sbr_window_min")
        disp.improve(int(ps.get("tabu_tenure")), int(ps.get("tabu_max_iter")), int(ps.get("tabu_no_improve")),
                     None if win is None else float(win))
        for q in order:
            if not ok[q]:
                ok[q] = disp.insert_one(int(q))
    secs = time.perf_counter() - t0
    tm = disp.request_times()
    served = ~np.isnan(tm["pickup"])
    assert (served == ok).all()
    vs = pd.DataFrame(disp.vehicle_stats())
    pax_m = (vs.occupancy * fleet.capacity * vs.distance_m).sum()
    max_load = int(max((disp.load[v, : int(disp.lens[v])].max() if disp.lens[v] else 0) for v in range(disp.V)))
    # 定員8人5台・12人4台で座席キロを数えた値（定員が効いていない場合だけ意味がある）
    cap_mixed = np.array([8] * 5 + [12] * 4)
    return {"成立件数": int(served.sum()), "挿入法だけの成立件数": ins_ok,
            "座席占有率（全車の定員）": float(pax_m / max(1.0, (fleet.capacity * vs.distance_m).sum())),
            "座席占有率（8人5台・12人4台）": float(pax_m / max(1.0, (cap_mixed * vs.distance_m).sum())),
            "希望時刻とのずれ（分、平均）": float(np.mean(tm["pickup"][served] - t[served])),
            "総走行距離（km）": float(vs.distance_m.sum() / 1000),
            "使った車両": int((vs.passengers > 0).sum()), "最大の車内人数": max_load, "計算時間（秒）": secs}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--reps", type=int, default=10, help="予約の作り方を変えて繰り返す回数")
    ap.add_argument("--out", default="", help="結果の CSV を置くフォルダ")
    args = ap.parse_args(argv)
    base = load_params()
    c = conditions(base)
    world = build_world(base, MASTER_SEED)
    rows = []
    for cap in (8, 12):
        ps = base.with_overrides({"n_vehicles": 9, "vehicle_capacity": cap, "drt_shift_start": "08:00",
                                  "drt_shift_end": "18:30", "time_window_min": int(c["time_window_min"]),
                                  "dispatch_method": "insertion_tabu"})
        for rep in range(args.reps):
            reqs, t = make_requests(ps, world, rep, int(c["requests"]))
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                r = solve(ps, world, reqs, t, tabu=True)
            rows.append({"定員": cap, "繰り返し": rep, **r})
    df = pd.DataFrame(rows)
    same = (df[df["定員"] == 8].reset_index(drop=True)["成立件数"] ==
            df[df["定員"] == 12].reset_index(drop=True)["成立件数"]).all()
    use = df[df["定員"] == 12]
    cap_binds = bool((use["最大の車内人数"] > 8).any()) or not same
    occ_col = "座席占有率（全車の定員）" if cap_binds else "座席占有率（8人5台・12人4台）"
    summ = pd.DataFrame({
        "項目": ["成立件数（275件中）", "座席占有率", "希望時刻とのずれ（分、平均）", "総走行距離（km）"],
        "森地ら（2022）": [c["served"], c["seat_occupancy"], c["mean_deviation_min"], c["total_km"]],
        "本研究（平均）": [use["成立件数"].mean(), use[occ_col].mean(), use["希望時刻とのずれ（分、平均）"].mean(),
                    use["総走行距離（km）"].mean()],
        "本研究（最小）": [use["成立件数"].min(), use[occ_col].min(), use["希望時刻とのずれ（分、平均）"].min(),
                    use["総走行距離（km）"].min()],
        "本研究（最大）": [use["成立件数"].max(), use[occ_col].max(), use["希望時刻とのずれ（分、平均）"].max(),
                    use["総走行距離（km）"].max()],
    })
    pd.set_option("display.width", 200)
    print(f"== V5 森地ら（2022）との比較（master_seed={MASTER_SEED}、予約の作り方 {args.reps} 通り）")
    print(summ.to_string(index=False, float_format=lambda x: f"{x:,.3f}"))
    print(f"\n定員8人と12人で成立件数が同じ：{same}、車内人数の最大：{int(use['最大の車内人数'].max())}人"
          f" → 定員は{'効いている（全車12人の値を示す）' if cap_binds else '効いていない（8人5台・12人4台と同じ解）'}")
    print("\n== 繰り返しごと")
    print(df.to_string(index=False, float_format=lambda x: f"{x:,.3f}"))
    if args.out:
        out = Path(args.out)
        out.mkdir(parents=True, exist_ok=True)
        summ.to_csv(out / "v5_morichi_summary.csv", index=False, encoding="utf-8-sig")
        df.to_csv(out / "v5_morichi_runs.csv", index=False, encoding="utf-8-sig")
    return 0


if __name__ == "__main__":
    sys.exit(main())
