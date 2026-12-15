"""各段階の受け入れ条件の表と図を出すコマンド。

uv run python -m drtsim.report town --seed 1      段階2・3：町と住民
uv run python -m drtsim.report s0 --seed 1        段階4：現状（S0）
uv run python -m drtsim.report s5 --seed 1        段階5：S0〜S3 と DRT（--sweep 8,16,32 で台数を変える）
uv run python -m drtsim.report s5b --seed 1       段階5b：挿入法とタブーサーチの比較、図10
uv run python -m drtsim.report s6 --seed 1        段階6：歩数・医療費、代表者（図9）、表1
"""
from __future__ import annotations

import argparse
import subprocess
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd

from . import figures as F
from .demand import build_desires
from .params import Params, load_params
from .population import AGE_LABELS, CAR_KEYS, build_population, persona_table, settlement_counts
from .region import build_region, distance_table

ROOT = Path(__file__).resolve().parents[2]
OUTPUTS = ROOT / "outputs"


def new_output_dir(name: str, ps: Params) -> Path:
    out = OUTPUTS / f"{datetime.now():%Y%m%d_%H%M%S}_{name}"
    out.mkdir(parents=True, exist_ok=True)
    ps.dump_used(out / "params_used.yaml")
    try:
        commit = subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT, capture_output=True, text=True).stdout.strip()
    except OSError:
        commit = ""
    (out / "git_commit.txt").write_text(commit or "unknown", encoding="utf-8")
    return out


def town(ps: Params, seed: int, out: Path) -> dict[str, pd.DataFrame]:
    g = build_region(ps, seed)
    pop = build_population(ps, g, seed)
    des = build_desires(ps, pop, seed)
    counts = settlement_counts(pop, g.n_settlements)
    settlements = pd.DataFrame({"settlement_id": np.arange(g.n_settlements), "valley": g.valley + 1,
                                "r_m": g.r.round(1), "elderly": counts})
    settlements.to_csv(out / "settlements.csv", index=False, encoding="utf-8-sig")
    pop.to_frame().to_parquet(out / "agents.parquet")
    des.to_frame().to_parquet(out / "desires.parquet")

    dist = pd.DataFrame(distance_table(g, ps))
    personas = persona_table(pop)
    walk = pd.DataFrame({"年齢階級": AGE_LABELS})
    walk["人数"] = [int(np.sum(pop.age_class == a)) for a in range(5)]
    walk["歩ける距離の中央値(m)"] = [float(np.median(pop.max_walk[pop.age_class == a])) for a in range(5)]
    walk["500mを歩けない割合"] = [float(np.mean(pop.max_walk[pop.age_class == a] < 500)) for a in range(5)]
    for c, key in enumerate(CAR_KEYS):
        walk[f"車:{key}"] = [float(np.mean(pop.car[pop.age_class == a] == c)) for a in range(5)]
    dist.to_csv(out / "distance_table.csv", index=False, encoding="utf-8-sig")
    personas.to_csv(out / "persona_table.csv", encoding="utf-8-sig")
    walk.to_csv(out / "age_table.csv", index=False, encoding="utf-8-sig")
    fig = F.fig_region(g, counts, caption=f"master_seed={seed}")
    F.save(fig, out / "fig1_region")
    return {"distance": dist, "persona": personas, "age": walk}


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("what", choices=["town", "s0", "s5", "s5b", "s6"])
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--sweep", default="", help="段階5：台数をカンマ区切りで（例 8,16,32）")
    args = ap.parse_args(argv)
    ps = load_params()
    pd.set_option("display.width", 160)
    out = new_output_dir(f"{args.what}_seed{args.seed}", ps)
    if args.what == "town":
        tables = town(ps, args.seed, out)
        for name, t in tables.items():
            print(f"\n== {name}（master_seed={args.seed}, 上書きなし）")
            print(t.round(3).to_string())
    elif args.what == "s0":
        from .simulate import report_s0
        report_s0(ps, args.seed, out)
    elif args.what == "s6":
        from .outcomes import report_s6
        report_s6(ps, args.seed, out)
    elif args.what == "s5b":
        from .simulate import report_s5b
        report_s5b(ps, args.seed, out)
    else:
        from .simulate import report_s5
        sweep = [int(x) for x in args.sweep.split(",") if x.strip()]
        report_s5(ps, args.seed, out, sweep or None)
    print(f"\n出力：{out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
