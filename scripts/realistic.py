"""現実的な規模のシナリオ（PLAN 10章）。中身は drtsim.realistic にある。

    uv run python scripts/realistic.py --seeds 1-30 --jobs 4
"""
import sys

from drtsim.realistic import main

if __name__ == "__main__":
    raise SystemExit(main(["run", *sys.argv[1:]]))
