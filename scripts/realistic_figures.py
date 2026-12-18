"""現実的な規模のシナリオの図12〜15（PLAN 10章）。中身は drtsim.realistic にある。

    uv run python scripts/realistic_figures.py
"""
from drtsim.realistic import main

if __name__ == "__main__":
    raise SystemExit(main(["figures"]))
