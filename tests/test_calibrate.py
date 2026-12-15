"""段階4：calibrate.py のテスト（SPEC 10.2節、第8版）。"""
from __future__ import annotations

import numpy as np
import pytest

from drtsim import calibrate as C
from drtsim import health as H
from drtsim import simulate as S
from drtsim.params import load_params


def test_fast_path_equals_simulation() -> None:
    # 速い計算（θ だけを作り直す）と、実際の S0 の実行が、同じ外出日数になる
    pi0, mu, kappa = 0.08, 0.85, 3.0
    ps = load_params(overrides={"theta_low_share": pi0, "theta_mean": mu, "theta_conc": kappa})
    prep = C.prepare(ps, seed=2)
    n_fast = prep.days_out(pi0, mu, kappa)
    res = S.simulate(ps, "S0", 2)
    assert np.array_equal(n_fast, H.outing_days(res.outings.success))


def test_objective_is_zero_only_at_target() -> None:
    target = {"daily": 0.763, "every_2_3_days": 0.131, "weekly": 0.037, "rarely": 0.069}
    assert C.sse(target, target) == 0.0
    # 各区分の差の二乗の和：(0.1)^2 + (0.1)^2 = 0.02
    other = {"daily": 0.663, "every_2_3_days": 0.231, "weekly": 0.037, "rarely": 0.069}
    assert C.sse(other, target) == pytest.approx(0.02)


def test_search_improves_on_initial_value() -> None:
    ps = load_params()
    preps = [C.prepare(ps, s) for s in (1, 2)]
    target = ps.get("target_outing_freq")
    th = ps.get("bin_thresholds_days_in_28")
    init = C.mean_shares(preps, ps.get("theta_low_share"), ps.get("theta_mean"), ps.get("theta_conc"), th)
    best = C.search(preps, target, th, ps.get("theta_low_share_bounds"), ps.get("theta_mean_bounds"),
                    ps.get("theta_conc_bounds"), coarse=(5, 8, 6))
    assert best.err <= C.sse(init, target)
    lo, hi = ps.get("theta_low_share_bounds")
    assert lo <= best.pi0 <= hi
