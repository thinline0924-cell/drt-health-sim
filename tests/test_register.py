"""DRT に登録する割合（drt_register_share、12/18 の現実的な規模のシナリオ）。"""
from __future__ import annotations

import warnings

import numpy as np

from drtsim.params import load_params
from drtsim.simulate import build_world, simulate


def test_share_one_registers_everyone_and_keeps_other_draws() -> None:
    w1 = build_world(load_params(), 1)
    w2 = build_world(load_params(overrides={"drt_register_share": 0.3}), 1)
    assert w1.pop.registered.all()
    assert 0.2 < w2.pop.registered.mean() < 0.4
    for f in ("settlement", "max_walk", "car", "can_book", "spur", "theta"):
        assert np.array_equal(getattr(w1.pop, f), getattr(w2.pop, f))     # ほかの乱数は変わらない


def test_share_zero_makes_s3_equal_to_s0() -> None:
    ps = load_params(overrides={"drt_register_share": 0.0})
    w = build_world(ps, 1)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        r0 = simulate(ps, "S0", 1, w)
        r3 = simulate(ps, "S3", 1, w, 1)
    assert np.array_equal(r0.outings.success, r3.outings.success)


def test_realistic_app_data_is_json() -> None:
    """画面の「結果」タブ（現実的な規模）に渡す値が JSON にできる（nan を含まない）。"""
    import json

    import pytest

    from drtsim import realistic as RL
    if not RL.ready():
        pytest.skip("現実的な規模の結果がまだない")
    d = RL.app_data()
    assert d["ready"] and d["vehicles"] == [2, 3, 4, 5]
    json.dumps(d, allow_nan=False)
