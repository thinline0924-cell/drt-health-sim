"""段階3：demand.py のテスト（SPEC 7章、13章 test_demand.py）。"""
from __future__ import annotations

import numpy as np

from drtsim import demand as Dm
from drtsim import population as M
from drtsim.params import load_params
from drtsim.region import build_region


def _make(seed: int, overrides=None):
    ps = load_params(overrides=overrides)
    g = build_region(ps, seed)
    pop = M.build_population(ps, g, seed)
    return ps, pop, Dm.build_desires(ps, pop, seed)


def test_same_seed_same_desires() -> None:
    _, _, a = _make(1)
    _, _, b = _make(1)
    for name in ("want", "center", "t_dep", "family_ok"):
        assert np.array_equal(getattr(a, name), getattr(b, name))


def test_different_seed_different_desires() -> None:
    _, _, a = _make(1)
    _, _, b = _make(2)
    assert not np.array_equal(a.want, b.want)


def test_shapes_and_ranges() -> None:
    ps, pop, d = _make(4)
    assert d.want.shape == (pop.n, 28)
    assert d.t_dep.min() >= 480.0 and d.t_dep.max() <= 660.0   # 8:00〜11:00 を分で
    assert d.dwell == 179.0
    # 家族の送迎は car == family の人だけ
    assert not d.family_ok[pop.car != M.FAMILY].any()
    fam = pop.car == M.FAMILY
    assert abs(d.family_ok[fam].mean() - 0.3) < 0.02
    # 中心部へ行く割合 0.63（第8版）
    assert abs(d.center.mean() - 0.63) < 0.01
    # 外出したい割合は θ の平均に近い
    assert abs(d.want.mean() - pop.theta.mean()) < 0.01


def test_frame_long_form() -> None:
    _, pop, d = _make(5)
    df = d.to_frame()
    assert len(df) == pop.n * 28
    assert set(df.columns) >= {"agent_id", "day", "want", "dest", "t_dep", "dwell", "family_ok"}
    assert set(df["dest"].unique()) <= {"center", "local"}


def test_desires_do_not_depend_on_transport_params() -> None:
    # 交通の値（台数・便数）を変えても、希望は変わらない（共通乱数法）
    _, _, a = _make(6)
    _, _, b = _make(6, {"bus_trips_per_day": 2, "vehicle_capacity": 4})
    assert np.array_equal(a.want, b.want) and np.array_equal(a.t_dep, b.t_dep)
