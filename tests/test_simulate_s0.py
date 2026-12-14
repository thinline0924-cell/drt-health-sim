"""段階4：simulate.py（S0）のテスト（SPEC 8章、10.1節、13章 V3(d)）。"""
from __future__ import annotations

import numpy as np
import pytest

from drtsim import simulate as S
from drtsim.params import load_params
from drtsim.population import FAMILY, NONE, SELF


@pytest.fixture(scope="module")
def run1():
    ps = load_params()
    world = S.build_world(ps, 1)
    return ps, world, S.simulate(ps, "S0", 1, world)


def test_only_want_days_can_succeed(run1) -> None:
    _, w, res = run1
    o = res.outings
    assert not (o.success & ~w.desires.want).any()
    # 外出しない日は手段 none、理由は空欄（PLAN 3章9）
    assert np.all(o.mode[~w.desires.want] == S.MODE["none"])
    assert np.all(o.reason[~w.desires.want] == S.REASON[""])


def test_local_outings_always_succeed(run1) -> None:
    _, w, res = run1
    local = w.desires.want & ~w.desires.center
    assert res.outings.success[local].all()
    assert np.all(res.outings.mode[local] == S.MODE["walk_local"])


def test_private_modes(run1) -> None:
    _, w, res = run1
    o, d, pop = res.outings, w.desires, w.pop
    wc = d.want & d.center
    self_ = wc & (pop.car == SELF)[:, None]
    assert o.success[self_].all() and np.all(o.mode[self_] == S.MODE["car"])
    fam = wc & d.family_ok
    assert o.success[fam].all() and np.all(o.mode[fam] == S.MODE["family"])
    assert np.all(o.walk_m[self_ | fam] == 0)


def test_v3d_walkable_center_desires_all_succeed(run1) -> None:
    # V3(d)：S0 で、枝道が歩ける距離以内の人の中心部への希望はすべて成立する
    _, w, res = run1
    pop, d = w.pop, w.desires
    walkable = (pop.spur <= pop.max_walk)[:, None]
    sel = d.want & d.center & walkable
    assert res.outings.success[sel].all()


def test_unwalkable_without_car_fail_too_far(run1) -> None:
    _, w, res = run1
    pop, d = w.pop, w.desires
    sel = d.want & d.center & ((pop.car == NONE) & (pop.spur > pop.max_walk))[:, None]
    assert sel.any()
    assert not res.outings.success[sel].any()
    assert np.all(res.outings.reason[sel] == S.REASON["too_far"])
    # 家族の送迎がない日の住民像Dで、歩けない人も too_far
    selD = d.want & d.center & ~d.family_ok & ((pop.car == FAMILY) & (pop.spur > pop.max_walk))[:, None]
    assert np.all(res.outings.reason[selD] == S.REASON["too_far"])


def test_bus_walk_distance(run1) -> None:
    _, w, res = run1
    o = res.outings
    bus = o.mode == S.MODE["bus"]
    assert bus.any()
    rows = np.nonzero(bus)[0]
    assert np.allclose(o.walk_m[bus], 2 * w.pop.spur[rows])
    assert np.all(o.wait_min[bus] >= 0)


def test_frame(run1) -> None:
    _, w, res = run1
    df = res.outings.to_frame()
    assert len(df) == w.pop.n * 28
    assert set(df["mode"].unique()) <= set(S.MODES)
