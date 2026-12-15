"""段階5b：drt/tabu.py のテスト（SPEC 9.2節「タブーサーチ」、13章 test_tabu.py）。

設定は test_insertion.py と同じ（集落0 r=2,000、集落1 r=5,000、500 m/分、基本の停車1分、乗降0秒）。
"""
from __future__ import annotations

import numpy as np
import pytest

from drtsim.drt import insertion as IN
from drtsim.drt import requests as RQ
from drtsim.drt import schedule as SC
from drtsim.region import CENTER, Point, Region

G = Region(valley=np.array([0, 0]), r=np.array([2000.0, 5000.0]), n_valleys=1)
FLEET2 = SC.Fleet(n_vehicles=2, capacity=7, t_start=450.0, t_end=1170.0, speed=500.0,
                  stop_fixed=1.0, board=0.0, alight=0.0)


def _two() -> RQ.Requests:
    b = RQ.RequestBuilder(G, speed=500.0, time_window=10.0, mrt_a=1.3, mrt_b=10.0)
    b.add_pickup(Point(1, 0.0, 1), CENTER, t=470.0, agent=1)   # R0：集落1、直行10分
    b.add_pickup(Point(0, 0.0, 2), CENTER, t=480.0, agent=2)   # R1：集落0、直行4分
    return b.build()


def _start_split() -> IN.Dispatcher:
    """R0 を車両0、R1 を車両1 に入れた解（総距離 10,000 + 4,000 = 14,000m）から始める。"""
    d = IN.Dispatcher(_two(), G, FLEET2)
    d._set_route(0, [RQ.pick(0), RQ.drop(0)])
    d._set_route(1, [RQ.pick(1), RQ.drop(1)])
    d.vehicle_of[:] = [0, 1]
    assert d.total_distance() == pytest.approx(14000.0)
    return d


def test_spi_hand_example() -> None:
    # SPI の候補：
    #   R0 を車両1へ：外すと −10,000、R1 の経路に入れると +6,000 → −4,000
    #     最良の位置は (i=0, j=1)：R0乗 → R1乗 → R0降 → R1降（5,000+3,000+2,000+0+0 = 10,000）
    #   R1 を車両0へ：外すと −4,000、R0乗 と R0降 の間に入れると +0 → −4,000
    #   同点なので、先に調べる R0 の移動を選ぶ。総距離 10,000m
    d = _start_split()
    out = d.improve(tenure=10, max_iter=1, no_improve=100)
    assert out["spi"]["iters"] == 1
    assert d.total_distance() == pytest.approx(10000.0)
    assert d.route(0) == []
    assert d.route(1) == [RQ.pick(0), RQ.pick(1), RQ.drop(0), RQ.drop(1)]
    assert list(d.vehicle_of) == [1, 1]
    assert SC.evaluate(d.route(1), d.reqs, G, FLEET2)[0]


def test_phase_returns_to_its_best() -> None:
    # 反復を続けると、悪くなる移動も受け入れる（どの移動も空の車両へ出すことになり +4,000）。
    # 段階の終わりには最良（10,000m）に戻る
    d = _start_split()
    out = d.improve(tenure=1, max_iter=6, no_improve=100)
    cur = out["spi"]["current"]
    assert cur.max() > 10000.0 + 1          # 悪くなる移動を受け入れた
    assert d.total_distance() == pytest.approx(10000.0)
    assert out["spi"]["best"][-1] == pytest.approx(10000.0)


# ------------------------------------------------------------------ 全探索との比較


def _random_instance(seed: int, n_req: int = 18, n_veh: int = 3):
    rng = np.random.default_rng(seed)
    g = Region(valley=np.array([0, 0, 0, 1, 1, 2]), r=np.array([1500., 4000., 9000., 2500., 7000., 12000.]),
               n_valleys=3)
    fleet = SC.Fleet(n_vehicles=n_veh, capacity=3, t_start=450.0, t_end=1170.0, speed=500.0,
                     stop_fixed=0.5, board=3.17 / 60, alight=3.88 / 60)
    b = RQ.RequestBuilder(g, speed=500.0, time_window=10.0, mrt_a=1.3, mrt_b=10.0)
    for a in range(n_req):
        home = Point(int(rng.integers(6)), float(rng.choice([0.0, 300.0])), a)
        t = float(rng.uniform(460, 600))
        if rng.random() < 0.5:
            b.add_pickup(home, CENTER, t, a)
        else:
            b.add_dropoff(CENTER, home, t, a)
    reqs = b.build()
    d = IN.Dispatcher(reqs, g, fleet)
    for q in np.argsort(reqs.E_pu, kind="stable"):
        d.insert_one(int(q))
    return d


def _best_insert_brute(route, q, d):
    best = np.inf
    for i in range(len(route) + 1):
        for j in range(i, len(route) + 1):
            new = route[:i] + [2 * q] + route[i:j] + [2 * q + 1] + route[j:]
            ok, _, dist, _ = SC.evaluate(new, d.reqs, d.g, d.fleet)
            if ok:
                best = min(best, dist)
    return best


def _removed(route, q, d):
    new = [e for e in route if e // 2 != q]
    ok, _, dist, _ = SC.evaluate(new, d.reqs, d.g, d.fleet)
    return new, (dist if ok else np.inf)


@pytest.mark.parametrize("seed", range(4))
def test_first_spi_move_matches_brute_force(seed: int) -> None:
    d = _random_instance(seed)
    base = [SC.evaluate(d.route(v), d.reqs, d.g, d.fleet)[2] for v in range(d.V)]
    best = np.inf
    for q in np.nonzero(d.vehicle_of >= 0)[0]:
        u = int(d.vehicle_of[q])
        _, rem = _removed(d.route(u), q, d)
        for v in range(d.V):
            if v != u and not (len(d.route(u)) == 2 and len(d.route(v)) == 0):   # 番号が変わるだけの移動は除く
                best = min(best, rem - base[u] + _best_insert_brute(d.route(v), q, d) - base[v])
    start = d.total_distance()
    out = d.improve(tenure=10, max_iter=1, no_improve=100, phases=("spi",))
    assert out["spi"]["current"][1] == pytest.approx(start + best)


@pytest.mark.parametrize("seed", range(4))
def test_first_sbr_move_matches_brute_force(seed: int) -> None:
    d = _random_instance(seed)
    base = [SC.evaluate(d.route(v), d.reqs, d.g, d.fleet)[2] for v in range(d.V)]
    ids = np.nonzero(d.vehicle_of >= 0)[0]
    best = np.inf
    for a in ids:
        for b in ids:
            u, w = int(d.vehicle_of[a]), int(d.vehicle_of[b])
            if a >= b or u == w or (len(d.route(u)) == 2 and len(d.route(w)) == 2):
                continue
            ru, du = _removed(d.route(u), a, d)
            rw, dw = _removed(d.route(w), b, d)
            if np.isinf(du) or np.isinf(dw):
                continue
            best = min(best, _best_insert_brute(ru, b, d) - base[u] + _best_insert_brute(rw, a, d) - base[w])
    start = d.total_distance()
    out = d.improve(tenure=10, max_iter=1, no_improve=100, phases=("sbr",))
    if np.isinf(best):
        assert out["sbr"]["iters"] == 0
    else:
        assert out["sbr"]["current"][1] == pytest.approx(start + best)


@pytest.mark.parametrize("seed", range(4))
def test_tabu_keeps_feasibility_and_never_worse(seed: int) -> None:
    d = _random_instance(seed, n_req=24)
    assigned = set(np.nonzero(d.vehicle_of >= 0)[0])
    start = d.total_distance()
    out = d.improve(tenure=5, max_iter=60, no_improve=20)
    assert d.total_distance() <= start + 1e-6
    assert d.total_distance() == pytest.approx(out["sbr"]["best"][-1])
    assert set(np.nonzero(d.vehicle_of >= 0)[0]) == assigned
    for v in range(d.V):
        rt = d.route(v)
        assert SC.evaluate(rt, d.reqs, d.g, d.fleet)[0]
        assert all(d.vehicle_of[e // 2] == v for e in rt)
    assert sorted(e for v in range(d.V) for e in d.route(v)) == sorted(
        e for q in assigned for e in (2 * q, 2 * q + 1))
