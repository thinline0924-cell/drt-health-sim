"""段階5：combined.py と simulate.py の S1〜S3 のテスト（SPEC 9.3節、13章 test_combined.py）。

手で作った小さな町：幹線0 に集落0（r=2,000m）と集落1（r=5,000m、終点）。
路線バス 4便（7:00、10:20、13:40、17:00）、30km/h（500 m/分）。
  上り便 k は 集落1 を T_k、集落0 を T_k+6、中心部に T_k+10 に着く。下り便 m は 集落0 に T_m+4、集落1 に T_m+10。
DRT は 30km/h、運行 7:30〜19:30、時間枠10分、乗り継ぎの余裕5分、停車は params.yaml の値。
"""
from __future__ import annotations

import warnings

import numpy as np
import pytest

from drtsim import combined as CB
from drtsim import fixed_route as FR
from drtsim import simulate as S
from drtsim.demand import Desires
from drtsim.params import load_params
from drtsim.population import FAMILY, NONE, SELF, Population
from drtsim.region import Region

G = Region(valley=np.array([0, 0]), r=np.array([2000.0, 5000.0]), n_valleys=1)
TT = FR.Timetable.make(G, 4, 420.0, 1020.0, 500.0)


def _world(settlement, spur, dwell=30.0, t_dep=None, max_walk=500.0, can_book=True, car=NONE, ps=None):
    n = len(settlement)
    pop = Population(settlement=np.array(settlement), age_class=np.zeros(n, int), walk_speed=np.full(n, 60.0),
                     max_walk=np.full(n, float(max_walk)), car=np.full(n, car), can_book=np.full(n, can_book),
                     spur=np.array(spur, float), theta=np.ones(n), persona=np.array(["C"] * n))
    want = np.ones((n, 1), bool)
    t = np.full((n, 1), 540.0) if t_dep is None else np.array(t_dep, float).reshape(n, 1)
    des = Desires(want, want.copy(), t, float(dwell), np.zeros((n, 1), bool), np.zeros((n, 1)))
    ps = ps or load_params()
    return S.World(ps, 1, G, pop, des, TT)


def _run(world, scenario, n_vehicles=1):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return S.simulate(world.ps, scenario, 1, world, n_vehicles=n_vehicles)


def test_s2_plan_candidates() -> None:
    # 住民：集落0、枝道1,000m。DRTで停留所へ行ける最も早い時刻
    #   7:30 + (2,000+1,000)/500 + 1,000/500 + 5 = 450 + 6 + 2 + 5 = 463
    #   上り便0 は集落0 を 426 に通る → 使えない。上り便1（626）・2（826）は使える
    #   dwell 30：便1 → 中心部 630、660 以降の下り便は 820（便2）。便2 → 830、860 以降は 1020（便3）
    #   便3 は中心部に 1,030 着 → 1,060 以降の下り便がない
    w = _world([0], [1000.0])
    plan = CB.s2_plan(w.ps, TT, w.pop, np.array([0]), 30.0)
    assert plan.cands[0] == [(1, 2), (2, 3)]
    assert plan.status[0] == CB.ST_OK


def test_s2_arrives_at_stop_in_time() -> None:
    w = _world([0], [1000.0])
    res = _run(w, "S2")
    assert res.outings.success[0, 0]
    assert res.outings.mode[0, 0] == S.MODE["bus+drt"]
    assert res.outings.walk_m[0, 0] == 0.0
    out = res.trips[res.trips.leg == "out"].iloc[0]
    p_k = 420 + 200 * out.bus_up + 6                 # 上り便が集落0 を通る時刻
    assert out.bus_up == 1
    assert p_k - 5 - 10 - 1e-9 <= out.dropoff <= p_k - 5 + 1e-9   # 余裕5分を残して、時間枠の中で着く
    ret = res.trips[res.trips.leg == "ret"].iloc[0]
    assert ret.pickup >= 420 + 200 * ret.bus_down + 4 - 1e-9     # 下り便が着いてから乗る


def test_s2_falls_back_to_next_pair() -> None:
    # 予約B（集落1、枝道3,000m）が先に便1の組をとると、車両1台では予約A（集落0、枝道3,000m）の便1の行きは入らない。
    #   B：降車 [605, 615]、直行6分、MRT 17.8 → 乗車 [587.2, 609]
    #   A：降車 [611, 621]、乗車 [593.2, 615]
    #   B を停留所で降ろしてから A の住居へ：3,000+3,000 = 6,000m＝12分 → 早くても 617 頃で A の乗車の枠に遅れる
    #   A を先にすると、A を停留所へ降ろしてから B の住居へ 12分 → B の乗車の枠（609）に遅れる
    # → A は次の候補（便2・便3）で成立する
    w = _world([0, 1], [3000.0, 3000.0])
    res = _run(w, "S2")
    assert res.outings.success[:, 0].all()
    used = res.trips[res.trips.leg == "out"].set_index("agent_id").bus_up
    assert used[1] == 1 and used[0] == 2
    # A ひとりなら便1 で成立する
    alone = _run(_world([0], [3000.0]), "S2")
    assert alone.trips[alone.trips.leg == "out"].bus_up.iloc[0] == 1


def test_s2_no_feeder_time() -> None:
    # DRT の運行を 16:00 からにすると、どの便の組も送迎できない → no_feeder_time
    ps = load_params(overrides={"drt_shift_start": "16:00"})
    res = _run(_world([0], [1000.0], ps=ps), "S2")
    assert not res.outings.success[0, 0]
    assert res.outings.reason[0, 0] == S.REASON["no_feeder_time"]
    # 帰りの便がそもそもない（dwell が長い）→ no_return
    res = _run(_world([0], [1000.0], dwell=700.0), "S2")
    assert res.outings.reason[0, 0] == S.REASON["no_return"]


def test_s2_no_vehicle_gives_no_feeder() -> None:
    res = _run(_world([0], [1000.0]), "S2", n_vehicles=0)
    assert res.outings.reason[0, 0] == S.REASON["no_feeder"]


def test_s3_return_failure_cancels_outbound() -> None:
    # 運行の終わりを 19:00（1,140）にする。9:00 に出て dwell 600分
    #   帰り：t_ret = 540 + 6 + 600 = 1,146 > 1,140 → 帰りは入らない。行きも取り消す
    ps = load_params(overrides={"drt_shift_end": "19:00"})
    res = _run(_world([0], [1000.0], dwell=600.0, ps=ps), "S3")
    assert res.outings.reason[0, 0] == S.REASON["no_return_drt"]
    assert res.trips.empty
    assert res.vehicles.distance_m.sum() == 0.0


def test_s3_direct_trip() -> None:
    res = _run(_world([0], [1000.0], t_dep=[540.0]), "S3")
    assert res.outings.success[0, 0] and res.outings.mode[0, 0] == S.MODE["drt"]
    out = res.trips[res.trips.leg == "out"].iloc[0]
    assert 540 <= out.pickup <= 550
    assert out.direct_min == pytest.approx(6.0)


def test_walkable_people_use_bus_in_s2_s3() -> None:
    # 枝道 300m ≤ 歩ける距離 500m → S2・S3 でも路線バス。DRT の予約は作らない
    for sc in ["S2", "S3"]:
        res = _run(_world([0], [300.0]), sc)
        assert res.outings.mode[0, 0] == S.MODE["bus"]
        assert res.trips.empty
    # S1 では同じ人も DRT を使う
    res = _run(_world([0], [300.0]), "S1")
    assert res.outings.mode[0, 0] == S.MODE["drt"]


def test_cannot_book() -> None:
    for sc in ["S1", "S2", "S3"]:
        res = _run(_world([0], [1000.0], can_book=False), sc)
        assert res.outings.reason[0, 0] == S.REASON["cannot_book"]
        assert not res.outings.success[0, 0]


def test_private_modes_do_not_use_drt() -> None:
    res = _run(_world([0], [1000.0], car=SELF), "S1")
    assert res.outings.mode[0, 0] == S.MODE["car"] and res.trips.empty


# ------------------------------------------------------------------ 実際の町（小さくして）での V2・V3


@pytest.fixture(scope="module")
def small():
    ps = load_params(overrides={"population_total": 1500, "n_days": 3})
    return ps, S.build_world(ps, 1)


def test_v2_common_random_numbers(small) -> None:
    ps, _ = small
    worlds = [S.build_world(ps, 1) for _ in S.SCENARIOS]
    a = worlds[0]
    for w in worlds[1:]:
        assert a.pop.to_frame().equals(w.pop.to_frame())
        assert a.desires.to_frame().equals(w.desires.to_frame())
    # シナリオを走らせても世界は変わらない
    w = S.build_world(ps, 1)
    before = w.desires.to_frame()
    for sc in S.SCENARIOS:
        _run(w, sc, n_vehicles=2)
    assert before.equals(w.desires.to_frame())


def _drt_mask(res, world, scenario):
    _, public = S._private_and_local(world)
    return S.drt_users(world, scenario, public) & world.pop.can_book[:, None]


def test_v3a_ample_fleet_serves_everyone(small) -> None:
    ps, _ = small
    ps2 = ps.with_overrides({"vehicle_capacity": 50, "time_window_min": 120})
    w = S.build_world(ps2, 1)
    for sc in ["S1", "S3"]:
        res = _run(w, sc, n_vehicles=200)
        m = _drt_mask(res, w, sc)
        assert m.sum() > 0
        assert res.outings.success[m].all(), sc


def test_v3b_zero_vehicles(small) -> None:
    ps, w = small
    for sc in ["S1", "S2", "S3"]:
        res = _run(w, sc, n_vehicles=0)
        drt = (res.outings.mode == S.MODE["drt"]) | (res.outings.mode == S.MODE["bus+drt"])
        assert not drt.any()


def test_v3c_more_vehicles_not_worse_on_average(small) -> None:
    # 30回平均の検査は時間がかかるので、ここでは小さな町の3つの種で、台数を増やしたときの平均の成立数が下がらないことを見る
    ps, _ = small
    for sc in ["S2", "S3"]:
        totals = []
        for nv in [1, 3, 8]:
            tot = 0
            for seed in (1, 2, 3):
                w = S.build_world(ps, seed)
                res = _run(w, sc, n_vehicles=nv)
                tot += int(((res.outings.mode == S.MODE["drt"]) | (res.outings.mode == S.MODE["bus+drt"])).sum())
            totals.append(tot)
        assert totals == sorted(totals), (sc, totals)


def test_s2_s3_bus_users_match_s0(small) -> None:
    ps, w = small
    s0 = _run(w, "S0")
    for sc in ["S2", "S3"]:
        res = _run(w, sc, n_vehicles=2)
        bus = res.outings.mode == S.MODE["bus"]
        assert (s0.outings.mode[bus] == S.MODE["bus"]).all()
        assert np.array_equal(res.outings.wait_min[bus], s0.outings.wait_min[bus])


def test_auto_vehicles_formula(small) -> None:
    ps, _ = small
    info = S.auto_vehicles(ps, "S3", seeds=(1, 2))
    Rs = [S.expected_requests(S.build_world(ps, s), "S3") for s in (1, 2)]
    assert info["R"] == pytest.approx(np.mean(Rs))
    assert info["n_vehicles"] == int(np.ceil(info["R"] / 26.3))
    assert S.auto_vehicles(ps, "S2", seeds=(1, 2))["n_vehicles"] == info["n_vehicles"]   # S2 と S3 は同じ台数


def test_fleet_sweep_grid() -> None:
    # auto 32台、3倍 → 1, 2, 4, 8, 16, 24, …, 96
    assert S.fleet_sweep_grid(32, 3) == [1, 2, 4, 8] + list(range(16, 97, 8))
    # auto が8の倍数でないときも auto と上限を含む
    g = S.fleet_sweep_grid(13, 3)
    assert 13 in g and g[-1] == 39 and g[:4] == [1, 2, 4, 8]


def test_dispatch_settings_come_from_simulate_args() -> None:
    # 町は基本の設定で作り、配車の設定だけ変えて走らせる（段階5b の比較のため）
    ps = load_params(overrides={"population_total": 1500, "n_days": 2})
    w = S.build_world(ps, 1)
    a = _run_ps(ps.with_overrides({"dispatch_method": "insertion_only"}), w)
    b = _run_ps(ps.with_overrides({"dispatch_method": "insertion_tabu"}), w)
    assert "tabu" not in a.info["days"][0] and "tabu" in b.info["days"][0]


def _run_ps(ps, world):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return S.simulate(ps, "S3", 1, world, n_vehicles=3)
