"""段階5：drt/insertion.py のテスト（SPEC 9.2節、13章 test_insertion.py）。

設定は test_schedule.py と同じ（集落0 r=2,000、集落1 r=5,000、500 m/分、基本の停車1分、乗降0秒）。
予約はすべて住居（枝道0m）→ 中心部の乗車指定。
  R0：集落1、7:50（470）。直行10分、MRT 23分
  R1：集落0、8:00（480）。直行 4分、MRT 15.2分
  R2：集落0、11:40（700）。直行 4分、MRT 15.2分
"""
from __future__ import annotations

import numpy as np
import pytest

from drtsim.drt import insertion as IN
from drtsim.drt import requests as RQ
from drtsim.drt import schedule as SC
from drtsim.region import CENTER, Point, Region

G = Region(valley=np.array([0, 0]), r=np.array([2000.0, 5000.0]), n_valleys=1)
FLEET = SC.Fleet(n_vehicles=1, capacity=7, t_start=450.0, t_end=1170.0, speed=500.0,
                 stop_fixed=1.0, board=0.0, alight=0.0)


def _reqs() -> RQ.Requests:
    b = RQ.RequestBuilder(G, speed=500.0, time_window=10.0, mrt_a=1.3, mrt_b=10.0)
    b.add_pickup(Point(1, 0.0, 1), CENTER, t=470.0, agent=1)   # R0
    b.add_pickup(Point(0, 0.0, 2), CENTER, t=480.0, agent=2)   # R1
    b.add_pickup(Point(0, 0.0, 3), CENTER, t=700.0, agent=3)   # R2
    return b.build()


def test_three_requests_hand_example() -> None:
    d = IN.Dispatcher(_reqs(), G, FLEET)
    # R0：空の車 → 車庫→R0乗→R0降→車庫。増分 5,000 + 5,000 + 0 = 10,000m
    assert d.insert_one(0)
    # R1：候補のうち増分が最小なのは R0乗 と R0降 の間に入れる形（増分 0）。
    #   (i=1, j=1)：R0乗→R1乗→R1降→R0降　3,000 + 2,000 + 0 − 5,000 = 0
    #   (i=1, j=2)：R0乗→R1乗→R0降→R1降　も増分 0 だが、先に見つかった (i=1, j=1) を選ぶ
    #   時刻：R0乗 開始470 出発471、R1乗 着477 開始480 出発481、R1降 着485 出発486、R0降 着486（≤493、乗車 15 ≤ 23）
    assert d.insert_one(1)
    assert d.route(0) == [RQ.pick(0), RQ.pick(1), RQ.drop(1), RQ.drop(0)]
    # R2：最後に足す。中心部 → 集落0 → 中心部で増分 4,000m
    assert d.insert_one(2)
    assert d.route(0) == [RQ.pick(0), RQ.pick(1), RQ.drop(1), RQ.drop(0), RQ.pick(2), RQ.drop(2)]
    # 総距離：5,000 + 3,000 + 2,000 + 0 + 2,000 + 2,000 + 0 = 14,000m
    assert d.total_distance() == pytest.approx(14000.0)
    ok, *_ = SC.evaluate(d.route(0), d.reqs, G, FLEET)
    assert ok


def test_pair_return_failure_cancels_outbound() -> None:
    b = RQ.RequestBuilder(G, speed=500.0, time_window=10.0, mrt_a=1.3, mrt_b=10.0)
    out = b.add_pickup(Point(0, 0.0, 5), CENTER, t=480.0, agent=5)
    ret = b.add_pickup(CENTER, Point(0, 0.0, 5), t=1200.0, agent=5)   # 運行の終わり（1,170）より後 → 入らない
    d = IN.Dispatcher(b.build(), G, FLEET)
    status = d.insert_pair(out, ret)
    assert status == IN.NO_RETURN_DRT
    assert d.route(0) == []
    assert d.vehicle_of[out] == -1 and d.vehicle_of[ret] == -1


def test_pair_outbound_failure() -> None:
    b = RQ.RequestBuilder(G, speed=500.0, time_window=10.0, mrt_a=1.3, mrt_b=10.0)
    out = b.add_pickup(Point(1, 0.0, 6), CENTER, t=448.0, agent=6)   # 車庫を 450 に出て着くのは 460。枠 [448, 458] に間に合わない
    ret = b.add_pickup(CENTER, Point(1, 0.0, 6), t=700.0, agent=6)
    d = IN.Dispatcher(b.build(), G, FLEET)
    assert d.insert_pair(out, ret) == IN.NO_DRT
    assert d.route(0) == []


def test_zero_vehicles() -> None:
    fleet0 = SC.Fleet(**{**FLEET.__dict__, "n_vehicles": 0})
    d = IN.Dispatcher(_reqs(), G, fleet0)
    assert not d.insert_one(0)


def test_vehicle_tie_goes_to_smaller_number() -> None:
    fleet2 = SC.Fleet(**{**FLEET.__dict__, "n_vehicles": 2})
    d = IN.Dispatcher(_reqs(), G, fleet2)
    assert d.insert_one(0)
    assert d.vehicle_of[0] == 0


def _brute_insert(d: IN.Dispatcher, q: int) -> bool:
    """すべての車両・位置を evaluate で調べる遅い挿入（速い計算の検査用）。"""
    best, choice = np.inf, None
    for v in range(d.V):
        rt = d.route(v)
        base = SC.evaluate(rt, d.reqs, d.g, d.fleet)[2]
        for i in range(len(rt) + 1):
            for j in range(i, len(rt) + 1):
                new = rt[:i] + [2 * q] + rt[i:j] + [2 * q + 1] + rt[j:]
                ok, _, dist, _ = SC.evaluate(new, d.reqs, d.g, d.fleet)
                if ok and dist - base < best - IN.TIE:
                    best, choice = dist - base, (v, new)
    if choice is None:
        return False
    d._set_route(choice[0], choice[1])
    d.vehicle_of[q] = choice[0]
    return True


@pytest.mark.parametrize("tw", [10.0, 30.0])
@pytest.mark.parametrize("share", [True, False])
@pytest.mark.parametrize("seed", range(10))
def test_fast_insertion_matches_brute_force(seed: int, share: bool, tw: float) -> None:
    # 時間枠 30分は、降車の枠の終わり（LPT＋MRT）が乗車時間の上限より緩くなり、
    # 同じ停留所の相乗りで後ろの乗車が早まったときの乗車時間の超過を確かめる（12/17 の不具合）
    rng = np.random.default_rng(seed)
    g = Region(valley=np.array([0, 0, 0, 1, 1, 2]), r=np.array([1500., 4000., 9000., 2500., 7000., 12000.]), n_valleys=3)
    fleet = SC.Fleet(n_vehicles=2, capacity=3, t_start=450.0, t_end=1170.0, speed=500.0,
                     stop_fixed=0.5, board=3.17 / 60, alight=3.88 / 60, share_stop=share)
    b = RQ.RequestBuilder(g, speed=500.0, time_window=tw, mrt_a=1.3, mrt_b=10.0)
    for a in range(25):
        home = Point(int(rng.integers(6)), float(rng.choice([0.0, 300.0])), a)
        stop = Point(home.settlement, 0.0, -1)
        t = float(rng.uniform(460, 620))
        far = CENTER if rng.random() < 0.7 else stop
        if rng.random() < 0.5:
            b.add_pickup(home, far, t, a)
        elif rng.random() < 0.5:
            b.add_dropoff(home, far, t, a)
        else:
            b.add_pickup(far, home, t, a)       # 帰り（中心部・停留所で乗る）
    reqs = b.build()
    fast, slow = IN.Dispatcher(reqs, g, fleet), IN.Dispatcher(reqs, g, fleet)
    order = np.argsort(reqs.E_pu, kind="stable")
    for q in order:
        assert fast.insert_one(int(q)) == _brute_insert(slow, int(q))
        assert [fast.route(v) for v in range(2)] == [slow.route(v) for v in range(2)]
    assert fast.total_distance() == pytest.approx(slow.total_distance())


def test_shared_stop_earlier_pickup_respects_mrt() -> None:
    """同じ停留所の相乗りで後ろの乗車が早まり、乗車時間が上限を超える挿入を断る（12/17 の不具合）。

    停車の固定1分、乗降0秒、相乗りの固定時間は最初の1回だけ。
      B：中心部 → 集落1の住居、乗車指定 t=500。直行10分、MRT 23分、降車の枠の終わり 510＋23 = 533
      C：集落0の住居 → 集落1の住居（B と同じ地点）、乗車指定 t=516.5
      元の経路：車庫(中心部) → B乗（開始500、出発501）→ C乗（着505、開始516.5、出発517.5）→ B降（着523.5）→ C降
        B の乗車時間 523.5 − 501 = 22.5 ≤ 23
      D：集落0の住居 → 中心部、乗車指定 t=450（降車の枠の終わり 460＋15.2 = 475.2）→ B乗の前にしか入らない
        D降を中心部で B乗の直前に入れると、B乗は D降と同じ地点なので固定時間が省かれ、出発が 500 に早まる
        → B の乗車時間 23.5 > 23 で実行不可能。B降の時刻は C乗の待ちで決まるので変わらない
    """
    fleet = SC.Fleet(n_vehicles=1, capacity=7, t_start=450.0, t_end=1170.0, speed=500.0,
                     stop_fixed=1.0, board=0.0, alight=0.0, share_stop=True)
    b = RQ.RequestBuilder(G, speed=500.0, time_window=10.0, mrt_a=1.3, mrt_b=10.0)
    qb = b.add_pickup(CENTER, Point(1, 0.0, 2), t=500.0, agent=2)
    qc = b.add_pickup(Point(0, 0.0, 3), Point(1, 0.0, 2), t=516.5, agent=3)
    qd = b.add_pickup(Point(0, 0.0, 4), CENTER, t=450.0, agent=4)
    reqs = b.build()
    assert reqs.L_do[qb] == pytest.approx(533.0)
    d = IN.Dispatcher(reqs, G, fleet)
    d._set_route(0, [RQ.pick(qb), RQ.pick(qc), RQ.drop(qb), RQ.drop(qc)])
    d.vehicle_of[qb] = d.vehicle_of[qc] = 0
    assert d.start[0, 2] - d.dep[0, 0] == pytest.approx(22.5)
    ok, *_ = SC.evaluate([RQ.pick(qd), RQ.drop(qd), RQ.pick(qb), RQ.pick(qc), RQ.drop(qb), RQ.drop(qc)],
                         reqs, G, fleet)
    assert not ok
    assert not d.insert_one(qd)
    assert d.route(0) == [RQ.pick(qb), RQ.pick(qc), RQ.drop(qb), RQ.drop(qc)]


def test_purge_stale_numba_cache(tmp_path):
    """numba を使うファイルが変わったら、保存されたコンパイル結果を消す（別ファイルの関数の古い中身が残らない）。"""
    import drtsim
    d = tmp_path / "__pycache__"
    d.mkdir()
    (d / "tabu._ins-80.py312.nbi").write_bytes(b"x")
    (d / "tabu._ins-80.py312.1.nbc").write_bytes(b"x")
    assert drtsim.purge_stale_numba_cache((d,), "aaa")
    assert not list(d.glob("*.nb*"))
    (d / "tabu._ins-80.py312.nbi").write_bytes(b"x")
    assert not drtsim.purge_stale_numba_cache((d,), "aaa")      # 変わっていなければ消さない
    assert (d / "tabu._ins-80.py312.nbi").exists()
    assert drtsim.purge_stale_numba_cache((d,), "bbb")


def test_tabu_insert_uses_current_feasibility() -> None:
    """タブーサーチの挿入（tabu._ins）も、上の例の実行不可能な挿入を断る（12/18：古いコンパイル結果の不具合）。"""
    from drtsim.drt import tabu as TB
    fleet = SC.Fleet(n_vehicles=1, capacity=7, t_start=450.0, t_end=1170.0, speed=500.0,
                     stop_fixed=1.0, board=0.0, alight=0.0, share_stop=True)
    b = RQ.RequestBuilder(G, speed=500.0, time_window=10.0, mrt_a=1.3, mrt_b=10.0)
    qb = b.add_pickup(CENTER, Point(1, 0.0, 2), t=500.0, agent=2)
    qc = b.add_pickup(Point(0, 0.0, 3), Point(1, 0.0, 2), t=516.5, agent=3)
    qd = b.add_pickup(Point(0, 0.0, 4), CENTER, t=450.0, agent=4)
    d = IN.Dispatcher(b.build(), G, fleet)
    d._set_route(0, [RQ.pick(qb), RQ.pick(qc), RQ.drop(qb), RQ.drop(qc)])
    geo, prm = d._ctx()
    _, i, _, _ = TB._ins(qd, d.routes[0], d.lens[0], d.dep[0], d.load[0], d.slack[0], d.pdep, geo, prm,
                         d._tmp, d._stamp, d._sid)
    assert i == -1


def _audit_instance(seed: int, tw: float, share: bool):
    """12/18 監査の乱数の例（相乗りで元の停車が早く出る場面を含む）。"""
    rng = np.random.default_rng(seed)
    cap = int(np.random.default_rng(seed).choice([1, 2, 3, 7]))
    g = Region(valley=np.array([0, 0, 1, 1]), r=np.array([1000., 3000., 1500., 4000.]), n_valleys=2)
    fleet = SC.Fleet(n_vehicles=3, capacity=cap, t_start=450., t_end=450. + rng.uniform(120, 400), speed=500.,
                     stop_fixed=rng.choice([0.5, 1.0, 2.0]), board=rng.choice([0., 0.05]),
                     alight=rng.choice([0., 0.07]), share_stop=share)
    b = RQ.RequestBuilder(g, speed=500., time_window=tw, mrt_a=1.3, mrt_b=rng.choice([2., 10.]))
    pts = []
    for _ in range(20):
        s = int(rng.integers(4))
        kk = int(rng.integers(0, 3))
        pts.append(Point(s, [0.0, 100.0, 300.0][kk], 10 * s + kk))
    for k in range(20):
        h = pts[k]
        kind = rng.random()
        o, d = (h, CENTER) if rng.random() < 0.5 else (CENTER, h)
        if rng.random() < 0.3:
            o, d = h, Point(h.settlement, 0.0, -1)
        t = 450 + rng.uniform(0, 60)
        if kind < 0.5:
            b.add_pickup(o, d, t, k)
        else:
            b.add_dropoff(o, d, t + 15, k)
    return g, fleet, b.build()


@pytest.mark.parametrize("seed", [143, 453])
def test_insertion_matches_brute_force_when_shared_stop_departs_earlier(seed: int) -> None:
    """挿入で元の停車が早く出る場合も、全部を調べたときと同じ最良の増分になる（12/18 監査 F1）。"""
    g, fleet, reqs = _audit_instance(seed, 5.0, True)
    fast, slow = IN.Dispatcher(reqs, g, fleet), IN.Dispatcher(reqs, g, fleet)
    for q in range(reqs.n):
        assert fast.insert_one(q) == _brute_insert(slow, q)
        assert [fast.route(v) for v in range(3)] == [slow.route(v) for v in range(3)]
