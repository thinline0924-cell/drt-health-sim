"""段階5：drt/requests.py と drt/schedule.py のテスト（SPEC 9.2節、13章 test_schedule.py）。

手計算の共通の設定：
  幹線0 に集落0（r=2,000m）と集落1（r=5,000m）。車の速さ 500 m/分（30km/h）。
  車1台、定員7、運行 7:30（450分）〜 19:30（1,170分）。
  停車の時間は分かりやすくするため、基本 1分、乗る・降りる 0秒とする（停車の式の検査は別のテスト）。
"""
from __future__ import annotations

import numpy as np
import pytest

from drtsim.drt import requests as RQ
from drtsim.drt import schedule as SC
from drtsim.region import CENTER, Point, Region

G = Region(valley=np.array([0, 0]), r=np.array([2000.0, 5000.0]), n_valleys=1)
FLEET = SC.Fleet(n_vehicles=1, capacity=7, t_start=450.0, t_end=1170.0, speed=500.0,
                 stop_fixed=1.0, board=0.0, alight=0.0)
HOME_A = Point(0, 500.0, 10)   # 集落0、枝道500m
HOME_B = Point(1, 0.0, 11)     # 集落1、枝道0m


def _two_requests(mrt_b: float | None = None) -> RQ.Requests:
    b = RQ.RequestBuilder(G, speed=500.0, time_window=10.0, mrt_a=1.3, mrt_b=10.0)
    # 予約A：住居A → 中心部、乗車指定 8:00（480分）
    #   直行 (500 + 2,000)/500 = 5分、MRT = 1.3×5 + 10 = 16.5分
    #   乗車 [480, 490]、降車 [485, 496.5]
    b.add_pickup(HOME_A, CENTER, t=480.0, agent=10)
    # 予約B：住居B → 中心部、乗車指定 7:50（470分）
    #   直行 5,000/500 = 10分、MRT = 1.3×10 + 10 = 23分
    #   乗車 [470, 480]、降車 [480, 493]
    b.add_pickup(HOME_B, CENTER, t=470.0, agent=11)
    reqs = b.build()
    if mrt_b is not None:
        reqs.mrt[1] = mrt_b
    return reqs


def test_pickup_request_windows() -> None:
    r = _two_requests()
    assert r.direct[0] == pytest.approx(5.0) and r.mrt[0] == pytest.approx(16.5)
    assert (r.E_pu[0], r.L_pu[0], r.E_do[0], r.L_do[0]) == pytest.approx((480, 490, 485, 506.5))
    assert (r.E_pu[1], r.L_pu[1], r.E_do[1], r.L_do[1]) == pytest.approx((470, 480, 480, 503))


def test_dropoff_request_windows() -> None:
    # 降車指定：t = 600、時間枠 10、直行 5分、MRT 16.5分
    #   降車 [600 − 10, 600] = [590, 600]
    #   乗車 [590 − 16.5, 600 − 5] = [573.5, 595]（SPEC 9.2節、12/17 の式）
    b = RQ.RequestBuilder(G, speed=500.0, time_window=10.0, mrt_a=1.3, mrt_b=10.0)
    b.add_dropoff(HOME_A, CENTER, t=600.0, agent=10)
    r = b.build()
    assert (r.E_do[0], r.L_do[0]) == pytest.approx((590.0, 600.0))
    assert (r.E_pu[0], r.L_pu[0]) == pytest.approx((573.5, 595.0))


def test_two_requests_hand_times() -> None:
    # 経路：車庫 → B乗 → A乗 → A降 → B降 → 車庫
    #   車庫（中心部）を 450 に出る。
    #   B乗：5,000m＝10分 → 着 460、時間枠の開始 470 まで待つ → 開始 470、停車1分 → 出発 471
    #   A乗：|5,000−2,000| + 500 = 3,500m＝7分 → 着 478、480 まで待つ → 開始 480 → 出発 481
    #   A降：2,500m＝5分 → 着 486（降車の枠 [485, 496.5] の中）→ 出発 487。A の乗車時間 486−481 = 5 ≤ 16.5
    #   B降：同じ地点（0m）→ 着 487、開始 487 ≤ 493。同じ地点なので基本の停車時間は数えない → 出発 487
    #        B の乗車時間 487 − 471 = 16 ≤ 23
    #   車庫：0m → 487 ≤ 1,170
    #   総距離 5,000 + 3,500 + 2,500 + 0 + 0 = 11,000m、総移動時間 22分
    r = _two_requests()
    route = [RQ.pick(1), RQ.pick(0), RQ.drop(0), RQ.drop(1)]
    ok, total_time, total_dist, times = SC.evaluate(route, r, G, FLEET)
    assert ok
    assert total_dist == pytest.approx(11000.0)
    assert total_time == pytest.approx(22.0)
    assert times["start"] == pytest.approx([470, 480, 486, 487])
    assert times["depart"] == pytest.approx([471, 481, 487, 487])
    assert times["wait"] == pytest.approx([10, 2, 0, 0])    # 時間枠の開始まで待った時間
    assert times["back"] == pytest.approx(487.0)


def test_capacity_violation() -> None:
    r = _two_requests()
    route = [RQ.pick(1), RQ.pick(0), RQ.drop(0), RQ.drop(1)]
    fleet1 = SC.Fleet(**{**FLEET.__dict__, "capacity": 1})
    assert not SC.evaluate(route, r, G, fleet1)[0]


def test_time_window_violation() -> None:
    r = _two_requests()
    r.L_pu[0] = 479.0           # A の乗車の枠の終わりを 479 にすると、着 478 → 待ち 480 は不可
    r.E_pu[0] = 470.0
    route = [RQ.pick(1), RQ.pick(0), RQ.drop(0), RQ.drop(1)]
    # E を 470 にしたので A は 478 に開始できる → 実行可能になる。枠の終わりを 477 にすると不可
    assert SC.evaluate(route, r, G, FLEET)[0]
    r.L_pu[0] = 477.0
    assert not SC.evaluate(route, r, G, FLEET)[0]


def test_mrt_violation() -> None:
    # B の乗車時間は 16分。MRT を 15分にすると違反
    r = _two_requests(mrt_b=15.0)
    route = [RQ.pick(1), RQ.pick(0), RQ.drop(0), RQ.drop(1)]
    assert not SC.evaluate(route, r, G, FLEET)[0]


def test_drop_before_pick_is_infeasible() -> None:
    r = _two_requests()
    assert not SC.evaluate([RQ.drop(0), RQ.pick(0)], r, G, FLEET)[0]


def test_shift_end_violation() -> None:
    r = _two_requests()
    fleet = SC.Fleet(**{**FLEET.__dict__, "t_end": 486.0})
    route = [RQ.pick(1), RQ.pick(0), RQ.drop(0), RQ.drop(1)]
    assert not SC.evaluate(route, r, G, fleet)[0]


def test_stop_time_formula() -> None:
    # 停車1回 = 30秒 + 乗る人数 × 3.17秒 + 降りる人数 × 3.88秒（SPEC 9.2節）
    # 予約B だけ：B乗 開始 470 → 出発 470 + (30 + 3.17)/60
    fleet = SC.Fleet(**{**FLEET.__dict__, "stop_fixed": 0.5, "board": 3.17 / 60, "alight": 3.88 / 60})
    r = _two_requests()
    ok, _, _, times = SC.evaluate([RQ.pick(1), RQ.drop(1)], r, G, fleet)
    assert ok
    assert times["depart"][0] == pytest.approx(470 + (30 + 3.17) / 60)
    # B降：着 = 出発 + 10分。停車 = (30 + 3.88)/60
    assert times["depart"][1] == pytest.approx(times["start"][1] + (30 + 3.88) / 60)


def test_per_event_stop_time() -> None:
    # stop_fixed_mode = per_event：同じ地点（中心部）で続けて降りても、基本の1分を毎回数える
    #   A降 出発 487、B降 着 487 → 出発 488（同じ地点でも1分）。B の乗車時間 488−1−471 = 16（降車の開始 487）
    r = _two_requests()
    fleet = SC.Fleet(**{**FLEET.__dict__, "share_stop": False})
    ok, _, _, times = SC.evaluate([RQ.pick(1), RQ.pick(0), RQ.drop(0), RQ.drop(1)], r, G, fleet)
    assert ok
    assert times["depart"] == pytest.approx([471, 481, 487, 488])
