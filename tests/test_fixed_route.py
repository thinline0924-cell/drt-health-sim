"""段階4：fixed_route.py のテスト（SPEC 9.1節、13章 test_fixed_route.py）。

手計算の共通の設定：
  幹線0 に集落0（r=2,000m）と集落1（r=5,000m）。終点は集落1（5,000m）。
  バスの速さ 30km/h = 500 m/分。便数4、始発 7:00（420分）、最終 17:00（1,020分）。
  便の出発時刻 T = 420, 620, 820, 1,020（間隔 (1,020−420)/3 = 200分）。
  集落0 の停留所を上り便 k が通る時刻 p_k = T_k + (5,000−2,000)/500 = T_k + 6
  上り便 k が中心部に着く時刻   a_k = T_k + 5,000/500 = T_k + 10
  下り便 m が集落0 に着く時刻     T_m + 2,000/500 = T_m + 4
"""
from __future__ import annotations

import numpy as np
import pytest

from drtsim import fixed_route as FR
from drtsim.region import Region


def _tt(trips: int = 4) -> tuple[Region, FR.Timetable]:
    g = Region(valley=np.array([0, 0]), r=np.array([2000.0, 5000.0]), n_valleys=1)
    tt = FR.Timetable.make(g, trips_per_day=trips, first_dep=420.0, last_dep=1020.0, speed=500.0)
    return g, tt


def test_departure_times() -> None:
    _, tt = _tt()
    assert np.allclose(tt.T, [420, 620, 820, 1020])
    _, tt1 = _tt(1)
    assert np.allclose(tt1.T, [420])


def test_earliest_pair_is_chosen() -> None:
    _, tt = _tt()
    res = FR.choose_pairs(tt, settlement=np.array([0]), dwell=179.0)
    # 上り便0：a_0 = 430、430+179 = 609 → 609 以降の最初の下り便は 620（便1）
    assert res.ok[0] and res.k[0] == 0 and res.m[0] == 1
    assert res.p[0] == pytest.approx(426.0)
    assert res.center_wait[0] == pytest.approx(620 - 609)   # 中心部での待ち 11分
    assert res.back_at_stop[0] == pytest.approx(624.0)      # 620 + 4
    # 乗車時間：行き a−p = 4分、帰り 2,000/500 = 4分
    assert res.ride[0] == pytest.approx(8.0)


def test_trip_without_return_is_skipped() -> None:
    _, tt = _tt()
    # 上り便を p_k ≥ 620 に限る（S2 で使う条件）。dwell=250 分：
    #   便1：a=630、630+250=880 → 下り便 1,020（便3）があるので成立
    res = FR.choose_pairs(tt, np.array([0]), dwell=250.0, min_p=np.array([620.0]))
    assert res.ok[0] and res.k[0] == 1 and res.m[0] == 3
    #   p_k ≥ 800 に限ると便2・3 だけ。便2：a=830+250=1,080 > 1,020 で帰りがない。
    #   最終便3 も帰りがない → 不成立（no_return）
    res2 = FR.choose_pairs(tt, np.array([0]), dwell=250.0, min_p=np.array([800.0]))
    assert not res2.ok[0]


def test_two_trips_late_trip_has_no_return() -> None:
    # 便を2本にした設定（SPEC 13章）：T = 420, 1,020。集落0 では
    #   便0：p=426、a=430、430+179=609 → 下り便 1,020 で帰れる（待ち 411分）
    #   便1：p=1,026、a=1,030 → 帰りの便がない
    # 早い便の組（便0, 便1）が選ばれる
    _, tt = _tt(2)
    res = FR.choose_pairs(tt, np.array([0]), dwell=179.0)
    assert res.ok[0] and res.k[0] == 0 and res.m[0] == 1
    assert res.center_wait[0] == pytest.approx(1020 - 609)
    # 遅い上り便に限ると帰りがない → 不成立
    res2 = FR.choose_pairs(tt, np.array([0]), dwell=179.0, min_p=np.array([1000.0]))
    assert not res2.ok[0]


def test_no_return_at_all() -> None:
    _, tt = _tt()
    res = FR.choose_pairs(tt, np.array([0]), dwell=700.0)
    # a_0 + 700 = 1,130 > 1,020 → どの便にも帰りがない
    assert not res.ok[0]


def test_judge_s0_reasons() -> None:
    g, tt = _tt()
    spur = np.array([300.0, 600.0, 300.0])
    max_walk = np.array([500.0, 500.0, 300.0])
    res = FR.judge_bus(tt, settlement=np.array([0, 0, 1]), spur=spur, max_walk=max_walk, dwell=179.0)
    # 1人目：300 ≤ 500 → 成立、徒歩の往復 600m
    assert res.reason[0] == FR.OK and res.walk_m[0] == pytest.approx(600.0)
    # 2人目：600 > 500 → too_far
    assert res.reason[1] == FR.TOO_FAR
    # 3人目：境界（300 ≤ 300）は歩ける。集落1（終点）：p_0 = 420、a_0 = 430 → 620 で帰る
    assert res.reason[2] == FR.OK
    assert res.p[2] == pytest.approx(420.0)


def test_valley_without_settlements_has_no_route() -> None:
    g = Region(valley=np.array([0]), r=np.array([2000.0]), n_valleys=2)
    tt = FR.Timetable.make(g, 4, 420.0, 1020.0, 500.0)
    assert np.isnan(tt.end[1]) and tt.end[0] == pytest.approx(2000.0)
