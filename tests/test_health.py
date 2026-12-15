"""health.py のテスト（SPEC 11章、13章 test_health.py）。段階4では外出日数と閉じこもりの部分。"""
from __future__ import annotations

import numpy as np

from drtsim import health as H


def test_closed_in_threshold() -> None:
    # 28日で外出3日 → 閉じこもり、4日 → そうでない
    success = np.zeros((2, 28), dtype=bool)
    success[0, :3] = True
    success[1, :4] = True
    n = H.outing_days(success)
    assert list(n) == [3, 4]
    assert list(H.closed_in(n)) == [True, False]


def test_frequency_bins() -> None:
    # 区分：n ≥ 22 毎日、8 ≤ n < 22 2〜3日に1回、4 ≤ n < 8 週1回程度、n < 4 ほとんどない（SPEC 10.2節）
    n = np.array([28, 22, 21, 8, 7, 4, 3, 0])
    bins = H.frequency_bin(n, {"daily": 22, "every_2_3_days": 8, "weekly": 4})
    assert list(bins) == ["daily", "daily", "every_2_3_days", "every_2_3_days", "weekly", "weekly", "rarely", "rarely"]
    shares = H.frequency_shares(n, {"daily": 22, "every_2_3_days": 8, "weekly": 4})
    assert shares == {"daily": 0.25, "every_2_3_days": 0.25, "weekly": 0.25, "rarely": 0.25}


def test_weekly_outings() -> None:
    assert H.weekly_outings(np.array([28, 4])).tolist() == [7.0, 1.0]


def test_center_days() -> None:
    # 中心部への外出日数：中心部への外出が成立した日だけ数える（集落内の外出は数えない）
    success = np.array([[True, True, True, False]])
    center = np.array([[True, False, True, True]])
    assert H.center_days(success, center).tolist() == [2]


# ------------------------------------------------------------------ 段階6：歩数・医療費・代表者

MODES = ["none", "car", "family", "bus", "drt", "bus+drt", "walk_local"]
PUB = (3, 4, 5)


def _steps(success, mode, walk_m, speed, persona, **kw):
    base = dict(steps_out=7000.0, steps_nonout=1717.0, steps_per_min=100.0, public_codes=PUB)
    base.update(kw)
    return H.daily_steps(np.array(success), np.array(mode), np.array(walk_m, float), np.array(speed, float),
                         np.array(persona), **base)


def test_steps_out_same_for_every_mode() -> None:
    # 外出日は手段によらず7,000歩。バスの日だけ徒歩の分を足す（往復600m、60m/分 → 10分 → 1,000歩）
    mode = [[1, 2, 3, 4, 5, 6, 0]]
    walk = [[0, 0, 600, 0, 0, 0, 0]]
    s = _steps([[True] * 6 + [False]], mode, walk, [60.0], ["B"])
    assert s.tolist() == [[7000, 7000, 8000, 7000, 7000, 7000, 1717]]


def test_steps_mean_s0_bus_baseline() -> None:
    # 公共交通（bus、drt、bus+drt）の日だけ W̄ を引く。車・集落内は引かない
    mode = [[3, 4, 5, 1, 6]]
    walk = [[600, 0, 0, 0, 0]]
    s = _steps([[True] * 5], mode, walk, [60.0], ["B"], access_baseline="mean_s0_bus", w_bar=500.0)
    assert s.tolist() == [[7500, 6500, 6500, 7000, 7000]]


def test_w_bar_from_s0_bus_days() -> None:
    success = np.array([[True, True, False], [True, False, False]])
    mode = np.array([[3, 1, 3], [3, 0, 0]])
    walk = np.array([[600.0, 0, 900], [300.0, 0, 0]])
    w = H.mean_bus_walk_steps(success, mode, walk, np.array([60.0, 60.0]), 100.0, 3)
    assert w == 750.0   # (1000 + 500) / 2。成立していない日は数えない


def test_steps_persona_c_override() -> None:
    # 住民像Cの外出日だけが指定の歩数になり、徒歩の加減もしない。外出しない日とほかの住民像は変わらない
    success = [[True, False], [True, True]]
    mode = [[3, 0], [3, 4]]
    walk = [[600, 0], [600, 0]]
    s = _steps(success, mode, walk, [60.0, 60.0], ["C", "B"], steps_out_persona_c=3000)
    assert s.tolist() == [[3000, 1717], [8000, 7000]]


def test_yearly_saving_formula() -> None:
    # (s_x − s_0) × 係数 × 365
    v = H.yearly_saving(np.array([2717.0, 1717.0]), np.array([1717.0, 2717.0]), 0.065)
    assert np.allclose(v, [1000 * 0.065 * 365, -1000 * 0.065 * 365])


def test_escaped_and_became() -> None:
    esc, bec = H.escaped_and_became(np.array([3, 3, 5, 5]), np.array([4, 2, 3, 6]))
    assert esc.tolist() == [True, False, False, False]
    assert bec.tolist() == [False, False, True, False]


def test_pick_representative_rules() -> None:
    n = np.array([10, 4, 6, 6, 8, 0])
    road = np.array([1000, 2000, 5000, 3000, 3000, 9999])
    # 候補 0〜4：外出日数の中央値6 → 2 と 3。道路距離の中央値3000 → 3
    assert H.pick_representative(np.arange(5), n, road) == 3
    # 道路距離も同じなら ID の小さい人
    road2 = np.array([1000, 2000, 3000, 3000, 3000, 0])
    assert H.pick_representative(np.arange(5), n, road2) == 2
