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
