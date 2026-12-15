"""M8 歩数・閉じこもり・医療費（SPEC 11章）。後処理。

交通の計算（simulate.py まで）とは混ぜない。外出の記録（success など）だけを読む。
段階4では外出日数と閉じこもりの部分を実装する（歩数・医療費は段階6）。
"""
from __future__ import annotations

import numpy as np

BIN_ORDER = ["daily", "every_2_3_days", "weekly", "rarely"]
BIN_LABELS = {"daily": "毎日1回以上", "every_2_3_days": "2〜3日に1回", "weekly": "週1回程度", "rarely": "ほとんどない"}
CLOSED_IN_DAYS = 4   # 28日で外出日が4日未満（週1回未満）を閉じこもりとする（SPEC 3章）


def outing_days(success: np.ndarray) -> np.ndarray:
    """住民ごとの外出日数（1日に外出は最大1回なので、成立した日の数）。"""
    return success.sum(axis=1)


def center_days(success: np.ndarray, center: np.ndarray) -> np.ndarray:
    """中心部への外出日数（中心部への外出が成立した日。SPEC 11.2節、第8版の副指標）。"""
    return (success & center).sum(axis=1)


def closed_in(n_days_out: np.ndarray) -> np.ndarray:
    return n_days_out < CLOSED_IN_DAYS


def weekly_outings(n_days_out: np.ndarray, n_days: int = 28) -> np.ndarray:
    return n_days_out / (n_days / 7.0)


def frequency_bin(n: np.ndarray, thresholds: dict[str, int]) -> np.ndarray:
    out = np.full(len(n), "rarely", dtype=object)
    out[n >= thresholds["weekly"]] = "weekly"
    out[n >= thresholds["every_2_3_days"]] = "every_2_3_days"
    out[n >= thresholds["daily"]] = "daily"
    return out


def frequency_shares(n: np.ndarray, thresholds: dict[str, int]) -> dict[str, float]:
    b = frequency_bin(np.asarray(n), thresholds)
    return {k: float(np.mean(b == k)) for k in BIN_ORDER}
