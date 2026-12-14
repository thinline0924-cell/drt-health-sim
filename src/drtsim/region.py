"""M1 仮想の町（SPEC 5章）。

中心部（節点0）から n_valleys 本の幹線（谷筋）が延び、集落は幹線の上に並ぶ木構造。
距離はこのファイルの `point_distance` に一か所にまとめ、固定路線と DRT の両方が使う。
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import NamedTuple

import numpy as np
from numba import njit

from .params import Params
from .rng import stream

CENTER_ID = -1   # 中心部の集落番号（PLAN 3章7）
NO_KEY = -1      # 住居でない地点（集落の地点＝停留所、中心部）


class Point(NamedTuple):
    """地点。settlement は集落番号（中心部は −1）、spur は集落の地点からの枝道の長さ（m）、
    key は住居なら住民ID、住居でなければ −1。"""

    settlement: int
    spur: float
    key: int


CENTER = Point(CENTER_ID, 0.0, NO_KEY)


@njit(cache=True)
def settlement_distance_nb(r: np.ndarray, valley: np.ndarray, s: int, t: int) -> float:
    if s == t:
        return 0.0
    if s < 0:
        return r[t]
    if t < 0:
        return r[s]
    if valley[s] == valley[t]:
        return abs(r[s] - r[t])
    return r[s] + r[t]


@njit(cache=True)
def point_distance(r: np.ndarray, valley: np.ndarray,
                   sa: int, spa: float, ka: int, sb: int, spb: float, kb: int) -> float:
    """二つの地点の道路距離（m）。SPEC 5.3節。"""
    if sa == sb:
        if ka == kb:
            return 0.0              # 同じ地点
        return spa + spb            # 同じ集落の別の地点
    return spa + settlement_distance_nb(r, valley, sa, sb) + spb


@dataclass(frozen=True)
class Region:
    valley: np.ndarray   # 集落ごとの幹線番号（int）
    r: np.ndarray        # 集落ごとの中心部からの道路距離（m）
    n_valleys: int

    @property
    def n_settlements(self) -> int:
        return len(self.r)

    def settlement_distance(self, s: int, t: int) -> float:
        return float(settlement_distance_nb(self.r, self.valley, int(s), int(t)))

    def distance(self, a: Point, b: Point) -> float:
        return float(point_distance(self.r, self.valley, int(a.settlement), float(a.spur), int(a.key),
                                    int(b.settlement), float(b.spur), int(b.key)))

    def valley_end(self, v: int) -> float | None:
        """幹線 v の最も遠い集落までの距離（m）。集落がなければ None（PLAN 3章5）。"""
        rs = self.r[self.valley == v]
        return float(rs.max()) if len(rs) else None


def _bins(ps: Params) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    bins = ps.get("dist_to_center_bins_km")          # m に変換済み
    r_min, r_max = ps.get("r_min_km"), ps.get("r_max_km")
    lows = np.array([b["low"] for b in bins], dtype=float)
    highs = np.array([r_max if b["high"] is None else b["high"] for b in bins], dtype=float)
    lows[0] = max(lows[0], r_min)                    # 中心部と同じ地点に集落を置かない
    shares = np.array([b["share"] for b in bins], dtype=float)
    return lows, highs, shares / shares.sum()        # 合計 0.992 を正規化


def build_region(ps: Params, master_seed: int) -> Region:
    n = int(ps.get("n_settlements"))
    n_valleys = int(ps.get("n_valleys"))
    lows, highs, probs = _bins(ps)
    cum = np.cumsum(probs)
    u_bin = stream(master_seed, "region", "bin").random(n)
    u_pos = stream(master_seed, "region", "pos").random(n)
    u_val = stream(master_seed, "region", "valley").random(n)
    k = np.minimum(np.searchsorted(cum, u_bin, side="right"), len(probs) - 1)
    r = lows[k] + u_pos * (highs[k] - lows[k])
    valley = np.minimum((u_val * n_valleys).astype(np.int64), n_valleys - 1)
    order = np.lexsort((r, valley))
    return Region(valley=valley[order], r=r[order], n_valleys=n_valleys)


def distance_table(g: Region, ps: Params) -> list[dict]:
    """集落の中心部までの距離の分布（設定の区間確率と比べる）。"""
    lows, highs, probs = _bins(ps)
    rows = []
    for lo, hi, p in zip(lows, highs, probs):
        inside = (g.r >= lo) & (g.r < hi) if hi < highs[-1] else (g.r >= lo) & (g.r <= hi)
        rows.append({"low_km": lo / 1000, "high_km": hi / 1000, "target": float(p),
                     "count": int(inside.sum()), "actual": float(inside.mean())})
    return rows
