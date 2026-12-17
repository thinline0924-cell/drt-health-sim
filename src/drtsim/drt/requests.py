"""M5 DRT の予約と時間枠（SPEC 9.2節「予約と時間枠」）。

予約 r は片道1回の乗車。停車は二つあり、番号 2r が乗車、2r+1 が降車。
時刻はすべて分、距離は m。
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from ..region import Point, Region

PICKUP_SPEC, DROPOFF_SPEC = 0, 1   # 乗車指定・降車指定


def pick(r: int) -> int:
    return 2 * int(r)


def drop(r: int) -> int:
    return 2 * int(r) + 1


@dataclass
class Requests:
    """予約の配列（予約ごと）と、停車の配列（停車ごと、長さは予約の2倍）。"""
    agent: np.ndarray      # 住民ID
    kind: np.ndarray       # PICKUP_SPEC / DROPOFF_SPEC
    t: np.ndarray          # 希望時刻（乗車指定なら乗車、降車指定なら降車）
    direct: np.ndarray     # 直行の乗車時間 DRT（分）
    mrt: np.ndarray        # 最大乗車時間 MRT（分）
    E_pu: np.ndarray
    L_pu: np.ndarray
    E_do: np.ndarray
    L_do: np.ndarray
    # 停車ごと
    ev_settlement: np.ndarray
    ev_spur: np.ndarray
    ev_key: np.ndarray

    @property
    def n(self) -> int:
        return len(self.agent)

    def ev_E(self) -> np.ndarray:
        out = np.empty(2 * self.n)
        out[0::2], out[1::2] = self.E_pu, self.E_do
        return out

    def ev_L(self) -> np.ndarray:
        out = np.empty(2 * self.n)
        out[0::2], out[1::2] = self.L_pu, self.L_do
        return out


class RequestBuilder:
    """予約を一件ずつ足し、最後に配列にまとめる。"""

    def __init__(self, region: Region, speed: float, time_window: float, mrt_a: float, mrt_b: float):
        self.g, self.speed, self.tw, self.a, self.b = region, float(speed), float(time_window), float(mrt_a), float(mrt_b)
        self._rows: list[tuple] = []

    @classmethod
    def from_params(cls, ps, region: Region) -> "RequestBuilder":
        return cls(region, ps.get("drt_speed_kmh"), ps.get("time_window_min"), ps.get("mrt_a"), ps.get("mrt_b"))

    def direct_time(self, o: Point, d: Point) -> float:
        return self.g.distance(o, d) / self.speed

    def _add(self, kind: int, o: Point, d: Point, t: float, agent: int) -> int:
        drt = self.direct_time(o, d)
        mrt = self.a * drt + self.b
        if kind == PICKUP_SPEC:
            e_pu, l_pu = t, t + self.tw
            e_do, l_do = e_pu + drt, l_pu + mrt
        else:
            e_do, l_do = t - self.tw, t
            e_pu, l_pu = e_do - mrt, l_do - drt
        self._rows.append((agent, kind, t, drt, mrt, e_pu, l_pu, e_do, l_do, o, d))
        return len(self._rows) - 1

    def add_pickup(self, o: Point, d: Point, t: float, agent: int) -> int:
        """乗車指定：乗車 [t, t+tw]、降車 [EPT+DRT, LPT+MRT]。"""
        return self._add(PICKUP_SPEC, o, d, float(t), int(agent))

    def add_dropoff(self, o: Point, d: Point, t: float, agent: int) -> int:
        """降車指定：降車 [t−tw, t]、乗車 [EDT−MRT, LDT−DRT]。"""
        return self._add(DROPOFF_SPEC, o, d, float(t), int(agent))

    def __len__(self) -> int:
        return len(self._rows)

    def build(self) -> Requests:
        rows = self._rows
        n = len(rows)
        col = lambda k, dt=float: np.array([r[k] for r in rows], dtype=dt)  # noqa: E731
        s = np.empty(2 * n, np.int64)
        sp = np.empty(2 * n)
        key = np.empty(2 * n, np.int64)
        for i, r in enumerate(rows):
            for j, p in enumerate((r[9], r[10])):
                s[2 * i + j], sp[2 * i + j], key[2 * i + j] = p.settlement, p.spur, p.key
        return Requests(col(0, np.int64), col(1, np.int8), col(2), col(3), col(4), col(5), col(6), col(7), col(8),
                        s, sp, key)
