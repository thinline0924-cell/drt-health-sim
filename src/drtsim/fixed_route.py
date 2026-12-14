"""M4 固定路線の判定（SPEC 9.1節）。

各幹線に1本。中心部とその幹線の最も遠い集落を結び、途中のすべての集落に停留所がある。
住民は便の時刻に合わせて出かける。出かけたい日に、行きの便と、中心部に dwell いた後に乗れる
帰りの便の組があれば成立。便の少なさは中心部での待ち時間として記録する。
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .params import Params
from .region import Region

OK, TOO_FAR, NO_RETURN = 0, 1, 2


@dataclass
class Timetable:
    region: Region
    T: np.ndarray       # 便の出発時刻（分）。上りは幹線の終点を、下りは中心部を、同じ時刻に出る
    speed: float        # m/分
    end: np.ndarray     # 幹線ごとの終点までの距離（m）。集落がなければ nan

    @classmethod
    def make(cls, region: Region, trips_per_day: int, first_dep: float, last_dep: float, speed: float) -> "Timetable":
        n = int(trips_per_day)
        T = np.array([first_dep]) if n == 1 else first_dep + np.arange(n) * (last_dep - first_dep) / (n - 1)
        end = np.array([region.valley_end(v) if region.valley_end(v) is not None else np.nan
                        for v in range(region.n_valleys)])
        return cls(region, T.astype(float), float(speed), end)

    @classmethod
    def from_params(cls, ps: Params, region: Region) -> "Timetable":
        return cls.make(region, int(ps.get("bus_trips_per_day")), ps.get("bus_first_dep"),
                        ps.get("bus_last_dep"), ps.get("bus_speed_kmh"))

    # 時刻（集落 s の配列に対して）
    def pass_up(self, s: np.ndarray) -> np.ndarray:
        """上り便 k が集落 s を通る時刻（住民 × 便）。"""
        g = self.region
        return self.T[None, :] + ((self.end[g.valley[s]] - g.r[s]) / self.speed)[:, None]

    def arrive_center(self, s: np.ndarray) -> np.ndarray:
        g = self.region
        return self.T[None, :] + (self.end[g.valley[s]] / self.speed)[:, None]

    def down_at_stop(self, s: np.ndarray) -> np.ndarray:
        """下り便 m が集落 s に着く時刻（住民 × 便）。"""
        return self.T[None, :] + (self.region.r[s] / self.speed)[:, None]


@dataclass
class PairResult:
    ok: np.ndarray           # 便の組があるか
    k: np.ndarray            # 上り便の番号（なければ −1）
    m: np.ndarray            # 下り便の番号（なければ −1）
    p: np.ndarray            # 上り便が停留所を通る時刻
    center_wait: np.ndarray  # 中心部での帰りの便の待ち時間（分）
    back_at_stop: np.ndarray  # 下り便が停留所に着く時刻
    ride: np.ndarray         # 乗車時間（行き＋帰り、分）


def choose_pairs(tt: Timetable, settlement: np.ndarray, dwell: float,
                 min_p: np.ndarray | None = None) -> PairResult:
    """上り便を早い順に見て、帰りの便がある最初の組を選ぶ。min_p があれば p_k ≥ min_p の便に限る（S2）。"""
    s = np.asarray(settlement)
    n = len(s)
    p = tt.pass_up(s)
    a = tt.arrive_center(s)
    ready = a + dwell                                    # 中心部を出られる時刻（住民 × 上り便）
    T = tt.T
    # 各上り便について、ready 以降の最初の下り便
    m_idx = np.searchsorted(T, ready.ravel() - 1e-9, side="left").reshape(ready.shape)
    has_ret = m_idx < len(T)
    allowed = has_ret & ~np.isnan(p)
    if min_p is not None:
        allowed &= p >= (np.asarray(min_p)[:, None] - 1e-9)
    ok = allowed.any(axis=1)
    k = np.where(ok, np.argmax(allowed, axis=1), -1)
    rows = np.arange(n)
    kk = np.maximum(k, 0)
    m = np.where(ok, m_idx[rows, kk], -1)
    mm = np.clip(m, 0, len(T) - 1)
    p_sel = np.where(ok, p[rows, kk], np.nan)
    wait = np.where(ok, T[mm] - ready[rows, kk], np.nan)
    back = np.where(ok, tt.down_at_stop(s)[rows, mm], np.nan)
    ride = np.where(ok, (a[rows, kk] - p_sel) + tt.region.r[s] / tt.speed, np.nan)
    return PairResult(ok, k, m, p_sel, wait, back, ride)


@dataclass
class BusResult(PairResult):
    reason: np.ndarray       # OK / TOO_FAR / NO_RETURN
    walk_m: np.ndarray       # 徒歩の往復距離（成立のときだけ。2 × spur）


def judge_bus(tt: Timetable, settlement: np.ndarray, spur: np.ndarray, max_walk: np.ndarray,
              dwell: float) -> BusResult:
    """S0 の判定（住民ごと）。日によらないので住民ごとに一度だけ計算する。"""
    pr = choose_pairs(tt, settlement, dwell)
    walkable = spur <= max_walk
    reason = np.where(~walkable, TOO_FAR, np.where(pr.ok, OK, NO_RETURN))
    ok = reason == OK
    walk = np.where(ok, 2.0 * spur, 0.0)
    return BusResult(ok, pr.k, pr.m, pr.p, np.where(ok, pr.center_wait, np.nan), pr.back_at_stop,
                     np.where(ok, pr.ride, np.nan), reason, walk)
