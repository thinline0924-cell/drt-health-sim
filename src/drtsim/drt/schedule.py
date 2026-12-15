"""M5 DRT の経路の時刻計算（SPEC 9.2節「経路の時刻計算」）。

経路は 車庫（中心部）→ 停車の列 → 車庫。停車の番号は requests.py と同じ（2r 乗車、2r+1 降車）。
- 到着 = 前の停車の出発 ＋ 移動時間。時間枠の開始より早ければ開始まで待つ。
- 停車時間 = 基本の時間 ＋ 乗る人 × board ＋ 降りる人 × alight。停車は一人ずつの列で表すため、
  同じ地点で続けて乗り降りするときは、基本の時間を最初の一回だけ数える（PLAN 3章12。
  `stop_fixed_mode` = per_event なら一人ごとに数える。感度分析用）。
挿入法（insertion.py）の速い計算も、ここの `simulate_route` と同じ規則で書く。
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numba import njit

from ..region import CENTER_ID, NO_KEY, Region, point_distance
from .requests import Requests

EPS = 1e-9


@dataclass
class Fleet:
    n_vehicles: int
    capacity: int
    t_start: float      # 運行の始め（分）
    t_end: float        # 運行の終わり（分）
    speed: float        # m/分
    stop_fixed: float   # 停車の基本の時間（分）
    board: float        # 一人が乗る時間（分）
    alight: float       # 一人が降りる時間（分）
    share_stop: bool = True   # 同じ地点で続けて乗り降りするとき、基本の時間を1回だけ数える（PLAN 3章12）

    @classmethod
    def from_params(cls, ps, n_vehicles: int) -> "Fleet":
        return cls(int(n_vehicles), int(ps.get("vehicle_capacity")), ps.get("drt_shift_start"),
                   ps.get("drt_shift_end"), ps.get("drt_speed_kmh"), ps.get("stop_fixed_sec"),
                   ps.get("board_sec"), ps.get("alight_sec"), ps.get("stop_fixed_mode") == "once_per_point")


@njit(cache=True)
def ev_dist(r, valley, ev_s, ev_sp, ev_k, a, b):
    """停車 a と b の距離。−1 は車庫（中心部）。"""
    if a < 0:
        sa, spa, ka = CENTER_ID, 0.0, NO_KEY
    else:
        sa, spa, ka = ev_s[a], ev_sp[a], ev_k[a]
    if b < 0:
        sb, spb, kb = CENTER_ID, 0.0, NO_KEY
    else:
        sb, spb, kb = ev_s[b], ev_sp[b], ev_k[b]
    return point_distance(r, valley, sa, spa, ka, sb, spb, kb)


@njit(cache=True)
def simulate_route(route, n, r, valley, ev_s, ev_sp, ev_k, ev_E, ev_L, mrt,
                   cap, t_start, t_end, speed, fixed, board, alight, share,
                   arr, start, dep, load, pdep):
    """経路を前から計算し、配列 arr/start/dep/load（停車の位置ごと）と pdep（予約ごとの乗車の出発）を埋める。
    戻り値：(実行可能か, 総距離 m, 車庫に戻る時刻)。違反があっても最後まで計算する。"""
    ok = True
    prev = -1
    t = t_start
    ld = 0
    dist = 0.0
    seen = np.zeros(len(mrt), np.uint8)
    for k in range(n):
        e = route[k]
        d = ev_dist(r, valley, ev_s, ev_sp, ev_k, prev, e)
        dist += d
        a = t + d / speed
        s = a if a > ev_E[e] else ev_E[e]
        if s > ev_L[e] + EPS:
            ok = False
        same = share and prev >= 0 and d == 0.0
        q = e // 2
        if e % 2 == 0:
            st = board + (0.0 if same else fixed)
            ld += 1
            seen[q] = 1
        else:
            st = alight + (0.0 if same else fixed)
            ld -= 1
            if seen[q] == 0:
                ok = False                      # 乗車より前に降車
            elif s - pdep[q] > mrt[q] + EPS:
                ok = False                      # 最大乗車時間を超える
        if ld > cap:
            ok = False
        arr[k], start[k] = a, s
        t = s + st
        dep[k] = t
        load[k] = ld
        if e % 2 == 0:
            pdep[q] = t
        prev = e
    d = ev_dist(r, valley, ev_s, ev_sp, ev_k, prev, -1)
    dist += d
    back = t + d / speed if n > 0 else t_start
    if n > 0 and back > t_end + EPS:
        ok = False
    if ld != 0:
        ok = False                              # 降ろしていない人がいる
    return ok, dist, back


def evaluate(route, reqs: Requests, region: Region, fleet: Fleet):
    """SPEC 9.2節の evaluate(route) -> (feasible, total_time_min, total_distance_m, times)。"""
    rt = np.asarray(route, dtype=np.int64)
    n = len(rt)
    arr, start, dep = np.empty(n), np.empty(n), np.empty(n)
    load = np.empty(n, np.int64)
    pdep = np.zeros(reqs.n)
    ok, dist, back = simulate_route(rt, n, region.r, region.valley, reqs.ev_settlement, reqs.ev_spur, reqs.ev_key,
                                    reqs.ev_E(), reqs.ev_L(), reqs.mrt, fleet.capacity, fleet.t_start, fleet.t_end,
                                    fleet.speed, fleet.stop_fixed, fleet.board, fleet.alight, fleet.share_stop,
                                    arr, start, dep, load, pdep)
    times = {"arrive": arr.tolist(), "start": start.tolist(), "depart": dep.tolist(),
             "wait": (start - arr).tolist(), "load": load.tolist(), "back": float(back)}
    return bool(ok), float(dist / fleet.speed), float(dist), times
