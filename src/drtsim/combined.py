"""M5・M5e DRT を使うシナリオの1日分の判定（SPEC 9.2節、9.3節）。

- S1：公共交通の対象者すべてを、住居と中心部のあいだで直接運ぶ。
- S2：枝道が歩ける距離を超える人を、住居と停留所のあいだで運び、路線バスに乗り継ぐ（フィーダー型）。
- S3：枝道が歩ける距離を超える人を、住居と中心部のあいだで直接運ぶ（補完型）。
歩ける人（S2・S3）は S0 と同じ規則で路線バスを使う。その判定は simulate.py が行う。
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from . import fixed_route as FR
from .drt import insertion as IN
from .drt.requests import RequestBuilder
from .drt.schedule import Fleet
from .params import Params
from .region import CENTER, NO_KEY, Point

# 1人1日の結果の番号（simulate.py の REASONS と対応させる）
ST_OK, ST_NO_DRT, ST_NO_RETURN_DRT, ST_NO_FEEDER, ST_NO_RETURN, ST_NO_FEEDER_TIME = 0, 1, 2, 3, 4, 5


@dataclass
class S2Plan:
    """S2 で使える便の組の候補（住民ごと、上り便の早い順）。日によらない。"""
    cands: list[list[tuple[int, int]]]
    status: np.ndarray          # 候補がなければ ST_NO_RETURN か ST_NO_FEEDER_TIME、あれば ST_OK


def home(pop, a: int) -> Point:
    return Point(int(pop.settlement[a]), float(pop.spur[a]), int(a))


def stop_of(pop, a: int) -> Point:
    return Point(int(pop.settlement[a]), 0.0, NO_KEY)


def s2_plan(ps: Params, tt: FR.Timetable, pop, agents: np.ndarray, dwell: float) -> S2Plan:
    """SPEC 9.3節 S2 の手順1。"""
    v = ps.get("drt_speed_kmh")
    t0, t1, buf = ps.get("drt_shift_start"), ps.get("drt_shift_end"), ps.get("transfer_buffer_min")
    s = pop.settlement[agents]
    p = tt.pass_up(s)
    a = tt.arrive_center(s)
    q = tt.down_at_stop(s)
    T = tt.T
    m_idx = np.searchsorted(T, (a + dwell).ravel() - 1e-9, side="left").reshape(a.shape)
    r_s, spur = tt.region.r[s], pop.spur[agents]
    lead = t0 + (r_s + spur) / v + spur / v + buf          # 上り便が停留所を通る時刻の下限
    cands, status = [], np.empty(len(agents), np.int8)
    for n in range(len(agents)):
        has_ret = [(k, int(m_idx[n, k])) for k in range(len(T)) if m_idx[n, k] < len(T) and not np.isnan(p[n, k])]
        ok = [(k, m) for k, m in has_ret
              if p[n, k] >= lead[n] - 1e-9 and q[n, m] + spur[n] / v + (spur[n] + r_s[n]) / v <= t1 + 1e-9]
        cands.append(ok)
        status[n] = ST_OK if ok else (ST_NO_FEEDER_TIME if has_ret else ST_NO_RETURN)
    return S2Plan(cands, status)


def dispatch_method(ps: Params, scenario: str) -> str:
    return ps.get("s1_dispatch_method") if scenario == "S1" else ps.get("dispatch_method")


@dataclass
class DayResult:
    status: np.ndarray       # 住民ごと（agents の順）の ST_*
    wait: np.ndarray         # 待ち時間（分）。成立のときだけ
    ride: np.ndarray         # 乗車時間（分）。成立のときだけ
    trips: list[dict]        # 予約ごとの記録（成立した予約）
    vehicles: list[dict]     # 車両ごとの記録
    info: dict               # 配車の経過（挿入法の後の総距離、タブーサーチの履歴、再挿入の件数）


def run_day(ps: Params, scenario: str, world, fleet: Fleet, day: int, agents: np.ndarray,
            plan: S2Plan | None = None, plan_index: dict[int, int] | None = None) -> DayResult:
    """その日にDRTを使う住民 agents（can_book が真）の予約を作り、挿入法で配車する。"""
    pop, d, tt = world.pop, world.desires, world.timetable
    b = RequestBuilder.from_params(ps, world.region)
    buf = ps.get("transfer_buffer_min")
    n = len(agents)
    pairs: list[list[tuple[int, int, int, int]]] = []   # 住民ごと：(行き, 帰り, k, m)
    for a in agents:
        a = int(a)
        if scenario == "S2":
            row = []
            for k, m in plan.cands[plan_index[a]]:
                s = pop.settlement[a:a + 1]
                pk = float(tt.pass_up(s)[0, k])
                qm = float(tt.down_at_stop(s)[0, m])
                o = b.add_dropoff(home(pop, a), stop_of(pop, a), pk - buf, a)
                r = b.add_pickup(stop_of(pop, a), home(pop, a), qm, a)
                row.append((o, r, k, m))
            pairs.append(row)
        else:
            t_dep = float(d.t_dep[a, day])
            o = b.add_pickup(home(pop, a), CENTER, t_dep, a)
            t_ret = t_dep + b.direct_time(home(pop, a), CENTER) + d.dwell
            r = b.add_pickup(CENTER, home(pop, a), t_ret, a)
            pairs.append([(o, r, -1, -1)])
    reqs = b.build()
    disp = IN.Dispatcher(reqs, world.region, fleet)
    status = np.full(n, ST_NO_DRT, np.int8)
    chosen = [None] * n
    # 手順1：最初の候補の行きの EPT の早い順、同じなら住民ID の小さい順
    first_ept = np.array([reqs.E_pu[row[0][0]] if row else np.inf for row in pairs])
    order = np.lexsort((agents, first_ept))
    def place(idx):
        last = IN.NO_DRT
        for cand in pairs[idx]:
            last = disp.insert_pair(cand[0], cand[1])
            if last == IN.OK:
                return cand, last
        return None, last

    last_st = [IN.NO_DRT] * n
    for idx in order:
        if pairs[idx]:
            chosen[idx], last_st[idx] = place(idx)
    info = {"insertion_m": disp.total_distance(), "insertion_ok": int(sum(c is not None for c in chosen))}
    if dispatch_method(ps, scenario) == "insertion_tabu":
        win = ps.get("tabu_sbr_window_min")
        info["tabu"] = disp.improve(int(ps.get("tabu_tenure")), int(ps.get("tabu_max_iter")),
                                    int(ps.get("tabu_no_improve")), None if win is None else float(win))
        info["tabu_m"] = disp.total_distance()
        # 断られた予約の組を、早い順にもう一度挿入法で入れる（SPEC 9.2節）
        for idx in order:
            if pairs[idx] and chosen[idx] is None:
                chosen[idx], last_st[idx] = place(idx)
    info["final_m"] = disp.total_distance()
    info["final_ok"] = int(sum(c is not None for c in chosen))
    for idx in range(n):
        if not pairs[idx]:
            continue
        if chosen[idx] is not None:
            status[idx] = ST_OK
        elif scenario == "S2":
            status[idx] = ST_NO_FEEDER
        else:
            status[idx] = ST_NO_DRT if last_st[idx] == IN.NO_DRT else ST_NO_RETURN_DRT

    tm = disp.request_times()
    wait, ride = np.full(n, np.nan), np.full(n, np.nan)
    trips = []
    for idx, cand in enumerate(chosen):
        if cand is None:
            continue
        o, r, k, m = cand
        a = int(agents[idx])
        ride_o = tm["dropoff"][o] - tm["pickup_dep"][o]
        ride_r = tm["dropoff"][r] - tm["pickup_dep"][r]
        wait_r = tm["pickup"][r] - reqs.t[r]
        if scenario == "S2":
            s = pop.settlement[a:a + 1]
            pk = float(tt.pass_up(s)[0, k])
            ak = float(tt.arrive_center(s)[0, k])
            center_wait = float(tt.T[m]) - (ak + d.dwell)
            bus_ride = (ak - pk) + float(world.region.r[s[0]]) / tt.speed
            wait[idx] = (pk - tm["dropoff"][o]) + center_wait + wait_r
            ride[idx] = ride_o + ride_r + bus_ride
        else:
            wait[idx] = (tm["pickup"][o] - reqs.t[o]) + wait_r
            ride[idx] = ride_o + ride_r
        for leg, q in (("out", o), ("ret", r)):
            trips.append({"day": day, "agent_id": a, "leg": leg, "spec": "dropoff" if reqs.kind[q] else "pickup",
                          "t": float(reqs.t[q]), "pickup": float(tm["pickup"][q]),
                          "dropoff": float(tm["dropoff"][q]), "direct_min": float(reqs.direct[q]),
                          "ride_min": float(tm["dropoff"][q] - tm["pickup_dep"][q]),
                          "wait_min": float(reqs.t[q] - tm["dropoff"][q]) if reqs.kind[q]
                          else float(tm["pickup"][q] - reqs.t[q]),
                          "vehicle": int(disp.vehicle_of[q]), "bus_up": k, "bus_down": m})
    vehicles = [{"day": day, **row} for row in disp.vehicle_stats()]
    return DayResult(status, wait, ride, trips, vehicles, info)


def n_vehicles_from_R(R: float, per_vehicle: float) -> int:
    return int(math.ceil(R / per_vehicle - 1e-12)) if R > 0 else 0
