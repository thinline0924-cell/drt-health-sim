"""M5 DRT の挿入法（SPEC 9.2節「挿入法」）。

すべての車両・乗車位置 i・降車位置 j（j ≥ i）を試し、実行可能で総移動時間の増分が最小の挿入を選ぶ。
同点は、車両番号の小さい方、次に i の小さい方、次に j の小さい方（最初に見つかったもの）。

速くするための工夫（結果は全部を調べたときと同じ）：
- 増分（距離）は O(1) で求まる。今までの最良以上なら実行可能かを調べない。
  道路距離は三角不等式を満たすので、乗車の挿入だけで増分が最良以上なら、その i の降車位置はすべて飛ばす。
- 挿入しても後ろの停車の出発は早くならない。前の停車の出発がすでに時間枠の終わりを過ぎていれば、
  それより後ろの位置も間に合わないので打ち切る。
- 実行可能かは、挿入した位置から後ろだけを計算する。降車を入れた後で出発の時刻が元と同じに戻れば、
  そこから後ろは元の経路（実行可能）と同じなので、計算をやめる。
- 空の車両は互いに同じなので、最初の1台だけ調べる。
- 各位置の「遅らせられる余裕」（Savelsbergh 1992 の forward time slack）を控えておき、挿入の直後の停車の
  出発の遅れが余裕を超える位置は調べない（時間枠と運行の終わりだけで決まる必要条件）。
"""
from __future__ import annotations

import numpy as np
from numba import njit

from ..region import Region
from .requests import Requests
from .schedule import EPS, Fleet, ev_dist, simulate_route

OK, NO_DRT, NO_RETURN_DRT = 0, 1, 2
TIE = 1e-7


@njit(cache=True)
def forward_slack(n, arr, start, L_route, t_end, back, out):
    """out[k] = 位置 k の停車の出発を何分遅らせても、後ろの停車の時間枠と運行の終わりを守れるか（の上限）。
    out[k] = min_{m>k} (L_m − start_m + Σ_{l=k+1..m} 待ち_l)、車庫は L = 運行の終わり、待ち 0。"""
    if n == 0:
        return
    out[n - 1] = t_end - back
    for k in range(n - 2, -1, -1):
        w = start[k + 1] - arr[k + 1]
        lm = L_route[k + 1] - start[k + 1]
        out[k] = w + (lm if lm < out[k + 1] else out[k + 1])


@njit(cache=True)
def _feasible(rt, n, i, j, p, dd, q, prev_dep, ld0, dep_v, r, valley, ev_s, ev_sp, ev_k, E, L, mrt, pdep,
              cap, t_end, speed, fixed, board, alight, share, tmp_pdep, stamp, sid):
    """経路 rt[:n] に p を位置 i、dd を（元の）位置 j の前に入れた経路が実行可能か。"""
    t = prev_dep
    prev = rt[i - 1] if i > 0 else -1
    ld = ld0
    p_dep = 0.0
    early = False
    for k in range(i, n + 2):
        if k == i:
            e = p
        elif k <= j:
            e = rt[k - 1]
        elif k == j + 1:
            e = dd
        else:
            e = rt[k - 2]
        d = ev_dist(r, valley, ev_s, ev_sp, ev_k, prev, e)
        a = t + d / speed
        s = a if a > E[e] else E[e]
        if s > L[e] + EPS:
            return False
        same = share and prev >= 0 and d == 0.0
        qq = e // 2
        if e % 2 == 0:
            t = s + board + (0.0 if same else fixed)
            ld += 1
            if ld > cap:
                return False
            if e == p:
                p_dep = t
            else:
                tmp_pdep[qq] = t
                stamp[qq] = sid
        else:
            if qq == q:
                pd = p_dep
            elif stamp[qq] == sid:
                pd = tmp_pdep[qq]
            else:
                pd = pdep[qq]
            if s - pd > mrt[qq] + EPS:
                return False
            t = s + alight + (0.0 if same else fixed)
            ld -= 1
        # 元の停車が元より早く出ることがある（同じ停留所の相乗りで固定時間が省かれたとき）。
        # 乗車が早まると、その降車までの乗車時間が延びて上限を超えうるので、一度でも早まったら打ち切らない
        if e != p and e != dd:
            od = dep_v[k - 1] if k <= j else dep_v[k - 2]
            if t < od - 1e-12:
                early = True
            elif k > j + 1 and not early and t <= od + 1e-12:
                return True                 # ここから後ろは元の経路と同じ
        prev = e
    d = ev_dist(r, valley, ev_s, ev_sp, ev_k, prev, -1)
    return t + d / speed <= t_end + EPS


@njit(cache=True)
def _pushed_too_far(t_prev, d, b, i, dep_v, slack_v, E, L, speed, fixed, board, alight, share):
    """新しい停車（出発 t_prev）の直後に元の停車 b（位置 i）が来るとき、b が時間枠に遅れるか、
    b の出発の遅れが余裕 slack_v[i] を超えるなら真。"""
    arr_b = t_prev + d / speed
    s_b = arr_b if arr_b > E[b] else E[b]
    if s_b > L[b] + EPS:
        return True
    st = board if b % 2 == 0 else alight
    dep_b = s_b + st + (0.0 if (share and d == 0.0) else fixed)
    # 後ろの停車が同じ地点の相乗りで固定時間を省くと、遅れが fixed だけ縮みうるので、その分だけ緩める（監査 F2）
    return dep_b - dep_v[i] > slack_v[i] + (fixed if share else 0.0) + EPS


@njit(cache=True)
def best_in_vehicle(q, rt, n, dep_v, load_v, slack_v, pdep, r, valley, ev_s, ev_sp, ev_k, E, L, mrt,
                    cap, t_start, t_end, speed, fixed, board, alight, share, tmp_pdep, stamp, sid0, best0):
    """予約 q を1台の経路 rt[:n] に入れる最良の位置。best0 より小さい増分だけを探す。
    戻り値 (増分 m, i, j, 使った sid)。見つからなければ i = −1。"""
    p, dd = 2 * q, 2 * q + 1
    best = best0
    bi, bj = -1, -1
    sid = sid0
    for i in range(n + 1):
        a = rt[i - 1] if i > 0 else -1
        prev_dep = dep_v[i - 1] if i > 0 else t_start
        if prev_dep > L[p] + EPS:
            break
        dap = ev_dist(r, valley, ev_s, ev_sp, ev_k, a, p)
        if prev_dep + dap / speed > L[p] + EPS:
            continue
        ld0 = load_v[i - 1] if i > 0 else 0
        if ld0 + 1 > cap:
            continue
        b = rt[i] if i < n else -1
        dab = ev_dist(r, valley, ev_s, ev_sp, ev_k, a, b)
        # 乗車の出発（i の直後の停車より前は元と同じ）
        ap = prev_dep + dap / speed
        sp = ap if ap > E[p] else E[p]
        p_dep = sp + board + (0.0 if (share and i > 0 and dap == 0.0) else fixed)
        # j == i：乗車と降車を続けて入れる
        dpd = ev_dist(r, valley, ev_s, ev_sp, ev_k, p, dd)
        ddb = ev_dist(r, valley, ev_s, ev_sp, ev_k, dd, b)
        delta = dap + dpd + ddb - dab
        ok_ii = True
        if i < n:
            ad = p_dep + dpd / speed
            sd = ad if ad > E[dd] else E[dd]
            d_dep = sd + alight + (0.0 if (share and dpd == 0.0) else fixed)
            if _pushed_too_far(d_dep, ddb, b, i, dep_v, slack_v, E, L, speed, fixed, board, alight, share):
                ok_ii = False
        if ok_ii and delta < best - TIE:
            sid += 1
            if _feasible(rt, n, i, i, p, dd, q, prev_dep, ld0, dep_v, r, valley, ev_s, ev_sp, ev_k, E, L, mrt,
                         pdep, cap, t_end, speed, fixed, board, alight, share, tmp_pdep, stamp, sid):
                best, bi, bj = delta, i, i
        if i == n:
            continue
        dpb = ev_dist(r, valley, ev_s, ev_sp, ev_k, p, b)
        if _pushed_too_far(p_dep, dpb, b, i, dep_v, slack_v, E, L, speed, fixed, board, alight, share):
            continue                        # 乗車を i に入れるだけで後ろが間に合わない
        delta_p = dap + dpb - dab
        for j in range(i + 1, n + 1):
            if delta_p >= best - TIE:
                break
            c = rt[j - 1]
            # 同じ地点の相乗りで固定時間が省かれると、元の停車は最大 fixed だけ早く出ることがある（12/18 監査 F1）
            if dep_v[j - 1] - (fixed if share else 0.0) > L[dd] + EPS:
                break
            if load_v[j - 1] + 1 > cap:
                break
            e2 = rt[j] if j < n else -1
            delta = delta_p + ev_dist(r, valley, ev_s, ev_sp, ev_k, c, dd) \
                + ev_dist(r, valley, ev_s, ev_sp, ev_k, dd, e2) - ev_dist(r, valley, ev_s, ev_sp, ev_k, c, e2)
            if delta < best - TIE:
                sid += 1
                if _feasible(rt, n, i, j, p, dd, q, prev_dep, ld0, dep_v, r, valley, ev_s, ev_sp, ev_k, E, L,
                             mrt, pdep, cap, t_end, speed, fixed, board, alight, share, tmp_pdep, stamp, sid):
                    best, bi, bj = delta, i, j
    return best, bi, bj, sid


@njit(cache=True)
def best_insertion(q, routes, lens, dep, load, slack, pdep, n_veh, r, valley, ev_s, ev_sp, ev_k, E, L, mrt,
                   cap, t_start, t_end, speed, fixed, board, alight, share, tmp_pdep, stamp, sid0):
    """予約 q の最良の挿入（すべての車両）。戻り値 (増分 m, 車両, i, j, 使った sid)。入らなければ車両 −1。"""
    best = np.inf
    bv, bi, bj = -1, -1, -1
    sid = sid0
    empty_done = False
    for v in range(n_veh):
        n = lens[v]
        if n == 0:
            if empty_done:
                continue
            empty_done = True
        d, i, j, sid = best_in_vehicle(q, routes[v], n, dep[v], load[v], slack[v], pdep, r, valley, ev_s, ev_sp,
                                       ev_k, E, L, mrt, cap, t_start, t_end, speed, fixed, board, alight, share,
                                       tmp_pdep, stamp, sid, best)
        if i >= 0:
            best, bv, bi, bj = d, v, i, j
    return best, bv, bi, bj, sid


class Dispatcher:
    """1日分の予約を車両に入れていく。経路と時刻の控えを持つ。"""

    def __init__(self, reqs: Requests, region: Region, fleet: Fleet):
        self.reqs, self.g, self.fleet = reqs, region, fleet
        V = int(fleet.n_vehicles)
        self.V = V
        maxl = 2 * reqs.n + 2
        self.routes = np.full((max(V, 1), maxl), -1, np.int64)
        self.lens = np.zeros(max(V, 1), np.int64)
        self.arr = np.zeros((max(V, 1), maxl))
        self.start = np.zeros((max(V, 1), maxl))
        self.dep = np.zeros((max(V, 1), maxl))
        self.load = np.zeros((max(V, 1), maxl), np.int64)
        self.slack = np.zeros((max(V, 1), maxl))
        self.pdep = np.zeros(max(reqs.n, 1))
        self.vehicle_of = np.full(reqs.n, -1, np.int64)
        self.E, self.L = reqs.ev_E(), reqs.ev_L()
        self.mrt = reqs.mrt if reqs.n else np.zeros(1)
        self._tmp = np.zeros(max(reqs.n, 1))
        self._stamp = np.zeros(max(reqs.n, 1), np.int64)
        self._sid = 0
        self.back = np.full(max(V, 1), float(fleet.t_start))
        self.dist = np.zeros(max(V, 1))

    # ------------------------------------------------------------ 経路の更新
    def _recompute(self, v: int) -> bool:
        f, g, rq = self.fleet, self.g, self.reqs
        n = int(self.lens[v])
        ok, dist, back = simulate_route(self.routes[v], n, g.r, g.valley, rq.ev_settlement, rq.ev_spur, rq.ev_key,
                                        self.E, self.L, self.mrt, f.capacity, f.t_start, f.t_end, f.speed,
                                        f.stop_fixed, f.board, f.alight, f.share_stop, self.arr[v], self.start[v], self.dep[v],
                                        self.load[v], self.pdep)
        self.dist[v], self.back[v] = dist, back
        rt = self.routes[v, :n]
        forward_slack(n, self.arr[v], self.start[v], self.L[rt] if n else self.L[:0], f.t_end, back, self.slack[v])
        return ok

    def _set_route(self, v: int, new: list[int] | np.ndarray) -> None:
        n = len(new)
        self.routes[v, :n] = new
        self.routes[v, n:] = -1
        self.lens[v] = n
        ok = self._recompute(v)
        assert ok, "挿入後の経路が実行可能でない（内部の誤り）"

    def route(self, v: int) -> list[int]:
        return self.routes[v, : self.lens[v]].tolist()

    # ------------------------------------------------------------ 挿入
    def insert_one(self, q: int) -> bool:
        if self.V == 0:
            return False
        f, g, rq = self.fleet, self.g, self.reqs
        best, v, i, j, self._sid = best_insertion(
            int(q), self.routes, self.lens, self.dep, self.load, self.slack, self.pdep, self.V, g.r, g.valley,
            rq.ev_settlement, rq.ev_spur, rq.ev_key, self.E, self.L, self.mrt, f.capacity, f.t_start, f.t_end,
            f.speed, f.stop_fixed, f.board, f.alight, f.share_stop, self._tmp, self._stamp, self._sid)
        if v < 0:
            return False
        rt = self.route(v)
        new = rt[:i] + [2 * q] + rt[i:j] + [2 * q + 1] + rt[j:]
        self._set_route(v, new)
        self.vehicle_of[q] = v
        return True

    def remove(self, q: int) -> None:
        v = int(self.vehicle_of[q])
        if v < 0:
            return
        self._set_route(v, [e for e in self.route(v) if e // 2 != q])
        self.vehicle_of[q] = -1

    def insert_pair(self, out: int, ret: int) -> int:
        """行きを入れてから帰りを入れる。帰りが入らなければ、行きを入れる前の経路に戻す。"""
        if not self.insert_one(out):
            return NO_DRT
        v = int(self.vehicle_of[out])
        saved = self.route(v)
        saved = [e for e in saved if e // 2 != out]
        if not self.insert_one(ret):
            self._set_route(v, saved)
            self.vehicle_of[out] = -1
            return NO_RETURN_DRT
        return OK

    # ------------------------------------------------------------ 結果
    def _ctx(self):
        f, g, rq = self.fleet, self.g, self.reqs
        geo = (g.r, g.valley, rq.ev_settlement, rq.ev_spur, rq.ev_key, self.E, self.L, self.mrt)
        prm = (int(f.capacity), float(f.t_start), float(f.t_end), float(f.speed), float(f.stop_fixed),
               float(f.board), float(f.alight), bool(f.share_stop))
        return geo, prm

    def improve(self, tenure: int, max_iter: int, no_improve: int, sbr_window: float | None = None,
                phases: tuple[str, ...] = ("spi", "sbr")) -> dict:
        """タブーサーチ（SPI のあと SBR）。戻り値は段階ごとの反復回数と総距離の履歴（図10）。"""
        from . import tabu as TB
        ids = np.nonzero(self.vehicle_of >= 0)[0].astype(np.int64)
        out = {"start_m": self.total_distance()}
        if self.V < 2 or len(ids) == 0:
            for name in ("spi", "sbr"):
                out[name] = {"iters": 0, "current": np.array([out["start_m"]]), "best": np.array([out["start_m"]])}
            out["end_m"] = out["start_m"]
            return out
        veh = self.vehicle_of[ids].copy()
        geo, prm = self._ctx()
        ptr, part = TB.partner_lists(self.reqs.E_pu[ids], sbr_window)
        for name, mode in (("spi", TB.SPI), ("sbr", TB.SBR)):
            if name not in phases:
                continue
            cur = np.full(max_iter + 1, np.nan)
            best = np.full(max_iter + 1, np.nan)
            it, self._sid = TB.tabu_phase(mode, ids, veh, self.V, self.routes, self.lens, self.arr, self.start,
                                          self.dep, self.load, self.slack, self.pdep, self.dist, self.back, geo, prm,
                                          int(tenure), int(max_iter), int(no_improve), ptr, part, self._tmp,
                                          self._stamp, self._sid, cur, best)
            out[name] = {"iters": int(it), "current": cur[: it + 1], "best": best[: it + 1]}
        self.vehicle_of[ids] = veh
        for v in range(self.V):
            assert self._recompute(v), "タブーサーチの後の経路が実行可能でない（内部の誤り）"
        out["end_m"] = self.total_distance()
        return out

    def total_distance(self) -> float:
        return float(self.dist[: self.V].sum())

    def request_times(self) -> dict[str, np.ndarray]:
        """予約ごとの乗車の開始・出発、降車の開始（入っていなければ nan）。"""
        n = self.reqs.n
        pu_start, pu_dep, do_start = np.full(n, np.nan), np.full(n, np.nan), np.full(n, np.nan)
        for v in range(self.V):
            k = int(self.lens[v])
            ev = self.routes[v, :k]
            q = ev // 2
            pk = ev % 2 == 0
            pu_start[q[pk]] = self.start[v, :k][pk]
            pu_dep[q[pk]] = self.dep[v, :k][pk]
            do_start[q[~pk]] = self.start[v, :k][~pk]
        return {"pickup": pu_start, "pickup_dep": pu_dep, "dropoff": do_start}

    def vehicle_stats(self) -> list[dict]:
        """車両ごとの走行距離、運行時間、乗車人数、空車距離、座席の埋まり方（本研究の定義：
        Σ(車内人数 × 区間距離) ÷ (定員 × 総距離)）。"""
        f, g, rq = self.fleet, self.g, self.reqs
        rows = []
        for v in range(self.V):
            k = int(self.lens[v])
            ev = self.routes[v, :k]
            legs, loads = [], []
            prev, ld = -1, 0
            for idx in range(k):
                legs.append(ev_dist(g.r, g.valley, rq.ev_settlement, rq.ev_spur, rq.ev_key, prev, ev[idx]))
                loads.append(ld)
                ld = int(self.load[v, idx])
                prev = ev[idx]
            if k:
                legs.append(ev_dist(g.r, g.valley, rq.ev_settlement, rq.ev_spur, rq.ev_key, prev, -1))
                loads.append(0)
            legs_a, loads_a = np.array(legs), np.array(loads)
            dist = float(legs_a.sum()) if k else 0.0
            rows.append({
                "vehicle": v, "distance_m": dist,
                "operating_min": float(self.back[v] - f.t_start) if k else 0.0,
                "passengers": int(k // 2),
                "empty_m": float(legs_a[loads_a == 0].sum()) if k else 0.0,
                "occupancy": float((legs_a * loads_a).sum() / (f.capacity * dist)) if dist > 0 else 0.0,
            })
        return rows
