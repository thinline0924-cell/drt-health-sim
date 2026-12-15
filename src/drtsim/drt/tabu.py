"""M5 DRT のタブーサーチ（SPEC 9.2節「タブーサーチ」）。

挿入法の解を、二つの段階で改善する（森地ら 2022、Nanry & Barnes 2000、Lau & Liang 2001）。
1. SPI：ある予約（片道1回）の乗車と降車を組のまま今の車両から外し、別の車両に入れる。
2. SBR：違う車両にある二つの予約を、組のまま入れ替える。
入れる位置は WRI（その車両の中で最良の位置）で決める。実行可能な移動だけを候補にする。
車両番号が入れ替わるだけで経路が同じになる移動（1件だけの経路を空の車両へ、1件ずつの経路どうしの入れ替え）は
候補にしない（PLAN 3章19）。

- 各反復で、タブーでない移動のうち総移動距離（＝総移動時間 × 速さ）が最も小さくなるものを選ぶ。
  今の解より悪くなっても受け入れる。今までの最良を下回る移動はタブーでも許す。
- 動かした予約は `tabu_tenure` 回の反復のあいだ元の車両に戻さない。
- `tabu_max_iter` 回か、`tabu_no_improve` 回続けて最良が更新されないときに終える（段階ごとに数える）。
- 段階の終わりには、その段階で得た最良の解に戻す。

計算を速くするため、移動の値を表に控え、移動で変わった2台に関わる部分だけを計算し直す
（SPI：予約 × 車両の挿入の増分と、予約を外したときの減り方。SBR：予約の組ごとの半分ずつの値）。
SBR の組は、乗車の時間枠の開始が `tabu_sbr_window_min` 分以内の予約に限ってよい（PLAN 3章13）。
"""
from __future__ import annotations

import numpy as np
from numba import njit

from .insertion import best_in_vehicle, forward_slack
from .schedule import simulate_route

SPI, SBR = 0, 1
IMP = 1e-6       # これより小さい差は同じとみなす（同点は先に見つかった移動）
INF = np.inf


@njit(cache=True)
def _sim(rt, n, arr, start, dep, load, slack, pdep, g, prm):
    r, valley, ev_s, ev_sp, ev_k, E, L, mrt = g
    cap, t_start, t_end, speed, fixed, board, alight, share = prm
    ok, d, bk = simulate_route(rt, n, r, valley, ev_s, ev_sp, ev_k, E, L, mrt, cap, t_start, t_end, speed,
                               fixed, board, alight, share, arr, start, dep, load, pdep)
    Lr = np.empty(n)
    for k in range(n):
        Lr[k] = L[rt[k]]
    forward_slack(n, arr, start, Lr, t_end, bk, slack)
    return ok, d, bk


@njit(cache=True)
def _recompute(v, routes, lens, arr, start, dep, load, slack, pdep, dist, back, g, prm):
    ok, d, bk = _sim(routes[v], lens[v], arr[v], start[v], dep[v], load[v], slack[v], pdep, g, prm)
    dist[v] = d
    back[v] = bk
    return ok


@njit(cache=True)
def _reduced(rt, n, q, out):
    m = 0
    for k in range(n):
        if rt[k] // 2 != q:
            out[m] = rt[k]
            m += 1
    return m


@njit(cache=True)
def _insert_at(rt, n, q, i, j, out):
    m = 0
    for k in range(n + 1):
        if k == i:
            out[m] = 2 * q
            m += 1
        if k == j:
            out[m] = 2 * q + 1
            m += 1
        if k < n:
            out[m] = rt[k]
            m += 1
    return m


@njit(cache=True)
def _ins(q, rt, n, dep_v, load_v, slack_v, pdep, g, prm, tmp_pdep, stamp, sid):
    r, valley, ev_s, ev_sp, ev_k, E, L, mrt = g
    cap, t_start, t_end, speed, fixed, board, alight, share = prm
    return best_in_vehicle(q, rt, n, dep_v, load_v, slack_v, pdep, r, valley, ev_s, ev_sp, ev_k, E, L, mrt,
                           cap, t_start, t_end, speed, fixed, board, alight, share, tmp_pdep, stamp, sid, INF)


@njit(cache=True)
def _fill_G(v, ids, veh, G, Gi, Gj, routes, lens, dep, load, slack, pdep, g, prm, tmp_pdep, stamp, sid):
    """G[k, v] = 予約 ids[k] を車両 v に入れる最良の増分（m）。"""
    for k in range(len(ids)):
        if veh[k] == v:
            G[k, v] = INF
            continue
        d, i, j, sid = _ins(ids[k], routes[v], lens[v], dep[v], load[v], slack[v], pdep, g, prm,
                            tmp_pdep, stamp, sid)
        if i >= 0:
            G[k, v], Gi[k, v], Gj[k, v] = d, i, j
        else:
            G[k, v] = INF
    return sid


@njit(cache=True)
def _fill_rem(k, ids, veh, rem, routes, lens, dist, s_rt, s_arr, s_start, s_dep, s_load, s_slack, s_pdep, g, prm):
    """rem[k] = 予約 ids[k] を今の車両から外したときの距離の変化（外した経路が実行可能でなければ inf）。"""
    u = veh[k]
    m = _reduced(routes[u], lens[u], ids[k], s_rt)
    ok, d, _ = _sim(s_rt, m, s_arr, s_start, s_dep, s_load, s_slack, s_pdep, g, prm)
    rem[k] = d - dist[u] if ok else INF


@njit(cache=True)
def _fill_H(kb, ids, veh, H, Hi, Hj, pptr, partners, routes, lens, dist, s_rt, s_arr, s_start, s_dep, s_load,
            s_slack, s_pdep, g, prm, tmp_pdep, stamp, sid):
    """H[ka, kb] = 予約 b を外した b の車両に、予約 a を入れたときの距離の変化（外す分を含む）。"""
    u = veh[kb]
    m = _reduced(routes[u], lens[u], ids[kb], s_rt)
    ok, d, _ = _sim(s_rt, m, s_arr, s_start, s_dep, s_load, s_slack, s_pdep, g, prm)
    for p in range(pptr[kb], pptr[kb + 1]):
        ka = partners[p]
        if (not ok) or veh[ka] == u:
            H[ka, kb] = INF
            continue
        di, i, j, sid = _ins(ids[ka], s_rt, m, s_dep, s_load, s_slack, s_pdep, g, prm, tmp_pdep, stamp, sid)
        if i >= 0:
            H[ka, kb], Hi[ka, kb], Hj[ka, kb] = d - dist[u] + di, i, j
        else:
            H[ka, kb] = INF
    return sid


@njit(cache=True)
def tabu_phase(mode, ids, veh, n_veh, routes, lens, arr, start, dep, load, slack, pdep, dist, back, g, prm,
               tenure, max_iter, no_improve, pptr, partners, tmp_pdep, stamp, sid, hist_cur, hist_best):
    """1段階（SPI か SBR）。veh は ids と同じ順の車両番号（書き換える）。戻り値 (反復回数, sid)。"""
    N = len(ids)
    V = n_veh
    maxl = routes.shape[1]
    s_rt = np.empty(maxl, np.int64)
    s_rt2 = np.empty(maxl, np.int64)
    s_arr, s_start, s_dep, s_slack = np.empty(maxl), np.empty(maxl), np.empty(maxl), np.empty(maxl)
    s_load = np.empty(maxl, np.int64)
    s_pdep = np.zeros(len(pdep))
    tabu_until = np.full((N, V), -1, np.int64)
    if mode == SPI:
        G = np.full((N, V), INF)
        Gi = np.full((N, V), -1, np.int64)
        Gj = np.full((N, V), -1, np.int64)
        rem = np.full(N, INF)
        H = np.full((1, 1), INF)
        Hi = np.full((1, 1), -1, np.int64)
        Hj = np.full((1, 1), -1, np.int64)
        for v in range(V):
            sid = _fill_G(v, ids, veh, G, Gi, Gj, routes, lens, dep, load, slack, pdep, g, prm, tmp_pdep, stamp, sid)
        for k in range(N):
            _fill_rem(k, ids, veh, rem, routes, lens, dist, s_rt, s_arr, s_start, s_dep, s_load, s_slack, s_pdep,
                      g, prm)
    else:
        G = np.full((1, 1), INF)
        Gi = np.full((1, 1), -1, np.int64)
        Gj = np.full((1, 1), -1, np.int64)
        rem = np.full(1, INF)
        H = np.full((N, N), INF)
        Hi = np.full((N, N), -1, np.int64)
        Hj = np.full((N, N), -1, np.int64)
        for kb in range(N):
            sid = _fill_H(kb, ids, veh, H, Hi, Hj, pptr, partners, routes, lens, dist, s_rt, s_arr, s_start, s_dep,
                          s_load, s_slack, s_pdep, g, prm, tmp_pdep, stamp, sid)

    total = dist[:V].sum()
    best_total = total
    best_routes = routes[:V].copy()
    best_lens = lens[:V].copy()
    best_veh = veh.copy()
    hist_cur[0] = total
    hist_best[0] = total
    since = 0
    it = 0
    while it < max_iter and since < no_improve:
        nxt = it + 1
        bval = INF
        ba, bb = -1, -1
        if mode == SPI:
            for k in range(N):
                u = veh[k]
                if rem[k] == INF:
                    continue
                for v in range(V):
                    if v == u or G[k, v] == INF:
                        continue
                    if lens[u] == 2 and lens[v] == 0:
                        continue                    # 1件だけの経路を空の車両へ：車両番号が変わるだけ
                    val = rem[k] + G[k, v]
                    if val < bval - IMP:
                        if tabu_until[k, v] >= nxt and not (total + val < best_total - IMP):
                            continue
                        bval, ba, bb = val, k, v
        else:
            for ka in range(N):
                u = veh[ka]
                for p in range(pptr[ka], pptr[ka + 1]):
                    kb = partners[p]
                    if kb <= ka:
                        continue
                    w = veh[kb]
                    if w == u or H[ka, kb] == INF or H[kb, ka] == INF:
                        continue
                    if lens[u] == 2 and lens[w] == 2:
                        continue                    # 1件ずつの経路どうし：車両番号が入れ替わるだけ
                    val = H[ka, kb] + H[kb, ka]
                    if val < bval - IMP:
                        tabu = tabu_until[ka, w] >= nxt or tabu_until[kb, u] >= nxt
                        if tabu and not (total + val < best_total - IMP):
                            continue
                        bval, ba, bb = val, ka, kb
        if ba < 0:
            break                                   # 受け入れられる移動がない
        it = nxt
        if mode == SPI:
            k, v = ba, bb
            u = veh[k]
            q = ids[k]
            m = _reduced(routes[u], lens[u], q, s_rt)
            routes[u, :m] = s_rt[:m]
            lens[u] = m
            _recompute(u, routes, lens, arr, start, dep, load, slack, pdep, dist, back, g, prm)
            m = _insert_at(routes[v], lens[v], q, Gi[k, v], Gj[k, v], s_rt)
            routes[v, :m] = s_rt[:m]
            lens[v] = m
            _recompute(v, routes, lens, arr, start, dep, load, slack, pdep, dist, back, g, prm)
            veh[k] = v
            tabu_until[k, u] = it + tenure
            c1, c2 = u, v
        else:
            ka, kb = ba, bb
            u, w = veh[ka], veh[kb]
            qa, qb = ids[ka], ids[kb]
            m = _reduced(routes[u], lens[u], qa, s_rt)
            m2 = _insert_at(s_rt, m, qb, Hi[kb, ka], Hj[kb, ka], s_rt2)
            routes[u, :m2] = s_rt2[:m2]
            lens[u] = m2
            m = _reduced(routes[w], lens[w], qb, s_rt)
            m2 = _insert_at(s_rt, m, qa, Hi[ka, kb], Hj[ka, kb], s_rt2)
            routes[w, :m2] = s_rt2[:m2]
            lens[w] = m2
            _recompute(u, routes, lens, arr, start, dep, load, slack, pdep, dist, back, g, prm)
            _recompute(w, routes, lens, arr, start, dep, load, slack, pdep, dist, back, g, prm)
            veh[ka], veh[kb] = w, u
            tabu_until[ka, u] = it + tenure
            tabu_until[kb, w] = it + tenure
            c1, c2 = u, w
        total = dist[:V].sum()
        if total < best_total - IMP:
            best_total = total
            best_routes[:, :] = routes[:V]
            best_lens[:] = lens[:V]
            best_veh[:] = veh
            since = 0
        else:
            since += 1
        hist_cur[it] = total
        hist_best[it] = best_total
        # 変わった2台に関わる値だけ計算し直す
        if mode == SPI:
            for v in (c1, c2):
                sid = _fill_G(v, ids, veh, G, Gi, Gj, routes, lens, dep, load, slack, pdep, g, prm,
                              tmp_pdep, stamp, sid)
            for k in range(N):
                if veh[k] == c1 or veh[k] == c2:
                    _fill_rem(k, ids, veh, rem, routes, lens, dist, s_rt, s_arr, s_start, s_dep, s_load, s_slack,
                              s_pdep, g, prm)
        else:
            for kb in range(N):
                if veh[kb] == c1 or veh[kb] == c2:
                    sid = _fill_H(kb, ids, veh, H, Hi, Hj, pptr, partners, routes, lens, dist, s_rt, s_arr, s_start,
                                  s_dep, s_load, s_slack, s_pdep, g, prm, tmp_pdep, stamp, sid)
    # 段階の最良の解に戻す
    if total > best_total + IMP:
        routes[:V] = best_routes
        lens[:V] = best_lens
        veh[:] = best_veh
        for v in range(V):
            _recompute(v, routes, lens, arr, start, dep, load, slack, pdep, dist, back, g, prm)
    return it, sid


def partner_lists(E_pu: np.ndarray, window: float | None) -> tuple[np.ndarray, np.ndarray]:
    """SBR で組にする相手（予約ごと）。乗車の時間枠の開始の差が window 分以内。None ならすべて。"""
    n = len(E_pu)
    if window is None:
        ptr = np.arange(n + 1, dtype=np.int64) * max(n - 1, 0)
        part = np.array([j for i in range(n) for j in range(n) if j != i], dtype=np.int64)
        return ptr, part
    order = np.argsort(E_pu, kind="stable")
    es = E_pu[order]
    ptr = np.zeros(n + 1, np.int64)
    lists = []
    for i in range(n):
        lo = np.searchsorted(es, E_pu[i] - window - 1e-9, side="left")
        hi = np.searchsorted(es, E_pu[i] + window + 1e-9, side="right")
        js = np.sort(order[lo:hi])
        js = js[js != i]
        lists.append(js)
        ptr[i + 1] = ptr[i] + len(js)
    part = np.concatenate(lists).astype(np.int64) if lists else np.zeros(0, np.int64)
    return ptr, part
