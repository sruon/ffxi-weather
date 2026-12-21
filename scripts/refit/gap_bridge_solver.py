"""
Dynamic-programming beam search gap bridger constrained by 3-slot daily .DAT forecasts.
"""
from collections import defaultdict
import json
import sys
import time
from pathlib import Path
import numpy as np
from scipy import sparse as sp

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

from complete_2d_solver import build_B_occ_csr, load_dats
from tail_2d_closer import fit_boosted_obs_hinge_2d
from regional_b1_solver import GRP, basis_1d_b1_any, eval_traj_metrics, predict_day_3slot
from anchored_b1_solver import (
    fit_b1_guide_cums,
    filter_trusted_anchors,
    is_multi_source,
    load_v5_with_sources,
    verify_and_save_b1,
)

EXTRA_PG = {
    "r33": [6],
    "r58": [96],
    "r60": [98, 164],
    "r61": [136],
    "1022": [84, 175],
    "1061": [293],
}

EXTRA_GATES = {
    "1022": {"8": [0, 1, 2, 8], "12": [2]},
}


def compute_cropped_exact_reach(rL: int, tL: int, rR: int, tR: int, wR: int, ws, w2k, dur, allowed_after, S, trusted_map):
    """
    Computes exact backward reachability `reach_list[k] = (off_dt, bool_arr[K, W])` for `k = 1 .. rR - rL`
    using active-window cropping (< 40 MB RAM even for 5,000-roll gaps). Returns None if unreachable.
    """
    K = len(ws)
    span_total = tR - tL
    if span_total < 0 or rR <= rL:
        return None
    allow_idx = {w: [w2k[wn] for wn in allowed_after[w]] for w in ws}
    reach_list = [None] * (rR - rL + 1)
    off = span_total
    cur = np.zeros((K, 1), dtype=bool)
    cur[w2k[wR], 0] = True
    reach_list[rR - rL] = (off, cur)

    for rr in range(rR - 1, rL, -1):
        dd_rr = int(S[3 * rr + 1])
        steps = [dur[w][0] + (dd_rr % dur[w][1]) for w in ws]
        ftw = trusted_map.get(rr)
        if ftw is not None:
            t_req = ftw[0] - tL
            w_req = ftw[1]
            wk = w2k[w_req]
            if t_req < 0 or t_req > span_total:
                return None
            idx_next = t_req + steps[wk] - off
            if not (0 <= idx_next < cur.shape[1] and cur[allow_idx[w_req], idx_next].any()):
                return None
            prv = np.zeros((K, 1), dtype=bool)
            prv[wk, 0] = True
            off = t_req
            cur = prv
            reach_list[rr - rL] = (off, cur)
            continue

        lo_dt = max(0, off - max(steps))
        hi_dt = min(span_total + 1, off + cur.shape[1] - min(steps))
        if hi_dt <= lo_dt:
            return None
        W = hi_dt - lo_dt
        prv = np.zeros((K, W), dtype=bool)
        for wk, w_cand in enumerate(ws):
            st = steps[wk]
            s0 = max(lo_dt, off - st)
            s1 = min(hi_dt, off + cur.shape[1] - st)
            if s1 > s0:
                prv[wk, (s0 - lo_dt) : (s1 - lo_dt)] = cur[allow_idx[w_cand], (s0 + st - off) : (s1 + st - off)].any(axis=0)
        cols = np.flatnonzero(prv.any(axis=0))
        if cols.size == 0:
            return None
        off = lo_dt + int(cols[0])
        cur = prv[:, cols[0] : cols[-1] + 1]
        reach_list[rr - rL] = (off, cur)

    return reach_list


def bridge_segment_cropped(rL, tL, wL, rR, tR, wR, is_tail, rR_min, rR_max, pre_m20, post_m20, S, ws, w2k, dur, allowed_after, trusted_map, target_dat, eval_cums, cell_obs, is_1d_day, beam_cap=550, soft_single_map=None):
    """Bridges a single segment `(rL -> rR)` or tail `(rL -> >= 3110400)` with cropped `exact_reach` + DAT pruning + `cell_obs` guard."""
    dyL = tL // 1440
    lo0, spn0 = dur[wL]
    t_after_L = tL + lo0 + int(S[3 * rL + 1]) % spn0
    e0 = min(3110400, t_after_L)
    m20_init = list(pre_m20)
    cur_dy0 = dyL
    for dy in range(dyL, (e0 - 1) // 1440 + 1 if e0 > tL else dyL):
        if dy > cur_dy0:
            if target_dat is not None and predict_day_3slot(m20_init) != target_dat[cur_dy0]:
                return None
            m20_init = [0] * 20
            cur_dy0 = dy
        m20_init[wL] += min(e0, (dy + 1) * 1440) - max(tL, dy * 1440)
    if t_after_L >= (cur_dy0 + 1) * 1440 and cur_dy0 < 2160:
        if target_dat is not None and predict_day_3slot(m20_init) != target_dat[cur_dy0]:
            return None
        m20_init = [0] * 20
        cur_dy0 += 1

    exact_reach = None
    if not is_tail:
        exact_reach = compute_cropped_exact_reach(rL, tL, rR, tR, wR, ws, w2k, dur, allowed_after, S, trusted_map)
        if exact_reach is None:
            return None
        off1, arr1 = exact_reach[1]
        dt0 = t_after_L - tL - off1
        allow0 = [w2k[wn] for wn in allowed_after[wL]]
        if not (0 <= dt0 < arr1.shape[1] and arr1[allow0, dt0].any()):
            return None

    max_r_step = (rR - 1) if not is_tail else rR_max
    if is_tail and rL == max_r_step and t_after_L >= 3110400:
        return [(tL, wL, rL)]

    beam = [(0.0, t_after_L, wL, cur_dy0, tuple(m20_init), [(tL, wL, rL)])]
    solved_segment = None
    allow_idx = {w: [w2k[wn] for wn in allowed_after[w]] for w in ws}

    for r in range(rL + 1, max_r_step + 1):
        q_int = int(S[3 * r]) % 100000
        q_u = q_int / 100000.0
        dd_r = int(S[3 * r + 1])
        forced_tw = trusted_map.get(r)
        er_next = exact_reach[r + 1 - rL] if exact_reach is not None else None
        buckets = defaultdict(list)

        for sc, t, pw, cdy, m20_t, path in beam:
            if is_tail and t >= 3110400:
                continue
            if forced_tw is not None and t != forced_tw[0]:
                continue
            cands_w = [forced_tw[1]] if forced_tw is not None else allowed_after[pw]
            cums = eval_cums((t // 1440) % 360, t % 1440, pw)
            gm_pw = tuple(u in allowed_after[pw] for u in ws)
            ckey = ((t // 1440) % 360, 0 if is_1d_day else (t % 1440), gm_pw)
            existing_pts = cell_obs.get(ckey)

            for w in cands_w:
                if w not in allowed_after[pw]:
                    continue
                lo, spn = dur[w]
                tn = t + lo + dd_r % spn

                if er_next is not None:
                    off_n, arr_n = er_next
                    idx_n = tn - tL - off_n
                    if not (0 <= idx_n < arr_n.shape[1] and arr_n[allow_idx[w], idx_n].any()):
                        continue
                elif is_tail:
                    if tn >= 3110400 and not (rR_min <= r <= rR_max):
                        continue
                    if tn < 3110400 and r == rR_max:
                        continue

                e = min(3110400, tn)
                ndy = cdy
                nm = list(m20_t)
                dat_valid = True
                if t < 3110400 and target_dat is not None:
                    for dy in range(t // 1440, (e - 1) // 1440 + 1):
                        while ndy < dy:
                            if ndy < 2160 and predict_day_3slot(nm) != target_dat[ndy]:
                                dat_valid = False; break
                            nm = [0] * 20
                            ndy += 1
                        if not dat_valid:
                            break
                        nm[w] += min(e, (dy + 1) * 1440) - max(t, dy * 1440)
                    if not dat_valid:
                        continue
                    while ndy < 2160 and tn >= (ndy + 1) * 1440:
                        if predict_day_3slot(nm) != target_dat[ndy]:
                            dat_valid = False; break
                        nm = [0] * 20
                        ndy += 1
                    if not dat_valid:
                        continue
                    if ndy < 2160 and sum(nm) > 0:
                        td = target_dat[ndy]
                        if td[2] == -1 and any(nm[u] >= 60 for u in range(5, 20, 2)):
                            continue
                        if td[1] == -1 and any(((sum(nm[u] for u in range(20) if GRP[u] == g) * (5 if g >= 4 else 4)) // 4) >= 300 for g in (1, 2, 4, 6, 8, 10, 12, 14, 16, 18) if g != td[0]):
                            continue
                        rem_day = 1440 - sum(nm)
                        s_td0 = ((sum(nm[u] for u in range(20) if GRP[u] == td[0]) + rem_day) * (5 if td[0] >= 4 else 4)) // 4
                        if any(((sum(nm[u] for u in range(20) if GRP[u] == g) * (5 if g >= 4 else 4)) // 4) > s_td0 for g in (1, 2, 4, 6, 8, 10, 12, 14, 16, 18) if g != td[0]):
                            continue
                    if not is_tail and r == rR - 1 and tn < 3110400 and sum(post_m20) > 0:
                        dyR_now = tn // 1440
                        if ndy == dyR_now:
                            comb = [nm[u] + post_m20[u] for u in range(20)]
                            if sum(comb) == 1440 and predict_day_3slot(comb) != target_dat[dyR_now]:
                                continue

                wk = w2k[w]
                c_lo = 0.0 if wk == 0 else cums[wk - 1]
                c_hi = cums[wk]
                if c_hi <= c_lo + 1e-9 and forced_tw is None:
                    dist = 0.25 + min(abs(q_u - c_lo), abs(q_u - c_hi))
                else:
                    dist = 0.0 if (c_lo <= q_u < c_hi) else min(abs(q_u - c_lo), abs(q_u - c_hi))

                inv_pen = 0.0
                if existing_pts is not None:
                    for qo, wko in existing_pts:
                        if (q_int < qo and wk > wko) or (q_int > qo and wk < wko):
                            inv_pen += 50.0; break

                nsc = sc - (dist * 8.0) - inv_pen
                if soft_single_map is not None and soft_single_map.get(r) == (t, w):
                    nsc += 6.0
                npath = path + [(t, w, r)]
                if is_tail and tn >= 3110400:
                    if solved_segment is None or nsc > solved_segment[0]:
                        solved_segment = (nsc, npath)
                    continue
                gsig = tuple(nm[u] // 60 for u in ws if nm[u] >= 60)
                buckets[(tn, w, gsig)].append((nsc, tn, w, ndy, tuple(nm), npath))

        if not is_tail and r == rR - 1:
            all_end = [st for lst in buckets.values() for st in lst]
            if all_end:
                all_end.sort(key=lambda x: x[0], reverse=True)
                solved_segment = (all_end[0][0], all_end[0][5])
            break

        nxt = []
        for lst in buckets.values():
            lst.sort(key=lambda x: x[0], reverse=True)
            nxt.extend(lst[:2])
        nxt.sort(key=lambda x: x[0], reverse=True)
        beam = nxt[:beam_cap]
        if not beam:
            break

    return solved_segment[1] if solved_segment is not None else None


def bridge_all_gaps_fast(pool: str, grows_init, S, meta, gd, trusted_map, dats, zones, is_1d_day: bool, soft_single_map=None):
    ws = [int(x) for x in meta["weathers"]]
    w2k = {w: i for i, w in enumerate(ws)}
    dur = {int(k): (int(v[0]), int(v[1])) for k, v in meta["dur"].items()}
    allowed_after = {pw: [w for w in ws if str(w) not in gd or pw in gd[str(w)]] for pw in ws}
    target_dat = dats[zones[0]] if zones else None

    trusted_twr = [(t, w, r) for r, (t, w) in sorted(trusted_map.items())]
    n_tr_pairs = sum(1 for r in trusted_map if r - 1 in trusted_map)
    seed_twr = trusted_twr if (is_1d_day or n_tr_pairs >= 700 or not grows_init) else grows_init
    eval_cums = fit_b1_guide_cums(seed_twr, S, ws, gd, 36 if is_1d_day else 24, 1 if is_1d_day else 48)

    cell_obs = defaultdict(list)
    for r, (t, w) in sorted(trusted_map.items()):
        if r - 1 in trusted_map:
            pw = trusted_map[r - 1][1]
            gm = tuple(u in allowed_after[pw] for u in ws)
            ckey = ((t // 1440) % 360, 0 if is_1d_day else (t % 1440), gm)
            cell_obs[ckey].append((int(S[3 * r]) % 100000, w2k[w]))

    cur_grows = list(grows_init)
    v_maps_tr = {"v5": trusted_map}
    ec = meta.get("end_cands") or [int(meta["last"]), int(meta["last"])]
    rR_min, rR_max = int(ec[0]), int(ec[-1])

    for pad_mode in ([999, 1, 2, 5, 15] if is_1d_day else [1, 2, 5, 30]):
        brk_idx, gate_v, v_mis, bad_tr_r, bad_days, _ = eval_traj_metrics(cur_grows, S, meta, gd, v_maps_tr, dats, zones)
        inv_indices = set()
        tmp_cells = defaultdict(list)
        for i in range(1, len(cur_grows)):
            t1, w1, r1 = cur_grows[i - 1]
            t2, w2, r2 = cur_grows[i]
            gm = tuple(u in allowed_after[w1] for u in ws)
            ckey = ((t2 // 1440) % 360, 0 if is_1d_day else (t2 % 1440), gm)
            tmp_cells[ckey].append((int(S[3 * r2]) % 100000, w2k[w2], i))
        for pts in tmp_cells.values():
            if len(pts) > 1:
                pts_s = sorted(pts, key=lambda x: (x[0], x[1]))
                mx_k = -1
                for q_p, wk_p, idx_p in pts_s:
                    if wk_p < mx_k:
                        inv_indices.add(idx_p)
                        for q2, wk2, idx2 in pts_s:
                            if q2 <= q_p and wk2 > wk_p:
                                inv_indices.add(idx2)
                    mx_k = max(mx_k, wk_p)

        if not brk_idx and not gate_v and v_mis["v5"] == 0 and not bad_days and not inv_indices:
            return cur_grows

        r0_base = cur_grows[0][2]
        N = len(cur_grows)
        idx_of = lambda r: r - r0_base
        tr_idx_sorted = sorted({idx_of(r) for r in trusted_map if 0 <= idx_of(r) < N} | {0})

        if pad_mode == 999:
            mc_idx = [0]
            for a in tr_idx_sorted[1:]:
                ra = r0_base + a
                ta, wa = trusted_map.get(ra, (cur_grows[a][0], cur_grows[a][1]))
                ea = ta + dur[wa][0] + int(S[3 * ra + 1]) % dur[wa][1]
                if (ta // 1440) < (ea // 1440) or a == tr_idx_sorted[-1]:
                    mc_idx.append(a)
            intervals = [(a, b) for a, b in zip(mc_idx, mc_idx[1:]) if b > a + 1]
            if mc_idx[-1] < N - 1:
                intervals.append((mc_idx[-1], N))
        else:
            bad_i = set(brk_idx) | set(gate_v) | inv_indices
            for r in bad_tr_r:
                if 0 <= idx_of(r) < N:
                    bad_i.add(idx_of(r))
            bds = set(bad_days)
            for i, (t, w, r) in enumerate(cur_grows):
                lo, spn = dur[w]
                e = t + lo + int(S[3 * r + 1]) % spn
                for dy in range(t // 1440, min(2159, (e - 1) // 1440) + 1):
                    if dy in bds:
                        bad_i.add(i)
            intervals = []
            for bi in sorted(bad_i):
                r_bi = r0_base + bi
                need_tr = (pad_mode >= 2) or (r_bi in trusted_map and cur_grows[bi][:2] != trusted_map[r_bi]) or (bi in brk_idx)
                t_bi = cur_grows[bi][0]
                dy_lo = max(0, t_bi // 1440 - pad_mode)
                dy_hi = min(2159, t_bi // 1440 + pad_mode)
                if need_tr:
                    cL = [a for a in tr_idx_sorted if a < bi and trusted_map.get(r0_base + a, (cur_grows[a][0], 0))[0] <= dy_lo * 1440]
                    iL = cL[-1] if cL else 0
                    cR = [a for a in tr_idx_sorted if a > bi and trusted_map.get(r0_base + a, (cur_grows[a][0], 0))[0] >= (dy_hi + 1) * 1440]
                    iR = cR[0] if cR else N
                else:
                    iL = bi
                    while iL > 0 and cur_grows[iL][0] > dy_lo * 1440:
                        iL -= 1
                    iR = bi + 1
                    while iR < N and cur_grows[iR][0] < (dy_hi + 1) * 1440:
                        iR += 1
                if intervals and iL <= intervals[-1][1]:
                    intervals[-1] = (intervals[-1][0], max(intervals[-1][1], iR))
                else:
                    intervals.append((iL, iR))

        iter_intervals = intervals if pad_mode == 999 else list(reversed(intervals))
        for iL, iR in iter_intervals:
            r0_base = cur_grows[0][2]
            N = len(cur_grows)
            rL = r0_base + iL
            tL, wL = trusted_map.get(rL, (cur_grows[iL][0], cur_grows[iL][1]))
            is_tail = (iR >= N)
            rR, tR, wR = (0, 0, 0) if is_tail else (r0_base + iR, *trusted_map.get(r0_base + iR, (cur_grows[iR][0], cur_grows[iR][1])))

            dyL = tL // 1440
            pre_m20 = [0] * 20
            for ii in range(max(0, iL - 35), iL):
                ti, wi, ri = cur_grows[ii]
                lo, spn = dur[wi]
                ei = min(tL, ti + lo + int(S[3 * ri + 1]) % spn)
                if ei > dyL * 1440 and ti < tL:
                    pre_m20[wi] += min(ei, (dyL + 1) * 1440) - max(ti, dyL * 1440)

            post_m20 = [0] * 20
            if not is_tail and tR < 3110400:
                dyR = tR // 1440
                if pad_mode == 999:
                    eR = min(3110400, tR + dur[wR][0] + int(S[3 * rR + 1]) % dur[wR][1])
                    if eR >= (dyR + 1) * 1440:
                        post_m20[wR] += (dyR + 1) * 1440 - tR
                else:
                    for ii in range(iR, min(len(cur_grows), iR + 35)):
                        ri = r0_base + ii
                        ti, wi = (tR, wR) if ii == iR else (cur_grows[ii][0], cur_grows[ii][1])
                        if ti >= (dyR + 1) * 1440:
                            break
                        lo, spn = dur[wi]
                        ei = min(3110400, ti + lo + int(S[3 * ri + 1]) % spn)
                        if ei > dyR * 1440:
                            post_m20[wi] += min(ei, (dyR + 1) * 1440) - max(ti, dyR * 1440)

            seg_rows = bridge_segment_cropped(
                rL, tL, wL, rR, tR, wR, is_tail, rR_min, rR_max, pre_m20, post_m20, S, ws, w2k, dur, allowed_after, trusted_map, target_dat, eval_cums, cell_obs, is_1d_day, beam_cap=(220 if is_1d_day else 550), soft_single_map=soft_single_map
            )
            if seg_rows is not None:
                cur_grows = (cur_grows[:iL] + seg_rows + cur_grows[iR:]) if not is_tail else (cur_grows[:iL] + seg_rows)
                if pad_mode == 999:
                    for idx_s in range(1, len(seg_rows)):
                        pw_s = seg_rows[idx_s - 1][1]
                        ts_s, ws_s, rs_s = seg_rows[idx_s]
                        gm_s = tuple(u in allowed_after[pw_s] for u in ws)
                        cell_obs[((ts_s // 1440) % 360, 0, gm_s)].append((int(S[3 * rs_s]) % 100000, w2k[ws_s]))

    return cur_grows


def synthesize_1022_from_scratch(S, v5_full, dats, zones, gd):
    """Synthesizes Batallia Downs [S] (`1022`) from `t = 0` (`r0 = 35036`) to `last = 52582` directly from `v5` + `dats`."""
    ws = [0, 1, 2, 3, 8, 12]
    w2k = {w: i for i, w in enumerate(ws)}
    dur = {0: (90, 180), 1: (90, 210), 2: (90, 150), 3: (120, 180), 8: (90, 180), 12: (60, 120)}
    meta = {"weathers": ws, "dur": {str(k): list(v) for k, v in dur.items()}, "start": 35036, "last": 52582, "end_cands": [52582, 52582]}
    allowed_after = {pw: [w for w in ws if str(w) not in gd or pw in gd[str(w)]] for pw in ws}
    target_dat = dats[zones[0]]

    multi_rows = [(t, w, r, src) for t, q, w, r, src, ism in v5_full if ism]
    trusted = {r: (t, w) for t, w, r, _ in multi_rows}
    soft_single = {r: (t, w) for t, q, w, r, src, ism in v5_full if not ism}
    filtered_outliers = []

    v5_twr = [(t, w, r) for t, q, w, r, _, _ in v5_full]
    eval_cums = fit_b1_guide_cums(v5_twr, S, ws, gd, 24, 48)
    cell_obs = defaultdict(list)
    for r, (t, w) in sorted(trusted.items()):
        if r - 1 in trusted:
            pw = trusted[r - 1][1]
            gm = tuple(u in allowed_after[pw] for u in ws)
            cell_obs[((t // 1440) % 360, t % 1440, gm)].append((int(S[3 * r]) % 100000, w2k[w]))

    # Only split at midnight-crossing trusted anchors so NO partial day ever discards runner-up DAT histograms before 24:00!
    tr_sorted = sorted(trusted.keys())
    split_anchors = []
    for r_m in tr_sorted:
        tm, wm = trusted[r_m]
        em = tm + dur[wm][0] + int(S[3 * r_m + 1]) % dur[wm][1]
        if (tm // 1440) < (em // 1440) or r_m == tr_sorted[-1]:
            split_anchors.append(r_m)

    r_first = split_anchors[0]
    t_first, w_first = trusted[r_first]
    dy_first = t_first // 1440
    post_first = [0] * 20
    if t_first + dur[w_first][0] + int(S[3 * r_first + 1]) % dur[w_first][1] >= (dy_first + 1) * 1440:
        post_first[w_first] += (dy_first + 1) * 1440 - t_first
    grows = []
    for r0_cand in (35036, 35041):
        seg0 = None
        for w0 in [2, 0, 8, 1, 3, 12]:
            seg0 = bridge_segment_cropped(r0_cand, 0, w0, r_first, t_first, w_first, False, 52582, 52583, [0] * 20, post_first, S, ws, w2k, dur, allowed_after, trusted, target_dat, eval_cums, cell_obs, False, beam_cap=650, soft_single_map=soft_single)
            if seg0 is not None:
                break
        if seg0 is not None:
            grows.extend(seg0)
            meta["start"] = r0_cand
            break
    if not grows:
        return None, meta, trusted, multi_rows, filtered_outliers

    for rL, rR in zip(split_anchors, split_anchors[1:]):
        tL, wL = trusted[rL]
        tR, wR = trusted[rR]
        if rR == rL + 1:
            grows.append((tL, wL, rL))
            continue
        dyL = tL // 1440
        pre_m20 = [0] * 20
        for ti, wi, ri in grows[-35:]:
            ei = min(tL, ti + dur[wi][0] + int(S[3 * ri + 1]) % dur[wi][1])
            if ei > dyL * 1440 and ti < tL:
                pre_m20[wi] += min(ei, (dyL + 1) * 1440) - max(ti, dyL * 1440)
        dyR = tR // 1440
        post_m20 = [0] * 20
        eR = min(3110400, tR + dur[wR][0] + int(S[3 * rR + 1]) % dur[wR][1])
        if eR >= (dyR + 1) * 1440:
            post_m20[wR] += (dyR + 1) * 1440 - tR
        seg = bridge_segment_cropped(rL, tL, wL, rR, tR, wR, False, 52582, 52583, pre_m20, post_m20, S, ws, w2k, dur, allowed_after, trusted, target_dat, eval_cums, cell_obs, False, beam_cap=650, soft_single_map=soft_single)
        if seg is None:
            print(f"  [1022 gap fail at rL={rL} ({tL},{wL}) -> rR={rR} ({tR},{wR})]", flush=True)
            return None, meta, trusted, multi_rows, filtered_outliers
        grows.extend(seg)
        for idx_s in range(1, len(seg)):
            pw_s = seg[idx_s - 1][1]
            ts_s, ws_s, rs_s = seg[idx_s]
            gm_s = tuple(u in allowed_after[pw_s] for u in ws)
            cell_obs[((ts_s // 1440) % 360, ts_s % 1440, gm_s)].append((int(S[3 * rs_s]) % 100000, w2k[ws_s]))

    # Bridge tail `r_last -> 52582..52583`
    r_last = tr_sorted[-1]
    tL, wL = trusted[r_last]
    dyL = tL // 1440
    pre_m20 = [0] * 20
    for ti, wi, ri in grows[-35:]:
        ei = min(tL, ti + dur[wi][0] + int(S[3 * ri + 1]) % dur[wi][1])
        if ei > dyL * 1440 and ti < tL:
            pre_m20[wi] += min(ei, (dyL + 1) * 1440) - max(ti, dyL * 1440)
    tail_seg = bridge_segment_cropped(r_last, tL, wL, 0, 0, 0, True, 52582, 52583, pre_m20, [0] * 20, S, ws, w2k, dur, allowed_after, trusted, target_dat, eval_cums, cell_obs, False, beam_cap=650, soft_single_map=soft_single)
    if tail_seg is None:
        return None, meta, trusted, multi_rows, filtered_outliers
    grows.extend(tail_seg)
    meta["last"] = grows[-1][2]
    meta["end_cands"] = [grows[-1][2], grows[-1][2]]
    gmap = {r: (t, w) for t, w, r in grows}
    for t, q, w, r, src, ism in v5_full:
        if not ism:
            if gmap.get(r) == (t, w):
                trusted[r] = (t, w)
            else:
                filtered_outliers.append({"r": r, "v5_t": t, "v5_w": w, "src": src})
    return grows, meta, trusted, multi_rows, filtered_outliers


def solve_1061_deterministic(base_dir: Path, out_dir: Path, S, dats):
    """Solves Reisenjima Sanctorium (`1061`, Zone `293`) over all `182,986` deterministic rolls (`15 + DD % 5`, `gd = {}`)."""
    pool = "1061"
    t_p = time.time()
    meta = json.loads((base_dir / "meta/pools/1061.json").read_bytes())
    ws = [int(x) for x in meta["weathers"]]
    K = len(ws)
    w2k = {w: i for i, w in enumerate(ws)}
    gd = {}
    zones = [293]
    target_dat = dats[293]
    v5_full = load_v5_with_sources(base_dir / "rolls/current/1061.txt")
    multi_rows = [(t, w, r, src) for t, q, w, r, src, ism in v5_full if ism]
    v5_by_r = {r: w for t, q, w, r, _, _ in v5_full}

    N = 182986
    steps = (S[1 : 3 * N : 3] % 5).astype(np.int64) + 15
    t_arr = np.zeros(N + 1, dtype=np.int64)
    t_arr[1:] = np.cumsum(steps)
    q_arr = (S[0 : 3 * N : 3] % 100000).astype(np.int32)

    print(f"\n=== WAVE-4 DETERMINISTIC: POOL 1061 (K={K}, rolls={N}, v5={len(v5_full)}, multi={len(multi_rows)}) ===", flush=True)

    # Initial training set: ONLY the 72,372 observed v5 rolls (every single (d,m) has 0 inversions!)
    obs_r = np.array(sorted(v5_by_r.keys()), dtype=np.int32)
    gm_all = tuple([True] * K)

    # First fit a fast `24x48` guide on the `72,372` observed rolls so we can synthesize a 100%-DAT-exact, 0-inversion 182,986-roll schedule!
    def fit_on_subset(r_indices, Md, Mh):
        state_map, occ_d, occ_m = {}, [], []
        pair_s = np.zeros(len(r_indices), dtype=np.int32)
        qs = q_arr[r_indices].astype(np.float64)
        rks = np.array([w2k[w_sched[int(r)]] for r in r_indices], dtype=np.int32)
        gms = np.ones((len(r_indices), K), dtype=bool)
        for idx, r in enumerate(r_indices):
            ti = int(t_arr[r])
            de, me = (ti // 1440) % 360, ti % 1440
            s = state_map.get((de, me))
            if s is None:
                s = len(occ_d); state_map[(de, me)] = s; occ_d.append(de); occ_m.append(me)
            pair_s[idx] = s
        Bd_i, Dd = basis_1d_b1_any(360, Md)
        Bh_i, Dh = basis_1d_b1_any(1440, Mh)
        B_occ = build_B_occ_csr(Bd_i / Dd, Bh_i / Dh, np.array(occ_d, dtype=np.int32), np.array(occ_m, dtype=np.int32), 2)
        A_b, err_b = fit_boosted_obs_hinge_2d(Md, Mh, K, "B1", B_occ, pair_s, qs, rks, gms)
        return A_b, err_b, Bd_i, Dd, Bh_i, Dh

    w_sched = [0] * N
    for r, w in v5_by_r.items():
        w_sched[r] = w

    # Fit `24x48` guide directly on the `72,372` observed v5 rolls!
    A_g, err_obs24, Bd_g, Dd_g, Bh_g, Dh_g = fit_on_subset(obs_r, 24, 48)
    print(f"  1061 guide B1 24x48 on 72,372 observed rolls: obs_err={err_obs24}", flush=True)
    A_3d = np.transpose(A_g.reshape(K, 24, 48), (1, 2, 0))
    day_mh_k = np.tensordot(Bd_g / Dd_g, A_3d, axes=([1], [0]))  # (360, 48, K)

    # Precompute cums for every `(d, m)` (`360 * 1440 = 518,400` entries -> vectorized in 0.2s!)
    Bh_f = Bh_g / Dh_g  # (1440, 48)
    raw_dm = np.maximum(0.0, np.einsum("dhk,mh->dmk", day_mh_k, Bh_f))  # (360, 1440, K)
    tot_dm = raw_dm.sum(axis=2, keepdims=True)
    cut_dm = np.where(256.0 * raw_dm < 10.0 * tot_dm, 0.0, raw_dm)
    sum_cut = np.maximum(1e-12, cut_dm.sum(axis=2, keepdims=True))
    cums_dm = np.cumsum(cut_dm / sum_cut, axis=2)  # (360, 1440, K)

    # Populate unobserved rolls initially from `cums_dm`, while strictly honoring `cell_obs[(d, m)]`!
    cell_obs = defaultdict(list)
    for r, w in v5_by_r.items():
        ti = int(t_arr[r])
        cell_obs[((ti // 1440) % 360, ti % 1440)].append((int(q_arr[r]), w2k[w]))

    for r in range(N):
        if r in v5_by_r:
            continue
        ti = int(t_arr[r])
        d, m = (ti // 1440) % 360, ti % 1440
        qi = int(q_arr[r])
        qu = qi / 100000.0
        c = cums_dm[d, m]
        wk = int(np.searchsorted(c, qu, side="right"))
        if wk >= K:
            wk = K - 1
        # Enforce monotonicity with any observed rolls in `(d, m)`
        pts = cell_obs.get((d, m))
        if pts:
            lo_k = max([wko for qo, wko in pts if qo <= qi], default=0)
            hi_k = min([wko for qo, wko in pts if qo >= qi], default=K - 1)
            wk = min(max(wk, lo_k), hi_k)
        w_sched[r] = ws[wk]

    # Check how many of the 2,160 client DAT days already match!
    day_rolls = [[] for _ in range(2160)]
    mins = [[0] * 20 for _ in range(2160)]
    for r in range(N):
        ti = int(t_arr[r])
        ei = min(3110400, int(t_arr[r + 1]))
        w = w_sched[r]
        for dy in range(ti // 1440, (ei - 1) // 1440 + 1):
            dm = min(ei, (dy + 1) * 1440) - max(ti, dy * 1440)
            mins[dy][w] += dm
            day_rolls[dy].append((r, dm))

    bad_days = [dy for dy in range(2160) if predict_day_3slot(mins[dy]) != target_dat[dy]]
    print(f"  1061 blind 24x48 projection DAT 293 agreement: {2160 - len(bad_days)} / 2160 (missed={len(bad_days)})", flush=True)

    # Fix each missed unobserved day via local DP / beam over only the unobserved rolls of day `dy`!
    for dy in bad_days:
        td = target_dat[dy]
        fixed_m = [0] * 20
        free_items = []
        for r, dm in day_rolls[dy]:
            # Only modify rolls that do NOT cross midnight into an adjacent day AND are unobserved!
            if ( r in v5_by_r ) or ( int(t_arr[r]) // 1440 != (min(3110400, int(t_arr[r + 1])) - 1) // 1440 ):
                fixed_m[w_sched[r]] += dm
            else:
                ti = int(t_arr[r])
                d, m = (ti // 1440) % 360, ti % 1440
                qi = int(q_arr[r])
                pts = cell_obs.get((d, m))
                lo_k = max([wko for qo, wko in pts if qo <= qi], default=0) if pts else 0
                hi_k = min([wko for qo, wko in pts if qo >= qi], default=K - 1) if pts else K - 1
                free_items.append((r, dm, d, m, qi, lo_k, hi_k))

        # Mini-beam across `free_items` (~80 rolls of 15..19m on day `dy`)
        beam = [(0.0, tuple(fixed_m), [])]
        for r, dm, d, m, qi, lo_k, hi_k in free_items:
            qu = qi / 100000.0
            c = cums_dm[d, m]
            buckets = defaultdict(list)
            for sc, nm_t, choices in beam:
                for wk in range(lo_k, hi_k + 1):
                    c_lo = 0.0 if wk == 0 else float(c[wk - 1])
                    c_hi = float(c[wk])
                    if c_hi <= c_lo + 1e-9:
                        dist = 0.25 + min(abs(qu - c_lo), abs(qu - c_hi))
                    else:
                        dist = 0.0 if (c_lo <= qu < c_hi) else min(abs(qu - c_lo), abs(qu - c_hi))
                    w = ws[wk]
                    nm = list(nm_t)
                    nm[w] += dm
                    if td[1] == -1 and w != td[0] and ((nm[w] * 5) // 4) >= 300:
                        continue
                    rem = 1440 - sum(nm)
                    if any(((nm[u] * 5) // 4) > (((nm[td[0]] + rem) * 5) // 4) for u in ws if u != td[0]):
                        continue
                    gsig = tuple(nm[u] // 15 for u in ws if nm[u] >= 15)
                    buckets[gsig].append((sc - dist * 8.0, tuple(nm), choices + [(r, w, d, m, qi, wk)]))
            nxt = []
            for lst in buckets.values():
                lst.sort(key=lambda x: x[0], reverse=True)
                nxt.extend(lst[:2])
            nxt.sort(key=lambda x: x[0], reverse=True)
            beam = nxt[:600]
            if not beam:
                break

        valid_end = [st for st in beam if predict_day_3slot(st[1]) == td]
        if valid_end:
            valid_end.sort(key=lambda x: x[0], reverse=True)
            mins[dy] = list(valid_end[0][1])
            for r, w, d, m, qi, wk in valid_end[0][2]:
                w_sched[r] = w
                cell_obs[(d, m)].append((qi, wk))

    rem_bad_list = [dy for dy in range(2160) if predict_day_3slot(mins[dy]) != target_dat[dy]]
    # Second pass on any remaining missed day (e.g. 1 day) allowing unobserved midnight-straddling boundary rolls while keeping adjacent day DAT valid!
    for dy in rem_bad_list:
        td = target_dat[dy]
        fixed_m = [0] * 20
        free_items = []
        for r, dm in day_rolls[dy]:
            if r in v5_by_r:
                fixed_m[w_sched[r]] += dm
            else:
                ti = int(t_arr[r])
                ei = min(3110400, int(t_arr[r + 1]))
                d, m = (ti // 1440) % 360, ti % 1440
                qi = int(q_arr[r])
                pts = cell_obs.get((d, m))
                lo_k = max([wko for qo, wko in pts if qo <= qi], default=0) if pts else 0
                hi_k = min([wko for qo, wko in pts if qo >= qi], default=K - 1) if pts else K - 1
                adj_info = None
                if (ti // 1440) != ((ei - 1) // 1440):
                    dy_adj = (ti // 1440) if (ti // 1440) != dy else ((ei - 1) // 1440)
                    dm_adj = min(ei, (dy_adj + 1) * 1440) - max(ti, dy_adj * 1440)
                    adj_info = (dy_adj, dm_adj, w_sched[r])
                free_items.append((r, dm, d, m, qi, lo_k, hi_k, adj_info))
        beam = [(0.0, tuple(fixed_m), [])]
        for r, dm, d, m, qi, lo_k, hi_k, adj_info in free_items:
            qu = qi / 100000.0
            c = cums_dm[d, m]
            buckets = defaultdict(list)
            for sc, nm_t, choices in beam:
                for wk in range(lo_k, hi_k + 1):
                    w = ws[wk]
                    if adj_info is not None and w != adj_info[2]:
                        dy_adj, dm_adj, old_w = adj_info
                        m_adj = list(mins[dy_adj])
                        m_adj[old_w] -= dm_adj
                        m_adj[w] += dm_adj
                        if predict_day_3slot(m_adj) != target_dat[dy_adj]:
                            continue
                    c_lo = 0.0 if wk == 0 else float(c[wk - 1])
                    c_hi = float(c[wk])
                    dist = (0.25 + min(abs(qu - c_lo), abs(qu - c_hi))) if c_hi <= c_lo + 1e-9 else (0.0 if (c_lo <= qu < c_hi) else min(abs(qu - c_lo), abs(qu - c_hi)))
                    nm = list(nm_t); nm[w] += dm
                    if td[1] == -1 and w != td[0] and ((nm[w] * 5) // 4) >= 300:
                        continue
                    gsig = tuple(nm[u] // 15 for u in ws if nm[u] >= 15)
                    buckets[gsig].append((sc - dist * 8.0, tuple(nm), choices + [(r, w, d, m, qi, wk, adj_info)]))
            nxt = []
            for lst in buckets.values():
                lst.sort(key=lambda x: x[0], reverse=True)
                nxt.extend(lst[:4])
            nxt.sort(key=lambda x: x[0], reverse=True)
            beam = nxt[:3000]
            if not beam:
                break
        valid_end = [st for st in beam if predict_day_3slot(st[1]) == td]
        if valid_end:
            valid_end.sort(key=lambda x: x[0], reverse=True)
            mins[dy] = list(valid_end[0][1])
            for r, w, d, m, qi, wk, adj_info in valid_end[0][2]:
                if adj_info is not None and w != adj_info[2]:
                    dy_adj, dm_adj, old_w = adj_info
                    mins[dy_adj][old_w] -= dm_adj
                    mins[dy_adj][w] += dm_adj
                w_sched[r] = w
                cell_obs[(d, m)].append((qi, wk))

    rem_bad = sum(1 for dy in range(2160) if predict_day_3slot(mins[dy]) != target_dat[dy])
    print(f"  1061 after day-level DAT reconciliation: rem_bad_dat={rem_bad}", flush=True)
    if rem_bad > 0:
        return

    all_r = np.arange(1, N, dtype=np.int32)
    r0_twr = (0, w_sched[0], 0)
    for Md, Mh in [(24, 48), (36, 48), (36, 96), (72, 48), (72, 96), (72, 144)]:
        t0 = time.time()
        A_b, err_b, Bd_i, Dd, Bh_i, Dh = fit_on_subset(all_r, Md, Mh)
        print(f"  1061 B1 {Md:>3}x{Mh:<3} ({Md*Mh*K:>5}p): traj_err={err_b:>3} ({round(time.time()-t0, 2)}s)", flush=True)
        if err_b == 0:
            sol = verify_and_save_b1(pool, "standalone_b1", out_dir, Md, Mh, K, Bd_i, Bh_i, A_b, S, meta, ws, gd, r0_twr, N - 1, multi_rows, v5_full, [], dats, zones)
            if sol is not None:
                print(f"    *** SOLVED STANDALONE_B1 POOL 1061 AT B1 {Md}x{Mh} ({Md*Mh*K}p, scale={sol['scale']})! v5={sol['v5_matched_rows']}/{sol['v5_total_rows']} DATs={sol['dat_matches']} ({round(time.time()-t_p, 1)}s) ***", flush=True)
                return


def main():
    base_dir = Path(sys.argv[1])
    out_dir = Path(sys.argv[2])
    pools = sys.argv[3:]
    out_dir.mkdir(parents=True, exist_ok=True)

    S = np.load(base_dir / "stream/mt19937_4357.npy", mmap_mode="r")
    gv4 = json.loads((base_dir / "meta/gates.json").read_bytes())
    pg = json.loads((base_dir / "meta/pool_groups.json").read_bytes())
    dats = load_dats(base_dir)

    for pool in pools:
        if any(out_dir.glob(f"*_b1_{pool}.json")):
            print(f"[SKIP {pool}: already solved]", flush=True)
            continue

        if pool == "1061":
            solve_1061_deterministic(base_dir, out_dir, S, dats)
            continue

        t_p = time.time()
        v5_full = load_v5_with_sources(base_dir / f"rolls/current/{pool}.txt")
        gd = dict(gv4.get(pool, EXTRA_GATES.get(pool, {})))
        raw_zones = pg.get(pool) or EXTRA_PG.get(pool, [])
        zones = [z for z in raw_zones if z in dats]

        if pool == "1022":
            print(f"\n=== WAVE-4 FROM-SCRATCH: POOL 1022 (zones={zones}, v5={len(v5_full)}) ===", flush=True)
            t_rb = time.time()
            grows, meta, trusted, multi_rows, filtered_outliers = synthesize_1022_from_scratch(S, v5_full, dats, zones, gd)
            if grows is None:
                print("  [ABORT 1022: initial synthesis failed]", flush=True)
                continue
            ws = [int(x) for x in meta["weathers"]]
            K = len(ws)
            w2k = {w: i for i, w in enumerate(ws)}
            out_tag = "standalone_b1" if len(filtered_outliers) == 0 else "screened_b1"
            grows = bridge_all_gaps_fast(pool, grows, S, meta, gd, trusted, dats, zones, is_1d_day=False)
            brk_idx, gate_v, v_mis, _, bad_days, _ = eval_traj_metrics(grows, S, meta, gd, {"v5": trusted}, dats, zones)
            print(f"  -> 1022 synthesized ({round(time.time()-t_rb, 2)}s): rolls={len(grows)} brk={len(brk_idx)} gate_v={len(gate_v)} tr_mis={v_mis['v5']} bad_dat={len(bad_days)} quar={len(filtered_outliers)}", flush=True)
            if brk_idx or gate_v or v_mis["v5"] > 0 or bad_days:
                continue
        else:
            jf = base_dir / f"meta/pools/{pool}.json"
            tf = base_dir / f"meta/pools/{pool}.txt"
            if not jf.exists() or not tf.exists():
                continue
            meta = json.loads(jf.read_bytes())
            if pool == "1048":
                meta["dur"]["19"] = [780, 60]
            ws = [int(x) for x in meta["weathers"]]
            K = len(ws)
            w2k = {w: i for i, w in enumerate(ws)}
            grows = [(int(s[0]), int(s[1]), int(s[2])) for l in tf.read_text().splitlines() if l.strip() and not l.startswith("#") and int((s := l.split())[0]) < 3110400]
            is_1d_day = (pool == "1009")

            # First test zero-outlier_filter (`v5_all_map`) if multi-source + single-source have 0 local reachability conflicts!
            trusted, multi_rows, filtered_outliers = filter_trusted_anchors(pool, grows, S, meta, gd, v5_full)
            if pool == "1009":
                trusted = {r: (t, w) for t, q, w, r, _, _ in v5_full}
                filtered_outliers = []
            out_tag = "standalone_b1" if len(filtered_outliers) == 0 else "screened_b1"

            print(f"\n=== WAVE-4 FAST: POOL {pool} (K={K}, zones={zones}, multi={len(multi_rows)}, v5={len(v5_full)}, init_quar={len(filtered_outliers)}) ===", flush=True)
            t_rb = time.time()
            grows = bridge_all_gaps_fast(pool, grows, S, meta, gd, trusted, dats, zones, is_1d_day=is_1d_day)
            brk_idx, gate_v, v_mis, _, bad_days, _ = eval_traj_metrics(grows, S, meta, gd, {"v5": trusted}, dats, zones)
            print(f"  -> after fast cropped bridge ({round(time.time()-t_rb, 2)}s): rolls={len(grows)} brk={len(brk_idx)} gate_v={len(gate_v)} tr_mis={v_mis['v5']} bad_dat={len(bad_days)}", flush=True)
            if brk_idx or gate_v or v_mis["v5"] > 0 or bad_days:
                trusted_m = {r: (t, w) for t, w, r, _ in multi_rows}
                soft_s = {r: (t, w) for t, q, w, r, src, ism in v5_full if not ism}
                out_tag = "screened_b1"
                grows = bridge_all_gaps_fast(pool, grows, S, meta, gd, trusted_m, dats, zones, is_1d_day=is_1d_day, soft_single_map=soft_s)
                brk_idx, gate_v, v_mis, _, bad_days, _ = eval_traj_metrics(grows, S, meta, gd, {"v5": trusted_m}, dats, zones)
                print(f"  -> after multi-source-only fallback bridge: rolls={len(grows)} brk={len(brk_idx)} gate_v={len(gate_v)} tr_mis={v_mis['v5']} bad_dat={len(bad_days)}", flush=True)
            if brk_idx or gate_v or v_mis["v5"] > 0 or bad_days:
                print(f"  [ABORT {pool}: remaining conflicts]", flush=True)
                continue

        r0_twr = grows[0]
        last_r_exp = grows[-1][2]
        pairs = [(((t2 // 1440) % 360), t2 % 1440, int(S[3 * r2]) % 100000, w2k[w2], tuple(str(u) not in gd or w1 in gd[str(u)] for u in ws)) for (t1, w1, r1), (t2, w2, r2) in zip(grows, grows[1:])]

        if pool == "1009":
            ladder = [(36, 1), (72, 1), (120, 1), (180, 1), (360, 1), (24, 24), (36, 48), (72, 48), (72, 96)]
        else:
            ladder = [(12, 24), (24, 24), (12, 48), (24, 48), (36, 48), (36, 96), (24, 144), (72, 48), (72, 96), (36, 144), (72, 144)]

        for Md, Mh in ladder:
            if any(out_dir.glob(f"*_b1_{pool}.json")):
                print(f"  [SKIP {pool}: solved concurrently by another worker]", flush=True)
                break
            t0 = time.time()
            state_map, occ_d, occ_m = {}, [], []
            pair_s = np.zeros(len(pairs), dtype=np.int32)
            qs = np.zeros(len(pairs), dtype=np.float64)
            rks = np.zeros(len(pairs), dtype=np.int32)
            gms = np.zeros((len(pairs), K), dtype=bool)
            for idx, (d, m, q, rk, gm) in enumerate(pairs):
                de, me = (0 if Md == 1 else d), (0 if Mh == 1 else m)
                s = state_map.get((de, me))
                if s is None:
                    s = len(occ_d); state_map[(de, me)] = s; occ_d.append(de); occ_m.append(me)
                pair_s[idx], qs[idx], rks[idx], gms[idx] = s, q, rk, gm

            occ_d_arr, occ_m_arr = np.array(occ_d, dtype=np.int32), np.array(occ_m, dtype=np.int32)
            Bd_i, Dd = basis_1d_b1_any(360, Md)
            Bh_i, Dh = basis_1d_b1_any(1440, Mh)
            if Mh == 1:
                B_occ = sp.csr_matrix(Bd_i[occ_d_arr] / Dd)
            elif Md == 1:
                B_occ = sp.csr_matrix(Bh_i[occ_m_arr] / Dh)
            else:
                B_occ = build_B_occ_csr(Bd_i / Dd, Bh_i / Dh, occ_d_arr, occ_m_arr, 2)

            A_b, err_b = fit_boosted_obs_hinge_2d(Md, Mh, K, "B1", B_occ, pair_s, qs, rks, gms)
            dt_b = round(time.time() - t0, 2)
            print(f"  B1 {Md:>3}x{Mh:<3} ({Md*Mh*K:>5}p): traj_err={err_b:>3} ({dt_b}s)", flush=True)

            if err_b == 0:
                sol = verify_and_save_b1(pool, out_tag, out_dir, Md, Mh, K, Bd_i, Bh_i, A_b, S, meta, ws, gd, r0_twr, last_r_exp, multi_rows, v5_full, filtered_outliers, dats, zones)
                if sol is not None:
                    print(
                        f"    *** SOLVED {out_tag.upper()} POOL {pool} AT B1 {Md}x{Mh} ({Md*Mh*K}p, scale={sol['scale']})! "
                        f"multi={sol['multi_source_rows']}/{sol['multi_source_rows']} v5={sol['v5_matched_rows']}/{sol['v5_total_rows']} "
                        f"(quar={sol['filtered_outlier_count']}) DATs={sol['dat_matches']} ({round(time.time()-t_p, 1)}s) ***",
                        flush=True,
                    )
                    break


if __name__ == "__main__":
    main()
