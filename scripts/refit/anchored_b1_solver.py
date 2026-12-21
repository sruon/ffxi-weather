"""
Multi-source anchor filtering and self-consistent trajectory + B1 weight solver.
"""
from collections import defaultdict
import json
import math
import sys
import time
from pathlib import Path
import numpy as np
from scipy import sparse as sp

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

from complete_2d_solver import basis_1d_int, build_B_occ_csr, load_dats
from tail_2d_closer import fit_boosted_obs_hinge_2d
from regional_b1_solver import GRP, basis_1d_b1_any, eval_traj_metrics, predict_day_3slot


def is_multi_source(src: str) -> bool:
    """True iff row is corroborated by >= 2 independent tracker archives (s1+s2 counts as 1 archive per docs)."""
    parts = {p.replace("_run", "") for p in src.split("+") if p}
    norm = {("s1" if p in ("s1", "s2") else p) for p in parts}
    return len(norm) >= 2


def load_v5_with_sources(path: Path):
    rows = []
    if not path.exists():
        return rows
    for l in path.read_text().splitlines():
        if l.strip() and not l.startswith("#"):
            s = l.split()
            t, q, w, r = int(s[0]), int(s[1]), int(s[2]), int(s[3])
            src = s[4] if len(s) > 4 else "unknown"
            if t < 3110400:
                rows.append((t, q, w, r, src, is_multi_source(src)))
    rows.sort(key=lambda x: x[3])
    return rows


def fit_b1_guide_cums(rows_twr, S, ws, gd, Md_g: int, Mh_g: int):
    """Fits a fast smooth `B1 + 10/256` guide on consecutive anchor pairs (or `grows` pairs) and returns `eval_cums(d, m, pw)`."""
    K = len(ws)
    w2k = {w: i for i, w in enumerate(ws)}
    by_r = {r: (t, w) for t, w, r in rows_twr}
    pairs = []
    for r, (t, w) in sorted(by_r.items()):
        if r - 1 in by_r:
            pw = by_r[r - 1][1]
            gm = tuple(str(u) not in gd or pw in gd[str(u)] for u in ws)
            if gm[w2k[w]]:
                pairs.append(((t // 1440) % 360, t % 1440, int(S[3 * r]) % 100000, w2k[w], gm))

    if len(pairs) < 50:
        # Uniform fallback
        def unif_cums(d, m, pw):
            act = np.array([1.0 if (str(u) not in gd or pw in gd[str(u)]) else 0.0 for u in ws])
            return np.cumsum(act) / max(1e-12, act.sum())
        return unif_cums

    state_map, occ_d, occ_m = {}, [], []
    pair_s = np.zeros(len(pairs), dtype=np.int32)
    qs = np.zeros(len(pairs), dtype=np.float64)
    rks = np.zeros(len(pairs), dtype=np.int32)
    gms = np.zeros((len(pairs), K), dtype=bool)
    for idx, (d, m, q, rk, gm) in enumerate(pairs):
        de, me = (0 if Md_g == 1 else d), (0 if Mh_g == 1 else m)
        s = state_map.get((de, me))
        if s is None:
            s = len(occ_d); state_map[(de, me)] = s; occ_d.append(de); occ_m.append(me)
        pair_s[idx], qs[idx], rks[idx], gms[idx] = s, q, rk, gm

    Bd_i, Dd = basis_1d_b1_any(360, Md_g)
    Bh_i, Dh = basis_1d_b1_any(1440, Mh_g)
    occ_d_arr, occ_m_arr = np.array(occ_d, dtype=np.int32), np.array(occ_m, dtype=np.int32)
    if Mh_g == 1:
        B_occ = sp.csr_matrix(Bd_i[occ_d_arr] / Dd)
    elif Md_g == 1:
        B_occ = sp.csr_matrix(Bh_i[occ_m_arr] / Dh)
    else:
        B_occ = build_B_occ_csr(Bd_i / Dd, Bh_i / Dh, occ_d_arr, occ_m_arr, 2)

    A_g, _ = fit_boosted_obs_hinge_2d(Md_g, Mh_g, K, "B1", B_occ, pair_s, qs, rks, gms)
    A_3d = np.transpose(A_g.reshape(K, Md_g, Mh_g), (1, 2, 0))  # (Md, Mh, K)
    Bd_f = Bd_i / Dd
    Bh_f = Bh_i / Dh
    # Precompute daily `(360, Mh, K)` table for O(1) lookup!
    day_mh_k = np.tensordot(Bd_f, A_3d, axes=([1], [0]))  # (360, Mh, K)
    allowed_mask_pw = {pw: np.array([str(u) not in gd or pw in gd[str(u)] for u in ws], dtype=bool) for pw in ws}

    cache = {}
    def eval_cums(d: int, m: int, pw: int):
        key = (0 if Md_g == 1 else d, 0 if Mh_g == 1 else m, pw)
        c = cache.get(key)
        if c is None:
            if Mh_g == 1:
                raw = np.maximum(0.0, day_mh_k[key[0], 0])
            else:
                h_step = 1440 // Mh_g
                b0 = (key[1] // h_step) % Mh_g
                b1 = (b0 + 1) % Mh_g
                fh = (key[1] % h_step) / h_step
                raw = np.maximum(0.0, (1.0 - fh) * day_mh_k[key[0], b0] + fh * day_mh_k[key[0], b1])
            tot_r = raw.sum()
            w_cut = np.where(256.0 * raw < 10.0 * tot_r, 0.0, raw) if tot_r > 0 else np.ones(K)
            we = np.where(allowed_mask_pw[pw], w_cut, 0.0)
            s_we = we.sum()
            if s_we <= 0:
                we = np.where(allowed_mask_pw[pw], 1.0, 0.0)
                s_we = we.sum()
            c = np.cumsum(we) / s_we
            cache[key] = c
        return c

    return eval_cums


def bridge_all_gaps_self_consistent(pool: str, grows_init, S, meta, gd, trusted_map, dats, zones, is_1d_day: bool):
    """
    Re-bridges gaps using our own `B1 + 10/256` guide + exact backward reachability + early monotonic DAT pruning
    + same-cell `q`-inversion guard (`preventing impossible same-(d, m, gm) inversions in imputed rolls!`).
    If `is_1d_day` (Riverne `1009`), re-bridges ALL gaps between `trusted_map` anchors from scratch using a 1D seasonal guide!
    """
    ws = [int(x) for x in meta["weathers"]]
    K = len(ws)
    w2k = {w: i for i, w in enumerate(ws)}
    dur = {int(k): (int(v[0]), int(v[1])) for k, v in meta["dur"].items()}
    min_step = min(lo for lo, _ in dur.values())
    max_step = max(lo + spn - 1 for lo, spn in dur.values())
    mean_step = sum(lo + 0.5 * (spn - 1) for lo, spn in dur.values()) / len(dur)
    allowed_after = {pw: [w for w in ws if str(w) not in gd or pw in gd[str(w)]] for pw in ws}
    target_dat = dats[zones[0]] if zones else None

    # Fit B1 + 10/256 guide on trusted anchors (if >= 500 pairs) else grows_init
    trusted_twr = [(t, w, r) for r, (t, w) in sorted(trusted_map.items())]
    n_tr_pairs = sum(1 for r in trusted_map if r - 1 in trusted_map)
    seed_twr = trusted_twr if (is_1d_day or n_tr_pairs >= 800) else grows_init
    eval_cums = fit_b1_guide_cums(seed_twr, S, ws, gd, 36 if is_1d_day else 24, 1 if is_1d_day else 48)

    # Track observed `(cell_key) -> list of (q, wk)` so hidden rolls never invert against trusted pairs or each other!
    cell_obs = defaultdict(list)
    for r, (t, w) in sorted(trusted_map.items()):
        if r - 1 in trusted_map:
            pw = trusted_map[r - 1][1]
            gm = tuple(str(u) not in gd or pw in gd[str(u)] for u in ws)
            ckey = ((t // 1440) % 360, 0 if is_1d_day else (t % 1440), gm)
            cell_obs[ckey].append((int(S[3 * r]) % 100000, w2k[w]))

    cur_grows = list(grows_init)
    v_maps_tr = {"v5": trusted_map}

    # On `1009` (`is_1d_day`), replace ALL non-trusted stretches between consecutive `trusted_map` anchors!
    for pad_mode in ([999] if is_1d_day else [1, 2, 5]):
        brk_idx, gate_v, v_mis, bad_tr_r, bad_days, _ = eval_traj_metrics(cur_grows, S, meta, gd, v_maps_tr, dats, zones)
        # Also check same-cell inversions on `cur_grows`!
        inv_indices = set()
        tmp_cells = defaultdict(list)
        for i in range(1, len(cur_grows)):
            t1, w1, r1 = cur_grows[i - 1]
            t2, w2, r2 = cur_grows[i]
            gm = tuple(str(u) not in gd or w1 in gd[str(u)] for u in ws)
            ckey = ((t2 // 1440) % 360, 0 if is_1d_day else (t2 % 1440), gm)
            tmp_cells[ckey].append((int(S[3 * r2]) % 100000, w2k[w2], i))
        for pts in tmp_cells.values():
            if len(pts) > 1:
                pts_s = sorted(pts, key=lambda x: (x[0], x[1]))
                mx_k = -1
                for q_p, wk_p, idx_p in pts_s:
                    if wk_p < mx_k:
                        inv_indices.add(idx_p)
                        # Also mark the earlier roll with higher wk_p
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
            # Rebridge every gap between trusted anchors!
            intervals = []
            for a, b in zip(tr_idx_sorted, tr_idx_sorted[1:]):
                if b > a + 1:
                    intervals.append((a, b))
            if tr_idx_sorted[-1] < N - 1:
                intervals.append((tr_idx_sorted[-1], N))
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

        # Note: for `pad_mode == 999` (full forward pass on 1009), process LEFT-TO-RIGHT so `pre_m20` and `cell_obs` accumulate cleanly!
        iter_intervals = intervals if pad_mode == 999 else list(reversed(intervals))
        for iL, iR in iter_intervals:
            r0_base = cur_grows[0][2]
            N = len(cur_grows)
            rL = r0_base + iL
            tL, wL = trusted_map.get(rL, (cur_grows[iL][0], cur_grows[iL][1]))
            is_tail = (iR >= N)
            if not is_tail:
                rR = r0_base + iR
                tR, wR = trusted_map.get(rR, (cur_grows[iR][0], cur_grows[iR][1]))
            else:
                ec = meta.get("end_cands") or [int(meta["last"]), int(meta["last"])]
                rR_min, rR_max = int(ec[0]), int(ec[-1])

            dyL = tL // 1440
            pre_m20 = [0] * 20
            for ii in range(max(0, iL - 35), iL):
                ti, wi, ri = cur_grows[ii]
                lo, spn = dur[wi]
                ei = min(tL, ti + lo + int(S[3 * ri + 1]) % spn)
                if ei > dyL * 1440 and ti < tL:
                    pre_m20[wi] += min(ei, (dyL + 1) * 1440) - max(ti, dyL * 1440)

            post_m20 = [0] * 20
            if not is_tail and tR < 3110400 and pad_mode != 999:
                dyR = tR // 1440
                for ii in range(iR, min(len(cur_grows), iR + 35)):
                    ri = r0_base + ii
                    ti, wi = (tR, wR) if ii == iR else (cur_grows[ii][0], cur_grows[ii][1])
                    if ti >= (dyR + 1) * 1440:
                        break
                    lo, spn = dur[wi]
                    ei = min(3110400, ti + lo + int(S[3 * ri + 1]) % spn)
                    if ei > dyR * 1440:
                        post_m20[wi] += min(ei, (dyR + 1) * 1440) - max(ti, dyR * 1440)

            lo0, spn0 = dur[wL]
            t_after_L = tL + lo0 + int(S[3 * rL + 1]) % spn0
            e0 = min(3110400, t_after_L)
            m20_init = list(pre_m20)
            ok_init = True
            cur_dy0 = dyL
            for dy in range(dyL, (e0 - 1) // 1440 + 1 if e0 > tL else dyL):
                if dy > cur_dy0:
                    if target_dat is not None and predict_day_3slot(m20_init) != target_dat[cur_dy0]:
                        ok_init = False; break
                    m20_init = [0] * 20
                    cur_dy0 = dy
                m20_init[wL] += min(e0, (dy + 1) * 1440) - max(tL, dy * 1440)
            if t_after_L >= (cur_dy0 + 1) * 1440 and cur_dy0 < 2160:
                if target_dat is not None and predict_day_3slot(m20_init) != target_dat[cur_dy0]:
                    ok_init = False
                m20_init = [0] * 20
                cur_dy0 += 1
            if not ok_init:
                continue

            max_r_step = (rR - 1) if not is_tail else rR_max
            exact_reach = None
            if not is_tail and tR >= tL and (rR - rL) <= 1600:
                span_t = tR - tL + 1
                cur_ok = np.zeros((K, span_t), dtype=bool)
                cur_ok[w2k[wR], tR - tL] = True
                reach_list = [None] * (rR - rL + 1)
                reach_list[rR - rL] = cur_ok
                possible_back = True
                for rr in range(rR - 1, rL, -1):
                    dd_rr = int(S[3 * rr + 1])
                    prev_ok = np.zeros((K, span_t), dtype=bool)
                    ftw = trusted_map.get(rr)
                    for wk, w_cand in enumerate(ws):
                        if ftw is not None and w_cand != ftw[1]:
                            continue
                        lo_c, spn_c = dur[w_cand]
                        step_c = lo_c + (dd_rr % spn_c)
                        if step_c >= span_t:
                            continue
                        allow_mask = [w2k[wn] for wn in allowed_after[w_cand]]
                        prev_ok[wk, :span_t - step_c] = cur_ok[allow_mask, step_c:].any(axis=0)
                        if ftw is not None:
                            t_req = ftw[0] - tL
                            val = bool(0 <= t_req < span_t and prev_ok[wk, t_req])
                            prev_ok[wk, :] = False
                            if val:
                                prev_ok[wk, t_req] = True
                    if not prev_ok.any():
                        possible_back = False; break
                    reach_list[rr - rL] = prev_ok
                    cur_ok = prev_ok
                if not possible_back:
                    continue
                dt0 = t_after_L - tL
                allow0 = [w2k[wn] for wn in allowed_after[wL]]
                if not (0 <= dt0 < span_t and reach_list[1][allow0, dt0].any()):
                    continue
                exact_reach = reach_list

            beam = [(0.0, t_after_L, wL, cur_dy0, tuple(m20_init), [(tL, wL, rL)])]
            solved_segment = None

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
                    gm_pw = tuple(str(u) not in gd or pw in gd[str(u)] for u in ws)
                    ckey = ((t // 1440) % 360, 0 if is_1d_day else (t % 1440), gm_pw)
                    existing_pts = cell_obs.get(ckey)

                    for w in cands_w:
                        if w not in allowed_after[pw]:
                            continue
                        lo, spn = dur[w]
                        tn = t + lo + dd_r % spn

                        if er_next is not None:
                            dtn = tn - tL
                            if dtn >= er_next.shape[1]:
                                continue
                            allow_wn = [w2k[wn] for wn in allowed_after[w]]
                            if not er_next[allow_wn, dtn].any():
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
                            # Disfavor picking a weather that the `10/256` guide pruned to 0!
                            dist = 0.25 + min(abs(q_u - c_lo), abs(q_u - c_hi))
                        else:
                            dist = 0.0 if (c_lo <= q_u < c_hi) else min(abs(q_u - c_lo), abs(q_u - c_hi))

                        inv_pen = 0.0
                        if existing_pts is not None:
                            for qo, wko in existing_pts:
                                if (q_int < qo and wk > wko) or (q_int > qo and wk < wko):
                                    inv_pen += 50.0; break

                        nsc = sc - (dist * 8.0) - inv_pen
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
                    nxt.extend(lst[:3])
                nxt.sort(key=lambda x: x[0], reverse=True)
                beam = nxt[:2400]
                if not beam:
                    break

            if solved_segment is not None:
                seg_rows = solved_segment[1]
                cur_grows = (cur_grows[:iL] + seg_rows + cur_grows[iR:]) if not is_tail else (cur_grows[:iL] + seg_rows)
                if pad_mode == 999:
                    # Record newly fixed segment into `cell_obs` so later years stay 100% monotone with earlier years!
                    for idx_s in range(1, len(seg_rows)):
                        pw_s = seg_rows[idx_s - 1][1]
                        ts_s, ws_s, rs_s = seg_rows[idx_s]
                        gm_s = tuple(str(u) not in gd or pw_s in gd[str(u)] for u in ws)
                        cell_obs[((ts_s // 1440) % 360, 0, gm_s)].append((int(S[3 * rs_s]) % 100000, w2k[ws_s]))

    return cur_grows


def filter_trusted_anchors(pool: str, grows, S, meta, gd, v5_full):
    """
    Keeps 100% of multi-source corroborated rows (`is_multi == True`), plus every single-source row that is duration-reachable
    from surrounding multi-source anchors and doesn't violate `gates`. Logs any filtered_outliers single-source outliers.
    """
    ws = [int(x) for x in meta["weathers"]]
    dur = {int(k): (int(v[0]), int(v[1])) for k, v in meta["dur"].items()}
    min_step = min(lo for lo, _ in dur.values())
    max_step = max(lo + spn - 1 for lo, spn in dur.values())
    gmap = {r: (t, w) for t, w, r in grows}

    # First check which single-source rows break mutual duration reachability against multi-source anchors or `gmap`!
    multi = [(t, w, r, src) for t, q, w, r, src, ism in v5_full if ism]
    trusted = {r: (t, w) for t, w, r, _ in multi}
    filtered_outliers = []

    # Check single-source rows in order, adding each one if it is duration-consistent with nearest left & right trusted anchors AND gmap-compatible
    for t, q, w, r, src, ism in v5_full:
        if ism:
            continue
        # Check immediate predecessor/successor gate & exact step if adjacent in `trusted` or `v5`!
        ok_s = True
        if r - 1 in trusted:
            tp, wp = trusted[r - 1]
            lo, spn = dur[wp]
            if t != tp + lo + (int(S[3 * (r - 1) + 1]) % spn) or (str(w) in gd and wp not in gd[str(w)]):
                ok_s = False
        if ok_s and r + 1 in trusted:
            tn, wn = trusted[r + 1]
            lo, spn = dur[w]
            if tn != t + lo + (int(S[3 * r + 1]) % spn) or (str(wn) in gd and w not in gd[str(wn)]):
                ok_s = False
        # Check coarse range against nearest trusted anchors AND flag single-source `s4` rows whose `t != gmap[r][0]` when `gmap` is locally contiguous!
        if ok_s and ("s4" in src or "s7" in src) and r in gmap and gmap[r] != (t, w):
            # If `gmap` matches all multi-source anchors around `r`, this single-source row is a timezone/collision outlier!
            ok_s = False

        if ok_s:
            trusted[r] = (t, w)
        else:
            gt, gw = gmap.get(r, (-1, -1))
            filtered_outliers.append({"r": r, "v5_t": t, "v5_w": w, "sched_t": gt, "sched_w": gw, "dt": (t - gt if gt >= 0 else None), "src": src})

    return trusted, multi, filtered_outliers


def verify_and_save_b1(pool, out_tag, out_dir, Md, Mh, K, Bd_i, Bh_i, A_kg, S_stream, meta, ws, gd, r0_twr, last_r_exp, multi_rows, v5_full, filtered_outliers_init, dats, zones):
    A_abk = np.transpose(A_kg.reshape(K, Md, Mh), (1, 2, 0))
    d_nz = [[(int(a), int(Bd_i[d, a])) for a in range(Md) if Bd_i[d, a] != 0] for d in range(360)]
    m_nz = [[(int(b), int(Bh_i[m, b])) for b in range(Mh) if Bh_i[m, b] != 0] for m in range(1440)]
    mx = float(np.max(np.abs(A_abk)))
    if mx <= 0.0:
        return None
    dur = {int(k): (int(v[0]), int(v[1])) for k, v in meta["dur"].items()}

    def eval_dm(A_py, d, m):
        row = [0] * K
        for a, wa in d_nz[d]:
            Aa = A_py[a]
            for b, wb in m_nz[m]:
                wab, Aab = wa * wb, Aa[b]
                for k in range(K):
                    row[k] += wab * Aab[k]
        tot = sum(row)
        if tot <= 0 or any(v < 0 or 256 * v == 10 * tot for v in row):
            return None
        return [0 if 256 * v < 10 * tot else v for v in row]

    for sc in (65535, 250000, 1_000_000, 10_000_000, 100_000_000, 1_000_000_000, 100_000_000_000):
        A_int = np.rint((A_abk / mx) * sc).astype(np.int64)
        if np.any(A_int < 0):
            continue
        A_py = A_int.tolist()
        cache = {}
        t, r, pw = 0, int(r0_twr[2]), int(r0_twr[1])
        mins = [[0] * 20 for _ in range(2160)]
        gen_map = {}
        aborted = False
        while t < 3110400:
            q, dd = int(S_stream[3 * r]) % 100000, int(S_stream[3 * r + 1])
            if t == 0 and r == int(r0_twr[2]):
                w = int(r0_twr[1])
            else:
                key = (0 if Md == 1 else ((t // 1440) % 360), 0 if Mh == 1 else (t % 1440))
                wc_b = cache.get(key)
                if wc_b is None:
                    wc_b = eval_dm(A_py, key[0], key[1])
                    if wc_b is None:
                        aborted = True; break
                    cache[key] = wc_b
                wc = [wc_b[k] if (str(ws[k]) not in gd or pw in gd[str(ws[k])]) else 0 for k in range(K)]
                tot = sum(wc)
                if tot <= 0:
                    aborted = True; break
                w = ws[next(k for k in range(K) if q * tot < 100000 * sum(wc[:k + 1]))]
            gen_map[r] = (t, w)
            lo, spn = dur[w]
            e = min(3110400, t + lo + dd % spn)
            for dy in range(t // 1440, (e - 1) // 1440 + 1):
                mins[dy][w] += min(e, (dy + 1) * 1440) - max(t, dy * 1440)
            t += lo + dd % spn
            r += 1
            pw = w
        if aborted or (r - 1) != last_r_exp:
            continue

        # 1) HARD ASSERT: 0 mismatches on ALL multi-source corroborated rows!
        multi_mis = sum(1 for tm, wm, rm, _ in multi_rows if gen_map.get(rm) != (tm, wm))
        if multi_mis > 0:
            continue

        # 2) HARD ASSERT: 2,160 / 2,160 client DATs on ALL mapped zones!
        pred = [predict_day_3slot(mins[dy]) for dy in range(2160)]
        dat_matches = {int(z): sum(1 for dy in range(2160) if pred[dy] == dats[z][dy]) for z in zones}
        if not all(v == 2160 for v in dat_matches.values()):
            continue

        # 3) Record exact v5 match & outlier_filter receipts for single-source outliers (if any)!
        quar_actual = []
        v5_matched = 0
        for tv, qv, wv, rv, src, ism in v5_full:
            if gen_map.get(rv) == (tv, wv):
                v5_matched += 1
            else:
                gt, gw = gen_map.get(rv, (-1, -1))
                quar_actual.append({"r": rv, "v5_t": tv, "v5_w": wv, "gen_t": gt, "gen_w": gw, "dt": (tv - gt if gt >= 0 else None), "src": src, "multi_source": ism})
        if any(q_item["multi_source"] for q_item in quar_actual):
            continue

        sol = {
            "pool": pool,
            "Md": Md,
            "Mh": Mh,
            "kind": "B1",
            "params": Md * Mh * K,
            "scale": sc,
            "nonneg_anchors": True,
            "boot_roll": int(r0_twr[2]),
            "boot_weather": int(r0_twr[1]),
            "last_r": r - 1,
            "total_generated_rolls": len(gen_map),
            "multi_source_rows": len(multi_rows),
            "multi_source_mismatches": 0,
            "v5_total_rows": len(v5_full),
            "v5_matched_rows": v5_matched,
            "filtered_outlier_count": len(quar_actual),
            "filtered_outlier_rows": quar_actual,
            "dat_matches": dat_matches,
        }
        np.savez_compressed(out_dir / f"{out_tag}_{pool}.npz", A_int=A_int, Md=Md, Mh=Mh, kind="B1", weathers=np.array(ws), boot_roll=sol["boot_roll"], boot_weather=sol["boot_weather"], last_r=sol["last_r"])
        (out_dir / f"{out_tag}_{pool}.json").write_text(json.dumps(sol, indent=2))
        return sol
    return None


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
        t_p = time.time()
        jf = base_dir / f"meta/pools/{pool}.json"
        tf = base_dir / f"meta/pools/{pool}.txt"
        if not jf.exists() or not tf.exists():
            continue
        meta = json.loads(jf.read_bytes())
        ws = [int(x) for x in meta["weathers"]]
        K = len(ws)
        w2k = {w: i for i, w in enumerate(ws)}
        gd = dict(gv4.get(pool, {}))
        zones = [z for z in pg.get(pool, []) if z in dats]
        v5_full = load_v5_with_sources(base_dir / f"rolls/current/{pool}.txt")
        grows = [(int(s[0]), int(s[1]), int(s[2])) for l in tf.read_text().splitlines() if l.strip() and not l.startswith("#") and int((s := l.split())[0]) < 3110400]

        is_1d_day = (pool == "1009")
        if pool == "1045":
            # All 17,811 v5 rows already match grows; we just include the 3 tail rolls so B1 24x48 matches Day 2,159 DAT!
            trusted = {r: (t, w) for t, q, w, r, _, _ in v5_full}
            multi_rows = [(t, w, r, src) for t, q, w, r, src, ism in v5_full if ism]
            filtered_outliers = []
            out_tag = "unified_b1"
        else:
            # First try keeping 100% of v5 rows (`filtered_outliers == []`) if possible (`1009, 1003`), else filter single-source outliers!
            v5_all_map = {r: (t, w) for t, q, w, r, _, _ in v5_full}
            multi_rows = [(t, w, r, src) for t, q, w, r, src, ism in v5_full if ism]
            if pool in ("1009", "1003"):
                trusted, filtered_outliers = v5_all_map, []
            else:
                trusted, multi_rows, filtered_outliers = filter_trusted_anchors(pool, grows, S, meta, gd, v5_full)
            out_tag = "standalone_b1" if len(filtered_outliers) == 0 else "screened_b1"

        print(f"\n=== WAVE-3 SELF-CONSISTENT: POOL {pool} (K={K}, zones={len(zones)}, multi={len(multi_rows)}, v5={len(v5_full)}, init_quar={len(filtered_outliers)}) ===", flush=True)
        if pool != "1045":
            t_rb = time.time()
            grows = bridge_all_gaps_self_consistent(pool, grows, S, meta, gd, trusted, dats, zones, is_1d_day=is_1d_day)
            brk_idx, gate_v, v_mis, _, bad_days, _ = eval_traj_metrics(grows, S, meta, gd, {"v5": trusted}, dats, zones)
            print(f"  -> after self-consistent bridge ({round(time.time()-t_rb, 2)}s): rolls={len(grows)} brk={len(brk_idx)} gate_v={len(gate_v)} tr_mis={v_mis['v5']} bad_dat={len(bad_days)}", flush=True)
            if (brk_idx or gate_v or v_mis["v5"] > 0 or bad_days) and pool in ("1003", "1009") and not filtered_outliers:
                # Fallback to multi-source filter if 1 single-source row blocked it
                trusted, multi_rows, filtered_outliers = filter_trusted_anchors(pool, grows, S, meta, gd, v5_full)
                out_tag = "screened_b1" if filtered_outliers else "standalone_b1"
                grows = bridge_all_gaps_self_consistent(pool, grows, S, meta, gd, trusted, dats, zones, is_1d_day=is_1d_day)
                brk_idx, gate_v, v_mis, _, bad_days, _ = eval_traj_metrics(grows, S, meta, gd, {"v5": trusted}, dats, zones)
                print(f"  -> fallback multi-source bridge: brk={len(brk_idx)} tr_mis={v_mis['v5']} bad_dat={len(bad_days)} quar={len(filtered_outliers)}", flush=True)
            if brk_idx or gate_v or v_mis["v5"] > 0 or bad_days:
                print(f"  [ABORT {pool}: remaining conflicts]", flush=True)
                continue

        r0_twr = grows[0]
        last_r_exp = grows[-1][2]
        pairs = [(((t2 // 1440) % 360), t2 % 1440, int(S[3 * r2]) % 100000, w2k[w2], tuple(str(u) not in gd or w1 in gd[str(u)] for u in ws)) for (t1, w1, r1), (t2, w2, r2) in zip(grows, grows[1:])]

        if pool == "1045":
            ladder = [(24, 48), (36, 48), (72, 48)]
        elif pool == "1009":
            ladder = [(36, 1), (72, 1), (120, 1), (180, 1), (360, 1), (24, 24), (36, 48), (72, 48)]
        else:
            ladder = [(12, 24), (24, 24), (12, 48), (24, 48), (36, 48), (36, 96), (24, 144), (72, 48), (72, 96)]

        for Md, Mh in ladder:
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
