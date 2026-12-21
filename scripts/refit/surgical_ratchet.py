"""
Monotonic zero-regression surgical interval re-bridger and coordinate byte line search.
"""
from __future__ import annotations

import os
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[_v] = "1"

from collections import defaultdict
import json
import sys
import time
from pathlib import Path
from typing import Any
import numpy as np
from scipy import sparse as sp
from scipy.optimize import minimize

HERE = Path(__file__).resolve().parent
R6 = HERE
R5 = HERE
sys.path[:0] = [str(HERE), str(R6), str(R5)]

from cpsat_packer import FastRollProblem, full_verify_Aint
from turbo_closer import CROSS_ERA_POLICY, build_knot_index, local_halo_cpsat_pass
from cross_era_solver import (
    cpsat_repair_soft,
    load_release_table,
    save_verified_uint8,
    score_on_present_v5,
    upsample_day_grid,
)
from complete_2d_solver import build_B_occ_csr, load_dats
from boosted_2d_solver import eval_exact_float_errors
from regional_b1_solver import basis_1d_b1_any, eval_traj_metrics
from anchored_b1_solver import load_v5_with_sources
from gap_bridge_solver import EXTRA_PG, GRP, bridge_all_gaps_fast, bridge_segment_cropped, compute_cropped_exact_reach, predict_day_3slot
from gap_polisher import make_eval_cums_from_A
from outlier_refiner import surgical_barrier_rebridge
from b1_engine import EXTRA_DUR, generate_region_schedule_t0
from lp_uint8_solver import (
    decision_bad_and_active,
    exact_box_cpsat_step,
    fixed_mask_patch_step,
    global_lazy_milp_step,
    remove_ties_u8,
    run_native_byte_lines,
)
from bilinear_em_solver import run_byte_lines_trusted


class FastIntTableScorer:
    """Exact integer `10/256` (`128 * raw >= 5 * tot`) roll evaluator matching `full_verify_Aint`."""

    def __init__(self, a_3d: np.ndarray, ws: list[int], gd: dict[str, list[int]]):
        self.Md, self.Mh, self.K = a_3d.shape
        self.hd = 360 // self.Md
        self.hm = 1440 // self.Mh
        self.A_py = np.clip(a_3d, 0, 255).astype(np.int64).tolist()
        self.ws = ws
        self.w2k = {w: i for i, w in enumerate(ws)}
        self.allow_mask = {
            pw: [str(ws[k]) not in gd or pw in gd[str(ws[k])] for k in range(self.K)]
            for pw in ws
        }
        self._dm_cache: dict[tuple[int, int], list[int] | None] = {}
        self._dmp_cache: dict[tuple[int, int, int], tuple[int, list[int]]] = {}

    def get_tot_cums(self, d: int, m: int, pw: int) -> tuple[int, list[int]]:
        key3 = (0 if self.Md == 1 else d, 0 if self.Mh == 1 else m, pw)
        got = self._dmp_cache.get(key3)
        if got is not None:
            return got
        key2 = (key3[0], key3[1])
        if key2 not in self._dm_cache:
            d0, fd = (key2[0] // self.hd) % self.Md, key2[0] % self.hd
            d1 = (d0 + 1) % self.Md
            m0, fm = (key2[1] // self.hm) % self.Mh, key2[1] % self.hm
            m1 = (m0 + 1) % self.Mh
            wd0, wd1, wm0, wm1 = self.hd - fd, fd, self.hm - fm, fm
            A_py = self.A_py
            raw = [
                wd0 * (wm0 * A_py[d0][m0][k] + wm1 * A_py[d0][m1][k])
                + wd1 * (wm0 * A_py[d1][m0][k] + wm1 * A_py[d1][m1][k])
                for k in range(self.K)
            ]
            tot = sum(raw)
            if tot <= 0:
                self._dm_cache[key2] = None
            else:
                self._dm_cache[key2] = [0 if 128 * v < 5 * tot else v for v in raw]
        wc_b = self._dm_cache[key2]
        if wc_b is None:
            res = (0, [0] * self.K)
            self._dmp_cache[key3] = res
            return res
        am = self.allow_mask[pw]
        cums = [0] * self.K
        running = 0
        for k in range(self.K):
            if am[k]:
                running += wc_b[k]
            cums[k] = running
        res = (running, cums)
        self._dmp_cache[key3] = res
        return res

    def eval_transition(self, pw: int, t: int, w: int, q_int: int) -> tuple[bool, float]:
        """Returns `(exact_ok, penalty_if_miss)` for transition `pw -> (t, w)` with draw `q_int`."""
        tot_w, cums = self.get_tot_cums((t // 1440) % 360, t % 1440, pw)
        if tot_w <= 0:
            return False, 65.0
        wk = self.w2k[w]
        lo_c = 0 if wk == 0 else cums[wk - 1]
        hi_c = cums[wk]
        qt = q_int * tot_w
        if hi_c > lo_c and (100000 * lo_c <= qt < 100000 * hi_c):
            return True, 0.0
        c_lo = lo_c / tot_w
        c_hi = hi_c / tot_w
        q_u = q_int / 100000.0
        dist = min(abs(q_u - c_lo), abs(q_u - c_hi))
        base_p = 56.0 if hi_c == lo_c else 50.0
        return False, base_p + 16.0 * dist

    def count_slice_misses(self, slice_grows: list[tuple[int, int, int]], S) -> int:
        misses = 0
        for (_, pw, _), (t, w, r) in zip(slice_grows, slice_grows[1:]):
            ok, _ = self.eval_transition(pw, t, w, int(S[3 * r]) % 100000)
            if not ok:
                misses += 1
        return misses


def _day_partial_ok(nm: list[int], td_day: list[int]) -> bool:
    if td_day[2] == -1 and any(nm[u] >= 60 for u in range(5, 20, 2)):
        return False
    if td_day[1] == -1 and any(
        ((sum(nm[u] for u in range(20) if GRP[u] == g) * (5 if g >= 4 else 4)) // 4) >= 300
        for g in (1, 2, 4, 6, 8, 10, 12, 14, 16, 18)
        if g != td_day[0]
    ):
        return False
    rem_day = 1440 - sum(nm)
    s_td0 = ((sum(nm[u] for u in range(20) if GRP[u] == td_day[0]) + rem_day) * (5 if td_day[0] >= 4 else 4)) // 4
    if any(
        ((sum(nm[u] for u in range(20) if GRP[u] == g) * (5 if g >= 4 else 4)) // 4) > s_td0
        for g in (1, 2, 4, 6, 8, 10, 12, 14, 16, 18)
        if g != td_day[0]
    ):
        return False
    return True


def bridge_segment_multi_dat(
    rL: int,
    tL: int,
    wL: int,
    rR: int,
    tR: int,
    wR: int,
    is_tail: bool,
    rR_min: int,
    rR_max: int,
    pre_m20: list[int],
    post_m20: list[int],
    S,
    ws: list[int],
    w2k: dict[int, int],
    dur: dict[int, tuple[int, int]],
    allowed_after: dict[int, list[int]],
    trusted_map: dict[int, tuple[int, int]],
    distinct_dats: list,
    scorer: FastIntTableScorer,
    forbid_tw: dict[int, set[tuple[int, int]]],
    hard_forbid_tw: dict[int, set[tuple[int, int]]] | None = None,
    forbid_w: dict[int, set[int]] | None = None,
    hard_forbid_w: dict[int, set[int]] | None = None,
    beam_cap: int = 1000,
):
    dyL = tL // 1440
    lo0, spn0 = dur[wL]
    t_after_L = tL + lo0 + int(S[3 * rL + 1]) % spn0
    e0 = min(3110400, t_after_L)
    m20_init = list(pre_m20)
    cur_dy0 = dyL
    for dy in range(dyL, (e0 - 1) // 1440 + 1 if e0 > tL else dyL):
        if dy > cur_dy0:
            if distinct_dats:
                p_init = predict_day_3slot(m20_init)
                if any(p_init != td[cur_dy0] for td in distinct_dats):
                    return None
            m20_init = [0] * 20
            cur_dy0 = dy
        m20_init[wL] += min(e0, (dy + 1) * 1440) - max(tL, dy * 1440)
    if t_after_L >= (cur_dy0 + 1) * 1440 and cur_dy0 < 2160:
        if distinct_dats:
            p_init = predict_day_3slot(m20_init)
            if any(p_init != td[cur_dy0] for td in distinct_dats):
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
    qR_int = (int(S[3 * rR]) % 100000) if not is_tail else 0

    for r in range(rL + 1, max_r_step + 1):
        q_int = int(S[3 * r]) % 100000
        dd_r = int(S[3 * r + 1])
        forced_tw = trusted_map.get(r)
        tabu_set = forbid_tw.get(r) if forced_tw is None else None
        tabu_w_set = forbid_w.get(r) if (forbid_w is not None and forced_tw is None) else None
        hard_set = hard_forbid_tw.get(r) if (hard_forbid_tw is not None and forced_tw is None) else None
        hard_w_set = hard_forbid_w.get(r) if (hard_forbid_w is not None and forced_tw is None) else None
        er_next = exact_reach[r + 1 - rL] if exact_reach is not None else None
        buckets = defaultdict(list)

        for sc, t, pw, cdy, m20_t, path in beam:
            if is_tail and t >= 3110400:
                continue
            if forced_tw is not None and t != forced_tw[0]:
                continue
            cands_w = [forced_tw[1]] if forced_tw is not None else allowed_after[pw]

            for w in cands_w:
                if w not in allowed_after[pw]:
                    continue
                if hard_w_set is not None and w in hard_w_set:
                    continue
                if hard_set is not None and (t, w) in hard_set:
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
                if t < 3110400 and distinct_dats:
                    for dy in range(t // 1440, (e - 1) // 1440 + 1):
                        while ndy < dy:
                            if ndy < 2160:
                                p_dy = predict_day_3slot(nm)
                                if any(p_dy != td[ndy] for td in distinct_dats):
                                    dat_valid = False
                                    break
                            nm = [0] * 20
                            ndy += 1
                        if not dat_valid:
                            break
                        nm[w] += min(e, (dy + 1) * 1440) - max(t, dy * 1440)
                    if not dat_valid:
                        continue
                    while ndy < 2160 and tn >= (ndy + 1) * 1440:
                        p_dy = predict_day_3slot(nm)
                        if any(p_dy != td[ndy] for td in distinct_dats):
                            dat_valid = False
                            break
                        nm = [0] * 20
                        ndy += 1
                    if not dat_valid:
                        continue
                    if ndy < 2160 and sum(nm) > 0:
                        if any(not _day_partial_ok(nm, td[ndy]) for td in distinct_dats):
                            continue
                    if not is_tail and r == rR - 1 and tn < 3110400 and sum(post_m20) > 0:
                        dyR_now = tn // 1440
                        if ndy == dyR_now:
                            comb = [nm[u] + post_m20[u] for u in range(20)]
                            if sum(comb) == 1440:
                                p_comb = predict_day_3slot(comb)
                                if any(p_comb != td[dyR_now] for td in distinct_dats):
                                    continue

                _, step_pen = scorer.eval_transition(pw, t, w, q_int)
                if tabu_w_set is not None and w in tabu_w_set:
                    step_pen += 45.0
                elif tabu_set is not None and (t, w) in tabu_set:
                    step_pen += 42.0
                if not is_tail and r == rR - 1:
                    _, pen_R = scorer.eval_transition(w, tR, wR, qR_int)
                    step_pen += pen_R

                nsc = sc - step_pen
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


def build_surgical_intervals(
    cur_g: list[tuple[int, int, int]],
    err_g_indices: list[int],
    dur: dict[int, tuple[int, int]],
    trusted: dict[int, tuple[int, int]],
    S,
    pad_d: int,
) -> list[tuple[int, int]]:
    intervals: list[tuple[int, int]] = []
    for bi in sorted(set(err_g_indices)):
        if bi <= 0 or bi >= len(cur_g):
            continue
        r_bi = cur_g[bi][2]
        if r_bi in trusted and (r_bi - 1) in trusted:
            continue
        t_bi = cur_g[bi][0]
        dy_lo = max(0, t_bi // 1440 - pad_d)
        dy_hi = min(2159, t_bi // 1440 + pad_d)
        iL = bi
        while iL > 0 and cur_g[iL][0] > dy_lo * 1440:
            iL -= 1
        while iL > 0 and (
            (cur_g[iL][0] // 1440)
            == ((cur_g[iL][0] + dur[cur_g[iL][1]][0] + int(S[3 * cur_g[iL][2] + 1]) % dur[cur_g[iL][1]][1]) // 1440)
        ):
            iL -= 1
        iR = bi + 1
        while iR < len(cur_g) and cur_g[iR][0] < (dy_hi + 1) * 1440:
            iR += 1
        while iR < len(cur_g) and (
            (cur_g[iR][0] // 1440)
            == ((cur_g[iR][0] + dur[cur_g[iR][1]][0] + int(S[3 * cur_g[iR][2] + 1]) % dur[cur_g[iR][1]][1]) // 1440)
        ):
            iR += 1
        if intervals and iL <= intervals[-1][1] and (
            (iR >= len(cur_g) or (cur_g[min(iR, len(cur_g) - 1)][0] - cur_g[intervals[-1][0]][0]) <= max(24, 3 * pad_d) * 1440)
        ):
            intervals[-1] = (intervals[-1][0], max(intervals[-1][1], iR))
        elif not intervals or iL > intervals[-1][1]:
            intervals.append((iL, iR))
    return intervals


def _compute_pre_post_m20(
    nxt_g: list[tuple[int, int, int]],
    iL: int,
    iR: int,
    tL: int,
    tR: int,
    is_tail: bool,
    dur: dict[int, tuple[int, int]],
    S,
) -> tuple[list[int], list[int]]:
    dyL = tL // 1440
    pre_m20 = [0] * 20
    for ii in range(max(0, iL - 35), iL):
        ti, wi, ri = nxt_g[ii]
        ei = min(tL, ti + dur[wi][0] + int(S[3 * ri + 1]) % dur[wi][1])
        if ei > dyL * 1440 and ti < tL:
            pre_m20[wi] += min(ei, (dyL + 1) * 1440) - max(ti, dyL * 1440)
    post_m20 = [0] * 20
    if not is_tail and tR < 3110400:
        dyR = tR // 1440
        for ii in range(iR, min(len(nxt_g), iR + 35)):
            ti, wi, ri = nxt_g[ii]
            if ti >= (dyR + 1) * 1440:
                break
            ei = min(3110400, ti + dur[wi][0] + int(S[3 * ri + 1]) % dur[wi][1])
            if ei > dyR * 1440:
                post_m20[wi] += min(ei, (dyR + 1) * 1440) - max(ti, dyR * 1440)
    return pre_m20, post_m20


def bounded_barrier_rebridge(
    cur_g: list[tuple[int, int, int]],
    errs: list[int],
    A_b: np.ndarray,
    Md: int,
    Mh: int,
    S,
    meta: dict,
    ws: list[int],
    w2k: dict[int, int],
    gd: dict,
    trusted: dict[int, tuple[int, int]],
    dats: dict,
    zones: list[int],
    pad_d: int,
    max_span_days: int = 22,
    use_error_barriers: bool = True,
    beam_cap: int = 950,
) -> list[tuple[int, int, int]]:
    """Midnight-snapped, seamlessly stitched `<= max_span_days` (~165-roll) continuous re-bridger:
    eliminates 1,200..2,047-roll beam-truncation plateaus on sparse pools (`1021, 1025`)."""
    K = len(ws)
    dur = {int(k): (int(v[0]), int(v[1])) for k, v in meta["dur"].items()}
    allowed_after = {pw: [w for w in ws if str(w) not in gd or pw in gd[str(w)]] for pw in ws}
    eval_cums = make_eval_cums_from_A(A_b, Md, Mh, K, ws, gd)
    ec = meta.get("end_cands") or [int(meta["last"]), int(meta["last"])]
    rR_min, rR_max = int(ec[0]), int(ec[-1])

    intervals: list[tuple[int, int]] = []
    for bi in sorted(set(errs)):
        if bi <= 0 or bi >= len(cur_g):
            continue
        r_bi = cur_g[bi][2]
        if r_bi in trusted and (r_bi - 1) in trusted:
            continue
        t_bi = cur_g[bi][0]
        dy_lo, dy_hi = max(0, t_bi // 1440 - pad_d), min(2159, t_bi // 1440 + pad_d)
        iL = bi
        while iL > 0 and cur_g[iL][0] > dy_lo * 1440:
            iL -= 1
        while iL > 0 and (
            (cur_g[iL][0] // 1440)
            == ((cur_g[iL][0] + dur[cur_g[iL][1]][0] + int(S[3 * cur_g[iL][2] + 1]) % dur[cur_g[iL][1]][1]) // 1440)
        ):
            iL -= 1
        iR = bi + 1
        while iR < len(cur_g) and cur_g[iR][0] < (dy_hi + 1) * 1440:
            iR += 1
        while iR < len(cur_g) and (
            (cur_g[iR][0] // 1440)
            == ((cur_g[iR][0] + dur[cur_g[iR][1]][0] + int(S[3 * cur_g[iR][2] + 1]) % dur[cur_g[iR][1]][1]) // 1440)
        ):
            iR += 1
        if intervals and iL <= intervals[-1][1]:
            prev_L, prev_R = intervals[-1]
            t_end = 3110400 if iR >= len(cur_g) else cur_g[iR][0]
            if (t_end - cur_g[prev_L][0]) <= max_span_days * 1440:
                intervals[-1] = (prev_L, max(prev_R, iR))
            elif iR > prev_R:
                intervals.append((prev_R, iR))
        else:
            intervals.append((iL, iR))

    err_set = set(errs)
    cell_obs: dict[tuple[int, int, tuple[bool, ...]], list[tuple[int, int]]] = defaultdict(list)
    h_bin = max(1, 1440 // Mh) if Mh > 1 else 1440
    if use_error_barriers:
        for idx_g in range(1, len(cur_g)):
            pw_e = cur_g[idx_g - 1][1]
            te, we, re = cur_g[idx_g]
            gm_e = tuple(u in allowed_after[pw_e] for u in ws)
            qe = int(S[3 * re]) % 100000
            if idx_g in err_set:
                if re not in trusted:
                    ce = eval_cums((te // 1440) % 360, te % 1440, pw_e)
                    wk_pred = min(K - 1, int(np.searchsorted(ce, qe / 100000.0, side="right")))
                    if w2k[we] < wk_pred:
                        cell_obs[((te // 1440) % 360, 0 if Mh == 1 else (te % 1440), gm_e)].append((max(0, qe - 1), wk_pred))
                    elif w2k[we] > wk_pred:
                        cell_obs[((te // 1440) % 360, 0 if Mh == 1 else (te % 1440), gm_e)].append((min(99999, qe + 1), wk_pred))
                continue
            dg, mg, wkg = (te // 1440) % 360, (0 if Mh == 1 else te % 1440), w2k[we]
            if re in trusted and (re - 1) in trusted:
                b0 = (mg // min(10, h_bin)) * min(10, h_bin)
                for ma in range(b0, min(1440, b0 + min(10, h_bin))):
                    cell_obs[(dg, 0 if Mh == 1 else ma, gm_e)].append((qe, wkg))
            else:
                cell_obs[(dg, mg, gm_e)].append((qe, wkg))
    else:
        for r_t, (t_t, w_t) in sorted(trusted.items()):
            if (r_t - 1) in trusted:
                pw_t = trusted[r_t - 1][1]
                gm_t = tuple(u in allowed_after[pw_t] for u in ws)
                cell_obs[((t_t // 1440) % 360, 0 if Mh == 1 else (t_t % 1440), gm_t)].append((int(S[3 * r_t]) % 100000, w2k[w_t]))

    nxt_g = list(cur_g)
    target_dat = dats[zones[0]] if zones else None
    for iL, iR in reversed(intervals):
        rL = nxt_g[iL][2]
        tL, wL = trusted.get(rL, (nxt_g[iL][0], nxt_g[iL][1]))
        is_tail = iR >= len(nxt_g)
        rR, tR, wR = (0, 0, 0) if is_tail else (nxt_g[iR][2], *trusted.get(nxt_g[iR][2], (nxt_g[iR][0], nxt_g[iR][1])))
        pre_m20, post_m20 = _compute_pre_post_m20(nxt_g, iL, iR, tL, tR, is_tail, dur, S)
        seg = bridge_segment_cropped(
            rL, tL, wL, rR, tR, wR, is_tail, rR_min, rR_max, pre_m20, post_m20,
            S, ws, w2k, dur, allowed_after, trusted, target_dat, eval_cums, cell_obs, (Mh == 1),
            beam_cap=beam_cap, soft_single_map=None,
        )
        if seg is not None:
            nxt_g = (nxt_g[:iL] + seg + nxt_g[iR:]) if not is_tail else (nxt_g[:iL] + seg)
    return nxt_g


def surgical_interval_pass(
    cur_g: list[tuple[int, int, int]],
    err_g_indices: list[int],
    a_3d: np.ndarray,
    S,
    meta: dict,
    ws: list[int],
    w2k: dict[int, int],
    dur: dict[int, tuple[int, int]],
    gd: dict,
    trusted: dict[int, tuple[int, int]],
    distinct_dats: list,
    forbid_tw: dict[int, set[tuple[int, int]]],
    hard_forbid_tw: dict[int, set[tuple[int, int]]] | None,
    pad_d: int,
    max_delta_per_interval: int = -1,
    require_changed: bool = False,
    beam_cap: int = 1000,
    forbid_w: dict[int, set[int]] | None = None,
    hard_forbid_w: dict[int, set[int]] | None = None,
) -> tuple[list[tuple[int, int, int]], int, int]:
    """Re-bridges surgical `+-pad_d` intervals and splices ONLY intervals satisfying
    `new_misses <= old_misses + max_delta_per_interval` (`-1` = strict improvement!)."""
    allowed_after = {pw: [w for w in ws if str(w) not in gd or pw in gd[str(w)]] for pw in ws}
    scorer = FastIntTableScorer(a_3d, ws, gd)
    ec = meta.get("end_cands") or [cur_g[-1][2], cur_g[-1][2]]
    rR_min, rR_max = int(ec[0]), int(ec[-1])

    intervals = build_surgical_intervals(cur_g, err_g_indices, dur, trusted, S, pad_d)
    nxt_g = list(cur_g)
    n_spliced = 0
    net_delta = 0

    for iL, iR in reversed(intervals):
        rL = nxt_g[iL][2]
        tL, wL = trusted.get(rL, (nxt_g[iL][0], nxt_g[iL][1]))
        is_tail = iR >= len(nxt_g)
        if is_tail:
            rR, tR, wR = 0, 0, 0
            old_slice = nxt_g[iL:]
        else:
            rR = nxt_g[iR][2]
            tR, wR = trusted.get(rR, (nxt_g[iR][0], nxt_g[iR][1]))
            old_slice = nxt_g[iL : iR + 1]

        old_misses = scorer.count_slice_misses(old_slice, S)
        pre_m20, post_m20 = _compute_pre_post_m20(nxt_g, iL, iR, tL, tR, is_tail, dur, S)
        seg = bridge_segment_multi_dat(
            rL, tL, wL, rR, tR, wR, is_tail, rR_min, rR_max, pre_m20, post_m20,
            S, ws, w2k, dur, allowed_after, trusted, distinct_dats, scorer,
            forbid_tw, hard_forbid_tw, forbid_w=forbid_w, hard_forbid_w=hard_forbid_w, beam_cap=beam_cap,
        )
        if seg is None:
            continue
        new_slice = seg if is_tail else (seg + [nxt_g[iR]])
        if require_changed and new_slice == old_slice:
            continue
        new_misses = scorer.count_slice_misses(new_slice, S)
        if new_misses <= old_misses + max_delta_per_interval:
            nxt_g = (nxt_g[:iL] + seg) if is_tail else (nxt_g[:iL] + seg + nxt_g[iR:])
            n_spliced += 1
            net_delta += (new_misses - old_misses)

    return nxt_g, n_spliced, net_delta


def initial_full_gap_rebridge(
    cur_traj: list[tuple[int, int, int]],
    a_3d: np.ndarray,
    S,
    ws: list[int],
    w2k: dict[int, int],
    dur: dict[int, tuple[int, int]],
    gd: dict,
    trusted: dict[int, tuple[int, int]],
    distinct_dats: list,
    bcap_small: int = 340,
    bcap_large: int = 480,
    forbid_tw: dict[int, set[tuple[int, int]]] | None = None,
    forbid_w: dict[int, set[int]] | None = None,
) -> tuple[list[tuple[int, int, int]], int]:
    """Trusted-anchor gap re-bridge (with tail) supporting `forbid_tw` and `forbid_w`."""
    allowed_after = {pw: [w for w in ws if str(w) not in gd or pw in gd[str(w)]] for pw in ws}
    scorer = FastIntTableScorer(a_3d, ws, gd)
    cur_by_r = {r: (t, w) for t, w, r in cur_traj}
    boot_r, last_r = cur_traj[0][2], cur_traj[-1][2]
    bad_ranks = set()
    for (tp, pw, rp), (t, w, r) in zip(cur_traj, cur_traj[1:]):
        ok, _ = scorer.eval_transition(pw, t, w, int(S[3 * r]) % 100000)
        if not ok:
            bad_ranks.add(r)
            if r in trusted and rp not in trusted:
                bad_ranks.add(rp)

    anchors = [boot_r]
    for t_m, w_m, r_m in cur_traj[1:]:
        if r_m in trusted:
            em = t_m + dur[w_m][0] + (int(S[3 * r_m + 1]) % dur[w_m][1])
            if (t_m // 1440) < (em // 1440):
                anchors.append(r_m)
    if anchors[-1] != last_r and last_r in trusted:
        anchors.append(last_r)

    grows: list[tuple[int, int, int]] = []
    replaced = 0
    fb_tw = forbid_tw if forbid_tw is not None else {}
    for rL, rR in zip(anchors, anchors[1:]):
        tL, wL = cur_by_r[rL]
        tR, wR = cur_by_r[rR]
        if rR == rL + 1:
            grows.append((tL, wL, rL))
            continue
        if not any(rr in bad_ranks for rr in range(rL + 1, min(rR + 1, last_r + 1))):
            for rk in range(rL, rR):
                tk, wk = cur_by_r[rk]
                grows.append((tk, wk, rk))
            continue
        dyL = tL // 1440
        pre_m20 = [0] * 20
        for ti, wi, ri in grows[-35:]:
            ei = min(tL, ti + dur[wi][0] + (int(S[3 * ri + 1]) % dur[wi][1]))
            if ei > dyL * 1440 and ti < tL:
                pre_m20[wi] += min(ei, (dyL + 1) * 1440) - max(ti, dyL * 1440)
        dyR = tR // 1440
        post_m20 = [0] * 20
        eR = min(3110400, tR + dur[wR][0] + (int(S[3 * rR + 1]) % dur[wR][1]))
        if eR >= (dyR + 1) * 1440:
            post_m20[wR] += (dyR + 1) * 1440 - tR
        bcap = bcap_small if (rR - rL) <= 220 else bcap_large
        seg = bridge_segment_multi_dat(
            rL, tL, wL, rR, tR, wR, False, last_r, last_r, pre_m20, post_m20,
            S, ws, w2k, dur, allowed_after, trusted, distinct_dats, scorer,
            fb_tw, None, forbid_w=forbid_w, beam_cap=bcap,
        )
        if seg is not None:
            grows.extend(seg)
            replaced += 1
        else:
            for rf in range(rL, rR):
                tf, wf = cur_by_r[rf]
                grows.append((tf, wf, rf))

    r_tail_L = anchors[-1]
    if r_tail_L < last_r and any(rr in bad_ranks for rr in range(r_tail_L + 1, last_r + 1)):
        tL, wL = cur_by_r[r_tail_L]
        dyL = tL // 1440
        pre_m20 = [0] * 20
        for ti, wi, ri in grows[-35:]:
            ei = min(tL, ti + dur[wi][0] + (int(S[3 * ri + 1]) % dur[wi][1]))
            if ei > dyL * 1440 and ti < tL:
                pre_m20[wi] += min(ei, (dyL + 1) * 1440) - max(ti, dyL * 1440)
        tail_seg = bridge_segment_multi_dat(
            r_tail_L, tL, wL, 0, 0, 0, True, last_r, last_r, pre_m20, [0] * 20,
            S, ws, w2k, dur, allowed_after, trusted, distinct_dats, scorer,
            fb_tw, None, forbid_w=forbid_w, beam_cap=bcap_large,
        )
        if tail_seg is not None:
            grows.extend(tail_seg)
            replaced += 1
        else:
            for rt in range(r_tail_L, last_r + 1):
                tt, wt = cur_by_r[rt]
                grows.append((tt, wt, rt))
    else:
        for rt in range(r_tail_L, last_r + 1):
            tt, wt = cur_by_r[rt]
            grows.append((tt, wt, rt))
    return grows, replaced


def fit_b1_warm_box255(
    grows: list[tuple[int, int, int]],
    Md: int,
    Mh: int,
    ws: list[int],
    w2k: dict[int, int],
    gd: dict,
    S,
    trusted_ranks: set[int],
    warm_u8_3d: np.ndarray,
) -> tuple[np.ndarray, int]:
    """Global continuous L-BFGS-B boost warm-started directly at `warm_u8_3d / 64.0` inside
    `[0, 255/64]` (zero `tc=0.012` blur destruction, direct `64x` scale into `[0..255]`!)."""
    K = len(ws)
    n_grid = Md * Mh
    n_pairs = len(grows) - 1
    state_map: dict[tuple[int, int], int] = {}
    occ_d: list[int] = []
    occ_m: list[int] = []
    pair_s = np.zeros(n_pairs, dtype=np.int32)
    qs = np.zeros(n_pairs, dtype=np.float64)
    rks = np.zeros(n_pairs, dtype=np.int32)
    gms = np.zeros((n_pairs, K), dtype=bool)
    base_rw = np.ones(n_pairs, dtype=np.float64)
    allow_map = {pw: tuple(str(u) not in gd or pw in gd[str(u)] for u in ws) for pw in ws}
    for idx, ((_, w1, _), (t2, w2, r2)) in enumerate(zip(grows, grows[1:])):
        de = 0 if Md == 1 else ((t2 // 1440) % 360)
        me = 0 if Mh == 1 else (t2 % 1440)
        s = state_map.get((de, me))
        if s is None:
            s = len(occ_d)
            state_map[(de, me)] = s
            occ_d.append(de)
            occ_m.append(me)
        pair_s[idx] = s
        qs[idx] = int(S[3 * r2]) % 100000
        rks[idx] = w2k[w2]
        gms[idx] = allow_map[w1]
        if r2 in trusted_ranks:
            base_rw[idx] = 24.0

    Bd_i, Dd = basis_1d_b1_any(360, Md)
    Bh_i, Dh = basis_1d_b1_any(1440, Mh)
    occ_d_arr = np.array(occ_d, dtype=np.int32)
    occ_m_arr = np.array(occ_m, dtype=np.int32)
    B_occ = sp.csr_matrix(Bd_i[occ_d_arr] / Dd) if Mh == 1 else build_B_occ_csr(Bd_i / Dd, Bh_i / Dh, occ_d_arr, occ_m_arr, 2)
    BT = B_occ.T.tocsr()

    u_s = qs / 100000.0
    ks = np.arange(K)[None, :]
    lt = gms & (ks < rks[:, None])
    le = gms & (ks <= rks[:, None])
    hlt = lt.any(axis=1)
    hgt = (gms & (ks > rks[:, None])).any(axis=1)
    c_f = 10.0 / 256.0
    rw = base_rw.copy()

    def fg(xv, tc, mg_lo_s, mg_hi_s):
        A_kg = xv.reshape(K, n_grid)
        R_occ = B_occ @ A_kg.T
        Rp = np.where(R_occ > 0.0, R_occ, 0.0)
        dRp = (R_occ > 0.0).astype(np.float64)
        rsum_raw = Rp.sum(axis=1)
        low_s = np.where(rsum_raw < 0.25, rsum_raw - 0.25, 0.0)
        loss_low = 2.0 * float((low_s * low_s).sum())
        dRp_sum = 4.0 * low_s[:, None]

        rs = rsum_raw[:, None] + 1e-12
        sh = Rp / rs
        z = np.clip((sh - c_f) / tc, -40.0, 40.0)
        sig = 1.0 / (1.0 + np.exp(-z))
        W_occ = Rp * sig

        We = np.where(gms, W_occ[pair_s], 0.0)
        tot = We.sum(axis=1) + 1e-12
        clt = np.where(lt, We, 0.0).sum(axis=1) / tot
        cle = np.where(le, We, 0.0).sum(axis=1) / tot

        mlo = np.minimum(mg_lo_s, 0.4 * u_s)
        mhi = np.minimum(mg_hi_s, 0.4 * (1.0 - u_s))
        v1 = np.where(hlt, np.maximum(0.0, clt - u_s + mlo), 0.0)
        v2 = np.where(hgt, np.maximum(0.0, u_s - cle + mhi), 0.0)
        sh_obs = sh[pair_s, rks]
        v_obs = np.maximum(0.0, (c_f + 0.00025) - sh_obs)
        loss_p = float(np.dot(rw, v1 * v1 + v2 * v2 + 2.5 * (v_obs * v_obs)))

        gWe = (2.0 * rw * v1 / tot)[:, None] * (lt.astype(np.float64) - clt[:, None] * gms)
        gWe += (2.0 * rw * v2 / tot)[:, None] * (cle[:, None] * gms - le.astype(np.float64))
        gW_occ = np.zeros_like(W_occ)
        np.add.at(gW_occ, pair_s, np.where(gms, gWe, 0.0))

        gsh_occ = np.zeros_like(W_occ)
        np.add.at(gsh_occ, (pair_s, rks), -5.0 * rw * v_obs)

        dsig = gW_occ * Rp * sig * (1.0 - sig) / tc
        gsh = (dsig + gsh_occ) / rs
        gRp = gW_occ * sig + gsh - (gsh * Rp).sum(axis=1, keepdims=True) / rs + dRp_sum
        dR = gRp * dRp
        gA_kg = (BT @ dR).T
        return loss_p + loss_low, gA_kg.ravel()

    ub = 255.0 / 64.0
    bnds = [(0.0, ub)] * (K * n_grid)
    x = np.clip(np.transpose(warm_u8_3d.astype(np.float64), (2, 0, 1)).ravel() / 64.0, 0.0, ub)
    best_A = x.reshape(K, n_grid).copy()
    best_err, _, _ = eval_exact_float_errors(best_A, B_occ, K, pair_s, qs, rks, gms)
    if best_err == 0:
        return best_A, 0

    schedule = [
        (0.00080, 0.000180, 0.000180, 180, 6.0),
        (0.00040, 0.000090, 0.000090, 200, 6.5),
        (0.00020, 0.000040, 0.000040, 210, 7.5),
        (0.00010, 0.000018, 0.000018, 220, 8.5),
        (0.00005, 0.000007, 0.000009, 240, 9.5),
        (0.000025, 0.000002, 0.0000035, 250, 11.0),
        (0.000012, 0.0000005, 0.0000018, 260, 13.0),
    ]
    for tc, mlo, mhi, mit, mult in schedule:
        _, bad_cur, _ = eval_exact_float_errors(x.reshape(K, n_grid), B_occ, K, pair_s, qs, rks, gms)
        if len(bad_cur) == 0:
            return x.reshape(K, n_grid).copy(), 0
        rw[:] = np.maximum(base_rw, 0.60 * rw)
        rw[bad_cur] = np.minimum(500_000.0, rw[bad_cur] * mult + 50.0)
        x = minimize(fg, x, args=(tc, mlo, mhi), jac=True, bounds=bnds, method="L-BFGS-B", options={"maxiter": mit}).x
        e_now, _, _ = eval_exact_float_errors(x.reshape(K, n_grid), B_occ, K, pair_s, qs, rks, gms)
        if e_now < best_err:
            best_err = e_now
            best_A = x.reshape(K, n_grid).copy()
        if best_err == 0:
            return best_A, 0

    if 1 <= best_err <= 16:
        rng = np.random.default_rng(4357)
        for j_try in range(4):
            sigma = 0.006 if j_try % 2 == 0 else 0.016
            xj = np.clip(best_A.ravel() + rng.normal(0.0, sigma, size=K * n_grid), 0.0, ub)
            _, bad_b, _ = eval_exact_float_errors(best_A, B_occ, K, pair_s, qs, rks, gms)
            rw[:] = base_rw
            rw[bad_b] = 2500.0
            for tc_j, mlo_j, mhi_j, mit_j in [
                (0.00030, 0.000012, 0.000016, 200),
                (0.00008, 0.000002, 0.000004, 220),
                (0.000018, 0.0000004, 0.0000015, 240),
            ]:
                xj = minimize(fg, xj, args=(tc_j, mlo_j, mhi_j), jac=True, bounds=bnds, method="L-BFGS-B", options={"maxiter": mit_j}).x
                e_j, _, _ = eval_exact_float_errors(xj.reshape(K, n_grid), B_occ, K, pair_s, qs, rks, gms)
                if e_j < best_err:
                    best_err = e_j
                    best_A = xj.reshape(K, n_grid).copy()
                if best_err == 0:
                    return best_A, 0
    return best_A, best_err


def try_close_u8_deep(
    P: FastRollProblem,
    cur_u8: np.ndarray,
    donor_mask: np.ndarray,
    is_tr_row: np.ndarray,
    anc_u8: np.ndarray | None,
    ws: list[int],
    dur: dict,
    gd: dict,
    b_r: int,
    b_w: int,
    l_r: int,
    v5_rows: list,
    dats: dict,
    zones: list[int],
    S,
    deep: bool = False,
) -> tuple[np.ndarray | None, np.ndarray, np.ndarray]:
    cur = run_byte_lines_trusted(P, cur_u8, is_tr_row, sweeps=65, seed=701)
    bad, act_cur = decision_bad_and_active(P, cur)
    if len(bad) > (35 if deep else 18):
        return None, cur, bad

    k2r = build_knot_index(P)
    rng = np.random.default_rng(919)
    for idx_ps, (halo, rad, pol, secs) in enumerate([
        (0, 8, "mix", 0.25),
        (1, 16, "mix", 0.35),
        (2, 36, "original", 0.55),
        *([(3, 96, "mix", 0.90), (4, 255, "original", 1.40)] if deep else []),
    ]):
        if len(bad) == 0:
            break
        while len(bad) > 0:
            progressed = False
            bad_set = set(int(x) for x in bad)
            for ti in rng.permutation(bad):
                t_i = int(ti)
                if t_i not in bad_set:
                    continue
                res = fixed_mask_patch_step(P, cur, t_i, bad_set, act_cur, donor_mask, k2r, halo, rad, pol, secs)
                if res is not None:
                    cur, bad, act_cur = res
                    bad_set = set(int(x) for x in bad)
                    progressed = True
                    if len(bad) == 0:
                        break
            if not progressed:
                break
        if len(bad) > 0:
            cur = run_byte_lines_trusted(P, cur, is_tr_row, sweeps=16, seed=1200 + idx_ps)
            bad, act_cur = decision_bad_and_active(P, cur)

    box_sched = [
        (3, 0, 0.30), (8, 0, 0.35), (3, 1, 0.45), (20, 0, 0.45), (8, 1, 0.55),
        (48, 0, 0.55), (18, 1, 0.70), (6, 2, 0.80),
        *([(40, 1, 0.90), (18, 2, 1.10), (255, 0, 0.90), (110, 1, 1.25), (48, 2, 1.50), (28, 3, 2.20), (14, 4, 2.80)] if deep else []),
    ]
    if 0 < len(bad) <= 26:
        for idx_bx, (rad_b, halo_b, sec_b) in enumerate(box_sched):
            if len(bad) == 0:
                break
            if halo_b == 3 and len(bad) > 4:
                continue
            if halo_b >= 4 and len(bad) > 2:
                continue
            while len(bad) > 0:
                prog_b = False
                for ti in rng.permutation(bad)[:20]:
                    t_i = int(ti)
                    if t_i not in set(int(x) for x in bad):
                        continue
                    got_b = exact_box_cpsat_step(P, cur, bad, t_i, k2r, rad_b, halo_b, sec_b)
                    if got_b is not None:
                        cur, bad, act_cur = got_b
                        prog_b = True
                        if len(bad) == 0:
                            break
                if not prog_b:
                    break
            if len(bad) > 0:
                cur = run_byte_lines_trusted(P, cur, is_tr_row, sweeps=16, seed=6100 + idx_bx)
                bad, act_cur = decision_bad_and_active(P, cur)

    max_stages = 3 if deep else 1
    if 0 < len(bad) <= 26:
        for stage in range(max_stages):
            if len(bad) == 0:
                break
            any_gain = False
            for ix_t in rng.permutation(bad)[:16]:
                t_i = int(ix_t)
                if t_i not in set(int(x) for x in bad):
                    continue
                for d_ref, alt_f, is_int in [
                    (donor_mask, 0, True),
                    (None, 0, True),
                    (None, 1, True),
                    (None, 2, True),
                    (None, 1, False),
                    (None, 2, False),
                ]:
                    got = global_lazy_milp_step(P, cur, [t_i], bad, d_ref, alt_f, integer=is_int, limit=18)
                    if got is None:
                        continue
                    v_cand = run_byte_lines_trusted(P, got[0], is_tr_row, sweeps=18, seed=5000 + t_i + stage)
                    bb, aa = decision_bad_and_active(P, v_cand)
                    if len(bb) < len(bad):
                        cur, bad, act_cur = v_cand, bb, aa
                        any_gain = True
                        break
                if len(bad) == 0:
                    break
            if not any_gain:
                break

    if deep and 0 < len(bad) <= 18:
        cur_s, nb_s = cpsat_repair_soft(P, cur, cap=255, radius=255, rounds=14, sec_per_step=3.5, l1_anchor_3d=cur)
        if nb_s == 0:
            cur = cur_s
            bad, act_cur = decision_bad_and_active(P, cur)

    if len(bad) == 0:
        cur = remove_ties_u8(P, cur)
        if len(P.bad_rolls(cur.reshape(-1, P.K))) > 0:
            cur = run_native_byte_lines(P, cur, sweeps=16, seed=8888)
            cur = remove_ties_u8(P, cur)
        if len(P.bad_rolls(cur.reshape(-1, P.K))) > 0:
            cur, _ = local_halo_cpsat_pass(P, cur, anc_u8 if anc_u8 is not None else cur, max_targets_per_stage=25)
        if full_verify_Aint(cur, ws, dur, gd, b_r, b_w, l_r, v5_rows, dats, zones, S):
            return cur, cur, np.array([], dtype=np.int64)
    return None, cur, bad


def solve_pool_surgical_ratchet(base: Path, pool: str):
    if pool == "1061":
        return
    out_dir = base / "witnesses/staged"
    if (out_dir / f"standalone_b1_{pool}.npz").exists():
        print(f"[SKIP {pool}] already solved in staged/", flush=True)
        return

    t0 = time.time()
    S = np.load(base / "stream/mt19937_4357.npy", mmap_mode="r")
    gv5 = json.loads((base / "meta/gates.json").read_bytes())
    pg = json.loads((base / "meta/pool_groups.json").read_bytes()) | EXTRA_PG
    dats = load_dats(base)
    extra_anchors = {
        int(k): (int(v[0]), int(v[1]))
        for k, v in json.loads((base / "meta/extra_checks.json").read_bytes()).get(pool, {}).items()
    }

    A0, ws, sol0 = load_release_table(base, pool)
    Md0, Mh0, K = A0.shape
    if Mh0 <= 24:
        return
    w2k = {w: i for i, w in enumerate(ws)}
    gd = {k: list(v) for k, v in gv5.get(pool, {}).items()}
    zones = [z for z in pg[pool] if z in dats]
    distinct_dats = []
    for z in zones:
        if not any(dats[z] == prev for prev in distinct_dats):
            distinct_dats.append(dats[z])

    jm = base / f"meta/pools/{pool}.json"
    if jm.exists():
        meta = json.loads(jm.read_bytes())
        if pool == "1048":
            meta["dur"]["19"] = [780, 60]
        dur = {int(k): (int(v[0]), int(v[1])) for k, v in meta["dur"].items()}
    else:
        dur = EXTRA_DUR[pool]
        meta = {
            "weathers": ws,
            "dur": {str(k): list(v) for k, v in dur.items()},
            "start": int(sol0["boot_roll"]),
            "last": int(sol0["last_r"]),
            "end_cands": [int(sol0["last_r"]), int(sol0["last_r"])],
        }

    v5_full = load_v5_with_sources(((base / "rolls/current") if (base / "rolls/current/1000.txt").exists() else (base / "rolls/current")) / f"{pool}.txt")
    v5_rows = [(t, w, r) for t, _, w, r, _, _ in v5_full if t < 3110400]
    trusted = {r: (t, w) for t, w, r in v5_rows} | extra_anchors
    boot_r, boot_w = int(sol0["boot_roll"]), int(sol0["boot_weather"])
    raw_traj = generate_region_schedule_t0(A0.tolist(), ws, dur, gd, boot_r, boot_w)
    m_raw = dict(meta, start=raw_traj[0][2], last=raw_traj[-1][2], end_cands=[raw_traj[-1][2], raw_traj[-1][2]])
    b_r0, g_r0, vm_r0, _, bd_r0, _ = eval_traj_metrics(raw_traj, S, m_raw, gd, {"v5": trusted}, dats, zones)
    if b_r0 or g_r0 or vm_r0["v5"] != 0 or bd_r0:
        orig_traj = bridge_all_gaps_fast(pool, raw_traj, S, meta, gd, trusted, dats, zones, is_1d_day=False)
    else:
        orig_traj = raw_traj
    is_tr_orig = np.array([r in trusted for _, _, r in orig_traj[1:]], dtype=bool)

    pol = CROSS_ERA_POLICY.get(pool)
    p_pool = pol[0] if pol else None
    pol_mode = pol[1] if pol else None
    A_pres = load_release_table(base, p_pool)[0] if p_pool else None
    pres_miss_before, pres_tot_pairs = score_on_present_v5(base, p_pool, A0, ws, gv5, S) if p_pool else (None, None)
    seed_dir = base / "witnesses/seeds"

    Md_try = 36
    anc_u8 = upsample_day_grid(A_pres, Md_try, 24) if A_pres is not None else None
    P_orig = FastRollProblem(Md_try, 24, K, ws, gd, orig_traj, S)

    Ah0 = upsample_day_grid(A0, Md_try, 24)
    A_bl_a0 = run_byte_lines_trusted(P_orig, Ah0, is_tr_orig, sweeps=75, seed=675)
    bd_a0, _ = decision_bad_and_active(P_orig, A_bl_a0)
    tr_bad_a0 = int(is_tr_orig[bd_a0].sum())

    cand_starters: list[tuple[int, str, np.ndarray]] = [(len(bd_a0), "a0_trusted_bl", A_bl_a0)]
    i_fn = seed_dir / f"witness_{pool}_{Md_try}x24.npz"
    Ai = None
    if i_fn.exists():
        Ai = np.load(i_fn)["A"].astype(np.int64)
        Ai_bl = run_byte_lines_trusted(P_orig, Ai, is_tr_orig, sweeps=75, seed=733)
        bd_i, _ = decision_bad_and_active(P_orig, Ai_bl)
        # Prefer pure seed_indiv_bl (0 v5 errors in SEED!) whenever competitive with A0
        cand_starters.append((len(bd_i) - 35, "seed_indiv_bl", Ai_bl))
        A_mix = np.clip(np.rint(0.55 * Ai + 0.45 * Ah0), 0, 255).astype(np.int64)
        Amix_bl = run_byte_lines_trusted(P_orig, A_mix, is_tr_orig, sweeps=75, seed=799)
        bd_m, _ = decision_bad_and_active(P_orig, Amix_bl)
        cand_starters.append((len(bd_m), "blend_seed_a0_bl", Amix_bl))

    j_fn = seed_dir / f"witness_{pool}+{p_pool}_{Md_try}x24.npz" if (p_pool and pol_mode == "full" and pool != "1026") else None
    cand_starters.sort(key=lambda x: x[0])
    starters: list[tuple[str, np.ndarray]] = [(tag, arr) for _, tag, arr in cand_starters]
    if j_fn is not None and j_fn.exists():
        Aj = np.load(j_fn)["A"].astype(np.int64)
        # Put cross-era joint witness first on full-compatible [S] pools (like 1022, r60)!
        starters.insert(0, ("seed_joint_raw", Aj))
    elif Ai is not None and pool in ("1025", "1021"):
        starters.append(("seed_indiv_raw", Ai))

    print(
        f"[RATCHET {pool} 36x24] orig_traj a0_bl={len(bd_a0)} (tr_bad={tr_bad_a0}, zones={len(zones)}/{len(distinct_dats)}dats, {time.time()-t0:.1f}s)",
        flush=True,
    )

    def maybe_save(sol_u8: np.ndarray, traj_ref: list[tuple[int, int, int]], st_tag: str) -> bool:
        b_r, b_w, l_r = traj_ref[0][2], traj_ref[0][1], traj_ref[-1][2]
        g_chk = {r: (t, w) for t, w, r in generate_region_schedule_t0(sol_u8.tolist(), ws, dur, gd, b_r, b_w)}
        extra_ok = sum(1 for r_c, tw_c in extra_anchors.items() if g_chk.get(r_c) == tw_c)
        if extra_ok != len(extra_anchors):
            return False
        extra_m: dict[str, Any] = {"solver_source": f"surgical_ratchet_{st_tag}_{Md_try}x24"}
        if A_pres is not None and pres_tot_pairs:
            p_miss_after, _ = score_on_present_v5(base, p_pool, sol_u8, ws, gv5, S)
            extra_m.update({
                "cross_era_present_pool": p_pool,
                "cross_era_policy": pol_mode,
                "present_v5_misses_before": pres_miss_before,
                "present_v5_misses_after": p_miss_after,
                "present_v5_total_pairs": pres_tot_pairs,
            })
        save_verified_uint8(out_dir, pool, sol_u8, ws, sol0, b_r, b_w, l_r, extra_m)
        print(
            f"[SOLVED {pool}!] {Md0}x{Mh0} -> {Md_try}x24 ({Md_try*24*K}B, max={int(sol_u8.max())}, EXTRA={extra_ok}/{len(extra_anchors)}, {time.time()-t0:.1f}s)!",
            flush=True,
        )
        return True

    only_starter = os.environ.get("ONLY_STARTER", "").strip()
    if only_starter:
        starters = [(t, a) for t, a in starters if t == only_starter] or starters

    for st_tag, guide_u8_init in starters:
        if (out_dir / f"standalone_b1_{pool}.npz").exists():
            print(f"[SKIP {pool}] solved concurrently!", flush=True)
            return
        cur_anc = anc_u8 if anc_u8 is not None else guide_u8_init
        best_traj = list(orig_traj)
        P_best = FastRollProblem(Md_try, 24, K, ws, gd, best_traj, S)
        is_tr_best = np.array([r in trusted for _, _, r in best_traj[1:]], dtype=bool)
        best_u8 = guide_u8_init.copy()
        best_bad, best_act = decision_bad_and_active(P_best, best_u8)
        forbid_tw: dict[int, set[tuple[int, int]]] = defaultdict(set)
        forbid_w: dict[int, set[int]] = defaultdict(set)
        accum_hard_fw: dict[int, set[int]] = defaultdict(set)
        side_a_pivots: set[tuple[int, int]] = set()
        stall = 0

        # Step 0: Optional one-shot initial full-gap re-bridge ONLY before starting the surgical ratchet!
        init_g, n_init_rep = initial_full_gap_rebridge(
            best_traj, best_u8, S, ws, w2k, dur, gd, trusted, distinct_dats
        )
        meta_i = dict(meta, start=init_g[0][2], last=init_g[-1][2], end_cands=[init_g[-1][2], init_g[-1][2]])
        bi, gi, vmi, _, bdi, _ = eval_traj_metrics(init_g, S, meta_i, gd, {"v5": trusted}, dats, zones)
        if not (bi or gi or vmi["v5"] != 0 or bdi):
            P_init = FastRollProblem(Md_try, 24, K, ws, gd, init_g, S)
            is_tr_init = np.array([r in trusted for _, _, r in init_g[1:]], dtype=bool)
            init_u8 = run_byte_lines_trusted(P_init, best_u8, is_tr_init, sweeps=80, seed=1401)
            init_bad, init_act = decision_bad_and_active(P_init, init_u8)
            print(
                f"  [{pool} {st_tag}] init_gap_rebridge (rep={n_init_rep}) bad: {len(best_bad)} -> {len(init_bad)} (tr={int(is_tr_init[init_bad].sum())}, {time.time()-t0:.1f}s)",
                flush=True,
            )
            if len(init_bad) < len(best_bad):
                best_traj, P_best, is_tr_best = init_g, P_init, is_tr_init
                best_u8, best_bad, best_act = init_u8, init_bad, init_act

        for em in range(28):
            if (out_dir / f"standalone_b1_{pool}.npz").exists():
                print(f"[SKIP {pool}] solved concurrently!", flush=True)
                return

            P_best = FastRollProblem(Md_try, 24, K, ws, gd, best_traj, S)
            is_tr_best = np.array([r in trusted for _, _, r in best_traj[1:]], dtype=bool)
            b_r, b_w, l_r = best_traj[0][2], best_traj[0][1], best_traj[-1][2]
            meta_c = dict(meta, start=b_r, last=l_r, end_cands=[l_r, l_r])

            # Step 1: Direct uint8 polish + CP-SAT box + global lazy MILP ONLY when state changed (stall == 0)!
            if stall == 0 and len(best_bad) <= 28:
                sol_u8, pol_u8, pol_bad = try_close_u8_deep(
                    P_best, best_u8, best_act, is_tr_best, cur_anc, ws, dur, gd,
                    b_r, b_w, l_r, v5_rows, dats, zones, S,
                    deep=(len(best_bad) <= 14),
                )
                if sol_u8 is not None and maybe_save(sol_u8, best_traj, st_tag):
                    return
                if len(pol_bad) < len(best_bad):
                    best_u8 = pol_u8
                    best_bad, best_act = decision_bad_and_active(P_best, best_u8)
                    stall = 0
                    print(
                        f"  [{pool} {st_tag}] em={em} u8_polish -> {len(best_bad)} (tr={int(is_tr_best[best_bad].sum())}, {time.time()-t0:.1f}s)",
                        flush=True,
                    )

            # Step 1b: Warm-started Global Continuous L-BFGS-B Boost inside [0, 255/64] (solves coupled multi-cell shifts & accelerates sparse pools!)
            smooth_A_kg = None
            if stall == 0 and (len(best_bad) <= 18 or (len(best_bad) >= 35 and em % 2 == 0)):
                A_kg_w, f_err_w = fit_b1_warm_box255(
                    best_traj, Md_try, 24, ws, w2k, gd, S, set(trusted.keys()), best_u8
                )
                smooth_A_kg = np.maximum(64.0 * A_kg_w, 0.05)
                a_w_u8 = np.clip(np.rint(64.0 * np.transpose(A_kg_w.reshape(K, Md_try, 24), (1, 2, 0))), 0, 255).astype(np.int64)
                u8_w = run_byte_lines_trusted(P_best, a_w_u8, is_tr_best, sweeps=85, seed=7700 + em)
                bad_w, act_w = decision_bad_and_active(P_best, u8_w)
                print(
                    f"  [{pool} {st_tag}] em={em} warm_lbfgs float_err={f_err_w} -> u8_bad={len(bad_w)} (was {len(best_bad)}, {time.time()-t0:.1f}s)",
                    flush=True,
                )
                if len(bad_w) <= 22 and (f_err_w <= 6 or len(bad_w) < len(best_bad)):
                    A_f2 = np.transpose(A_kg_w.reshape(K, Md_try, 24), (1, 2, 0)).reshape(-1, K)
                    raw_f = (
                        A_f2[P_best.node[:, 0]] * P_best.co[:, 0:1]
                        + A_f2[P_best.node[:, 1]] * P_best.co[:, 1:2]
                        + A_f2[P_best.node[:, 2]] * P_best.co[:, 2:3]
                        + A_f2[P_best.node[:, 3]] * P_best.co[:, 3:4]
                    )
                    d_mask_w = (128.0 * raw_f) >= (5.0 * raw_f.sum(axis=1, keepdims=True))
                    sol_w, u8_w2, bad_w2 = try_close_u8_deep(
                        P_best, u8_w, d_mask_w, is_tr_best, cur_anc, ws, dur, gd,
                        b_r, b_w, l_r, v5_rows, dats, zones, S,
                        deep=(len(bad_w) <= 12),
                    )
                    if sol_w is not None and maybe_save(sol_w, best_traj, st_tag):
                        return
                    if len(bad_w2) < len(bad_w):
                        u8_w, bad_w = u8_w2, bad_w2
                        _, act_w = decision_bad_and_active(P_best, u8_w)
                if len(bad_w) < len(best_bad):
                    best_u8, best_bad, best_act = u8_w, bad_w, act_w
                    stall = 0

            # Step 2: Two-Sided Single-Conflict & Multi-Island Endgame Finisher ONLY when stall == 0 and 1..6 residual rolls!
            if stall == 0 and 0 < len(best_bad) <= 6:
                for ix_dbg in best_bad:
                    td, wd, rd = best_traj[int(ix_dbg) + 1]
                    tpd, wpd, rpd = best_traj[int(ix_dbg)]
                    print(
                        f"    [ENDGAME {pool}] ix={int(ix_dbg)} r={rd}(tr={rd in trusted}) prev_r={rpd}(tr={rpd in trusted}) d={(td//1440)%360} m={td%1440} q={int(S[3*rd])%100000} w={wd} prev_w={wpd}",
                        flush=True,
                    )
                endgame_progressed = False

                # Step 2A: Strict-Improvement SideA FIRST (multi-island + single-roll); save sideways pivot for Step 2C AFTER SideB!
                saved_sideways: tuple[tuple[int, int], int, list[tuple[int, int, int]], np.ndarray, np.ndarray, np.ndarray] | None = None
                if len(best_bad) >= 2:
                    multi_fw: dict[int, set[int]] = defaultdict(set, {rk: set(vs) for rk, vs in accum_hard_fw.items()})
                    multi_targs: list[int] = []
                    cur_pivs: list[tuple[int, int]] = []
                    for ix_m in best_bad:
                        ix_mi = int(ix_m)
                        _, wm, rm = best_traj[ix_mi + 1]
                        _, wpm, rpm = best_traj[ix_mi]
                        if rm not in trusted:
                            multi_fw[rm].add(wm)
                            multi_targs.append(ix_mi + 1)
                            cur_pivs.append((rm, wm))
                        elif rpm not in trusted:
                            multi_fw[rpm].add(wpm)
                            multi_targs.append(ix_mi)
                            cur_pivs.append((rpm, wpm))
                    if multi_targs:
                        for pad_m in (4, 8, 15):
                            cand_m, n_sp_m, _ = surgical_interval_pass(
                                best_traj, multi_targs, best_u8, S, meta_c, ws, w2k, dur, gd,
                                trusted, distinct_dats, forbid_tw, None, pad_d=pad_m,
                                max_delta_per_interval=4, require_changed=True, beam_cap=1250,
                                forbid_w=forbid_w, hard_forbid_w=multi_fw,
                            )
                            if n_sp_m == 0:
                                continue
                            mm = dict(meta, start=cand_m[0][2], last=cand_m[-1][2], end_cands=[cand_m[-1][2], cand_m[-1][2]])
                            bm, gm, vmm, _, bdm, _ = eval_traj_metrics(cand_m, S, mm, gd, {"v5": trusted}, dats, zones)
                            if bm or gm or vmm["v5"] != 0 or bdm:
                                continue
                            P_m = FastRollProblem(Md_try, 24, K, ws, gd, cand_m, S)
                            is_tr_m = np.array([r in trusted for _, _, r in cand_m[1:]], dtype=bool)
                            u8_m = run_byte_lines_trusted(P_m, best_u8, is_tr_m, sweeps=95, seed=3900 + pad_m)
                            bad_m, act_m = decision_bad_and_active(P_m, u8_m)
                            if len(bad_m) < len(best_bad) or len(bad_m) <= 2:
                                sol_m, u8_m, bad_m = try_close_u8_deep(
                                    P_m, u8_m, act_m, is_tr_m, cur_anc,
                                    ws, dur, gd, cand_m[0][2], cand_m[0][1], cand_m[-1][2], v5_rows, dats, zones, S,
                                    deep=(len(bad_m) > 0),
                                )
                                if sol_m is not None and maybe_save(sol_m, cand_m, st_tag):
                                    return
                                _, act_m = decision_bad_and_active(P_m, u8_m)
                            if len(bad_m) < len(best_bad):
                                for rk_p, wk_p in cur_pivs:
                                    forbid_w[rk_p].add(wk_p)
                                    accum_hard_fw[rk_p].add(wk_p)
                                    side_a_pivots.add((rk_p, wk_p))
                                print(
                                    f"  [{pool} {st_tag}] em={em} SideA multi-island(sp={n_sp_m}, pad={pad_m}) -> {len(bad_m)} ({time.time()-t0:.1f}s)",
                                    flush=True,
                                )
                                best_traj, best_u8, best_bad, best_act = cand_m, u8_m, bad_m, act_m
                                stall = 0
                                endgame_progressed = True
                                break
                if endgame_progressed:
                    continue

                def _piv_order(ix_val: Any) -> tuple[bool, int]:
                    ixi = int(ix_val)
                    _, wv, rv = best_traj[ixi + 1]
                    _, wpv, rpv = best_traj[ixi]
                    pk = (rv, wv) if rv not in trusted else (rpv, wpv)
                    return (pk in side_a_pivots, ixi)

                for ix_raw in sorted(list(best_bad), key=_piv_order):
                    ix = int(ix_raw)
                    tb, wb, rb = best_traj[ix + 1]
                    tp, wp, rp = best_traj[ix]
                    hard_fw = None
                    piv_key = None
                    target_g_idx = ix + 1
                    if rb not in trusted:
                        hard_fw = defaultdict(set, {rk: set(vs) for rk, vs in accum_hard_fw.items()})
                        hard_fw[rb].add(wb)
                        piv_key = (rb, wb)
                    elif rp not in trusted:
                        hard_fw = defaultdict(set, {rk: set(vs) for rk, vs in accum_hard_fw.items()})
                        hard_fw[rp].add(wp)
                        piv_key = (rp, wp)
                        target_g_idx = ix
                    if hard_fw is not None:
                        for pad_try in (4, 8, 15, 24):
                            cand_a, n_sp_a, _ = surgical_interval_pass(
                                best_traj, [target_g_idx], best_u8, S, meta_c, ws, w2k, dur, gd,
                                trusted, distinct_dats, forbid_tw, None, pad_d=pad_try,
                                max_delta_per_interval=16, require_changed=True, beam_cap=1250,
                                forbid_w=forbid_w, hard_forbid_w=hard_fw,
                            )
                            if n_sp_a == 0:
                                continue
                            ma = dict(meta, start=cand_a[0][2], last=cand_a[-1][2], end_cands=[cand_a[-1][2], cand_a[-1][2]])
                            ba, ga, vma, _, bda, _ = eval_traj_metrics(cand_a, S, ma, gd, {"v5": trusted}, dats, zones)
                            if ba or ga or vma["v5"] != 0 or bda:
                                continue
                            P_a = FastRollProblem(Md_try, 24, K, ws, gd, cand_a, S)
                            is_tr_a = np.array([r in trusted for _, _, r in cand_a[1:]], dtype=bool)
                            u8_a = run_byte_lines_trusted(P_a, best_u8, is_tr_a, sweeps=85, seed=3100 + pad_try)
                            bad_a, act_a = decision_bad_and_active(P_a, u8_a)
                            if 0 < len(bad_a) < len(best_bad) or 0 < len(bad_a) <= 2:
                                sol_a, u8_a, bad_a = try_close_u8_deep(
                                    P_a, u8_a, act_a, is_tr_a, cur_anc,
                                    ws, dur, gd, cand_a[0][2], cand_a[0][1], cand_a[-1][2], v5_rows, dats, zones, S,
                                    deep=True,
                                )
                                if sol_a is not None and maybe_save(sol_a, cand_a, st_tag):
                                    return
                                _, act_a = decision_bad_and_active(P_a, u8_a)
                            elif len(bad_a) == 0:
                                sol_a, u8_a, bad_a = try_close_u8_deep(
                                    P_a, u8_a, act_a, is_tr_a, cur_anc,
                                    ws, dur, gd, cand_a[0][2], cand_a[0][1], cand_a[-1][2], v5_rows, dats, zones, S,
                                    deep=False,
                                )
                                if sol_a is not None and maybe_save(sol_a, cand_a, st_tag):
                                    return
                            if len(bad_a) < len(best_bad):
                                print(
                                    f"  [{pool} {st_tag}] em={em} SideA rank-w-ban r={rb} w={wb} pad={pad_try} -> {len(bad_a)} ({time.time()-t0:.1f}s)",
                                    flush=True,
                                )
                                if piv_key is not None:
                                    forbid_w[piv_key[0]].add(piv_key[1])
                                    accum_hard_fw[piv_key[0]].add(piv_key[1])
                                best_traj, best_u8, best_bad, best_act = cand_a, u8_a, bad_a, act_a
                                stall = 0
                                endgame_progressed = True
                                break
                            if piv_key is not None and piv_key not in side_a_pivots and len(bad_a) <= len(best_bad) + 1:
                                if saved_sideways is None or len(bad_a) < len(saved_sideways[4]):
                                    saved_sideways = (piv_key, pad_try, cand_a, u8_a, bad_a, act_a)
                    if endgame_progressed:
                        break
                if endgame_progressed:
                    continue

                # Step 2B: Multi-Pin + Single-Pin SideB Cell-Flip (solves DAT-forced rare weathers like Riverne 1009 d=243..253 w=11 gales!)
                if len(best_bad) >= 2:
                    is_tr_mp = is_tr_best.copy()
                    for ix_mp in best_bad:
                        is_tr_mp[int(ix_mp)] = True
                    u8_mp = run_byte_lines_trusted(P_best, best_u8, is_tr_mp, sweeps=110, seed=4050 + em)
                    mp_bad, _ = decision_bad_and_active(P_best, u8_mp)
                    old_bad_set = set(int(x) for x in best_bad)
                    mp_bad_set = set(int(x) for x in mp_bad)
                    if (
                        len(old_bad_set - mp_bad_set) >= 1
                        and int(is_tr_best[mp_bad].sum()) == 0
                        and 0 < len(mp_bad) <= len(best_bad) + 10
                    ):
                        mp_err_idx = [int(j) + 1 for j in mp_bad]
                        A_kg_mp = np.transpose(np.maximum(u8_mp.astype(np.float64), 0.05), (2, 0, 1)).reshape(K, Md_try * 24)
                        for pad_mp in (4, 8, 14):
                            cand_mp = surgical_barrier_rebridge(
                                best_traj, mp_err_idx, A_kg_mp, Md_try, 24, S, meta_c, ws, w2k, gd, trusted, dats, zones, pad_d=pad_mp
                            )
                            if cand_mp == best_traj:
                                continue
                            mmp = dict(meta, start=cand_mp[0][2], last=cand_mp[-1][2], end_cands=[cand_mp[-1][2], cand_mp[-1][2]])
                            bmp, gmp, vmmp, _, bdmp, _ = eval_traj_metrics(cand_mp, S, mmp, gd, {"v5": trusted}, dats, zones)
                            if bmp or gmp or vmmp["v5"] != 0 or bdmp:
                                continue
                            P_mp = FastRollProblem(Md_try, 24, K, ws, gd, cand_mp, S)
                            is_tr_mp2 = np.array([r in trusted for _, _, r in cand_mp[1:]], dtype=bool)
                            u8_mp0 = run_byte_lines_trusted(P_mp, u8_mp, is_tr_mp2, sweeps=90, seed=4200 + pad_mp)
                            bad_mp0, act_mp0 = decision_bad_and_active(P_mp, u8_mp0)
                            if len(bad_mp0) <= len(best_bad) + 1:
                                sol_mp, u8_mpf, bad_mpf = try_close_u8_deep(
                                    P_mp, u8_mp0, act_mp0, is_tr_mp2, cur_anc,
                                    ws, dur, gd, cand_mp[0][2], cand_mp[0][1], cand_mp[-1][2], v5_rows, dats, zones, S,
                                    deep=True,
                                )
                                if sol_mp is not None and maybe_save(sol_mp, cand_mp, st_tag):
                                    return
                                if len(bad_mpf) < len(best_bad):
                                    print(
                                        f"  [{pool} {st_tag}] em={em} SideB multi-pin(pad={pad_mp}) -> {len(bad_mpf)} ({time.time()-t0:.1f}s)",
                                        flush=True,
                                    )
                                    best_traj, best_u8 = cand_mp, u8_mpf
                                    best_bad, best_act = decision_bad_and_active(P_mp, best_u8)
                                    stall = 0
                                    endgame_progressed = True
                                    break
                if endgame_progressed:
                    continue

                for ix_raw in sorted(list(best_bad), key=_piv_order):
                    ix = int(ix_raw)
                    _, _, rb = best_traj[ix + 1]
                    is_tr_pin = is_tr_best.copy()
                    is_tr_pin[ix] = True
                    u8_pin = run_byte_lines_trusted(P_best, best_u8, is_tr_pin, sweeps=90, seed=4100 + (ix % 997))
                    pin_bad, _ = decision_bad_and_active(P_best, u8_pin)
                    if ix in set(int(x) for x in pin_bad):
                        k2r_tmp = build_knot_index(P_best)
                        knots_ix = P_best.node[ix][P_best.co[ix] > 0]
                        nb_rows = sorted({
                            int(nb_i)
                            for kn in knots_ix
                            for nb_i in k2r_tmp[int(kn)]
                            if not is_tr_best[int(nb_i)]
                        })
                        if nb_rows:
                            relax_arr = np.unique(np.r_[best_bad, np.array(nb_rows[:12], dtype=np.int64)])
                            got_force = exact_box_cpsat_step(P_best, best_u8, relax_arr, ix, k2r_tmp, 64, 2, 1.8)
                            if got_force is not None:
                                u8_pin, pin_bad, _ = got_force
                    if (
                        (ix not in set(int(x) for x in pin_bad))
                        and int(is_tr_best[pin_bad].sum()) == 0
                        and 0 < len(pin_bad) <= len(best_bad) + 6
                    ):
                        pin_err_idx = [int(j) + 1 for j in pin_bad]
                        A_kg_pin = np.transpose(np.maximum(u8_pin.astype(np.float64), 0.05), (2, 0, 1)).reshape(K, Md_try * 24)
                        for pad_b in (4, 8, 15):
                            cand_b = surgical_barrier_rebridge(
                                best_traj, pin_err_idx, A_kg_pin, Md_try, 24, S, meta_c, ws, w2k, gd, trusted, dats, zones, pad_d=pad_b
                            )
                            if cand_b == best_traj:
                                continue
                            mb = dict(meta, start=cand_b[0][2], last=cand_b[-1][2], end_cands=[cand_b[-1][2], cand_b[-1][2]])
                            bb, gb, vmb, _, bdb, _ = eval_traj_metrics(cand_b, S, mb, gd, {"v5": trusted}, dats, zones)
                            if bb or gb or vmb["v5"] != 0 or bdb:
                                continue
                            P_b = FastRollProblem(Md_try, 24, K, ws, gd, cand_b, S)
                            is_tr_b = np.array([r in trusted for _, _, r in cand_b[1:]], dtype=bool)
                            u8_b0 = run_byte_lines_trusted(P_b, u8_pin, is_tr_b, sweeps=80, seed=4500 + pad_b)
                            bad_b0, act_b0 = decision_bad_and_active(P_b, u8_b0)
                            if len(bad_b0) <= len(best_bad) + 1:
                                sol_b, u8_b, bad_b = try_close_u8_deep(
                                    P_b, u8_b0, act_b0, is_tr_b, cur_anc,
                                    ws, dur, gd, cand_b[0][2], cand_b[0][1], cand_b[-1][2], v5_rows, dats, zones, S,
                                    deep=True,
                                )
                                if sol_b is not None and maybe_save(sol_b, cand_b, st_tag):
                                    return
                                if len(bad_b) < len(best_bad):
                                    print(
                                        f"  [{pool} {st_tag}] em={em} SideB cell-flip r={rb} pad={pad_b} -> {len(bad_b)} ({time.time()-t0:.1f}s)",
                                        flush=True,
                                    )
                                    best_traj, best_u8 = cand_b, u8_b
                                    best_bad, best_act = decision_bad_and_active(P_b, best_u8)
                                    stall = 0
                                    endgame_progressed = True
                                    break
                    if endgame_progressed:
                        break
                if endgame_progressed:
                    continue

                # Step 2C: Sideways SideA Pivot-Escape ONLY when both strict SideA and SideB found no strict decrease!
                if saved_sideways is not None:
                    piv_sw, pad_sw, cand_sw, u8_sw, bad_sw, act_sw = saved_sideways
                    side_a_pivots.add(piv_sw)
                    forbid_w[piv_sw[0]].add(piv_sw[1])
                    accum_hard_fw[piv_sw[0]].add(piv_sw[1])
                    print(
                        f"  [{pool} {st_tag}] em={em} SideA pivot-escape r={piv_sw[0]} w={piv_sw[1]} pad={pad_sw} -> {len(bad_sw)} ({time.time()-t0:.1f}s)",
                        flush=True,
                    )
                    best_traj, best_u8, best_bad, best_act = cand_sw, u8_sw, bad_sw, act_sw
                    stall = 0
                    continue

            if stall >= 6:
                break

            # Step 2b: On em == 0..1 when > 55 errors, run 1-2 full-gap tabu passes; for em >= 2, slice 1000..2047-roll
            # gaps into bounded 24..54-day windows (beam_cap=1150, forbid_w) so long gaps never suffer 2000-step beam truncation!
            if len(best_bad) > 55 and em < 2:
                for ix_fg in best_bad:
                    ix_i = int(ix_fg)
                    t_f, w_f, r_f = best_traj[ix_i + 1]
                    tp_f, wp_f, rp_f = best_traj[ix_i]
                    if r_f not in trusted:
                        forbid_tw[r_f].add((t_f, w_f))
                        forbid_w[r_f].add(w_f)
                    elif rp_f not in trusted:
                        forbid_tw[rp_f].add((tp_f, wp_f))
                        forbid_w[rp_f].add(wp_f)
                fg_g, fg_rep = initial_full_gap_rebridge(
                    best_traj, best_u8, S, ws, w2k, dur, gd, trusted, distinct_dats,
                    bcap_small=360, bcap_large=500, forbid_tw=forbid_tw, forbid_w=forbid_w,
                )
                mfg = dict(meta, start=fg_g[0][2], last=fg_g[-1][2], end_cands=[fg_g[-1][2], fg_g[-1][2]])
                bfg, gfg, vmfg, _, bdfg, _ = eval_traj_metrics(fg_g, S, mfg, gd, {"v5": trusted}, dats, zones)
                if fg_g != best_traj and not (bfg or gfg or vmfg["v5"] != 0 or bdfg):
                    P_fg = FastRollProblem(Md_try, 24, K, ws, gd, fg_g, S)
                    is_tr_fg = np.array([r in trusted for _, _, r in fg_g[1:]], dtype=bool)
                    u8_fg = run_byte_lines_trusted(P_fg, best_u8, is_tr_fg, sweeps=85, seed=8100 + em * 23)
                    bad_fg, act_fg = decision_bad_and_active(P_fg, u8_fg)
                    print(
                        f"  [{pool} {st_tag}] em={em+1} full_gap_tabu(rep={fg_rep}) -> {len(bad_fg)} (best={len(best_bad)}, tr={int(is_tr_fg[bad_fg].sum())}, {time.time()-t0:.1f}s)",
                        flush=True,
                    )
                    if len(bad_fg) < len(best_bad):
                        best_traj, best_u8, best_bad, best_act = fg_g, u8_fg, bad_fg, act_fg
                        stall = 0
                        continue

            # Step 2c: Seamlessly Stitched Bounded-Width (`<=22` days, ~165 rolls) Barrier Rebridge FIRST (eliminates 2000-roll beam truncation!)
            pad_bar = (6, 4, 8, 5, 10, 7)[(em + stall) % 6]
            err_g_bar = [int(ix) + 1 for ix in best_bad]
            A_kg_u8 = smooth_A_kg if smooth_A_kg is not None else np.transpose(np.maximum(best_u8.astype(np.float64), 0.05), (2, 0, 1)).reshape(K, Md_try * 24)
            cand_bar = bounded_barrier_rebridge(
                best_traj, err_g_bar, A_kg_u8, Md_try, 24, S, meta_c, ws, w2k, gd, trusted, dats, zones,
                pad_d=pad_bar, max_span_days=22, use_error_barriers=True, beam_cap=950,
            )
            mbar = dict(meta, start=cand_bar[0][2], last=cand_bar[-1][2], end_cands=[cand_bar[-1][2], cand_bar[-1][2]])
            b_br, g_br, vm_br, _, bd_br, _ = eval_traj_metrics(cand_bar, S, mbar, gd, {"v5": trusted}, dats, zones)
            if cand_bar != best_traj and not (b_br or g_br or vm_br["v5"] != 0 or bd_br):
                P_br = FastRollProblem(Md_try, 24, K, ws, gd, cand_bar, S)
                is_tr_br = np.array([r in trusted for _, _, r in cand_bar[1:]], dtype=bool)
                u8_br = run_byte_lines_trusted(P_br, best_u8, is_tr_br, sweeps=85, seed=2100 + em * 17)
                bad_br, act_br = decision_bad_and_active(P_br, u8_br)
                if len(bad_br) < len(best_bad):
                    print(
                        f"  [{pool} {st_tag}] em={em+1} bounded_barrier(pad={pad_bar}, n={len(err_g_bar)}) -> {len(bad_br)} (tr={int(is_tr_br[bad_br].sum())}, {time.time()-t0:.1f}s)",
                        flush=True,
                    )
                    best_traj, best_u8, best_bad, best_act = cand_bar, u8_br, bad_br, act_br
                    stall = 0
                    continue

            if len(best_bad) > 55:
                for ix_ck in best_bad:
                    ix_i = int(ix_ck)
                    t_f, w_f, r_f = best_traj[ix_i + 1]
                    tp_f, wp_f, rp_f = best_traj[ix_i]
                    if r_f not in trusted:
                        forbid_tw[r_f].add((t_f, w_f))
                        forbid_w[r_f].add(w_f)
                    elif rp_f not in trusted:
                        forbid_tw[rp_f].add((tp_f, wp_f))
                        forbid_w[rp_f].add(wp_f)
                pad_chunk = (10, 16, 8, 22)[(em + stall) % 4]
                err_ck = [
                    (int(ix) if (best_traj[int(ix) + 1][2] in trusted and best_traj[int(ix)][2] not in trusted) else int(ix) + 1)
                    for ix in best_bad
                ]
                cand_ck, n_sp_ck, dlt_ck = surgical_interval_pass(
                    best_traj, err_ck, best_u8, S, meta_c, ws, w2k, dur, gd,
                    trusted, distinct_dats, forbid_tw, None, pad_d=pad_chunk,
                    max_delta_per_interval=2, require_changed=True, beam_cap=1150, forbid_w=forbid_w,
                )
                mck = dict(meta, start=cand_ck[0][2], last=cand_ck[-1][2], end_cands=[cand_ck[-1][2], cand_ck[-1][2]])
                bck, gck, vmck, _, bdck, _ = eval_traj_metrics(cand_ck, S, mck, gd, {"v5": trusted}, dats, zones)
                if n_sp_ck > 0 and not (bck or gck or vmck["v5"] != 0 or bdck):
                    P_ck = FastRollProblem(Md_try, 24, K, ws, gd, cand_ck, S)
                    is_tr_ck = np.array([r in trusted for _, _, r in cand_ck[1:]], dtype=bool)
                    u8_ck = run_byte_lines_trusted(P_ck, best_u8, is_tr_ck, sweeps=85, seed=8600 + em * 19)
                    bad_ck, act_ck = decision_bad_and_active(P_ck, u8_ck)
                    print(
                        f"  [{pool} {st_tag}] em={em+1} chunk_gap_surg(pad={pad_chunk}, sp={n_sp_ck}, dlt={dlt_ck}) -> {len(bad_ck)} (best={len(best_bad)}, tr={int(is_tr_ck[bad_ck].sum())}, {time.time()-t0:.1f}s)",
                        flush=True,
                    )
                    if len(bad_ck) < len(best_bad):
                        best_traj, best_u8, best_bad, best_act = cand_ck, u8_ck, bad_ck, act_ck
                        stall = 0
                        continue

            # Step 4: Tabu Co-Move Surgical Pass with Start-Time-Invariant Rank-Weather Tabu (forbid_w)!
            for ix_raw in best_bad:
                ix_f = int(ix_raw)
                tb, wb, rb = best_traj[ix_f + 1]
                tp, wp, rp = best_traj[ix_f]
                if rb not in trusted:
                    forbid_tw[rb].add((tb, wb))
                    forbid_w[rb].add(wb)
                elif rp not in trusted:
                    forbid_tw[rp].add((tp, wp))
                    forbid_w[rp].add(wp)

            pad_co = 3 if len(best_bad) > 70 else (6, 11, 17, 24, 8, 14)[(stall + em) % 6]
            all_eco = [
                (int(ix) if (best_traj[int(ix) + 1][2] in trusted and best_traj[int(ix)][2] not in trusted) else int(ix) + 1)
                for ix in best_bad
            ]
            err_idx_co = all_eco[(em + stall) % 2 :: 2] if len(all_eco) > 90 else all_eco
            cand_c, n_sp_c, dlt_c = surgical_interval_pass(
                best_traj, err_idx_co, best_u8, S, meta_c, ws, w2k, dur, gd,
                trusted, distinct_dats, forbid_tw, None, pad_d=pad_co,
                max_delta_per_interval=(1 if len(best_bad) <= 45 else 3),
                require_changed=True, beam_cap=1050, forbid_w=forbid_w,
            )
            mc = dict(meta, start=cand_c[0][2], last=cand_c[-1][2], end_cands=[cand_c[-1][2], cand_c[-1][2]])
            bc, gc, vmc, _, bdc, _ = eval_traj_metrics(cand_c, S, mc, gd, {"v5": trusted}, dats, zones)
            if n_sp_c == 0 or bc or gc or vmc["v5"] != 0 or bdc:
                stall += 1
                continue

            P_c = FastRollProblem(Md_try, 24, K, ws, gd, cand_c, S)
            is_tr_c = np.array([r in trusted for _, _, r in cand_c[1:]], dtype=bool)
            u8_c = run_byte_lines_trusted(P_c, best_u8, is_tr_c, sweeps=85, seed=5100 + em * 31)
            bad_c, act_c = decision_bad_and_active(P_c, u8_c)
            if len(bad_c) >= len(best_bad) and stall >= 2:
                alt_seed = Ai if (Ai is not None and stall % 2 == 1) else Ah0
                u8_alt = run_byte_lines_trusted(P_c, alt_seed, is_tr_c, sweeps=85, seed=6100 + em * 19)
                bad_alt, act_alt = decision_bad_and_active(P_c, u8_alt)
                if len(bad_alt) < len(bad_c):
                    u8_c, bad_c, act_c = u8_alt, bad_alt, act_alt

            print(
                f"  [{pool} {st_tag}] em={em+1} tabu_comove(pad={pad_co}, sp={n_sp_c}, dlt={dlt_c}) -> {len(bad_c)} (best={len(best_bad)}, tr={int(is_tr_c[bad_c].sum())}, {time.time()-t0:.1f}s)",
                flush=True,
            )
            if len(bad_c) < len(best_bad):
                best_traj, best_u8, best_bad, best_act = cand_c, u8_c, bad_c, act_c
                stall = 0
            elif len(bad_c) == len(best_bad) and stall <= 3:
                best_traj, best_u8, best_bad, best_act = cand_c, u8_c, bad_c, act_c
                stall += 1
            else:
                for ix_rej in bad_c:
                    tr_j, wr_j, rr_j = cand_c[int(ix_rej) + 1]
                    if rr_j not in trusted:
                        forbid_tw[rr_j].add((tr_j, wr_j))
                        forbid_w[rr_j].add(wr_j)
                stall += 1

    print(f"[OPEN {pool}] surgical ratchet finished starters without 0-err uint8 ({time.time()-t0:.1f}s)", flush=True)


def main():
    base = Path(sys.argv[1])
    for p in [x.strip() for x in sys.argv[2].split(",") if x.strip()]:
        if p != "1061":
            solve_pool_surgical_ratchet(base, p)


if __name__ == "__main__":
    main()
