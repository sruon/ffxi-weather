"""
Alternating bilinear L-BFGS expectation-maximization and DP gap re-bridging solver.
"""
from __future__ import annotations

import os
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[_v] = "1"

from collections import defaultdict
import json
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any
import numpy as np

HERE = Path(__file__).resolve().parent
R6 = HERE
R5 = HERE
sys.path[:0] = [str(HERE), str(R6), str(R5)]

from cpsat_packer import FastRollProblem, full_verify_Aint
from turbo_closer import CROSS_ERA_POLICY, build_knot_index, local_halo_cpsat_pass
from cross_era_solver import (
    cpsat_repair_soft,
    load_release_table,
    make_table_cums_fn,
    save_verified_uint8,
    score_on_present_v5,
    upsample_day_grid,
)
from complete_2d_solver import load_dats
from regional_b1_solver import eval_traj_metrics
from anchored_b1_solver import load_v5_with_sources
from gap_bridge_solver import EXTRA_PG, GRP, compute_cropped_exact_reach, predict_day_3slot
from outlier_refiner import surgical_barrier_rebridge
from b1_engine import EXTRA_DUR, generate_region_schedule_t0
from lp_uint8_solver import (
    BYTE_LINES_BIN,
    decision_bad_and_active,
    exact_box_cpsat_step,
    fit_b1_on_grows_nobail,
    fixed_mask_patch_step,
    global_lazy_milp_step,
    quantize_smooth_to_uint8,
    remove_ties_u8,
    run_native_byte_lines,
)


def run_byte_lines_trusted(
    P: FastRollProblem,
    a_3d: np.ndarray,
    is_tr_row: np.ndarray,
    sweeps: int = 70,
    seed: int = 675,
) -> np.ndarray:
    """Runs `byte_lines` with bit 30 (`64x` base weight) set on all recorded `v5 + EXTRA` rows."""
    if not BYTE_LINES_BIN.exists():
        return a_3d
    a_work = np.clip(a_3d, 0, 255).astype(np.int64)
    bad0, _ = decision_bad_and_active(P, a_work)
    if len(bad0) == 0:
        return a_work
    wcost0 = int(np.where(is_tr_row[bad0], 64, 1).sum())
    with tempfile.TemporaryDirectory() as tmp:
        case_p = Path(tmp) / "in.bin"
        out_p = Path(tmp) / "out.bin"
        g_red = np.gcd.reduce(P.co, axis=1)[:, None]
        co = P.co // np.maximum(1, g_red)
        gate_bits = (P.gate.astype(np.int64) @ (1 << np.arange(P.K, dtype=np.int64))) | (
            is_tr_row.astype(np.int64) << 30
        )
        with case_p.open("wb") as f:
            np.array([len(P.q), P.K, P.Md * P.Mh, 255], dtype="<i4").tofile(f)
            a_work.astype("<i4").tofile(f)
            np.column_stack((P.q, P.labels, gate_bits, P.node, co)).astype("<i4").tofile(f)
        res = subprocess.run(
            [str(BYTE_LINES_BIN), str(case_p), str(out_p), str(sweeps), str(seed)],
            capture_output=True,
            text=True,
        )
        if res.returncode == 0 and out_p.exists():
            a_new = np.fromfile(out_p, dtype="<i4").reshape(a_3d.shape).astype(np.int64)
            bad1, _ = decision_bad_and_active(P, a_new)
            wcost1 = int(np.where(is_tr_row[bad1], 64, 1).sum())
            if wcost1 <= wcost0:
                return a_new
    return a_work


def bridge_segment_tabu(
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
    target_dat,
    eval_cums,
    cell_obs: dict,
    forbid_tw: dict[int, set[tuple[int, int]]],
    beam_cap: int = 240,
):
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
    qR_u = ((int(S[3 * rR]) % 100000) / 100000.0) if not is_tail else 0.0
    wkR = w2k[wR] if not is_tail else 0

    for r in range(rL + 1, max_r_step + 1):
        q_int = int(S[3 * r]) % 100000
        q_u = q_int / 100000.0
        dd_r = int(S[3 * r + 1])
        forced_tw = trusted_map.get(r)
        tabu_set = forbid_tw.get(r) if forced_tw is None else None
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
            existing_pts = cell_obs.get(((t // 1440) % 360, t % 1440, gm_pw))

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
                        if predict_day_3slot(nm) != target_dat[ndy]:
                            dat_valid = False
                            break
                        nm = [0] * 20
                        ndy += 1
                    if not dat_valid:
                        continue
                    if ndy < 2160 and sum(nm) > 0:
                        td = target_dat[ndy]
                        if td[2] == -1 and any(nm[u] >= 60 for u in range(5, 20, 2)):
                            continue
                        if td[1] == -1 and any(
                            ((sum(nm[u] for u in range(20) if GRP[u] == g) * (5 if g >= 4 else 4)) // 4) >= 300
                            for g in (1, 2, 4, 6, 8, 10, 12, 14, 16, 18)
                            if g != td[0]
                        ):
                            continue
                        rem_day = 1440 - sum(nm)
                        s_td0 = ((sum(nm[u] for u in range(20) if GRP[u] == td[0]) + rem_day) * (5 if td[0] >= 4 else 4)) // 4
                        if any(
                            ((sum(nm[u] for u in range(20) if GRP[u] == g) * (5 if g >= 4 else 4)) // 4) > s_td0
                            for g in (1, 2, 4, 6, 8, 10, 12, 14, 16, 18)
                            if g != td[0]
                        ):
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
                if c_lo <= q_u < c_hi and c_hi > c_lo + 1e-9:
                    step_pen = 0.0
                elif c_hi <= c_lo + 1e-9 and forced_tw is None:
                    step_pen = 26.0 + 20.0 * min(abs(q_u - c_lo), abs(q_u - c_hi))
                else:
                    step_pen = 14.0 + 20.0 * min(abs(q_u - c_lo), abs(q_u - c_hi))

                if tabu_set is not None and (t, w) in tabu_set:
                    step_pen += 35.0

                if not is_tail and r == rR - 1:
                    cumsR = eval_cums((tR // 1440) % 360, tR % 1440, w)
                    cR_lo = 0.0 if wkR == 0 else cumsR[wkR - 1]
                    cR_hi = cumsR[wkR]
                    if not (cR_lo <= qR_u < cR_hi and cR_hi > cR_lo + 1e-9):
                        step_pen += 14.0 + 20.0 * min(abs(qR_u - cR_lo), abs(qR_u - cR_hi))

                inv_pen = 0.0
                if existing_pts is not None:
                    for qo, wko in existing_pts:
                        if (q_int < qo and wk > wko) or (q_int > qo and wk < wko):
                            inv_pen += 50.0
                            break

                nsc = sc - step_pen - inv_pen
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


def rebridge_tabu_with_tail(
    cur_traj: list,
    S,
    meta: dict,
    ws: list[int],
    gd: dict,
    trusted: dict,
    target_dat,
    eval_cums,
    bad_ranks_under_guide: set[int],
    forbid_tw: dict[int, set[tuple[int, int]]],
    bcap_small: int = 240,
    bcap_large: int = 300,
) -> tuple[list, int, int, int]:
    w2k = {w: i for i, w in enumerate(ws)}
    dur = {int(k): (int(v[0]), int(v[1])) for k, v in meta["dur"].items()}
    allowed_after = {pw: [w for w in ws if str(w) not in gd or pw in gd[str(w)]] for pw in ws}
    cur_by_r = {r: (t, w) for t, w, r in cur_traj}
    boot_r, last_r = cur_traj[0][2], cur_traj[-1][2]

    cell_obs = defaultdict(list)
    for r, (t, w) in sorted(trusted.items()):
        if (r - 1) in trusted:
            pw = trusted[r - 1][1]
            gm = tuple(u in allowed_after[pw] for u in ws)
            cell_obs[((t // 1440) % 360, t % 1440, gm)].append((int(S[3 * r]) % 100000, w2k[w]))

    anchors = [boot_r]
    for t_m, w_m, r_m in cur_traj[1:]:
        if r_m in trusted:
            em = t_m + dur[w_m][0] + (int(S[3 * r_m + 1]) % dur[w_m][1])
            if (t_m // 1440) < (em // 1440):
                anchors.append(r_m)
    if anchors[-1] != last_r and last_r in trusted:
        anchors.append(last_r)

    grows = []
    skipped, replaced, kept = 0, 0, 0
    for rL, rR in zip(anchors, anchors[1:]):
        tL, wL = cur_by_r[rL]
        tR, wR = cur_by_r[rR]
        if rR == rL + 1:
            grows.append((tL, wL, rL))
            skipped += 1
            continue
        if not any(rr in bad_ranks_under_guide for rr in range(rL + 1, min(rR + 1, last_r + 1))):
            for r_k in range(rL, rR):
                tk, wk = cur_by_r[r_k]
                grows.append((tk, wk, r_k))
            skipped += 1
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
        seg = bridge_segment_tabu(
            rL, tL, wL, rR, tR, wR, False, last_r, last_r, pre_m20, post_m20,
            S, ws, w2k, dur, allowed_after, trusted, target_dat, eval_cums, cell_obs, forbid_tw, beam_cap=bcap,
        )
        if seg is not None:
            grows.extend(seg)
            replaced += 1
        else:
            for r_fb in range(rL, rR):
                tf, wf = cur_by_r[r_fb]
                grows.append((tf, wf, r_fb))
            kept += 1

    r_tail_L = anchors[-1]
    if r_tail_L < last_r and any(rr in bad_ranks_under_guide for rr in range(r_tail_L + 1, last_r + 1)):
        tL, wL = cur_by_r[r_tail_L]
        dyL = tL // 1440
        pre_m20 = [0] * 20
        for ti, wi, ri in grows[-35:]:
            ei = min(tL, ti + dur[wi][0] + (int(S[3 * ri + 1]) % dur[wi][1]))
            if ei > dyL * 1440 and ti < tL:
                pre_m20[wi] += min(ei, (dyL + 1) * 1440) - max(ti, dyL * 1440)
        tail_seg = bridge_segment_tabu(
            r_tail_L, tL, wL, 0, 0, 0, True, last_r, last_r, pre_m20, [0] * 20,
            S, ws, w2k, dur, allowed_after, trusted, target_dat, eval_cums, cell_obs, forbid_tw, beam_cap=bcap_large,
        )
        if tail_seg is not None:
            grows.extend(tail_seg)
            replaced += 1
        else:
            for r_tail in range(r_tail_L, last_r + 1):
                tt, wt = cur_by_r[r_tail]
                grows.append((tt, wt, r_tail))
            kept += 1
    else:
        for r_tail in range(r_tail_L, last_r + 1):
            tt, wt = cur_by_r[r_tail]
            grows.append((tt, wt, r_tail))
        skipped += 1
    return grows, skipped, replaced, kept


def try_close_u8_fast(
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
    cur = run_byte_lines_trusted(P, cur_u8, is_tr_row, sweeps=55, seed=701)
    bad, act_cur = decision_bad_and_active(P, cur)
    if len(bad) > (35 if deep else 18):
        return None, cur, bad

    k2r = build_knot_index(P)
    rng = np.random.default_rng(919)
    for idx_ps, (halo, rad, pol, secs) in enumerate([
        (0, 8, "mix", 0.25),
        (1, 16, "mix", 0.35),
        (2, 36, "original", 0.55),
        *( [(3, 96, "mix", 0.90), (4, 255, "original", 1.40)] if deep else [] ),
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
            cur = run_byte_lines_trusted(P, cur, is_tr_row, sweeps=14, seed=1200 + idx_ps)
            bad, act_cur = decision_bad_and_active(P, cur)

    # Exact bounded-box neighborhood CP-SAT allowing arbitrary 10/256 retention-mask switches!
    box_sched = [
        (3, 0, 0.30), (8, 0, 0.35), (3, 1, 0.45), (20, 0, 0.45), (8, 1, 0.55),
        (48, 0, 0.55), (18, 1, 0.70), (6, 2, 0.80),
        *( [(40, 1, 0.90), (18, 2, 1.10), (255, 0, 0.90), (110, 1, 1.25), (48, 2, 1.50)] if deep else [] ),
    ]
    if 0 < len(bad) <= 26:
        for idx_bx, (rad_b, halo_b, sec_b) in enumerate(box_sched):
            if len(bad) == 0:
                break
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
                cur = run_byte_lines_trusted(P, cur, is_tr_row, sweeps=14, seed=6100 + idx_bx)
                bad, act_cur = decision_bad_and_active(P, cur)

    max_stages = 3 if deep else 1
    if 0 < len(bad) <= 28:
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
                    got = global_lazy_milp_step(P, cur, [t_i], bad, d_ref, alt_f, integer=is_int, limit=16)
                    if got is None:
                        continue
                    v_cand = run_byte_lines_trusted(P, got[0], is_tr_row, sweeps=16, seed=5000 + t_i + stage)
                    bb, aa = decision_bad_and_active(P, v_cand)
                    if len(bb) < len(bad):
                        cur, bad, act_cur = v_cand, bb, aa
                        any_gain = True
                        break
                if len(bad) == 0:
                    break
            if not any_gain:
                break

    if deep and 0 < len(bad) <= 22:
        cur_s, nb_s = cpsat_repair_soft(P, cur, cap=255, radius=255, rounds=12, sec_per_step=3.5, l1_anchor_3d=cur)
        if nb_s == 0:
            cur = cur_s
            bad, act_cur = decision_bad_and_active(P, cur)

    if len(bad) == 0:
        cur = remove_ties_u8(P, cur)
        if len(P.bad_rolls(cur.reshape(-1, P.K))) > 0:
            cur = run_native_byte_lines(P, cur, sweeps=14, seed=8888)
            cur = remove_ties_u8(P, cur)
        if len(P.bad_rolls(cur.reshape(-1, P.K))) > 0:
            cur, _ = local_halo_cpsat_pass(P, cur, anc_u8 if anc_u8 is not None else cur, max_targets_per_stage=25)
        if full_verify_Aint(cur, ws, dur, gd, b_r, b_w, l_r, v5_rows, dats, zones, S):
            return cur, cur, np.array([], dtype=np.int64)
    return None, cur, bad


def record_bad_and_knot_neighbors(
    P: FastRollProblem,
    traj: list,
    bad_indices: np.ndarray,
    trusted: dict,
    forced_untrusted: set[int],
    k2r: list[np.ndarray],
    forbid_tw: dict[int, set[tuple[int, int]]],
) -> set[int]:
    """Marks untrusted bad ranks into `forbid_tw`, and when a `trusted` or `forced_untrusted` roll
    (or tiny `<= 6` residual) fails, adds untrusted neighbor ranks sharing its 4 knots into
    `bad_ranks` (so their segments re-bridge under the updated table) WITHOUT forbidding good rolls!"""
    bad_ranks: set[int] = set()
    expand_small = len(bad_indices) <= 6
    for ix_raw in bad_indices:
        ix = int(ix_raw)
        tb, wb, rb = traj[ix + 1]
        if rb not in trusted:
            if (tb, wb) in forbid_tw.get(rb, set()):
                forced_untrusted.add(rb)
            bad_ranks.add(rb)
            forbid_tw[rb].add((tb, wb))
        if (rb in trusted) or (rb in forced_untrusted) or expand_small:
            tp, wp, rp = traj[ix]
            if rp not in trusted:
                bad_ranks.add(rp)
                if rb in trusted:
                    forbid_tw[rp].add((tp, wp))
            knots = P.node[ix][P.co[ix] > 0]
            for kn in knots:
                for nb_i in k2r[int(kn)]:
                    _, _, rn = traj[int(nb_i) + 1]
                    if rn not in trusted and rn not in forced_untrusted:
                        bad_ranks.add(rn)
    return bad_ranks


def solve_pool_bl_em(base: Path, pool: str):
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
    extra_anchors = {int(k): (int(v[0]), int(v[1])) for k, v in json.loads((base / "meta/extra_checks.json").read_bytes()).get(pool, {}).items()}

    A0, ws, sol0 = load_release_table(base, pool)
    Md0, Mh0, K = A0.shape
    if Mh0 <= 24:
        return
    w2k = {w: i for i, w in enumerate(ws)}
    gd = {k: list(v) for k, v in gv5.get(pool, {}).items()}
    zones = [z for z in pg[pool] if z in dats]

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

    v5_full = load_v5_with_sources(base / f"rolls/current/{pool}.txt")
    v5_rows = [(t, w, r) for t, _, w, r, _, _ in v5_full if t < 3110400]
    trusted = {r: (t, w) for t, w, r in v5_rows} | extra_anchors
    boot_r, boot_w = int(sol0["boot_roll"]), int(sol0["boot_weather"])
    orig_traj = generate_region_schedule_t0(A0.tolist(), ws, dur, gd, boot_r, boot_w)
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
    A_bl_a0 = run_byte_lines_trusted(P_orig, Ah0, is_tr_orig, sweeps=70, seed=675)
    bd_a0, _ = decision_bad_and_active(P_orig, A_bl_a0)
    tr_bad_a0 = int(is_tr_orig[bd_a0].sum())

    starters: list[tuple[str, np.ndarray]] = [("a0_trusted_bl", A_bl_a0)]
    j_fn = seed_dir / f"witness_{pool}+{p_pool}_{Md_try}x24.npz" if (p_pool and pol_mode == "full" and pool != "1026") else None
    i_fn = seed_dir / f"witness_{pool}_{Md_try}x24.npz"
    if j_fn is not None and j_fn.exists():
        Aj = np.load(j_fn)["A"].astype(np.int64)
        # Keep raw joint SEED witness un-distorted by sub-hour orig_traj for initial rebridge!
        starters.insert(0, ("seed_joint_raw", Aj))
    if i_fn.exists():
        Ai = np.load(i_fn)["A"].astype(np.int64)
        Ai_bl = run_byte_lines_trusted(P_orig, Ai, is_tr_orig, sweeps=60, seed=733)
        bd_i, _ = decision_bad_and_active(P_orig, Ai_bl)
        if pool in ("1025", "1021", "r60"):
            starters.insert(0, ("seed_indiv_raw", Ai))
            starters.insert(1, ("seed_indiv_bl", Ai_bl))
        elif len(bd_i) <= len(bd_a0):
            starters.insert(0, ("seed_indiv_bl", Ai_bl))
            starters.append(("seed_indiv_raw", Ai))
        else:
            starters.append(("seed_indiv_bl", Ai_bl))
            starters.append(("seed_indiv_raw", Ai))

    print(
        f"[BL-EM {pool} 36x24] orig_traj trusted_byte_lines(A0_up) bad={len(bd_a0)} (tr_bad={tr_bad_a0}, {time.time()-t0:.1f}s)",
        flush=True,
    )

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
        forced_untrusted: set[int] = set()
        smooth_tried_sigs: set[tuple[int, int]] = set()
        stall = 0

        for em in range(20):
            if (out_dir / f"standalone_b1_{pool}.npz").exists():
                print(f"[SKIP {pool}] solved concurrently!", flush=True)
                return

            P_best = FastRollProblem(Md_try, 24, K, ws, gd, best_traj, S)
            is_tr_best = np.array([(r in trusted) or (r in forced_untrusted) for _, _, r in best_traj[1:]], dtype=bool)
            b_r, b_w, l_r = best_traj[0][2], best_traj[0][1], best_traj[-1][2]

            if len(best_bad) <= 28:
                sol_u8, pol_u8, pol_bad = try_close_u8_fast(
                    P_best, best_u8, best_act, is_tr_best, cur_anc, ws, dur, gd, b_r, b_w, l_r, v5_rows, dats, zones, S,
                    deep=(len(best_bad) <= 12),
                )
                # If greedy byte_lines jammed corners at 1..6 bad rolls, run global smooth continuous fit + quantizer once!
                sig_sm = (len(pol_bad), hash(tuple(int(x) for x in pol_bad)))
                if sol_u8 is None and len(pol_bad) <= 6 and sig_sm not in smooth_tried_sigs:
                    smooth_tried_sigs.add(sig_sm)
                    A_kg_sm, f_err_sm = fit_b1_on_grows_nobail(best_traj, Md_try, 24, ws, w2k, gd, S, trusted_ranks=None)
                    print(f"  [{pool} {st_tag}] smooth un-jammer at u8_bad={len(pol_bad)} -> float_errs={f_err_sm} ({time.time()-t0:.1f}s)", flush=True)
                    if f_err_sm <= 8:
                        A_3d_sm = np.maximum(0.0, np.transpose(A_kg_sm.reshape(K, Md_try, 24), (1, 2, 0)))
                        sol_u8 = quantize_smooth_to_uint8(
                            P_best, A_3d_sm, cur_anc, ws, dur, gd, b_r, b_w, l_r, v5_rows, dats, zones, S
                        )
                if sol_u8 is not None:
                    g_chk = {r: (t, w) for t, w, r in generate_region_schedule_t0(sol_u8.tolist(), ws, dur, gd, b_r, b_w)}
                    extra_ok = sum(1 for r_c, tw_c in extra_anchors.items() if g_chk.get(r_c) == tw_c)
                    if extra_ok == len(extra_anchors):
                        extra_m: dict[str, Any] = {"solver_source": f"bl_trusted_{st_tag}_{Md_try}x24"}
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
                        return
                if len(pol_bad) < len(best_bad):
                    best_u8 = pol_u8
                    best_bad, best_act = decision_bad_and_active(P_best, best_u8)
                    stall = 0
                    print(f"  [{pool} {st_tag}] em={em} u8_polish reduced bad -> {len(best_bad)} ({time.time()-t0:.1f}s)", flush=True)

            if stall >= 5:
                break

            k2r_best = build_knot_index(P_best)
            bad_ranks = record_bad_and_knot_neighbors(P_best, best_traj, best_bad, trusted, forced_untrusted, k2r_best, forbid_tw)

            meta_c = dict(meta)
            meta_c["start"] = best_traj[0][2]
            meta_c["last"] = best_traj[-1][2]
            meta_c["end_cands"] = [best_traj[-1][2], best_traj[-1][2]]

            b_sm = 240 if stall == 0 else 380
            b_lg = 300 if stall == 0 else 460
            if stall > 0 and (stall % 2 == 1):
                # Wide-beam (950) local surgical re-bridge (pad_d in 9, 6, 12) punches through long-gap beam bottlenecks!
                pad_d = (9, 6, 12, 4)[(stall // 2 + em) % 4]
                A_kg_u8 = np.transpose(best_u8.astype(np.float64), (2, 0, 1)).reshape(K, Md_try * 24)
                err_g_idx = [int(ix) + 1 for ix in best_bad[:40]]
                cand_g = surgical_barrier_rebridge(
                    best_traj, err_g_idx, A_kg_u8, Md_try, 24, S, meta_c, ws, w2k, gd, trusted, dats, zones, pad_d=pad_d
                )
                n_sk, n_rep, n_fb = -1, len(err_g_idx), pad_d
            else:
                cand_g, n_sk, n_rep, n_fb = rebridge_tabu_with_tail(
                    best_traj, S, meta_c, ws, gd, trusted, dats[zones[0]],
                    make_table_cums_fn(best_u8, ws, gd), bad_ranks, forbid_tw, b_sm, b_lg,
                )
            b1, g1, vm1, _, bd1, _ = eval_traj_metrics(cand_g, S, meta_c, gd, {"v5": trusted}, dats, zones)
            if b1 or g1 or vm1["v5"] != 0 or bd1 or cand_g == best_traj:
                stall += 1
                continue

            P_cand = FastRollProblem(Md_try, 24, K, ws, gd, cand_g, S)
            is_tr_cand = np.array([(r in trusted) or (r in forced_untrusted) for _, _, r in cand_g[1:]], dtype=bool)
            cand_u8 = run_byte_lines_trusted(P_cand, best_u8, is_tr_cand, sweeps=75, seed=1700 + em * 29)
            cand_bad, cand_act = decision_bad_and_active(P_cand, cand_u8)

            if len(cand_bad) >= len(best_bad) or em == 0:
                alt_seed = Ai if (i_fn.exists() and stall % 2 == 1) else Ah0
                alt_u8 = run_byte_lines_trusted(P_cand, alt_seed, is_tr_cand, sweeps=75, seed=2700 + em * 13)
                alt_bad, alt_act = decision_bad_and_active(P_cand, alt_u8)
                if len(alt_bad) < len(cand_bad):
                    cand_u8, cand_bad, cand_act = alt_u8, alt_bad, alt_act

            tr_bad_c = int(np.array([r in trusted for _, _, r in cand_g[1:]], dtype=bool)[cand_bad].sum())
            print(
                f"  [{pool} {st_tag}] em={em+1} (sk={n_sk} rep={n_rep} fb={n_fb} forced={len(forced_untrusted)}) cand_u8_bad={len(cand_bad)} (tr={tr_bad_c}, best={len(best_bad)}, {time.time()-t0:.1f}s)",
                flush=True,
            )

            if len(cand_bad) < len(best_bad):
                best_traj, best_u8, best_bad, best_act = cand_g, cand_u8, cand_bad, cand_act
                stall = 0
            elif len(cand_bad) == len(best_bad):
                best_traj, best_u8, best_bad, best_act = cand_g, cand_u8, cand_bad, cand_act
                stall += 1
            else:
                # Only record rejected cand_g's untrusted errors into forbid_tw so next pass avoids them without double-marking best_traj!
                for ix_rej in cand_bad:
                    tr_j, wr_j, rr_j = cand_g[int(ix_rej) + 1]
                    if rr_j not in trusted:
                        forbid_tw[rr_j].add((tr_j, wr_j))
                stall += 1

    print(f"[OPEN-BL {pool}] best_u8_bad={len(best_bad)} after {time.time()-t0:.1f}s", flush=True)


def main():
    base = Path(sys.argv[1])
    for p in [x.strip() for x in sys.argv[2].split(",") if x.strip() and x.strip() != "1061"]:
        solve_pool_bl_em(base, p)


if __name__ == "__main__":
    main()
