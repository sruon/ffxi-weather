"""
Fast surgical incremental re-locker for updating uint8 tables on newly captured rolls.
"""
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

HERE = Path(__file__).resolve().parent
R6 = HERE
R5 = HERE
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(R6))
sys.path.insert(0, str(R5))

from cpsat_packer import FastRollProblem, full_verify_Aint
from complete_2d_solver import load_dats
from regional_b1_solver import eval_traj_metrics
from anchored_b1_solver import load_v5_with_sources
from gap_bridge_solver import EXTRA_PG, bridge_all_gaps_fast
from outlier_refiner import surgical_barrier_rebridge
from gap_polisher import find_err_indices_in_grows
from turbo_closer import CROSS_ERA_POLICY, build_knot_index
from b1_engine import EXTRA_DUR, generate_region_schedule_t0

from cross_era_solver import (
    cpsat_repair_soft,
    load_release_table,
    save_verified_uint8,
    score_on_present_v5,
    upsample_day_grid,
)
from lp_uint8_solver import decision_bad_and_active, exact_box_cpsat_step, remove_ties_u8
from surgical_ratchet import (
    bounded_barrier_rebridge,
    fit_b1_warm_box255,
    run_byte_lines_trusted,
    surgical_interval_pass,
    try_close_u8_deep,
)
from smooth_em_solver import (
    fit_b1_balanced_u8,
    quantize_Akg_to_u8,
    rebridge_around_errors_wide,
)


def relock_one_pool(base: Path, pool: str) -> bool:
    if pool == "1061":
        return False
    t0 = time.time()
    out_dir = base / "witnesses/staged"
    out_dir.mkdir(parents=True, exist_ok=True)

    S = np.load(base / "stream/mt19937_4357.npy", mmap_mode="r")
    gv5 = json.loads((base / "meta/gates.json").read_bytes()) | {"1022": {"8": [0, 1, 2, 8], "12": [2]}}
    pg = json.loads((base / "meta/pool_groups.json").read_bytes()) | EXTRA_PG
    dats = load_dats(base)
    extra_anchors = {
        int(k): (int(v[0]), int(v[1]))
        for k, v in json.loads((base / "meta/extra_checks.json").read_bytes()).get(pool, {}).items()
    }

    cand_npz = out_dir / f"standalone_b1_{pool}.npz"
    cand_js = out_dir / f"standalone_b1_{pool}.json"
    A0_rel, ws_rel, sol0_rel = load_release_table(base, pool)
    if cand_npz.exists() and cand_js.exists():
        z = np.load(cand_npz)
        A_cur = z["A_int"].astype(np.int64)
        ws = [int(x) for x in z["weathers"].tolist()]
        sol_cur = json.loads(cand_js.read_bytes())
    else:
        A_cur, ws, sol_cur = A0_rel.copy(), ws_rel, dict(sol0_rel)
        if A_cur.shape[1] > 24:
            print(f"[SKIP-RELOCK {pool}] no Mh<=24 table banked yet ({A_cur.shape})", flush=True)
            return False

    Md_cur, Mh_cur, K = A_cur.shape
    assert Mh_cur in (1, 24), f"{pool}: unexpected Mh={Mh_cur}"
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
            "start": int(sol_cur["boot_roll"]),
            "last": int(sol_cur["last_r"]),
            "end_cands": [int(sol_cur["last_r"]), int(sol_cur["last_r"])],
        }

    rolls_rel = os.environ.get("ROLLS_DIR", "rolls/current")
    rf_p = base / f"{rolls_rel}/{pool}.txt"
    if not rf_p.exists():
        rf_p = base / f"rolls/boat/{pool}.txt"
    v6_full = load_v5_with_sources(rf_p)
    v6_rows = [(t, w, r) for t, _, w, r, _, _ in v6_full if t < 3110400]
    trusted = {r: (t, w) for t, w, r in v6_rows} | extra_anchors
    boot_r, boot_w, last_r = int(sol_cur["boot_roll"]), int(sol_cur["boot_weather"]), int(sol_cur["last_r"])

    # 1. Check if already exact on rolls_source_v6!
    if full_verify_Aint(A_cur, ws, dur, gd, boot_r, boot_w, last_r, v6_rows, dats, zones, S):
        g_map = {r: (t, w) for t, w, r in generate_region_schedule_t0(A_cur.tolist(), ws, dur, gd, boot_r, boot_w)}
        if all(g_map.get(rk) == tw for rk, tw in extra_anchors.items()):
            print(f"[ALREADY EXACT {pool}] {Md_cur}x{Mh_cur} ({Md_cur*Mh_cur*K}B)", flush=True)
            return True

    pol = CROSS_ERA_POLICY.get(pool)
    p_pool = pol[0] if pol else None
    pol_mode = pol[1] if pol else None
    A_pres = load_release_table(base, p_pool)[0] if p_pool else None
    pres_miss_before, pres_tot_pairs = score_on_present_v5(base, p_pool, A0_rel, ws, gv5, S) if p_pool else (None, None)

    def maybe_save_v6(sol_u8: np.ndarray, traj_ref: list[tuple[int, int, int]], md_s: int, tag: str) -> bool:
        b_r, b_w, l_r = traj_ref[0][2], traj_ref[0][1], traj_ref[-1][2]
        if not full_verify_Aint(sol_u8, ws, dur, gd, b_r, b_w, l_r, v6_rows, dats, zones, S):
            return False
        g_chk = {r: (t, w) for t, w, r in generate_region_schedule_t0(sol_u8.tolist(), ws, dur, gd, b_r, b_w)}
        extra_ok = sum(1 for r_c, tw_c in extra_anchors.items() if g_chk.get(r_c) == tw_c)
        if extra_ok != len(extra_anchors):
            return False
        extra_m: dict[str, Any] = {"solver_source": f"v6_relock_{tag}_{md_s}x{Mh_cur}", "rolls_source": "v6"}
        if A_pres is not None and pres_tot_pairs:
            p_miss_after, _ = score_on_present_v5(base, p_pool, sol_u8, ws, gv5, S)
            extra_m.update({
                "cross_era_present_pool": p_pool,
                "cross_era_policy": pol_mode,
                "present_v5_misses_before": pres_miss_before,
                "present_v5_misses_after": p_miss_after,
                "present_v5_total_pairs": pres_tot_pairs,
            })
        save_verified_uint8(out_dir, pool, sol_u8, ws, sol0_rel, b_r, b_w, l_r, extra_m)
        print(
            f"[RELOCKED {pool}!] {md_s}x{Mh_cur} ({md_s*Mh_cur*K}B, max={int(sol_u8.max())}, v6={len(v6_rows)}, EXTRA={extra_ok}/{len(extra_anchors)}, {time.time()-t0:.1f}s)!",
            flush=True,
        )
        return True

    # Try current Md_cur first (e.g. 24x24 or 36x24), then fallback to 36x24 if needed
    md_candidates = [Md_cur] + ([36] if (Mh_cur == 24 and Md_cur < 36) else [])
    cur_traj = generate_region_schedule_t0(A_cur.tolist(), ws, dur, gd, boot_r, boot_w)

    for Md_try in md_candidates:
        A_init = upsample_day_grid(A_cur, Md_try, Mh_cur) if Md_try != Md_cur else A_cur.copy()
        anc_u8 = upsample_day_grid(A_pres, Md_try, Mh_cur) if A_pres is not None else A_init
        A_kg_init = np.transpose(np.maximum(A_init.astype(np.float64), 0.05), (2, 0, 1)).reshape(K, Md_try * Mh_cur)

        m0 = dict(meta, start=cur_traj[0][2], last=cur_traj[-1][2], end_cands=[cur_traj[-1][2], cur_traj[-1][2]])
        b0, g0, vm0, bad_tr0, bd0, _ = eval_traj_metrics(cur_traj, S, m0, gd, {"v5": trusted}, dats, zones)
        r0_b = cur_traj[0][2]
        err_idx = sorted(
            set(b0)
            | set(g0)
            | {r - r0_b for r in bad_tr0 if 0 <= r - r0_b < len(cur_traj)}
            | {len(cur_traj) - 1 for r in bad_tr0 if r >= r0_b + len(cur_traj)}
        )
        print(f"[V6-START {pool} {Md_try}x{Mh_cur}] v6_mismatch_ranks={len(bad_tr0)} err_idx={len(err_idx)}", flush=True)

        g_v6 = None
        # Fast path: if every mismatched trusted row has the exact same start minute (same-duration pick-only),
        # test direct weather substitution on cur_traj before rebridging!
        if bad_tr0 and all(0 <= (r - r0_b) < len(cur_traj) and cur_traj[r - r0_b][0] == trusted[r][0] for r in bad_tr0):
            cand_dir = [
                (trusted[r][0], trusted[r][1], r) if (r in trusted and trusted[r] != (t, w)) else (t, w, r)
                for t, w, r in cur_traj
            ]
            mdir = dict(meta, start=cand_dir[0][2], last=cand_dir[-1][2], end_cands=[cand_dir[-1][2], cand_dir[-1][2]])
            bd0_c, gd0_c, vmd0_c, _, bdd0_c, _ = eval_traj_metrics(cand_dir, S, mdir, gd, {"v5": trusted}, dats, zones)
            if not (bd0_c or gd0_c or vmd0_c["v5"] != 0 or bdd0_c):
                g_v6 = cand_dir
                print(f"  [{pool}] direct same-duration pick substitution clean ({time.time()-t0:.1f}s)", flush=True)

        if g_v6 is None:
            for pad_try in (2, 4, 7, 12, 28, 60):
                cand_g = rebridge_around_errors_wide(
                    cur_traj, err_idx, A_kg_init, Md_try, Mh_cur, S, m0, ws, w2k, gd, trusted, dats, zones,
                    pad_days=pad_try, beam_cap=(1450 if pad_try >= 28 else 1200),
                )
                mc = dict(meta, start=cand_g[0][2], last=cand_g[-1][2], end_cands=[cand_g[-1][2], cand_g[-1][2]])
                bc, gc, vmc, _, bdc, _ = eval_traj_metrics(cand_g, S, mc, gd, {"v5": trusted}, dats, zones)
                if not (bc or gc or vmc["v5"] != 0 or bdc):
                    g_v6 = cand_g
                    print(f"  [{pool}] local v6 rebridge clean at pad={pad_try} ({time.time()-t0:.1f}s)", flush=True)
                    break
        if g_v6 is None:
            cand_g = bridge_all_gaps_fast(pool, cur_traj, S, meta, gd, trusted, dats, zones, is_1d_day=(Mh_cur == 1))
            mc = dict(meta, start=cand_g[0][2], last=cand_g[-1][2], end_cands=[cand_g[-1][2], cand_g[-1][2]])
            bc, gc, vmc, _, bdc, _ = eval_traj_metrics(cand_g, S, mc, gd, {"v5": trusted}, dats, zones)
            if not (bc or gc or vmc["v5"] != 0 or bdc):
                g_v6 = cand_g
                # Surgical splice: preserve unaffected cross-midnight segments from cur_traj where A_cur already has u8_bad=0!
                if len(cand_g) == len(cur_traj) and err_idx and cur_traj[0] == cand_g[0] and cur_traj[-1] == cand_g[-1]:
                    err_set = set(err_idx)
                    xm_anchors = [0]
                    for ix_a in range(1, len(cur_traj) - 1):
                        if cur_traj[ix_a] == cand_g[ix_a]:
                            ta, wa, ra = cur_traj[ix_a]
                            ea = ta + dur[wa][0] + (int(S[3 * ra + 1]) % dur[wa][1])
                            if (ta // 1440) < (ea // 1440):
                                xm_anchors.append(ix_a)
                    xm_anchors.append(len(cur_traj) - 1)
                    spliced = []
                    n_sp_seg = 0
                    for aL, aR in zip(xm_anchors, xm_anchors[1:]):
                        if any((e_i >= aL - 1 and e_i <= aR + 1) for e_i in err_set):
                            spliced.extend(cand_g[aL:aR])
                            n_sp_seg += 1
                        else:
                            spliced.extend(cur_traj[aL:aR])
                    spliced.append(cand_g[-1])
                    bs_p, gs_p, vms_p, _, bds_p, _ = eval_traj_metrics(spliced, S, mc, gd, {"v5": trusted}, dats, zones)
                    if not (bs_p or gs_p or vms_p["v5"] != 0 or bds_p):
                        g_v6 = spliced
                        print(f"  [{pool}] surgical KDE splice clean ({n_sp_seg}/{len(xm_anchors)-1} segs, {time.time()-t0:.1f}s)", flush=True)
                    else:
                        print(f"  [{pool}] full KDE v6 bridge clean ({time.time()-t0:.1f}s)", flush=True)
                else:
                    print(f"  [{pool}] full KDE v6 bridge clean ({time.time()-t0:.1f}s)", flush=True)
            else:
                continue

        P0 = FastRollProblem(Md_try, Mh_cur, K, ws, gd, g_v6, S)
        is_tr0 = np.array([r in trusted for _, _, r in g_v6[1:]], dtype=bool)
        best_u8 = run_byte_lines_trusted(P0, A_init, is_tr0, sweeps=95, seed=9101)
        best_bad, best_act = decision_bad_and_active(P0, best_u8)
        best_traj = list(g_v6)
        print(f"  [{pool}] initial v6 u8_bad={len(best_bad)} ({time.time()-t0:.1f}s)", flush=True)

        def try_close_or_global(
            P_in: FastRollProblem,
            u8_in: np.ndarray,
            act_in: np.ndarray,
            is_tr_in: np.ndarray,
            b_r_in: int,
            b_w_in: int,
            l_r_in: int,
            deep_flag: bool,
        ) -> tuple[np.ndarray | None, np.ndarray, np.ndarray]:
            sol_loc, pol_u, pol_b = try_close_u8_deep(
                P_in, u8_in, act_in, is_tr_in, anc_u8, ws, dur, gd,
                b_r_in, b_w_in, l_r_in, v6_rows, dats, zones, S, deep=deep_flag,
            )
            if sol_loc is not None:
                return sol_loc, pol_u, pol_b
            if len(pol_b) <= 8:
                cp_u, _ = cpsat_repair_soft(
                    P_in, pol_u, cap=255, radius=255, rounds=26, sec_per_step=6.0, l1_anchor_3d=pol_u
                )
                cp_u = remove_ties_u8(P_in, cp_u)
                cp_b, cp_a = decision_bad_and_active(P_in, cp_u)
                if len(cp_b) == 0 and full_verify_Aint(cp_u, ws, dur, gd, b_r_in, b_w_in, l_r_in, v6_rows, dats, zones, S):
                    return cp_u, cp_u, cp_b
                if len(cp_b) < len(pol_b):
                    sol_c, cp_u2, cp_b2 = try_close_u8_deep(
                        P_in, cp_u, cp_a, is_tr_in, anc_u8, ws, dur, gd,
                        b_r_in, b_w_in, l_r_in, v6_rows, dats, zones, S, deep=True,
                    )
                    if sol_c is not None:
                        return sol_c, cp_u2, cp_b2
                    pol_u, pol_b = cp_u2, cp_b2
            return None, pol_u, pol_b

        # Cross-year free-roll rebridge: when newly-captured annual-day knots conflict ONLY with
        # unrecorded free rolls in other years of the 6-year cycle, rebridge those gaps with best_u8!
        for pad_w in (18, 28):
            if not (1 <= len(best_bad) <= 48 and int(is_tr0[best_bad].sum()) == 0):
                break
            A_kg_seed = np.transpose(np.maximum(best_u8.astype(np.float64), 0.05), (2, 0, 1)).reshape(K, Md_try * Mh_cur)
            mw18 = dict(meta, start=best_traj[0][2], last=best_traj[-1][2], end_cands=[best_traj[-1][2], best_traj[-1][2]])
            cg_w18 = rebridge_around_errors_wide(
                best_traj, [int(i) + 1 for i in best_bad], A_kg_seed, Md_try, Mh_cur, S, mw18,
                ws, w2k, gd, trusted, dats, zones, pad_days=pad_w, beam_cap=1250,
            )
            bw18, gw18, vmw18, _, bdw18, _ = eval_traj_metrics(cg_w18, S, mw18, gd, {"v5": trusted}, dats, zones)
            if bw18 or gw18 or vmw18["v5"] != 0 or bdw18:
                continue
            Pw18 = FastRollProblem(Md_try, Mh_cur, K, ws, gd, cg_w18, S)
            is_tr_w18 = np.array([r in trusted for _, _, r in cg_w18[1:]], dtype=bool)
            u8_w18 = run_byte_lines_trusted(Pw18, best_u8.copy(), is_tr_w18, sweeps=110, seed=9200 + pad_w)
            bad_w18, act_w18 = decision_bad_and_active(Pw18, u8_w18)
            if len(bad_w18) < len(best_bad):
                print(f"  [{pool}] cross-year wide({pad_w}) rebridge -> u8_bad={len(bad_w18)} ({time.time()-t0:.1f}s)", flush=True)
                P0, is_tr0, best_traj, best_u8, best_bad, best_act = Pw18, is_tr_w18, list(cg_w18), u8_w18, bad_w18, act_w18

        if len(best_bad) <= 28:
            sol_0, best_u8, best_bad = try_close_or_global(
                P0, best_u8, best_act, is_tr0,
                best_traj[0][2], best_traj[0][1], best_traj[-1][2],
                deep_flag=(len(best_bad) <= 14),
            )
            if sol_0 is not None and maybe_save_v6(sol_0, best_traj, Md_try, "direct"):
                return True
            _, best_act = decision_bad_and_active(P0, best_u8)

        # If > 12 misses (e.g. full KDE bridge fallback), run quick warm-started smooth_em steps
        if len(best_bad) > 12:
            from cpsat_fast_closer import fit_b1_balanced_u8_warm
            s_g = list(best_traj)
            tr_set = set(trusted.keys())
            prev_A_kg = A_kg_init
            for s_em in range(6):
                A_kg_s, _ = fit_b1_balanced_u8_warm(s_g, Md_try, Mh_cur, ws, w2k, gd, S, tr_set, prev_A_kg)
                prev_A_kg = A_kg_s
                f_errs = find_err_indices_in_grows(s_g, A_kg_s, Md_try, Mh_cur, K, ws, w2k, gd, S)
                P_s = FastRollProblem(Md_try, Mh_cur, K, ws, gd, s_g, S)
                is_tr_s = np.array([r in trusted for _, _, r in s_g[1:]], dtype=bool)
                u8_q, bd_q, act_q = quantize_Akg_to_u8(P_s, A_kg_s, Md_try, Mh_cur, K, is_tr_s)
                print(f"  [{pool}] v6_smooth_em={s_em} f_err={len(f_errs)} u8_bad={len(bd_q)} ({time.time()-t0:.1f}s)", flush=True)
                if len(bd_q) < len(best_bad):
                    best_traj, best_u8, best_bad, best_act = list(s_g), u8_q, bd_q, act_q
                if len(bd_q) <= 16:
                    sol_q, u8_q2, bd_q2 = try_close_u8_deep(
                        P_s, u8_q, act_q, is_tr_s, anc_u8, ws, dur, gd,
                        s_g[0][2], s_g[0][1], s_g[-1][2], v6_rows, dats, zones, S, deep=(len(bd_q) <= 12),
                    )
                    if sol_q is not None and maybe_save_v6(sol_q, s_g, Md_try, "smooth"):
                        return True
                    if len(bd_q2) < len(best_bad):
                        best_traj, best_u8, best_bad = list(s_g), u8_q2, bd_q2
                        _, best_act = decision_bad_and_active(P_s, best_u8)
                if len(best_bad) <= 8 or not f_errs:
                    break
                ms = dict(meta, start=s_g[0][2], last=s_g[-1][2], end_cands=[s_g[-1][2], s_g[-1][2]])
                nxt_g = rebridge_around_errors_wide(
                    s_g, f_errs, A_kg_s, Md_try, Mh_cur, S, ms, ws, w2k, gd, trusted, dats, zones, pad_days=3, beam_cap=1100
                )
                bs, gs, vms, _, bds, _ = eval_traj_metrics(nxt_g, S, ms, gd, {"v5": trusted}, dats, zones)
                if bs or gs or vms["v5"] != 0 or bds or nxt_g == s_g:
                    break
                s_g = nxt_g

        # Surgical endgame ratchet (warm_lbfgs + SideA + SideB + surgical_barrier_rebridge + pivot-escape)
        forbid_tw: dict[int, set[tuple[int, int]]] = defaultdict(set)
        forbid_w: dict[int, set[int]] = defaultdict(set)
        accum_hard_fw: dict[int, set[int]] = defaultdict(set)
        side_a_pivots: set[tuple[int, int]] = set()
        for em in range(4):
            P_best = FastRollProblem(Md_try, Mh_cur, K, ws, gd, best_traj, S)
            is_tr_best = np.array([r in trusted for _, _, r in best_traj[1:]], dtype=bool)
            b_r, b_w, l_r = best_traj[0][2], best_traj[0][1], best_traj[-1][2]
            meta_c = dict(meta, start=b_r, last=l_r, end_cands=[l_r, l_r])

            if len(best_bad) <= 24:
                sol_u8, pol_u8, pol_bad = try_close_u8_deep(
                    P_best, best_u8, best_act, is_tr_best, anc_u8, ws, dur, gd,
                    b_r, b_w, l_r, v6_rows, dats, zones, S, deep=(len(best_bad) <= 14),
                )
                if sol_u8 is not None and maybe_save_v6(sol_u8, best_traj, Md_try, "ratchet"):
                    return True
                if len(pol_bad) < len(best_bad):
                    best_u8 = pol_u8
                    best_bad, best_act = decision_bad_and_active(P_best, best_u8)

            if len(best_bad) <= 16:
                A_kg_w, f_err_w = fit_b1_warm_box255(best_traj, Md_try, Mh_cur, ws, w2k, gd, S, set(trusted.keys()), best_u8)
                a_w_u8 = np.clip(np.rint(64.0 * np.transpose(A_kg_w.reshape(K, Md_try, Mh_cur), (1, 2, 0))), 0, 255).astype(np.int64)
                u8_w = run_byte_lines_trusted(P_best, a_w_u8, is_tr_best, sweeps=90, seed=7700 + em)
                bad_w, act_w = decision_bad_and_active(P_best, u8_w)
                if len(bad_w) <= 18 and (f_err_w <= 6 or len(bad_w) <= len(best_bad)):
                    A_f2 = np.transpose(A_kg_w.reshape(K, Md_try, Mh_cur), (1, 2, 0)).reshape(-1, K)
                    raw_f = (
                        A_f2[P_best.node[:, 0]] * P_best.co[:, 0:1]
                        + A_f2[P_best.node[:, 1]] * P_best.co[:, 1:2]
                        + A_f2[P_best.node[:, 2]] * P_best.co[:, 2:3]
                        + A_f2[P_best.node[:, 3]] * P_best.co[:, 3:4]
                    )
                    d_mask_w = (128.0 * raw_f) >= (5.0 * raw_f.sum(axis=1, keepdims=True))
                    sol_w, u8_w2, bad_w2 = try_close_u8_deep(
                        P_best, u8_w, d_mask_w, is_tr_best, anc_u8, ws, dur, gd,
                        b_r, b_w, l_r, v6_rows, dats, zones, S, deep=(len(bad_w) <= 12),
                    )
                    if sol_w is not None and maybe_save_v6(sol_w, best_traj, Md_try, "warm_lbfgs"):
                        return True
                    if len(bad_w2) < len(bad_w):
                        u8_w, bad_w = u8_w2, bad_w2
                        _, act_w = decision_bad_and_active(P_best, u8_w)
                if len(bad_w) < len(best_bad):
                    best_u8, best_bad, best_act = u8_w, bad_w, act_w

            A_kg_cur = np.transpose(np.maximum(best_u8.astype(np.float64), 0.05), (2, 0, 1)).reshape(K, Md_try * Mh_cur)
            err_g_idx = [int(i) + 1 for i in best_bad]
            progressed = False
            for pad_sb in (3, 6, 12):
                cand_sb = surgical_barrier_rebridge(
                    best_traj, err_g_idx, A_kg_cur, Md_try, Mh_cur, S, meta_c, ws, w2k, gd, trusted, dats, zones, pad_d=pad_sb
                )
                if cand_sb == best_traj:
                    continue
                msb = dict(meta, start=cand_sb[0][2], last=cand_sb[-1][2], end_cands=[cand_sb[-1][2], cand_sb[-1][2]])
                bsb, gsb, vmsb, _, bdsb, _ = eval_traj_metrics(cand_sb, S, msb, gd, {"v5": trusted}, dats, zones)
                if bsb or gsb or vmsb["v5"] != 0 or bdsb:
                    continue
                P_sb = FastRollProblem(Md_try, Mh_cur, K, ws, gd, cand_sb, S)
                is_tr_sb = np.array([r in trusted for _, _, r in cand_sb[1:]], dtype=bool)
                u8_sb = run_byte_lines_trusted(P_sb, best_u8, is_tr_sb, sweeps=90, seed=9300 + em * 10 + pad_sb)
                bad_sb, act_sb = decision_bad_and_active(P_sb, u8_sb)
                if len(bad_sb) < len(best_bad):
                    print(f"  [{pool}] em={em} surg_rebridge(pad={pad_sb}) -> {len(bad_sb)} ({time.time()-t0:.1f}s)", flush=True)
                    best_traj, best_u8, best_bad, best_act = cand_sb, u8_sb, bad_sb, act_sb
                    progressed = True
                    break
            if progressed:
                continue

            # SideA multi/single rank-weather ban + sideways pivot recorder
            saved_sideways = None
            for ix_raw in list(best_bad):
                ix = int(ix_raw)
                _, wb, rb = best_traj[ix + 1]
                _, wp, rp = best_traj[ix]
                hard_fw = None
                piv_key = None
                targ_i = ix + 1
                if rb not in trusted:
                    hard_fw = defaultdict(set, {rk: set(vs) for rk, vs in accum_hard_fw.items()})
                    hard_fw[rb].add(wb)
                    piv_key = (rb, wb)
                elif rp not in trusted:
                    hard_fw = defaultdict(set, {rk: set(vs) for rk, vs in accum_hard_fw.items()})
                    hard_fw[rp].add(wp)
                    piv_key = (rp, wp)
                    targ_i = ix
                if hard_fw is not None:
                    for pad_a in (4, 8, 14, 22):
                        cand_a, n_sp_a, _ = surgical_interval_pass(
                            best_traj, [targ_i], best_u8, S, meta_c, ws, w2k, dur, gd,
                            trusted, distinct_dats, forbid_tw, None, pad_d=pad_a,
                            max_delta_per_interval=16, require_changed=True, beam_cap=950,
                            forbid_w=forbid_w, hard_forbid_w=hard_fw,
                        )
                        if n_sp_a == 0:
                            continue
                        ma = dict(meta, start=cand_a[0][2], last=cand_a[-1][2], end_cands=[cand_a[-1][2], cand_a[-1][2]])
                        ba, ga, vma, _, bda, _ = eval_traj_metrics(cand_a, S, ma, gd, {"v5": trusted}, dats, zones)
                        if ba or ga or vma["v5"] != 0 or bda:
                            continue
                        P_a = FastRollProblem(Md_try, Mh_cur, K, ws, gd, cand_a, S)
                        is_tr_a = np.array([r in trusted for _, _, r in cand_a[1:]], dtype=bool)
                        u8_a = run_byte_lines_trusted(P_a, best_u8, is_tr_a, sweeps=90, seed=9500 + pad_a)
                        bad_a, act_a = decision_bad_and_active(P_a, u8_a)
                        if len(bad_a) < len(best_bad) or len(bad_a) <= 2:
                            sol_a, u8_a, bad_a = try_close_u8_deep(
                                P_a, u8_a, act_a, is_tr_a, anc_u8, ws, dur, gd,
                                cand_a[0][2], cand_a[0][1], cand_a[-1][2], v6_rows, dats, zones, S,
                                deep=(len(bad_a) > 0),
                            )
                            if sol_a is not None and maybe_save_v6(sol_a, cand_a, Md_try, "sideA"):
                                return True
                            _, act_a = decision_bad_and_active(P_a, u8_a)
                        if len(bad_a) < len(best_bad):
                            print(f"  [{pool}] em={em} SideA r={piv_key[0]} w={piv_key[1]} -> {len(bad_a)} ({time.time()-t0:.1f}s)", flush=True)
                            forbid_w[piv_key[0]].add(piv_key[1])
                            accum_hard_fw[piv_key[0]].add(piv_key[1])
                            best_traj, best_u8, best_bad, best_act = cand_a, u8_a, bad_a, act_a
                            progressed = True
                            break
                        if piv_key is not None and piv_key not in side_a_pivots and len(bad_a) <= len(best_bad) + 1:
                            if saved_sideways is None or len(bad_a) < len(saved_sideways[4]):
                                saved_sideways = (piv_key, pad_a, cand_a, u8_a, bad_a, act_a)
                if progressed:
                    break
            if progressed:
                continue

            # SideB Multi-Pin + Exact-Box Single-Pin Cell-Flip
            is_tr_mp = is_tr_best.copy()
            for ix_mp in best_bad:
                is_tr_mp[int(ix_mp)] = True
            u8_mp = run_byte_lines_trusted(P_best, best_u8, is_tr_mp, sweeps=110, seed=9700 + em)
            mp_bad, _ = decision_bad_and_active(P_best, u8_mp)
            if len(best_bad) == 1 and int(best_bad[0]) in set(int(x) for x in mp_bad):
                ix0 = int(best_bad[0])
                k2r_tmp = build_knot_index(P_best)
                knots_ix = P_best.node[ix0][P_best.co[ix0] > 0]
                nb_rows = sorted({int(nb_i) for kn in knots_ix for nb_i in k2r_tmp[int(kn)] if not is_tr_best[int(nb_i)]})
                if nb_rows:
                    relax_arr = np.unique(np.r_[best_bad, np.array(nb_rows[:14], dtype=np.int64)])
                    got_force = exact_box_cpsat_step(P_best, best_u8, relax_arr, ix0, k2r_tmp, 96, 2, 2.5)
                    if got_force is not None:
                        u8_mp, mp_bad, _ = got_force
            if (
                len(set(int(x) for x in best_bad) - set(int(x) for x in mp_bad)) >= 1
                and int(is_tr_best[mp_bad].sum()) == 0
                and 0 < len(mp_bad) <= len(best_bad) + 10
            ):
                mp_err_idx = [int(j) + 1 for j in mp_bad]
                A_kg_mp = np.transpose(np.maximum(u8_mp.astype(np.float64), 0.05), (2, 0, 1)).reshape(K, Md_try * Mh_cur)
                for pad_mp in (4, 8, 15, 22):
                    cand_mp = surgical_barrier_rebridge(
                        best_traj, mp_err_idx, A_kg_mp, Md_try, Mh_cur, S, meta_c, ws, w2k, gd, trusted, dats, zones, pad_d=pad_mp
                    )
                    if cand_mp == best_traj:
                        continue
                    mmp = dict(meta, start=cand_mp[0][2], last=cand_mp[-1][2], end_cands=[cand_mp[-1][2], cand_mp[-1][2]])
                    bmp, gmp, vmmp, _, bdmp, _ = eval_traj_metrics(cand_mp, S, mmp, gd, {"v5": trusted}, dats, zones)
                    if bmp or gmp or vmmp["v5"] != 0 or bdmp:
                        continue
                    P_mp = FastRollProblem(Md_try, Mh_cur, K, ws, gd, cand_mp, S)
                    is_tr_mp2 = np.array([r in trusted for _, _, r in cand_mp[1:]], dtype=bool)
                    u8_mp0 = run_byte_lines_trusted(P_mp, u8_mp, is_tr_mp2, sweeps=90, seed=9800 + pad_mp)
                    bad_mp0, act_mp0 = decision_bad_and_active(P_mp, u8_mp0)
                    if len(bad_mp0) <= len(best_bad) + 1:
                        sol_mp, u8_mpf, bad_mpf = try_close_u8_deep(
                            P_mp, u8_mp0, act_mp0, is_tr_mp2, anc_u8, ws, dur, gd,
                            cand_mp[0][2], cand_mp[0][1], cand_mp[-1][2], v6_rows, dats, zones, S,
                            deep=True,
                        )
                        if sol_mp is not None and maybe_save_v6(sol_mp, cand_mp, Md_try, "sideB"):
                            return True
                        _, act_mp0 = decision_bad_and_active(P_mp, u8_mpf)
                        u8_mp0, bad_mp0 = u8_mpf, bad_mpf
                    if len(bad_mp0) < len(best_bad):
                        print(f"  [{pool}] em={em} SideB multi-pin(pad={pad_mp}) -> {len(bad_mp0)} ({time.time()-t0:.1f}s)", flush=True)
                        best_traj, best_u8, best_bad, best_act = cand_mp, u8_mp0, bad_mp0, act_mp0
                        progressed = True
                        break
            if progressed:
                continue

            if saved_sideways is not None:
                piv_sw, pad_sw, cand_sw, u8_sw, bad_sw, act_sw = saved_sideways
                side_a_pivots.add(piv_sw)
                forbid_w[piv_sw[0]].add(piv_sw[1])
                accum_hard_fw[piv_sw[0]].add(piv_sw[1])
                print(f"  [{pool}] em={em} SideA pivot-escape r={piv_sw[0]} w={piv_sw[1]} -> {len(bad_sw)} ({time.time()-t0:.1f}s)", flush=True)
                best_traj, best_u8, best_bad, best_act = cand_sw, u8_sw, bad_sw, act_sw
                continue
            break

        # Unspliced full-cycle EM fallback when spliced cross-midnight segments trap an annual-day knot across years
        s_gu = bridge_all_gaps_fast(pool, cur_traj, S, meta, gd, trusted, dats, zones, is_1d_day=(Mh_cur == 1))
        mu0 = dict(meta, start=s_gu[0][2], last=s_gu[-1][2], end_cands=[s_gu[-1][2], s_gu[-1][2]])
        bu0, gu0, vmu0, _, bdu0, _ = eval_traj_metrics(s_gu, S, mu0, gd, {"v5": trusted}, dats, zones)
        if not (bu0 or gu0 or vmu0["v5"] != 0 or bdu0):
            from cpsat_fast_closer import fit_b1_balanced_u8_warm
            tr_set_u = set(trusted.keys())
            prev_Au = None
            u8_prev_u = best_u8
            for u_em in range(5):
                A_kg_u, _ = (
                    fit_b1_balanced_u8(s_gu, Md_try, Mh_cur, ws, w2k, gd, S, trusted_ranks=tr_set_u)
                    if u_em == 0
                    else fit_b1_balanced_u8_warm(s_gu, Md_try, Mh_cur, ws, w2k, gd, S, tr_set_u, prev_Au)
                )
                prev_Au = A_kg_u
                f_errs_u = find_err_indices_in_grows(s_gu, A_kg_u, Md_try, Mh_cur, K, ws, w2k, gd, S)
                P_u = FastRollProblem(Md_try, Mh_cur, K, ws, gd, s_gu, S)
                is_tr_u = np.array([r in trusted for _, _, r in s_gu[1:]], dtype=bool)
                u8_qu, bd_qu, act_qu = quantize_Akg_to_u8(P_u, A_kg_u, Md_try, Mh_cur, K, is_tr_u, prev_u8=(u8_prev_u if u_em >= 1 else None))
                print(f"  [{pool}] unspliced_em={u_em} f_err={len(f_errs_u)} u8_bad={len(bd_qu)} ({time.time()-t0:.1f}s)", flush=True)
                if len(bd_qu) <= 12:
                    sol_qu, u8_qu2, bd_qu2 = try_close_or_global(
                        P_u, u8_qu, act_qu, is_tr_u,
                        s_gu[0][2], s_gu[0][1], s_gu[-1][2],
                        deep_flag=True,
                    )
                    if sol_qu is not None and maybe_save_v6(sol_qu, s_gu, Md_try, f"unspliced_em{u_em}"):
                        return True
                    u8_prev_u = u8_qu2
                pad_u = (4, 8, 16, 28, 6)[u_em % 5]
                ms_u = dict(meta, start=s_gu[0][2], last=s_gu[-1][2], end_cands=[s_gu[-1][2], s_gu[-1][2]])
                nxt_gu = rebridge_around_errors_wide(s_gu, f_errs_u, A_kg_u, Md_try, Mh_cur, S, ms_u, ws, w2k, gd, trusted, dats, zones, pad_days=pad_u, beam_cap=900)
                bsu, gsu, vmsu, _, bdsu, _ = eval_traj_metrics(nxt_gu, S, ms_u, gd, {"v5": trusted}, dats, zones)
                if bsu or gsu or vmsu["v5"] != 0 or bdsu or nxt_gu == s_gu:
                    break
                s_gu = nxt_gu

        print(f"[V6-INCOMPLETE {pool} {Md_try}x{Mh_cur}] left={len(best_bad)} ({time.time()-t0:.1f}s)", flush=True)
    return False


if __name__ == "__main__":
    base_p = Path(sys.argv[1])
    pools_arg = sys.argv[2].split(",") if len(sys.argv) > 2 else [
        "1060", "r60", "1057", "1019", "1027", "1053", "1054", "1024", "1056", "1055", "1026", "r58", "1022",
    ]
    for p_id in pools_arg:
        if p_id != "1061":
            relock_one_pool(base_p, p_id)
