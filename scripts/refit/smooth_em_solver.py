"""
Balanced smooth-margin L-BFGS + wide cross-year neighborhood DP re-bridger.
"""
from __future__ import annotations

from collections import defaultdict
import json
import os
import sys
import time
from pathlib import Path
from typing import Any

for _ev in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_ev] = "1"

import numpy as np
from scipy import sparse as sp
from scipy.optimize import minimize

HERE = Path(__file__).resolve().parent
R5_DIR = HERE
R6_DIR = HERE
for _p in (str(HERE), str(R6_DIR), str(R5_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from complete_2d_solver import build_B_occ_csr, load_dats
from boosted_2d_solver import eval_exact_float_errors
from regional_b1_solver import basis_1d_b1_any, eval_traj_metrics
from anchored_b1_solver import load_v5_with_sources
from gap_bridge_solver import EXTRA_PG, bridge_all_gaps_fast, bridge_segment_cropped
from outlier_refiner import surgical_barrier_rebridge
from gap_polisher import find_err_indices_in_grows, make_eval_cums_from_A, rebridge_around_errors
from cpsat_packer import FastRollProblem
from turbo_closer import CROSS_ERA_POLICY, build_knot_index
from cross_era_solver import (
    load_release_table,
    save_verified_uint8,
    score_on_present_v5,
    upsample_day_grid,
)
from b1_engine import EXTRA_DUR, generate_region_schedule_t0
from lp_uint8_solver import (
    decision_bad_and_active,
    exact_box_cpsat_step,
    fit_b1_on_grows_nobail,
)
from surgical_ratchet import (
    bounded_barrier_rebridge,
    fit_b1_warm_box255,
    initial_full_gap_rebridge,
    run_byte_lines_trusted,
    surgical_interval_pass,
    try_close_u8_deep,
)


def rebridge_around_errors_wide(
    grows: list[tuple[int, int, int]],
    err_indices: list[int],
    A_kg: np.ndarray,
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
    pad_days: int = 3,
    beam_cap: int = 1100,
) -> list[tuple[int, int, int]]:
    """Full-gap unobstructed continuous re-bridger with wider `beam_cap=1100` (no interior timestamp pins!)."""
    dur = {int(k): (int(v[0]), int(v[1])) for k, v in meta["dur"].items()}
    allowed_after = {pw: [w for w in ws if str(w) not in gd or pw in gd[str(w)]] for pw in ws}
    target_dat = dats[zones[0]] if zones else None
    eval_cums = make_eval_cums_from_A(A_kg, Md, Mh, len(ws), ws, gd)
    ec = meta.get("end_cands") or [int(meta["last"]), int(meta["last"])]
    rR_min, rR_max = int(ec[0]), int(ec[-1])

    cell_obs = defaultdict(list)
    for r, (t, w) in sorted(trusted.items()):
        if r - 1 in trusted:
            pw = trusted[r - 1][1]
            gm = tuple(u in allowed_after[pw] for u in ws)
            cell_obs[((t // 1440) % 360, 0 if Mh == 1 else (t % 1440), gm)].append((int(S[3 * r]) % 100000, w2k[w]))

    cur_grows = list(grows)
    intervals: list[tuple[int, int]] = []
    for bi in sorted(err_indices):
        if bi >= len(cur_grows):
            continue
        r_bi = cur_grows[bi][2]
        if (
            r_bi in trusted
            and (r_bi - 1) in trusted
            and cur_grows[bi][:2] == trusted[r_bi]
            and (bi == 0 or cur_grows[bi - 1][:2] == trusted[r_bi - 1])
        ):
            continue
        t_bi = cur_grows[bi][0]
        dy_lo = max(0, t_bi // 1440 - pad_days)
        dy_hi = min(2159, t_bi // 1440 + pad_days)
        iL = bi
        while iL > 0 and cur_grows[iL][0] > dy_lo * 1440:
            iL -= 1
        iR = bi + 1
        while iR < len(cur_grows) and cur_grows[iR][0] < (dy_hi + 1) * 1440:
            iR += 1
        if intervals and iL <= intervals[-1][1]:
            intervals[-1] = (intervals[-1][0], max(intervals[-1][1], iR))
        else:
            intervals.append((iL, iR))

    for iL, iR in reversed(intervals):
        rL = cur_grows[iL][2]
        tL, wL = trusted.get(rL, (cur_grows[iL][0], cur_grows[iL][1]))
        is_tail = iR >= len(cur_grows)
        rR, tR, wR = (0, 0, 0) if is_tail else (cur_grows[iR][2], *trusted.get(cur_grows[iR][2], (cur_grows[iR][0], cur_grows[iR][1])))
        dyL = tL // 1440
        pre_m20 = [0] * 20
        for ii in range(max(0, iL - 35), iL):
            ti, wi, ri = cur_grows[ii]
            ei = min(tL, ti + dur[wi][0] + int(S[3 * ri + 1]) % dur[wi][1])
            if ei > dyL * 1440 and ti < tL:
                pre_m20[wi] += min(ei, (dyL + 1) * 1440) - max(ti, dyL * 1440)
        post_m20 = [0] * 20
        if not is_tail and tR < 3110400:
            dyR = tR // 1440
            for ii in range(iR, min(len(cur_grows), iR + 35)):
                ti, wi, ri = cur_grows[ii]
                if ti >= (dyR + 1) * 1440:
                    break
                ei = min(3110400, ti + dur[wi][0] + int(S[3 * ri + 1]) % dur[wi][1])
                if ei > dyR * 1440:
                    post_m20[wi] += min(ei, (dyR + 1) * 1440) - max(ti, dyR * 1440)
        seg = bridge_segment_cropped(
            rL, tL, wL, rR, tR, wR, is_tail, rR_min, rR_max, pre_m20, post_m20,
            S, ws, w2k, dur, allowed_after, trusted, target_dat, eval_cums, cell_obs, (Mh == 1),
            beam_cap=beam_cap, soft_single_map=None,
        )
        if seg is not None:
            cur_grows = (cur_grows[:iL] + seg + cur_grows[iR:]) if not is_tail else (cur_grows[:iL] + seg)
    return cur_grows


def fit_b1_balanced_u8(
    grows: list[tuple[int, int, int]],
    Md: int,
    Mh: int,
    ws: list[int],
    w2k: dict[int, int],
    gd: dict,
    S,
    trusted_ranks: set[int] | None = None,
) -> tuple[np.ndarray, int]:
    """Dynamic-range-balanced smooth `B1` (`10/256`) fitter inside `[0.0, 2.55]` with `rsum_raw >= 1.35`:
    maps `100 * A_kg` directly into `[0..255]` so sparse cells never collapse to `< 10` knot totals!"""
    K = len(ws)
    n_grid = Md * Mh
    allow_map = {pw: tuple(str(u) not in gd or pw in gd[str(u)] for u in ws) for pw in ws}
    state_map: dict[tuple[int, int], int] = {}
    occ_d: list[int] = []
    occ_m: list[int] = []
    n_pairs = len(grows) - 1
    pair_s = np.zeros(n_pairs, dtype=np.int32)
    qs = np.zeros(n_pairs, dtype=np.float64)
    rks = np.zeros(n_pairs, dtype=np.int32)
    gms = np.zeros((n_pairs, K), dtype=bool)
    base_rw = np.ones(n_pairs, dtype=np.float64)
    for idx, ((_, w1, _), (t2, w2, r2)) in enumerate(zip(grows, grows[1:])):
        de, me = ((t2 // 1440) % 360), (t2 % 1440)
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
        if trusted_ranks is not None and r2 in trusted_ranks:
            base_rw[idx] = 14.0

    Bd_i, Dd = basis_1d_b1_any(360, Md)
    Bh_i, Dh = basis_1d_b1_any(1440, Mh)
    B_occ = build_B_occ_csr(Bd_i / Dd, Bh_i / Dh, np.array(occ_d, dtype=np.int32), np.array(occ_m, dtype=np.int32), 2)
    BT = B_occ.T.tocsr()

    u_s = qs / 100000.0
    ks = np.arange(K)[None, :]
    lt = gms & (ks < rks[:, None])
    le = gms & (ks <= rks[:, None])
    hlt = lt.any(axis=1)
    hgt = (gms & (ks > rks[:, None])).any(axis=1)
    c_f = 10.0 / 256.0
    rw = base_rw.copy()

    def fg(xv, tc, mg_lo_s, mg_hi_s, reg):
        A_kg = xv.reshape(K, n_grid)
        R_occ = B_occ @ A_kg.T
        Rp = np.where(R_occ > 0.0, R_occ, 0.0)
        dRp = (R_occ > 0.0).astype(np.float64)

        rsum_raw = Rp.sum(axis=1)
        low_s = np.where(rsum_raw < 1.35, rsum_raw - 1.35, 0.0)
        loss_low = 3.0 * float((low_s * low_s).sum())
        dRp_sum = 6.0 * low_s[:, None]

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
        v_obs = np.maximum(0.0, (c_f + 0.00030) - sh_obs)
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
        loss_reg = 0.0
        if reg > 0.0:
            A3 = A_kg.reshape(K, Md, Mh)
            dd = np.roll(A3, -1, axis=1) - 2.0 * A3 + np.roll(A3, 1, axis=1)
            dh = np.roll(A3, -1, axis=2) - 2.0 * A3 + np.roll(A3, 1, axis=2)
            loss_reg = reg * float((dd * dd).sum() + (dh * dh).sum())
            gdd = 2.0 * reg * (np.roll(dd, -1, axis=1) - 2.0 * dd + np.roll(dd, 1, axis=1))
            gdh = 2.0 * reg * (np.roll(dh, -1, axis=2) - 2.0 * dh + np.roll(dh, 1, axis=2))
            gA_kg += (gdd + gdh).reshape(K, n_grid)

        return loss_p + loss_low + loss_reg, gA_kg.ravel()

    bnds = [(0.0, 2.55)] * (K * n_grid)
    x = np.full(K * n_grid, 1.80 / K, dtype=np.float64)
    x = minimize(fg, x, args=(0.012, 0.0012, 0.0012, 0.0015), jac=True, bounds=bnds, method="L-BFGS-B", options={"maxiter": 260}).x
    x = minimize(fg, x, args=(0.0025, 0.0005, 0.0005, 0.00008), jac=True, bounds=bnds, method="L-BFGS-B", options={"maxiter": 320}).x
    x = minimize(fg, x, args=(0.0012, 0.00025, 0.00025, 0.00001), jac=True, bounds=bnds, method="L-BFGS-B", options={"maxiter": 240}).x

    best_A = x.reshape(K, n_grid).copy()
    best_err, _, _ = eval_exact_float_errors(best_A, B_occ, K, pair_s, qs, rks, gms)
    if best_err == 0:
        return best_A, 0

    for tc, mlo, mhi, reg, mit, mult in [
        (0.00100, 0.000250, 0.000250, 0.0, 200, 6.0),
        (0.00065, 0.000160, 0.000160, 0.0, 200, 6.0),
        (0.00042, 0.000100, 0.000100, 0.0, 210, 6.5),
        (0.00026, 0.000060, 0.000060, 0.0, 220, 7.0),
        (0.00016, 0.000035, 0.000035, 0.0, 220, 7.5),
        (0.00010, 0.000020, 0.000020, 0.0, 230, 8.0),
        (0.00006, 0.000010, 0.000012, 0.0, 240, 8.5),
        (0.000035, 0.000004, 0.000006, 0.0, 250, 9.5),
        (0.000018, 0.000001, 0.0000025, 0.0, 260, 11.0),
    ]:
        _, bad_cur, _ = eval_exact_float_errors(x.reshape(K, n_grid), B_occ, K, pair_s, qs, rks, gms)
        if len(bad_cur) == 0:
            return x.reshape(K, n_grid).copy(), 0
        if len(bad_cur) > 7500:
            break
        rw[:] = np.maximum(base_rw, 0.60 * rw)
        rw[bad_cur] = np.minimum(500_000.0, rw[bad_cur] * mult + 40.0)
        x = minimize(fg, x, args=(tc, mlo, mhi, reg), jac=True, bounds=bnds, method="L-BFGS-B", options={"maxiter": mit}).x
        e_now, _, _ = eval_exact_float_errors(x.reshape(K, n_grid), B_occ, K, pair_s, qs, rks, gms)
        if e_now < best_err:
            best_err = e_now
            best_A = x.reshape(K, n_grid).copy()
        if best_err == 0:
            return best_A, 0
    return best_A, best_err


def quantize_Akg_to_u8(
    P: FastRollProblem,
    A_kg: np.ndarray,
    Md: int,
    Mh: int,
    K: int,
    is_tr: np.ndarray,
    prev_u8: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    A_3d = np.maximum(0.0, np.transpose(A_kg.reshape(K, Md, Mh), (1, 2, 0)))
    mx = float(A_3d.max()) if float(A_3d.max()) > 0 else 1.0
    nz = A_3d[A_3d > 1e-6]
    denoms = [mx]
    if nz.size > 20:
        for q_pct in (99.7, 99.0, 98.0):
            qv = float(np.percentile(nz, q_pct))
            if qv > 1e-4:
                denoms.append(qv)
    best_u8 = None
    best_bad = None
    best_act = None
    # Direct 100x scale for fit_b1_balanced_u8 ([0, 2.55] -> [0..255]) plus multi-quantile scales + warm prev_u8!
    raw_cands = [np.clip(np.rint(100.0 * A_3d), 0, 255).astype(np.int64)]
    if prev_u8 is not None:
        raw_cands.append(prev_u8.copy())
        raw_cands.append(np.clip(np.rint(0.55 * prev_u8 + 0.45 * 100.0 * A_3d), 0, 255).astype(np.int64))
    for d_val in denoms:
        raw_cands.append(np.clip(np.rint((A_3d / d_val) * 250.0), 0, 255).astype(np.int64))
    for idx_c, cand0 in enumerate(raw_cands):
        cand = run_byte_lines_trusted(P, cand0, is_tr, sweeps=95, seed=1900 + idx_c * 37)
        bd, act = decision_bad_and_active(P, cand)
        if best_bad is None or len(bd) < len(best_bad):
            best_u8, best_bad, best_act = cand, bd, act
    assert best_u8 is not None and best_bad is not None and best_act is not None
    return best_u8, best_bad, best_act


def solve_pool_smooth_and_raw(base: Path, pool: str):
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
    orig_traj = generate_region_schedule_t0(A0.tolist(), ws, dur, gd, boot_r, boot_w)

    pol = CROSS_ERA_POLICY.get(pool)
    p_pool = pol[0] if pol else None
    pol_mode = pol[1] if pol else None
    A_pres = load_release_table(base, p_pool)[0] if p_pool else None
    pres_miss_before, pres_tot_pairs = score_on_present_v5(base, p_pool, A0, ws, gv5, S) if p_pool else (None, None)

    Md_try = 36
    anc_u8 = upsample_day_grid(A_pres, Md_try, 24) if A_pres is not None else None
    Ah0 = upsample_day_grid(A0, Md_try, 24)
    seed_dir = base / "witnesses/seeds"
    i_fn = seed_dir / f"witness_{pool}_{Md_try}x24.npz"
    Ai = np.load(i_fn)["A"].astype(np.int64) if i_fn.exists() else None

    def maybe_save(sol_u8: np.ndarray, traj_ref: list[tuple[int, int, int]], st_tag: str) -> bool:
        b_r, b_w, l_r = traj_ref[0][2], traj_ref[0][1], traj_ref[-1][2]
        g_chk = {r: (t, w) for t, w, r in generate_region_schedule_t0(sol_u8.tolist(), ws, dur, gd, b_r, b_w)}
        extra_ok = sum(1 for r_c, tw_c in extra_anchors.items() if g_chk.get(r_c) == tw_c)
        if extra_ok != len(extra_anchors):
            return False
        extra_m: dict[str, Any] = {"solver_source": f"smooth_raw_{st_tag}_{Md_try}x24"}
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

    # Phase 1: Fast Whole-Hour Empirical KDE Bridge (`bridge_all_gaps_fast`, ~15s, zero sub-hour A0 pollution!)
    cur_traj = list(orig_traj)
    st_tag = "kde_smooth_b1"
    g_kde = bridge_all_gaps_fast(pool, orig_traj, S, meta, gd, trusted, dats, zones, is_1d_day=False)
    mk0 = dict(meta, start=g_kde[0][2], last=g_kde[-1][2], end_cands=[g_kde[-1][2], g_kde[-1][2]])
    bk, gk, vmk, bad_trk, bdk, _ = eval_traj_metrics(g_kde, S, mk0, gd, {"v5": trusted}, dats, zones)
    if bk or gk or vmk["v5"] > 0 or bdk:
        for pad_loc in (2, 4, 7, 12):
            mk0 = dict(meta, start=g_kde[0][2], last=g_kde[-1][2], end_cands=[g_kde[-1][2], g_kde[-1][2]])
            bk, gk, vmk, bad_trk, bdk, _ = eval_traj_metrics(g_kde, S, mk0, gd, {"v5": trusted}, dats, zones)
            if not (bk or gk or vmk["v5"] > 0 or bdk):
                break
            r0_b = g_kde[0][2]
            bad_idx = set(bk) | set(gk) | {r - r0_b for r in bad_trk if 0 <= r - r0_b < len(g_kde)}
            bds_s = set(bdk)
            for idx_i, (ti, wi, ri) in enumerate(g_kde):
                ei = ti + dur[wi][0] + int(S[3 * ri + 1]) % dur[wi][1]
                if any(dy in bds_s for dy in range(ti // 1440, min(2159, (ei - 1) // 1440) + 1)):
                    bad_idx.add(idx_i)
            A_tmp = np.ones((K, 12 * 24), dtype=np.float64)
            g_kde = surgical_barrier_rebridge(g_kde, sorted(bad_idx), A_tmp, 12, 24, S, mk0, ws, w2k, gd, trusted, dats, zones, pad_d=pad_loc)
        mk0 = dict(meta, start=g_kde[0][2], last=g_kde[-1][2], end_cands=[g_kde[-1][2], g_kde[-1][2]])
        bk, gk, vmk, _, bdk, _ = eval_traj_metrics(g_kde, S, mk0, gd, {"v5": trusted}, dats, zones)

    if not (bk or gk or vmk["v5"] > 0 or bdk):
        cur_traj = g_kde
        print(f"[SMOOTH-FIRST {pool} 36x24] bridge_all_gaps_fast clean ({len(cur_traj)} rolls, {time.time()-t0:.1f}s)", flush=True)
        if os.environ.get("SEED_GUIDE") == "1" and Ai is not None:
            st_tag = "seed_guided_v6"
            g_raw, n_rep = initial_full_gap_rebridge(
                cur_traj, Ai, S, ws, w2k, dur, gd, trusted, distinct_dats, bcap_small=460, bcap_large=720
            )
            mr = dict(meta, start=g_raw[0][2], last=g_raw[-1][2], end_cands=[g_raw[-1][2], g_raw[-1][2]])
            br, gr, vmr, _, bdr, _ = eval_traj_metrics(g_raw, S, mr, gd, {"v5": trusted}, dats, zones)
            if not (br or gr or vmr["v5"] != 0 or bdr):
                cur_traj = g_raw
                print(f"[SEED-GUIDED {pool} 36x24] exact_u8_bridge clean (rep={n_rep}, {time.time()-t0:.1f}s)", flush=True)
    elif Ai is not None:
        st_tag = "seed_raw_smooth"
        g_raw, n_rep = initial_full_gap_rebridge(
            orig_traj, Ai, S, ws, w2k, dur, gd, trusted, distinct_dats, bcap_small=420, bcap_large=650
        )
        mr = dict(meta, start=g_raw[0][2], last=g_raw[-1][2], end_cands=[g_raw[-1][2], g_raw[-1][2]])
        br, gr, vmr, _, bdr, _ = eval_traj_metrics(g_raw, S, mr, gd, {"v5": trusted}, dats, zones)
        if not (br or gr or vmr["v5"] != 0 or bdr):
            cur_traj = g_raw
            print(f"[SMOOTH-FIRST {pool} 36x24] raw_seed_bridge clean (rep={n_rep}, {time.time()-t0:.1f}s)", flush=True)

    P_r = FastRollProblem(Md_try, 24, K, ws, gd, cur_traj, S)
    is_tr_r = np.array([r in trusted for _, _, r in cur_traj[1:]], dtype=bool)
    best_u8 = run_byte_lines_trusted(P_r, Ai if Ai is not None else Ah0, is_tr_r, sweeps=85, seed=1701)
    best_bad, best_act = decision_bad_and_active(P_r, best_u8)
    best_traj = list(cur_traj)
    cur_anc = anc_u8 if anc_u8 is not None else best_u8
    print(f"  [{pool}] starter({st_tag}) initial u8_bad={len(best_bad)} ({time.time()-t0:.1f}s)", flush=True)

    # Phase 2: Pure Continuous Smooth B1 (36x24) Alternating EM (`fit_b1_on_grows_nobail` -> `bounded_barrier_rebridge`)!
    s_g = list(cur_traj)
    tr_set = set(trusted.keys())
    best_f_err = 10**9
    smooth_stall = 0
    for s_em in (range(0) if len(best_bad) <= 24 else range(18)):
        if (out_dir / f"standalone_b1_{pool}.npz").exists():
            print(f"[SKIP {pool}] solved concurrently!", flush=True)
            return
        A_kg_s, _ = fit_b1_balanced_u8(s_g, Md_try, 24, ws, w2k, gd, S, trusted_ranks=tr_set)
        f_errs = find_err_indices_in_grows(s_g, A_kg_s, Md_try, 24, K, ws, w2k, gd, S)
        f_err = len(f_errs)
        P_s = FastRollProblem(Md_try, 24, K, ws, gd, s_g, S)
        is_tr_s = np.array([r in trusted for _, _, r in s_g[1:]], dtype=bool)
        u8_q, bd_q, act_q = quantize_Akg_to_u8(P_s, A_kg_s, Md_try, 24, K, is_tr_s, prev_u8=(best_u8 if s_em >= 1 else None))
        print(
            f"  [{pool}] smooth_em={s_em} float_err={f_err} -> u8_bad={len(bd_q)} (best_u8={len(best_bad)}, {time.time()-t0:.1f}s)",
            flush=True,
        )
        if len(bd_q) < len(best_bad):
            best_traj, best_u8, best_bad, best_act = list(s_g), u8_q, bd_q, act_q
            best_f_err = min(best_f_err, f_err)
            smooth_stall = 0
        else:
            if f_err < best_f_err:
                best_f_err = f_err
            smooth_stall += 1
        if len(bd_q) <= 18:
            sol_q, u8_q2, bd_q2 = try_close_u8_deep(
                P_s, u8_q, act_q, is_tr_s, cur_anc, ws, dur, gd,
                s_g[0][2], s_g[0][1], s_g[-1][2], v5_rows, dats, zones, S, deep=(len(bd_q) <= 12),
            )
            if sol_q is not None and maybe_save(sol_q, s_g, st_tag):
                return
            if len(bd_q2) < len(best_bad):
                best_traj, best_u8, best_bad = list(s_g), u8_q2, bd_q2
                _, best_act = decision_bad_and_active(P_s, best_u8)
                smooth_stall = 0
        if f_err <= 10 or len(best_bad) <= 8 or smooth_stall >= 6:
            if f_err <= 10 and len(bd_q) <= len(best_bad) + 4:
                best_traj, best_u8, best_bad, best_act = list(s_g), u8_q, bd_q, act_q
            break

        ms = dict(meta, start=s_g[0][2], last=s_g[-1][2], end_cands=[s_g[-1][2], s_g[-1][2]])
        pad_off = int(os.environ.get("OFFSET_PAD", "0"))
        pad_s = (2, 3, 4, 2, 5, 3)[(s_em + smooth_stall + pad_off) % 6]
        nxt_g = s_g
        if len(best_bad) <= 28:
            if len(bd_q) > len(best_bad):
                s_g, u8_q, bd_q = list(best_traj), best_u8, best_bad
                ms = dict(meta, start=s_g[0][2], last=s_g[-1][2], end_cands=[s_g[-1][2], s_g[-1][2]])
            u8_err_idx = [
                (int(i) if (s_g[int(i) + 1][2] in trusted and s_g[int(i)][2] not in trusted) else int(i) + 1)
                for i in bd_q
            ]
            cand_mon, n_sp_mon, _ = surgical_interval_pass(
                s_g, u8_err_idx, u8_q, S, ms, ws, w2k, dur, gd,
                trusted, distinct_dats, {}, None, pad_d=pad_s + 1,
                max_delta_per_interval=10, require_changed=False, beam_cap=1150,
            )
            if n_sp_mon > 0:
                bm0, gm0, vmm0, _, bdm0, _ = eval_traj_metrics(cand_mon, S, ms, gd, {"v5": trusted}, dats, zones)
                if not (bm0 or gm0 or vmm0["v5"] != 0 or bdm0):
                    nxt_g = cand_mon
            if nxt_g == s_g:
                A_kg_u8_s = np.transpose(np.maximum(u8_q.astype(np.float64), 0.05), (2, 0, 1)).reshape(K, Md_try * 24)
                nxt_g = rebridge_around_errors_wide(
                    s_g, [int(i) + 1 for i in bd_q], A_kg_u8_s, Md_try, 24, S, ms, ws, w2k, gd, trusted, dats, zones,
                    pad_days=pad_s, beam_cap=1150,
                )
        else:
            nxt_g = rebridge_around_errors_wide(
                s_g, f_errs, A_kg_s, Md_try, 24, S, ms, ws, w2k, gd, trusted, dats, zones,
                pad_days=pad_s, beam_cap=1100,
            )
        bs, gs, vms, _, bds, _ = eval_traj_metrics(nxt_g, S, ms, gd, {"v5": trusted}, dats, zones)
        if bs or gs or vms["v5"] != 0 or bds or nxt_g == s_g:
            nxt_g = bounded_barrier_rebridge(
                s_g, f_errs, A_kg_s, Md_try, 24, S, ms, ws, w2k, gd, trusted, dats, zones,
                pad_d=3 + (s_em % 4), max_span_days=24, use_error_barriers=True, beam_cap=1050,
            )
            bs, gs, vms, _, bds, _ = eval_traj_metrics(nxt_g, S, ms, gd, {"v5": trusted}, dats, zones)
            if bs or gs or vms["v5"] != 0 or bds or nxt_g == s_g:
                break
        s_g = nxt_g

    # Phase 3: Exact uint8 Surgical Ratchet + Two-Sided Endgame Finisher!
    forbid_tw: dict[int, set[tuple[int, int]]] = defaultdict(set)
    forbid_w: dict[int, set[int]] = defaultdict(set)
    accum_hard_fw: dict[int, set[int]] = defaultdict(set)
    side_a_pivots: set[tuple[int, int]] = set()
    stall = 0

    for em in range(26):
        if (out_dir / f"standalone_b1_{pool}.npz").exists():
            print(f"[SKIP {pool}] solved concurrently!", flush=True)
            return
        P_best = FastRollProblem(Md_try, 24, K, ws, gd, best_traj, S)
        is_tr_best = np.array([r in trusted for _, _, r in best_traj[1:]], dtype=bool)
        b_r, b_w, l_r = best_traj[0][2], best_traj[0][1], best_traj[-1][2]
        meta_c = dict(meta, start=b_r, last=l_r, end_cands=[l_r, l_r])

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
                print(f"  [{pool}] em={em} u8_polish -> {len(best_bad)} ({time.time()-t0:.1f}s)", flush=True)

        smooth_A_kg = None
        if stall == 0 and (len(best_bad) <= 18 or (len(best_bad) >= 35 and em % 2 == 0)):
            A_kg_w, f_err_w = fit_b1_warm_box255(best_traj, Md_try, 24, ws, w2k, gd, S, set(trusted.keys()), best_u8)
            smooth_A_kg = np.maximum(64.0 * A_kg_w, 0.05)
            a_w_u8 = np.clip(np.rint(64.0 * np.transpose(A_kg_w.reshape(K, Md_try, 24), (1, 2, 0))), 0, 255).astype(np.int64)
            u8_w = run_byte_lines_trusted(P_best, a_w_u8, is_tr_best, sweeps=85, seed=7700 + em)
            bad_w, act_w = decision_bad_and_active(P_best, u8_w)
            print(f"  [{pool}] em={em} warm_lbfgs float_err={f_err_w} -> u8_bad={len(bad_w)} (was {len(best_bad)}, {time.time()-t0:.1f}s)", flush=True)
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

        if stall == 0 and 0 < len(best_bad) <= 48:
            endgame_progressed = False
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
                            max_delta_per_interval=10, require_changed=True, beam_cap=1250,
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
                            print(f"  [{pool}] em={em} SideA multi-island(sp={n_sp_m}, pad={pad_m}) -> {len(bad_m)} ({time.time()-t0:.1f}s)", flush=True)
                            best_traj, best_u8, best_bad, best_act = cand_m, u8_m, bad_m, act_m
                            stall = 0
                            endgame_progressed = True
                            break
            if endgame_progressed:
                continue

            # Step 2B-Fast: Multi-Pin SideB Cell-Flip FIRST (takes ~4s vs minutes of single-error pad=24 DP!)
            if len(best_bad) >= 2:
                is_tr_mp = is_tr_best.copy()
                for ix_mp in best_bad:
                    is_tr_mp[int(ix_mp)] = True
                u8_mp = run_byte_lines_trusted(P_best, best_u8, is_tr_mp, sweeps=110, seed=4050 + em)
                mp_bad, _ = decision_bad_and_active(P_best, u8_mp)
                if (
                    len(set(int(x) for x in best_bad) - set(int(x) for x in mp_bad)) >= 1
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
                                print(f"  [{pool}] em={em} SideB multi-pin(pad={pad_mp}) -> {len(bad_mpf)} ({time.time()-t0:.1f}s)", flush=True)
                                best_traj, best_u8 = cand_mp, u8_mpf
                                best_bad, best_act = decision_bad_and_active(P_mp, best_u8)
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

            for ix_raw in sorted(list(best_bad), key=_piv_order)[:10]:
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
                    for pad_try in ((3, 6, 11) if len(best_bad) > 3 else (4, 8, 15, 24)):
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
                        if len(bad_a) < len(best_bad) or len(bad_a) <= 2:
                            sol_a, u8_a, bad_a = try_close_u8_deep(
                                P_a, u8_a, act_a, is_tr_a, cur_anc,
                                ws, dur, gd, cand_a[0][2], cand_a[0][1], cand_a[-1][2], v5_rows, dats, zones, S,
                                deep=(len(bad_a) > 0),
                            )
                            if sol_a is not None and maybe_save(sol_a, cand_a, st_tag):
                                return
                            _, act_a = decision_bad_and_active(P_a, u8_a)
                        if len(bad_a) < len(best_bad):
                            print(f"  [{pool}] em={em} SideA rank-w-ban r={piv_key[0]} w={piv_key[1]} pad={pad_try} -> {len(bad_a)} ({time.time()-t0:.1f}s)", flush=True)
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

            # Step 2B-Single: Single-Pin SideB Cell-Flip

            for ix_raw in sorted(list(best_bad), key=_piv_order)[:10]:
                ix = int(ix_raw)
                _, _, rb = best_traj[ix + 1]
                is_tr_pin = is_tr_best.copy()
                is_tr_pin[ix] = True
                u8_pin = run_byte_lines_trusted(P_best, best_u8, is_tr_pin, sweeps=90, seed=4100 + (ix % 997))
                pin_bad, _ = decision_bad_and_active(P_best, u8_pin)
                if ix in set(int(x) for x in pin_bad):
                    k2r_tmp = build_knot_index(P_best)
                    knots_ix = P_best.node[ix][P_best.co[ix] > 0]
                    nb_rows = sorted({int(nb_i) for kn in knots_ix for nb_i in k2r_tmp[int(kn)] if not is_tr_best[int(nb_i)]})
                    if nb_rows:
                        relax_arr = np.unique(np.r_[best_bad, np.array(nb_rows[:12], dtype=np.int64)])
                        got_force = exact_box_cpsat_step(P_best, best_u8, relax_arr, ix, k2r_tmp, 64, 2, 1.8)
                        if got_force is not None:
                            u8_pin, pin_bad, _ = got_force
                if (ix not in set(int(x) for x in pin_bad)) and int(is_tr_best[pin_bad].sum()) == 0 and 0 < len(pin_bad) <= len(best_bad) + 6:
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
                                print(f"  [{pool}] em={em} SideB cell-flip r={rb} pad={pad_b} -> {len(bad_b)} ({time.time()-t0:.1f}s)", flush=True)
                                best_traj, best_u8 = cand_b, u8_b
                                best_bad, best_act = decision_bad_and_active(P_b, best_u8)
                                stall = 0
                                endgame_progressed = True
                                break
                if endgame_progressed:
                    break
            if endgame_progressed:
                continue

            if saved_sideways is not None:
                piv_sw, pad_sw, cand_sw, u8_sw, bad_sw, act_sw = saved_sideways
                side_a_pivots.add(piv_sw)
                forbid_w[piv_sw[0]].add(piv_sw[1])
                accum_hard_fw[piv_sw[0]].add(piv_sw[1])
                print(f"  [{pool}] em={em} SideA pivot-escape r={piv_sw[0]} w={piv_sw[1]} pad={pad_sw} -> {len(bad_sw)} ({time.time()-t0:.1f}s)", flush=True)
                best_traj, best_u8, best_bad, best_act = cand_sw, u8_sw, bad_sw, act_sw
                stall = 0
                continue

        if stall >= 6:
            break

        pad_bar = (7, 5, 9, 4, 12, 6)[(em + stall) % 6]
        err_g_bar = [int(ix) + 1 for ix in best_bad]
        A_kg_u8 = smooth_A_kg if smooth_A_kg is not None else np.transpose(np.maximum(best_u8.astype(np.float64), 0.05), (2, 0, 1)).reshape(K, Md_try * 24)
        cand_bar = surgical_barrier_rebridge(
            best_traj, err_g_bar, A_kg_u8, Md_try, 24, S, meta_c, ws, w2k, gd, trusted, dats, zones, pad_d=pad_bar
        )
        mbar = dict(meta, start=cand_bar[0][2], last=cand_bar[-1][2], end_cands=[cand_bar[-1][2], cand_bar[-1][2]])
        b_br, g_br, vm_br, _, bd_br, _ = eval_traj_metrics(cand_bar, S, mbar, gd, {"v5": trusted}, dats, zones)
        if cand_bar == best_traj or b_br or g_br or vm_br["v5"] != 0 or bd_br:
            cand_bar = bounded_barrier_rebridge(
                best_traj, err_g_bar, A_kg_u8, Md_try, 24, S, meta_c, ws, w2k, gd, trusted, dats, zones,
                pad_d=pad_bar, max_span_days=24, use_error_barriers=True, beam_cap=950,
            )
            mbar = dict(meta, start=cand_bar[0][2], last=cand_bar[-1][2], end_cands=[cand_bar[-1][2], cand_bar[-1][2]])
            b_br, g_br, vm_br, _, bd_br, _ = eval_traj_metrics(cand_bar, S, mbar, gd, {"v5": trusted}, dats, zones)
        if cand_bar != best_traj and not (b_br or g_br or vm_br["v5"] != 0 or bd_br):
            P_br = FastRollProblem(Md_try, 24, K, ws, gd, cand_bar, S)
            is_tr_br = np.array([r in trusted for _, _, r in cand_bar[1:]], dtype=bool)
            u8_br = run_byte_lines_trusted(P_br, best_u8, is_tr_br, sweeps=85, seed=2100 + em * 17)
            bad_br, act_br = decision_bad_and_active(P_br, u8_br)
            if len(bad_br) < len(best_bad):
                print(f"  [{pool}] em={em+1} bounded_barrier(pad={pad_bar}, n={len(err_g_bar)}) -> {len(bad_br)} ({time.time()-t0:.1f}s)", flush=True)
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
                    f"  [{pool}] em={em+1} chunk_gap_surg(pad={pad_chunk}, sp={n_sp_ck}, dlt={dlt_ck}) -> {len(bad_ck)} (best={len(best_bad)}, {time.time()-t0:.1f}s)",
                    flush=True,
                )
                if len(bad_ck) < len(best_bad):
                    best_traj, best_u8, best_bad, best_act = cand_ck, u8_ck, bad_ck, act_ck
                    stall = 0
                    continue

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
            max_delta_per_interval=8,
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
        print(
            f"  [{pool}] em={em+1} tabu_comove(pad={pad_co}, sp={n_sp_c}, dlt={dlt_c}) -> {len(bad_c)} (best={len(best_bad)}, {time.time()-t0:.1f}s)",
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

    print(f"[OPEN {pool}] smooth_and_raw finished without 0-err uint8 (best={len(best_bad)}, {time.time()-t0:.1f}s)", flush=True)


def main():
    base = Path(sys.argv[1])
    for p in [x.strip() for x in sys.argv[2].split(",") if x.strip()]:
        if p != "1061":
            solve_pool_smooth_and_raw(base, p)


if __name__ == "__main__":
    main()
