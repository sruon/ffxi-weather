"""
Exact uint8 box-constrained CP-SAT step solver and 10/256 cutoff tie remover.
"""
from __future__ import annotations

import os
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[_v] = "1"

from collections import defaultdict
import itertools
import json
import subprocess
import sys
import tempfile
import time
import warnings
from pathlib import Path
from typing import Any
import numpy as np
from scipy import sparse as sp
from scipy.optimize import Bounds, LinearConstraint, linprog, milp, minimize

HERE = Path(__file__).resolve().parent
R6 = HERE
R5 = HERE
sys.path[:0] = [str(HERE), str(R6), str(R5)]

from ortools.sat.python import cp_model
from cpsat_packer import FastRollProblem, full_verify_Aint
from turbo_closer import CROSS_ERA_POLICY, build_knot_index, local_halo_cpsat_pass
from grid_shrinker import box255_projected_polish
from cross_era_solver import (
    cpsat_repair_soft,
    load_release_table,
    make_table_cums_fn,
    save_verified_uint8,
    score_on_present_v5,
    upsample_day_grid,
)
from complete_2d_solver import build_B_occ_csr, load_dats
from boosted_2d_solver import eval_exact_float_errors
from regional_b1_solver import basis_1d_b1_any, eval_traj_metrics
from anchored_b1_solver import load_v5_with_sources
from gap_bridge_solver import EXTRA_PG, bridge_segment_cropped
from gap_polisher import find_err_indices_in_grows, make_eval_cums_from_A
from outlier_refiner import surgical_barrier_rebridge
from b1_engine import EXTRA_DUR, generate_region_schedule_t0

BYTE_LINES_BIN = HERE / "byte_lines"


def run_native_byte_lines(P: FastRollProblem, a_3d: np.ndarray, sweeps: int = 16, seed: int = 675) -> np.ndarray:
    """Runs our compiled single-threaded C++17 `byte_lines` exact 1D/2D coupled breakpoint polisher."""
    if not BYTE_LINES_BIN.exists():
        return a_3d
    bad0 = P.bad_rolls(a_3d.reshape(-1, P.K))
    if len(bad0) == 0:
        return a_3d
    a_work = np.clip(a_3d, 0, 255).astype(np.int64)
    with tempfile.TemporaryDirectory() as tmp:
        case_p = Path(tmp) / "in.bin"
        out_p = Path(tmp) / "out.bin"
        g_red = np.gcd.reduce(P.co, axis=1)[:, None]
        co = P.co // np.maximum(1, g_red)
        gate_bits = (P.gate.astype(np.int64) @ (1 << np.arange(P.K, dtype=np.int64))).astype("<i4")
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
            if len(decision_bad_and_active(P, a_new)[0]) <= len(decision_bad_and_active(P, a_work)[0]):
                return a_new
    return a_work


def global_lazy_milp_step(
    P: FastRollProblem,
    start_3d: np.ndarray,
    target_rows: list[int],
    bad_arr: np.ndarray,
    donor_mask: np.ndarray | None,
    alt_flag: int,
    integer: bool = True,
    limit: int = 16,
) -> tuple[np.ndarray, np.ndarray] | None:
    """Lazy global L1 MILP/LP correction over `[0..255]` allowing distant knot chains and top-2
    borderline `10/256` retention-mask flips (`alt_flag in {0, 1, 2}`) on `target_rows`."""
    shape = start_3d.shape
    K = P.K
    N = start_3d.size
    flat = start_3d.astype(np.float64).ravel()
    idx = P.node
    co = P.co.astype(np.float64)
    co /= co.sum(axis=1, keepdims=True)
    raw = (start_3d.astype(np.float64).reshape(-1, K)[idx] * co[:, :, None]).sum(axis=1)
    preferred = ((128.0 * raw) >= (5.0 * raw.sum(axis=1, keepdims=True))) if donor_mask is None else donor_mask
    target_set = set(int(x) for x in target_rows)
    relax = set(int(x) for x in bad_arr) - target_set
    protected = np.array([i not in relax for i in range(len(raw))], dtype=bool)

    ix: list[int] = []
    jx: list[int] = []
    vs: list[float] = []
    rhs: list[float] = []
    seen: set[int] = set()

    def add_row(i: int, f: np.ndarray, margin: float):
        a = np.outer(co[i], f).ravel()
        cols = (idx[i, :, None] * K + np.arange(K)).ravel()
        sel = a != 0.0
        if not sel.any():
            return
        ix.extend([len(rhs)] * int(np.count_nonzero(sel)))
        jx.extend(cols[sel].tolist())
        vs.extend(a[sel].tolist())
        rhs.append(margin)

    def restrict_row(i: int, alt: int):
        g = P.gate[i]
        w = int(P.labels[i])
        q = float(P.q[i]) / 100000.0
        on = preferred[i].copy()
        on[w] = True
        if alt > 0:
            choices = []
            for v_tup in itertools.product((False, True), repeat=K):
                mask = np.array(v_tup, dtype=bool)
                use_m = g & mask
                if (not use_m[w]) or np.any(mask[~g] != on[~g]):
                    continue
                mass = raw[i] * use_m
                tot_m = max(float(mass.sum()), 1e-10)
                dist = max(0.0, float(mass[:w].sum()) / tot_m - q, q - float(mass[: w + 1].sum()) / tot_m)
                sh = raw[i] / max(float(raw[i].sum()), 1e-10)
                flip = float(np.abs(sh - (5.0 / 128.0))[mask != on].sum())
                choices.append((dist + 0.45 * flip, v_tup))
            choices.sort()
            if choices:
                on = np.array(choices[min(alt - 1, len(choices) - 1)][1], dtype=bool)
        use = on & g
        for j in np.flatnonzero(g):
            f = np.full(K, -5.0 / 128.0, dtype=np.float64)
            f[int(j)] += 1.0
            add_row(i, f if on[j] else -f, 1e-4)
        f_lo = use * (q - (np.arange(K) < w))
        add_row(i, f_lo, 0.0 if q == 0.0 else 1e-4)
        f_hi = use * ((np.arange(K) <= w) - q)
        add_row(i, f_hi, 1e-4)

    wrong = np.array(sorted(target_set), dtype=np.int64)
    for _ in range(limit):
        new_rows = set(int(x) for x in wrong) - seen
        if not new_rows:
            return None
        for i in sorted(new_rows):
            restrict_row(i, alt_flag if i in target_set else 0)
        seen |= new_rows
        if not rhs:
            return None

        rows_mat = sp.coo_matrix((vs, (ix, jx)), shape=(len(rhs), N)).tocsr()
        selected = np.unique(jx)
        sub = rows_mat[:, selected]
        n_sel = len(selected)
        r_vec = np.array(rhs, dtype=np.float64) - (rows_mat @ flat)
        ident = sp.eye(n_sel, format="csr")
        mat = sp.vstack([
            sp.hstack([sub, sp.coo_matrix((len(rhs), n_sel))]),
            sp.hstack([ident, ident]),
            sp.hstack([-ident, ident]),
        ]).tocsr()
        rhs2 = np.r_[r_vec, np.zeros(2 * n_sel)]
        lower = np.r_[-flat[selected], np.zeros(n_sel)]
        upper = np.r_[255.0 - flat[selected], np.full(n_sel, 255.0)]
        obj = np.r_[np.zeros(n_sel), np.ones(n_sel)]

        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            if integer:
                res = milp(
                    obj,
                    integrality=np.r_[np.ones(n_sel), np.zeros(n_sel)],
                    constraints=LinearConstraint(mat, rhs2, np.inf),
                    bounds=Bounds(lower, upper),
                    options={"time_limit": 0.65},
                )
            else:
                res = linprog(
                    obj,
                    A_ub=-mat,
                    b_ub=-rhs2,
                    bounds=np.column_stack((lower, upper)),
                    method="highs",
                    options={"time_limit": 1.2, "primal_feasibility_tolerance": 1e-9},
                )
        if res.x is None:
            return None

        v = flat.copy()
        v[selected] += np.rint(res.x[:n_sel]) if integer else res.x[:n_sel]
        v_u8 = np.clip(np.rint(v), 0, 255).astype(np.int64).reshape(shape)
        errs, _ = decision_bad_and_active(P, v_u8)
        if len(errs) < len(bad_arr):
            return v_u8, errs
        if not integer:
            # Check continuous progress before rounding so lazy loop adds binding constraints accurately
            A2f = np.clip(v, 0.0, 255.0).reshape(-1, K)
            rf = (A2f[idx] * co[:, :, None]).sum(axis=1)
            tf = rf.sum(axis=1, keepdims=True)
            ef = np.where((128.0 * rf >= 5.0 * tf) & P.gate, rf, 0.0)
            af = ef.sum(axis=1)
            cf = np.cumsum(ef, axis=1)
            ia = np.arange(len(P.q))
            za = P.labels
            hf = 100000.0 * cf[ia, za]
            lf = np.where(za == 0, 0.0, 100000.0 * cf[ia, np.maximum(0, za - 1)])
            qtf = P.q * af
            errs_f = np.flatnonzero((tf[:, 0] <= 1e-9) | (af <= 1e-9) | (qtf < lf) | (qtf >= hf))
            if len(errs_f) == 0:
                return v_u8, errs
            wrong = errs_f[protected[errs_f]]
        else:
            wrong = errs[protected[errs]]
    return None


def fit_b1_on_grows_nobail(
    grows: list,
    Md: int,
    Mh: int,
    ws: list[int],
    w2k: dict[int, int],
    gd: dict,
    S,
    trusted_ranks: set[int] | None = None,
):
    """Boosted smooth `B1` (`10/256`) fitter with NO `len(bad_cur) > 900` early abort!"""
    K = len(ws)
    n_grid = Md * Mh
    pairs = [
        (
            ((t2 // 1440) % 360),
            t2 % 1440,
            int(S[3 * r2]) % 100000,
            w2k[w2],
            tuple(str(u) not in gd or w1 in gd[str(u)] for u in ws),
            (r2 in trusted_ranks) if trusted_ranks is not None else False,
        )
        for (t1, w1, r1), (t2, w2, r2) in zip(grows, grows[1:])
    ]
    state_map, occ_d, occ_m = {}, [], []
    n_pairs = len(pairs)
    pair_s = np.zeros(n_pairs, dtype=np.int32)
    qs = np.zeros(n_pairs, dtype=np.float64)
    rks = np.zeros(n_pairs, dtype=np.int32)
    gms = np.zeros((n_pairs, K), dtype=bool)
    base_rw = np.ones(n_pairs, dtype=np.float64)
    for idx, (d, m, q, rk, gm, is_tr) in enumerate(pairs):
        de, me = (0 if Md == 1 else d), (0 if Mh == 1 else m)
        s = state_map.get((de, me))
        if s is None:
            s = len(occ_d)
            state_map[(de, me)] = s
            occ_d.append(de)
            occ_m.append(me)
        pair_s[idx], qs[idx], rks[idx], gms[idx] = s, q, rk, gm
        if is_tr:
            base_rw[idx] = 12.0

    occ_d_arr = np.array(occ_d, dtype=np.int32)
    occ_m_arr = np.array(occ_m, dtype=np.int32)
    Bd_i, Dd = basis_1d_b1_any(360, Md)
    Bh_i, Dh = basis_1d_b1_any(1440, Mh)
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

    def fg(xv, tc, mg_lo_s, mg_hi_s, reg):
        A_kg = xv.reshape(K, n_grid)
        R_occ = B_occ @ A_kg.T
        Rp = np.where(R_occ > 0.0, R_occ, 0.0)
        dRp = (R_occ > 0.0).astype(np.float64)

        neg = np.where(R_occ < 0.0, R_occ, 0.0)
        loss_neg = 4.0 * float((neg * neg).sum())
        dR = 8.0 * neg

        rsum_raw = Rp.sum(axis=1)
        low_s = np.where(rsum_raw < 0.2, rsum_raw - 0.2, 0.0)
        loss_neg += 2.0 * float((low_s * low_s).sum())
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
        dR += gRp * dRp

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

        return loss_p + loss_neg + loss_reg, gA_kg.ravel()

    bnds = [(0.0, 6.0)] * (K * n_grid)
    x = np.full(K * n_grid, 1.0 / K, dtype=np.float64)
    x = minimize(fg, x, args=(0.012, 0.0012, 0.0012, 0.0015), jac=True, bounds=bnds, method="L-BFGS-B", options={"maxiter": 280}).x
    x = minimize(fg, x, args=(0.0025, 0.0005, 0.0005, 0.00008), jac=True, bounds=bnds, method="L-BFGS-B", options={"maxiter": 340}).x
    x = minimize(fg, x, args=(0.0012, 0.00025, 0.00025, 0.00001), jac=True, bounds=bnds, method="L-BFGS-B", options={"maxiter": 260}).x

    best_A = x.reshape(K, n_grid).copy()
    best_err, _, _ = eval_exact_float_errors(best_A, B_occ, K, pair_s, qs, rks, gms)
    if best_err == 0:
        return best_A, 0

    schedule = [
        (0.00100, 0.000250, 0.000250, 0.0, 200, 6.0),
        (0.00065, 0.000160, 0.000160, 0.0, 200, 6.0),
        (0.00042, 0.000100, 0.000100, 0.0, 210, 6.5),
        (0.00026, 0.000060, 0.000060, 0.0, 220, 7.0),
        (0.00016, 0.000035, 0.000035, 0.0, 220, 7.5),
        (0.00010, 0.000020, 0.000020, 0.0, 230, 8.0),
        (0.00006, 0.000010, 0.000012, 0.0, 240, 8.5),
        (0.00004, 0.000004, 0.000006, 0.0, 250, 9.0),
        (0.000025, 0.0000015, 0.0000035, 0.0, 260, 10.0),
        (0.000015, 0.0000005, 0.0000020, 0.0, 280, 12.0),
        (0.000010, 0.0000003, 0.0000015, 0.0, 280, 14.0),
    ]

    for tc, mlo, mhi, reg, mit, mult in schedule:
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

    if 1 <= best_err <= 24:
        rng = np.random.default_rng(4357)
        for j_try in range(8):
            sigma = 0.008 if j_try % 2 == 0 else 0.022
            xj = np.clip(best_A.ravel() + rng.normal(0.0, sigma, size=K * n_grid), 0.0, 6.0)
            _, bad_b, _ = eval_exact_float_errors(best_A, B_occ, K, pair_s, qs, rks, gms)
            rw[:] = base_rw
            rw[bad_b] = 2000.0
            for tc_j, mlo_j, mhi_j, mit_j in [
                (0.00040, 0.000015, 0.000020, 220),
                (0.00010, 0.000002, 0.000004, 240),
                (0.000025, 0.0000004, 0.0000018, 260),
                (0.000010, 0.0000002, 0.0000012, 260),
            ]:
                xj = minimize(fg, xj, args=(tc_j, mlo_j, mhi_j, 0.0), jac=True, bounds=bnds, method="L-BFGS-B", options={"maxiter": mit_j}).x
                e_j, _, _ = eval_exact_float_errors(xj.reshape(K, n_grid), B_occ, K, pair_s, qs, rks, gms)
                if e_j < best_err:
                    best_err = e_j
                    best_A = xj.reshape(K, n_grid).copy()
                if best_err == 0:
                    return best_A, 0
    return best_A, best_err


def rebridge_clean_skip(
    cur_traj: list,
    S,
    meta: dict,
    ws: list[int],
    gd: dict,
    trusted: dict,
    target_dat,
    eval_cums,
    bad_ranks_under_guide: set[int],
    bcap_small: int = 220,
    bcap_large: int = 260,
) -> tuple[list, int, int, int]:
    """Trusted-only midnight anchors; skips `0`-error segments in `0.000s` and uses balanced beam caps so
    1,000-roll sparse gaps re-bridge `2.2x` faster with zero untrusted cell-inversion locks."""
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
        seg = bridge_segment_cropped(
            rL, tL, wL, rR, tR, wR, False, last_r, last_r, pre_m20, post_m20,
            S, ws, w2k, dur, allowed_after, trusted, target_dat, eval_cums, cell_obs, False, beam_cap=bcap,
        )
        if seg is not None:
            grows.extend(seg)
            replaced += 1
        else:
            for r_fb in range(rL, rR):
                tf, wf = cur_by_r[r_fb]
                grows.append((tf, wf, r_fb))
            kept += 1
    for r_tail in range(anchors[-1], last_r + 1):
        tt, wt = cur_by_r[r_tail]
        grows.append((tt, wt, r_tail))
    return grows, skipped, replaced, kept


def highs_cell_boost_lp(
    P: FastRollProblem,
    A_3d_float: np.ndarray,
    anchor_u8: np.ndarray | None = None,
) -> np.ndarray:
    G = P.Md * P.Mh
    K = P.K
    n_w = G * K
    W0 = np.maximum(0.0, A_3d_float.reshape(G, K).astype(np.float64))
    mx0 = float(W0.max())
    if mx0 <= 0:
        return np.zeros((P.Md, P.Mh, K), dtype=np.int64)
    W0 = W0 * (240.0 / mx0)

    raw0 = (
        W0[P.node[:, 0]] * P.co[:, 0:1]
        + W0[P.node[:, 1]] * P.co[:, 1:2]
        + W0[P.node[:, 2]] * P.co[:, 2:3]
        + W0[P.node[:, 3]] * P.co[:, 3:4]
    )
    tot0 = raw0.sum(axis=1, keepdims=True)
    keep0 = 256.0 * raw0 >= 10.0 * tot0
    eff0 = np.where(keep0 & P.gate, raw0, 0.0)
    act0 = eff0.sum(axis=1)
    cum0 = np.cumsum(eff0, axis=1)
    idx_all = np.arange(len(P.q))
    z_all = P.labels
    hi0 = 100000.0 * cum0[idx_all, z_all]
    lo0 = np.where(z_all == 0, 0.0, 100000.0 * cum0[idx_all, np.maximum(0, z_all - 1)])
    qt0 = P.q * act0
    ok0 = (act0 > 1e-9) & (qt0 >= lo0) & (qt0 < hi0) & (tot0[:, 0] > 1e-9)

    rows_i: list[int] = []
    cols_j: list[int] = []
    vals_v: list[float] = []
    rhs_b: list[float] = []
    slack_cols: list[int] = []
    r_cnt = 0

    for i in np.flatnonzero(ok0):
        ii = int(i)
        grp: dict[int, int] = {}
        for nd, co_v in zip(P.node[ii], P.co[ii]):
            if co_v > 0:
                grp[int(nd)] = grp.get(int(nd), 0) + int(co_v)
        g_div = int(np.gcd.reduce(list(grp.values())))
        items = [(nd, co_v / float(g_div)) for nd, co_v in grp.items()]
        c_sum = sum(c for _, c in items)
        z = int(z_all[ii])
        q_f = float(P.q[ii]) / 100000.0

        s_col = n_w + len(slack_cols)
        slack_cols.append(s_col)

        for k in range(K):
            kp = bool(keep0[ii, k])
            if (not kp) and raw0[ii, k] == 0.0 and not P.gate[ii, k]:
                continue
            sgn = -1.0 if kp else 1.0
            for nd, cv in items:
                for j in range(K):
                    coeff = sgn * (123.0 if j == k else -5.0) * (cv / (128.0 * c_sum))
                    rows_i.append(r_cnt)
                    cols_j.append(nd * K + j)
                    vals_v.append(coeff)
            rows_i.append(r_cnt)
            cols_j.append(s_col)
            vals_v.append(0.015)
            rhs_b.append(-1e-5)
            r_cnt += 1

        active_ks = [k for k in range(K) if keep0[ii, k] and P.gate[ii, k]]
        if not active_ks:
            continue

        if z > 0:
            for nd, cv in items:
                w_n = cv / c_sum
                for k in active_ks:
                    c_k = ((1.0 if k < z else 0.0) - q_f) * w_n
                    if abs(c_k) > 1e-12:
                        rows_i.append(r_cnt)
                        cols_j.append(nd * K + k)
                        vals_v.append(c_k)
            rows_i.append(r_cnt)
            cols_j.append(s_col)
            vals_v.append(1.0)
            rhs_b.append(-1e-5)
            r_cnt += 1

        if z < K - 1:
            for nd, cv in items:
                w_n = cv / c_sum
                for k in active_ks:
                    c_k = (q_f - (1.0 if k <= z else 0.0)) * w_n
                    if abs(c_k) > 1e-12:
                        rows_i.append(r_cnt)
                        cols_j.append(nd * K + k)
                        vals_v.append(c_k)
            rows_i.append(r_cnt)
            cols_j.append(s_col)
            vals_v.append(1.0)
            rhs_b.append(-1e-5)
            r_cnt += 1
        else:
            for nd, cv in items:
                w_n = cv / c_sum
                for k in active_ks:
                    rows_i.append(r_cnt)
                    cols_j.append(nd * K + k)
                    vals_v.append(-w_n)
            rhs_b.append(-20.0)
            r_cnt += 1

    for nd in range(G):
        if W0[nd].sum() > 1e-9:
            for k in range(K):
                if W0[nd, k] > 0 or (anchor_u8 is not None and anchor_u8.reshape(G, K)[nd, k] > 0):
                    rows_i.append(r_cnt)
                    cols_j.append(nd * K + k)
                    vals_v.append(-1.0)
            rhs_b.append(-40.0)
            r_cnt += 1

    n_tot = n_w + len(slack_cols)
    A_ub = sp.csc_matrix((vals_v, (rows_i, cols_j)), shape=(r_cnt, n_tot))
    b_ub = np.array(rhs_b, dtype=np.float64)

    c_obj = np.zeros(n_tot, dtype=np.float64)
    if anchor_u8 is not None:
        anc_f = anchor_u8.reshape(n_w).astype(np.float64)
        c_obj[:n_w] = -0.0005 * (anc_f / max(1.0, float(anc_f.max())))
    else:
        c_obj[:n_w] = -0.0003 * (W0.reshape(n_w) > 1e-6).astype(np.float64)
    c_obj[n_w:] = -1.0

    bounds = [(0.0, 254.0 if W0.reshape(n_w)[j] > 0 or anchor_u8 is not None else 0.0) for j in range(n_w)] + [
        (0.0, 3.0) for _ in range(len(slack_cols))
    ]
    res = linprog(c_obj, A_ub=A_ub, b_ub=b_ub, bounds=bounds, method="highs", options={"time_limit": 8.0})
    if res.success and res.x is not None:
        return np.clip(np.rint(res.x[:n_w]), 0, 255).astype(np.int64).reshape(P.Md, P.Mh, K)
    return np.clip(np.rint(W0), 0, 255).astype(np.int64).reshape(P.Md, P.Mh, K)


def knot_scale_lp(P: FastRollProblem, A_3d_float: np.ndarray) -> list[np.ndarray]:
    ref = np.maximum(0.0, A_3d_float.astype(np.float64)).reshape(-1, P.K)
    mx_all = float(ref.max())
    if mx_all <= 0:
        return []
    ref = ref * (250.0 / mx_all)
    node = P.node
    co = P.co / P.co.sum(axis=1)[:, None]
    source = ref[node] * co[:, :, None]
    raw = source.sum(axis=1)
    on = (128.0 * raw) >= (5.0 * raw.sum(axis=1, keepdims=True))
    use = on & P.gate

    groups = []
    for j in range(P.K):
        f = source[:, :, j] - source.sum(axis=2) * (5.0 / 128.0)
        groups.append((f * np.where(on[:, j], 1.0, -1.0)[:, None], P.gate[:, j]))
    q = P.q / 100000.0
    y = P.labels[:, None]
    for fac in (q[:, None] - (np.arange(P.K) < y), (np.arange(P.K) <= y) - q[:, None]):
        groups.append(((source * (use * fac)[:, None, :]).sum(axis=2), np.ones(len(raw), dtype=bool)))

    data, cols, rows = [], [], []
    nrows = 0
    for vals, mask in groups:
        mask = mask & (vals.min(axis=1) < -1e-10)
        v = vals[mask]
        if len(v) == 0:
            continue
        v = v / np.maximum(1e-12, np.max(np.abs(v), axis=1)[:, None])
        n = len(v)
        rows.append(np.repeat(np.arange(nrows, nrows + n), 4))
        cols.append(node[mask].ravel())
        data.append(v.ravel())
        nrows += n
    if nrows == 0:
        return [np.clip(np.rint(ref), 0, 255).astype(np.int64).reshape(P.Md, P.Mh, P.K)]

    M = sp.coo_matrix((np.concatenate(data), (np.concatenate(rows), np.concatenate(cols))), shape=(nrows, len(ref))).tocsr()

    out_cands: list[np.ndarray] = []
    best_u = None
    best_nb = len(P.q) + 1
    for sc in (255.0, 252.0, 248.0, 240.0, 223.0, 199.0, 167.0):
        vi = np.clip(np.rint(ref * (sc / 250.0)), 0, 255).astype(np.int64)
        nb = len(P.bad_rolls(vi))
        if nb < best_nb:
            best_nb, best_u = nb, vi
    assert best_u is not None
    out_cands.append(best_u.reshape(P.Md, P.Mh, P.K))
    bad = P.bad_rolls(best_u)
    if len(bad) == 0:
        return out_cands

    focus = np.unique(P.node[bad])
    d_idx, h_idx = np.divmod(np.arange(len(ref)), P.Mh)
    dd, hh = np.divmod(focus, P.Mh)
    delta = lambda ix, cc, per: np.minimum((ix[:, None] - cc) % per, (cc - ix[:, None]) % per)
    distance = (delta(d_idx, dd, P.Md) + delta(h_idx, hh, P.Mh)).min(axis=1)
    upper = 255.0 / np.maximum(ref.max(axis=1), 1.0)
    lower = np.minimum(upper, np.full(len(ref), 1.0))

    for decay in (2.5, 1.0, 6.0):
        obj = -np.exp(-distance / decay)
        sol = linprog(obj, A_ub=-M, b_ub=np.full(M.shape[0], -1e-8), bounds=np.column_stack((lower, upper)), method="highs")
        if not sol.success or sol.x is None:
            continue
        for mix in (1.0, 0.8, 0.6):
            v = np.clip(np.rint(ref * ((sol.x * mix + lower * (1.0 - mix))[:, None])), 0, 255).astype(np.int64)
            out_cands.append(v.reshape(P.Md, P.Mh, P.K))
    return out_cands


def decision_bad_and_active(P: FastRollProblem, A_3d: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    A2 = A_3d.reshape(-1, P.K)
    raw = (
        A2[P.node[:, 0]] * P.co[:, 0:1]
        + A2[P.node[:, 1]] * P.co[:, 1:2]
        + A2[P.node[:, 2]] * P.co[:, 2:3]
        + A2[P.node[:, 3]] * P.co[:, 3:4]
    )
    tot = raw.sum(axis=1, keepdims=True)
    active = (128 * raw) >= (5 * tot)
    eff = np.where(active & P.gate, raw, 0)
    act = eff.sum(axis=1)
    cum = np.cumsum(eff, axis=1)
    idx = np.arange(len(P.q))
    z = P.labels
    hi = 100000 * cum[idx, z]
    lo = np.where(z == 0, 0, 100000 * cum[idx, np.maximum(0, z - 1)])
    qt = P.q * act
    wrong = (tot[:, 0] <= 0) | (act <= 0) | (qt < lo) | (qt >= hi)
    return np.flatnonzero(wrong), active


def remove_ties_u8(P: FastRollProblem, a_3d: np.ndarray) -> np.ndarray:
    a = a_3d.copy()
    for _ in range(120):
        A2 = a.reshape(-1, P.K)
        raw_all = (
            A2[P.node[:, 0]] * P.co[:, 0:1]
            + A2[P.node[:, 1]] * P.co[:, 1:2]
            + A2[P.node[:, 2]] * P.co[:, 2:3]
            + A2[P.node[:, 3]] * P.co[:, 3:4]
        )
        ties = np.argwhere(128 * raw_all == 5 * raw_all.sum(axis=1, keepdims=True))
        if len(ties) == 0:
            break
        improved = False
        for ti, tj in ties:
            nodes = P.node[ti][P.co[ti] > 0]
            rr = np.flatnonzero(np.any(np.isin(P.node, nodes) & (P.co > 0), axis=1))
            n = P.node[rr]
            co = P.co[rr]
            q = P.q[rr]
            y = P.labels[rr]
            g = P.gate[rr]
            sub_count = int(np.isin(ties[:, 0], rr).sum())
            flat = a.reshape(-1, P.K)
            for k in [int(tj), *(x for x in range(P.K) if x != int(tj))]:
                for nd in nodes:
                    old = int(flat[nd, k])
                    for step in (1, -1, 2, -2, 3, -3, 4, -4, 7, -7):
                        if not (0 <= old + step <= 255):
                            continue
                        flat[nd, k] = old + step
                        v = (flat[n] * co[:, :, None]).sum(axis=1)
                        rel = v * 128 - 5 * v.sum(axis=1, keepdims=True)
                        cw = np.cumsum(v * (rel >= 0) * g, axis=1)
                        ok = (cw * 100000) > (q[:, None] * cw[:, -1, None])
                        if int((rel == 0).sum()) < sub_count and bool(ok.any(axis=1).all()) and bool((ok.argmax(axis=1) == y).all()):
                            improved = True
                            break
                    if improved:
                        break
                    flat[nd, k] = old
                if improved:
                    break
            if improved:
                break
        if not improved:
            break
    return a


def exact_box_cpsat_step(
    P: FastRollProblem,
    a_3d: np.ndarray,
    bad_arr: np.ndarray,
    target: int,
    knot_to_rows: list[np.ndarray],
    radius: int,
    halo: int,
    seconds: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray] | None:
    """Exact bounded-box neighborhood CP-SAT allowing arbitrary `10/256` retention-mask switches
    on borderline channels (`smin < 0 <= smax`) with zero auxiliary integer variables."""
    knots = P.node[target][P.co[target] > 0].tolist()
    k = P.K
    if halo > 0:
        ds, hs = np.divmod(knots, P.Mh)
        knots = sorted({
            int(((d + u) % P.Md) * P.Mh + ((h + v) % P.Mh))
            for d, h in zip(ds, hs)
            for u in range(-halo, halo + 1)
            for v in range(-halo, halo + 1)
        })
    else:
        knots = sorted(set(int(x) for x in knots))
    chunks = [knot_to_rows[nd] for nd in knots if len(knot_to_rows[nd])]
    if not chunks:
        return None
    rows = np.unique(np.concatenate(chunks))
    bad_set = set(int(x) for x in bad_arr)
    must = (set(int(x) for x in rows) - bad_set) | {int(target)}

    ar = a_3d.reshape(-1, k)
    lo = ar.copy()
    hi = ar.copy()
    lo[knots] = np.maximum(0, ar[knots] - radius)
    hi[knots] = np.minimum(255, ar[knots] + radius)

    model = cp_model.CpModel()
    var: dict[tuple[int, int], Any] = {}

    def v(n: int, j: int):
        if lo[n, j] == hi[n, j]:
            return int(lo[n, j])
        key = (n, j)
        x = var.get(key)
        if x is None:
            x = model.new_int_var(int(lo[n, j]), int(hi[n, j]), "")
            model.add_hint(x, int(ar[n, j]))
            var[key] = x
        return x

    for i in sorted(must):
        cs = P.co[i] // int(np.gcd.reduce(P.co[i]))
        ns = P.node[i]
        y = int(P.labels[i])
        q = int(P.q[i])
        g = P.gate[i]
        L = cs @ lo[ns]
        H = cs @ hi[ns]
        smin = 123 * L - 5 * (H.sum() - H)
        smax = 123 * H - 5 * (L.sum() - L)
        if smax[y] < 0:
            return None
        fixed = g & (smin >= 0)
        fixed[y] = True
        maybe = np.flatnonzero(g & (~fixed) & (smax >= 0))
        if len(maybe) > 7:
            return None
        pending = []
        if smin[y] < 0:
            f_y = np.full(k, -5, dtype=np.int64)
            f_y[y] += 128
            pending.append((None, f_y, 0))
        for bits in itertools.product((False, True), repeat=len(maybe)):
            use = fixed.copy()
            use[maybe] = bits
            for f, b in [
                (use * (q - 100000 * (np.arange(k) < y)), 0),
                (use * (100000 * (np.arange(k) <= y) - q), 1),
            ]:
                low = int(np.dot(np.maximum(f, 0), L) + np.dot(np.minimum(f, 0), H))
                if low < b:
                    pending.append((bits, f, b))
        if not pending:
            continue
        raw = [sum(int(c) * v(int(n), j) for n, c in zip(ns, cs) if c) for j in range(k)]
        tot_raw = sum(raw)
        cond: dict[int, Any] = {}
        for bits, f, b in pending:
            nz = np.abs(f[f != 0])
            if len(nz) == 0:
                if 0 < b:
                    return None
                continue
            g_f = int(np.gcd.reduce(nz))
            b_sc = -((-b) // g_f) if b > 0 else 0
            rc = model.add(sum(int(c // g_f) * x for c, x in zip(f, raw) if c) >= b_sc)
            if bits is None or len(bits) == 0:
                continue
            flags = []
            for j_m, on_m in zip(maybe, bits):
                jm = int(j_m)
                if jm not in cond:
                    z = model.new_bool_var("")
                    model.add(128 * raw[jm] >= 5 * tot_raw).only_enforce_if(z)
                    model.add(128 * raw[jm] <= 5 * tot_raw - 1).only_enforce_if(~z)
                    cond[jm] = z
                flags.append(cond[jm] if on_m else ~cond[jm])
            rc.only_enforce_if(flags)

    s = cp_model.CpSolver()
    s.parameters.num_search_workers = 1
    s.parameters.max_time_in_seconds = seconds
    st = s.solve(model)
    if st not in (cp_model.FEASIBLE, cp_model.OPTIMAL):
        return None
    res = ar.copy()
    for key, x in var.items():
        res[key] = s.value(x)
    res_3d = res.reshape(a_3d.shape)
    nb, na = decision_bad_and_active(P, res_3d)
    if len(nb) >= len(bad_set):
        return None
    return res_3d, nb, na


def fixed_mask_patch_step(
    P: FastRollProblem,
    a_3d: np.ndarray,
    target: int,
    bad_set: set[int],
    active_cur: np.ndarray,
    donor_mask: np.ndarray,
    knot_to_rows: list[np.ndarray],
    halo: int,
    radius: int,
    policy: str,
    seconds: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray] | None:
    dk, hk = np.divmod(P.node[target][P.co[target] > 0], P.Mh)
    nodes = sorted({
        ((int(d) + u) % P.Md) * P.Mh + ((int(h) + v) % P.Mh)
        for d, h in zip(dk, hk)
        for u in range(-halo, halo + 1)
        for v in range(-halo, halo + 1)
    })
    nodes_set = set(nodes)
    chunks = [knot_to_rows[nd] for nd in nodes if len(knot_to_rows[nd])]
    if not chunks:
        return None
    touched = np.unique(np.concatenate(chunks))
    keep_rows = [int(i) for i in touched if int(i) == target or int(i) not in bad_set]

    ar = a_3d.reshape(-1, P.K)
    lo = ar.copy()
    hi = ar.copy()
    lo[nodes] = np.maximum(0, lo[nodes] - radius)
    hi[nodes] = np.minimum(255, hi[nodes] + radius)

    model = cp_model.CpModel()
    variables: dict[tuple[int, int], Any] = {}

    def val(n: int, j: int):
        if hi[n, j] == lo[n, j]:
            return int(lo[n, j])
        key = (n, j)
        v = variables.get(key)
        if v is None:
            v = model.new_int_var(int(lo[n, j]), int(hi[n, j]), "")
            variables[key] = v
            model.add_hint(v, int(ar[n, j]))
        return v

    k = P.K
    unit = np.eye(k, dtype=np.int64) * 128 - 5
    for i in keep_rows:
        ns = P.node[i]
        cs = P.co[i] // int(np.gcd.reduce(P.co[i]))
        L = cs @ lo[ns]
        H = cs @ hi[ns]
        q = int(P.q[i])
        y = int(P.labels[i])
        gate = P.gate[i]
        mask = (donor_mask[i] if (policy == "original" or (policy == "mix" and i == target)) else active_cur[i]).copy()
        mask[y] = True
        inequalities = [(row if use else -row, 1) for row, use, live in zip(unit, mask, gate) if live]
        elig = gate & mask
        inequalities.append((elig * (q - 100000 * (np.arange(k) < y)), 0))
        inequalities.append((elig * (100000 * (np.arange(k) <= y) - q), 1))
        raw = None
        for f, b in inequalities:
            if int(np.maximum(f, 0) @ L + np.minimum(f, 0) @ H) >= b:
                continue
            if int(np.maximum(f, 0) @ H + np.minimum(f, 0) @ L) < b:
                return None
            if raw is None:
                raw = [sum(int(c) * (val(int(n), j) if int(n) in nodes_set else int(ar[int(n), j])) for n, c in zip(ns, cs) if c) for j in range(k)]
            nz = np.abs(f[f != 0])
            if len(nz) == 0:
                return None
            g = int(np.gcd.reduce(nz))
            model.add(sum(int(z_c // g) * r_e for z_c, r_e in zip(f, raw) if z_c) >= b)

    solver = cp_model.CpSolver()
    solver.parameters.num_search_workers = 1
    solver.parameters.max_time_in_seconds = seconds
    status = solver.solve(model)
    if status not in (cp_model.FEASIBLE, cp_model.OPTIMAL):
        return None
    new_ar = ar.copy()
    for (n, j), v in variables.items():
        new_ar[n, j] = solver.value(v)
    new_3d = new_ar.reshape(a_3d.shape)
    after_bad, after_act = decision_bad_and_active(P, new_3d)
    if len(after_bad) >= len(bad_set):
        return None
    return new_3d, after_bad, after_act


def quantize_smooth_to_uint8(
    P: FastRollProblem,
    A_3d_float: np.ndarray,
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
) -> np.ndarray | None:
    k2r = build_knot_index(P)

    A_f2 = A_3d_float.reshape(-1, P.K)
    raw_d = (
        A_f2[P.node[:, 0]] * P.co[:, 0:1]
        + A_f2[P.node[:, 1]] * P.co[:, 1:2]
        + A_f2[P.node[:, 2]] * P.co[:, 2:3]
        + A_f2[P.node[:, 3]] * P.co[:, 3:4]
    )
    donor_mask = (128.0 * raw_d) >= (5.0 * raw_d.sum(axis=1, keepdims=True))

    cands = []
    for idx_s, a_sc in enumerate(knot_scale_lp(P, A_3d_float)):
        bd, _ = decision_bad_and_active(P, a_sc)
        cands.append((f"kscale_{idx_s}", a_sc, len(bd)))
    a_hi = highs_cell_boost_lp(P, A_3d_float, anc_u8)
    bd_hi, _ = decision_bad_and_active(P, a_hi)
    cands.append(("highs_lp", a_hi, len(bd_hi)))
    a_box0 = box255_projected_polish(P, A_3d_float, steps=1200, lr=3.0)
    bd_b0, _ = decision_bad_and_active(P, a_box0)
    cands.append(("box1200", a_box0, len(bd_b0)))
    if anc_u8 is not None and anc_u8.shape == (P.Md, P.Mh, P.K):
        bd_anc, _ = decision_bad_and_active(P, anc_u8)
        cands.append(("anc_u8", anc_u8.copy(), len(bd_anc)))
        a_box_anc = box255_projected_polish(P, anc_u8.astype(np.float64), steps=800, lr=2.5)
        bd_ba, _ = decision_bad_and_active(P, a_box_anc)
        cands.append(("box_anc", a_box_anc, len(bd_ba)))
    cands.sort(key=lambda x: x[2])

    # Run fast C++17 `byte_lines` (16 sweeps in ~0.2s) on top-2 starters!
    polished_cands = []
    for idx_c, (nm_c, arr_c, _) in enumerate(cands[:2]):
        arr_p = run_native_byte_lines(P, arr_c, sweeps=20, seed=675 + idx_c * 31)
        bd_p, _ = decision_bad_and_active(P, arr_p)
        polished_cands.append((f"{nm_c}+lines", arr_p, len(bd_p)))
    polished_cands.sort(key=lambda x: x[2])

    cur = polished_cands[0][1].copy()
    bad, act_cur = decision_bad_and_active(P, cur)
    print(
        f"    [QUANT {P.Md}x{P.Mh}] raw_top2={[(nm, b) for nm, _, b in cands[:2]]} -> after_lines={len(bad)}",
        flush=True,
    )

    rng = np.random.default_rng(538)
    patch_schedule = [
        (0, 8, "mix", 0.25),
        (1, 14, "mix", 0.35),
        (1, 36, "original", 0.45),
        (2, 28, "mix", 0.55),
        (2, 64, "original", 0.70),
    ]
    for idx_ps, (halo, rad, pol, secs) in enumerate(patch_schedule):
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
            cur = run_native_byte_lines(P, cur, sweeps=10, seed=900 + idx_ps * 17)
            bad, act_cur = decision_bad_and_active(P, cur)

    # Global Lazy L1 MILP/LP escape (`alt in 0, 1, 2` retention flips + distant knot chains) + `byte_lines`!
    if 0 < len(bad) <= 80:
        for stage in range(3):
            if len(bad) == 0:
                break
            any_stage_gain = False
            for ix_t in rng.permutation(bad)[:18]:
                t_i = int(ix_t)
                if t_i not in set(int(x) for x in bad):
                    continue
                for d_ref, alt_f, is_int in [
                    (donor_mask, 0, True),
                    (None, 0, True),
                    (None, 1, True),
                    (None, 2, True),
                    (donor_mask, 0, False),
                    (None, 1, False),
                    (None, 2, False),
                ]:
                    got = global_lazy_milp_step(P, cur, [t_i], bad, d_ref, alt_f, integer=is_int, limit=14)
                    if got is None:
                        continue
                    v_cand = run_native_byte_lines(P, got[0], sweeps=14, seed=4000 + t_i + stage)
                    bb, aa = decision_bad_and_active(P, v_cand)
                    if len(bb) < len(bad):
                        cur, bad, act_cur = v_cand, bb, aa
                        any_stage_gain = True
                        break
                if len(bad) == 0:
                    break
            if not any_stage_gain:
                break

    if 0 < len(bad) <= 90:
        for idx_bx, (rad_b, halo_b, sec_b) in enumerate([
            (3, 0, 0.35), (8, 0, 0.35), (3, 1, 0.45), (20, 0, 0.45),
            (8, 1, 0.55), (48, 0, 0.55), (18, 1, 0.70), (6, 2, 0.80),
            (40, 1, 0.85), (18, 2, 1.00), (255, 0, 0.80), (110, 1, 1.10), (48, 2, 1.40),
        ]):
            if len(bad) == 0:
                break
            for ti in rng.permutation(bad)[:24]:
                t_i = int(ti)
                if t_i not in set(int(x) for x in bad):
                    continue
                got_b = exact_box_cpsat_step(P, cur, bad, t_i, k2r, rad_b, halo_b, sec_b)
                if got_b is not None:
                    cur, bad, act_cur = got_b
                    if len(bad) == 0:
                        break
            if len(bad) > 0:
                cur = run_native_byte_lines(P, cur, sweeps=10, seed=7100 + idx_bx)
                bad, act_cur = decision_bad_and_active(P, cur)

    if 0 < len(bad) <= 45:
        cur_s, nb_s = cpsat_repair_soft(P, cur, cap=255, radius=255, rounds=12, sec_per_step=3.5, l1_anchor_3d=cur)
        if nb_s == 0:
            cur = cur_s
            bad, act_cur = decision_bad_and_active(P, cur)

    if len(bad) == 0:
        cur = remove_ties_u8(P, cur)
        if len(P.bad_rolls(cur.reshape(-1, P.K))) > 0:
            cur = run_native_byte_lines(P, cur, sweeps=12, seed=8881)
            cur = remove_ties_u8(P, cur)
        if len(P.bad_rolls(cur.reshape(-1, P.K))) > 0:
            cur, _ = local_halo_cpsat_pass(P, cur, anc_u8 if anc_u8 is not None else cur, max_targets_per_stage=25)
        if full_verify_Aint(cur, ws, dur, gd, b_r, b_w, l_r, v5_rows, dats, zones, S):
            return cur
    return None


def solve_pool_lp_uint8(base: Path, pool: str):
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
        print(f"[SKIP {pool}] already Mh={Mh0} <= 24!", flush=True)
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
    trusted_ranks = set(trusted.keys())
    boot_r, boot_w = int(sol0["boot_roll"]), int(sol0["boot_weather"])
    orig_traj = generate_region_schedule_t0(A0.tolist(), ws, dur, gd, boot_r, boot_w)

    pol = CROSS_ERA_POLICY.get(pool)
    p_pool = pol[0] if pol else None
    pol_mode = pol[1] if pol else None
    A_pres = load_release_table(base, p_pool)[0] if p_pool else None
    pres_miss_before, pres_tot_pairs = score_on_present_v5(base, p_pool, A0, ws, gv5, S) if p_pool else (None, None)

    seed_dir = base / "witnesses/seeds"

    for Md_try in [36]:
        anc_u8 = None
        if A_pres is not None:
            anc_u8 = upsample_day_grid(A_pres, Md_try, 24)
            s_fn = seed_dir / f"witness_{pool}_{Md_try}x24.npz"
            if pol_mode == "no_midnight" and s_fn.exists():
                As = np.load(s_fn)["A"].astype(np.int64)
                anc_u8[:, 0, :] = As[:, 0, :]
                anc_u8[:, 23, :] = As[:, 23, :]

        P_orig = FastRollProblem(Md_try, 24, K, ws, gd, orig_traj, S)
        j_fn = seed_dir / f"witness_{pool}+{p_pool}_{Md_try}x24.npz" if (p_pool and pol_mode == "full") else None
        i_fn = seed_dir / f"witness_{pool}_{Md_try}x24.npz"
        cx_indiv_bad = 10**9
        if i_fn.exists():
            As_i = np.load(i_fn)["A"].astype(np.int64)
            cx_indiv_bad = len(P_orig.bad_rolls(As_i.reshape(-1, K)))

        print(f"[{pool} {Md_try}x24 start=orig_traj] fitting smooth B1 (nobail)...", flush=True)
        A_em0, _ = fit_b1_on_grows_nobail(orig_traj, Md_try, 24, ws, w2k, gd, S, trusted_ranks=trusted_ranks)
        em0_errs = find_err_indices_in_grows(orig_traj, A_em0, Md_try, 24, K, ws, w2k, gd, S)
        print(
            f"  [{pool} {Md_try}x24 orig_traj] em=0 float_errs={len(em0_errs)} | seed_indiv_bad={cx_indiv_bad} ({time.time()-t0:.1f}s)",
            flush=True,
        )

        # If orig_traj itself already has <= 28 float errors, try fast direct byte quantization before re-bridging!
        if len(em0_errs) <= 28:
            A_3d_0 = np.maximum(0.0, np.transpose(A_em0.reshape(K, Md_try, 24), (1, 2, 0)))
            b_r0, b_w0, l_r0 = orig_traj[0][2], orig_traj[0][1], orig_traj[-1][2]
            u8_0 = quantize_smooth_to_uint8(
                P_orig, A_3d_0, anc_u8 if anc_u8 is not None else (As_i if i_fn.exists() else None),
                ws, dur, gd, b_r0, b_w0, l_r0, v5_rows, dats, zones, S,
            )
            if u8_0 is not None:
                g_chk = {r: (t, w) for t, w, r in generate_region_schedule_t0(u8_0.tolist(), ws, dur, gd, b_r0, b_w0)}
                if sum(1 for r_c, tw_c in extra_anchors.items() if g_chk.get(r_c) == tw_c) == len(extra_anchors):
                    save_verified_uint8(out_dir, pool, u8_0, ws, sol0, b_r0, b_w0, l_r0, {"solver_source": f"direct_orig_{Md_try}x24"})
                    print(f"[SOLVED {pool}!] {Md0}x{Mh0} -> {Md_try}x24 ({Md_try*24*K}B, max={int(u8_0.max())}, {time.time()-t0:.1f}s)!", flush=True)
                    return

        starter_specs: list[tuple[str, Any]] = []
        if j_fn is not None and j_fn.exists() and pool != "1026":
            starter_specs.append(("seed_joint_rebridge", ("npz", j_fn)))
        if cx_indiv_bad <= len(em0_errs) + 60 and i_fn.exists():
            starter_specs.append(("seed_indiv_rebridge", ("npz", i_fn)))
            starter_specs.append(("em0_smooth_rebridge", ("em0", A_em0, em0_errs)))
        else:
            starter_specs.append(("em0_smooth_rebridge", ("em0", A_em0, em0_errs)))
            if i_fn.exists():
                starter_specs.append(("seed_indiv_rebridge", ("npz", i_fn)))

        for st_tag, spec in starter_specs:
            cur_anc = anc_u8
            if spec[0] == "npz":
                w_fn = spec[1]
                As = np.load(w_fn)["A"].astype(np.int64)
                if cur_anc is None:
                    cur_anc = As
                bad_r_set = {orig_traj[int(ix) + 1][2] for ix in P_orig.bad_rolls(As.reshape(-1, K))}
                wg, n_sk, n_rep, n_fb = rebridge_clean_skip(
                    orig_traj, S, meta, ws, gd, trusted, dats[zones[0]], make_table_cums_fn(As, ws, gd), bad_r_set, 220, 260
                )
            else:
                A_guide, guide_errs = spec[1], spec[2]
                if cur_anc is None and i_fn.exists():
                    cur_anc = np.load(i_fn)["A"].astype(np.int64)
                bad_r_set = {orig_traj[int(ix)][2] for ix in guide_errs}
                eval_fn = make_eval_cums_from_A(A_guide, Md_try, 24, K, ws, gd)
                wg, n_sk, n_rep, n_fb = rebridge_clean_skip(
                    orig_traj, S, meta, ws, gd, trusted, dats[zones[0]], eval_fn, bad_r_set, 220, 260
                )
            print(f"  [{pool} {st_tag}] rebridge skip={n_sk} rep={n_rep} fb={n_fb} ({time.time()-t0:.1f}s)", flush=True)
            b_h, g_h, vm_h, _, bd_h, _ = eval_traj_metrics(wg, S, meta, gd, {"v5": trusted}, dats, zones)
            if b_h or g_h or vm_h["v5"] != 0 or bd_h:
                continue

            best_work_g = list(wg)
            meta_c = dict(meta)
            meta_c["start"] = best_work_g[0][2]
            meta_c["last"] = best_work_g[-1][2]
            meta_c["end_cands"] = [best_work_g[-1][2], best_work_g[-1][2]]

            best_A_kg, _ = fit_b1_on_grows_nobail(best_work_g, Md_try, 24, ws, w2k, gd, S, trusted_ranks=None)
            best_errs = find_err_indices_in_grows(best_work_g, best_A_kg, Md_try, 24, K, ws, w2k, gd, S)
            print(f"  [{pool} {Md_try}x24 {st_tag}] em=0 float_errs={len(best_errs)} ({time.time()-t0:.1f}s)", flush=True)

            pad_seq = [2, 4, 1, 6, 3, 9, 13]
            stall_cnt = 0
            quant_tried_at: set[int] = set()

            for em in range(16):
                # Try uint8 quantization whenever float_errs == 0 OR (float_errs <= 26 and new best, since byte_lines resolves sigmoid artifacts!)
                if len(best_errs) == 0 or (len(best_errs) <= 26 and len(best_errs) not in quant_tried_at):
                    quant_tried_at.add(len(best_errs))
                    b1, g1, vm1, _, bd1, _ = eval_traj_metrics(best_work_g, S, meta_c, gd, {"v5": trusted}, dats, zones)
                    if not b1 and not g1 and vm1["v5"] == 0 and not bd1:
                        A_3d = np.maximum(0.0, np.transpose(best_A_kg.reshape(K, Md_try, 24), (1, 2, 0)))
                        P = FastRollProblem(Md_try, 24, K, ws, gd, best_work_g, S)
                        b_r, b_w, l_r = best_work_g[0][2], best_work_g[0][1], best_work_g[-1][2]
                        u8_sol = quantize_smooth_to_uint8(
                            P, A_3d, cur_anc, ws, dur, gd, b_r, b_w, l_r, v5_rows, dats, zones, S
                        )
                        if u8_sol is not None:
                            g_chk = {r: (t, w) for t, w, r in generate_region_schedule_t0(u8_sol.tolist(), ws, dur, gd, b_r, b_w)}
                            extra_ok = sum(1 for r_c, tw_c in extra_anchors.items() if g_chk.get(r_c) == tw_c)
                            if extra_ok == len(extra_anchors):
                                extra_m: dict[str, Any] = {"solver_source": f"smooth_lp_{st_tag}_{Md_try}x24"}
                                if A_pres is not None and pres_tot_pairs:
                                    p_miss_after, _ = score_on_present_v5(base, p_pool, u8_sol, ws, gv5, S)
                                    extra_m.update({
                                        "cross_era_present_pool": p_pool,
                                        "cross_era_policy": pol_mode,
                                        "present_v5_misses_before": pres_miss_before,
                                        "present_v5_misses_after": p_miss_after,
                                        "present_v5_total_pairs": pres_tot_pairs,
                                    })
                                save_verified_uint8(out_dir, pool, u8_sol, ws, sol0, b_r, b_w, l_r, extra_m)
                                print(
                                    f"[SOLVED {pool}!] {Md0}x{Mh0} -> {Md_try}x24 ({Md_try*24*K}B, max={int(u8_sol.max())}, EXTRA={extra_ok}/{len(extra_anchors)}, {time.time()-t0:.1f}s)!",
                                    flush=True,
                                )
                                return
                    if len(best_errs) == 0:
                        break

                if em == 15 or stall_cnt >= 5:
                    break

                # Primary EM move: Iterated trusted-anchor `rebridge_clean_skip` (when stall_cnt == 0),
                # falling back to `surgical_barrier_rebridge` with varied `pad_d` when clean_skip plateaus!
                used_mode = "trusted_rebridge"
                if stall_cnt == 0:
                    bad_r_now = {best_work_g[int(ix)][2] for ix in best_errs}
                    eval_now = make_eval_cums_from_A(best_A_kg, Md_try, 24, K, ws, gd)
                    cand_g, _, _, _ = rebridge_clean_skip(
                        best_work_g, S, meta_c, ws, gd, trusted, dats[zones[0]], eval_now, bad_r_now, 220, 280
                    )
                else:
                    pad_d = pad_seq[(stall_cnt - 1 + em) % len(pad_seq)]
                    used_mode = f"surgical_pad{pad_d}"
                    if len(best_errs) <= 18:
                        step_sz = max(1, min(5, len(best_errs)))
                        off = (em * 3) % len(best_errs)
                        sub_errs = (best_errs[off:] + best_errs[:off])[:step_sz]
                    else:
                        sub_errs = best_errs[:40]
                    cand_g = surgical_barrier_rebridge(
                        best_work_g, sub_errs, best_A_kg, Md_try, 24, S, meta_c, ws, w2k, gd, trusted, dats, zones, pad_d=pad_d
                    )

                if cand_g == best_work_g:
                    stall_cnt += 1
                    continue
                b1, g1, vm1, _, bd1, _ = eval_traj_metrics(cand_g, S, meta_c, gd, {"v5": trusted}, dats, zones)
                if b1 or g1 or vm1["v5"] != 0 or bd1:
                    stall_cnt += 1
                    continue

                cand_A_kg, _ = fit_b1_on_grows_nobail(cand_g, Md_try, 24, ws, w2k, gd, S, trusted_ranks=None)
                cand_errs = find_err_indices_in_grows(cand_g, cand_A_kg, Md_try, 24, K, ws, w2k, gd, S)
                print(
                    f"  [{pool} {Md_try}x24 {st_tag}] em={em+1} {used_mode} cand_errs={len(cand_errs)} (best={len(best_errs)}, {time.time()-t0:.1f}s)",
                    flush=True,
                )
                if len(cand_errs) < len(best_errs):
                    best_work_g = cand_g
                    best_A_kg = cand_A_kg
                    best_errs = cand_errs
                    stall_cnt = 0
                else:
                    stall_cnt += 1

    print(f"[OPEN {pool}] stayed at {Md0}x{Mh0} after {time.time()-t0:.1f}s", flush=True)


def main():
    base = Path(sys.argv[1])
    pools = [p.strip() for p in sys.argv[2].split(",") if p.strip() and p.strip() != "1061"]
    for p in pools:
        solve_pool_lp_uint8(base, p)


if __name__ == "__main__":
    main()
