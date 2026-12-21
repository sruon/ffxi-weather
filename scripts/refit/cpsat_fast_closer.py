"""
Warm-started multi-round global CP-SAT closer and q-aware cell-flip repairer.
"""
import os
for _ev in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_ev] = "1"

from collections import defaultdict
import json
import sys
import time
from pathlib import Path
from typing import Any
import itertools
import numpy as np
from ortools.sat.python import cp_model
from scipy.optimize import minimize

HERE = Path(__file__).resolve().parent
R6 = HERE
R5 = HERE
for _p in (str(HERE), str(R6), str(R5)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from cpsat_packer import FastRollProblem, full_verify_Aint
from complete_2d_solver import build_B_occ_csr, load_dats
from boosted_2d_solver import eval_exact_float_errors
from regional_b1_solver import basis_1d_b1_any, eval_traj_metrics
from anchored_b1_solver import load_v5_with_sources
from gap_bridge_solver import EXTRA_PG, bridge_all_gaps_fast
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


def fit_b1_balanced_u8_warm(
    grows: list[tuple[int, int, int]],
    Md: int,
    Mh: int,
    ws: list[int],
    w2k: dict[int, int],
    gd: dict,
    S,
    trusted_ranks: set[int],
    prev_A_kg: np.ndarray | None,
) -> tuple[np.ndarray, int]:
    if prev_A_kg is None or os.environ.get("FULL_FIT") == "1":
        return fit_b1_balanced_u8(grows, Md, Mh, ws, w2k, gd, S, trusted_ranks=trusted_ranks)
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
        if r2 in trusted_ranks:
            base_rw[idx] = 16.0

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
        gA_kg = (BT @ (gRp * dRp)).T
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
    x = np.clip(prev_A_kg.ravel().copy(), 0.0, 2.55)
    x = minimize(fg, x, args=(0.0018, 0.0004, 0.0004, 0.00004), jac=True, bounds=bnds, method="L-BFGS-B", options={"maxiter": 140}).x
    best_A = x.reshape(K, n_grid).copy()
    best_err, _, _ = eval_exact_float_errors(best_A, B_occ, K, pair_s, qs, rks, gms)
    if best_err == 0:
        return best_A, 0

    for tc, mlo, mhi, mit, mult in [
        (0.00080, 0.000200, 0.000200, 140, 6.0),
        (0.00040, 0.000090, 0.000090, 150, 6.8),
        (0.00018, 0.000035, 0.000035, 160, 7.5),
        (0.00008, 0.000012, 0.000014, 170, 8.5),
        (0.00003, 0.000004, 0.000005, 180, 10.0),
    ]:
        _, bad_cur, _ = eval_exact_float_errors(x.reshape(K, n_grid), B_occ, K, pair_s, qs, rks, gms)
        if len(bad_cur) == 0:
            return x.reshape(K, n_grid).copy(), 0
        rw[:] = np.maximum(base_rw, 0.60 * rw)
        rw[bad_cur] = np.minimum(500_000.0, rw[bad_cur] * mult + 40.0)
        x = minimize(fg, x, args=(tc, mlo, mhi, 0.0), jac=True, bounds=bnds, method="L-BFGS-B", options={"maxiter": mit}).x
        e_now, _, _ = eval_exact_float_errors(x.reshape(K, n_grid), B_occ, K, pair_s, qs, rks, gms)
        if e_now < best_err:
            best_err = e_now
            best_A = x.reshape(K, n_grid).copy()
        if best_err == 0:
            return best_A, 0
    return best_A, best_err


def expose_min_untrusted_conflicts_cpsat(
    P: FastRollProblem,
    a_3d: np.ndarray,
    pset: list[int],
    is_tr: np.ndarray,
    knot_to_rows: list[np.ndarray],
    halo: int = 0,
    radius: int = 255,
    seconds: float = 4.0,
) -> tuple[np.ndarray, np.ndarray] | None:
    """Exact local CP-SAT over the knots of `pset` (plus optional `halo`):
    HARD-enforces `pset` and every trusted `v6`/`EXTRA` roll touching those knots,
    while allowing untrusted gap rolls touching those knots to violate at heavy penalty
    `10000 * b_i + L1(delta_A)`. Exposes the exact minimum conflicting untrusted rolls across ALL 6 years."""
    raw_knots = sorted({int(nd) for ix in pset for nd in P.node[int(ix)][P.co[int(ix)] > 0]})
    if not raw_knots:
        return None
    k = P.K
    if halo > 0:
        ds, hs = np.divmod(raw_knots, P.Mh)
        knots = sorted({
            int(((d + u) % P.Md) * P.Mh + ((h + v) % P.Mh))
            for d, h in zip(ds, hs)
            for u in range(-halo, halo + 1)
            for v in range(-halo, halo + 1)
        })
    else:
        knots = raw_knots
    chunks = [knot_to_rows[nd] for nd in knots if len(knot_to_rows[nd])]
    if not chunks:
        return None
    rows = np.unique(np.concatenate(chunks))
    pset_s = {int(x) for x in pset}

    ar = a_3d.reshape(-1, k)
    lo = ar.copy()
    hi = ar.copy()
    lo[knots] = np.maximum(0, ar[knots] - radius)
    hi[knots] = np.minimum(255, ar[knots] + radius)

    model = cp_model.CpModel()
    var: dict[tuple[int, int], Any] = {}
    obj_terms = []

    def v(n: int, j: int):
        if lo[n, j] == hi[n, j]:
            return int(lo[n, j])
        key = (n, j)
        x = var.get(key)
        if x is None:
            cur_v = int(ar[n, j])
            x = model.new_int_var(int(lo[n, j]), int(hi[n, j]), "")
            model.add_hint(x, cur_v)
            d_var = model.new_int_var(0, 255, "")
            model.add(d_var >= x - cur_v)
            model.add(d_var >= cur_v - x)
            obj_terms.append(d_var)
            var[key] = x
        return x

    for i_raw in rows:
        i = int(i_raw)
        hard_row = (i in pset_s) or bool(is_tr[i])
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
            if hard_row:
                return None
            b_imp = model.new_bool_var("")
            model.add(b_imp == 1)
            obj_terms.append(10000 * b_imp)
            continue
        fixed = g & (smin >= 0)
        fixed[y] = True
        maybe = np.flatnonzero(g & (~fixed) & (smax >= 0))
        if len(maybe) > 7:
            if hard_row:
                return None
            continue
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
        b_viol = None
        if not hard_row:
            b_viol = model.new_bool_var("")
            cur_raw = cs @ ar[ns]
            cur_act = (128 * cur_raw) >= (5 * cur_raw.sum())
            cur_eff = np.where(cur_act & g, cur_raw, 0)
            cur_tot = int(cur_eff.sum())
            cur_cum = np.cumsum(cur_eff)
            cur_lo = 0 if y == 0 else 100000 * int(cur_cum[y - 1])
            cur_hi = 100000 * int(cur_cum[y])
            cur_bad = (cur_tot <= 0) or (q * cur_tot < cur_lo) or (q * cur_tot >= cur_hi)
            model.add_hint(b_viol, 1 if cur_bad else 0)
            obj_terms.append(10000 * b_viol)

        raw = [sum(int(c) * v(int(n), j) for n, c in zip(ns, cs) if c) for j in range(k)]
        tot_raw = sum(raw)
        cond: dict[int, Any] = {}
        for bits, f, b in pending:
            nz = np.abs(f[f != 0])
            if len(nz) == 0:
                if 0 < b:
                    if hard_row:
                        return None
                    model.add(b_viol == 1)
                continue
            g_f = int(np.gcd.reduce(nz))
            b_sc = -((-b) // g_f) if b > 0 else 0
            rc = model.add(sum(int(c // g_f) * x for c, x in zip(f, raw) if c) >= b_sc)
            enf = [] if hard_row else [~b_viol]
            if bits is not None and len(bits) > 0:
                for j_m, on_m in zip(maybe, bits):
                    jm = int(j_m)
                    if jm not in cond:
                        z = model.new_bool_var("")
                        model.add(128 * raw[jm] >= 5 * tot_raw).only_enforce_if(z)
                        model.add(128 * raw[jm] <= 5 * tot_raw - 1).only_enforce_if(~z)
                        cond[jm] = z
                    enf.append(cond[jm] if on_m else ~cond[jm])
            if enf:
                rc.only_enforce_if(enf)

    if obj_terms:
        model.minimize(sum(obj_terms))
    s = cp_model.CpSolver()
    s.parameters.num_search_workers = 1
    s.parameters.max_time_in_seconds = seconds
    st = s.solve(model)
    if st not in (cp_model.FEASIBLE, cp_model.OPTIMAL):
        return None
    res = ar.copy()
    for (n_i, j_i), x_v in var.items():
        res[n_i, j_i] = int(s.value(x_v))
    res_3d = remove_ties_u8(P, res.reshape(a_3d.shape))
    bad_out, _ = decision_bad_and_active(P, res_3d)
    return res_3d, bad_out


def try_global_cpsat_and_verify(
    P: FastRollProblem,
    u8_in: np.ndarray,
    anc_u8: np.ndarray,
    is_tr: np.ndarray,
    ws: list[int],
    dur: dict,
    gd: dict,
    b_r: int,
    b_w: int,
    l_r: int,
    v6_rows: list,
    dats: dict,
    zones: list[int],
    S,
) -> tuple[np.ndarray | None, np.ndarray, np.ndarray]:
    sol_0, pol_u8, pol_bad = try_close_u8_deep(
        P, u8_in, decision_bad_and_active(P, u8_in)[1], is_tr, anc_u8,
        ws, dur, gd, b_r, b_w, l_r, v6_rows, dats, zones, S, deep=True,
    )
    if sol_0 is not None:
        return sol_0, pol_u8, pol_bad
    if len(pol_bad) <= 16:
        cp_u8, cp_cnt = cpsat_repair_soft(P, pol_u8, cap=255, radius=255, rounds=26, sec_per_step=6.0, l1_anchor_3d=pol_u8)
        cp_u8 = remove_ties_u8(P, cp_u8)
        cp_bad, cp_act = decision_bad_and_active(P, cp_u8)
        if len(cp_bad) == 0 and full_verify_Aint(cp_u8, ws, dur, gd, b_r, b_w, l_r, v6_rows, dats, zones, S):
            return cp_u8, cp_u8, cp_bad
        if len(cp_bad) < len(pol_bad):
            sol_1, cp_u82, cp_bad2 = try_close_u8_deep(
                P, cp_u8, cp_act, is_tr, anc_u8, ws, dur, gd, b_r, b_w, l_r, v6_rows, dats, zones, S, deep=True
            )
            if sol_1 is not None:
                return sol_1, cp_u82, cp_bad2
            pol_u8, pol_bad = cp_u82, cp_bad2
    return None, pol_u8, pol_bad


def run_fast_closer(base: Path, pad_offset: int = 0) -> None:
    pool = os.environ.get("POOL_ID", "1025")
    rolls_rel = os.environ.get("ROLLS_DIR", "rolls/current")
    out_dir = base / "witnesses/staged"
    t0 = time.time()
    S = np.load(base / "stream/mt19937_4357.npy", mmap_mode="r")
    gv5 = json.loads((base / "meta/gates.json").read_bytes()) | {"1022": {"8": [0, 1, 2, 8], "12": [2]}}
    pg = json.loads((base / "meta/pool_groups.json").read_bytes()) | EXTRA_PG
    dats = load_dats(base)
    extra_anchors = {
        int(k): (int(v[0]), int(v[1]))
        for k, v in json.loads((base / "meta/extra_checks.json").read_bytes()).get(pool, {}).items()
    }
    A0, ws, sol0 = load_release_table(base, pool)
    Md_try, K = int(A0.shape[0]), len(ws)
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
    rf_p = base / f"{rolls_rel}/{pool}.txt"
    if not rf_p.exists():
        rf_p = base / f"rolls/boat/{pool}.txt"
    v6_full = load_v5_with_sources(rf_p)
    v6_rows = [(t, w, r) for t, _, w, r, _, _ in v6_full if t < 3110400]
    trusted = {r: (t, w) for t, w, r in v6_rows} | extra_anchors
    tr_set = set(trusted.keys())

    if (out_dir / f"standalone_b1_{pool}.npz").exists():
        z_ex = np.load(out_dir / f"standalone_b1_{pool}.npz")
        s_ex = json.loads((out_dir / f"standalone_b1_{pool}.json").read_bytes())
        a_ex = z_ex["A_int"].astype(np.int64)
        if full_verify_Aint(a_ex, ws, dur, gd, int(s_ex["boot_roll"]), int(s_ex["boot_weather"]), int(s_ex["last_r"]), v6_rows, dats, zones, S):
            g_ex = {r: (t, w) for t, w, r in generate_region_schedule_t0(a_ex.tolist(), ws, dur, gd, int(s_ex["boot_roll"]), int(s_ex["boot_weather"]))}
            if all(g_ex.get(rk) == tw for rk, tw in extra_anchors.items()):
                print(f"[SKIP {pool}] already exact on {rolls_rel}!", flush=True)
                return

    orig_traj = generate_region_schedule_t0(A0.tolist(), ws, dur, gd, int(sol0["boot_roll"]), int(sol0["boot_weather"]))
    Ai = A0.astype(np.int64)
    A_kg_init = np.transpose(np.maximum(Ai.astype(np.float64), 0.05), (2, 0, 1)).reshape(K, Md_try * 24)
    m0 = dict(meta, start=orig_traj[0][2], last=orig_traj[-1][2], end_cands=[orig_traj[-1][2], orig_traj[-1][2]])
    b0, g0, vm0, bad_tr0, _, _ = eval_traj_metrics(orig_traj, S, m0, gd, {"v5": trusted}, dats, zones)
    r0_b = orig_traj[0][2]
    err_idx = sorted(set(b0) | set(g0) | {r - r0_b for r in bad_tr0 if 0 <= r - r0_b < len(orig_traj)} | {len(orig_traj) - 1 for r in bad_tr0 if r >= r0_b + len(orig_traj)})
    s_g = None
    for pad_try in (2, 4, 7, 12):
        cand_g = rebridge_around_errors_wide(orig_traj, err_idx, A_kg_init, Md_try, 24, S, m0, ws, w2k, gd, trusted, dats, zones, pad_days=pad_try, beam_cap=1200)
        mc = dict(meta, start=cand_g[0][2], last=cand_g[-1][2], end_cands=[cand_g[-1][2], cand_g[-1][2]])
        bc, gc, vmc, _, bdc, _ = eval_traj_metrics(cand_g, S, mc, gd, {"v5": trusted}, dats, zones)
        if not (bc or gc or vmc["v5"] != 0 or bdc):
            s_g = cand_g
            break
    if s_g is None:
        s_g = bridge_all_gaps_fast(pool, orig_traj, S, meta, gd, trusted, dats, zones, is_1d_day=False)

    P0 = FastRollProblem(Md_try, 24, K, ws, gd, s_g, S)
    is_tr0 = np.array([r in trusted for _, _, r in s_g[1:]], dtype=bool)
    best_u8 = run_byte_lines_trusted(P0, Ai, is_tr0, sweeps=85, seed=1701 + pad_offset)
    best_bad, _ = decision_bad_and_active(P0, best_u8)
    best_traj = list(s_g)
    anc_u8 = best_u8.copy()
    print(f"[FAST-1025 pad_off={pad_offset}] start u8_bad={len(best_bad)} ({time.time()-t0:.1f}s)", flush=True)

    def maybe_save(sol_u8: np.ndarray, traj_ref: list) -> bool:
        b_r, b_w, l_r = traj_ref[0][2], traj_ref[0][1], traj_ref[-1][2]
        if not full_verify_Aint(sol_u8, ws, dur, gd, b_r, b_w, l_r, v6_rows, dats, zones, S):
            return False
        g_chk = {r: (t, w) for t, w, r in generate_region_schedule_t0(sol_u8.tolist(), ws, dur, gd, b_r, b_w)}
        if not all(g_chk.get(rk) == tw for rk, tw in extra_anchors.items()):
            return False
        save_verified_uint8(out_dir, pool, sol_u8, ws, sol0, b_r, b_w, l_r, {"solver_source": f"fast_{pool}_live", "rolls_source": rolls_rel})
        print(f"[SOLVED {pool}!] {Md_try}x24 ({Md_try*24*K}B, max={int(sol_u8.max())}, EXTRA={len(extra_anchors)}/{len(extra_anchors)}, {time.time()-t0:.1f}s)!", flush=True)
        return True

    ckpt_env = os.environ.get("LOAD_CKPT", "").strip()
    if ckpt_env and (base / "witnesses" / ckpt_env).exists():
        ck = np.load(base / "witnesses" / ckpt_env)
        best_traj = [(int(t), int(w), int(r)) for t, w, r in ck["traj"]]
        best_u8 = ck["u8"].astype(np.int64)
        P_ck = FastRollProblem(Md_try, 24, K, ws, gd, best_traj, S)
        best_bad, _ = decision_bad_and_active(P_ck, best_u8)
        anc_u8 = best_u8.copy()
        s_em_max = 0
        print(f"[FAST-1025 RESUME {ckpt_env}] loaded u8_bad={len(best_bad)} ({time.time()-t0:.1f}s)", flush=True)
    else:
        s_em_max = 18

    prev_A_kg = None
    stall_s = 0
    for s_em in range(s_em_max):
        if (out_dir / f"standalone_b1_{pool}.npz").exists() and os.environ.get("CHECK_CONCURRENT") == "1":
            print(f"[SKIP {pool}] solved concurrently!", flush=True)
            return
        A_kg_s, _ = fit_b1_balanced_u8_warm(s_g, Md_try, 24, ws, w2k, gd, S, tr_set, prev_A_kg)
        prev_A_kg = A_kg_s
        f_errs = find_err_indices_in_grows(s_g, A_kg_s, Md_try, 24, K, ws, w2k, gd, S)
        P_s = FastRollProblem(Md_try, 24, K, ws, gd, s_g, S)
        is_tr_s = np.array([r in trusted for _, _, r in s_g[1:]], dtype=bool)
        u8_q, bd_q, _ = quantize_Akg_to_u8(P_s, A_kg_s, Md_try, 24, K, is_tr_s, prev_u8=(best_u8 if s_em >= 1 else None))
        print(f"  [FAST-1025 off={pad_offset}] s_em={s_em} f_err={len(f_errs)} -> u8_bad={len(bd_q)} (best={len(best_bad)}, {time.time()-t0:.1f}s)", flush=True)
        if len(bd_q) < len(best_bad):
            best_traj, best_u8, best_bad = list(s_g), u8_q, bd_q
            stall_s = 0
        else:
            stall_s += 1
        if len(bd_q) <= 24 or len(f_errs) <= 28:
            sol_q, u8_q2, bd_q2 = try_global_cpsat_and_verify(
                P_s, u8_q, anc_u8, is_tr_s, ws, dur, gd, s_g[0][2], s_g[0][1], s_g[-1][2], v6_rows, dats, zones, S
            )
            print(f"    [FAST-1025 off={pad_offset}] s_em={s_em} deep_u8_polish -> {len(bd_q2)} ({time.time()-t0:.1f}s)", flush=True)
            if sol_q is not None and maybe_save(sol_q, s_g):
                return
            if len(bd_q2) < len(best_bad):
                best_traj, best_u8, best_bad = list(s_g), u8_q2, bd_q2
                stall_s = 0
                np.savez_compressed(
                    base / f"witnesses/_ckpt_{pool}_off{pad_offset}.npz",
                    u8=best_u8.astype(np.uint8),
                    traj=np.array(best_traj, dtype=np.int64),
                )
        if len(best_bad) == 0 or ((s_em >= 2 or len(f_errs) <= 25) and (len(f_errs) <= 12 or len(best_bad) <= 10)) or stall_s >= 5:
            break
        ms = dict(meta, start=s_g[0][2], last=s_g[-1][2], end_cands=[s_g[-1][2], s_g[-1][2]])
        pad_s = (2, 3, 4, 5, 2, 4)[(s_em + pad_offset) % 6]
        bcap_s = 260 if len(f_errs) > 90 else 800
        nxt_g = rebridge_around_errors_wide(
            s_g, f_errs, A_kg_s, Md_try, 24, S, ms, ws, w2k, gd, trusted, dats, zones, pad_days=pad_s, beam_cap=bcap_s
        )
        bs, gs, vms, _, bds, _ = eval_traj_metrics(nxt_g, S, ms, gd, {"v5": trusted}, dats, zones)
        if bs or gs or vms["v5"] != 0 or bds or nxt_g == s_g:
            break
        s_g = nxt_g

    # Endgame with Global CP-SAT + Exact FastIntTableScorer SideB + Short-Pad SideA!
    forbid_tw: dict[int, set[tuple[int, int]]] = defaultdict(set)
    forbid_w: dict[int, set[int]] = defaultdict(set)
    accum_hard_fw: dict[int, set[int]] = defaultdict(set)
    side_a_pivots: set[tuple[int, int]] = set()

    for em in range(30):
        if (out_dir / f"standalone_b1_{pool}.npz").exists() and os.environ.get("CHECK_CONCURRENT") == "1":
            print(f"[SKIP {pool}] solved concurrently!", flush=True)
            return
        P_best = FastRollProblem(Md_try, 24, K, ws, gd, best_traj, S)
        is_tr_best = np.array([r in trusted for _, _, r in best_traj[1:]], dtype=bool)
        b_r, b_w, l_r = best_traj[0][2], best_traj[0][1], best_traj[-1][2]
        meta_c = dict(meta, start=b_r, last=l_r, end_cands=[l_r, l_r])

        sol_g, pol_u8, pol_bad = try_global_cpsat_and_verify(
            P_best, best_u8, anc_u8, is_tr_best, ws, dur, gd, b_r, b_w, l_r, v6_rows, dats, zones, S
        )
        if sol_g is not None and maybe_save(sol_g, best_traj):
            return
        if len(pol_bad) < len(best_bad):
            best_u8, best_bad = pol_u8, pol_bad
            np.savez_compressed(
                base / f"witnesses/_ckpt_{pool}_off{pad_offset}.npz",
                u8=best_u8.astype(np.uint8),
                traj=np.array(best_traj, dtype=np.int64),
            )
            print(f"  [FAST-1025] em={em} global_cpsat_polish -> {len(best_bad)} ({time.time()-t0:.1f}s)", flush=True)

        A_kg_w, f_err_w = fit_b1_warm_box255(best_traj, Md_try, 24, ws, w2k, gd, S, tr_set, best_u8)
        a_w_u8 = np.clip(np.rint(64.0 * np.transpose(A_kg_w.reshape(K, Md_try, 24), (1, 2, 0))), 0, 255).astype(np.int64)
        u8_w = run_byte_lines_trusted(P_best, a_w_u8, is_tr_best, sweeps=95, seed=7700 + em)
        bad_w, _ = decision_bad_and_active(P_best, u8_w)
        if len(bad_w) < len(best_bad):
            sol_w, u8_w2, bad_w2 = try_global_cpsat_and_verify(
                P_best, u8_w, anc_u8, is_tr_best, ws, dur, gd, b_r, b_w, l_r, v6_rows, dats, zones, S
            )
            if sol_w is not None and maybe_save(sol_w, best_traj):
                return
            best_u8, best_bad = u8_w2, bad_w2
            print(f"  [FAST-1025] em={em} warm_lbfgs(f={f_err_w}) -> {len(best_bad)} ({time.time()-t0:.1f}s)", flush=True)

        progressed = False
        # 1. Exact q_r-aware SideB Single-Pin + Multi-Pin using FastIntTableScorer (`surgical_interval_pass`)!
        pin_sets = [list(best_bad)] if len(best_bad) >= 2 else []
        pin_sets.extend([[int(ix)] for ix in best_bad])
        k2r_tmp = build_knot_index(P_best)
        for pset in pin_sets:
            is_tr_pin = is_tr_best.copy()
            for ix_p in pset:
                is_tr_pin[int(ix_p)] = True
            u8_pin = run_byte_lines_trusted(P_best, best_u8, is_tr_pin, sweeps=110, seed=4100 + em * 31 + pset[0] % 503)
            pin_bad, _ = decision_bad_and_active(P_best, u8_pin)
            if len(pset) <= 3 and len(set(pset) & set(int(x) for x in pin_bad)) > 0:
                for halo_try, rad_try in ((0, 255), (1, 160), (2, 90)):
                    got_exp = expose_min_untrusted_conflicts_cpsat(
                        P_best, best_u8, pset, is_tr_best, k2r_tmp, halo=halo_try, radius=rad_try, seconds=4.5
                    )
                    if got_exp is not None:
                        u8_exp, bad_exp = got_exp
                        if len(set(pset) - set(int(x) for x in bad_exp)) > 0 and len(bad_exp) <= len(best_bad) + 8:
                            u8_pin, pin_bad = u8_exp, bad_exp
                            break
            fixed_cnt = len(set(pset) - set(int(x) for x in pin_bad))
            if fixed_cnt == 0 or int(is_tr_best[pin_bad].sum()) > 0 or len(pin_bad) > len(best_bad) + 8:
                continue
            nb_fw: dict[int, set[int]] = defaultdict(set)
            nb_targs: list[int] = []
            for j_nb in pin_bad:
                ji = int(j_nb)
                _, w_nb, r_nb = best_traj[ji + 1]
                _, wp_nb, rp_nb = best_traj[ji]
                if r_nb not in trusted:
                    nb_fw[r_nb].add(w_nb)
                    nb_targs.append(ji + 1)
                elif rp_nb not in trusted:
                    nb_fw[rp_nb].add(wp_nb)
                    nb_targs.append(ji)
            if not nb_targs:
                continue
            for pad_b in (3, 6, 14, 32):
                cand_b, n_sp_b, _ = surgical_interval_pass(
                    best_traj, nb_targs, u8_pin, S, meta_c, ws, w2k, dur, gd,
                    trusted, distinct_dats, forbid_tw, None, pad_d=pad_b,
                    max_delta_per_interval=36, require_changed=True, beam_cap=1250,
                    forbid_w=forbid_w, hard_forbid_w=nb_fw,
                )
                if n_sp_b == 0:
                    continue
                mb = dict(meta, start=cand_b[0][2], last=cand_b[-1][2], end_cands=[cand_b[-1][2], cand_b[-1][2]])
                bb, gb, vmb, _, bdb, _ = eval_traj_metrics(cand_b, S, mb, gd, {"v5": trusted}, dats, zones)
                if bb or gb or vmb["v5"] != 0 or bdb:
                    continue
                P_b = FastRollProblem(Md_try, 24, K, ws, gd, cand_b, S)
                is_tr_b = np.array([r in trusted for _, _, r in cand_b[1:]], dtype=bool)
                u8_b0 = run_byte_lines_trusted(P_b, u8_pin, is_tr_b, sweeps=95, seed=4500 + pad_b)
                bad_b0, _ = decision_bad_and_active(P_b, u8_b0)
                if len(bad_b0) < len(best_bad) or len(bad_b0) <= 3:
                    sol_b, u8_bf, bad_bf = try_global_cpsat_and_verify(
                        P_b, u8_b0, anc_u8, is_tr_b, ws, dur, gd, cand_b[0][2], cand_b[0][1], cand_b[-1][2], v6_rows, dats, zones, S
                    )
                    if sol_b is not None and maybe_save(sol_b, cand_b):
                        return
                    u8_b0, bad_b0 = u8_bf, bad_bf
                if len(bad_b0) < len(best_bad):
                    print(f"  [FAST-1025] em={em} Exact-SideB(n={len(pset)}, pad={pad_b}) -> {len(bad_b0)} ({time.time()-t0:.1f}s)", flush=True)
                    best_traj, best_u8, best_bad = cand_b, u8_b0, bad_b0
                    progressed = True
                    break
            if progressed:
                break
        if progressed:
            continue

        # 2. Short-pad SideA multi-island + per-error + sideways pivot
        saved_sw = None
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
            if hard_fw is None:
                continue
            for pad_a in (3, 6, 12, 24, 44):
                cand_a, n_sp_a, _ = surgical_interval_pass(
                    best_traj, [targ_i], best_u8, S, meta_c, ws, w2k, dur, gd,
                    trusted, distinct_dats, forbid_tw, None, pad_d=pad_a,
                    max_delta_per_interval=40, require_changed=True, beam_cap=1250,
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
                u8_a = run_byte_lines_trusted(P_a, best_u8, is_tr_a, sweeps=95, seed=3100 + pad_a)
                bad_a, _ = decision_bad_and_active(P_a, u8_a)
                if len(bad_a) < len(best_bad) or len(bad_a) <= 3:
                    sol_a, u8_af, bad_af = try_global_cpsat_and_verify(
                        P_a, u8_a, anc_u8, is_tr_a, ws, dur, gd, cand_a[0][2], cand_a[0][1], cand_a[-1][2], v6_rows, dats, zones, S
                    )
                    if sol_a is not None and maybe_save(sol_a, cand_a):
                        return
                    u8_a, bad_a = u8_af, bad_af
                if len(bad_a) < len(best_bad):
                    print(f"  [FAST-1025] em={em} SideA r={piv_key[0]} w={piv_key[1]} pad={pad_a} -> {len(bad_a)} ({time.time()-t0:.1f}s)", flush=True)
                    forbid_w[piv_key[0]].add(piv_key[1])
                    accum_hard_fw[piv_key[0]].add(piv_key[1])
                    best_traj, best_u8, best_bad = cand_a, u8_a, bad_a
                    progressed = True
                    break
                if piv_key not in side_a_pivots and len(bad_a) <= len(best_bad):
                    if saved_sw is None or len(bad_a) < len(saved_sw[3]):
                        saved_sw = (piv_key, cand_a, u8_a, bad_a)
            if progressed:
                break
        if progressed:
            continue
        if saved_sw is not None:
            piv_sw, cand_sw, u8_sw, bad_sw = saved_sw
            side_a_pivots.add(piv_sw)
            forbid_w[piv_sw[0]].add(piv_sw[1])
            accum_hard_fw[piv_sw[0]].add(piv_sw[1])
            print(f"  [FAST-1025] em={em} SideA-pivot r={piv_sw[0]} w={piv_sw[1]} -> {len(bad_sw)} ({time.time()-t0:.1f}s)", flush=True)
            best_traj, best_u8, best_bad = cand_sw, u8_sw, bad_sw
            continue
        break


if __name__ == "__main__":
    run_fast_closer(Path(sys.argv[1]), int(sys.argv[2]) if len(sys.argv) > 2 else 0)
