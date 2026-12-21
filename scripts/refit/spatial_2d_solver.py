"""
Local spatial knot refinement solver for high-density 2D weather tables.
"""
import json
import os
import sys
import time
from pathlib import Path
import numpy as np
from scipy import sparse as sp
from scipy.optimize import LinearConstraint, linprog, milp

HERE = Path(__file__).resolve().parent
ROOT = Path(os.environ["FFXI_WEATHER_WORK_ROOT"]) if "FFXI_WEATHER_WORK_ROOT" in os.environ else HERE.parents[1]
sys.path.insert(0, str(HERE))
from complete_2d_solver import (
    basis_1d_int,
    build_B_occ_csr,
    build_pairs_for_gates,
    fit_smooth_2d_guide,
    load_dats,
    load_pool_data,
    polish_and_quantize_vec,
)


def solve_spatial_contour_unlocked_2d(
    Md: int, Mh: int, K: int, kind: str,
    B_occ: sp.csr_matrix, occ_d: np.ndarray, occ_m: np.ndarray,
    ungated_sk: np.ndarray, obs_sk: np.ndarray,
    b_s: np.ndarray, b_gm: np.ndarray, b_rk: np.ndarray, b_qmin: np.ndarray, b_qmax: np.ndarray,
    R_guide: np.ndarray, err_states: set,
    lo_band: float = 0.016, hi_band: float = 0.068,
    max_bins: int = 175, time_limit: float = 30.0,
):
    S_occ = B_occ.shape[0]
    n_grid = Md * Mh
    n_A = K * n_grid
    c_cut = 10.0 / 256.0
    M_big = 3.2
    cut_eps = 2.0e-5
    nonneg_anchors = (kind == "B1")

    rs_g = np.maximum(1e-12, R_guide.sum(axis=1, keepdims=True))
    sh_g = R_guide / rs_g

    def_on = obs_sk | (sh_g > hi_band)
    def_off = (~obs_sk) & (sh_g < lo_band)
    in_band = ungated_sk & (~def_on) & (~def_off)

    b_ulo = b_qmin / 100000.0
    b_uhi = b_qmax / 100000.0
    ks_row = np.arange(K)[None, :]

    on_b = b_gm & def_on[b_s]
    band_b = b_gm & in_band[b_s]
    Rg_b = R_guide[b_s]

    use_lo = np.where(ks_row < b_rk[:, None], on_b | band_b, on_b)
    lhs_lo_g = np.where(use_lo, ((ks_row < b_rk[:, None]).astype(np.float64) - b_ulo[:, None]) * Rg_b, 0.0).sum(axis=1)
    has_lt_lo = (use_lo & (ks_row < b_rk[:, None])).any(axis=1)

    use_hi = np.where(ks_row <= b_rk[:, None], on_b, on_b | band_b)
    lhs_hi_g = np.where(use_hi, (b_uhi[:, None] - (ks_row <= b_rk[:, None]).astype(np.float64)) * Rg_b, 0.0).sum(axis=1)

    touches_band = band_b.any(axis=1)
    edge_b = touches_band & ((has_lt_lo & (lhs_lo_g > -0.0012)) | (lhs_hi_g > -0.0012))

    # Compute circular spline distance from every occupied state `s` to the nearest `err_state`!
    err_list = sorted(err_states)
    if err_list:
        ed = occ_d[err_list][None, :]  # (1, E)
        em = occ_m[err_list][None, :]
        dd = np.abs(occ_d[:, None] - ed)
        dd = np.minimum(dd, 360 - dd) / (360.0 / Md)
        dm = np.abs(occ_m[:, None] - em)
        dm = np.minimum(dm, 1440 - dm) / (1440.0 / Mh)
        knot_dist = np.maximum(dd, dm).min(axis=1)  # L_inf distance in knot cells!
    else:
        knot_dist = np.zeros(S_occ, dtype=np.float64)

    rad_cells = 2.05 if kind == "CR3" else 1.25
    near_err_s = knot_dist <= rad_cells

    err_arr = np.zeros(S_occ, dtype=bool)
    for s in err_list:
        err_arr[s] = True

    cand_bin_sk = np.zeros((S_occ, K), dtype=bool)
    far_lock_sk = np.zeros((S_occ, K), dtype=bool)

    for bi in np.flatnonzero(edge_b):
        s_v = int(b_s[bi])
        if near_err_s[s_v]:
            for k_v in range(K):
                if band_b[bi, k_v]:
                    cand_bin_sk[s_v, k_v] = True
        else:
            # Far from any guide error: lock `band_b` weathers at state `s_v` to `R_guide`'s already-working cutoff sign!
            for k_v in range(K):
                if band_b[bi, k_v]:
                    far_lock_sk[s_v, k_v] = True

    # Ensure explicit guide-error states unlock `[0.003, 0.11]`
    cand_bin_sk |= (err_arr[:, None] & ungated_sk & (~obs_sk) & (sh_g >= 0.003) & (sh_g <= 0.11))

    # If still > max_bins, prioritize smallest `knot_dist` + closest to `10/256`!
    cand_locs = np.argwhere(cand_bin_sk)
    if len(cand_locs) > max_bins:
        prio = knot_dist[cand_locs[:, 0]] + 4.0 * np.abs(sh_g[cand_locs[:, 0], cand_locs[:, 1]] - c_cut)
        order = np.argsort(prio)
        keep = cand_locs[order[:max_bins]]
        drop = cand_locs[order[max_bins:]]
        cand_bin_sk[:] = False
        cand_bin_sk[keep[:, 0], keep[:, 1]] = True
        far_lock_sk[drop[:, 0], drop[:, 1]] = True

    # Apply `far_lock_sk` to `def_on` / `def_off` using `R_guide`'s sign!
    far_lock_sk &= (~cand_bin_sk)
    def_on = (def_on | (far_lock_sk & (sh_g >= c_cut))) & (~cand_bin_sk)
    def_off = (def_off | (far_lock_sk & (sh_g < c_cut))) & (~cand_bin_sk)
    env_band = ungated_sk & (~def_on) & (~def_off) & (~cand_bin_sk)

    bin_locs = np.argwhere(cand_bin_sk)
    bin_map = {(int(s_i), int(k_i)): idx for idx, (s_i, k_i) in enumerate(bin_locs)}
    n_bin = len(bin_map)
    n_tot = n_A + 2 * n_bin

    B_diag = sp.block_diag([B_occ] * K, format="csr")
    B_sum = sp.hstack([B_occ] * K, format="csr")
    M_cut_unsigned = (B_diag - c_cut * sp.vstack([B_sum] * K, format="csr")).tocsr()

    M_nn = -B_diag
    rhs_nn = np.zeros(K * S_occ)
    M_sum = sp.vstack([-B_sum, B_sum], format="csr")
    rhs_sum = np.concatenate([np.full(S_occ, -1.0), np.full(S_occ, 3.0)])

    locked_ks = (ungated_sk & (def_on | def_off)).T.ravel()
    sgn_locked = np.where(def_on.T.ravel()[locked_ks], -1.0, 1.0)
    M_cut_locked = sp.diags(sgn_locked) @ (M_cut_unsigned[locked_ks])
    rhs_cut_locked = np.full(M_cut_locked.shape[0], -cut_eps)

    has_bin_s = cand_bin_sk.any(axis=1)
    env_b_sel = ~has_bin_s[b_s]

    bs_e, bgm_e, brk_e = b_s[env_b_sel], b_gm[env_b_sel], b_rk[env_b_sel]
    bulo_e, buhi_e = b_ulo[env_b_sel], b_uhi[env_b_sel]
    on_e = bgm_e & def_on[bs_e]
    eb_e = bgm_e & env_band[bs_e]

    use_lo_e = np.where(ks_row < brk_e[:, None], on_e | eb_e, on_e)
    has_lt_e = (use_lo_e & (ks_row < brk_e[:, None])).any(axis=1)
    s_lo_e = bs_e[has_lt_e]
    C_lo_e = np.where(use_lo_e[has_lt_e], (ks_row < brk_e[has_lt_e, None]).astype(np.float64) - bulo_e[has_lt_e, None], 0.0)
    rhs_lo_e = np.where(bulo_e[has_lt_e] > 0.0, -2.0e-6, 0.0)

    use_hi_e = np.where(ks_row <= brk_e[:, None], on_e, on_e | eb_e)
    C_hi_e = np.where(use_hi_e, buhi_e[:, None] - (ks_row <= brk_e[:, None]).astype(np.float64), 0.0)
    rhs_hi_e = np.full(len(bs_e), -3.0e-6)

    s_br_e = np.concatenate([s_lo_e, bs_e])
    C_br_e = np.vstack([C_lo_e, C_hi_e])
    rhs_br_e = np.concatenate([rhs_lo_e, rhs_hi_e])
    B_sub_e = B_occ[s_br_e]
    M_br_env = sp.hstack([sp.diags(C_br_e[:, k]) @ B_sub_e for k in range(K)], format="csr")

    M_vec_A = sp.vstack([M_nn, M_sum, M_cut_locked, M_br_env], format="csc")
    ub_vec = np.concatenate([rhs_nn, rhs_sum, rhs_cut_locked, rhs_br_e])

    if n_bin == 0:
        lo_A = 0.0 if nonneg_anchors else -2.5
        res = linprog(np.zeros(n_A), A_ub=M_vec_A, b_ub=ub_vec, bounds=(lo_A, 3.5), method="highs")
        if not res.success:
            return False, None, None, int(res.status), 0, int(env_band.sum())
        A_kg = res.x.reshape(K, n_grid)
        R_occ = np.maximum(0.0, B_occ @ A_kg.T)
        win_mask = obs_sk | ((256.0 * R_occ) >= (10.0 * np.maximum(1e-12, R_occ.sum(axis=1, keepdims=True))))
        return True, A_kg, win_mask, 0, 0, int(env_band.sum())

    M_vec_full = sp.hstack([M_vec_A, sp.csc_matrix((M_vec_A.shape[0], 2 * n_bin))], format="csc")
    lb_vec = np.full(len(ub_vec), -np.inf)

    B_lil = B_occ.tocsr()
    ri, cj, vv, lb_l, ub_l = [], [], [], [], []
    rp = 0

    def add_row(ents, lo, hi):
        nonlocal rp
        for c, val in ents:
            if abs(val) > 1e-15:
                ri.append(rp); cj.append(c); vv.append(val)
        lb_l.append(lo); ub_l.append(hi); rp += 1

    def add_R_s(acc, s, k, sc):
        st, en = B_lil.indptr[s], B_lil.indptr[s + 1]
        cols, vals = B_lil.indices[st:en], B_lil.data[st:en]
        off = k * n_grid
        for g_c, v in zip(cols, vals):
            col = off + int(g_c)
            acc[col] = acc.get(col, 0.0) + sc * float(v)

    for (s, k), bidx in bin_map.items():
        w_col, z_col = n_A + bidx, n_A + n_bin + bidx
        add_row([(w_col, 1.0), (z_col, -M_big)], -np.inf, 0.0)
        acc = {w_col: 1.0}; add_R_s(acc, s, k, -1.0)
        add_row(acc.items(), -np.inf, 0.0)
        acc = {w_col: 1.0, z_col: -M_big}; add_R_s(acc, s, k, -1.0)
        add_row(acc.items(), -M_big, np.inf)
        acc = {z_col: -M_big}; add_R_s(acc, s, k, 1.0)
        for j in range(K):
            add_R_s(acc, s, j, -c_cut)
        add_row(acc.items(), cut_eps - M_big, np.inf)
        acc = {z_col: -M_big}; add_R_s(acc, s, k, 1.0)
        for j in range(K):
            add_R_s(acc, s, j, -c_cut)
        add_row(acc.items(), -np.inf, -cut_eps)

    for bi in np.flatnonzero(has_bin_s[b_s]):
        s = int(b_s[bi])
        gm, rk = b_gm[bi], int(b_rk[bi])
        q_min, q_max = float(b_qmin[bi]), float(b_qmax[bi])
        if any(gm[j] for j in range(rk)):
            acc = {}
            for j in range(K):
                if not gm[j]:
                    continue
                coeff = (100000.0 if j < rk else 0.0) - q_min
                bidx = bin_map.get((s, j))
                if bidx is not None:
                    acc[n_A + bidx] = acc.get(n_A + bidx, 0.0) + coeff
                elif def_on[s, j] or (env_band[s, j] and j < rk):
                    add_R_s(acc, s, j, coeff)
            if acc:
                add_row(acc.items(), -np.inf, -0.02 if q_min > 0 else 0.0)
        acc = {}
        for j in range(K):
            if not gm[j]:
                continue
            coeff = (100000.0 if j <= rk else 0.0) - q_max
            bidx = bin_map.get((s, j))
            if bidx is not None:
                acc[n_A + bidx] = acc.get(n_A + bidx, 0.0) + coeff
            elif def_on[s, j] or (env_band[s, j] and j > rk):
                add_R_s(acc, s, j, coeff)
        add_row(acc.items(), 0.08, np.inf)

    M_free = sp.csc_matrix((vv, (ri, cj)), shape=(rp, n_tot))
    M_all = sp.vstack([M_vec_full, M_free], format="csc")
    lb_all = np.concatenate([lb_vec, np.array(lb_l)])
    ub_all = np.concatenate([ub_vec, np.array(ub_l)])

    c_obj = np.zeros(n_tot)
    for (s, k), bidx in bin_map.items():
        c_obj[n_A + n_bin + bidx] = -0.01 if sh_g[s, k] >= c_cut else 0.01

    lo_A = 0.0 if nonneg_anchors else -2.5
    lb_v = np.array([lo_A] * n_A + [0.0] * n_bin + [0.0] * n_bin)
    ub_v = np.array([3.5] * n_A + [M_big] * n_bin + [1.0] * n_bin)
    integrality = np.array([0] * (n_A + n_bin) + [1] * n_bin)

    res = milp(
        c=c_obj,
        integrality=integrality,
        bounds=(lb_v, ub_v),
        constraints=LinearConstraint(M_all, lb_all, ub_all),
        options={"time_limit": time_limit, "mip_rel_gap": 1e-4},
    )
    if res.x is None:
        return False, None, None, int(res.status), n_bin, int(env_band.sum())

    A_kg = res.x[:n_A].reshape(K, n_grid)
    R_occ = np.maximum(0.0, B_occ @ A_kg.T)
    win_mask = obs_sk | ((256.0 * R_occ) >= (10.0 * np.maximum(1e-12, R_occ.sum(axis=1, keepdims=True))))
    return True, A_kg, win_mask, int(res.status), n_bin, int(env_band.sum())


def run_pools(base_dir: Path, out_dir: Path, pools: list[str]):
    dats = load_dats(base_dir)
    pg = json.loads((base_dir / "meta/pool_groups.json").read_bytes())
    out_dir.mkdir(parents=True, exist_ok=True)

    ladder = [
        ("B1", 12, 24),
        ("CR3", 12, 24),
        ("B1", 12, 48),
        ("B1", 24, 24),
        ("CR3", 12, 48),
        ("CR3", 24, 24),
        ("B1", 24, 48),
        ("B1", 36, 24),
        ("B1", 36, 48),
    ]

    for pool in pools:
        t_p = time.time()
        S, meta, ws, w2k, raw_vers, gv4_base, gv4_emp, unrecorded = load_pool_data(base_dir, pool)
        K = len(ws)
        r0_v3 = raw_vers["v3"][0]
        gd = gv4_emp if unrecorded else gv4_base
        g_label = "gates_plus_empirical" if unrecorded else "gates_only"
        vers_pairs = build_pairs_for_gates(raw_vers, ws, w2k, gd)
        pairs_v3 = vers_pairs["v3"]

        state_map, occ_d, occ_m = {}, [], []
        pair_s = np.zeros(len(pairs_v3), dtype=np.int32)
        qs = np.zeros(len(pairs_v3), dtype=np.float64)
        rks = np.zeros(len(pairs_v3), dtype=np.int32)
        gms = np.zeros((len(pairs_v3), K), dtype=bool)
        brackets = {}
        for idx, (_, d, m, q, rk, gm) in enumerate(pairs_v3):
            s = state_map.get((d, m))
            if s is None:
                s = len(occ_d); state_map[(d, m)] = s; occ_d.append(d); occ_m.append(m)
            pair_s[idx], qs[idx], rks[idx], gms[idx] = s, q, rk, gm
            bkey = (s, gm, rk)
            if bkey not in brackets:
                brackets[bkey] = [q, q]
            else:
                brackets[bkey][0] = min(brackets[bkey][0], q)
                brackets[bkey][1] = max(brackets[bkey][1], q)

        S_occ = len(occ_d)
        occ_d_arr = np.array(occ_d, dtype=np.int32)
        occ_m_arr = np.array(occ_m, dtype=np.int32)
        obs_sk = np.zeros((S_occ, K), dtype=bool)
        ungated_sk = np.zeros((S_occ, K), dtype=bool)
        for idx in range(len(pairs_v3)):
            obs_sk[pair_s[idx], rks[idx]] = True
            ungated_sk[pair_s[idx]] |= gms[idx]

        b_items = list(brackets.items())
        b_s = np.array([k[0] for k, _ in b_items], dtype=np.int32)
        b_gm = np.array([k[1] for k, _ in b_items], dtype=bool)
        b_rk = np.array([k[2] for k, _ in b_items], dtype=np.int32)
        b_qmin = np.array([v[0] for _, v in b_items], dtype=np.float64)
        b_qmax = np.array([v[1] for _, v in b_items], dtype=np.float64)

        print(f"\n=== SPATIAL CONTOUR-UNLOCK: POOL {pool} (K={K}, N={len(pairs_v3)}, baseline={meta.get('params')}p/{meta.get('train_err')}err, gates={g_label}) ===", flush=True)
        for kind, Md, Mh in ladder:
            t0 = time.time()
            nnz_1d = 4 if kind == "CR3" else 2
            Bd_i, Dd = basis_1d_int(360, Md, kind)
            Bh_i, Dh = basis_1d_int(1440, Mh, kind)
            Bd_f, Bh_f = Bd_i / Dd, Bh_i / Dh
            B_occ = build_B_occ_csr(Bd_f, Bh_f, occ_d_arr, occ_m_arr, nnz_1d)
            A_guide_kg, R_guide, err_g, err_states = fit_smooth_2d_guide(Md, Mh, K, B_occ, pair_s, qs, rks, gms)
            if err_g > 65:
                print(f"  {kind:<3} {Md:>2}x{Mh:<2} ({Md*Mh*K:>4}p): err_guide={err_g:>3} > 65 -> skip ({time.time()-t0:.1f}s)", flush=True)
                continue
            ok, A_sol, win_mask, st, nb, n_env = solve_spatial_contour_unlocked_2d(
                Md, Mh, K, kind, B_occ, occ_d_arr, occ_m_arr,
                ungated_sk, obs_sk, b_s, b_gm, b_rk, b_qmin, b_qmax,
                R_guide, err_states, max_bins=180, time_limit=30.0,
            )
            f_errs = None
            if ok:
                R_s = np.maximum(0.0, B_occ @ A_sol.T)
                rs_s = R_s.sum(axis=1, keepdims=True)
                W_s = np.where(256.0 * R_s < 10.0 * rs_s, 0.0, R_s)
                We = np.where(gms, W_s[pair_s], 0.0)
                tot = We.sum(axis=1)
                ks_r = np.arange(K)[None, :]
                clt = np.where(gms & (ks_r < rks[:, None]), We, 0.0).sum(axis=1)
                cle = np.where(gms & (ks_r <= rks[:, None]), We, 0.0).sum(axis=1)
                f_errs = int((~((tot > 0) & (100000.0 * clt <= qs * tot) & (qs * tot < 100000.0 * cle))).sum())
            dt = round(time.time() - t0, 2)
            print(f"  {kind:<3} {Md:>2}x{Mh:<2} ({Md*Mh*K:>4}p): err_guide={err_g:>2} -> ok={ok} float_errs={f_errs} (env={n_env}, nb={nb}, st={st}, {dt}s)", flush=True)
            if ok and f_errs == 0:
                B_diag = sp.block_diag([B_occ] * K, format="csr")
                B_sum = sp.hstack([B_occ] * K, format="csr")
                M_cut_u = (B_diag - (10.0 / 256.0) * sp.vstack([B_sum] * K, format="csr")).tocsr()
                sol = polish_and_quantize_vec(
                    pool, Md, Mh, K, kind, Bd_i, Dd, Bh_i, Dh, Bd_f, Bh_f,
                    B_occ, B_diag, B_sum, M_cut_u, ungated_sk,
                    b_s, b_gm, b_rk, b_qmin / 100000.0, b_qmax / 100000.0,
                    win_mask, A_sol, (kind == "B1"),
                    S, meta, ws, gd, vers_pairs, r0_v3, dats, pg
                )
                if sol is not None:
                    print(f"    *** SOLVED POOL {pool}! v2/v3/v5={sol['ver_errs']} DATs={sol['dat_matches']} last_r={sol['last_r']} (meta={sol['meta_last']}) ({round(time.time()-t_p,1)}s) ***", flush=True)
                    np.savez_compressed(out_dir / f"exact0err_2d_{pool}_{g_label}.npz", A_int=np.array(sol["A_int"], dtype=np.int64), Md=Md, Mh=Mh, kind=kind, weathers=np.array(ws))
                    meta_sol = {k: v for k, v in sol.items() if k != "A_int"}
                    meta_sol["gate_mode"] = g_label
                    meta_sol["unrecorded_gates"] = unrecorded
                    (out_dir / f"exact0err_2d_{pool}_spatial.json").write_text(json.dumps(meta_sol, indent=2))
                    break


if __name__ == "__main__":
    bdir = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT
    odir = Path(sys.argv[2]) if len(sys.argv) > 2 else (ROOT / "witnesses/complete_2d")
    plist = sys.argv[3:] if len(sys.argv) > 3 else ["1037", "1032", "1040", "1041", "1036"]
    run_pools(bdir, odir, plist)
