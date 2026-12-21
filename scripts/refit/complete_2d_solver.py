"""
2D seasonal x diurnal B1 weight solver and 2,160-day client .DAT forecast loader.
"""
import gzip
import json
import math
import sys
import time
from pathlib import Path
import numpy as np
from scipy import sparse as sp
from scipy.optimize import LinearConstraint, linprog, milp, minimize


def basis_1d_int(period: int, M: int, kind: str = "CR3") -> tuple[np.ndarray, int]:
    assert period % M == 0
    h = period // M
    if kind == "CR3":
        denom = 2 * (h ** 3)
        B = np.zeros((period, M), dtype=np.int64)
        for x in range(period):
            i0 = x // h
            r = x % h
            r2, r3 = r * r, r * r * r
            B[x, (i0 - 1) % M] += -(h * h) * r + 2 * h * r2 - r3
            B[x, i0 % M] += 2 * (h ** 3) - 5 * h * r2 + 3 * r3
            B[x, (i0 + 1) % M] += (h * h) * r + 4 * h * r2 - 3 * r3
            B[x, (i0 + 2) % M] += -h * r2 + r3
    elif kind == "B1":
        denom = h
        B = np.zeros((period, M), dtype=np.int64)
        for x in range(period):
            i0 = x // h
            r = x % h
            B[x, i0 % M] += h - r
            B[x, (i0 + 1) % M] += r
    else:
        raise ValueError(kind)
    g = int(np.gcd.reduce(B.ravel()))
    if g > 1:
        B //= g
        denom //= g
    assert np.all(B.sum(axis=1) == denom)
    return B, denom


def build_B_occ_csr(Bd_f: np.ndarray, Bh_f: np.ndarray, ds: np.ndarray, ms: np.ndarray, nnz_1d: int) -> sp.csr_matrix:
    Md, Mh = Bd_f.shape[1], Bh_f.shape[1]
    N = len(ds)
    nnz2 = nnz_1d * nnz_1d
    d_idx = np.zeros((360, nnz_1d), dtype=np.int32)
    d_val = np.zeros((360, nnz_1d), dtype=np.float64)
    for d in range(360):
        nz = np.flatnonzero(np.abs(Bd_f[d]) > 1e-15)
        d_idx[d, :len(nz)] = nz
        d_val[d, :len(nz)] = Bd_f[d, nz]
    m_idx = np.zeros((1440, nnz_1d), dtype=np.int32)
    m_val = np.zeros((1440, nnz_1d), dtype=np.float64)
    for m in range(1440):
        nz = np.flatnonzero(np.abs(Bh_f[m]) > 1e-15)
        m_idx[m, :len(nz)] = nz
        m_val[m, :len(nz)] = Bh_f[m, nz]

    di, dv = d_idx[ds], d_val[ds]
    mi, mv = m_idx[ms], m_val[ms]
    idx = np.zeros((N, nnz2), dtype=np.int32)
    val = np.zeros((N, nnz2), dtype=np.float64)
    q = 0
    for a in range(nnz_1d):
        for b in range(nnz_1d):
            idx[:, q] = di[:, a] * Mh + mi[:, b]
            val[:, q] = dv[:, a] * mv[:, b]
            q += 1
    rows = np.repeat(np.arange(N, dtype=np.int32), nnz2)
    return sp.csr_matrix((val.ravel(), (rows, idx.ravel())), shape=(N, Md * Mh))


def load_pool_data(base_dir: Path, pool: str):
    S = np.load(base_dir / "stream/mt19937_4357.npy", mmap_mode="r")
    gv4_all = json.loads((base_dir / "meta/gates.json").read_bytes())
    gv4_base = {str(k): list(v) for k, v in gv4_all.get(pool, {}).items()}
    meta = json.loads((base_dir / f"meta/pools/{pool}.json").read_bytes())

    raw_vers = {}
    for ver in ("v2", "v3", "v5"):
        rows = sorted(
            (int(s[3]), int(s[0]), int(s[1]), int(s[2]))
            for l in (base_dir / f"rolls/{ver}/{pool}.txt").read_text().splitlines()
            if (s := l.split())
        )
        raw_vers[ver] = rows

    ws = sorted({x[3] for x in raw_vers["v3"]})
    w2k = {w: i for i, w in enumerate(ws)}

    prev_cnt = {w: 0 for w in ws}
    win_cnt = {w: 0 for w in ws}
    trans_cnt = {(pw, w): 0 for pw in ws for w in ws}
    tot_pairs_v3 = 0
    for ver, rows in raw_vers.items():
        for a, b in zip(rows, rows[1:]):
            if b[0] == a[0] + 1:
                trans_cnt[(a[3], b[3])] += 1
                if ver == "v3":
                    prev_cnt[a[3]] += 1
                    win_cnt[b[3]] += 1
                    tot_pairs_v3 += 1

    gv4_emp = {str(w): list(gv4_base.get(str(w), ws)) for w in ws}
    unrecorded = []
    for w in ws:
        allowed = list(gv4_emp[str(w)])
        p_w = win_cnt[w] / max(1, tot_pairs_v3)
        for pw in list(allowed):
            exp_v3 = prev_cnt[pw] * p_w
            if trans_cnt[(pw, w)] == 0 and exp_v3 >= 12.0 and len(allowed) > 1:
                allowed.remove(pw)
                unrecorded.append({"weather": w, "banned_after": pw, "expected_v3": round(exp_v3, 2)})
        gv4_emp[str(w)] = allowed

    return S, meta, ws, w2k, raw_vers, gv4_base, gv4_emp, unrecorded


def build_pairs_for_gates(raw_vers, ws, w2k, gd):
    am_by_pw = {pw: tuple(int(str(u) not in gd or pw in gd[str(u)]) for u in ws) for pw in ws}
    vers_pairs = {}
    for ver, rows in raw_vers.items():
        vers_pairs[ver] = [
            (b[0], (b[1] // 1440) % 360, b[1] % 1440, b[2], w2k[b[3]], am_by_pw[a[3]])
            for a, b in zip(rows, rows[1:])
            if b[0] == a[0] + 1
        ]
    return vers_pairs


def load_dats(base_dir: Path):
    wn = {
        n: i
        for i, n in enumerate(
            [
                "none", "sunshine", "clouds", "fog", "hot_spell", "heat_wave",
                "rain", "squall", "dust_storm", "sand_storm", "wind", "gales",
                "snow", "blizzards", "thunder", "thunderstorms", "auroras",
                "stellar_glare", "gloom", "darkness",
            ]
        )
    } | {"clear": 0}
    wn |= {k.replace("_", " "): v for k, v in list(wn.items())}
    gz = base_dir / "forecasts/client_forecasts.ndjson.gz"
    if not gz.exists():
        gz = base_dir / "forecasts/client_forecasts.ndjson.gz"
    return {
        o["zone_id"]: [[wn[v] if v is not None else -1 for v in dy] for dy in o["days"]]
        for l in gzip.open(gz, "rt")
        if "zone_id" in (o := json.loads(l))
    }


def fit_smooth_2d_guide(Md: int, Mh: int, K: int, B_occ: sp.csr_matrix, pair_s: np.ndarray, qs: np.ndarray, rks: np.ndarray, gms: np.ndarray):
    n_grid = Md * Mh
    BT = B_occ.T.tocsr()
    u_s = qs / 100000.0
    ks = np.arange(K)[None, :]
    lt = gms & (ks < rks[:, None])
    le = gms & (ks <= rks[:, None])
    hlt = lt.any(axis=1)
    hgt = (gms & (ks > rks[:, None])).any(axis=1)
    c_f = 10.0 / 256.0

    def fg(xv, tc, mg, reg):
        A_kg = xv.reshape(K, n_grid)
        R_occ = B_occ @ A_kg.T
        Rp = np.where(R_occ > 0.0, R_occ, 0.0)
        dRp = (R_occ > 0.0).astype(np.float64)

        neg = np.where(R_occ < 0.0, R_occ, 0.0)
        loss_neg = 2.0 * float((neg * neg).sum())
        dR = 4.0 * neg

        rs = Rp.sum(axis=1, keepdims=True) + 1e-12
        sh = Rp / rs
        z = np.clip((sh - c_f) / tc, -40.0, 40.0)
        sig = 1.0 / (1.0 + np.exp(-z))
        W_occ = Rp * sig

        We = np.where(gms, W_occ[pair_s], 0.0)
        tot = We.sum(axis=1) + 1e-12
        clt = np.where(lt, We, 0.0).sum(axis=1) / tot
        cle = np.where(le, We, 0.0).sum(axis=1) / tot

        v1 = np.where(hlt, np.maximum(0.0, clt - u_s + mg), 0.0)
        v2 = np.where(hgt, np.maximum(0.0, u_s - cle + mg), 0.0)
        loss_p = float(np.dot(v1, v1) + np.dot(v2, v2))

        gWe = (2.0 * v1 / tot)[:, None] * (lt.astype(np.float64) - clt[:, None] * gms)
        gWe += (2.0 * v2 / tot)[:, None] * (cle[:, None] * gms - le.astype(np.float64))
        gW_occ = np.zeros_like(W_occ)
        np.add.at(gW_occ, pair_s, np.where(gms, gWe, 0.0))

        dsig = gW_occ * Rp * sig * (1.0 - sig) / tc
        gsh = dsig / rs
        gRp = gW_occ * sig + gsh - (gsh * Rp).sum(axis=1, keepdims=True) / rs
        dR += gRp * dRp

        gA_kg = (BT @ dR).T
        A3 = A_kg.reshape(K, Md, Mh)
        dd = np.roll(A3, -1, axis=1) - 2.0 * A3 + np.roll(A3, 1, axis=1)
        dh = np.roll(A3, -1, axis=2) - 2.0 * A3 + np.roll(A3, 1, axis=2)
        loss_reg = reg * float((dd * dd).sum() + (dh * dh).sum())
        gdd = 2.0 * reg * (np.roll(dd, -1, axis=1) - 2.0 * dd + np.roll(dd, 1, axis=1))
        gdh = 2.0 * reg * (np.roll(dh, -1, axis=2) - 2.0 * dh + np.roll(dh, 1, axis=2))
        gA_kg += (gdd + gdh).reshape(K, n_grid)

        return loss_p + loss_neg + loss_reg, gA_kg.ravel()

    x0 = np.full(K * n_grid, 1.0 / K, dtype=np.float64)
    r1 = minimize(fg, x0, args=(0.010, 0.0012, 0.004), jac=True, method="L-BFGS-B", options={"maxiter": 65})
    r2 = minimize(fg, r1.x, args=(0.0018, 0.0004, 0.0006), jac=True, method="L-BFGS-B", options={"maxiter": 80})
    r3 = minimize(fg, r2.x, args=(0.0006, 0.00012, 0.00004), jac=True, method="L-BFGS-B", options={"maxiter": 110})
    A_kg = r3.x.reshape(K, n_grid)

    # Count exact guide roll errors under 10/256!
    R_occ = np.maximum(0.0, B_occ @ A_kg.T)
    rs = R_occ.sum(axis=1, keepdims=True)
    W_occ = np.where(256.0 * R_occ < 10.0 * rs, 0.0, R_occ)
    We = np.where(gms, W_occ[pair_s], 0.0)
    tot = We.sum(axis=1)
    clt = np.where(lt, We, 0.0).sum(axis=1)
    cle = np.where(le, We, 0.0).sum(axis=1)
    ok = (tot > 0.0) & (100000.0 * clt <= qs * tot) & (qs * tot < 100000.0 * cle)
    err_guide = int((~ok).sum())
    err_states = set(int(x) for x in pair_s[~ok])
    return A_kg, R_occ, err_guide, err_states


def build_vec_bracket_matrix(B_occ: sp.csr_matrix, K: int, mask: np.ndarray, b_s: np.ndarray, b_gm: np.ndarray, b_rk: np.ndarray, b_ulo: np.ndarray, b_uhi: np.ndarray):
    ks_row = np.arange(K)[None, :]
    act_b = b_gm & mask[b_s]
    has_lt = (act_b & (ks_row < b_rk[:, None])).any(axis=1)

    s_lo = b_s[has_lt]
    act_lo = act_b[has_lt]
    rk_lo = b_rk[has_lt, None]
    ulo_lo = b_ulo[has_lt, None]
    C_lo = np.where(act_lo, (ks_row < rk_lo).astype(np.float64) - ulo_lo, 0.0)
    rhs_lo = np.where(ulo_lo[:, 0] > 0.0, -2.0e-6, 0.0)

    C_hi = np.where(act_b, b_uhi[:, None] - (ks_row <= b_rk[:, None]).astype(np.float64), 0.0)
    rhs_hi = np.full(len(b_s), -3.0e-6)

    s_all = np.concatenate([s_lo, b_s])
    C_all = np.vstack([C_lo, C_hi])
    rhs_all = np.concatenate([rhs_lo, rhs_hi])

    B_sub = B_occ[s_all]
    M_br = sp.hstack([sp.diags(C_all[:, k]) @ B_sub for k in range(K)], format="csr")
    return M_br, rhs_all


def solve_pure_feasibility_lp(
    K: int, n_grid: int,
    B_occ: sp.csr_matrix, B_diag: sp.csr_matrix, B_sum: sp.csr_matrix, M_cut_unsigned: sp.csr_matrix,
    ungated_sk: np.ndarray,
    b_s: np.ndarray, b_gm: np.ndarray, b_rk: np.ndarray, b_ulo: np.ndarray, b_uhi: np.ndarray,
    mask: np.ndarray, nonneg_anchors: bool
):
    """
    Zero-dense-column pure feasibility LP (`c = 0`, `n_vars = K * n_grid` ONLY!).
    Only includes cutoff rows where `ungated_sk[s, k] == True`, and `R >= 0` rows where `mask[s, k] == False`!
    Solves or proves infeasibility in ~0.15-0.4s!
    """
    S_occ = B_occ.shape[0]
    n_A = K * n_grid

    # Nonnegativity ONLY needed where `not (ungated_sk and mask)` (since active cutoff already forces R >= c_cut * sum > 0!)
    need_nn_ks = (~(ungated_sk & mask)).T.ravel()
    M_nn = (-B_diag)[need_nn_ks]
    rhs_nn = np.zeros(M_nn.shape[0])

    # Sum in [1.0, 3.0]
    M_sum = sp.vstack([-B_sum, B_sum], format="csr")
    rhs_sum = np.concatenate([np.full(S_occ, -1.0), np.full(S_occ, 3.0)])

    # Cutoff rows ONLY where `ungated_sk` is True!
    ug_ks = ungated_sk.T.ravel()
    sgn = np.where(mask.T.ravel()[ug_ks], -1.0, 1.0)
    M_cut = sp.diags(sgn) @ (M_cut_unsigned[ug_ks])
    rhs_cut = np.full(M_cut.shape[0], -2.0e-5)

    M_br, rhs_br = build_vec_bracket_matrix(B_occ, K, mask, b_s, b_gm, b_rk, b_ulo, b_uhi)

    A_ub = sp.vstack([M_nn, M_sum, M_cut, M_br], format="csc")
    b_ub = np.concatenate([rhs_nn, rhs_sum, rhs_cut, rhs_br])

    lo_A = 0.0 if nonneg_anchors else -2.5
    res = linprog(np.zeros(n_A), A_ub=A_ub, b_ub=b_ub, bounds=(lo_A, 3.5), method="highs")
    if not res.success:
        return None
    return res.x.reshape(K, n_grid)


def solve_deadband_milp_vec(
    K: int, n_grid: int,
    B_occ: sp.csr_matrix, B_diag: sp.csr_matrix, B_sum: sp.csr_matrix, M_cut_unsigned: sp.csr_matrix,
    ungated_sk: np.ndarray,
    b_s: np.ndarray, b_gm: np.ndarray, b_rk: np.ndarray, b_qmin: np.ndarray, b_qmax: np.ndarray,
    obs_sk: np.ndarray, R_guide: np.ndarray, err_states: set,
    nonneg_anchors: bool, lo_db: float = 0.015, hi_db: float = 0.066, time_limit: float = 16.0
):
    """
    Deadband Boundary MILP (`M_big = 3.2`, zero dense columns!):
    Unlocks ONLY un-gated unobserved `(s, k)` entries that either:
      (a) lie in the cutoff deadband `sh_guide in [lo_db, hi_db]`, OR
      (b) belong to a roll-error state `s in err_states` with `sh_guide in [0.004, 0.090]`!
    """
    S_occ = B_occ.shape[0]
    n_A = K * n_grid
    c_cut = 10.0 / 256.0
    M_big = 3.2
    cut_eps = 2.0e-5

    sh_g = R_guide / np.maximum(1e-12, R_guide.sum(axis=1, keepdims=True))
    mask_fixed = obs_sk | (sh_g >= c_cut)

    err_arr = np.zeros(S_occ, dtype=bool)
    for s in err_states:
        err_arr[s] = True

    cand_bin = ungated_sk & (~obs_sk) & (
        ((sh_g >= lo_db) & (sh_g <= hi_db))
        | (err_arr[:, None] & (sh_g >= 0.004) & (sh_g <= 0.095))
    )

    # Cap binaries at 120 closest to `10/256` so HiGHS presolve + B&B finishes in <12s instead of 300s!
    cand_locs = np.argwhere(cand_bin)
    if len(cand_locs) == 0:
        return False, None, None, -1, 0
    if len(cand_locs) > 120:
        dists = np.abs(sh_g[cand_locs[:, 0], cand_locs[:, 1]] - c_cut) - np.where(err_arr[cand_locs[:, 0]], 0.03, 0.0)
        keep_idx = np.argsort(dists)[:120]
        cand_locs = cand_locs[keep_idx]

    bin_map = {}
    free_s_arr = np.zeros(S_occ, dtype=bool)
    is_bin_ks = np.zeros((K, S_occ), dtype=bool)
    for s_i, k_i in cand_locs:
        s_v, k_v = int(s_i), int(k_i)
        bin_map[(s_v, k_v)] = len(bin_map)
        free_s_arr[s_v] = True
        is_bin_ks[k_v, s_v] = True

    n_bin = len(bin_map)
    n_tot = n_A + 2 * n_bin

    # 1. Fixed nonnegativity + sum bounds
    M_nn = -B_diag
    rhs_nn = np.zeros(K * S_occ)
    M_sum = sp.vstack([-B_sum, B_sum], format="csr")
    rhs_sum = np.concatenate([np.full(S_occ, -1.0), np.full(S_occ, 3.0)])

    # 2. Fixed un-gated cutoff rows (`ungated_sk` True and NOT in `bin_map`)
    fix_cut_ks = (ungated_sk.T & (~is_bin_ks)).ravel()
    sgn = np.where(mask_fixed.T.ravel()[fix_cut_ks], -1.0, 1.0)
    M_cut_fix = sp.diags(sgn) @ (M_cut_unsigned[fix_cut_ks])
    rhs_cut_fix = np.full(M_cut_fix.shape[0], -cut_eps)

    # 3. Fixed bracket rows (`b_s` has NO binary `(s, k)`!)
    fix_b = ~free_s_arr[b_s]
    M_br_fix, rhs_br_fix = build_vec_bracket_matrix(
        B_occ, K, mask_fixed,
        b_s[fix_b], b_gm[fix_b], b_rk[fix_b],
        b_qmin[fix_b] / 100000.0, b_qmax[fix_b] / 100000.0,
    )

    M_vec_A = sp.vstack([M_nn, M_sum, M_cut_fix, M_br_fix], format="csc")
    M_vec_full = sp.hstack([M_vec_A, sp.csc_matrix((M_vec_A.shape[0], 2 * n_bin))], format="csc")
    ub_vec = np.concatenate([rhs_nn, rhs_sum, rhs_cut_fix, rhs_br_fix])
    lb_vec = np.full(len(ub_vec), -np.inf)

    # 4. Binary `(W, z)` rows & brackets touching `free_s_arr`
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

    def add_W_s(acc, s, k, sc):
        bidx = bin_map.get((s, k))
        if bidx is not None:
            w_col = n_A + bidx
            acc[w_col] = acc.get(w_col, 0.0) + sc
        elif mask_fixed[s, k]:
            add_R_s(acc, s, k, sc)

    for (s, k), bidx in bin_map.items():
        w_col = n_A + bidx
        z_col = n_A + n_bin + bidx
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

    for bi in np.flatnonzero(free_s_arr[b_s]):
        s = int(b_s[bi])
        gm = b_gm[bi]
        rk = int(b_rk[bi])
        q_min, q_max = float(b_qmin[bi]), float(b_qmax[bi])
        if any(gm[j] for j in range(rk)):
            acc = {}
            for j in range(K):
                if gm[j]:
                    add_W_s(acc, s, j, (100000.0 if j < rk else 0.0) - q_min)
            if acc:
                add_row(acc.items(), -np.inf, -0.02 if q_min > 0 else 0.0)
        acc = {}
        for j in range(K):
            if gm[j]:
                add_W_s(acc, s, j, (100000.0 if j <= rk else 0.0) - q_max)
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
        return False, None, None, int(res.status), n_bin
    A_kg = res.x[:n_A].reshape(K, n_grid)
    R_occ = B_occ @ A_kg.T
    new_mask = mask_fixed.copy()
    for (s, k), bidx in bin_map.items():
        new_mask[s, k] = bool(res.x[n_A + n_bin + bidx] > 0.5)
    return True, A_kg, new_mask, int(res.status), n_bin


def polish_and_quantize_vec(
    pool: str, Md: int, Mh: int, K: int, kind: str,
    Bd_i: np.ndarray, Dd: int, Bh_i: np.ndarray, Dh: int,
    Bd_f: np.ndarray, Bh_f: np.ndarray,
    B_occ: sp.csr_matrix, B_diag: sp.csr_matrix, B_sum: sp.csr_matrix, M_cut_unsigned: sp.csr_matrix,
    ungated_sk: np.ndarray,
    b_s: np.ndarray, b_gm: np.ndarray, b_rk: np.ndarray, b_ulo: np.ndarray, b_uhi: np.ndarray,
    mask: np.ndarray, A_guide_kg: np.ndarray, nonneg_anchors: bool,
    S_stream, meta, ws, gd, vers_pairs, r0_v3, dats, pg
):
    S_occ = B_occ.shape[0]
    n_grid = Md * Mh
    n_A = K * n_grid
    nnz_1d = 4 if kind == "CR3" else 2

    M_nn = -B_diag
    rhs_nn = np.zeros(K * S_occ)
    M_sum = sp.vstack([-B_sum, B_sum], format="csr")
    rhs_sum = np.concatenate([np.full(S_occ, -1.0), np.full(S_occ, 4.0)])

    ug_ks = ungated_sk.T.ravel()
    sgn = np.where(mask.T.ravel()[ug_ks], -1.0, 1.0)
    M_cut = sp.diags(sgn) @ (M_cut_unsigned[ug_ks])
    rhs_cut = np.full(M_cut.shape[0], -2.0e-5)

    M_br, rhs_br = build_vec_bracket_matrix(B_occ, K, mask, b_s, b_gm, b_rk, b_ulo, b_uhi)
    M_core = sp.vstack([M_nn, M_sum, M_cut, M_br], format="csc")
    b_core = np.concatenate([rhs_nn, rhs_sum, rhs_cut, rhs_br])

    I_A = sp.eye(n_A, format="csc")
    Ag_flat = A_guide_kg.ravel()
    M_l1 = sp.vstack([sp.hstack([I_A, -I_A]), sp.hstack([-I_A, -I_A])], format="csc")
    b_l1 = np.concatenate([Ag_flat, -Ag_flat])

    m_chk = np.arange(0, 1440, 10, dtype=np.int32)
    Bh_chk = Bh_f[m_chk]
    extra_rows, extra_rhs = [], []

    A_clean_kg = None
    for _ in range(3):
        blocks_A = [sp.hstack([M_core, sp.csc_matrix((M_core.shape[0], n_A))])]
        rhs_list = [b_core]
        if extra_rows:
            M_ex = sp.vstack(extra_rows, format="csc")
            blocks_A.append(sp.hstack([M_ex, sp.csc_matrix((M_ex.shape[0], n_A))]))
            rhs_list.append(np.concatenate(extra_rhs))
        blocks_A.append(M_l1)
        rhs_list.append(b_l1)

        c_obj = np.zeros(2 * n_A); c_obj[n_A:] = 1.0
        lo_A = 0.0 if nonneg_anchors else -3.0
        bnds = [(lo_A, 5.0)] * n_A + [(0.0, None)] * n_A
        res = linprog(c_obj, A_ub=sp.vstack(blocks_A, format="csc"), b_ub=np.concatenate(rhs_list), bounds=bnds, method="highs")
        if not res.success:
            break
        A_clean_kg = res.x[:n_A].reshape(K, n_grid)
        if kind == "B1" and nonneg_anchors:
            break
        A3 = A_clean_kg.reshape(K, Md, Mh)
        R_chk = np.einsum("da,mb,kab->kdm", Bd_f, Bh_chk, A3)
        neg_locs = np.argwhere(R_chk < -1e-8)
        if len(neg_locs) == 0:
            break
        vals = R_chk[neg_locs[:, 0], neg_locs[:, 1], neg_locs[:, 2]]
        worst = neg_locs[np.argsort(vals)[:500]]
        ds_w = worst[:, 1].astype(np.int32)
        ms_w = m_chk[worst[:, 2]].astype(np.int32)
        ks_w = worst[:, 0].astype(np.int32)
        B_w = build_B_occ_csr(Bd_f, Bh_f, ds_w, ms_w, nnz_1d)
        rows_ex = []
        for k_val in range(K):
            sel = np.flatnonzero(ks_w == k_val)
            if len(sel):
                blk = [sp.csr_matrix((len(sel), n_grid))] * K
                blk[k_val] = -B_w[sel]
                rows_ex.append(sp.hstack(blk, format="csc"))
        if rows_ex:
            M_add = sp.vstack(rows_ex, format="csc")
            extra_rows.append(M_add)
            extra_rhs.append(np.full(M_add.shape[0], -1e-6))

    if A_clean_kg is None:
        return None

    A_abk = np.transpose(A_clean_kg.reshape(K, Md, Mh), (1, 2, 0))
    d_nz = [[(int(a), int(Bd_i[d, a])) for a in range(Md) if Bd_i[d, a] != 0] for d in range(360)]
    m_nz = [[(int(b), int(Bh_i[m, b])) for b in range(Mh) if Bh_i[m, b] != 0] for m in range(1440)]
    D_prod = int(Dd) * int(Dh)

    def eval_day_min_int(A_py, d: int, m: int, clamp_zero: bool):
        row = [0] * K
        for a, wa in d_nz[d]:
            A_a = A_py[a]
            for b, wb in m_nz[m]:
                wab = wa * wb
                A_ab = A_a[b]
                for k in range(K):
                    row[k] += wab * A_ab[k]
        if clamp_zero:
            for k in range(K):
                if row[k] < 0:
                    row[k] = 0
        tot = sum(row)
        if tot <= 0:
            return None
        return [0 if 256 * v < 10 * tot else v for v in row]

    for clamp_mode in (True, False):
        for sc in (4096, 16384, 65535, 250000, 1000000, 5000000):
            mx = float(np.max(np.abs(A_abk)))
            A_int = np.rint((A_abk / mx) * sc).astype(np.int64)
            if not clamp_mode:
                R_rch_i = np.einsum("da,mb,abk->dmk", Bd_i.astype(np.float64), Bh_i[m_chk].astype(np.float64), A_int.astype(np.float64))
                mn = float(R_rch_i.min())
                if mn < 0:
                    bump = int(math.ceil((-mn + 1.0) / float(D_prod)))
                    if bump <= max(2, sc // 200):
                        A_int = A_int + bump
            A_py = A_int.tolist()

            cache_wc = {}
            all_vers_ok = True
            ver_errs = {}
            for ver in ("v3", "v2", "v5"):
                errs = 0
                for _, d, m, q, rk, gm in vers_pairs[ver]:
                    key = (d, m)
                    wc_base = cache_wc.get(key)
                    if wc_base is None:
                        wc_base = eval_day_min_int(A_py, d, m, clamp_mode)
                        if wc_base is None:
                            errs += 1
                            break
                        cache_wc[key] = wc_base
                    wc = [wc_base[k] if gm[k] else 0 for k in range(K)]
                    tot = sum(wc)
                    if not (tot > 0 and 100000 * sum(wc[:rk]) <= q * tot < 100000 * sum(wc[:rk + 1])):
                        errs += 1
                        break
                ver_errs[ver] = errs
                if errs > 0:
                    all_vers_ok = False
                    break

            if not all_vers_ok:
                continue

            t, r, pw = 0, int(meta["start"]), r0_v3[3]
            mins = [[0] * 20 for _ in range(2160)]
            aborted = False
            while t < 3110400:
                q, dd = int(S_stream[3 * r]) % 100000, int(S_stream[3 * r + 1])
                if t == 0 and r0_v3[0] == int(meta["start"]) and r0_v3[1] == 0:
                    w = r0_v3[3]
                else:
                    key = ((t // 1440) % 360, t % 1440)
                    wc_base = cache_wc.get(key)
                    if wc_base is None:
                        wc_base = eval_day_min_int(A_py, key[0], key[1], clamp_mode)
                        if wc_base is None:
                            aborted = True
                            break
                        cache_wc[key] = wc_base
                    wc = [wc_base[k] if (str(ws[k]) not in gd or pw in gd[str(ws[k])]) else 0 for k in range(K)]
                    tot = sum(wc)
                    if tot <= 0:
                        aborted = True
                        break
                    w = ws[next(k for k in range(K) if q * tot < 100000 * sum(wc[:k + 1]))]
                lo, spn = meta["dur"][str(w)]
                e = min(3110400, t + lo + dd % spn)
                for dy in range(t // 1440, (e - 1) // 1440 + 1):
                    mins[dy][w] += min(e, (dy + 1) * 1440) - max(t, dy * 1440)
                t += lo + dd % spn
                r += 1
                pw = w

            if aborted:
                continue

            GRP = [1, 1, 2, 2, 4, 4, 6, 6, 8, 8, 10, 10, 12, 12, 14, 14, 16, 16, 18, 18]
            pred = []
            for dy in range(2160):
                rk = sorted((-((sum(mins[dy][u] for u in range(20) if GRP[u] == g) * (5 if g >= 4 else 4)) // 4), g) for g in range(20))
                rr = sorted((-mins[dy][u], u) for u in range(5, 20, 2) if mins[dy][u] >= 60)
                pred.append([rk[0][1], rk[1][1] if -rk[1][0] >= 300 else -1, rr[0][1] if rr else -1])

            zones = [z for z in pg.get(pool, []) if z in dats]
            dat_matches = {int(z): sum(1 for dy in range(2160) if pred[dy] == dats[z][dy]) for z in zones}
            if all(v == 2160 for v in dat_matches.values()):
                return {
                    "Md": Md, "Mh": Mh, "kind": kind, "params": Md * Mh * K,
                    "scale": sc, "clamp_neg_zero": clamp_mode,
                    "nonneg_anchors": bool(int(A_int.min()) >= 0),
                    "ver_errs": ver_errs,
                    "last_r": r - 1,
                    "meta_last": int(meta["last"]),
                    "meta_end_cands": meta.get("end_cands"),
                    "dat_matches": dat_matches,
                    "A_int": A_py,
                }
    return None


def solve_one_pool(base_dir: Path, out_dir: Path, pool: str, dats: dict, pg: dict):
    t_start = time.time()
    S, meta, ws, w2k, raw_vers, gv4_base, gv4_emp, unrecorded = load_pool_data(base_dir, pool)
    K = len(ws)
    r0_v3 = raw_vers["v3"][0]
    print(f"\n================ POOL {pool} (K={K}, v3_obs={len(raw_vers['v3'])}, unrec_gates={len(unrecorded)}) ================", flush=True)
    if unrecorded:
        print(f"  Unrecorded gates across v2+v3+v5: {unrecorded}", flush=True)

    grids = [
        (6, 8), (12, 6), (12, 8), (6, 16), (12, 12), (6, 24),
        (12, 16), (24, 8), (12, 24), (24, 12), (6, 48),
        (24, 16), (12, 48), (24, 24), (36, 16), (36, 24), (24, 48), (36, 48),
    ]
    grids.sort(key=lambda x: (x[0] * x[1], x[0]))

    gate_modes = [("gates_plus_empirical", gv4_emp), ("gates_only", gv4_base)] if unrecorded else [("gates_only", gv4_base)]
    pool_report = {
        "pool": pool, "K": K, "weathers": ws,
        "gen_full_baseline_params": meta.get("params"),
        "gen_full_baseline_train_err": meta.get("train_err"),
        "unrecorded_gates": unrecorded,
        "gate_runs": {},
    }

    for g_label, gd in gate_modes:
        vers_pairs = build_pairs_for_gates(raw_vers, ws, w2k, gd)
        pairs_v3 = vers_pairs["v3"]

        state_map = {}
        occ_d, occ_m = [], []
        pair_s = np.zeros(len(pairs_v3), dtype=np.int32)
        qs = np.zeros(len(pairs_v3), dtype=np.float64)
        rks = np.zeros(len(pairs_v3), dtype=np.int32)
        gms = np.zeros((len(pairs_v3), K), dtype=bool)
        brackets = {}

        for idx, (_, d, m, q, rk, gm) in enumerate(pairs_v3):
            key_dm = (d, m)
            s = state_map.get(key_dm)
            if s is None:
                s = len(occ_d)
                state_map[key_dm] = s
                occ_d.append(d); occ_m.append(m)
            pair_s[idx] = s
            qs[idx] = q
            rks[idx] = rk
            gms[idx] = gm
            bkey = (s, gm, rk)
            if bkey not in brackets:
                brackets[bkey] = [q, q]
            else:
                if q < brackets[bkey][0]:
                    brackets[bkey][0] = q
                if q > brackets[bkey][1]:
                    brackets[bkey][1] = q

        S_occ = len(occ_d)
        occ_d_arr = np.array(occ_d, dtype=np.int32)
        occ_m_arr = np.array(occ_m, dtype=np.int32)
        obs_sk = np.zeros((S_occ, K), dtype=bool)
        ungated_sk = np.zeros((S_occ, K), dtype=bool)
        for idx in range(len(pairs_v3)):
            s_i = pair_s[idx]
            obs_sk[s_i, rks[idx]] = True
            ungated_sk[s_i] |= gms[idx]

        b_items = list(brackets.items())
        b_s = np.array([k[0] for k, _ in b_items], dtype=np.int32)
        b_gm = np.array([k[1] for k, _ in b_items], dtype=bool)
        b_rk = np.array([k[2] for k, _ in b_items], dtype=np.int32)
        b_qmin = np.array([v[0] for _, v in b_items], dtype=np.float64)
        b_qmax = np.array([v[1] for _, v in b_items], dtype=np.float64)
        b_ulo = b_qmin / 100000.0
        b_uhi = b_qmax / 100000.0

        print(f"  --- Gate Mode: {g_label} (N_v3={len(pairs_v3)}, S_occ={S_occ}, brackets={len(b_items)}) ---", flush=True)
        attempts = []
        solved_witness = None

        for Md, Mh in grids:
            kinds = ["CR3", "B1"] if (Mh >= 24 or Md >= 24) else ["CR3"]
            for kind in kinds:
                t_g = time.time()
                n_grid = Md * Mh
                nnz_1d = 4 if kind == "CR3" else 2
                Bd_i, Dd = basis_1d_int(360, Md, kind)
                Bh_i, Dh = basis_1d_int(1440, Mh, kind)
                Bd_f = Bd_i.astype(np.float64) / float(Dd)
                Bh_f = Bh_i.astype(np.float64) / float(Dh)
                B_occ = build_B_occ_csr(Bd_f, Bh_f, occ_d_arr, occ_m_arr, nnz_1d)

                A_guide_kg, R_guide, err_guide, err_states = fit_smooth_2d_guide(Md, Mh, K, B_occ, pair_s, qs, rks, gms)
                dt_fit = round(time.time() - t_g, 2)

                if err_guide > 90:
                    att_rec = {
                        "Md": Md, "Mh": Mh, "kind": kind, "params": Md * Mh * K,
                        "err_guide": err_guide, "skipped_lp": True, "lp_0err": False, "time_s": dt_fit,
                    }
                    attempts.append(att_rec)
                    print(f"    {kind} {Md:>2}x{Mh:<2} ({Md*Mh*K:>4}p): err_guide={err_guide:>4} > 90 -> fast-skip ({dt_fit}s)", flush=True)
                    continue

                B_diag = sp.block_diag([B_occ] * K, format="csr")
                B_sum = sp.hstack([B_occ] * K, format="csr")
                c_cut = 10.0 / 256.0
                M_cut_unsigned = (B_diag - c_cut * sp.vstack([B_sum] * K, format="csr")).tocsr()

                sh_g = R_guide / np.maximum(1e-12, R_guide.sum(axis=1, keepdims=True))
                mask = obs_sk | (sh_g >= c_cut)
                nn_anc = (kind == "B1")

                A_feas = solve_pure_feasibility_lp(
                    K, n_grid, B_occ, B_diag, B_sum, M_cut_unsigned, ungated_sk,
                    b_s, b_gm, b_rk, b_ulo, b_uhi, mask, nonneg_anchors=nn_anc
                )
                lp_ok = A_feas is not None
                milp_used = False
                milp_status = None
                n_bin_used = 0

                if not lp_ok and err_guide <= 48:
                    milp_used = True
                    m_ok, A_m, mask_m, milp_status, n_bin_used = solve_deadband_milp_vec(
                        K, n_grid, B_occ, B_diag, B_sum, M_cut_unsigned, ungated_sk,
                        b_s, b_gm, b_rk, b_qmin, b_qmax, obs_sk, R_guide, err_states,
                        nonneg_anchors=nn_anc, time_limit=10.0
                    )
                    if m_ok:
                        lp_ok = True
                        mask = mask_m

                dt_g = round(time.time() - t_g, 2)
                att_rec = {
                    "Md": Md, "Mh": Mh, "kind": kind, "params": Md * Mh * K,
                    "err_guide": err_guide, "milp_used": milp_used,
                    "milp_status": milp_status, "n_bin": n_bin_used,
                    "lp_0err": lp_ok, "time_s": dt_g,
                }

                if lp_ok:
                    sol = polish_and_quantize_vec(
                        pool, Md, Mh, K, kind, Bd_i, Dd, Bh_i, Dh, Bd_f, Bh_f,
                        B_occ, B_diag, B_sum, M_cut_unsigned, ungated_sk,
                        b_s, b_gm, b_rk, b_ulo, b_uhi, mask, A_guide_kg, nn_anc,
                        S, meta, ws, gd, vers_pairs, r0_v3, dats, pg
                    )
                    if sol is not None:
                        att_rec["verified_int_and_dats"] = True
                        att_rec["scale"] = sol["scale"]
                        att_rec["clamp_neg_zero"] = sol["clamp_neg_zero"]
                        attempts.append(att_rec)
                        solved_witness = sol
                        print(
                            f"    [SOLVED!] {kind} {Md}x{Mh} ({Md*Mh*K}p vs baseline {meta.get('params')}p/{meta.get('train_err')}err): "
                            f"v2/v3/v5=0 ERR! DATs={sol['dat_matches']} last_r={sol['last_r']} (meta={sol['meta_last']}) "
                            f"scale={sol['scale']} clamp0={sol['clamp_neg_zero']} ({dt_g}s)",
                            flush=True,
                        )
                        break
                    else:
                        att_rec["verified_int_and_dats"] = False

                attempts.append(att_rec)
                print(
                    f"    {kind} {Md:>2}x{Mh:<2} ({Md*Mh*K:>4}p): err_guide={err_guide:>3} lp_0err={str(lp_ok):<5} "
                    f"milp={milp_used}(nb={n_bin_used},st={milp_status}) ({dt_g}s)",
                    flush=True,
                )
            if solved_witness is not None:
                break

        if solved_witness is not None:
            npz_path = out_dir / f"exact0err_2d_{pool}_{g_label}.npz"
            np.savez_compressed(
                npz_path,
                A_int=np.array(solved_witness["A_int"], dtype=np.int64),
                Md=solved_witness["Md"],
                Mh=solved_witness["Mh"],
                weathers=np.array(ws, dtype=np.int32),
            )
            sw_meta = {k: v for k, v in solved_witness.items() if k != "A_int"}
            sw_meta["npz_file"] = npz_path.name
        else:
            sw_meta = None

        pool_report["gate_runs"][g_label] = {"attempts": attempts, "solved": sw_meta}
        if g_label == "gates_plus_empirical" and solved_witness is not None:
            grids = [(solved_witness["Md"], solved_witness["Mh"])]

    pool_report["total_time_s"] = round(time.time() - t_start, 2)
    out_json = out_dir / f"exact0err_2d_{pool}.json"
    out_json.write_text(json.dumps(pool_report, indent=2))
    print(f"  Saved pool report -> {out_json} ({pool_report['total_time_s']}s)", flush=True)


def main():
    base_dir = Path(sys.argv[1])
    out_dir = Path(sys.argv[2])
    pools = sys.argv[3:]
    out_dir.mkdir(parents=True, exist_ok=True)
    dats = load_dats(base_dir)
    pg = json.loads((base_dir / "meta/pool_groups.json").read_bytes())
    for pool in pools:
        solve_one_pool(base_dir, out_dir, pool, dats, pg)


if __name__ == "__main__":
    main()
