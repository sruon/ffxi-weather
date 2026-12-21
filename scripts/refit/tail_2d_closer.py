"""
Fast boundary-margin closer for tightly constrained 2D regional weather pools.
"""
import json
import sys
import time
from pathlib import Path
import numpy as np
from scipy import sparse as sp
from scipy.optimize import minimize

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

from complete_2d_solver import (
    basis_1d_int,
    build_B_occ_csr,
    build_pairs_for_gates,
    load_dats,
    load_pool_data,
)
from boosted_2d_solver import eval_exact_float_errors


def verify_direct_quantize_wide(pool, Md, Mh, K, kind, Bd_i, Dd, Bh_i, Dh, A_kg, S_stream, meta, ws, gd, vers_pairs, r0_v3, dats, pg):
    """Direct pure-integer quantization across scales up to `10^13` (`53`-bit float64 fidelity, `<1s`, zero LP stalls)."""
    A_abk = np.transpose(A_kg.reshape(K, Md, Mh), (1, 2, 0))
    d_nz = [[(int(a), int(Bd_i[d, a])) for a in range(Md) if Bd_i[d, a] != 0] for d in range(360)]
    m_nz = [[(int(b), int(Bh_i[m, b])) for b in range(Mh) if Bh_i[m, b] != 0] for m in range(1440)]
    clamp_modes = [False] if kind == "B1" else [True, False]
    mx = float(np.max(np.abs(A_abk)))
    if mx <= 0.0:
        return None

    def eval_dm(A_py, d, m, clamp0):
        row = [0] * K
        for a, wa in d_nz[d]:
            Aa = A_py[a]
            for b, wb in m_nz[m]:
                wab = wa * wb
                Aab = Aa[b]
                for k in range(K):
                    row[k] += wab * Aab[k]
        if clamp0:
            for k in range(K):
                if row[k] < 0:
                    row[k] = 0
        tot = sum(row)
        if tot <= 0 or any(v < 0 for v in row):
            return None
        return [0 if 256 * v < 10 * tot else v for v in row]

    ec = meta.get("end_cands") or [int(meta["last"]), int(meta["last"])]
    GRP = [1, 1, 2, 2, 4, 4, 6, 6, 8, 8, 10, 10, 12, 12, 14, 14, 16, 16, 18, 18]

    for clamp0 in clamp_modes:
        for sc in (65535, 250000, 1_000_000, 10_000_000, 100_000_000, 1_000_000_000, 100_000_000_000, 10_000_000_000_000):
            A_int = np.rint((A_abk / mx) * sc).astype(np.int64)
            A_py = A_int.tolist()
            cache = {}
            ok_all = True
            ver_errs = {}
            for ver in ("v3", "v2", "v5"):
                errs = 0
                for _, d, m, q, rk, gm in vers_pairs[ver]:
                    wc_b = cache.get((d, m))
                    if wc_b is None:
                        wc_b = eval_dm(A_py, d, m, clamp0)
                        if wc_b is None:
                            errs += 1; break
                        cache[(d, m)] = wc_b
                    wc = [wc_b[k] if gm[k] else 0 for k in range(K)]
                    tot = sum(wc)
                    if not (tot > 0 and 100000 * sum(wc[:rk]) <= q * tot < 100000 * sum(wc[:rk + 1])):
                        errs += 1; break
                ver_errs[ver] = errs
                if errs > 0:
                    ok_all = False; break
            if not ok_all:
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
                    wc_b = cache.get(key)
                    if wc_b is None:
                        wc_b = eval_dm(A_py, key[0], key[1], clamp0)
                        if wc_b is None:
                            aborted = True; break
                        cache[key] = wc_b
                    wc = [wc_b[k] if (str(ws[k]) not in gd or pw in gd[str(ws[k])]) else 0 for k in range(K)]
                    tot = sum(wc)
                    if tot <= 0:
                        aborted = True; break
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

            last_r = r - 1
            pred = []
            for dy in range(2160):
                rk = sorted((-((sum(mins[dy][u] for u in range(20) if GRP[u] == g) * (5 if g >= 4 else 4)) // 4), g) for g in range(20))
                rr = sorted((-mins[dy][u], u) for u in range(5, 20, 2) if mins[dy][u] >= 60)
                pred.append([rk[0][1], rk[1][1] if -rk[1][0] >= 300 else -1, rr[0][1] if rr else -1])
            zones = [z for z in pg.get(pool, []) if z in dats]
            dat_matches = {int(z): sum(1 for dy in range(2160) if pred[dy] == dats[z][dy]) for z in zones}
            if int(ec[0]) <= last_r <= int(ec[-1]) and all(v == 2160 for v in dat_matches.values()):
                return {
                    "Md": Md,
                    "Mh": Mh,
                    "kind": kind,
                    "params": Md * Mh * K,
                    "scale": sc,
                    "clamp_neg_zero": clamp0,
                    "nonneg_anchors": bool(np.all(A_int >= 0)),
                    "ver_errs": ver_errs,
                    "last_r": last_r,
                    "meta_last": int(meta["last"]),
                    "meta_end_cands": ec,
                    "dat_matches": dat_matches,
                    "A_int": A_py,
                }
    return None


def fit_boosted_obs_hinge_2d(
    Md: int, Mh: int, K: int, kind: str,
    B_occ: sp.csr_matrix, pair_s: np.ndarray, qs: np.ndarray, rks: np.ndarray, gms: np.ndarray,
):
    n_grid = Md * Mh
    BT = B_occ.T.tocsr()
    u_s = qs / 100000.0
    n_pairs = len(qs)
    ar_p = np.arange(n_pairs)
    ks = np.arange(K)[None, :]
    lt = gms & (ks < rks[:, None])
    le = gms & (ks <= rks[:, None])
    hlt = lt.any(axis=1)
    hgt = (gms & (ks > rks[:, None])).any(axis=1)
    c_f = 10.0 / 256.0
    nonneg_A = (kind == "B1")

    rw = np.ones(n_pairs, dtype=np.float64)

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

        # Direct active-share hinge preventing `obs_w` from getting trapped in the `sig == 0` dead zone `< 10/256`!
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

    bnds = [(0.0, 6.0)] * (K * n_grid) if nonneg_A else [(-3.5, 6.0)] * (K * n_grid)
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
        if len(bad_cur) > 900:
            break
        rw[:] = np.maximum(1.0, 0.60 * rw)
        rw[bad_cur] = np.minimum(500_000.0, rw[bad_cur] * mult + 40.0)
        x = minimize(fg, x, args=(tc, mlo, mhi, reg), jac=True, bounds=bnds, method="L-BFGS-B", options={"maxiter": mit}).x
        e_now, _, _ = eval_exact_float_errors(x.reshape(K, n_grid), B_occ, K, pair_s, qs, rks, gms)
        if e_now < best_err:
            best_err = e_now
            best_A = x.reshape(K, n_grid).copy()
        if best_err == 0:
            return best_A, 0

    if 1 <= best_err <= 20:
        rng = np.random.default_rng(4357)
        for j_try in range(8):
            sigma = 0.008 if j_try % 2 == 0 else 0.022
            xj = best_A.ravel() + rng.normal(0.0, sigma, size=K * n_grid)
            xj = np.clip(xj, 0.0 if nonneg_A else -3.5, 6.0)
            _, bad_b, _ = eval_exact_float_errors(best_A, B_occ, K, pair_s, qs, rks, gms)
            rw[:] = 1.0
            rw[bad_b] = 2000.0
            for tc_j, mlo_j, mhi_j, mit_j in [
                (0.00040, 0.000015, 0.000020, 220),
                (0.00010, 0.000002, 0.000004, 240),
                (0.000025, 0.0000004, 0.0000018, 260),
                (0.000010, 0.0000002, 0.0000012, 260),
            ]:
                xj = minimize(fg, xj, args=(tc_j, mlo_j, mhi_j, 0.0), jac=True, bounds=bnds, method="L-BFGS-B", options={"maxiter": mit_j}).x
                e_j, bad_j, _ = eval_exact_float_errors(xj.reshape(K, n_grid), B_occ, K, pair_s, qs, rks, gms)
                if e_j < best_err:
                    best_err = e_j
                    best_A = xj.reshape(K, n_grid).copy()
                if best_err == 0:
                    return best_A, 0
                rw[:] = np.maximum(1.0, 0.5 * rw)
                rw[bad_j] = np.minimum(500_000.0, rw[bad_j] * 10.0 + 600.0)

    return best_A, best_err


POOL_LADDERS = {
    "1045": [
        ("CR3", 72, 96),
        ("CR3", 72, 144),
        ("B1", 72, 144),
    ],
    "1044": [
        ("B1", 36, 96),
        ("B1", 24, 144),
        ("B1", 36, 144),
        ("CR3", 36, 144),
        ("B1", 72, 96),
        ("B1", 72, 144),
        ("B1", 36, 288),
    ],
    "1033": [
        ("B1", 72, 96),
        ("CR3", 36, 96),
        ("B1", 90, 96),
        ("B1", 120, 96),
        ("B1", 72, 144),
        ("B1", 90, 144),
        ("B1", 72, 288),
    ],
}


def main():
    base_dir = Path(sys.argv[1])
    out_dir = Path(sys.argv[2])
    pools = sys.argv[3:]
    out_dir.mkdir(parents=True, exist_ok=True)
    dats = load_dats(base_dir)
    pg = json.loads((base_dir / "meta/pool_groups.json").read_bytes())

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
        for idx, (_, d, m, q, rk, gm) in enumerate(pairs_v3):
            s = state_map.get((d, m))
            if s is None:
                s = len(occ_d); state_map[(d, m)] = s; occ_d.append(d); occ_m.append(m)
            pair_s[idx], qs[idx], rks[idx], gms[idx] = s, q, rk, gm

        occ_d_arr = np.array(occ_d, dtype=np.int32)
        occ_m_arr = np.array(occ_m, dtype=np.int32)

        print(f"\n=== CLOSE FINAL-3 FAST: POOL {pool} (K={K}, N={len(pairs_v3)}, gates={g_label}) ===", flush=True)
        for kind, Md, Mh in POOL_LADDERS[pool]:
            t0 = time.time()
            nnz_1d = 4 if kind == "CR3" else 2
            Bd_i, Dd = basis_1d_int(360, Md, kind)
            Bh_i, Dh = basis_1d_int(1440, Mh, kind)
            B_occ = build_B_occ_csr(Bd_i / Dd, Bh_i / Dh, occ_d_arr, occ_m_arr, nnz_1d)

            A_b, err_b = fit_boosted_obs_hinge_2d(Md, Mh, K, kind, B_occ, pair_s, qs, rks, gms)
            dt_b = round(time.time() - t0, 2)
            print(f"  {kind:<3} {Md:>3}x{Mh:<3} ({Md*Mh*K:>6}p): err={err_b:>3} ({dt_b}s)", flush=True)

            if err_b == 0:
                sol = verify_direct_quantize_wide(pool, Md, Mh, K, kind, Bd_i, Dd, Bh_i, Dh, A_b, S, meta, ws, gd, vers_pairs, r0_v3, dats, pg)
                if sol is not None:
                    print(f"    *** SOLVED POOL {pool} AT {kind} {Md}x{Mh} ({Md*Mh*K}p, scale={sol['scale']})! v2/v3/v5={sol['ver_errs']} DATs={sol['dat_matches']} last_r={sol['last_r']}/{sol['meta_last']} ({round(time.time()-t_p,1)}s) ***", flush=True)
                    np.savez_compressed(out_dir / f"exact0err_2d_{pool}_boosted.npz", A_int=np.array(sol["A_int"], dtype=np.int64), Md=Md, Mh=Mh, kind=kind, weathers=np.array(ws))
                    meta_sol = {k: v for k, v in sol.items() if k != "A_int"}
                    meta_sol["gate_mode"] = g_label
                    meta_sol["unrecorded_gates"] = unrecorded
                    (out_dir / f"exact0err_2d_{pool}_boosted.json").write_text(json.dumps(meta_sol, indent=2))
                    break


if __name__ == "__main__":
    main()
