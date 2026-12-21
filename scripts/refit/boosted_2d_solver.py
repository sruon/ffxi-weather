"""
Iteratively reweighted L-BFGS margin booster for complete 2D seasonal x hourly pools.
"""
import json
import math
import os
import sys
import time
from pathlib import Path
import numpy as np
from scipy import sparse as sp
from scipy.optimize import minimize

HERE = Path(__file__).resolve().parent
ROOT = Path(os.environ["FFXI_WEATHER_WORK_ROOT"]) if "FFXI_WEATHER_WORK_ROOT" in os.environ else HERE.parents[1]
sys.path.insert(0, str(HERE))
from complete_2d_solver import (
    basis_1d_int,
    build_B_occ_csr,
    build_pairs_for_gates,
    load_dats,
    load_pool_data,
    polish_and_quantize_vec,
    solve_pure_feasibility_lp,
)
from spatial_2d_solver import solve_spatial_contour_unlocked_2d


def eval_exact_float_errors(A_kg: np.ndarray, B_occ: sp.csr_matrix, K: int, pair_s: np.ndarray, qs: np.ndarray, rks: np.ndarray, gms: np.ndarray):
    R_occ = np.maximum(0.0, B_occ @ A_kg.T)
    rs = R_occ.sum(axis=1, keepdims=True)
    W_occ = np.where(256.0 * R_occ < 10.0 * rs, 0.0, R_occ)
    We = np.where(gms, W_occ[pair_s], 0.0)
    tot = We.sum(axis=1)
    ks = np.arange(K)[None, :]
    clt = np.where(gms & (ks < rks[:, None]), We, 0.0).sum(axis=1)
    cle = np.where(gms & (ks <= rks[:, None]), We, 0.0).sum(axis=1)
    ok = (tot > 0.0) & (100000.0 * clt <= qs * tot) & (qs * tot < 100000.0 * cle)
    bad = np.flatnonzero(~ok)
    return int(len(bad)), bad, R_occ


def fit_boosted_2d(
    Md: int, Mh: int, K: int, kind: str,
    B_occ: sp.csr_matrix, pair_s: np.ndarray, qs: np.ndarray, rks: np.ndarray, gms: np.ndarray,
):
    n_grid = Md * Mh
    BT = B_occ.T.tocsr()
    u_s = qs / 100000.0
    ks = np.arange(K)[None, :]
    lt = gms & (ks < rks[:, None])
    le = gms & (ks <= rks[:, None])
    hlt = lt.any(axis=1)
    hgt = (gms & (ks > rks[:, None])).any(axis=1)
    c_f = 10.0 / 256.0
    nonneg_A = (kind == "B1")

    rw = np.ones(len(qs), dtype=np.float64)

    def fg(xv, tc, mg, reg):
        A_kg = xv.reshape(K, n_grid)
        R_occ = B_occ @ A_kg.T
        Rp = np.where(R_occ > 0.0, R_occ, 0.0)
        dRp = (R_occ > 0.0).astype(np.float64)

        neg = np.where(R_occ < 0.0, R_occ, 0.0)
        loss_neg = 4.0 * float((neg * neg).sum())
        dR = 8.0 * neg

        # Ensure positive row sum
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

        v1 = np.where(hlt, np.maximum(0.0, clt - u_s + mg), 0.0)
        v2 = np.where(hgt, np.maximum(0.0, u_s - cle + mg), 0.0)
        loss_p = float(np.dot(rw, v1 * v1 + v2 * v2))

        gWe = (2.0 * rw * v1 / tot)[:, None] * (lt.astype(np.float64) - clt[:, None] * gms)
        gWe += (2.0 * rw * v2 / tot)[:, None] * (cle[:, None] * gms - le.astype(np.float64))
        gW_occ = np.zeros_like(W_occ)
        np.add.at(gW_occ, pair_s, np.where(gms, gWe, 0.0))

        dsig = gW_occ * Rp * sig * (1.0 - sig) / tc
        gsh = dsig / rs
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

    bnds = [(0.0, 5.0)] * (K * n_grid) if nonneg_A else [(-3.0, 5.0)] * (K * n_grid)
    x = np.full(K * n_grid, 1.0 / K, dtype=np.float64)

    # Warmup smooth phases
    x = minimize(fg, x, args=(0.012, 0.0015, 0.003), jac=True, bounds=bnds, method="L-BFGS-B", options={"maxiter": 90}).x
    x = minimize(fg, x, args=(0.0025, 0.0006, 0.0003), jac=True, bounds=bnds, method="L-BFGS-B", options={"maxiter": 120}).x

    best_A = x.reshape(K, n_grid).copy()
    best_err, best_bad, best_R = eval_exact_float_errors(best_A, B_occ, K, pair_s, qs, rks, gms)
    if best_err == 0:
        return best_A, best_R, 0, set()

    # 7 AdaBoost rounds focusing gradient directly on failing rolls!
    schedule = [
        (0.0012, 0.00035, 1e-5, 110, 5.0),
        (0.0007, 0.00025, 0.0,  110, 5.0),
        (0.0004, 0.00018, 0.0,  110, 5.0),
        (0.00025, 0.00012, 0.0, 120, 4.0),
        (0.00015, 0.00008, 0.0, 120, 4.0),
        (0.00010, 0.00006, 0.0, 140, 4.0),
        (0.00006, 0.00004, 0.0, 140, 6.0),
        (0.00004, 0.00002, 0.0, 150, 6.0),
        (0.000025,0.000015,0.0, 150, 6.0),
    ]
    for tc, mg, reg, mit, mult in schedule:
        _, bad_cur, _ = eval_exact_float_errors(x.reshape(K, n_grid), B_occ, K, pair_s, qs, rks, gms)
        if len(bad_cur) == 0:
            best_A = x.reshape(K, n_grid).copy()
            _, _, best_R = eval_exact_float_errors(best_A, B_occ, K, pair_s, qs, rks, gms)
            return best_A, best_R, 0, set()
        if len(bad_cur) > 180:
            # Too coarse to reach 0 errors; don't waste rounds!
            break
        rw[bad_cur] = np.minimum(250000.0, rw[bad_cur] * mult)
        x = minimize(fg, x, args=(tc, mg, reg), jac=True, bounds=bnds, method="L-BFGS-B", options={"maxiter": mit}).x
        e_now, bad_now, R_now = eval_exact_float_errors(x.reshape(K, n_grid), B_occ, K, pair_s, qs, rks, gms)
        if e_now < best_err:
            best_err = e_now
            best_A = x.reshape(K, n_grid).copy()
            best_bad = bad_now
            best_R = R_now
        if best_err == 0:
            return best_A, best_R, 0, set()

    return best_A, best_R, best_err, set(int(pair_s[i]) for i in best_bad)


def verify_direct_quantize_2d(pool, Md, Mh, K, kind, Bd_i, Dd, Bh_i, Dh, A_kg, S_stream, meta, ws, gd, vers_pairs, r0_v3, dats, pg):
    """Fast direct integer quantization check when `fit_boosted_2d` already hit literally `0` float errors!"""
    A_abk = np.transpose(A_kg.reshape(K, Md, Mh), (1, 2, 0))
    d_nz = [[(int(a), int(Bd_i[d, a])) for a in range(Md) if Bd_i[d, a] != 0] for d in range(360)]
    m_nz = [[(int(b), int(Bh_i[m, b])) for b in range(Mh) if Bh_i[m, b] != 0] for m in range(1440)]
    clamp_modes = [False] if kind == "B1" else [True, False]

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
        if tot <= 0:
            return None
        return [0 if 256 * v < 10 * tot else v for v in row]

    for clamp0 in clamp_modes:
        for sc in (65535, 250000, 1000000, 10000000):
            mx = float(np.max(np.abs(A_abk)))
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

            # Check full 2,160-day t=0 DAT free-run!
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
                    "scale": sc, "clamp_neg_zero": clamp0,
                    "nonneg_anchors": bool(int(A_int.min()) >= 0),
                    "ver_errs": ver_errs, "last_r": r - 1, "meta_last": int(meta["last"]),
                    "dat_matches": dat_matches, "A_int": A_py,
                }
    return None


def run_boosted(base_dir: Path, out_dir: Path, pools: list[str]):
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
        ("CR3", 24, 48),
        ("CR3", 36, 48),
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

        print(f"\n=== BOOSTED L-BFGS-B + MICRO-MILP: POOL {pool} (K={K}, N={len(pairs_v3)}, baseline={meta.get('params')}p/{meta.get('train_err')}err, gates={g_label}) ===", flush=True)
        for kind, Md, Mh in ladder:
            t0 = time.time()
            nnz_1d = 4 if kind == "CR3" else 2
            Bd_i, Dd = basis_1d_int(360, Md, kind)
            Bh_i, Dh = basis_1d_int(1440, Mh, kind)
            Bd_f, Bh_f = Bd_i / Dd, Bh_i / Dh
            B_occ = build_B_occ_csr(Bd_f, Bh_f, occ_d_arr, occ_m_arr, nnz_1d)

            A_b, R_b, err_b, err_states = fit_boosted_2d(Md, Mh, K, kind, B_occ, pair_s, qs, rks, gms)
            dt_b = round(time.time() - t0, 2)
            print(f"  {kind:<3} {Md:>2}x{Mh:<2} ({Md*Mh*K:>5}p): boosted_err={err_b:>3} ({dt_b}s)", flush=True)

            sol = None
            if err_b == 0:
                sol = verify_direct_quantize_2d(pool, Md, Mh, K, kind, Bd_i, Dd, Bh_i, Dh, A_b, S, meta, ws, gd, vers_pairs, r0_v3, dats, pg)
                if sol is None:
                    # Polish margins via LP!
                    win_mask = obs_sk | ((256.0 * R_b) >= (10.0 * np.maximum(1e-12, R_b.sum(axis=1, keepdims=True))))
                    B_diag = sp.block_diag([B_occ] * K, format="csr")
                    B_sum = sp.hstack([B_occ] * K, format="csr")
                    M_cut_u = (B_diag - (10.0 / 256.0) * sp.vstack([B_sum] * K, format="csr")).tocsr()
                    sol = polish_and_quantize_vec(pool, Md, Mh, K, kind, Bd_i, Dd, Bh_i, Dh, Bd_f, Bh_f, B_occ, B_diag, B_sum, M_cut_u, ungated_sk, b_s, b_gm, b_rk, b_qmin / 100000.0, b_qmax / 100000.0, win_mask, A_b, (kind == "B1"), S, meta, ws, gd, vers_pairs, r0_v3, dats, pg)
            elif err_b <= 8:
                # Only 1..8 errors left! Run ultra-small Micro-MILP (`max_bins=30`) right around those `<= 8` states!
                ok_m, A_m, mask_m, st_m, nb_m, _ = solve_spatial_contour_unlocked_2d(
                    Md, Mh, K, kind, B_occ, occ_d_arr, occ_m_arr,
                    ungated_sk, obs_sk, b_s, b_gm, b_rk, b_qmin, b_qmax,
                    R_b, err_states, max_bins=30, time_limit=12.0,
                )
                print(f"    -> Micro-MILP (nb={nb_m}, st={st_m}): ok={ok_m}", flush=True)
                if ok_m:
                    e_m, _, _ = eval_exact_float_errors(A_m, B_occ, K, pair_s, qs, rks, gms)
                    if e_m == 0:
                        sol = verify_direct_quantize_2d(pool, Md, Mh, K, kind, Bd_i, Dd, Bh_i, Dh, A_m, S, meta, ws, gd, vers_pairs, r0_v3, dats, pg)
                        if sol is None:
                            B_diag = sp.block_diag([B_occ] * K, format="csr")
                            B_sum = sp.hstack([B_occ] * K, format="csr")
                            M_cut_u = (B_diag - (10.0 / 256.0) * sp.vstack([B_sum] * K, format="csr")).tocsr()
                            sol = polish_and_quantize_vec(pool, Md, Mh, K, kind, Bd_i, Dd, Bh_i, Dh, Bd_f, Bh_f, B_occ, B_diag, B_sum, M_cut_u, ungated_sk, b_s, b_gm, b_rk, b_qmin / 100000.0, b_qmax / 100000.0, mask_m, A_m, (kind == "B1"), S, meta, ws, gd, vers_pairs, r0_v3, dats, pg)

            if sol is not None:
                print(f"    *** SOLVED POOL {pool} AT {kind} {Md}x{Mh} ({Md*Mh*K}p)! v2/v3/v5={sol['ver_errs']} DATs={sol['dat_matches']} last_r={sol['last_r']}/{sol['meta_last']} ({round(time.time()-t_p,1)}s) ***", flush=True)
                np.savez_compressed(out_dir / f"exact0err_2d_{pool}_boosted.npz", A_int=np.array(sol["A_int"], dtype=np.int64), Md=Md, Mh=Mh, kind=kind, weathers=np.array(ws))
                meta_sol = {k: v for k, v in sol.items() if k != "A_int"}
                meta_sol["gate_mode"] = g_label
                meta_sol["unrecorded_gates"] = unrecorded
                (out_dir / f"exact0err_2d_{pool}_boosted.json").write_text(json.dumps(meta_sol, indent=2))
                break


if __name__ == "__main__":
    bdir = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT
    odir = Path(sys.argv[2]) if len(sys.argv) > 2 else (ROOT / "witnesses/complete_2d")
    plist = sys.argv[3:] if len(sys.argv) > 3 else ["1040", "1037", "1032", "1031", "1006", "1041", "1036"]
    run_boosted(bdir, odir, plist)
