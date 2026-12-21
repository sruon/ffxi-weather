"""
Local window DP re-bridger around pick mismatches in sparse trajectory intervals.
"""
from collections import defaultdict
import json
import sys
import time
from pathlib import Path
import numpy as np
from scipy import sparse as sp

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

from complete_2d_solver import build_B_occ_csr, load_dats
from tail_2d_closer import fit_boosted_obs_hinge_2d
from regional_b1_solver import basis_1d_b1_any, eval_traj_metrics
from anchored_b1_solver import (
    filter_trusted_anchors,
    load_v5_with_sources,
    verify_and_save_b1,
)
from gap_bridge_solver import (
    EXTRA_GATES,
    EXTRA_PG,
    bridge_all_gaps_fast,
    bridge_segment_cropped,
    synthesize_1022_from_scratch,
)


def make_eval_cums_from_A(A_kg, Md: int, Mh: int, K: int, ws, gd):
    Bd_i, Dd = basis_1d_b1_any(360, Md)
    A_3d = np.transpose(A_kg.reshape(K, Md, Mh), (1, 2, 0))
    day_mh_k = np.tensordot(Bd_i / Dd, A_3d, axes=([1], [0]))
    allowed_mask_pw = {pw: np.array([str(u) not in gd or pw in gd[str(u)] for u in ws], dtype=bool) for pw in ws}
    cache = {}

    def eval_cums(d: int, m: int, pw: int):
        key = (0 if Md == 1 else d, 0 if Mh == 1 else m, pw)
        c = cache.get(key)
        if c is None:
            if Mh == 1:
                raw = np.maximum(0.0, day_mh_k[key[0], 0])
            else:
                h_step = 1440 // Mh
                b0 = (key[1] // h_step) % Mh
                b1 = (b0 + 1) % Mh
                fh = (key[1] % h_step) / h_step
                raw = np.maximum(0.0, (1.0 - fh) * day_mh_k[key[0], b0] + fh * day_mh_k[key[0], b1])
            tot_r = raw.sum()
            w_cut = np.where(256.0 * raw < 10.0 * tot_r, 0.0, raw) if tot_r > 0 else np.ones(K)
            we = np.where(allowed_mask_pw[pw], w_cut, 0.0)
            s_we = we.sum()
            if s_we <= 0:
                we = np.where(allowed_mask_pw[pw], 1.0, 0.0)
                s_we = we.sum()
            c = np.cumsum(we) / s_we
            cache[key] = c
        return c

    return eval_cums


def find_err_indices_in_grows(grows, A_kg, Md: int, Mh: int, K: int, ws, w2k, gd, S):
    eval_cums = make_eval_cums_from_A(A_kg, Md, Mh, K, ws, gd)
    errs = []
    for i in range(1, len(grows)):
        pw = grows[i - 1][1]
        t, w, r = grows[i]
        qu = (int(S[3 * r]) % 100000) / 100000.0
        c = eval_cums((t // 1440) % 360, t % 1440, pw)
        wk = w2k[w]
        c_lo = 0.0 if wk == 0 else float(c[wk - 1])
        c_hi = float(c[wk])
        if not (c_lo <= qu < c_hi):
            errs.append(i)
    return errs


def fit_b1_on_grows(grows, Md: int, Mh: int, ws, w2k, gd, S):
    K = len(ws)
    pairs = [(((t2 // 1440) % 360), t2 % 1440, int(S[3 * r2]) % 100000, w2k[w2], tuple(str(u) not in gd or w1 in gd[str(u)] for u in ws)) for (t1, w1, r1), (t2, w2, r2) in zip(grows, grows[1:])]
    state_map, occ_d, occ_m = {}, [], []
    pair_s = np.zeros(len(pairs), dtype=np.int32)
    qs = np.zeros(len(pairs), dtype=np.float64)
    rks = np.zeros(len(pairs), dtype=np.int32)
    gms = np.zeros((len(pairs), K), dtype=bool)
    for idx, (d, m, q, rk, gm) in enumerate(pairs):
        de, me = (0 if Md == 1 else d), (0 if Mh == 1 else m)
        s = state_map.get((de, me))
        if s is None:
            s = len(occ_d); state_map[(de, me)] = s; occ_d.append(de); occ_m.append(me)
        pair_s[idx], qs[idx], rks[idx], gms[idx] = s, q, rk, gm
    occ_d_arr, occ_m_arr = np.array(occ_d, dtype=np.int32), np.array(occ_m, dtype=np.int32)
    Bd_i, Dd = basis_1d_b1_any(360, Md)
    Bh_i, Dh = basis_1d_b1_any(1440, Mh)
    B_occ = sp.csr_matrix(Bd_i[occ_d_arr] / Dd) if Mh == 1 else build_B_occ_csr(Bd_i / Dd, Bh_i / Dh, occ_d_arr, occ_m_arr, 2)
    A_b, err_b = fit_boosted_obs_hinge_2d(Md, Mh, K, "B1", B_occ, pair_s, qs, rks, gms)
    return A_b, err_b, Bd_i, Bh_i


def rebridge_around_errors(grows, err_indices, A_kg, Md, Mh, S, meta, ws, w2k, gd, trusted, soft_single, dats, zones, pad_days=1):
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
    N = len(cur_grows)
    intervals = []
    for bi in sorted(err_indices):
        if bi >= len(cur_grows):
            continue
        r_bi = cur_grows[bi][2]
        if r_bi in trusted and (r_bi - 1) in trusted:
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
        is_tail = (iR >= len(cur_grows))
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
        seg = bridge_segment_cropped(rL, tL, wL, rR, tR, wR, is_tail, rR_min, rR_max, pre_m20, post_m20, S, ws, w2k, dur, allowed_after, trusted, target_dat, eval_cums, cell_obs, (Mh == 1), beam_cap=650, soft_single_map=soft_single)
        if seg is not None:
            cur_grows = (cur_grows[:iL] + seg + cur_grows[iR:]) if not is_tail else (cur_grows[:iL] + seg)
    return cur_grows


def main():
    base_dir = Path(sys.argv[1])
    out_dir = Path(sys.argv[2])
    pools_raw = sys.argv[3:]
    top_only = "--top" in pools_raw
    pools = [p for p in pools_raw if p != "--top"]
    S = np.load(base_dir / "stream/mt19937_4357.npy", mmap_mode="r")
    gv4 = json.loads((base_dir / "meta/gates.json").read_bytes())
    pg = json.loads((base_dir / "meta/pool_groups.json").read_bytes())
    dats = load_dats(base_dir)

    for pool in pools:
        if any(out_dir.glob(f"*_b1_{pool}.json")):
            print(f"[SKIP {pool}: already solved]", flush=True)
            continue
        t_p = time.time()
        v5_full = load_v5_with_sources(base_dir / f"rolls/current/{pool}.txt")
        gd = dict(gv4.get(pool, EXTRA_GATES.get(pool, {})))
        zones = [z for z in (pg.get(pool) or EXTRA_PG.get(pool, [])) if z in dats]
        soft_s = {r: (t, w) for t, q, w, r, src, ism in v5_full if not ism}

        if pool == "1022":
            grows, meta, trusted, multi_rows, filtered_outliers = synthesize_1022_from_scratch(S, v5_full, dats, zones, gd)
            if grows is None:
                print("[ABORT 1022]", flush=True); continue
            ws = [int(x) for x in meta["weathers"]]
            out_tag = "standalone_b1" if not filtered_outliers else "screened_b1"
        else:
            meta = json.loads((base_dir / f"meta/pools/{pool}.json").read_bytes())
            if pool == "1048":
                meta["dur"]["19"] = [780, 60]
            ws = [int(x) for x in meta["weathers"]]
            grows = [(int(s[0]), int(s[1]), int(s[2])) for l in (base_dir / f"meta/pools/{pool}.txt").read_text().splitlines() if l.strip() and not l.startswith("#") and int((s := l.split())[0]) < 3110400]
            trusted, multi_rows, filtered_outliers = filter_trusted_anchors(pool, grows, S, meta, gd, v5_full)
            if pool == "1009":
                trusted = {r: (t, w) for t, q, w, r, _, _ in v5_full}
                filtered_outliers = []
            out_tag = "standalone_b1" if not filtered_outliers else "screened_b1"
            grows_try = bridge_all_gaps_fast(pool, grows, S, meta, gd, trusted, dats, zones, is_1d_day=(pool == "1009"))
            b0, g0, vm0, _, bd0, _ = eval_traj_metrics(grows_try, S, meta, gd, {"v5": trusted}, dats, zones)
            if pool == "1026" or b0 or g0 or vm0["v5"] > 0 or bd0:
                trusted = {r: (t, w) for t, w, r, _ in multi_rows}
                out_tag = "screened_b1"
                grows = bridge_all_gaps_fast(pool, grows, S, meta, gd, trusted, dats, zones, is_1d_day=(pool == "1009"), soft_single_map=soft_s)
            else:
                grows = grows_try

        K = len(ws); w2k = {w: i for i, w in enumerate(ws)}
        brk_idx, gate_v, v_mis, _, bad_days, _ = eval_traj_metrics(grows, S, meta, gd, {"v5": trusted}, dats, zones)
        print(f"\n=== EM POLISH POOL {pool} (rolls={len(grows)}, multi={len(multi_rows)}, brk={len(brk_idx)}, bad_dat={len(bad_days)}) ===", flush=True)
        if brk_idx or gate_v or v_mis["v5"] > 0 or bad_days:
            continue

        if pool == "1009":
            ladder = [(36, 1), (72, 1), (360, 1), (36, 48), (72, 48), (72, 96), (72, 144)]
        elif top_only:
            ladder = [(72, 96), (72, 144)]
        else:
            ladder = [(36, 48), (36, 96), (72, 48), (72, 96), (36, 144), (72, 144)]
        solved = False
        for Md, Mh in ladder:
            if any(out_dir.glob(f"*_b1_{pool}.json")):
                break
            cur_g = list(grows)
            for em_it in range(4):
                t0 = time.time()
                A_b, err_b, Bd_i, Bh_i = fit_b1_on_grows(cur_g, Md, Mh, ws, w2k, gd, S)
                print(f"  [EM {em_it}] B1 {Md:>3}x{Mh:<3} ({Md*Mh*K:>5}p): traj_err={err_b:>3} ({round(time.time()-t0, 2)}s)", flush=True)
                if err_b == 0:
                    tag_try = "standalone_b1" if sum(1 for tv, qv, wv, rv, _, _ in v5_full if dict((r, (t, w)) for t, w, r in cur_g).get(rv) != (tv, wv)) == 0 else "screened_b1"
                    sol = verify_and_save_b1(pool, tag_try, out_dir, Md, Mh, K, Bd_i, Bh_i, A_b, S, meta, ws, gd, cur_g[0], cur_g[-1][2], multi_rows, v5_full, filtered_outliers, dats, zones)
                    if sol is not None:
                        print(f"    *** SOLVED {tag_try.upper()} POOL {pool} AT B1 {Md}x{Mh} (EM={em_it}, scale={sol['scale']})! multi={sol['multi_source_rows']}/{sol['multi_source_rows']} v5={sol['v5_matched_rows']}/{sol['v5_total_rows']} (quar={sol['filtered_outlier_count']}) DATs={sol['dat_matches']} ({round(time.time()-t_p, 1)}s) ***", flush=True)
                        solved = True
                        break
                if err_b > (15 if top_only else 90) or em_it == 3:
                    break
                errs = find_err_indices_in_grows(cur_g, A_b, Md, Mh, K, ws, w2k, gd, S)
                nxt_g = rebridge_around_errors(cur_g, errs, A_b, Md, Mh, S, meta, ws, w2k, gd, trusted, soft_s, dats, zones, pad_days=1)
                b2, g2, vm2, _, bd2, _ = eval_traj_metrics(nxt_g, S, meta, gd, {"v5": trusted}, dats, zones)
                if b2 or g2 or vm2["v5"] > 0 or bd2 or nxt_g == cur_g:
                    break
                cur_g = nxt_g
            if solved:
                break


if __name__ == "__main__":
    main()
