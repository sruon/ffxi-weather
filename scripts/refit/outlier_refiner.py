"""
Barrier-guided interval re-bridger for resolving single-source boundary conflicts.
"""
from collections import defaultdict
import json
import sys
import time
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

from complete_2d_solver import load_dats
from regional_b1_solver import eval_traj_metrics
from anchored_b1_solver import load_v5_with_sources, verify_and_save_b1
from gap_bridge_solver import EXTRA_GATES, EXTRA_PG, bridge_all_gaps_fast, bridge_segment_cropped
from gap_polisher import (
    find_err_indices_in_grows,
    fit_b1_on_grows,
    make_eval_cums_from_A,
    rebridge_around_errors,
)


def load_raw_checks_by_pool(base_dir: Path) -> dict[str, dict[int, tuple[int, int]]]:
    out: dict[str, dict[int, tuple[int, int]]] = defaultdict(dict)
    p = base_dir / "meta/raw_checks.json"
    if p.exists():
        for c in json.loads(p.read_bytes()).get("checks", []):
            out[str(c["pool"])][int(c["rank"])] = (int(c["tick"]), int(c["weather"]))
    p_all = base_dir / "meta/extra_checks.json"
    if p_all.exists():
        for pool_k, pdata in json.loads(p_all.read_bytes()).get("pools", {}).items():
            for x in pdata.get("placed", []):
                if not x.get("conflicting"):
                    out[str(pool_k)][int(x["rank"])] = (int(x["tick"]), int(x["weather"]))
    return dict(out)


def surgical_barrier_rebridge(cur_g, errs, A_b, Md, Mh, S, meta, ws, w2k, gd, trusted, dats, zones, pad_d: int):
    K = len(ws)
    dur = {int(k): (int(v[0]), int(v[1])) for k, v in meta["dur"].items()}
    allowed_after = {pw: [w for w in ws if str(w) not in gd or pw in gd[str(w)]] for pw in ws}
    eval_cums = make_eval_cums_from_A(A_b, Md, Mh, K, ws, gd)
    ec = meta.get("end_cands") or [int(meta["last"]), int(meta["last"])]
    rR_min, rR_max = int(ec[0]), int(ec[-1])

    intervals = []
    for bi in sorted(errs):
        if bi >= len(cur_g):
            continue
        r_bi = cur_g[bi][2]
        if r_bi in trusted and (r_bi - 1) in trusted:
            continue
        t_bi = cur_g[bi][0]
        dy_lo, dy_hi = max(0, t_bi // 1440 - pad_d), min(2159, t_bi // 1440 + pad_d)
        iL = bi
        while iL > 0 and cur_g[iL][0] > dy_lo * 1440:
            iL -= 1
        while iL > 0 and (cur_g[iL][0] // 1440) == ((cur_g[iL][0] + dur[cur_g[iL][1]][0] + int(S[3 * cur_g[iL][2] + 1]) % dur[cur_g[iL][1]][1]) // 1440):
            iL -= 1
        iR = bi + 1
        while iR < len(cur_g) and cur_g[iR][0] < (dy_hi + 1) * 1440:
            iR += 1
        while iR < len(cur_g) and (cur_g[iR][0] // 1440) == ((cur_g[iR][0] + dur[cur_g[iR][1]][0] + int(S[3 * cur_g[iR][2] + 1]) % dur[cur_g[iR][1]][1]) // 1440):
            iR += 1
        if intervals and iL <= intervals[-1][1]:
            intervals[-1] = (intervals[-1][0], max(intervals[-1][1], iR))
        else:
            intervals.append((iL, iR))

    err_set = set(errs)
    cell_obs = defaultdict(list)
    h_bin = max(1, 1440 // Mh) if Mh > 1 else 1440
    for idx_g in range(1, len(cur_g)):
        pw_e = cur_g[idx_g - 1][1]
        te, we, re = cur_g[idx_g]
        gm_e = tuple(u in allowed_after[pw_e] for u in ws)
        qe = int(S[3 * re]) % 100000
        if idx_g in err_set:
            if re not in trusted:
                ce = eval_cums((te // 1440) % 360, te % 1440, pw_e)
                wk_pred = min(K - 1, int(np.searchsorted(ce, qe / 100000.0, side="right")))
                if w2k[we] < wk_pred:
                    cell_obs[((te // 1440) % 360, 0 if Mh == 1 else (te % 1440), gm_e)].append((max(0, qe - 1), wk_pred))
                elif w2k[we] > wk_pred:
                    cell_obs[((te // 1440) % 360, 0 if Mh == 1 else (te % 1440), gm_e)].append((min(99999, qe + 1), wk_pred))
            continue
        dg, mg, wkg = (te // 1440) % 360, (0 if Mh == 1 else te % 1440), w2k[we]
        if re in trusted and (re - 1) in trusted:
            b0 = (mg // min(10, h_bin)) * min(10, h_bin)
            for ma in range(b0, min(1440, b0 + min(10, h_bin))):
                cell_obs[(dg, 0 if Mh == 1 else ma, gm_e)].append((qe, wkg))
        else:
            cell_obs[(dg, mg, gm_e)].append((qe, wkg))

    nxt_g = list(cur_g)
    target_dat = dats[zones[0]] if zones else None
    for iL, iR in reversed(intervals):
        rL = nxt_g[iL][2]
        tL, wL = trusted.get(rL, (nxt_g[iL][0], nxt_g[iL][1]))
        is_tail = (iR >= len(nxt_g))
        rR, tR, wR = (0, 0, 0) if is_tail else (nxt_g[iR][2], *trusted.get(nxt_g[iR][2], (nxt_g[iR][0], nxt_g[iR][1])))
        dyL = tL // 1440
        pre_m20 = [0] * 20
        for ii in range(max(0, iL - 35), iL):
            ti, wi, ri = nxt_g[ii]
            ei = min(tL, ti + dur[wi][0] + int(S[3 * ri + 1]) % dur[wi][1])
            if ei > dyL * 1440 and ti < tL:
                pre_m20[wi] += min(ei, (dyL + 1) * 1440) - max(ti, dyL * 1440)
        post_m20 = [0] * 20
        if not is_tail and tR < 3110400:
            dyR = tR // 1440
            for ii in range(iR, min(len(nxt_g), iR + 35)):
                ti, wi, ri = nxt_g[ii]
                if ti >= (dyR + 1) * 1440:
                    break
                ei = min(3110400, ti + dur[wi][0] + int(S[3 * ri + 1]) % dur[wi][1])
                if ei > dyR * 1440:
                    post_m20[wi] += min(ei, (dyR + 1) * 1440) - max(ti, dyR * 1440)
        seg = bridge_segment_cropped(rL, tL, wL, rR, tR, wR, is_tail, rR_min, rR_max, pre_m20, post_m20, S, ws, w2k, dur, allowed_after, trusted, target_dat, eval_cums, cell_obs, (Mh == 1), beam_cap=950, soft_single_map=None)
        if seg is not None:
            nxt_g = (nxt_g[:iL] + seg + nxt_g[iR:]) if not is_tail else (nxt_g[:iL] + seg)
    return nxt_g


def solve_pool_surgical(base_dir: Path, pool: str, force_raw_checks: bool = True):
    t_p = time.time()
    out_dir = base_dir / "witnesses/dynamic"
    S = np.load(base_dir / "stream/mt19937_4357.npy", mmap_mode="r")
    gv5_path = base_dir / "meta/gates.json"
    gv = json.loads((gv5_path if gv5_path.exists() else (base_dir / "meta/gates.json")).read_bytes())
    pg = json.loads((base_dir / "meta/pool_groups.json").read_bytes()) | EXTRA_PG
    dats = load_dats(base_dir)
    raw_by_pool = load_raw_checks_by_pool(base_dir) if force_raw_checks else {}

    meta = json.loads((base_dir / f"meta/pools/{pool}.json").read_bytes())
    if pool == "1048":
        meta["dur"]["19"] = [780, 60]
    ws = [int(x) for x in meta["weathers"]]
    K = len(ws); w2k = {w: i for i, w in enumerate(ws)}
    gd = dict(gv.get(pool, EXTRA_GATES.get(pool, {})))
    extra_ug = []
    if pool == "1059":
        # SPEC proven gate: in Dho Gates (1059), rain (6) and thunder (14) follow clouds (2) only (0/446 after 1,3,6,14 vs 129/542 after 2).
        gd = {"6": [2], "14": [2]}
        extra_ug = [
            {"weather": 6, "banned_after": 6},
            {"weather": 6, "banned_after": 14},
            {"weather": 14, "banned_after": 3},
            {"weather": 14, "banned_after": 6},
            {"weather": 14, "banned_after": 14},
        ]
    zones = [z for z in pg[pool] if z in dats]
    v5_full = load_v5_with_sources(base_dir / f"rolls/current/{pool}.txt")
    v5_by_r = {r: (t, w, src, ism) for t, q, w, r, src, ism in v5_full}
    multi_rows = [(t, w, r, src) for t, q, w, r, src, ism in v5_full if ism]

    trusted = {r: (t, w) for t, q, w, r, _, _ in v5_full}
    extra_anchors = raw_by_pool.get(pool, {})
    for rx, twx in extra_anchors.items():
        if rx not in trusted:
            trusted[rx] = twx

    grows_init = [(int(s[0]), int(s[1]), int(s[2])) for l in (base_dir / f"meta/pools/{pool}.txt").read_text().splitlines() if l.strip() and not l.startswith("#") and int((s := l.split())[0]) < 3110400]
    grows = bridge_all_gaps_fast(pool, grows_init, S, meta, gd, trusted, dats, zones, is_1d_day=False)
    b0, g0, vm0, bad_tr0, bd0, _ = eval_traj_metrics(grows, S, meta, gd, {"v5": trusted}, dats, zones)
    if b0 or g0 or vm0["v5"] > 0 or bd0:
        # Local midnight-snapped repair (prevents over-expanding across 50 unobserved gap days when fixing residual brk/bad_dat!)
        dur = {int(k): (int(v[0]), int(v[1])) for k, v in meta["dur"].items()}
        for pad_local in (2, 4, 7, 12):
            b0, g0, vm0, bad_tr0, bd0, _ = eval_traj_metrics(grows, S, meta, gd, {"v5": trusted}, dats, zones)
            if not b0 and not g0 and vm0["v5"] == 0 and not bd0:
                break
            r0_b = grows[0][2]
            bad_idx = set(b0) | set(g0) | {r - r0_b for r in bad_tr0 if 0 <= r - r0_b < len(grows)}
            bds_s = set(bd0)
            for idx_i, (ti, wi, ri) in enumerate(grows):
                ei = ti + dur[wi][0] + int(S[3 * ri + 1]) % dur[wi][1]
                if any(dy in bds_s for dy in range(ti // 1440, min(2159, (ei - 1) // 1440) + 1)):
                    bad_idx.add(idx_i)
            A_tmp = np.ones((K, 12 * 24), dtype=np.float64)
            grows = surgical_barrier_rebridge(grows, sorted(bad_idx), A_tmp, 12, 24, S, meta, ws, w2k, gd, trusted, dats, zones, pad_d=pad_local)
        b0, g0, vm0, _, bd0, _ = eval_traj_metrics(grows, S, meta, gd, {"v5": trusted}, dats, zones)
    print(f"\n=== SURGICAL ZERO-QUAR + RAWCHECKS: POOL {pool} (v5={len(v5_full)}, cx_raw={len(extra_anchors)}) -> brk={len(b0)} tr_mis={vm0['v5']} bad_dat={len(bd0)} ({round(time.time()-t_p,1)}s) ===", flush=True)
    if b0 or g0 or vm0["v5"] > 0 or bd0:
        print(f"  [WARN {pool}] bridge failed with cx_raw={len(extra_anchors)}; retrying with v5-only...", flush=True)
        trusted = {r: (t, w) for t, q, w, r, _, _ in v5_full}
        extra_anchors = {}
        grows = bridge_all_gaps_fast(pool, grows_init, S, meta, gd, trusted, dats, zones, is_1d_day=False)
        b0, g0, vm0, _, bd0, _ = eval_traj_metrics(grows, S, meta, gd, {"v5": trusted}, dats, zones)
        print(f"  [RETRY {pool} v5-only] -> brk={len(b0)} tr_mis={vm0['v5']} bad_dat={len(bd0)}", flush=True)
        if b0 or g0 or vm0["v5"] > 0 or bd0:
            return

    if pool == "1009":
        ladder = [(36, 1), (72, 1), (360, 1), (24, 48), (36, 48), (36, 96)]
    elif pool in ("1003", "1017"):
        ladder = [(12, 24), (24, 48), (36, 48)]
    elif pool in ("1059", "1026", "1023", "1025", "r60", "1019", "1048"):
        ladder = [(24, 48), (36, 48), (36, 96), (72, 48), (72, 96), (36, 144), (72, 144)]
    else:
        ladder = [(24, 48), (36, 48), (36, 96), (72, 96), (72, 144)]

    for Md, Mh in ladder:
        cur_g = list(grows)
        for em_it in range(7):
            tg = time.time()
            A_b, err_b, Bd_i, Bh_i = fit_b1_on_grows(cur_g, Md, Mh, ws, w2k, gd, S)
            print(f"  {pool} [EM {em_it}] B1 {Md}x{Mh} ({Md*Mh*K}p): traj_err={err_b} ({round(time.time()-tg,2)}s)", flush=True)
            if err_b <= 2:
                out_tag = f"surg_cand_{Md}x{Mh}"
                sol = verify_and_save_b1(pool, out_tag, out_dir, Md, Mh, K, Bd_i, Bh_i, A_b, S, meta, ws, gd, cur_g[0], cur_g[-1][2], multi_rows, v5_full, [], dats, zones)
                if sol is not None and sol["filtered_outlier_count"] == 0:
                    gmap = dict((r, (t, w)) for t, w, r in cur_g)
                    extra_ok = all(gmap.get(rx) == twx for rx, twx in extra_anchors.items())
                    if extra_ok:
                        if extra_ug:
                            jf_c = out_dir / f"{out_tag}_{pool}.json"
                            jd = json.loads(jf_c.read_bytes())
                            jd["unrecorded_gates"] = extra_ug
                            jf_c.write_text(json.dumps(jd, indent=2))
                        (out_dir / f"{out_tag}_{pool}.npz").replace(out_dir / f"standalone_b1_{pool}.npz")
                        (out_dir / f"{out_tag}_{pool}.json").replace(out_dir / f"standalone_b1_{pool}.json")
                        print(f"    *** SURGICAL UPGRADE POOL {pool} TO ZERO-OUTLIER (+EXTRA={len(extra_anchors)}) AT B1 {Md}x{Mh} (scale={sol['scale']})! matched={sol['v5_matched_rows']}/{sol['v5_total_rows']} ***", flush=True)
                        return
            if err_b <= 5:
                errs_dbg = find_err_indices_in_grows(cur_g, A_b, Md, Mh, K, ws, w2k, gd, S)
                for ei in errs_dbg:
                    te, we, re = cur_g[ei]
                    pwe = cur_g[ei - 1][1]
                    pr_e = cur_g[ei - 1][2]
                    print(f"    [ERR {pool}] idx={ei} r={re} t={te} (d={(te//1440)%360},m={te%1440}) q={int(S[3*re])%100000} prev_w={pwe}(in_tr={pr_e in trusted}) w={we}(in_tr={re in trusted}) v5={v5_by_r.get(re)}", flush=True)
            if err_b > 130 or em_it == 6:
                break
            errs = find_err_indices_in_grows(cur_g, A_b, Md, Mh, K, ws, w2k, gd, S)
            nxt_g = rebridge_around_errors(cur_g, errs, A_b, Md, Mh, S, meta, ws, w2k, gd, trusted, None, dats, zones, pad_days=2 if em_it < 2 else 3)
            b2, g2, vm2, _, bd2, _ = eval_traj_metrics(nxt_g, S, meta, gd, {"v5": trusted}, dats, zones)
            if b2 or g2 or vm2["v5"] > 0 or bd2 or nxt_g == cur_g:
                nxt_g = surgical_barrier_rebridge(cur_g, errs, A_b, Md, Mh, S, meta, ws, w2k, gd, trusted, dats, zones, pad_d=2 + (em_it % 3))
                b2, g2, vm2, _, bd2, _ = eval_traj_metrics(nxt_g, S, meta, gd, {"v5": trusted}, dats, zones)
                chg = sum(1 for a, b in zip(cur_g, nxt_g) if a != b) if len(cur_g) == len(nxt_g) else -1
                print(f"    [BARRIER {pool}] changed={chg} brk={len(b2)} tr_mis={vm2['v5']} bad_dat={len(bd2)}", flush=True)
                if b2 or g2 or vm2["v5"] > 0 or bd2 or nxt_g == cur_g:
                    break
            cur_g = nxt_g


def main():
    base_dir = Path(sys.argv[1])
    for pool in sys.argv[2].split(","):
        solve_pool_surgical(base_dir, pool)


if __name__ == "__main__":
    main()
