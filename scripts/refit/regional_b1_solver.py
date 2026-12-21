"""
1D seasonal and 2D bilinear basis construction and trajectory evaluation helpers.
"""
from collections import defaultdict
import json
import math
import sys
import time
from pathlib import Path
import numpy as np
from scipy import sparse as sp

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

from complete_2d_solver import basis_1d_int, build_B_occ_csr, load_dats
from tail_2d_closer import fit_boosted_obs_hinge_2d

GRP = [1, 1, 2, 2, 4, 4, 6, 6, 8, 8, 10, 10, 12, 12, 14, 14, 16, 16, 18, 18]


def predict_day_3slot(m20) -> list[int]:
    rk = sorted((-((sum(m20[u] for u in range(20) if GRP[u] == g) * (5 if g >= 4 else 4)) // 4), g) for g in range(20))
    rr = sorted((-m20[u], u) for u in range(5, 20, 2) if m20[u] >= 60)
    return [rk[0][1], rk[1][1] if -rk[1][0] >= 300 else -1, rr[0][1] if rr else -1]


def basis_1d_b1_any(period: int, M: int):
    if M == 1:
        return np.ones((period, 1), dtype=np.int64), 1
    return basis_1d_int(period, M, "B1")


def load_raw_rows(path: Path) -> list[tuple[int, int, int, int]]:
    if not path.exists():
        return []
    out = []
    for l in path.read_text().splitlines():
        if l.strip() and not l.startswith("#"):
            s = l.split()
            out.append((int(s[0]), int(s[1]), int(s[2]), int(s[3])))  # (t, q, w, r)
    out.sort(key=lambda x: x[3])
    return out


def eval_traj_metrics(grows: list[tuple[int, int, int]], S, meta: dict, gd: dict, v_maps: dict, dats: dict, zones: list[int]):
    dur = {int(k): (int(v[0]), int(v[1])) for k, v in meta["dur"].items()}
    ws = [int(x) for x in meta["weathers"]]
    brk_indices = []
    gate_viols = []
    for i in range(len(grows) - 1):
        t1, w1, r1 = grows[i]
        t2, w2, r2 = grows[i + 1]
        lo, spn = dur[w1]
        if r2 != r1 + 1 or t2 != t1 + lo + int(S[3 * r1 + 1]) % spn:
            brk_indices.append(i)
        if t2 < 3110400 and (str(w2) in gd and w1 not in gd[str(w2)]):
            gate_viols.append(i + 1)

    gmap = {r: (t, w) for t, w, r in grows}
    v_mis = {}
    bad_v5_r = []
    for ver, vm in v_maps.items():
        mis = [r for r, (t, w) in vm.items() if gmap.get(r) != (t, w)]
        v_mis[ver] = len(mis)
        if ver == "v5":
            bad_v5_r = mis

    mins = [[0] * 20 for _ in range(2160)]
    for t, w, r in grows:
        if t >= 3110400:
            break
        lo, spn = dur[w]
        e = min(3110400, t + lo + int(S[3 * r + 1]) % spn)
        for dy in range(t // 1440, (e - 1) // 1440 + 1):
            mins[dy][w] += min(e, (dy + 1) * 1440) - max(t, dy * 1440)

    pred = [predict_day_3slot(mins[dy]) for dy in range(2160)]
    bad_days = set()
    for z in zones:
        for dy in range(2160):
            if pred[dy] != dats[z][dy]:
                bad_days.add(dy)
    return brk_indices, gate_viols, v_mis, bad_v5_r, sorted(bad_days), mins


def fit_quick_guide_probs(v5_rows, ws, gd):
    """Fast empirical `(month, hour_bin) -> logP(w)` smooth guide for scoring beam gap paths."""
    K = len(ws)
    w2k = {w: i for i, w in enumerate(ws)}
    cnt = np.full((12, 24, K), 0.5, dtype=np.float64)
    for t, q, w, r in v5_rows:
        if w in w2k:
            cnt[((t // 1440) % 360) // 30, (t % 1440) // 60, w2k[w]] += 1.0
    probs = cnt / cnt.sum(axis=2, keepdims=True)
    return probs


def rebridge_local_gaps(pool: str, grows: list[tuple[int, int, int]], S, meta: dict, gd: dict, v5_rows, v_maps, dats, zones):
    """
    Repairs local sub-gaps around any `v5` anchor mismatch, duration break, or missed client DAT day
    using a DAT-pruned two-ended beam search (`checking exact 3-slot DAT match at every closed midnight`).
    """
    if not zones:
        return grows
    z0 = zones[0]
    target_dat = dats[z0]
    ws = [int(x) for x in meta["weathers"]]
    K = len(ws)
    w2k = {w: i for i, w in enumerate(ws)}
    dur = {int(k): (int(v[0]), int(v[1])) for k, v in meta["dur"].items()}
    min_step = min(lo for lo, _ in dur.values())
    max_step = max(lo + spn - 1 for lo, spn in dur.values())
    allowed_after = {pw: [w for w in ws if str(w) not in gd or pw in gd[str(w)]] for pw in ws}
    probs = fit_quick_guide_probs(v5_rows, ws, gd)

    v5_map = v_maps["v5"]
    r0_base = grows[0][2]
    idx_of = lambda r: r - r0_base
    N = len(grows)

    brk_idx, gate_v, v_mis, bad_v5_r, bad_days, _ = eval_traj_metrics(grows, S, meta, gd, v_maps, dats, zones)
    if not brk_idx and not gate_v and v_mis["v5"] == 0 and not bad_days:
        return grows

    # Mark all roll indices touched by bad_v5_r, brk_idx, gate_v, or bad_days
    bad_i = set(brk_idx) | set(gate_v)
    for r in bad_v5_r:
        if 0 <= idx_of(r) < N:
            bad_i.add(idx_of(r))
    for i, (t, w, r) in enumerate(grows):
        lo, spn = dur[w]
        e = t + lo + int(S[3 * r + 1]) % spn
        for dy in range(t // 1440, min(2159, (e - 1) // 1440) + 1):
            if dy in bad_days:
                bad_i.add(i)

    # Known anchor indices (`r in v5_map`, plus index 0 if `t == 0`)
    anch_set = {idx_of(r) for r in v5_map if 0 <= idx_of(r) < N}
    anch_set.add(0)
    anch_sorted = sorted(anch_set)

    # Build merged disjoint `[iL, iR]` anchor intervals covering every `i in bad_i`, padded by 1 full day on each side!
    intervals = []
    for bi in sorted(bad_i):
        t_bi = grows[bi][0]
        dy_lo = max(0, t_bi // 1440 - 1)
        dy_hi = min(2159, t_bi // 1440 + 1)
        # Find latest anchor `iL <= bi` with `t <= dy_lo * 1440` (or `0`)
        cand_L = [a for a in anch_sorted if a < bi and (v5_map.get(r0_base + a, (grows[a][0], 0))[0] <= dy_lo * 1440)]
        iL = cand_L[-1] if cand_L else 0
        # Find earliest anchor `iR > bi` with `t >= (dy_hi + 1) * 1440` (or `N` for tail!)
        cand_R = [a for a in anch_sorted if a > bi and (v5_map.get(r0_base + a, (grows[a][0], 0))[0] >= (dy_hi + 1) * 1440)]
        iR = cand_R[0] if cand_R else N
        if intervals and iL <= intervals[-1][1]:
            intervals[-1] = (intervals[-1][0], max(intervals[-1][1], iR))
        else:
            intervals.append((iL, iR))

    cur_grows = list(grows)
    for iL, iR in intervals:
        rL = r0_base + iL
        tL, wL = v5_map.get(rL, (cur_grows[iL][0], cur_grows[iL][1]))
        is_tail = (iR == N)
        if not is_tail:
            rR = r0_base + iR
            tR, wR = v5_map[rR]
        else:
            ec = meta.get("end_cands") or [int(meta["last"]), int(meta["last"])]
            rR_min, rR_max = int(ec[0]), int(ec[-1])

        # Compute fixed prefix minutes on `dyL = tL // 1440` from `cur_grows[:iL]`
        dyL = tL // 1440
        pre_m20 = [0] * 20
        for ii in range(max(0, iL - 30), iL):
            ti, wi, ri = cur_grows[ii]
            lo, spn = dur[wi]
            ei = min(tL, ti + lo + int(S[3 * ri + 1]) % spn)
            if ei > dyL * 1440 and ti < tL:
                pre_m20[wi] += min(ei, (dyL + 1) * 1440) - max(ti, dyL * 1440)

        # Compute fixed suffix minutes on `dyR = tR // 1440` from `cur_grows[iR:]` if `not is_tail`
        post_m20 = [0] * 20
        if not is_tail and tR < 3110400:
            dyR = tR // 1440
            # Reconstruct `iR` forward using v5_map at `iR` and `cur_grows` thereafter
            for ii in range(iR, min(len(cur_grows), iR + 35)):
                ri = r0_base + ii
                ti, wi = v5_map.get(ri, (cur_grows[ii][0], cur_grows[ii][1])) if ii == iR else (cur_grows[ii][0], cur_grows[ii][1])
                if ti >= (dyR + 1) * 1440:
                    break
                lo, spn = dur[wi]
                ei = min(3110400, ti + lo + int(S[3 * ri + 1]) % spn)
                if ei > dyR * 1440:
                    post_m20[wi] += min(ei, (dyR + 1) * 1440) - max(ti, dyR * 1440)

        # Beam state: `(score, t, w_prev, cur_dy, tuple(m20), path_list)`
        # Step `rL`: fixed `(tL, wL)`!
        lo0, spn0 = dur[wL]
        t_after_L = tL + lo0 + int(S[3 * rL + 1]) % spn0
        e0 = min(3110400, t_after_L)
        m20_init = list(pre_m20)
        ok_init = True
        cur_dy0 = dyL
        for dy in range(dyL, (e0 - 1) // 1440 + 1 if e0 > tL else dyL):
            if dy > cur_dy0:
                if predict_day_3slot(m20_init) != target_dat[cur_dy0]:
                    ok_init = False; break
                m20_init = [0] * 20
                cur_dy0 = dy
            m20_init[wL] += min(e0, (dy + 1) * 1440) - max(tL, dy * 1440)
        if t_after_L >= (cur_dy0 + 1) * 1440 and cur_dy0 < 2160:
            if predict_day_3slot(m20_init) != target_dat[cur_dy0]:
                ok_init = False
            m20_init = [0] * 20
            cur_dy0 += 1
        if not ok_init:
            print(f"    [rebridge {pool}] init anchor r={rL} failed DAT!", flush=True)
            break

        beam = [(0.0, t_after_L, wL, cur_dy0, tuple(m20_init), [(tL, wL, rL)])]
        solved_segment = None
        max_r_step = (rR - 1) if not is_tail else rR_max

        for r in range(rL + 1, max_r_step + 1):
            q_u = (int(S[3 * r]) % 100000) / 100000.0
            dd_r = int(S[3 * r + 1])
            forced_tw = v5_map.get(r)
            buckets = defaultdict(list)

            for sc, t, pw, cdy, m20_t, path in beam:
                if is_tail and t >= 3110400:
                    continue
                if forced_tw is not None and t != forced_tw[0]:
                    continue
                cands_w = [forced_tw[1]] if forced_tw is not None else allowed_after[pw]
                p_row = probs[((t // 1440) % 360) // 30, (t % 1440) // 60]
                # Score how close cumulative guide share is to `q_u`
                act_p = np.array([p_row[w2k[u]] if u in allowed_after[pw] else 0.0 for u in ws])
                act_s = act_p.sum()
                cums = np.cumsum(act_p) / max(1e-12, act_s)

                for w in cands_w:
                    if w not in allowed_after[pw]:
                        continue
                    lo, spn = dur[w]
                    tn = t + lo + dd_r % spn

                    if not is_tail:
                        rem = (rR - 1) - r
                        if rem == 0:
                            if tn != tR or (wR not in allowed_after[w]):
                                continue
                        else:
                            if not (rem * min_step <= tR - tn <= rem * max_step):
                                continue
                    else:
                        if tn >= 3110400 and not (rR_min <= r <= rR_max):
                            continue
                        if tn < 3110400 and r == rR_max:
                            continue

                    # Update day histogram and check any closed midnight against `target_dat`!
                    e = min(3110400, tn)
                    ndy = cdy
                    nm = list(m20_t)
                    dat_valid = True
                    if t < 3110400:
                        for dy in range(t // 1440, (e - 1) // 1440 + 1):
                            while ndy < dy:
                                if ndy < 2160 and predict_day_3slot(nm) != target_dat[ndy]:
                                    dat_valid = False; break
                                nm = [0] * 20
                                ndy += 1
                            if not dat_valid:
                                break
                            nm[w] += min(e, (dy + 1) * 1440) - max(t, dy * 1440)
                        if not dat_valid:
                            continue
                        while ndy < 2160 and tn >= (ndy + 1) * 1440:
                            if predict_day_3slot(nm) != target_dat[ndy]:
                                dat_valid = False; break
                            nm = [0] * 20
                            ndy += 1
                        if not dat_valid:
                            continue

                    # At `r == rR - 1`, also check `dyR` with `post_m20` if `dyR` is still open!
                    if not is_tail and r == rR - 1 and tn < 3110400:
                        dyR_now = tn // 1440
                        if ndy == dyR_now:
                            comb = [nm[u] + post_m20[u] for u in range(20)]
                            # Only exact-check `dyR` if `cur_grows[iR:]` covers through `(dyR_now + 1) * 1440`!
                            if sum(comb) == 1440 and predict_day_3slot(comb) != target_dat[dyR_now]:
                                continue

                    wk = w2k[w]
                    c_lo = 0.0 if wk == 0 else cums[wk - 1]
                    c_hi = cums[wk]
                    dist = 0.0 if (c_lo <= q_u < c_hi) else min(abs(q_u - c_lo), abs(q_u - c_hi))
                    nsc = sc - (dist * 4.0) + 0.05 * math.log(max(1e-6, p_row[wk]))

                    npath = path + [(t, w, r)]
                    if is_tail and tn >= 3110400:
                        if solved_segment is None or nsc > solved_segment[0]:
                            solved_segment = (nsc, npath)
                        continue
                    buckets[(tn, w)].append((nsc, tn, w, ndy, tuple(nm), npath))

            if not is_tail and r == rR - 1:
                all_end = [st for lst in buckets.values() for st in lst]
                if all_end:
                    all_end.sort(key=lambda x: x[0], reverse=True)
                    solved_segment = (all_end[0][0], all_end[0][5])
                break

            # Keep up to 3 top histogram variants per `(tn, w)` and top 2,400 overall
            nxt = []
            for lst in buckets.values():
                lst.sort(key=lambda x: x[0], reverse=True)
                nxt.extend(lst[:3])
            nxt.sort(key=lambda x: x[0], reverse=True)
            beam = nxt[:2400]
            if not beam:
                break

        if solved_segment is None:
            print(f"    [rebridge {pool}] COULD NOT BRIDGE [{rL}..{rR if not is_tail else 'END'}]!", flush=True)
            return cur_grows
        seg_rows = solved_segment[1]
        if not is_tail:
            cur_grows = cur_grows[:iL] + seg_rows + cur_grows[iR:]
        else:
            cur_grows = cur_grows[:iL] + seg_rows
        # Refresh N / r0_base
        N = len(cur_grows)

    return cur_grows


def verify_standalone_incomplete_b1(pool, Md, Mh, K, Bd_i, Bh_i, A_kg, S_stream, meta, ws, gd, r0_twr, last_r_exp, v_maps, dats, zones):
    """
    Throws away the trajectory and free-runs from `(t = 0, r = r0, w0)` using ONLY `A_int`, `sgenrand(4357)`, `dur`, and `gd`!
    Asserts `0` mismatches against ALL rows of `v2`, `v3`, AND `v5` (even singleton post-gap rows!), `0` `10/256` ties,
    exact `last_r == last_r_exp`, and `2,160 / 2,160` client DATs across all mapped zones!
    """
    A_abk = np.transpose(A_kg.reshape(K, Md, Mh), (1, 2, 0))
    d_nz = [[(int(a), int(Bd_i[d, a])) for a in range(Md) if Bd_i[d, a] != 0] for d in range(360)]
    m_nz = [[(int(b), int(Bh_i[m, b])) for b in range(Mh) if Bh_i[m, b] != 0] for m in range(1440)]
    mx = float(np.max(np.abs(A_abk)))
    if mx <= 0.0:
        return None
    dur = {int(k): (int(v[0]), int(v[1])) for k, v in meta["dur"].items()}

    def eval_dm(A_py, d, m):
        row = [0] * K
        for a, wa in d_nz[d]:
            Aa = A_py[a]
            for b, wb in m_nz[m]:
                wab = wa * wb
                Aab = Aa[b]
                for k in range(K):
                    row[k] += wab * Aab[k]
        tot = sum(row)
        if tot <= 0 or any(v < 0 or 256 * v == 10 * tot for v in row):
            return None
        return [0 if 256 * v < 10 * tot else v for v in row]

    for sc in (65535, 250000, 1_000_000, 10_000_000, 100_000_000, 1_000_000_000, 100_000_000_000, 10_000_000_000_000):
        A_int = np.rint((A_abk / mx) * sc).astype(np.int64)
        if np.any(A_int < 0):
            continue
        A_py = A_int.tolist()
        cache = {}

        t, r, pw = 0, int(r0_twr[2]), int(r0_twr[1])
        mins = [[0] * 20 for _ in range(2160)]
        gen_map = {}
        aborted = False
        while t < 3110400:
            q, dd = int(S_stream[3 * r]) % 100000, int(S_stream[3 * r + 1])
            if t == 0 and r == int(r0_twr[2]):
                w = int(r0_twr[1])
            else:
                key = (0 if Md == 1 else ((t // 1440) % 360), 0 if Mh == 1 else (t % 1440))
                wc_b = cache.get(key)
                if wc_b is None:
                    wc_b = eval_dm(A_py, key[0], key[1])
                    if wc_b is None:
                        aborted = True; break
                    cache[key] = wc_b
                wc = [wc_b[k] if (str(ws[k]) not in gd or pw in gd[str(ws[k])]) else 0 for k in range(K)]
                tot = sum(wc)
                if tot <= 0:
                    aborted = True; break
                w = ws[next(k for k in range(K) if q * tot < 100000 * sum(wc[:k + 1]))]
            gen_map[r] = (t, w)
            lo, spn = dur[w]
            e = min(3110400, t + lo + dd % spn)
            for dy in range(t // 1440, (e - 1) // 1440 + 1):
                mins[dy][w] += min(e, (dy + 1) * 1440) - max(t, dy * 1440)
            t += lo + dd % spn
            r += 1
            pw = w
        if aborted:
            continue

        last_r = r - 1
        if last_r != last_r_exp:
            continue

        # Check EVERY SINGLE ROW (not just consecutive pairs!) across v2, v3, AND v5!
        ver_row_mis = {}
        ok_rows = True
        for ver, vm in v_maps.items():
            mis = sum(1 for rv, tw in vm.items() if gen_map.get(rv) != tw)
            ver_row_mis[ver] = mis
            if mis > 0:
                ok_rows = False; break
        if not ok_rows:
            continue

        pred = [predict_day_3slot(mins[dy]) for dy in range(2160)]
        dat_matches = {int(z): sum(1 for dy in range(2160) if pred[dy] == dats[z][dy]) for z in zones}
        if all(v == 2160 for v in dat_matches.values()):
            return {
                "pool": pool,
                "Md": Md,
                "Mh": Mh,
                "kind": "B1",
                "params": Md * Mh * K,
                "scale": sc,
                "nonneg_anchors": True,
                "boot_roll": int(r0_twr[2]),
                "boot_weather": int(r0_twr[1]),
                "last_r": last_r,
                "total_generated_rolls": len(gen_map),
                "ver_row_counts": {ver: len(vm) for ver, vm in v_maps.items()},
                "ver_row_mismatches": ver_row_mis,
                "dat_matches": dat_matches,
                "A_int": A_py,
            }
    return None


def main():
    base_dir = Path(sys.argv[1])
    out_dir = Path(sys.argv[2])
    pools = sys.argv[3:]
    out_dir.mkdir(parents=True, exist_ok=True)

    S = np.load(base_dir / "stream/mt19937_4357.npy", mmap_mode="r")
    gv4 = json.loads((base_dir / "meta/gates.json").read_bytes())
    pg = json.loads((base_dir / "meta/pool_groups.json").read_bytes())
    dats = load_dats(base_dir)

    for pool in pools:
        t_p = time.time()
        jf = base_dir / f"meta/pools/{pool}.json"
        tf = base_dir / f"meta/pools/{pool}.txt"
        if not jf.exists() or not tf.exists():
            print(f"=== SKIP {pool}: no meta/pools ===", flush=True)
            continue

        meta = json.loads(jf.read_bytes())
        ws = [int(x) for x in meta["weathers"]]
        K = len(ws)
        w2k = {w: i for i, w in enumerate(ws)}
        gd = gv4.get(pool, {})
        zones = [z for z in pg.get(pool, []) if z in dats]

        v_maps = {}
        v5_rows = []
        for ver in ("v2", "v3", "v5"):
            rows = load_raw_rows(base_dir / f"rolls/{ver}/{pool}.txt")
            v_maps[ver] = {r: (t, w) for t, q, w, r in rows if t < 3110400}
            if ver == "v5":
                v5_rows = rows

        grows = []
        for l in tf.read_text().splitlines():
            if l.strip() and not l.startswith("#"):
                s = l.split()
                if int(s[0]) < 3110400:
                    grows.append((int(s[0]), int(s[1]), int(s[2])))

        brk_idx, gate_v, v_mis, bad_v5_r, bad_days, _ = eval_traj_metrics(grows, S, meta, gd, v_maps, dats, zones)
        print(
            f"\n=== INCOMPLETE POOL {pool} (K={K}, zones={len(zones)}, init_rolls={len(grows)}, "
            f"brk={len(brk_idx)}, v_mis={v_mis}, bad_dat_days={len(bad_days)}) ===",
            flush=True,
        )

        if brk_idx or gate_v or v_mis["v5"] > 0 or bad_days:
            t_rb = time.time()
            grows = rebridge_local_gaps(pool, grows, S, meta, gd, v5_rows, v_maps, dats, zones)
            brk_idx, gate_v, v_mis, bad_v5_r, bad_days, _ = eval_traj_metrics(grows, S, meta, gd, v_maps, dats, zones)
            print(
                f"  -> after DAT+v5 rebridge ({round(time.time()-t_rb, 2)}s): rolls={len(grows)} "
                f"brk={len(brk_idx)} gate_v={len(gate_v)} v_mis={v_mis} bad_dat_days={len(bad_days)}",
                flush=True,
            )
            if brk_idx or gate_v or v_mis["v5"] > 0 or bad_days:
                print(f"  [ABORT {pool}: trajectory still has conflicts]", flush=True)
                continue

        # Build training pairs across ALL `N - 1` consecutive rolls of the complete 2,160-day schedule!
        r0_twr = grows[0]
        last_r_exp = grows[-1][2]
        pairs = []
        for (t1, w1, r1), (t2, w2, r2) in zip(grows, grows[1:]):
            q2 = int(S[3 * r2]) % 100000
            gm = tuple(str(u) not in gd or w1 in gd[str(u)] for u in ws)
            pairs.append(((t2 // 1440) % 360, t2 % 1440, q2, w2k[w2], gm))

        if pool == "1050":
            ladder = [(1, 48), (1, 96), (12, 24), (12, 48), (24, 48), (36, 48), (36, 96)]
        elif pool == "1009":
            ladder = [(24, 1), (36, 1), (72, 1), (120, 1), (360, 1), (24, 24), (36, 48)]
        else:
            ladder = [(12, 24), (24, 24), (12, 48), (24, 48), (36, 48), (36, 96), (24, 144), (72, 48), (72, 96), (72, 144)]

        for Md, Mh in ladder:
            t0 = time.time()
            state_map, occ_d, occ_m = {}, [], []
            pair_s = np.zeros(len(pairs), dtype=np.int32)
            qs = np.zeros(len(pairs), dtype=np.float64)
            rks = np.zeros(len(pairs), dtype=np.int32)
            gms = np.zeros((len(pairs), K), dtype=bool)
            for idx, (d, m, q, rk, gm) in enumerate(pairs):
                d_eff = 0 if Md == 1 else d
                m_eff = 0 if Mh == 1 else m
                s = state_map.get((d_eff, m_eff))
                if s is None:
                    s = len(occ_d); state_map[(d_eff, m_eff)] = s; occ_d.append(d_eff); occ_m.append(m_eff)
                pair_s[idx], qs[idx], rks[idx], gms[idx] = s, q, rk, gm

            occ_d_arr = np.array(occ_d, dtype=np.int32)
            occ_m_arr = np.array(occ_m, dtype=np.int32)
            Bd_i, Dd = basis_1d_b1_any(360, Md)
            Bh_i, Dh = basis_1d_b1_any(1440, Mh)
            if Mh == 1:
                B_occ = sp.csr_matrix(Bd_i[occ_d_arr] / Dd)
            elif Md == 1:
                B_occ = sp.csr_matrix(Bh_i[occ_m_arr] / Dh)
            else:
                B_occ = build_B_occ_csr(Bd_i / Dd, Bh_i / Dh, occ_d_arr, occ_m_arr, 2)

            A_b, err_b = fit_boosted_obs_hinge_2d(Md, Mh, K, "B1", B_occ, pair_s, qs, rks, gms)
            dt_b = round(time.time() - t0, 2)
            print(f"  B1 {Md:>3}x{Mh:<3} ({Md*Mh*K:>5}p): traj_err={err_b:>3} ({dt_b}s)", flush=True)

            if err_b == 0:
                sol = verify_standalone_incomplete_b1(pool, Md, Mh, K, Bd_i, Bh_i, A_b, S, meta, ws, gd, r0_twr, last_r_exp, v_maps, dats, zones)
                if sol is not None:
                    print(
                        f"    *** SOLVED STANDALONE POOL {pool} AT B1 {Md}x{Mh} ({Md*Mh*K}p, scale={sol['scale']})! "
                        f"v2/v3/v5_mis={sol['ver_row_mismatches']} DATs={sol['dat_matches']} "
                        f"last_r={sol['last_r']} ({round(time.time()-t_p, 1)}s) ***",
                        flush=True,
                    )
                    np.savez_compressed(
                        out_dir / f"standalone_b1_{pool}.npz",
                        A_int=np.array(sol["A_int"], dtype=np.int64),
                        Md=Md,
                        Mh=Mh,
                        kind="B1",
                        weathers=np.array(ws),
                        boot_roll=sol["boot_roll"],
                        boot_weather=sol["boot_weather"],
                        last_r=sol["last_r"],
                    )
                    meta_sol = {k: v for k, v in sol.items() if k != "A_int"}
                    (out_dir / f"standalone_b1_{pool}.json").write_text(json.dumps(meta_sol, indent=2))
                    break


if __name__ == "__main__":
    main()
