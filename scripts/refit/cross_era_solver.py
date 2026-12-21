"""
Whole-hour Mh=24 uint8 solver, soft CP-SAT byte repairer, and witness serializer.
"""
import os
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[_v] = "1"

import json
import sys
import time
from pathlib import Path
from typing import Any
import numpy as np
from ortools.sat.python import cp_model

HERE = Path(__file__).resolve().parent
R6 = HERE
R5 = HERE
sys.path.insert(0, str(R6))
sys.path.insert(0, str(R5))

from cpsat_packer import FastRollProblem, full_verify_Aint
from grid_shrinker import box255_projected_polish
from complete_2d_solver import load_dats
from regional_b1_solver import eval_traj_metrics
from anchored_b1_solver import load_v5_with_sources
from gap_bridge_solver import EXTRA_PG, bridge_segment_cropped
from gap_polisher import fit_b1_on_grows
from outlier_refiner import surgical_barrier_rebridge
from b1_engine import EXTRA_DUR, generate_region_schedule_t0

CROSS_ERA_MAP = {
    "1019": "1000",
    "1020": "1001",
    "1022": "1033",
    "1023": "1034",
    "1026": "1036",
    "1027": "1002",
    "1029": "1041",
    "1048": "1037",
    "r60":  "1042",
    "r61":  "1005",
}


def cpsat_repair_soft(
    P: FastRollProblem,
    init_3d: np.ndarray,
    cap: int = 255,
    radius: int = 255,
    rounds: int = 22,
    sec_per_step: float = 3.5,
    l1_anchor_3d: np.ndarray | None = None,
) -> tuple[np.ndarray, int]:
    """Soft-slack lazy CP-SAT byte solver:
    - Never fails with INFEASIBLE when 1..k imputed gap rolls conflict;
    - Minimizes `100_000 * sum(1 - ok_i) + sum(|A - anchor|)` over `[0..cap]`;
    - Enforces strict zero `10/256` ties (`128 * raw_k != 5 * tot`) on every satisfied roll (`ok_i == 1`).
    """
    cur = np.clip(init_3d.copy().reshape(-1, P.K), 0, cap).astype(np.int64)
    anc = np.clip((l1_anchor_3d if l1_anchor_3d is not None else init_3d).copy().reshape(-1, P.K), 0, cap).astype(np.int64)
    best = cur.copy()
    bad = P.bad_rolls(cur)
    nbest = len(bad)
    if nbest == 0:
        return best.reshape(P.Md, P.Mh, P.K), 0

    lo = np.maximum(0, cur - radius)
    hi = np.minimum(cap, cur + radius)
    if l1_anchor_3d is not None and radius >= 255:
        lo[:] = 0
        hi[:] = cap

    model = cp_model.CpModel()
    nodes: dict[tuple[int, int], Any] = {}
    devs = []
    miss_vars = []
    ok_map: dict[int, Any] = {}
    seen: set[int] = set()

    def get_var(n: int, j: int):
        key = (n, j)
        v = nodes.get(key)
        if v is None:
            l_v, h_v, a_v = int(lo[key]), int(hi[key]), int(anc[key])
            v = model.new_int_var(l_v, h_v, "")
            nodes[key] = v
            max_d = max(abs(a_v - l_v), abs(h_v - a_v))
            d = model.new_int_var(0, max_d, "")
            model.add(d >= v - a_v)
            model.add(d >= a_v - v)
            devs.append(d)
        return v

    for rd in range(rounds):
        if nbest == 0 or len(bad) == 0:
            break
        added_this_round = 0
        for row in bad:
            i = int(row)
            if i in seen:
                continue
            seen.add(i)
            added_this_round += 1
            ok_i = model.new_bool_var("")
            miss_i = model.new_bool_var("")
            model.add(ok_i + miss_i == 1)
            ok_map[i] = ok_i
            miss_vars.append(miss_i)

            grp_raw: dict[int, int] = {}
            for n, c in zip(P.node[i], P.co[i]):
                if c:
                    grp_raw[int(n)] = grp_raw.get(int(n), 0) + int(c)
            group = list(grp_raw.items())
            g = int(np.gcd.reduce([c for _, c in group]))
            group = [(n, c // g) for n, c in group]
            amin = sum(c * lo[n] for n, c in group)
            amax = sum(c * hi[n] for n, c in group)
            raw = [sum(c * get_var(n, j) for n, c in group) for j in range(P.K)]
            total = sum(raw)
            z, q = int(P.labels[i]), int(P.q[i])
            eff = []
            for j, v in enumerate(raw):
                lower = 123 * amin[j] - 5 * (amax.sum() - amax[j])
                upper = 123 * amax[j] - 5 * (amin.sum() - amin[j])
                if (P.gate[i, j] and j == z) or lower >= 1:
                    if lower < 1:
                        model.add(128 * v >= 5 * total + 1).only_enforce_if(ok_i)
                    eff.append(v if P.gate[i, j] else 0)
                elif upper <= -1:
                    eff.append(0)
                else:
                    f = model.new_bool_var("")
                    model.add(128 * v >= 5 * total + 1).only_enforce_if([ok_i, f])
                    model.add(128 * v <= 5 * total - 1).only_enforce_if([ok_i, ~f])
                    if P.gate[i, j]:
                        e = model.new_int_var(0, int(amax[j]), "")
                        model.add(e == v).only_enforce_if([ok_i, f])
                        model.add(e == 0).only_enforce_if([ok_i, ~f])
                        eff.append(e)
                    else:
                        eff.append(0)
            active = sum(eff)
            if z > 0:
                model.add(q * active >= 100000 * sum(eff[:z])).only_enforce_if(ok_i)
            if z < P.K - 1:
                model.add(q * active < 100000 * sum(eff[: z + 1])).only_enforce_if(ok_i)
            else:
                model.add(active >= 1).only_enforce_if(ok_i)
            if added_this_round >= 160:
                break

        if added_this_round == 0 and rd > 0:
            # All currently bad rolls are already in the model with miss_i == 1 -> true minimum on current subset reached
            break

        cur_bad_set = set(int(x) for x in bad)
        model.clear_hints()
        for (n, j), v in nodes.items():
            model.add_hint(v, int(cur[n, j]))
        for idx_r, ok_v in ok_map.items():
            model.add_hint(ok_v, 0 if idx_r in cur_bad_set else 1)

        model.minimize(100000 * sum(miss_vars) + sum(devs))
        solver = cp_model.CpSolver()
        solver.parameters.num_search_workers = 1
        solver.parameters.max_time_in_seconds = sec_per_step
        st = solver.solve(model)
        if st not in (cp_model.FEASIBLE, cp_model.OPTIMAL):
            break
        for key, v in nodes.items():
            cur[key] = solver.value(v)
        bad = P.bad_rolls(cur)
        if len(bad) <= nbest:
            best = cur.copy()
            nbest = len(bad)
        if nbest == 0:
            break

    return best.reshape(P.Md, P.Mh, P.K), nbest


def load_release_table(base: Path, pool: str):
    for sub, pref in (
        ("complete", "unified_b1"),
        ("dynamic", "standalone_b1"),
        ("constant", "dynamic_b1"),
    ):
        p_w = base / f"witnesses/{sub}/{pref}_{pool}.npz"
        j_w = base / f"witnesses/{sub}/{pref}_{pool}.json"
        if p_w.exists():
            with np.load(p_w) as z:
                return z["A_int"].astype(np.int64), [int(x) for x in z["weathers"].tolist()], json.loads(j_w.read_bytes())
    raise FileNotFoundError(f"No release table found for pool {pool!r}")


def upsample_day_grid(A_src: np.ndarray, Md_dst: int, Mh_dst: int) -> np.ndarray:
    Md_s, Mh_s, K = A_src.shape
    sd_s, sd_d = 360 // Md_s, 360 // Md_dst
    sm_s, sm_d = 1440 // Mh_s, 1440 // Mh_dst
    out = np.zeros((Md_dst, Mh_dst, K), dtype=np.int64)
    for i in range(Md_dst):
        d = i * sd_d
        i0, fd = (d // sd_s) % Md_s, d % sd_s
        i1 = (i0 + 1) % Md_s
        for j in range(Mh_dst):
            m = j * sm_d
            j0, fm = (m // sm_s) % Mh_s, m % sm_s
            j1 = (j0 + 1) % Mh_s
            c0 = (sd_s - fd) * A_src[i0, j0] + fd * A_src[i1, j0]
            c1 = (sd_s - fd) * A_src[i0, j1] + fd * A_src[i1, j1]
            val = ((sm_s - fm) * c0 + fm * c1) / float(sd_s * sm_s)
            out[i, j] = np.clip(np.rint(val), 0, 255).astype(np.int64)
    return out


def make_table_cums_fn(A_int: np.ndarray, ws: list[int], gd: dict):
    Md, Mh, K = A_int.shape
    sd, sm = 360 // Md, 1440 // Mh
    allowed = {pw: np.array([str(u) not in gd or pw in gd[str(u)] for u in ws], dtype=bool) for pw in ws}
    cache = {}

    def eval_cums(d: int, m: int, pw: int):
        key = (d % 360, m % 1440, pw)
        res = cache.get(key)
        if res is not None:
            return res
        d0, fd = ((d % 360) // sd) % Md, (d % 360) % sd
        d1 = (d0 + 1) % Md
        m0, fm = ((m % 1440) // sm) % Mh, (m % 1440) % sm
        m1 = (m0 + 1) % Mh
        c0 = (sd - fd) * A_int[d0, m0] + fd * A_int[d1, m0]
        c1 = (sd - fd) * A_int[d0, m1] + fd * A_int[d1, m1]
        raw = (sm - fm) * c0 + fm * c1
        tot = int(raw.sum())
        if tot <= 0:
            v = np.where(allowed[pw], 1.0, 0.0)
        else:
            keep = (256 * raw >= 10 * tot) & allowed[pw]
            v = np.where(keep, raw.astype(np.float64), 0.0)
            if v.sum() <= 0:
                v = np.where(allowed[pw], 1.0, 0.0)
        s = v.sum()
        res = np.cumsum(v / s) if s > 0 else np.linspace(1.0 / K, 1.0, K)
        if len(cache) < 250000:
            cache[key] = res
        return res

    return eval_cums


def rebridge_segments_fast(orig_traj: list, S, meta: dict, ws: list[int], gd: dict, trusted: dict, target_dat, eval_cums, bcap_small: int = 160, bcap_large: int = 320) -> tuple[list, int, int]:
    from collections import defaultdict
    w2k = {w: i for i, w in enumerate(ws)}
    dur = {int(k): (int(v[0]), int(v[1])) for k, v in meta["dur"].items()}
    allowed_after = {pw: [w for w in ws if str(w) not in gd or pw in gd[str(w)]] for pw in ws}
    orig_by_r = {r: (t, w) for t, w, r in orig_traj}
    boot_r, last_r = orig_traj[0][2], orig_traj[-1][2]

    cell_obs = defaultdict(list)
    for r, (t, w) in sorted(trusted.items()):
        if (r - 1) in trusted:
            pw = trusted[r - 1][1]
            gm = tuple(u in allowed_after[pw] for u in ws)
            cell_obs[((t // 1440) % 360, t % 1440, gm)].append((int(S[3 * r]) % 100000, w2k[w]))

    anchors = [boot_r]
    for t_m, w_m, r_m in orig_traj[1:]:
        if r_m in trusted:
            em = t_m + dur[w_m][0] + (int(S[3 * r_m + 1]) % dur[w_m][1])
            if (t_m // 1440) < (em // 1440):
                anchors.append(r_m)
    if anchors[-1] != last_r and last_r in trusted:
        anchors.append(last_r)

    grows = []
    replaced, kept = 0, 0
    for rL, rR in zip(anchors, anchors[1:]):
        tL, wL = orig_by_r[rL]
        tR, wR = orig_by_r[rR]
        if rR == rL + 1:
            grows.append((tL, wL, rL))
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
                tf, wf = orig_by_r[r_fb]
                grows.append((tf, wf, r_fb))
            kept += 1
    for r_tail in range(anchors[-1], last_r + 1):
        tt, wt = orig_by_r[r_tail]
        grows.append((tt, wt, r_tail))
    return grows, replaced, kept


def latest_rolls_dir(base: Path) -> Path:
    v6 = base / "rolls/current"
    return v6 if (v6 / "1000.txt").exists() else (base / "rolls/current")


def score_on_present_v5(base: Path, p_pool: str, A_cand: np.ndarray, ws: list[int], gv5: dict, S) -> tuple[int, int]:
    gd_p = gv5.get(p_pool, {})
    rows = []
    for line in (latest_rolls_dir(base) / f"{p_pool}.txt").read_text().splitlines():
        if not line or line.startswith("#"):
            continue
        ps = line.split()
        rows.append((int(ps[0]), int(ps[2]), int(ps[3])))
    rmap = {r: (t, w) for t, w, r in rows}
    traj = []
    for t, w, r in rows:
        if (r - 1) in rmap:
            traj.append((rmap[r - 1][1], t, w, r))
    Md, Mh, K = A_cand.shape
    sd, sm = 360 // Md, 1440 // Mh
    allowed = {pw: np.array([str(u) not in gd_p or pw in gd_p[str(u)] for u in ws], dtype=bool) for pw in ws}
    miss = 0
    for pw, t, w, r in traj:
        d, m = (t // 1440) % 360, t % 1440
        d0, fd = (d // sd) % Md, d % sd
        d1 = (d0 + 1) % Md
        m0, fm = (m // sm) % Mh, m % sm
        m1 = (m0 + 1) % Mh
        c0 = (sd - fd) * A_cand[d0, m0] + fd * A_cand[d1, m0]
        c1 = (sd - fd) * A_cand[d0, m1] + fd * A_cand[d1, m1]
        raw = (sm - fm) * c0 + fm * c1
        tot = int(raw.sum())
        wc = np.where((256 * raw >= 10 * tot) & allowed[pw], raw, 0) if tot > 0 else np.where(allowed[pw], 1, 0)
        tw = int(wc.sum())
        if tw <= 0:
            wc = np.where(allowed[pw], 1, 0)
            tw = int(wc.sum())
        q = int(S[3 * r]) % 100000
        cum = 0
        pick = ws[-1]
        for k in range(K):
            cum += int(wc[k])
            if q * tw < 100000 * cum:
                pick = ws[k]
                break
        if pick != w:
            miss += 1
    return miss, len(traj)


def save_verified_uint8(
    out_dir: Path,
    pool: str,
    A_u8: np.ndarray,
    ws: list[int],
    orig_sol: dict,
    boot_r: int,
    boot_w: int,
    last_r: int,
    extra_meta: dict | None = None,
):
    out_dir.mkdir(parents=True, exist_ok=True)
    Md, Mh, K = A_u8.shape
    mx = int(A_u8.max())
    u8_arr = A_u8.astype(np.uint8)
    np.savez_compressed(
        out_dir / f"standalone_b1_{pool}.npz",
        A_int=u8_arr,
        Md=Md,
        Mh=Mh,
        kind="B1",
        weathers=np.array(ws, dtype=np.int32),
    )
    sol_u = dict(orig_sol)
    sol_u.update({
        "Md": Md,
        "Mh": Mh,
        "params": Md * Mh * K,
        "scale": mx,
        "max_val": mx,
        "bit_width": max(1, mx.bit_length()),
        "boot_roll": boot_r,
        "boot_weather": boot_w,
        "last_r": last_r,
    })
    if extra_meta:
        sol_u.update(extra_meta)
    (out_dir / f"standalone_b1_{pool}.json").write_text(json.dumps(sol_u, indent=2))


def solve_sanctorium_1061(base: Path, out_dir: Path):
    t0 = time.time()
    pool = "1061"
    S = np.load(base / "stream/mt19937_4357.npy", mmap_mode="r")
    dats = load_dats(base)
    target_dat = dats[293]
    A0, ws, sol0 = load_release_table(base, pool)
    K = len(ws)
    w2k = {w: i for i, w in enumerate(ws)}
    gd = {}
    dur = {w: (15, 5) for w in ws}
    boot_r, boot_w, last_r = 0, 6, 182985

    v5_full = load_v5_with_sources(latest_rolls_dir(base) / f"{pool}.txt")
    v5_rows = [(t, w, r) for t, _, w, r, _, _ in v5_full if t < 3110400]
    trusted = {r: (t, w) for t, w, r in v5_rows}

    N_tot = last_r - boot_r + 1
    ts_all = np.zeros(N_tot, dtype=np.int32)
    du_all = np.zeros(N_tot, dtype=np.int32)
    qs_all = np.zeros(N_tot, dtype=np.int32)
    cur_t = 0
    for r in range(N_tot):
        ts_all[r] = cur_t
        d_r = 15 + (int(S[3 * r + 1]) % 5)
        du_all[r] = d_r
        qs_all[r] = int(S[3 * r]) % 100000
        cur_t += d_r

    v5_sorted = sorted((r, t, w) for r, (t, w) in trusted.items() if r >= 1)
    obs_traj = [(0, boot_w, 0)] + [(t, w, r) for r, t, w in v5_sorted]

    # Fast downsample of existing exact 72x144 A0 onto (Md, Mh) + fast numpy box255 polish (15s, no slow scipy L-BFGS!)
    for Md, Mh in [(36, 24), (72, 24), (36, 48), (72, 48), (72, 72)]:
        print(f"[1061] Testing v5-only feasibility on {Md}x{Mh} ({Md*Mh*K} bytes)...", flush=True)
        P_obs = FastRollProblem(Md, Mh, K, ws, gd, obs_traj, S)
        A_seed = upsample_day_grid(A0, Md, Mh).astype(np.float64)
        a_box = box255_projected_polish(P_obs, A_seed, steps=1200, lr=3.5)
        nb_obs = len(P_obs.bad_rolls(a_box))
        print(f"  [1061 {Md}x{Mh}] v5 box255 bad={nb_obs}/{len(v5_sorted)} ({time.time()-t0:.1f}s)", flush=True)
        cur_A, nb_obs = cpsat_repair_soft(P_obs, a_box, cap=255, radius=255, rounds=26, sec_per_step=4.5)
        print(f"  [1061 {Md}x{Mh}] v5 soft-cpsat -> bad={nb_obs}/{len(v5_sorted)} ({time.time()-t0:.1f}s)", flush=True)
        if nb_obs > 0:
            continue

        print(f"  [1061 {Md}x{Mh}] 100% EXACT ON ALL {len(v5_sorted)} V5 ROLLS! Extending to 2,160 DAT days...", flush=True)
        for dat_round in range(6):
            sd, sm = 360 // Md, 1440 // Mh
            d_arr = (ts_all // 1440) % 360
            m_arr = ts_all % 1440
            d0, fd = (d_arr // sd) % Md, d_arr % sd
            d1 = (d0 + 1) % Md
            m0, fm = (m_arr // sm) % Mh, m_arr % sm
            m1 = (m0 + 1) % Mh
            c0 = (sd - fd)[:, None] * cur_A[d0, m0] + fd[:, None] * cur_A[d1, m0]
            c1 = (sd - fd)[:, None] * cur_A[d0, m1] + fd[:, None] * cur_A[d1, m1]
            raw_all = (sm - fm)[:, None] * c0 + fm[:, None] * c1
            tot_all = raw_all.sum(axis=1, keepdims=True)
            eff_all = np.where(256 * raw_all >= 10 * tot_all, raw_all, 0)
            act_all = np.maximum(1, eff_all.sum(axis=1, keepdims=True))
            cum_all = np.cumsum(eff_all, axis=1)
            picks_k = np.argmax((qs_all[:, None] * act_all) < (100000 * cum_all), axis=1)
            w_sched = np.array([ws[k] for k in picks_k], dtype=np.int32)
            w_sched[0] = boot_w
            for r_tr, (_, w_tr) in trusted.items():
                w_sched[r_tr] = w_tr

            mins = [[0] * 20 for _ in range(2160)]
            day_unrec_rolls = [[] for _ in range(2160)]
            for r in range(N_tot):
                t_s = int(ts_all[r])
                e_s = min(3110400, t_s + int(du_all[r]))
                w_r = int(w_sched[r])
                is_unrec = (r not in trusted) and (r > 0)
                for dy in range(t_s // 1440, (e_s - 1) // 1440 + 1):
                    ov = min(e_s, (dy + 1) * 1440) - max(t_s, dy * 1440)
                    mins[dy][w_r] += ov
                    if is_unrec and ov >= 10:
                        day_unrec_rolls[dy].append((r, ov))

            bad_days = []
            for dy in range(2160):
                rk = sorted((-((mins[dy][u] * 5) // 4), u) for u in ws)
                pred_dy = [rk[0][1], rk[1][1] if -rk[1][0] >= 300 else -1, -1]
                if pred_dy != target_dat[dy]:
                    bad_days.append(dy)

            print(f"    [1061 {Md}x{Mh}] dat_round={dat_round} bad_dat_days={len(bad_days)}/2160 ({time.time()-t0:.1f}s)", flush=True)
            if len(bad_days) == 0 and full_verify_Aint(cur_A, ws, dur, gd, boot_r, boot_w, last_r, v5_rows, dats, [293], S):
                save_verified_uint8(out_dir, pool, cur_A, ws, sol0, boot_r, boot_w, last_r)
                print(f"[SOLVED 1061!] {Md}x{Mh} ({Md*Mh*K} bytes, max={int(cur_A.max())}, {time.time()-t0:.1f}s)!", flush=True)
                return

            for dy in bad_days:
                p_req, s_req, _ = target_dat[dy]
                cands_r = day_unrec_rolls[dy]
                if not cands_r:
                    continue

                def dist_to_band(r_idx: int, target_w: int) -> float:
                    ki = w2k[target_w]
                    act_v = int(act_all[r_idx, 0])
                    lo_b = 0.0 if ki == 0 else (100000.0 * cum_all[r_idx, ki - 1] / act_v)
                    hi_b = 100000.0 * cum_all[r_idx, ki] / act_v
                    qv = float(qs_all[r_idx])
                    return 0.0 if lo_b <= qv < hi_b else min(abs(qv - lo_b), abs(qv - hi_b))

                for _ in range(40):
                    rk = sorted((-((mins[dy][u] * 5) // 4), u) for u in ws)
                    pred_dy = [rk[0][1], rk[1][1] if -rk[1][0] >= 300 else -1, -1]
                    if pred_dy == [p_req, s_req, -1]:
                        break
                    need_w = None
                    if s_req != -1 and mins[dy][s_req] < 240:
                        need_w = s_req
                    elif rk[0][1] != p_req:
                        need_w = p_req
                    elif s_req == -1 and -rk[1][0] >= 300:
                        need_w = p_req
                    elif s_req != -1 and rk[1][1] != s_req:
                        need_w = s_req
                    if need_w is None:
                        break
                    best_swap, best_cost = None, 1e18
                    for r_idx, ov in cands_r:
                        cw = int(w_sched[r_idx])
                        if cw == need_w:
                            continue
                        if cw == p_req and mins[dy][p_req] - ov <= max(240, mins[dy][s_req] if s_req != -1 else 0) + 15:
                            continue
                        if s_req != -1 and cw == s_req and mins[dy][s_req] - ov < 240:
                            continue
                        comp_bonus = -5000.0 if (s_req == -1 and cw == rk[1][1]) or (cw == rk[0][1] and rk[0][1] != p_req) else 0.0
                        cost = dist_to_band(r_idx, need_w) + comp_bonus
                        if cost < best_cost:
                            best_cost, best_swap = cost, r_idx
                    if best_swap is None:
                        break
                    old_w = int(w_sched[best_swap])
                    t_s = int(ts_all[best_swap])
                    e_s = min(3110400, t_s + int(du_all[best_swap]))
                    for d_aff in range(t_s // 1440, (e_s - 1) // 1440 + 1):
                        ov_aff = min(e_s, (d_aff + 1) * 1440) - max(t_s, d_aff * 1440)
                        mins[d_aff][old_w] -= ov_aff
                        mins[d_aff][need_w] += ov_aff
                    w_sched[best_swap] = need_w

            full_traj = [(int(ts_all[r]), int(w_sched[r]), r) for r in range(N_tot)]
            P_full = FastRollProblem(Md, Mh, K, ws, gd, full_traj, S)
            cand_f, nbad_f = cpsat_repair_soft(P_full, cur_A, cap=255, radius=255, rounds=28, sec_per_step=4.5, l1_anchor_3d=cur_A)
            cur_A = cand_f
            print(f"    [1061 {Md}x{Mh}] full 182986-roll soft-cpsat bad={nbad_f} ({time.time()-t0:.1f}s)", flush=True)
            if nbad_f == 0 and full_verify_Aint(cur_A, ws, dur, gd, boot_r, boot_w, last_r, v5_rows, dats, [293], S):
                save_verified_uint8(out_dir, pool, cur_A, ws, sol0, boot_r, boot_w, last_r)
                print(f"[SOLVED 1061!] {Md}x{Mh} ({Md*Mh*K} bytes, max={int(cur_A.max())}, {time.time()-t0:.1f}s)!", flush=True)
                return


def solve_pool_mh24(base: Path, out_dir: Path, pool: str):
    if pool == "1061":
        return solve_sanctorium_1061(base, out_dir)

    t0 = time.time()
    S = np.load(base / "stream/mt19937_4357.npy", mmap_mode="r")
    gv5 = json.loads((base / "meta/gates.json").read_bytes()) | {"1022": {"8": [0, 1, 2, 8], "12": [2]}}
    pg = json.loads((base / "meta/pool_groups.json").read_bytes()) | EXTRA_PG
    dats = load_dats(base)
    extra_raw = json.loads((base / "meta/extra_checks.json").read_bytes())
    extra_anchors = {int(rk): (int(tw[0]), int(tw[1])) for rk, tw in extra_raw.get(pool, {}).items()}

    A0, ws, sol0 = load_release_table(base, pool)
    Md0, Mh0, K = A0.shape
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

    v5_full = load_v5_with_sources(latest_rolls_dir(base) / f"{pool}.txt")
    v5_rows = [(t, w, r) for t, _, w, r, _, _ in v5_full if t < 3110400]
    trusted = {r: (t, w) for t, w, r in v5_rows}
    for r_c, tw_c in extra_anchors.items():
        trusted[r_c] = tw_c

    boot_r, boot_w = int(sol0["boot_roll"]), int(sol0["boot_weather"])
    orig_traj = generate_region_schedule_t0(A0.tolist(), ws, dur, gd, boot_r, boot_w)

    p_pool = CROSS_ERA_MAP.get(pool)
    A_pres = None
    pres_miss_before = None
    pres_tot_pairs = None
    candidate_trajs = []

    if p_pool is not None:
        A_pres, ws_p, _ = load_release_table(base, p_pool)
        assert ws_p == ws
        pres_miss_before, pres_tot_pairs = score_on_present_v5(base, p_pool, A0, ws, gv5, S)
        print(
            f"[{pool} <- {p_pool}] Start: {Md0}x{Mh0} ({Md0*Mh0*K}B) | before misses on present {p_pool} = "
            f"{pres_miss_before}/{pres_tot_pairs} ({100*pres_miss_before/pres_tot_pairs:.2f}%)",
            flush=True,
        )
        # Fast segment-wise A_present-guided re-bridge (~30-45s instead of 330s!)
        pres_cums = make_table_cums_fn(A_pres, ws, gd)
        hyb_g, n_rep, n_kept = rebridge_segments_fast(orig_traj, S, meta, ws, gd, trusted, dats[zones[0]], pres_cums)
        b_h, g_h, vm_h, _, bd_h, _ = eval_traj_metrics(hyb_g, S, meta, gd, {"v5": trusted}, dats, zones)
        if not b_h and not g_h and vm_h["v5"] == 0 and not bd_h:
            print(f"  [{pool}] Built A_present-guided trajectory (replaced={n_rep}, fallback={n_kept}, {time.time()-t0:.1f}s)!", flush=True)
            candidate_trajs.append(("present_guided", hyb_g))
        else:
            candidate_trajs.append(("orig_traj", orig_traj))
        md_p = A_pres.shape[0]
        md_order = sorted({md_p, 24, 36}, key=lambda x: (x < md_p, x))
        # Try whole-hour Mh=24 first; if v5-only blocks Mh=24, fall back to (md_p, 48)/(24, 48)/(36, 48) so cross-era L1 transfer STILL lands!
        grid_cands = [(md, 24) for md in md_order] + [(max(md_p, 24), 48), (36, 48)]
    else:
        print(f"[{pool}] Start standalone: {Md0}x{Mh0} ({Md0*Mh0*K}B)", flush=True)
        # Try fast orig_traj FIRST (takes 0.1s!) before spending time re-bridging all gaps!
        candidate_trajs.append(("orig_traj", orig_traj))
        grid_cands = [(12, 24), (24, 24), (36, 24)]
        if Mh0 >= 96:
            grid_cands += [(24, 48), (36, 48)]

    for Md_try, Mh_try in grid_cands:
        if p_pool is None and (Mh_try > Mh0 or (Mh_try == Mh0 and Md_try >= Md0)):
            continue
        if p_pool is not None and Mh_try > Mh0:
            continue

        for t_label, init_traj in candidate_trajs:
            work_g = list(init_traj)
            b_r, b_w, l_r = work_g[0][2], work_g[0][1], work_g[-1][2]
            meta_c = dict(meta)
            meta_c["start"] = b_r
            meta_c["last"] = l_r
            meta_c["end_cands"] = [l_r, l_r]

            l1_anc = upsample_day_grid(A_pres, Md_try, Mh_try) if A_pres is not None else None
            if l1_anc is not None:
                cur_init = l1_anc.copy()
            else:
                A_kg, _, _, _ = fit_b1_on_grows(work_g, Md_try, Mh_try, ws, w2k, gd, S)
                P0 = FastRollProblem(Md_try, Mh_try, K, ws, gd, work_g, S)
                cur_init = box255_projected_polish(P0, A_kg.T.reshape(Md_try, Mh_try, K), steps=400, lr=3.0)

            for rb_it in range(7):
                P = FastRollProblem(Md_try, Mh_try, K, ws, gd, work_g, S)
                nb_init = len(P.bad_rolls(cur_init))
                if nb_init == 0:
                    cand, nbad = cur_init.copy(), 0
                else:
                    cand, nbad = cpsat_repair_soft(
                        P,
                        cur_init,
                        cap=255,
                        radius=255,
                        rounds=22,
                        sec_per_step=3.5,
                        l1_anchor_3d=l1_anc,
                    )
                print(
                    f"  [{pool} {Md_try}x{Mh_try} {t_label}] rb={rb_it} init_bad={nb_init} -> soft_cpsat_bad={nbad} ({time.time()-t0:.1f}s)",
                    flush=True,
                )

                if nbad == 0:
                    l_r = work_g[-1][2]
                    b_w = work_g[0][1]
                    if full_verify_Aint(cand, ws, dur, gd, b_r, b_w, l_r, v5_rows, dats, zones, S):
                        g_chk = {r: (t, w) for t, w, r in generate_region_schedule_t0(cand.tolist(), ws, dur, gd, b_r, b_w)}
                        extra_ok = sum(1 for r_c, tw_c in extra_anchors.items() if g_chk.get(r_c) == tw_c)
                        if extra_ok == len(extra_anchors):
                            extra_m = {"solver_source": t_label}
                            if A_pres is not None:
                                p_miss_after, _ = score_on_present_v5(base, p_pool, cand, ws, gv5, S)
                                l1_diff = int(np.abs(cand - l1_anc).sum())
                                exact_cells = int(np.all(cand == l1_anc, axis=2).sum())
                                tot_cells = Md_try * Mh_try
                                extra_m.update({
                                    "cross_era_present_pool": p_pool,
                                    "present_v5_misses_before": pres_miss_before,
                                    "present_v5_misses_after": p_miss_after,
                                    "present_v5_total_pairs": pres_tot_pairs,
                                    "l1_byte_diff_from_present": l1_diff,
                                    "identical_cells_with_present": f"{exact_cells}/{tot_cells}",
                                })
                                # Only accept an Mh=48 fallback if it strictly improves present-climate agreement or grid size
                                if Mh_try == Mh0 and Md_try >= Md0 and p_miss_after >= pres_miss_before:
                                    break
                                print(
                                    f"[SOLVED CROSS-ERA {pool}!] {Md0}x{Mh0} -> {Md_try}x{Mh_try} ({Md_try*Mh_try*K}B, max={int(cand.max())}) | "
                                    f"present {p_pool} misses: {pres_miss_before} -> {p_miss_after}/{pres_tot_pairs} "
                                    f"({100*(1 - p_miss_after/pres_tot_pairs):.2f}% match!) | exact cells={exact_cells}/{tot_cells} | L1={l1_diff} ({time.time()-t0:.1f}s)!",
                                    flush=True,
                                )
                            else:
                                print(
                                    f"[SOLVED MH24 {pool}!] {Md0}x{Mh0} -> {Md_try}x{Mh_try} ({Md_try*Mh_try*K}B, max={int(cand.max())}) | "
                                    f"EXTRA={extra_ok}/{len(extra_anchors)} ({time.time()-t0:.1f}s)!",
                                    flush=True,
                                )
                            save_verified_uint8(out_dir, pool, cand, ws, sol0, b_r, b_w, l_r, extra_m)
                            return

                if nbad > 95:
                    break

                bad_i = [int(i) + 1 for i in P.bad_rolls(cand)]
                movable = [idx for idx in bad_i if not (work_g[idx][2] in trusted and work_g[idx - 1][2] in trusted)]
                if not movable:
                    print(f"    [{pool} {Md_try}x{Mh_try}] remaining {len(bad_i)} bad rolls are fixed v5+v5 pairs; trying next grid.", flush=True)
                    break

                A_kg_guide = cand.reshape(Md_try * Mh_try, K).T.astype(np.float64)
                pad_days = 4 if rb_it < 2 else (9 if rb_it < 4 else 16)
                nxt_g = surgical_barrier_rebridge(
                    work_g, movable[:50], A_kg_guide, Md_try, Mh_try, S, meta_c, ws, w2k, gd, trusted, dats, zones, pad_d=pad_days
                )
                if nxt_g == work_g:
                    nxt_g = surgical_barrier_rebridge(
                        work_g, bad_i[:50], A_kg_guide, Md_try, Mh_try, S, meta_c, ws, w2k, gd, trusted, dats, zones, pad_d=18
                    )
                    if nxt_g == work_g:
                        break
                work_g = nxt_g
                b_r, b_w, l_r = work_g[0][2], work_g[0][1], work_g[-1][2]
                meta_c["last"] = l_r
                meta_c["end_cands"] = [l_r, l_r]
                cur_init = cand.copy()

    print(f"[OPEN-R7 {pool}] stayed at {Md0}x{Mh0} after {time.time()-t0:.1f}s", flush=True)


if __name__ == "__main__":
    base_p = Path(sys.argv[1])
    out_p = base_p / "witnesses/staged"
    for p_id in sys.argv[2].split(","):
        solve_pool_mh24(base_p, out_p, p_id.strip())
