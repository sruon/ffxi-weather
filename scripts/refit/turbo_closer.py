"""
Knot-indexed fast scorer and cross-era prior regularizer for sparse regional pools.
"""
from __future__ import annotations

import os
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[_v] = "1"

import json
import sys
import time
from collections import defaultdict
from pathlib import Path
from typing import Any
import numpy as np
from ortools.sat.python import cp_model

HERE = Path(__file__).resolve().parent
R6 = HERE
R5 = HERE
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(R6))
sys.path.insert(0, str(R5))

from cpsat_packer import FastRollProblem, full_verify_Aint
from cross_era_solver import (
    load_release_table,
    make_table_cums_fn,
    rebridge_segments_fast,
    save_verified_uint8,
    score_on_present_v5,
    upsample_day_grid,
)
from complete_2d_solver import load_dats
from regional_b1_solver import eval_traj_metrics
from anchored_b1_solver import load_v5_with_sources
from gap_bridge_solver import EXTRA_PG, bridge_segment_cropped
from b1_engine import EXTRA_DUR, generate_region_schedule_t0

CROSS_ERA_POLICY: dict[str, tuple[str, str]] = {
    "1020": ("1001", "full"),
    "1022": ("1033", "full"),
    "1026": ("1036", "full"),
    "1027": ("1002", "full"),
    "1048": ("1037", "full"),
    "r60":  ("1042", "full"),
    "r61":  ("1005", "full"),
    "1019": ("1000", "no_midnight"),
    "1023": ("1034", "no_midnight"),
}


def bad_rolls_on_subset(P: FastRollProblem, A2: np.ndarray, rows: np.ndarray) -> np.ndarray:
    if len(rows) == 0:
        return rows
    nd = P.node[rows]
    co = P.co[rows]
    raw = (
        A2[nd[:, 0]] * co[:, 0:1]
        + A2[nd[:, 1]] * co[:, 1:2]
        + A2[nd[:, 2]] * co[:, 2:3]
        + A2[nd[:, 3]] * co[:, 3:4]
    )
    tot = raw.sum(axis=1, keepdims=True)
    has_tie = np.any(128 * raw == 5 * tot, axis=1) | (tot[:, 0] <= 0)
    eff = np.where((128 * raw >= 5 * tot) & P.gate[rows], raw, 0)
    act = eff.sum(axis=1)
    cum = np.cumsum(eff, axis=1)
    idx = np.arange(len(rows))
    z = P.labels[rows]
    hi = 100000 * cum[idx, z]
    lo = np.where(z == 0, 0, 100000 * cum[idx, np.maximum(0, z - 1)])
    qt = P.q[rows] * act
    wrong = (act <= 0) | (qt < lo) | (qt >= hi) | has_tie
    return rows[wrong]


def build_knot_index(P: FastRollProblem) -> list[np.ndarray]:
    buckets: list[list[int]] = [[] for _ in range(P.Md * P.Mh)]
    for i in range(len(P.q)):
        seen_k = set()
        for kn, c in zip(P.node[i], P.co[i]):
            if c > 0 and int(kn) not in seen_k:
                seen_k.add(int(kn))
                buckets[int(kn)].append(i)
    return [np.array(b, dtype=np.int32) for b in buckets]


def local_halo_cpsat_step(
    P: FastRollProblem,
    cur_2d: np.ndarray,
    anc_2d: np.ndarray,
    target_indices: list[int],
    bad_mask: np.ndarray,
    knot_to_rows: list[np.ndarray],
    halo: int,
    rad: int,
    time_lim: float = 0.30,
    hard_all_targets: bool = True,
) -> tuple[np.ndarray | None, np.ndarray]:
    knot_set: set[int] = set()
    for ti in target_indices:
        active_corners = P.node[ti][P.co[ti] > 0]
        ds, hs = np.divmod(active_corners, P.Mh)
        for d, h in zip(ds, hs):
            for u in range(-halo, halo + 1):
                for v in range(-halo, halo + 1):
                    knot_set.add(((int(d) + u) % P.Md) * P.Mh + ((int(h) + v) % P.Mh))
    halo_knots = sorted(knot_set)
    row_chunks = [knot_to_rows[kn] for kn in halo_knots if len(knot_to_rows[kn])]
    if not row_chunks:
        return None, np.empty(0, dtype=np.int32)
    touch_rows = np.unique(np.concatenate(row_chunks))
    target_set = set(target_indices) if hard_all_targets else {target_indices[0]}

    lo_k: dict[tuple[int, int], int] = {}
    hi_k: dict[tuple[int, int], int] = {}
    model = cp_model.CpModel()
    vars_k: dict[tuple[int, int], Any] = {}
    devs = []

    for kn in halo_knots:
        for j in range(P.K):
            c_v = int(cur_2d[kn, j])
            a_v = int(anc_2d[kn, j])
            lv = max(0, c_v - rad)
            hv = min(255, c_v + rad)
            lo_k[(kn, j)] = lv
            hi_k[(kn, j)] = hv
            v = model.new_int_var(lv, hv, "")
            vars_k[(kn, j)] = v
            model.add_hint(v, c_v)
            md = max(abs(a_v - lv), abs(hv - a_v))
            d_var = model.new_int_var(0, md, "")
            model.add(d_var >= v - a_v)
            model.add(d_var >= a_v - v)
            devs.append(d_var)

    other_misses = []
    for r_idx in touch_rows:
        i = int(r_idx)
        must_pass = (not bad_mask[i]) or (i in target_set)

        grp_raw: dict[int, int] = {}
        for n, c in zip(P.node[i], P.co[i]):
            if c:
                grp_raw[int(n)] = grp_raw.get(int(n), 0) + int(c)
        group = list(grp_raw.items())
        g = int(np.gcd.reduce([c for _, c in group]))
        group = [(n, c // g) for n, c in group]

        amin = np.zeros(P.K, dtype=np.int64)
        amax = np.zeros(P.K, dtype=np.int64)
        raw_exprs = []
        for j in range(P.K):
            terms = []
            lo_sum, hi_sum = 0, 0
            for n, c in group:
                if n in knot_set:
                    terms.append(c * vars_k[(n, j)])
                    lo_sum += c * lo_k[(n, j)]
                    hi_sum += c * hi_k[(n, j)]
                else:
                    fv = int(cur_2d[n, j])
                    if fv:
                        terms.append(c * fv)
                    lo_sum += c * fv
                    hi_sum += c * fv
            amin[j] = lo_sum
            amax[j] = hi_sum
            raw_exprs.append(sum(terms) if terms else 0)

        total = sum(raw_exprs)
        z, q = int(P.labels[i]), int(P.q[i])

        if must_pass:
            eff = []
            for j, v in enumerate(raw_exprs):
                lower = int(123 * amin[j] - 5 * (amax.sum() - amax[j]))
                upper = int(123 * amax[j] - 5 * (amin.sum() - amin[j]))
                if (P.gate[i, j] and j == z) or lower >= 1:
                    if lower < 1:
                        model.add(128 * v >= 5 * total + 1)
                    eff.append(v if P.gate[i, j] else 0)
                elif upper <= -1:
                    eff.append(0)
                else:
                    f = model.new_bool_var("")
                    model.add(128 * v >= 5 * total + 1).only_enforce_if(f)
                    model.add(128 * v <= 5 * total - 1).only_enforce_if(~f)
                    if P.gate[i, j]:
                        e = model.new_int_var(0, int(amax[j]), "")
                        model.add(e == v).only_enforce_if(f)
                        model.add(e == 0).only_enforce_if(~f)
                        eff.append(e)
                    else:
                        eff.append(0)
            active = sum(eff)
            if z > 0:
                model.add(q * active >= 100000 * sum(eff[:z]))
            if z < P.K - 1:
                model.add(q * active < 100000 * sum(eff[: z + 1]))
            else:
                model.add(active >= 1)
        else:
            ok_i = model.new_bool_var("")
            miss_i = model.new_bool_var("")
            model.add(ok_i + miss_i == 1)
            model.add_hint(ok_i, 0)
            model.add_hint(miss_i, 1)
            other_misses.append(miss_i)
            eff = []
            for j, v in enumerate(raw_exprs):
                lower = int(123 * amin[j] - 5 * (amax.sum() - amax[j]))
                upper = int(123 * amax[j] - 5 * (amin.sum() - amin[j]))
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

    model.minimize(100000 * sum(other_misses) + sum(devs))
    solver = cp_model.CpSolver()
    solver.parameters.num_search_workers = 1
    solver.parameters.max_time_in_seconds = time_lim
    st = solver.solve(model)
    if st not in (cp_model.FEASIBLE, cp_model.OPTIMAL):
        return None, touch_rows

    out = cur_2d.copy()
    for (kn, j), v in vars_k.items():
        out[kn, j] = solver.value(v)
    return out, touch_rows


def local_halo_cpsat_pass(
    P: FastRollProblem,
    init_3d: np.ndarray,
    anchor_3d: np.ndarray,
    max_targets_per_stage: int = 120,
    focus_bad_only: set[int] | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    cur_2d = np.clip(init_3d.copy().reshape(-1, P.K), 0, 255).astype(np.int64)
    anc_2d = np.clip(anchor_3d.copy().reshape(-1, P.K), 0, 255).astype(np.int64)
    bad = P.bad_rolls(cur_2d)
    if len(bad) == 0:
        return cur_2d.reshape(P.Md, P.Mh, P.K), bad

    knot_to_rows = build_knot_index(P)
    rng = np.random.default_rng(20261210)
    bad_mask = np.zeros(len(P.q), dtype=bool)
    bad_mask[bad] = True
    n_bad = int(bad_mask.sum())

    stages = [
        (0, 16, 0.16),
        (0, 64, 0.20),
        (1, 32, 0.28),
        (1, 128, 0.35),
        (1, 255, 0.45),
        (2, 160, 0.60),
    ]
    for halo, rad, tlim in stages:
        if n_bad == 0:
            break
        cur_bad_idxs = np.flatnonzero(bad_mask)
        if focus_bad_only is not None:
            cur_bad_idxs = np.array([x for x in cur_bad_idxs if int(x) in focus_bad_only], dtype=np.int64)
            if len(cur_bad_idxs) == 0:
                break
        order = rng.permutation(cur_bad_idxs)[:max_targets_per_stage]
        for ti in order:
            t_idx = int(ti)
            if not bad_mask[t_idx]:
                continue
            upd, touch_rows = local_halo_cpsat_step(
                P, cur_2d, anc_2d, [t_idx], bad_mask, knot_to_rows, halo=halo, rad=rad, time_lim=tlim
            )
            if upd is not None:
                old_sub_bad = int(bad_mask[touch_rows].sum())
                new_sub_bad_rows = bad_rolls_on_subset(P, upd, touch_rows)
                if len(new_sub_bad_rows) < old_sub_bad:
                    cur_2d = upd
                    bad_mask[touch_rows] = False
                    bad_mask[new_sub_bad_rows] = True
                    n_bad = int(bad_mask.sum())
                    if n_bad == 0:
                        break

    # Endgame wider/joint halo when <= 18 bad rolls remain!
    if 0 < n_bad <= 18:
        rem_b = [int(x) for x in np.flatnonzero(bad_mask)]
        for ti in list(rem_b):
            if not bad_mask[ti]:
                continue
            upd, touch_rows = local_halo_cpsat_step(
                P, cur_2d, anc_2d, [ti], bad_mask, knot_to_rows, halo=3, rad=255, time_lim=1.5
            )
            if upd is not None:
                old_sub_bad = int(bad_mask[touch_rows].sum())
                new_sub_bad_rows = bad_rolls_on_subset(P, upd, touch_rows)
                if len(new_sub_bad_rows) < old_sub_bad:
                    cur_2d = upd
                    bad_mask[touch_rows] = False
                    bad_mask[new_sub_bad_rows] = True
                    n_bad = int(bad_mask.sum())
        if 0 < n_bad <= 6:
            rem_b = [int(x) for x in np.flatnonzero(bad_mask)]
            upd, touch_rows = local_halo_cpsat_step(
                P, cur_2d, anc_2d, rem_b, bad_mask, knot_to_rows, halo=3, rad=255, time_lim=3.0, hard_all_targets=False
            )
            if upd is not None:
                old_sub_bad = int(bad_mask[touch_rows].sum())
                new_sub_bad_rows = bad_rolls_on_subset(P, upd, touch_rows)
                if len(new_sub_bad_rows) < old_sub_bad:
                    cur_2d = upd
                    bad_mask[touch_rows] = False
                    bad_mask[new_sub_bad_rows] = True

    final_bad = P.bad_rolls(cur_2d)
    return cur_2d.reshape(P.Md, P.Mh, P.K), final_bad


def make_tabu_cums_fn(A_int: np.ndarray, ws: list[int], gd: dict, banned_dmpw: dict[tuple[int, int, int], set[int]]):
    Md, Mh, K = A_int.shape
    sd, sm = 360 // Md, 1440 // Mh
    w2k = {w: i for i, w in enumerate(ws)}
    allowed = {pw: np.array([str(u) not in gd or pw in gd[str(u)] for u in ws], dtype=bool) for pw in ws}

    def eval_cums(d: int, m: int, pw: int):
        d_m, m_m = d % 360, m % 1440
        d0, fd = (d_m // sd) % Md, d_m % sd
        d1 = (d0 + 1) % Md
        m0, fm = (m_m // sm) % Mh, m_m % sm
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
        bans = banned_dmpw.get((d_m, m_m, pw))
        if bans:
            for bw in bans:
                if bw in w2k:
                    v[w2k[bw]] *= 0.02
            for k in range(K):
                if allowed[pw][k] and v[k] == 0.0:
                    v[k] = 0.25
        s = v.sum()
        return np.cumsum(v / s) if s > 0 else np.linspace(1.0 / K, 1.0, K)

    return eval_cums


def count_segment_bad(seg_with_end: list[tuple[int, int, int]], cur_A: np.ndarray, ws: list[int], gd: dict, S) -> int:
    if len(seg_with_end) <= 1:
        return 0
    P_seg = FastRollProblem(cur_A.shape[0], cur_A.shape[1], len(ws), ws, gd, seg_with_end, S)
    return len(P_seg.bad_rolls(cur_A.reshape(-1, len(ws))))


def rebridge_bad_segments_tabu(
    work_g: list[tuple[int, int, int]],
    bad_rem: np.ndarray,
    cur_A: np.ndarray,
    S,
    meta: dict,
    ws: list[int],
    gd: dict,
    trusted: dict,
    target_dat,
) -> tuple[list[tuple[int, int, int]], int]:
    """Re-bridges ONLY the anchor segments containing `bad_rem` rolls using `cur_A` + tabu perturbations!"""
    w2k = {w: i for i, w in enumerate(ws)}
    dur = {int(k): (int(v[0]), int(v[1])) for k, v in meta["dur"].items()}
    allowed_after = {pw: [w for w in ws if str(w) not in gd or pw in gd[str(w)]] for pw in ws}
    by_r = {r: (t, w) for t, w, r in work_g}
    boot_r, last_r = work_g[0][2], work_g[-1][2]

    cell_obs = defaultdict(list)
    for r, (t, w) in sorted(trusted.items()):
        if (r - 1) in trusted:
            pw = trusted[r - 1][1]
            gm = tuple(u in allowed_after[pw] for u in ws)
            cell_obs[((t // 1440) % 360, t % 1440, gm)].append((int(S[3 * r]) % 100000, w2k[w]))

    anchors = [boot_r]
    for t_m, w_m, r_m in work_g[1:]:
        if r_m in trusted:
            em = t_m + dur[w_m][0] + (int(S[3 * r_m + 1]) % dur[w_m][1])
            if (t_m // 1440) < (em // 1440):
                anchors.append(r_m)
    if anchors[-1] != last_r and last_r in trusted:
        anchors.append(last_r)

    bad_r_set = {work_g[int(i) + 1][2] for i in bad_rem}
    base_cums = make_table_cums_fn(cur_A, ws, gd)

    grows: list[tuple[int, int, int]] = []
    changed_segs = 0

    for rL, rR in zip(anchors, anchors[1:]):
        tL, wL = by_r[rL]
        tR, wR = by_r[rR]
        if rR == rL + 1:
            grows.append((tL, wL, rL))
            continue

        has_bad = any((r_chk in bad_r_set) for r_chk in range(rL + 1, rR + 1))
        old_seg = [(by_r[r_k][0], by_r[r_k][1], r_k) for r_k in range(rL, rR)]
        if not has_bad:
            grows.extend(old_seg)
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

        old_bad_cnt = count_segment_bad(old_seg + [(tR, wR, rR)], cur_A, ws, gd, S)
        best_seg = old_seg
        best_cnt = old_bad_cnt
        moved = False

        # Candidate 1: exact cur_A guide at high beam width
        cand1 = bridge_segment_cropped(
            rL, tL, wL, rR, tR, wR, False, last_r, last_r, pre_m20, post_m20,
            S, ws, w2k, dur, allowed_after, trusted, target_dat, base_cums, cell_obs, False, beam_cap=900,
        )
        if cand1 is not None and cand1 != old_seg:
            c1_cnt = count_segment_bad(cand1 + [(tR, wR, rR)], cur_A, ws, gd, S)
            if c1_cnt < best_cnt:
                best_seg, best_cnt, moved = cand1, c1_cnt, True

        # Candidate 2 & 3: tabu-steered alternate bridges if segment still has bad rolls!
        if best_cnt > 0:
            bans1: dict[tuple[int, int, int], set[int]] = defaultdict(set)
            bans2: dict[tuple[int, int, int], set[int]] = defaultdict(set)
            full_s = best_seg + [(tR, wR, rR)]
            for idx_s in range(1, len(full_s)):
                ts_i, ws_i, rs_i = full_s[idx_s]
                pw_i = full_s[idx_s - 1][1]
                if rs_i in bad_r_set and rs_i not in trusted:
                    bans1[((ts_i // 1440) % 360, ts_i % 1440, pw_i)].add(ws_i)
                    bans2[((ts_i // 1440) % 360, ts_i % 1440, pw_i)].add(ws_i)
                    if idx_s >= 2 and full_s[idx_s - 1][2] not in trusted:
                        tp, wp, _ = full_s[idx_s - 1]
                        pwp = full_s[idx_s - 2][1]
                        bans2[((tp // 1440) % 360, tp % 1440, pwp)].add(wp)

            for bans in (bans1, bans2):
                if not bans:
                    continue
                tabu_fn = make_tabu_cums_fn(cur_A, ws, gd, bans)
                cand_t = bridge_segment_cropped(
                    rL, tL, wL, rR, tR, wR, False, last_r, last_r, pre_m20, post_m20,
                    S, ws, w2k, dur, allowed_after, trusted, target_dat, tabu_fn, cell_obs, False, beam_cap=1100,
                )
                if cand_t is not None and cand_t != old_seg:
                    ct_cnt = count_segment_bad(cand_t + [(tR, wR, rR)], cur_A, ws, gd, S)
                    if ct_cnt < best_cnt or (not moved and ct_cnt <= old_bad_cnt + 1):
                        best_seg, best_cnt, moved = cand_t, ct_cnt, True
                        if best_cnt == 0:
                            break

        if moved:
            changed_segs += 1
        grows.extend(best_seg)

    for r_tail in range(anchors[-1], last_r + 1):
        tt, wt = by_r[r_tail]
        grows.append((tt, wt, r_tail))

    return grows, changed_segs


def list_seed_seeds_36_first(seed_dir: Path, pool: str, p_pool: str | None, include_smaller: bool = False) -> list[tuple[str, Path, np.ndarray]]:
    """Orders `36x24` seeds FIRST (joint cross-era then pool-specific) for fast guaranteed `Mh = 24` closure!"""
    cands = []
    if p_pool is not None:
        for fn in sorted(seed_dir.glob(f"witness_{pool}+{p_pool}_*.npz")):
            with np.load(fn) as z:
                A = z["A"].astype(np.int64)
            cands.append((0 if A.shape[0] == 36 else 2, -A.shape[0], f"joint_{fn.stem}", fn, A))
    for fn in sorted(seed_dir.glob(f"witness_{pool}_*.npz")):
        with np.load(fn) as z:
            A = z["A"].astype(np.int64)
        if not include_smaller and A.shape[0] < 24 and any(seed_dir.glob(f"witness_{pool}_36x24.npz")):
            continue
        cands.append((1 if A.shape[0] == 36 else 3, -A.shape[0], f"seed_{fn.stem}", fn, A))
    cands.sort(key=lambda x: (x[0], x[1]))
    return [(lbl, fn, A) for _, _, lbl, fn, A in cands]


def solve_sanctorium_1061_turbo(base: Path, seed_dir: Path, out_dir: Path):
    if (out_dir / "standalone_b1_1061.npz").exists():
        print("[SKIP 1061] already solved in staged/", flush=True)
        return
    t0 = time.time()
    pool = "1061"
    S = np.load(base / "stream/mt19937_4357.npy", mmap_mode="r")
    dats = load_dats(base)
    target_dat = dats[293]
    _, ws, sol0 = load_release_table(base, pool)
    K = len(ws)
    w2k = {w: i for i, w in enumerate(ws)}
    gd: dict[str, list[int]] = {}
    dur = {w: (15, 5) for w in ws}
    boot_r, boot_w, last_r = 0, 6, 182985

    v5_full = load_v5_with_sources(base / f"rolls/current/{pool}.txt")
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

    # Try 72x24 FIRST for super-fast closure (2x seasonal slack!), then also shrink to 36x24!
    seed_cands = [p for p in [seed_dir / "witness_1061_72x24.npz", seed_dir / "witness_1061_36x24.npz"] if p.exists()]

    for seed_p in seed_cands:
        with np.load(seed_p) as z:
            cur_A = z["A"].astype(np.int64)
        Md, Mh, _ = cur_A.shape
        anc_A = cur_A.copy()

        # Lock ONLY real v5 observations + incremental bad-DAT-day nudges (NOT 109,000 unrecorded rolls!)
        locked_rolls: dict[int, int] = {r: w for r, (_, w) in trusted.items() if r >= 1}

        for dat_round in range(25):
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

            mins = [[0] * 20 for _ in range(2160)]
            day_unrec_rolls: list[list[tuple[int, int]]] = [[] for _ in range(2160)]
            for r in range(N_tot):
                t_s = int(ts_all[r])
                e_s = min(3110400, t_s + int(du_all[r]))
                w_r = int(w_sched[r])
                is_unrec = (r not in trusted) and (r > 0)
                for dy in range(t_s // 1440, (e_s - 1) // 1440 + 1):
                    ov = min(e_s, (dy + 1) * 1440) - max(t_s, dy * 1440)
                    mins[dy][w_r] += ov
                    if is_unrec and ov >= 12:
                        day_unrec_rolls[dy].append((r, ov))

            bad_days = []
            for dy in range(2160):
                rk = sorted((-((mins[dy][u] * 5) // 4), u) for u in ws)
                pred_dy = [rk[0][1], rk[1][1] if -rk[1][0] >= 300 else -1, -1]
                if pred_dy != target_dat[dy]:
                    bad_days.append(dy)

            v5_miss_now = sum(1 for r_tr, (_, w_tr) in trusted.items() if int(w_sched[r_tr]) != w_tr)
            print(
                f"  [1061 {Md}x{Mh}] round={dat_round} v5_miss={v5_miss_now} bad_dat_days={len(bad_days)}/2160 "
                f"(locked={len(locked_rolls)}, {time.time()-t0:.1f}s)",
                flush=True,
            )

            if v5_miss_now == 0 and len(bad_days) == 0 and full_verify_Aint(cur_A, ws, dur, gd, boot_r, boot_w, last_r, v5_rows, dats, [293], S):
                save_verified_uint8(out_dir, pool, cur_A, ws, sol0, boot_r, boot_w, last_r, {"solver_source": f"seed_{Md}x{Mh}"})
                print(f"[SOLVED 1061!] -> {Md}x{Mh} ({Md*Mh*K}B, max={int(cur_A.max())}, {time.time()-t0:.1f}s)!", flush=True)
                if Md == 36:
                    return
                break  # Banked 72x24, now try shrinking to 36x24 too!

            # Batch at most 70 bad DAT days per round, picking lowest-distance boundary rolls!
            def dist_to_band(r_idx: int, target_w: int) -> float:
                ki = w2k[target_w]
                act_v = int(act_all[r_idx, 0])
                lo_b = 0.0 if ki == 0 else (100000.0 * cum_all[r_idx, ki - 1] / act_v)
                hi_b = 100000.0 * cum_all[r_idx, ki] / act_v
                qv = float(qs_all[r_idx])
                return 0.0 if lo_b <= qv < hi_b else min(abs(qv - lo_b), abs(qv - hi_b))

            new_nudges: set[int] = set()
            for dy in bad_days[:75]:
                p_req, s_req, _ = target_dat[dy]
                cands_r = day_unrec_rolls[dy]
                if not cands_r:
                    continue
                for _ in range(35):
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
                        comp_bonus = -2500.0 if (s_req == -1 and cw == rk[1][1]) or (cw == rk[0][1] and rk[0][1] != p_req) else 0.0
                        lock_pen = 6000.0 if r_idx in locked_rolls else 0.0
                        cost = dist_to_band(r_idx, need_w) + comp_bonus + lock_pen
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
                    locked_rolls[best_swap] = need_w
                    new_nudges.add(best_swap)

            sorted_lr = sorted(locked_rolls.items())
            sparse_traj = [(0, boot_w, 0)] + [(int(ts_all[r]), w, r) for r, w in sorted_lr]
            r_to_pidx = {r: idx for idx, (r, _) in enumerate(sorted_lr)}
            focus_set = {r_to_pidx[r] for r in new_nudges if r in r_to_pidx}

            P_sp = FastRollProblem(Md, Mh, K, ws, gd, sparse_traj, S)
            cur_A, bad_sp = local_halo_cpsat_pass(P_sp, cur_A, anc_A, max_targets_per_stage=220, focus_bad_only=focus_set or None)
            # Drop any unrecorded nudge that CP-SAT could not satisfy with v5 hard-locked so next round picks an easier roll on that day!
            if len(bad_sp) > 0:
                for bi in bad_sp:
                    r_fail = sparse_traj[int(bi) + 1][2]
                    if r_fail not in trusted and r_fail in locked_rolls:
                        del locked_rolls[r_fail]


def close_pool_turbo(base: Path, seed_dir: Path, out_dir: Path, pool: str, include_smaller: bool = False):
    if pool == "1061":
        return solve_sanctorium_1061_turbo(base, seed_dir, out_dir)
    if (out_dir / f"standalone_b1_{pool}.npz").exists() and not include_smaller:
        print(f"[SKIP {pool}] already solved in staged/", flush=True)
        return

    t0 = time.time()
    S = np.load(base / "stream/mt19937_4357.npy", mmap_mode="r")
    gv5 = json.loads((base / "meta/gates.json").read_bytes())
    pg = json.loads((base / "meta/pool_groups.json").read_bytes()) | EXTRA_PG
    dats = load_dats(base)
    extra_raw = json.loads((base / "meta/extra_checks.json").read_bytes())
    extra_anchors = {int(rk): (int(tw[0]), int(tw[1])) for rk, tw in extra_raw.get(pool, {}).items()}

    A0, ws, sol0 = load_release_table(base, pool)
    Md0, Mh0, K = A0.shape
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
    trusted = {r: (t, w) for t, w, r in v5_rows}
    for r_c, tw_c in extra_anchors.items():
        trusted[r_c] = tw_c

    boot_r, boot_w = int(sol0["boot_roll"]), int(sol0["boot_weather"])
    orig_traj = generate_region_schedule_t0(A0.tolist(), ws, dur, gd, boot_r, boot_w)

    pol = CROSS_ERA_POLICY.get(pool)
    p_pool = pol[0] if pol else None
    pol_mode = pol[1] if pol else None
    A_pres = None
    pres_miss_before, pres_tot_pairs = None, None
    if p_pool is not None:
        A_pres, _, _ = load_release_table(base, p_pool)
        pres_miss_before, pres_tot_pairs = score_on_present_v5(base, p_pool, A0, ws, gv5, S)

    seeds = list_seed_seeds_36_first(seed_dir, pool, p_pool if pol_mode == "full" else None, include_smaller=include_smaller)
    print(f"[{pool}] {Md0}x{Mh0} ({Md0*Mh0*K}B) -> testing {len(seeds)} Mh=24 seeds {[s[0] for s in seeds]}", flush=True)

    for s_lbl, _, A_seed in seeds:
        Md, Mh, _ = A_seed.shape
        if (out_dir / f"standalone_b1_{pool}.npz").exists():
            with np.load(out_dir / f"standalone_b1_{pool}.npz") as z_ex:
                if int(z_ex["Md"]) <= Md:
                    continue

        if A_pres is not None:
            anc = upsample_day_grid(A_pres, Md, Mh)
            if pol_mode == "no_midnight":
                anc[:, 0, :] = A_seed[:, 0, :]
                anc[:, 23, :] = A_seed[:, 23, :]
        else:
            anc = A_seed.copy()

        seed_cums = make_table_cums_fn(A_seed, ws, gd)
        work_g, n_rep, n_kept = rebridge_segments_fast(
            orig_traj, S, meta, ws, gd, trusted, dats[zones[0]], seed_cums, bcap_small=240, bcap_large=500
        )
        b_h, g_h, vm_h, _, bd_h, _ = eval_traj_metrics(work_g, S, meta, gd, {"v5": trusted}, dats, zones)
        if b_h or g_h or vm_h["v5"] != 0 or bd_h:
            work_g = list(orig_traj)
            n_rep, n_kept = 0, -1

        cur_A = A_seed.copy()
        b_r, b_w = work_g[0][2], work_g[0][1]

        for rb_it in range(9):
            P = FastRollProblem(Md, Mh, K, ws, gd, work_g, S)
            nb0 = len(P.bad_rolls(cur_A.reshape(-1, K)))
            if nb0 > 0:
                cur_A, bad_rem = local_halo_cpsat_pass(P, cur_A, anc, max_targets_per_stage=160)
            else:
                bad_rem = np.empty(0, dtype=np.int64)
            nbad = len(bad_rem)
            print(
                f"  [{pool} {Md}x{Mh} {s_lbl}] rb={rb_it} (rep={n_rep}/fb={n_kept}) bad: {nb0} -> {nbad} ({time.time()-t0:.1f}s)",
                flush=True,
            )

            if nbad == 0:
                l_r = work_g[-1][2]
                b_w = work_g[0][1]
                if full_verify_Aint(cur_A, ws, dur, gd, b_r, b_w, l_r, v5_rows, dats, zones, S):
                    g_chk = {r: (t, w) for t, w, r in generate_region_schedule_t0(cur_A.tolist(), ws, dur, gd, b_r, b_w)}
                    extra_ok = sum(1 for r_c, tw_c in extra_anchors.items() if g_chk.get(r_c) == tw_c)
                    if extra_ok == len(extra_anchors):
                        extra_m: dict[str, Any] = {"solver_source": s_lbl}
                        if A_pres is not None and pres_tot_pairs:
                            p_miss_after, _ = score_on_present_v5(base, p_pool, cur_A, ws, gv5, S)
                            extra_m.update({
                                "cross_era_present_pool": p_pool,
                                "cross_era_policy": pol_mode,
                                "present_v5_misses_before": pres_miss_before,
                                "present_v5_misses_after": p_miss_after,
                                "present_v5_total_pairs": pres_tot_pairs,
                            })
                            print(
                                f"[SOLVED {pool}!] {Md0}x{Mh0} ({Md0*Mh0*K}B) -> {Md}x{Mh} ({Md*Mh*K}B, max={int(cur_A.max())}) | "
                                f"present {p_pool} misses: {pres_miss_before} -> {p_miss_after}/{pres_tot_pairs} ({time.time()-t0:.1f}s)!",
                                flush=True,
                            )
                        else:
                            print(
                                f"[SOLVED {pool}!] {Md0}x{Mh0} ({Md0*Mh0*K}B) -> {Md}x{Mh} ({Md*Mh*K}B, max={int(cur_A.max())}) | "
                                f"EXTRA={extra_ok}/{len(extra_anchors)} ({time.time()-t0:.1f}s)!",
                                flush=True,
                            )
                        save_verified_uint8(out_dir, pool, cur_A, ws, sol0, b_r, b_w, l_r, extra_m)
                        if not include_smaller:
                            return
                        break

            if nbad > 140:
                break

            # Segment-isolated tabu re-bridging ONLY on segments with remaining bad rolls!
            nxt_g, ch_segs = rebridge_bad_segments_tabu(
                work_g, bad_rem, cur_A, S, meta, ws, gd, trusted, dats[zones[0]]
            )
            b_h, g_h, vm_h, _, bd_h, _ = eval_traj_metrics(nxt_g, S, meta, gd, {"v5": trusted}, dats, zones)
            if ch_segs == 0 or b_h or g_h or vm_h["v5"] != 0 or bd_h:
                break
            work_g = nxt_g

    if not (out_dir / f"standalone_b1_{pool}.npz").exists():
        print(f"[OPEN {pool}] stayed at {Md0}x{Mh0} after {time.time()-t0:.1f}s", flush=True)


if __name__ == "__main__":
    base_p = Path(sys.argv[1])
    seed_p = base_p / "witnesses/seeds"
    out_p = base_p / "witnesses/staged"
    shrink_flag = "--shrink" in sys.argv[3:]
    for p_id in sys.argv[2].split(","):
        close_pool_turbo(base_p, seed_p, out_p, p_id.strip(), include_smaller=shrink_flag)
