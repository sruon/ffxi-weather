"""
Computes per-pool roll coverage, knot coverage, schedule uniqueness, and valid uint8 byte slack.
"""
from __future__ import annotations

import csv
from datetime import datetime, timezone
import hashlib
import json
import os
import math
import re
from pathlib import Path
from typing import Any
import numpy as np

HERE = Path(__file__).resolve().parent
R6 = HERE
R5 = HERE
WORK_ROOT = Path(os.environ["FFXI_WEATHER_WORK_ROOT"]) if "FFXI_WEATHER_WORK_ROOT" in os.environ else HERE.parents[1]

import sys
for _p in (str(HERE), str(R6), str(R5)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from b1_engine import generate_region_schedule_t0, load_weather_pools_fast, parse_pool_entry  # noqa: E402
from cpsat_packer import COMPLETE19  # noqa: E402


def _compute_recorded_byte_slack(
    A_u8: np.ndarray,
    ws: list[int],
    gd: dict[str, list[int]],
    obs: dict[int, tuple[int, int]],
    boot_r: int,
    S: np.ndarray,
) -> tuple[int, float, float]:
    """
    Computes exact coordinate-wise valid byte intervals `[lo, hi] subseteq [0..255]` for every byte in `A_u8`
    against all recorded rolls `r > boot_r` whose predecessor `r - 1` is also recorded (or pool is ungated!).
    Returns `(untouched_knots, median_byte_slack, log10_coord_box)`.
    """
    Md, Mh, K = A_u8.shape
    n_knots = Md * Mh
    if Md == 1 and Mh == 1:
        # Constant equal-weight 1x1 pool: 0 free parameters once normalized
        return 0, 0.0, 0.0

    hd, hm = 360 // Md, 1440 // Mh
    has_gates = bool(gd)
    allow_mask = {
        pw: np.array([str(w) not in gd or pw in gd[str(w)] for w in ws], dtype=bool)
        for pw in ws
    }
    all_open = np.ones(K, dtype=bool)
    w2k = {w: i for i, w in enumerate(ws)}

    # Collect all directly constrained recorded decision rolls!
    # Notice: when a pool has NO gates (`gd == {}`), EVERY recorded roll `r > boot_r` constrains the weight table
    # even when `r - 1` was not recorded!
    rec_nodes = []
    rec_cos = []
    rec_q = []
    rec_y = []
    rec_gm = []
    for r, (t, w) in sorted(obs.items()):
        if r <= boot_r or t <= 0 or t >= 3110400:
            continue
        if has_gates:
            if (r - 1) not in obs:
                continue
            gm = allow_mask[obs[r - 1][1]]
        else:
            gm = all_open
        d = 0 if Md == 1 else (t // 1440) % 360
        m = 0 if Mh == 1 else t % 1440
        d0, fd = (d // hd) % Md, d % hd
        d1 = (d0 + 1) % Md
        m0, fm = (m // hm) % Mh, m % hm
        m1 = (m0 + 1) % Mh
        wd0, wd1 = hd - fd, fd
        wm0, wm1 = hm - fm, fm
        ns = (d0 * Mh + m0, d0 * Mh + m1, d1 * Mh + m0, d1 * Mh + m1)
        cs = (wd0 * wm0, wd0 * wm1, wd1 * wm0, wd1 * wm1)
        rec_nodes.append(ns)
        rec_cos.append(cs)
        rec_q.append(int(S[3 * r]) % 100000)
        rec_y.append(w2k[w])
        rec_gm.append(gm)

    if not rec_nodes:
        return n_knots, 255.0, round(n_knots * K * math.log10(256.0), 2)

    nodes = np.array(rec_nodes, dtype=np.int32)   # (N, 4)
    cos = np.array(rec_cos, dtype=np.int64)       # (N, 4)
    qs = np.array(rec_q, dtype=np.int64)          # (N,)
    ys = np.array(rec_y, dtype=np.int32)          # (N,)
    gms = np.array(rec_gm, dtype=bool)            # (N, K)

    ar = A_u8.astype(np.int64).reshape(n_knots, K)
    base_raw = (
        ar[nodes[:, 0]] * cos[:, 0:1]
        + ar[nodes[:, 1]] * cos[:, 1:2]
        + ar[nodes[:, 2]] * cos[:, 2:3]
        + ar[nodes[:, 3]] * cos[:, 3:4]
    )  # (N, K)

    # Map each knot -> (row_indices, effective_coeff_on_that_knot)
    knot_rows: list[list[tuple[int, int]]] = [[] for _ in range(n_knots)]
    for i in range(len(rec_nodes)):
        acc_c: dict[int, int] = {}
        for nd, c in zip(rec_nodes[i], rec_cos[i]):
            if c > 0:
                acc_c[nd] = acc_c.get(nd, 0) + c
        for nd, c in acc_c.items():
            knot_rows[nd].append((i, c))

    untouched = sum(1 for lst in knot_rows if not lst)
    vals_256 = np.arange(256, dtype=np.int64)[:, None, None]  # (256, 1, 1)
    slacks = []
    log10_box = 0.0

    for nd in range(n_knots):
        lst = knot_rows[nd]
        if not lst:
            for _ in range(K):
                slacks.append(255)
                log10_box += math.log10(256.0)
            continue
        r_idx = np.array([x[0] for x in lst], dtype=np.int32)
        c_m = np.array([x[1] for x in lst], dtype=np.int64)[None, :]  # (1, M)
        sub_raw0 = base_raw[r_idx]               # (M, K)
        tot_raw0 = sub_raw0.sum(axis=1)[None, :] # (1, M)
        sub_gm = gms[r_idx]                      # (M, K)
        sub_q = qs[r_idx][None, :]               # (1, M)
        sub_y = ys[r_idx]                        # (M,)
        M = len(r_idx)
        v_col = np.arange(256, dtype=np.int64)[:, None]  # (256, 1)

        for k_j in range(K):
            tot_raw = tot_raw0 + (v_col - int(ar[nd, k_j])) * c_m  # (256, M)
            t10 = 10 * tot_raw
            no_tie = np.ones((256, M), dtype=bool)
            below_y = np.zeros((256, M), dtype=np.int64)
            upto_y = np.zeros((256, M), dtype=np.int64)
            tot_wc = np.zeros((256, M), dtype=np.int64)
            for i in range(K):
                ri = (sub_raw0[:, i][None, :] + (v_col - int(ar[nd, k_j])) * c_m) if i == k_j else sub_raw0[:, i][None, :]
                r256 = 256 * ri
                no_tie &= (r256 != t10) | (tot_raw == 0)
                wi = np.where(sub_gm[None, :, i] & (r256 >= t10), ri, 0)
                tot_wc += wi
                m_lt = (i < sub_y)[None, :]
                m_le = (i <= sub_y)[None, :]
                below_y += np.where(m_lt, wi, 0)
                upto_y += np.where(m_le, wi, 0)
            lhs = sub_q * tot_wc
            valid_v = np.all((tot_wc > 0) & no_tie & (100000 * below_y <= lhs) & (lhs < 100000 * upto_y), axis=1)
            v_indices = np.flatnonzero(valid_v)
            cnt = int(len(v_indices)) if len(v_indices) > 0 else 1
            width = int(v_indices[-1] - v_indices[0]) if len(v_indices) > 0 else 0
            slacks.append(width)
            log10_box += math.log10(cnt)

    med_slack = float(np.median(slacks)) if slacks else 0.0
    return untouched, round(med_slack, 1), round(log10_box, 1)


def compute_all_pool_convergence(work_root: Path, rolls_dir: Path) -> dict[str, Any]:
    yp = work_root / "models/weather_pools.yaml"
    root_doc = load_weather_pools_fast(yp)
    g_map = {str(k): int(v) for k, v in root_doc["weather_ids"].items()}
    S = np.load(work_root / "stream/mt19937_4357.npy", mmap_mode="r")
    agree_map: dict[str, dict[str, Any]] = {}

    prev_json_p = work_root / "models/convergence_status.json"
    prev_by_pool: dict[str, dict[str, Any]] = {}
    if prev_json_p.exists():
        try:
            prev_doc = json.loads(prev_json_p.read_text(encoding="utf-8"))
            prev_by_pool = {p["pool_id"]: p for p in prev_doc.get("pools", [])}
        except Exception:
            prev_by_pool = {}
    has_prev_hashes = any("weights_sha256" in p for p in prev_by_pool.values())
    boot_streaks = {} if has_prev_hashes else _bootstrap_streaks_from_log(work_root)

    ignored_irrelevant = {"1061", "1011", "1016"}
    pools_out: list[dict[str, Any]] = []
    unique_sched_count = 0

    for pool_id, p_doc in root_doc["pools"].items():
        lp, A_list, ws, dur, gd_y, br, bw, lr, zy = parse_pool_entry(pool_id, p_doc, g_map)
        A_u8 = np.array(A_list, dtype=np.uint8)
        Md, Mh, K = A_u8.shape

        rf = rolls_dir / f"{lp}.txt"
        if not rf.exists():
            rf = work_root / f"rolls/boat/{lp}.txt"
        obs = {
            int(s[3]): (int(s[0]), int(s[2]))
            for l in rf.read_text(encoding="utf-8").splitlines()
            if (s := l.split()) and int(s[0]) < 3110400
        } if rf.exists() else {}

        eff_end = (br + 76273 - 1) if lp == "1061" else lr
        tot_rolls = eff_end - br + 1
        rec_rolls = sum(1 for r in obs if br <= r <= eff_end)
        unpinned = max(0, tot_rolls - rec_rolls)
        cov_pct = round(100.0 * rec_rolls / max(1, tot_rolls), 2)

        is_const_1x1 = (Md == 1 and Mh == 1)
        is_complete = (lp in COMPLETE19) or (unpinned == 0) or is_const_1x1

        ag = agree_map.get(lp)
        if is_complete:
            disp_rolls = 0
            disp_mins = 0
            agreed_pct = 100.0
            sched_status = "UNIQUE_1_SCHEDULE"
            unique_sched_count += 1
        elif ag is not None:
            disp_rolls = ag["disputed_rolls"]
            disp_mins = ag["disputed_minutes"]
            agreed_pct = ag["minutes_agreed_pct"]
            if disp_mins == 0 and unpinned <= 35:
                sched_status = "CONVERGED_0_DISPUTED"
            else:
                sched_status = "NARROWING"
        else:
            disp_rolls = None
            disp_mins = None
            agreed_pct = None
            sched_status = "NARROWING"

        w_hash = hashlib.sha256(A_u8.tobytes()).hexdigest()[:16]
        prev_p = prev_by_pool.get(pool_id)
        if prev_p is not None and "weights_sha256" in prev_p:
            if prev_p["weights_sha256"] == w_hash:
                delta_r = max(0, rec_rolls - int(prev_p.get("recorded_rolls", rec_rolls)))
                streak_rolls = int(prev_p.get("oos_zero_miss_streak_rolls", 0)) + delta_r
                streak_pulls = int(prev_p.get("oos_zero_miss_streak_pulls", 0)) + (1 if delta_r > 0 else 0)
            else:
                streak_rolls = 0
                streak_pulls = 0
        else:
            streak_rolls, streak_pulls = boot_streaks.get(lp, (0, 0))

        if lp in ignored_irrelevant:
            prac_status = "IGNORED_IRRELEVANT"
            is_prac_pinned = False
        elif sched_status == "UNIQUE_1_SCHEDULE":
            prac_status = "LOCKED_UNIQUE"
            is_prac_pinned = True
        elif cov_pct >= 99.0 and (disp_rolls is None or disp_rolls <= 4):
            prac_status = "VIRTUALLY_COMPLETE_99PCT"
            is_prac_pinned = True
        elif streak_pulls >= 3 and streak_rolls >= 35:
            prac_status = "PRACTICALLY_PINNED_STREAK"
            is_prac_pinned = True
        else:
            prac_status = "ACTIVE_REFINING"
            is_prac_pinned = False

        untouched, med_slack, log10_box = _compute_recorded_byte_slack(A_u8, ws, gd_y, obs, br, S)
        pools_out.append({
            "pool_id": pool_id,
            "legacy_pool": lp,
            "zones": zy,
            "shape": f"{Md}x{Mh}",
            "weights_sha256": w_hash,
            "total_rolls": tot_rolls,
            "recorded_rolls": rec_rolls,
            "unpinned_rolls": unpinned,
            "roll_coverage_pct": cov_pct,
            "schedule_status": sched_status,
            "practical_status": prac_status,
            "practically_pinned": is_prac_pinned,
            "oos_zero_miss_streak_rolls": streak_rolls,
            "oos_zero_miss_streak_pulls": streak_pulls,
            "disputed_rolls_across_fits": disp_rolls,
            "disputed_minutes_across_fits": disp_mins,
            "schedule_agreed_pct": agreed_pct,
            "total_knots": Md * Mh,
            "untouched_knots": untouched,
            "median_byte_slack_0_255": med_slack,
            "log10_valid_byte_box": log10_box,
        })

    rel_pools = [p for p in pools_out if p["legacy_pool"] not in ignored_irrelevant]
    prac_pinned_rel = [p for p in rel_pools if p["practically_pinned"]]
    streak_pinned = [p for p in rel_pools if p["practical_status"] == "PRACTICALLY_PINNED_STREAK"]
    vc99_pinned = [p for p in rel_pools if p["practical_status"] == "VIRTUALLY_COMPLETE_99PCT"]

    return {
        "rolls_source": rolls_dir.relative_to(work_root).as_posix(),
        "total_dynamic_pools": len(pools_out),
        "relevant_target_pools": len(rel_pools),
        "practically_pinned_relevant_pools": len(prac_pinned_rel),
        "practically_pinned_breakdown": {
            "locked_unique": unique_sched_count,
            "virtually_complete_99pct": len(vc99_pinned),
            "active_zero_miss_streak_3pulls_35rolls": len(streak_pinned),
            "active_refining_remaining": len(rel_pools) - len(prac_pinned_rel),
        },
        "unique_1_schedule_pools": unique_sched_count,
        "converged_0_disputed_pools": sum(1 for p in pools_out if p["schedule_status"] in ("UNIQUE_1_SCHEDULE", "CONVERGED_0_DISPUTED")),
        "total_unpinned_rolls_remaining": sum(p["unpinned_rolls"] for p in pools_out if p["legacy_pool"] != "1061"),
        "pools": pools_out,
    }
