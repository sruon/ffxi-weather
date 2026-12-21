"""
Grid reducer compacting solved tables onto minimal whole-hour (Mh <= 24) uint8 grids.
"""
import os
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[_v] = "1"

import json, sys, time
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
R5 = HERE
sys.path.insert(0, str(R5))
sys.path.insert(0, str(HERE))

from cpsat_packer import FastRollProblem, cpsat_repair, full_verify_Aint
from complete_2d_solver import load_dats
from regional_b1_solver import eval_traj_metrics
from anchored_b1_solver import load_v5_with_sources, verify_and_save_b1
from gap_bridge_solver import EXTRA_PG
from gap_polisher import find_err_indices_in_grows, fit_b1_on_grows
from outlier_refiner import surgical_barrier_rebridge
from b1_engine import EXTRA_DUR, generate_region_schedule_t0


def box255_projected_polish(P: FastRollProblem, A_init_float: np.ndarray, steps: int = 350, lr: float = 2.5) -> np.ndarray:
    """Fast vectorized `[0, 255]` box-constrained hinge-margin gradient polish on active bad/near-margin rolls!"""
    W = np.clip(A_init_float.copy().reshape(-1, P.K), 0.0, 255.0)
    mx = max(1e-9, float(W.max()))
    W = W * (240.0 / mx)
    N = len(P.q)
    idx = np.arange(N)
    z = P.labels
    best_W = np.rint(W).astype(np.int64)
    best_nb = len(P.bad_rolls(best_W))
    if best_nb == 0:
        return best_W.reshape(P.Md, P.Mh, P.K)

    for st in range(steps):
        raw = (
            W[P.node[:, 0]] * P.co[:, 0:1]
            + W[P.node[:, 1]] * P.co[:, 1:2]
            + W[P.node[:, 2]] * P.co[:, 2:3]
            + W[P.node[:, 3]] * P.co[:, 3:4]
        )
        tot = np.maximum(1e-6, raw.sum(axis=1, keepdims=True))
        keep = (256.0 * raw >= 10.0 * tot) & P.gate
        eff = np.where(keep, raw, 0.0)
        act = np.maximum(1e-6, eff.sum(axis=1))
        cum = np.cumsum(eff, axis=1)
        hi = 100000.0 * cum[idx, z]
        lo = np.where(z == 0, 0.0, 100000.0 * cum[idx, np.maximum(0, z - 1)])
        qt = P.q * act

        # Margin violations (with small safety margin 0.0015 * act * 100000)
        pad = 120.0 * act
        viol_lo = (qt < lo + pad)
        viol_hi = (qt >= hi - pad)
        viol_cut = (256.0 * raw[idx, z] < 10.15 * tot[:, 0])
        bad_mask = viol_lo | viol_hi | viol_cut
        if not np.any(bad_mask):
            W_i = np.clip(np.rint(W), 0, 255).astype(np.int64)
            nb = len(P.bad_rolls(W_i))
            if nb < best_nb:
                best_nb, best_W = nb, W_i
            if best_nb == 0:
                break

        g_raw = np.zeros_like(raw)
        # If qt < lo + pad: need cum[z-1] smaller (decrease k < z) and act larger (increase k >= z, esp z)!
        b_lo = np.flatnonzero(viol_lo)
        if len(b_lo):
            for k in range(P.K):
                mask_k = (k < z[b_lo]) & keep[b_lo, k]
                g_raw[b_lo[mask_k], k] -= (100000.0 - P.q[b_lo[mask_k]]) / act[b_lo[mask_k]]
                mask_ge = (k >= z[b_lo]) & keep[b_lo, k]
                g_raw[b_lo[mask_ge], k] += P.q[b_lo[mask_ge]] / act[b_lo[mask_ge]]
            g_raw[b_lo, z[b_lo]] += 1.5

        # If qt >= hi - pad: need cum[z] larger (increase k <= z, esp z) and k > z smaller!
        b_hi = np.flatnonzero(viol_hi)
        if len(b_hi):
            for k in range(P.K):
                mask_le = (k <= z[b_hi]) & keep[b_hi, k]
                g_raw[b_hi[mask_le], k] += (100000.0 - P.q[b_hi[mask_le]]) / act[b_hi[mask_le]]
                mask_gt = (k > z[b_hi]) & keep[b_hi, k]
                g_raw[b_hi[mask_gt], k] -= P.q[b_hi[mask_gt]] / act[b_hi[mask_gt]]
            g_raw[b_hi, z[b_hi]] += 1.5

        b_cut = np.flatnonzero(viol_cut)
        if len(b_cut):
            g_raw[b_cut, z[b_cut]] += 3.0

        # Scatter back to W corners
        grad_W = np.zeros_like(W)
        for c in range(4):
            np.add.at(grad_W, P.node[:, c], g_raw * (P.co[:, c:c+1] / float(P.co[0].sum())))

        gnorm = np.maximum(1e-6, np.max(np.abs(grad_W)))
        step = lr * (0.985 ** (st // 5))
        W = np.clip(W + (step / gnorm) * grad_W, 0.0, 255.0)
        if st % 15 == 0:
            W_i = np.clip(np.rint(W), 0, 255).astype(np.int64)
            nb = len(P.bad_rolls(W_i))
            if nb < best_nb:
                best_nb, best_W = nb, W_i
                if best_nb == 0:
                    break
    return best_W.reshape(P.Md, P.Mh, P.K)


def process_pool(base: Path, pool: str, mode: str):
    t0 = time.time()
    out_dir = base / "witnesses/shrunk_out"
    out_dir.mkdir(parents=True, exist_ok=True)
    S = np.load(base / "stream/mt19937_4357.npy", mmap_mode="r")
    gv5 = json.loads((base / "meta/gates.json").read_bytes()) | {"1022": {"8": [0, 1, 2, 8], "12": [2]}}
    pg = json.loads((base / "meta/pool_groups.json").read_bytes()) | EXTRA_PG
    dats = load_dats(base)
    extra_raw = json.loads((base / "meta/extra_checks.json").read_bytes())
    extra_anchors = {int(rk): (int(tw[0]), int(tw[1])) for rk, tw in extra_raw.get(pool, {}).items()}

    jf = base / f"witnesses/dynamic/standalone_b1_{pool}.json"
    sol = json.loads(jf.read_bytes())
    with np.load(jf.with_suffix(".npz")) as z:
        A0 = z["A_int"].astype(np.int64)
        ws = [int(x) for x in z["weathers"].tolist()]
    Md0, Mh0, K = A0.shape
    w2k = {w: i for i, w in enumerate(ws)}
    gd = {k: list(v) for k, v in gv5.get(pool, {}).items()}

    jm = base / f"meta/pools/{pool}.json"
    if jm.exists():
        meta = json.loads(jm.read_bytes())
        if pool == "1048": meta["dur"]["19"] = [780, 60]
        dur = {int(k): (int(v[0]), int(v[1])) for k, v in meta["dur"].items()}
    else:
        dur = EXTRA_DUR[pool]
        meta = {"weathers": ws, "dur": {str(k): list(v) for k, v in dur.items()}, "start": int(sol["boot_roll"]), "last": int(sol["last_r"]), "end_cands": [int(sol["last_r"]), int(sol["last_r"])]}

    v5_full = load_v5_with_sources(base / f"rolls/current/{pool}.txt")
    multi_rows = [(t, w, r, src) for t, q, w, r, src, ism in v5_full if ism]
    v5_rows = [(t, w, r) for t, _, w, r, _, _ in v5_full if t < 3110400]
    trusted = {r: (t, w) for t, _, w, r, _, _ in v5_full}
    for r_c, tw_c in extra_anchors.items():
        trusted[r_c] = tw_c
    zones = [z for z in pg[pool] if z in dats]
    boot_r, boot_w, last_r = int(sol["boot_roll"]), int(sol["boot_weather"]), int(sol["last_r"])

    cur_traj = generate_region_schedule_t0(A0.tolist(), ws, dur, gd, boot_r, boot_w)
    meta_c = dict(meta); meta_c["last"] = last_r; meta_c["end_cands"] = [last_r, last_r]

    # Mode 1: try collapsing Mh=48 -> Mh=24 whole hours!
    if "mh24" in mode and Mh0 == 48:
        for Md_try in sorted({Md0, 24, 36}):
            work_g = list(cur_traj)
            for em in range(7):
                A_kg, err_b, Bd_i, Bh_i = fit_b1_on_grows(work_g, Md_try, 24, ws, w2k, gd, S)
                errs = find_err_indices_in_grows(work_g, A_kg, Md_try, 24, K, ws, w2k, gd, S)
                b1, g1, vm1, _, bd1, _ = eval_traj_metrics(work_g, S, meta_c, gd, {"v5": trusted}, dats, zones)
                if len(errs) == 0 and not b1 and not g1 and vm1["v5"] == 0 and not bd1:
                    s_new = verify_and_save_b1(pool, "standalone_b1", out_dir, Md_try, 24, K, Bd_i, Bh_i, A_kg, S, meta_c, ws, gd, work_g[0], work_g[-1][2], multi_rows, v5_full, [], dats, zones)
                    if s_new is not None and s_new["filtered_outlier_count"] == 0:
                        with np.load(out_dir / f"standalone_b1_{pool}.npz") as zn:
                            A0 = zn["A_int"].astype(np.int64)
                        Md0, Mh0 = Md_try, 24
                        sol = s_new
                        cur_traj = list(work_g)
                        last_r = cur_traj[-1][2]
                        print(f"[MH24-COLLAPSED {pool}!] -> {Md0}x24 ({Md0*24*K}p, {time.time()-t0:.1f}s)!", flush=True)
                        break
                if em >= 3 and len(errs) > 65:
                    break
                nxt_g = surgical_barrier_rebridge(work_g, errs[:45], A_kg, Md_try, 24, S, meta_c, ws, w2k, gd, trusted, dats, zones, pad_d=3 if em < 4 else 7)
                if nxt_g == work_g:
                    break
                work_g = nxt_g
            if Mh0 == 24:
                break

    # Mode 2: Box-255 projected margin polish + deep CP-SAT for uint8 (0..255)!
    if "uint8" in mode and int(A0.max()) > 255:
        P = FastRollProblem(Md0, Mh0, K, ws, gd, cur_traj, S)
        a_box = box255_projected_polish(P, A0.astype(np.float64), steps=400, lr=3.0)
        nb0 = len(P.bad_rolls(a_box))
        print(f"  [BOX255 {pool} {Md0}x{Mh0}] orig_max={int(A0.max())} -> box255 init bad_rolls={nb0} ({time.time()-t0:.1f}s)", flush=True)
        cur = a_box.copy()
        solved_u8 = None
        if nb0 == 0 and full_verify_Aint(cur, ws, dur, gd, boot_r, boot_w, last_r, v5_rows, dats, zones, S):
            solved_u8 = cur
        else:
            for rad in (8, 24, 64, 128, 255):
                cand, nbad = cpsat_repair(P, cur, 255, rad, rounds=28, sec_per_step=3.0)
                if nbad < len(P.bad_rolls(cur)):
                    cur = cand
                if nbad == 0 and full_verify_Aint(cand, ws, dur, gd, boot_r, boot_w, last_r, v5_rows, dats, zones, S):
                    solved_u8 = cand
                    break
        if solved_u8 is not None:
            mx_u8 = int(solved_u8.max())
            np.savez_compressed(out_dir / f"standalone_b1_{pool}.npz", A_int=solved_u8, Md=Md0, Mh=Mh0, kind="B1", weathers=np.array(ws, dtype=np.int32))
            sol_u = dict(sol)
            sol_u.update({"Md": Md0, "Mh": Mh0, "params": Md0 * Mh0 * K, "scale": mx_u8, "max_val": mx_u8, "bit_width": mx_u8.bit_length()})
            (out_dir / f"standalone_b1_{pool}.json").write_text(json.dumps(sol_u, indent=2))
            print(f"[UINT8-SOLVED {pool}!] {Md0}x{Mh0} -> max={mx_u8} (8-bit UINT8!, {time.time()-t0:.1f}s)!", flush=True)
        else:
            print(f"[UINT8-OPEN {pool}] {Md0}x{Mh0} rem_bad={len(P.bad_rolls(cur))} ({time.time()-t0:.1f}s)", flush=True)


if __name__ == "__main__":
    base = Path(sys.argv[1])
    mode = sys.argv[2]
    for p in sys.argv[3].split(","):
        process_pool(base, p, mode)
