"""
Vectorized schedule/forecast verifier and OR-Tools CP-SAT uint8 (0..255) byte packer.
"""
import os
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[_v] = "1"

import json, sys, time
from pathlib import Path
import numpy as np
from ortools.sat.python import cp_model

HERE = Path(__file__).resolve().parent
R5 = HERE
sys.path.insert(0, str(R5))

from complete_2d_solver import load_dats
from gap_bridge_solver import EXTRA_PG
from b1_engine import EXTRA_DUR, generate_region_schedule_t0

COMPLETE19 = ["1000","1001","1004","1005","1006","1031","1032","1033","1035","1036","1037","1038","1039","1040","1041","1042","1043","1044","1045"]
GRP = [1,1,2,2,4,4,6,6,8,8,10,10,12,12,14,14,16,16,18,18]


def full_verify_Aint(A_int, ws, dur, gd, boot_r, boot_w, last_r_exp, v5_rows, dats, zones, S):
    if A_int.min() < 0:
        return False
    Md, Mh, K = A_int.shape
    A_py = A_int.tolist()
    hd, hm = 360 // Md, 1440 // Mh
    cache = {}
    t, r, pw = 0, boot_r, boot_w
    mins = [[0] * 20 for _ in range(2160)]
    gen_map = {}
    while t < 3110400:
        q, dd = int(S[3 * r]) % 100000, int(S[3 * r + 1])
        if t == 0 and r == boot_r:
            w = boot_w
        else:
            key = (0 if Md == 1 else (t // 1440) % 360, 0 if Mh == 1 else t % 1440)
            wc_b = cache.get(key)
            if wc_b is None:
                d0, fd = (key[0] // hd) % Md, key[0] % hd
                d1 = (d0 + 1) % Md
                m0, fm = (key[1] // hm) % Mh, key[1] % hm
                m1 = (m0 + 1) % Mh
                wd0, wd1, wm0, wm1 = hd - fd, fd, hm - fm, fm
                raw = [
                    wd0 * (wm0 * A_py[d0][m0][k] + wm1 * A_py[d0][m1][k])
                    + wd1 * (wm0 * A_py[d1][m0][k] + wm1 * A_py[d1][m1][k])
                    for k in range(K)
                ]
                tot = sum(raw)
                if tot <= 0 or any(256 * v == 10 * tot for v in raw):
                    return False
                wc_b = [0 if 256 * v < 10 * tot else v for v in raw]
                cache[key] = wc_b
            wc = [wc_b[k] if (str(ws[k]) not in gd or pw in gd[str(ws[k])]) else 0 for k in range(K)]
            tot_w = sum(wc)
            if tot_w <= 0:
                return False
            cum, w = 0, ws[-1]
            for k in range(K):
                cum += wc[k]
                if q * tot_w < 100000 * cum:
                    w = ws[k]; break
            else:
                return False
        gen_map[r] = (t, w)
        lo, spn = dur[w]
        e = min(3110400, t + lo + (dd % spn))
        for dy in range(t // 1440, (e - 1) // 1440 + 1):
            mins[dy][w] += min(e, (dy + 1) * 1440) - max(t, dy * 1440)
        t += lo + (dd % spn); r += 1; pw = w
    if r - 1 != last_r_exp:
        return False
    for tv, wv, rv in v5_rows:
        if gen_map.get(rv) != (tv, wv):
            return False
    pred = [
        [
            rk[0][1],
            rk[1][1] if -rk[1][0] >= 300 else -1,
            rr[0][1] if (rr := sorted((-mins[dy][u], u) for u in range(5, 20, 2) if mins[dy][u] >= 60)) else -1,
        ]
        for dy in range(2160)
        for rk in [sorted((-((sum(mins[dy][u] for u in range(20) if GRP[u] == g) * (5 if g >= 4 else 4)) // 4), g) for g in range(20))]
    ]
    return all(pred == dats[z] for z in zones)


class FastRollProblem:
    def __init__(self, Md, Mh, K, ws, gd, traj, S):
        self.Md, self.Mh, self.K = Md, Mh, K
        w2k = {w: i for i, w in enumerate(ws)}
        N = len(traj) - 1
        hd, hm = 360 // Md, 1440 // Mh
        self.node = np.zeros((N, 4), dtype=np.int32)
        self.co = np.zeros((N, 4), dtype=np.int64)
        self.q = np.zeros(N, dtype=np.int64)
        self.labels = np.zeros(N, dtype=np.int32)
        self.gate = np.zeros((N, K), dtype=bool)
        allowed = {pw: [str(u) not in gd or pw in gd[str(u)] for u in ws] for pw in ws}
        for i in range(N):
            pw = traj[i][1]
            t, w, r = traj[i + 1]
            d = 0 if Md == 1 else (t // 1440) % 360
            m = 0 if Mh == 1 else t % 1440
            d0, fd = (0, 0) if Md == 1 else ((d // hd) % Md, d % hd)
            d1 = (d0 + 1) % Md
            m0, fm = (0, 0) if Mh == 1 else ((m // hm) % Mh, m % hm)
            m1 = (m0 + 1) % Mh
            wd0, wd1 = (hd, 0) if Md == 1 else (hd - fd, fd)
            wm0, wm1 = (hm, 0) if Mh == 1 else (hm - fm, fm)
            self.node[i] = [d0 * Mh + m0, d0 * Mh + m1, d1 * Mh + m0, d1 * Mh + m1]
            self.co[i] = [wd0 * wm0, wd0 * wm1, wd1 * wm0, wd1 * wm1]
            self.q[i] = int(S[3 * r]) % 100000
            self.labels[i] = w2k[w]
            self.gate[i] = allowed[pw]

    def bad_rolls(self, A_flat_gk):
        A2 = A_flat_gk.reshape(-1, self.K)
        raw = (
            A2[self.node[:, 0]] * self.co[:, 0:1]
            + A2[self.node[:, 1]] * self.co[:, 1:2]
            + A2[self.node[:, 2]] * self.co[:, 2:3]
            + A2[self.node[:, 3]] * self.co[:, 3:4]
        )
        tot = raw.sum(axis=1, keepdims=True)
        has_tie = np.any(128 * raw == 5 * tot, axis=1) | (tot[:, 0] <= 0)
        eff = np.where((128 * raw >= 5 * tot) & self.gate, raw, 0)
        act = eff.sum(axis=1)
        cum = np.cumsum(eff, axis=1)
        idx = np.arange(len(self.q))
        z = self.labels
        hi = 100000 * cum[idx, z]
        lo = np.where(z == 0, 0, 100000 * cum[idx, np.maximum(0, z - 1)])
        qt = self.q * act
        wrong = (act <= 0) | (qt < lo) | (qt >= hi) | has_tie
        return np.flatnonzero(wrong)


def cpsat_repair(P: FastRollProblem, center_3d, cap: int, radius: int, rounds: int, sec_per_step: float):
    cur = center_3d.copy().reshape(-1, P.K)
    ctr = cur.copy()
    best = cur.copy()
    bad = P.bad_rolls(cur)
    nbest = len(bad)
    if nbest == 0:
        return best.reshape(P.Md, P.Mh, P.K), 0
    lo = np.maximum(0, ctr - radius)
    hi = np.minimum(cap, ctr + radius)
    model = cp_model.CpModel()
    nodes, devs, seen = {}, [], set()

    def get_var(n, j):
        key = (n, j)
        v = nodes.get(key)
        if v is None:
            l, h, b = int(lo[key]), int(hi[key]), int(ctr[key])
            v = model.new_int_var(l, h, "")
            nodes[key] = v
            d = model.new_int_var(0, max(b - l, h - b), "")
            model.add_abs_equality(d, v - b)
            devs.append(d)
        return v

    for _ in range(rounds):
        if nbest == 0 or len(bad) == 0:
            break
        # Add at most 200 newly violated rolls per step so model stays tiny & lightning-fast!
        for row in bad[:200]:
            i = int(row)
            if i in seen:
                continue
            seen.add(i)
            grp_raw = {}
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
                # Enforce STRICT zero 10/256 ties (`128 * v != 5 * total`) on ALL k (even gated k, since eval_dm checks raw before gate)!
                lower = 123 * amin[j] - 5 * (amax.sum() - amax[j])
                upper = 123 * amax[j] - 5 * (amin.sum() - amin[j])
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
        model.clear_hints()
        for (n, j), v in nodes.items():
            model.add_hint(v, int(cur[n, j]))
        model.minimize(sum(devs))
        solver = cp_model.CpSolver()
        solver.parameters.num_search_workers = 1
        solver.parameters.max_time_in_seconds = sec_per_step
        st = solver.solve(model)
        if st not in (cp_model.FEASIBLE, cp_model.OPTIMAL):
            break
        for key, v in nodes.items():
            cur[key] = solver.value(v)
        bad = P.bad_rolls(cur)
        if len(bad) < nbest:
            best = cur.copy()
            nbest = len(bad)
        if nbest == 0:
            break
    return best.reshape(P.Md, P.Mh, P.K), nbest


def load_best_source(base: Path, pool: str, gv5: dict):
    cands = []
    # 1) Newly shrunk/de-gated complete or incomplete witnesses in Solver
    for d_prio, d in enumerate(("witnesses/shrunk", "witnesses/shrunk_complete", "witnesses/complete", "witnesses/dynamic", "witnesses/complete_2d")):
        dp = base / d
        if dp.exists():
            for jf in dp.glob("*.json"):
                parts = jf.stem.split("_")
                if len(parts) >= 3 and parts[2] == pool:
                    sol = json.loads(jf.read_bytes())
                    nf = jf.with_suffix(".npz")
                    if sol.get("kind") == "B1" and nf.exists() and len(sol.get("filtered_outlier_rows", [])) == 0:
                        z = np.load(nf)
                        ug_cnt = len(sol.get("unrecorded_gates", []))
                        dir_prio = 0 if d == "witnesses/shrunk" else 1
                        cands.append(((dir_prio, ug_cnt, int(z["Md"]) * int(z["Mh"]), int(z["A_int"].max()), d_prio), z["A_int"].astype(np.int64), [int(x) for x in z["weathers"].tolist()], sol))
    # 2) CX coarse shared-corner seeds copied into solver/Solver/cx_coarse_seeds
    cx_dir = base / "witnesses/coarse_seeds"
    if cx_dir.exists() and cands:
        ws_ref, sol_ref = cands[0][2], cands[0][3]
        for nf in cx_dir.glob(f"witness_{pool}_*.npz"):
            A_cx = np.load(nf)["A"].astype(np.int64)
            Md_c, Mh_c, K_c = A_cx.shape
            if K_c == len(ws_ref):
                sol_c = dict(sol_ref)
                sol_c["Md"], sol_c["Mh"], sol_c["params"] = Md_c, Mh_c, Md_c * Mh_c * K_c
                sol_c["unrecorded_gates"] = []
                cands.append(((0, Md_c * Mh_c, int(A_cx.max())), A_cx, ws_ref, sol_c))
    cands.sort(key=lambda x: x[0])
    _, A0, ws, sol = cands[0]
    return A0, ws, sol


def pack_one_pool(base: Path, pool: str, out_dir: Path, S, gv5, pg, dats):
    t0 = time.time()
    A0, ws, sol = load_best_source(base, pool, gv5)
    Md, Mh, K = A0.shape
    orig_max = int(A0.max())
    gd = {k: list(v) for k, v in gv5.get(pool, {}).items()}
    for ug in sol.get("unrecorded_gates", []):
        sk = str(ug["weather"]); gd[sk] = sorted(set(gd.get(sk, ws)) - {int(ug["banned_after"])})
    jm = base / f"meta/pools/{pool}.json"
    dur = ({int(k): (int(v[0]), int(v[1])) for k, v in json.loads(jm.read_bytes())["dur"].items()} | ({19: (780, 60)} if pool == "1048" else {})) if jm.exists() else EXTRA_DUR[pool]
    v3_0 = sorted((int(s[3]), int(s[0]), int(s[2])) for l in (base / f"rolls/current/{pool}.txt").read_text().splitlines() if (s := l.split()))[0]
    boot_r = int(sol.get("boot_roll", json.loads(jm.read_bytes())["start"] if jm.exists() else 0))
    boot_w = int(sol.get("boot_weather", v3_0[2]))
    last_r = int(sol["last_r"])
    v5_rows = [(int(s[0]), int(s[2]), int(s[3])) for l in (base / f"rolls/current/{pool}.txt").read_text().splitlines() if (s := l.split()) and int(s[0]) < 3110400]
    zones = [zid for zid in pg.get(pool, []) if zid in dats]

    traj = generate_region_schedule_t0(A0.tolist(), ws, dur, gd, boot_r, boot_w)
    P = FastRollProblem(Md, Mh, K, ws, gd, traj, S)
    best_A = A0.copy()
    best_max = int(best_A.max())

    # If A0 itself had a cutoff tie (e.g. CX's 1031 max=230 had 1 tie), repair it at its own cap or 255!
    need_tie_fix = len(P.bad_rolls(best_A)) > 0

    def try_cap(cap: int) -> bool:
        nonlocal best_A, best_max, need_tie_fix
        if cap >= best_max and not need_tie_fix:
            return False
        af = A0.astype(np.float64)
        mx = max(1e-12, float(af.max()))
        seeds = []
        for s in (1.0, 0.96, 0.92, 0.85, 0.78, 0.70, 0.60, 0.50):
            b = np.rint(af * (s * cap / mx)).astype(np.int64)
            seeds.append((len(P.bad_rolls(b)), s, b))
        if orig_max <= cap:
            seeds.append((len(P.bad_rolls(A0)), 0.0, A0.copy()))
        seeds.sort(key=lambda x: x[0])
        for _, _, a_init in seeds[:2]:
            cur = a_init.copy()
            if len(P.bad_rolls(cur)) == 0 and full_verify_Aint(cur, ws, dur, gd, boot_r, boot_w, last_r, v5_rows, dats, zones, S):
                best_A, best_max, need_tie_fix = cur, int(cur.max()), False
                return True
            for rad in [max(1, cap // 64), max(3, cap // 16), max(10, cap // 4), cap]:
                cand, nbad = cpsat_repair(P, cur, cap, rad, rounds=18, sec_per_step=1.5)
                if nbad < len(P.bad_rolls(cur)):
                    cur = cand
                if nbad == 0 and full_verify_Aint(cand, ws, dur, gd, boot_r, boot_w, last_r, v5_rows, dats, zones, S):
                    best_A, best_max, need_tie_fix = cand, int(cand.max()), False
                    return True
        return False

    # Test 1-byte `uint8` (`255`) FIRST! If `uint8` succeeds, test `7-bit` (`127`) and `6-bit` (`63`)!
    if try_cap(255):
        if try_cap(127):
            try_cap(63)
    else:
        for higher_cap in (511, 1023, 2047, 4095, 8191, 16383, 32767, 65535):
            if higher_cap >= best_max and not need_tie_fix:
                break
            if try_cap(higher_cap):
                break

    assert full_verify_Aint(best_A, ws, dur, gd, boot_r, boot_w, last_r, v5_rows, dats, zones, S), f"Final verify failed on {pool}"
    out_dir.mkdir(parents=True, exist_ok=True)
    is_comp = pool in COMPLETE19
    tag = "unified_b1" if is_comp else "standalone_b1"
    np.savez_compressed(out_dir / f"{tag}_{pool}.npz", A_int=best_A, Md=Md, Mh=Mh, kind="B1", weathers=np.array(ws, dtype=np.int32))
    sol_out = dict(sol)
    sol_out.update({"Md": Md, "Mh": Mh, "params": Md * Mh * K, "scale": best_max, "max_val": best_max, "bit_width": best_max.bit_length()})
    (out_dir / f"{tag}_{pool}.json").write_text(json.dumps(sol_out, indent=2))
    print(f"[CPSAT-PACK {pool:4s}] {Md:2d}x{Mh:<3d} ({Md*Mh*K:5d}p, ug={len(sol.get('unrecorded_gates',[]))}) | {orig_max} -> {best_max} ({best_max.bit_length()}b, {'UINT8!' if best_max<=255 else 'uint16' if best_max<=65535 else '>16b'}) [{time.time()-t0:.1f}s]", flush=True)
    return {"pool": pool, "grid": f"{Md}x{Mh}", "params": Md * Mh * K, "orig_max": orig_max, "packed_max": best_max, "bits": best_max.bit_length(), "uint8": best_max <= 255}


if __name__ == "__main__":
    base = Path(sys.argv[1])
    mode = sys.argv[2]
    out_d = base / "witnesses/bitpacked"
    S_sh = np.load(base / "stream/mt19937_4357.npy", mmap_mode="r")
    gv5_sh = json.loads((base / "meta/gates.json").read_bytes()) | {"1022": {"8": [0, 1, 2, 8], "12": [2]}}
    pg_sh = json.loads((base / "meta/pool_groups.json").read_bytes()) | EXTRA_PG
    dats_sh = load_dats(base)
    if mode == "complete":
        pools = COMPLETE19
    elif mode == "incomplete":
        pools = sorted(jf.stem.split("_")[2] for jf in (base / "witnesses/dynamic").glob("standalone_b1_*.json") if jf.stem.split("_")[2] not in COMPLETE19)
    else:
        pools = mode.split(",")
    res = [pack_one_pool(base, p, out_d, S_sh, gv5_sh, pg_sh, dats_sh) for p in pools]
    (out_d / f"summary_{mode}.json").write_text(json.dumps(res, indent=2))
