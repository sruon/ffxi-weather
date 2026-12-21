"""
Validates staged uint8 witnesses against all rolls and 2,160-day .DAT forecasts and promotes them.
"""
from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
R6 = HERE
R5 = HERE
ROOT = Path(os.environ["FFXI_WEATHER_WORK_ROOT"]) if "FFXI_WEATHER_WORK_ROOT" in os.environ else HERE.parents[1]
sys.path[:0] = [str(HERE), str(R6), str(R5)]

from cpsat_packer import COMPLETE19, full_verify_Aint
from complete_2d_solver import load_dats
from anchored_b1_solver import load_v5_with_sources
from gap_bridge_solver import EXTRA_PG
from b1_engine import EXTRA_DUR, generate_region_schedule_t0


def load_dur(base: Path, pool: str) -> dict[int, tuple[int, int]]:
    jm = base / f"meta/pools/{pool}.json"
    if jm.exists():
        d = {int(k): (int(v[0]), int(v[1])) for k, v in json.loads(jm.read_bytes())["dur"].items()}
        if pool == "1048":
            d[19] = (780, 60)
        return d
    return EXTRA_DUR[pool]


def main() -> None:
    mh24_dir = HERE / "staged"
    inc_dir = R5 / "incomplete_b1"

    S = np.load(ROOT / "stream/mt19937_4357.npy", mmap_mode="r")
    gv5 = json.loads((ROOT / "meta/gates.json").read_bytes()) | {"1022": {"8": [0, 1, 2, 8], "12": [2]}}
    pg = json.loads((ROOT / "meta/pool_groups.json").read_bytes()) | EXTRA_PG
    dats = load_dats(ROOT)
    extra_raw = json.loads((ROOT / "meta/extra_checks.json").read_bytes())

    promoted = []
    for npz_p in sorted(mh24_dir.glob("standalone_b1_*.npz")):
        pool = npz_p.stem.split("_")[2]
        if pool == "1061" or pool in COMPLETE19:
            continue
        js_p = npz_p.with_suffix(".json")
        if not js_p.exists():
            continue

        sol = json.loads(js_p.read_bytes())
        with np.load(npz_p) as z:
            arr_u8 = z["A_int"]
            assert arr_u8.dtype == np.uint8, f"{pool}: dtype {arr_u8.dtype} != uint8"
            A_int = arr_u8.astype(np.int64)
            ws = [int(x) for x in z["weathers"].tolist()]
            Md, Mh = int(z["Md"]), int(z["Mh"])

        assert Mh in (1, 24) and A_int.shape == (Md, Mh, len(ws)), f"{pool}: invalid shape {A_int.shape}"
        dur = load_dur(ROOT, pool)
        gd = {k: list(v) for k, v in gv5.get(pool, {}).items()}
        zones = [zid for zid in pg[pool] if zid in dats]
        rolls_d = (ROOT / "rolls/current") if (ROOT / "rolls/current/1000.txt").exists() else (ROOT / "rolls/current")
        rf_p = rolls_d / f"{pool}.txt"
        if not rf_p.exists():
            rf_p = ROOT / f"rolls/boat/{pool}.txt"
        v5_rows = [(t, w, r) for t, _, w, r, _, _ in load_v5_with_sources(rf_p) if t < 3110400]
        boot_r, boot_w, last_r = int(sol["boot_roll"]), int(sol["boot_weather"]), int(sol["last_r"])

        if not full_verify_Aint(A_int, ws, dur, gd, boot_r, boot_w, last_r, v5_rows, dats, zones, S):
            continue
        if (ROOT / f"rolls/current/{pool}.txt").exists():
            lv_rows = [(t, w, r) for t, _, w, r, _, _ in load_v5_with_sources(ROOT / f"rolls/current/{pool}.txt") if t < 3110400]
            if not full_verify_Aint(A_int, ws, dur, gd, boot_r, boot_w, last_r, lv_rows, dats, zones, S):
                continue
        extra_pool = {int(rk): (int(tw[0]), int(tw[1])) for rk, tw in extra_raw.get(pool, {}).items()}
        if extra_pool:
            g_map = {r: (t, w) for t, w, r in generate_region_schedule_t0(A_int.tolist(), ws, dur, gd, boot_r, boot_w)}
            if any(g_map.get(rk) != tw for rk, tw in extra_pool.items()):
                continue

        dyn_js = R5 / f"constant/dynamic_b1_{pool}.json"
        if dyn_js.exists():
            dst_js = dyn_js
            dst_npz = R5 / f"constant/dynamic_b1_{pool}.npz"
        else:
            dst_js = inc_dir / f"standalone_b1_{pool}.json"
            dst_npz = inc_dir / f"standalone_b1_{pool}.npz"

        old_sol = json.loads(dst_js.read_bytes())
        old_grid = f"{old_sol['Md']}x{old_sol['Mh']}"
        old_bytes = int(old_sol["params"])

        shutil.copy2(npz_p, dst_npz)
        shutil.copy2(js_p, dst_js)
        promoted.append((pool, old_grid, old_bytes, f"{Md}x{Mh}", Md * Mh * len(ws), int(A_int.max())))

    subprocess.run(
        [sys.executable, "-I", str(R5 / "yaml_exporter.py")],
        check=True,
    )

    print(f"Promoted & verified {len(promoted)} whole-hour Mh=24 uint8 pools:")
    for pool, og, ob, ng, nb, mx in promoted:
        print(f"  {pool:4s}: {og:7s} ({ob:6d}B) -> {ng:7s} ({nb:5d}B, peak={mx:3d}, delta={nb - ob:+6d}B)")

    # Summarize all 63 pools via verify_yaml_matches_npz.py
    ver = subprocess.run(
        [sys.executable, "-I", str(ROOT / "solver/verifier/verify_yaml_matches_npz.py")],
        check=True,
        capture_output=True,
        text=True,
    )
    print("\nVerifier:", ver.stdout.strip())


if __name__ == "__main__":
    main()
