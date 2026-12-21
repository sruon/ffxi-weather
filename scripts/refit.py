#!/usr/bin/env python3
"""
Standalone FFXI `uint8` Weather Table Audit & Refit CLI (`scripts/refit.py`).

Audits `models/weather_pools.yaml` against `data/rolls/<pool_id>.tsv` (zero third-party
dependencies required for `--audit`), or runs the inverse L-BFGS / DP-Rebridge /
OR-Tools CP-SAT `uint8` refit pipeline (`pip install -e ".[refit]"`) to re-lock any pool
whose empirical roll file gained new observations while preserving:
  - Physical `uint8` (`0..255`) weights at the pool's existing `Md x Mh` grid (`Mh <= 24`)
  - `0` misses on `data/rolls/<pool_id>.tsv` and exact terminal `end_roll`
  - `100%` (`2,160 / 2,160`) 3-slot client `.DAT` daily forecast matches
  - `0` exact `10/256` pre-gate cutoff ties

Usage:
    python -I scripts/refit.py --audit
    python -I scripts/refit.py --progress
    python -I scripts/refit.py                      # refit all pools with misses
    python -I scripts/refit.py wotg_06,adoulin_01   # refit specific pool(s)
    python -I scripts/refit.py wotg_06 --fast       # run multi-round CP-SAT closer directly
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from ffxi_weather import (
    CYCLE_MINUTES,
    build_stream,
    generate_pool_schedule,
    load_weather_pools,
)

COMPLETE19 = frozenset({
    "1000", "1001", "1004", "1005", "1006",
    "1031", "1032", "1033", "1035", "1036", "1037",
    "1038", "1039", "1040", "1041", "1042", "1043", "1044", "1045",
})
CONSTANT_AND_UNIFORM = frozenset({
    "1007", "1010", "1013", "r33",
    "r17", "r25", "r26", "r27", "r28", "r29", "r30", "r31", "r34", "r39", "r48", "r72", "r73",
})


def _load_canonical_legacy_maps() -> tuple[dict[str, str], dict[str, str]]:
    conv = json.loads((REPO_ROOT / "models/convergence_status.json").read_text(encoding="utf-8"))
    c2l = {p["pool_id"]: str(p["legacy_pool"]) for p in conv["pools"]}
    l2c = {v: k for k, v in c2l.items()}
    return c2l, l2c


def audit_repo_pools() -> tuple[list[dict], dict[str, str]]:
    pools = load_weather_pools(REPO_ROOT / "models/weather_pools.yaml")
    c2l, _ = _load_canonical_legacy_maps()
    max_end = max(p.end_roll for p in pools.values())
    stream = build_stream(3 * (max_end + 2))
    rolls_dir = REPO_ROOT / "data/rolls"

    rows_out: list[dict] = []
    for pid, pool in pools.items():
        sched = generate_pool_schedule(pool, stream, CYCLE_MINUTES)
        by_r = {item.roll: (item.start_time, item.weather) for item in sched}
        tsv = rolls_dir / f"{pid}.tsv"
        obs: dict[int, tuple[int, int]] = {}
        if tsv.exists():
            for ln in tsv.read_text(encoding="utf-8").splitlines():
                if not ln or ln.startswith("#"):
                    continue
                t_s, _, w_s, r_s, _ = ln.split("\t")
                t_i = int(t_s)
                if t_i < CYCLE_MINUTES:
                    obs[int(r_s)] = (t_i, int(w_s))

        miss_t = sum(1 for r, (t, _) in obs.items() if r not in by_r or by_r[r][0] != t)
        miss_w = sum(1 for r, (t, w) in obs.items() if r in by_r and by_r[r][0] == t and by_r[r][1] != w)
        miss = sum(1 for r, tw in obs.items() if by_r.get(r) != tw)
        rows_out.append({
            "pool_id": pid,
            "legacy_pool": c2l[pid],
            "shape": pool.shape,
            "rows": len(obs),
            "misses": miss,
            "timing_drift": miss_t,
            "pick_only": miss_w,
        })
    return rows_out, c2l


def _prepare_refit_workspace() -> tuple[Path, dict[str, str], dict[str, str]]:
    """
    Materialize a self-contained `.refit_cache/` workspace directly from `models/` and `data/`
    so all solver modules run standalone with zero external directory dependencies.
    """
    try:
        import numpy as np
    except ModuleNotFoundError as exc:
        raise SystemExit(
            'Refit solver requires numpy, scipy, and ortools. Install with: pip install -e ".[refit]"'
        ) from exc

    work = REPO_ROOT / ".refit_cache"
    for sub in (
        "stream",
        "meta/pools",
        "rolls/current",
        "rolls/boat",
        "forecasts",
        "models",
        "witnesses/complete",
        "witnesses/dynamic",
        "witnesses/constant",
        "witnesses/staged",
    ):
        (work / sub).mkdir(parents=True, exist_ok=True)

    # 1. Stream cache (6,000,000 uint32 words from 1999 sgenrand(4357))
    stream_npy = work / "stream/mt19937_4357.npy"
    if not stream_npy.exists():
        arr = np.array(build_stream(6_000_000), dtype=np.uint32)
        np.save(stream_npy, arr)

    # 2. Forecast ground truth & current model metadata
    fc_dst = work / "forecasts/client_forecasts.ndjson.gz"
    if not fc_dst.exists():
        shutil.copy2(REPO_ROOT / "data/forecasts/client_forecasts.ndjson.gz", fc_dst)

    (work / "meta/extra_checks.json").write_text("{}\n", encoding="utf-8")
    (work / "meta/raw_checks.json").write_text("{}\n", encoding="utf-8")
    shutil.copy2(REPO_ROOT / "models/weather_pools.yaml", work / "models/weather_pools.yaml")
    shutil.copy2(REPO_ROOT / "models/convergence_status.json", work / "models/convergence_status.json")

    # 3. Synthesize metadata and B1 witnesses
    pools = load_weather_pools(REPO_ROOT / "models/weather_pools.yaml")
    registry = {r["pool_id"]: r for r in json.loads((REPO_ROOT / "data/pool_registry.json").read_text(encoding="utf-8"))}
    c2l, l2c = _load_canonical_legacy_maps()

    pg_map: dict[str, list[int]] = {}
    gates_map: dict[str, dict[str, list[int]]] = {}
    zones_meta: dict[str, dict[str, str]] = {}
    pool_names_lines: list[str] = []

    for pid, pool in pools.items():
        lp = c2l[pid]
        r_info = registry[pid]
        pg_map[lp] = list(pool.zones)
        z_csv = ", ".join(z_obj["name"] for z_obj in r_info["zones"])
        pool_names_lines.append(f"{lp} region {int(r_info['region_index'])} {pool.shape} {z_csv}")
        for z_obj in r_info["zones"]:
            zones_meta[str(z_obj["id"])] = {"name": z_obj["name"]}
        if pool.gates:
            gates_map[lp] = {str(w): sorted(allow) for w, allow in sorted(pool.gates.items())}

        gen_meta = {
            "pool": lp,
            "region": int(r_info["region_index"]),
            "weathers": list(pool.weathers),
            "dur": {str(w): [int(b), int(s)] for w, (b, s) in pool.durations.items()},
            "start": pool.start_roll,
            "last": pool.end_roll,
        }
        (work / f"meta/pools/{lp}.json").write_text(json.dumps(gen_meta) + "\n", encoding="utf-8")

        if lp in COMPLETE19:
            w_sub, pref = "complete", "unified_b1"
        elif lp in CONSTANT_AND_UNIFORM:
            w_sub, pref = "constant", "dynamic_b1"
        else:
            w_sub, pref = "dynamic", "standalone_b1"

        arr_u8 = np.array(pool.weights, dtype=np.uint8)
        npz_p = work / f"witnesses/{w_sub}/{pref}_{lp}.npz"
        js_p = work / f"witnesses/{w_sub}/{pref}_{lp}.json"
        np.savez(
            npz_p,
            A_int=arr_u8,
            Md=np.int64(pool.md),
            Mh=np.int64(pool.mh),
            kind=np.array("B1"),
            weathers=np.array(pool.weathers, dtype=np.int32),
        )
        sol_meta = {
            "pool": lp,
            "Md": pool.md,
            "Mh": pool.mh,
            "kind": "B1",
            "params": pool.num_bytes,
            "scale": 255,
            "nonneg_anchors": True,
            "boot_roll": pool.start_roll,
            "boot_weather": pool.initial_weather,
            "last_r": pool.end_roll,
            "max_val": int(arr_u8.max()),
            "bit_width": 8,
            "unrecorded_gates": [],
        }
        js_p.write_text(json.dumps(sol_meta, indent=2) + "\n", encoding="utf-8")

        # 4. Export empirical rolls TSV -> space-separated solver format
        tsv = REPO_ROOT / f"data/rolls/{pid}.tsv"
        if tsv.exists():
            txt_lines = [
                ln.replace("\t", " ")
                for ln in tsv.read_text(encoding="utf-8").splitlines()
                if ln and not ln.startswith("#")
            ]
            payload = ("\n".join(txt_lines) + "\n").encode("utf-8")
            if lp in ("1011", "1016"):
                (work / f"rolls/boat/{lp}.txt").write_bytes(payload)
            (work / f"rolls/current/{lp}.txt").write_bytes(payload)

    (work / "meta/pool_groups.json").write_text(json.dumps(pg_map) + "\n", encoding="utf-8")
    (work / "meta/gates.json").write_text(json.dumps(gates_map) + "\n", encoding="utf-8")
    (work / "meta/pool_names.txt").write_text("\n".join(pool_names_lines) + "\n", encoding="utf-8")
    (work / "meta/zones.json").write_text(json.dumps(zones_meta) + "\n", encoding="utf-8")

    return work, c2l, l2c


def main() -> None:
    ap = argparse.ArgumentParser(description="Audit and refit FFXI uint8 weather tables.")
    ap.add_argument("pools", nargs="?", default="", help="Comma-separated pool IDs (e.g. wotg_06,adoulin_01); default: all pools with misses")
    ap.add_argument("--audit", action="store_true", help="Audit models/weather_pools.yaml against data/rolls/*.tsv and exit")
    ap.add_argument("--progress", action="store_true", help="Recompute models/convergence_status.json")
    ap.add_argument("--fast", action="store_true", help="Run multi-round CP-SAT fast closer directly")
    ap.add_argument("--offset", type=int, default=0, help="Pad offset seed for --fast closer")
    args = ap.parse_args()

    refit_pkg = str(REPO_ROOT / "scripts/refit")
    if refit_pkg not in sys.path:
        sys.path.insert(0, refit_pkg)

    if args.progress:
        work, _, _ = _prepare_refit_workspace()
        os.environ["FFXI_WEATHER_WORK_ROOT"] = str(work)
        from convergence_metrics import compute_all_pool_convergence

        rep = compute_all_pool_convergence(work, work / "rolls/current")
        rep["rolls_source"] = "data/rolls"
        out_json = REPO_ROOT / "models/convergence_status.json"
        out_json.write_bytes((json.dumps(rep, indent=2) + "\n").encode("utf-8"))
        bd = rep["practically_pinned_breakdown"]
        print(
            f"=== Solution-Space & Schedule Convergence ({rep['total_dynamic_pools']} pools) ===\n"
            f"Practically pinned: {rep['practically_pinned_relevant_pools']}/{rep['relevant_target_pools']} relevant pools "
            f"({bd['locked_unique']} unique + {bd['virtually_complete_99pct']} >=99% + "
            f"{bd['active_zero_miss_streak_3pulls_35rolls']} on 0-miss streak; "
            f"{bd['active_refining_remaining']} active refining)\n"
            f"Saved JSON report to {out_json}"
        )
        return

    summary, c2l = audit_repo_pools()
    l2c = {v: k for k, v in c2l.items()}
    tot_rows = sum(r["rows"] for r in summary)
    bad_pools = [r for r in summary if r["misses"] > 0]

    print(f"=== Audit against data/rolls ({tot_rows:,} rows across {len(summary)} pools) ===")
    if not bad_pools:
        print(f"All {len(summary)} pools match 100% (0 misses).")
    else:
        for r in bad_pools:
            print(
                f"  {r['pool_id']:12s} ({r['shape']:5s}): "
                f"rows={r['rows']:5d} | misses={r['misses']:3d} "
                f"(t_drift={r['timing_drift']:3d}, pick_only={r['pick_only']:2d})"
            )
        print(
            f"Exact pools: {len(summary) - len(bad_pools)}/{len(summary)} | "
            f"Pools needing refit: {len(bad_pools)} ({sum(r['misses'] for r in bad_pools)} total missed rows)"
        )

    if args.audit or (not bad_pools and not args.pools):
        return

    targets: list[str] = []
    if args.pools:
        for tok in args.pools.split(","):
            tok = tok.strip()
            if not tok:
                continue
            if tok in c2l:
                targets.append(c2l[tok])
            elif tok in l2c:
                targets.append(tok)
            else:
                raise SystemExit(f"Unknown pool {tok!r}")
    else:
        targets = [r["legacy_pool"] for r in bad_pools if r["legacy_pool"] != "1061"]

    work, _, _ = _prepare_refit_workspace()
    os.environ["FFXI_WEATHER_WORK_ROOT"] = str(work)
    os.environ["ROLLS_DIR"] = "rolls/current"

    stage_dir = work / "witnesses/staged"
    dyn_dir = work / "witnesses/dynamic"
    const_dir = work / "witnesses/constant"

    from incremental_relocker import relock_one_pool
    from cpsat_fast_closer import run_fast_closer
    import yaml_exporter as exporter

    solved_any = False
    for lp in targets:
        if lp == "1061":
            continue
        for ext in (".npz", ".json"):
            src = dyn_dir / f"standalone_b1_{lp}{ext}"
            if not src.exists():
                src = const_dir / f"dynamic_b1_{lp}{ext}"
            if src.exists():
                shutil.copy2(src, stage_dir / f"standalone_b1_{lp}{ext}")

        if args.fast:
            os.environ["POOL_ID"] = lp
            run_fast_closer(work, pad_offset=args.offset)
            ok = True
        else:
            ok = relock_one_pool(work, lp)
            if not ok:
                print(f"[FALLBACK -> FAST CLOSER] {l2c[lp]} ({lp})")
                os.environ["POOL_ID"] = lp
                run_fast_closer(work, pad_offset=args.offset)
                ok = True
        solved_any = solved_any or ok

    if solved_any:
        for npz_p in sorted(stage_dir.glob("standalone_b1_*.npz")):
            pool_lp = npz_p.stem.split("_")[2]
            js_p = npz_p.with_suffix(".json")
            if (const_dir / f"dynamic_b1_{pool_lp}.json").exists():
                shutil.copy2(npz_p, const_dir / f"dynamic_b1_{pool_lp}.npz")
                shutil.copy2(js_p, const_dir / f"dynamic_b1_{pool_lp}.json")
            else:
                shutil.copy2(npz_p, dyn_dir / f"standalone_b1_{pool_lp}.npz")
                shutil.copy2(js_p, dyn_dir / f"standalone_b1_{pool_lp}.json")

        out_yaml = REPO_ROOT / "models/weather_pools.yaml"
        exporter.export_single_yaml(out_yaml)
        out_yaml.write_bytes(out_yaml.read_bytes().replace(b"\r\n", b"\n"))
        print(f"Updated {out_yaml}")


if __name__ == "__main__":
    main()
