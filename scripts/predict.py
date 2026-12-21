#!/usr/bin/env python3
"""
Query current, historical, or upcoming retail FFXI weather for any zone or weather pool.

Examples:
    python -I scripts/predict.py --zone "West Ronfaure"
    python -I scripts/predict.py --zone 291 --next 12
    python -I scripts/predict.py --pool wotg_05 --cycle-minute 1729272
    python -I scripts/predict.py --zone "La Theine Plateau" --day 307
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
import sys
import time
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from ffxi_weather import (
    CYCLE_MINUTES,
    WEATHER_NAMES,
    build_stream,
    coalesce_runs,
    compute_3slot_forecast,
    cycle_minute_to_unix,
    format_vana_time,
    generate_pool_schedule,
    load_weather_pools,
    lookup_weather_at,
    unix_to_cycle_minute,
)


def _resolve_pool(
    pools: dict,
    registry: list[dict],
    pool_arg: str | None,
    zone_arg: str | None,
) -> tuple[str, str]:
    if pool_arg:
        if pool_arg not in pools:
            raise SystemExit(f"Unknown pool {pool_arg!r}. Valid examples: base_01, cop_01, rov_02.")
        z_names = next(r["zones"] for r in registry if r["pool_id"] == pool_arg)
        label = ", ".join(z["name"] for z in z_names[:4]) + ("..." if len(z_names) > 4 else "")
        return pool_arg, label

    if not zone_arg:
        zone_arg = "West Ronfaure"

    if zone_arg.isdigit():
        target_id = int(zone_arg)
        for r in registry:
            for z in r["zones"]:
                if z["id"] == target_id:
                    return r["pool_id"], f"{z['name']} (Zone {z['id']})"
        raise SystemExit(f"Zone ID {target_id} not found in pool_registry.json.")

    q = zone_arg.lower()
    exact_matches = []
    sub_matches = []
    for r in registry:
        for z in r["zones"]:
            zn = z["name"].lower()
            if zn == q:
                exact_matches.append((r["pool_id"], f"{z['name']} (Zone {z['id']})"))
            elif q in zn:
                sub_matches.append((r["pool_id"], f"{z['name']} (Zone {z['id']})"))

    if exact_matches:
        return exact_matches[0]
    if len(sub_matches) == 1:
        return sub_matches[0]
    if len(sub_matches) > 1:
        opts = ", ".join(lbl for _, lbl in sub_matches[:8])
        raise SystemExit(f"Ambiguous zone query {zone_arg!r}; matches: {opts}")
    raise SystemExit(f"No zone matching {zone_arg!r} found.")


def _fmt_utc(ts: float) -> str:
    return dt.datetime.fromtimestamp(ts, tz=dt.timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")


def main() -> None:
    ap = argparse.ArgumentParser(description="Predict retail FFXI weather for any zone or pool.")
    ap.add_argument("--zone", default=None, help="Zone name (substring or exact) or numeric zone ID")
    ap.add_argument("--pool", default=None, help="Canonical pool ID (e.g. base_01, wotg_05, rov_02)")
    ap.add_argument("--unix", type=float, default=None, help="Unix timestamp in seconds (default: current time)")
    ap.add_argument("--cycle-minute", type=int, default=None, help="Explicit cycle minute 0..3,110,399")
    ap.add_argument("--day", type=int, default=None, help="Inspect all rolls and 3-slot forecast on cycle day 0..2,159")
    ap.add_argument("--next", type=int, default=8, help="Number of upcoming weather changes to display (default: 8)")
    args = ap.parse_args()

    pools = load_weather_pools(REPO_ROOT / "models/weather_pools.yaml")
    registry = json.loads((REPO_ROOT / "data/pool_registry.json").read_text(encoding="utf-8"))
    pid, label = _resolve_pool(pools, registry, args.pool, args.zone)
    pool = pools[pid]

    stream = build_stream(3 * (pool.end_roll + 2))
    sched = generate_pool_schedule(pool, stream, CYCLE_MINUTES)
    runs = coalesce_runs(sched, live_server=True)

    print(f"Pool: {pid} ({pool.shape} grid, rolls {pool.start_roll}..{pool.end_roll}) | {label}")

    if args.day is not None:
        if not (0 <= args.day < 2160):
            raise SystemExit("--day must be in 0..2159")
        d_start, d_end = args.day * 1440, (args.day + 1) * 1440
        fc = compute_3slot_forecast(sched)[args.day] if pid != "rov_01" else (-1, -1, -1)
        fc_names = [WEATHER_NAMES[w] if w >= 0 else "null" for w in fc]
        print(f"Cycle Day {args.day} ({format_vana_time(d_start)}) | 3-slot DAT forecast: {fc_names}")
        for item in sched:
            if item.start_time + item.duration > d_start and item.start_time < d_end:
                print(
                    f"  r={item.roll:6d} | t={item.start_time:7d} ({format_vana_time(item.start_time)}) | "
                    f"{WEATHER_NAMES[item.weather]:13s} | dur={item.duration:3d}m | fade={item.offset_time:2d}"
                )
        return

    if args.cycle_minute is not None:
        if not (0 <= args.cycle_minute < CYCLE_MINUTES):
            raise SystemExit(f"--cycle-minute must be in 0..{CYCLE_MINUTES - 1}")
        cyc_idx = None
        t_cur = args.cycle_minute
    else:
        ts = args.unix if args.unix is not None else time.time()
        cyc_idx, t_cur = unix_to_cycle_minute(ts)

    cur_run, prev_run, idx = lookup_weather_at(runs, t_cur)
    print(f"Query Vana'diel Time : t={t_cur} ({format_vana_time(t_cur)})")
    if cyc_idx is not None:
        cur_start_ts = cycle_minute_to_unix(cyc_idx, cur_run.start_time)
        print(f"Current Weather      : {WEATHER_NAMES[cur_run.weather]} (started t={cur_run.start_time}, {_fmt_utc(cur_start_ts)}, fade={cur_run.offset_time})")
    else:
        print(f"Current Weather      : {WEATHER_NAMES[cur_run.weather]} (started t={cur_run.start_time}, fade={cur_run.offset_time})")
    print(f"Previous Weather     : {WEATHER_NAMES[prev_run.weather]} (started t={prev_run.start_time}, fade={prev_run.offset_time})")

    if len(runs) <= 1:
        print("Static single-weather pool (weather never transitions).")
        return

    print(f"\nNext {args.next} weather transitions:")
    for step in range(1, args.next + 1):
        nxt_idx = (idx + step) % len(runs)
        wrap_cycles = (idx + step) // len(runs)
        rn = runs[nxt_idx]
        dur_m = min(rn.end_time, CYCLE_MINUTES) - rn.start_time
        if cyc_idx is not None:
            ts_n = cycle_minute_to_unix(cyc_idx + wrap_cycles, rn.start_time)
            earth_str = f" | {_fmt_utc(ts_n)}"
        else:
            earth_str = ""
        print(
            f"  +{step:2d}: t={rn.start_time:7d} ({format_vana_time(rn.start_time)}){earth_str} -> "
            f"{WEATHER_NAMES[rn.weather]:13s} (~{dur_m:3d} Vmin, {rn.roll_count} roll{'s' if rn.roll_count != 1 else ''})"
        )


if __name__ == "__main__":
    main()
