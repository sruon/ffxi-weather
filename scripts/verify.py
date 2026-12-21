#!/usr/bin/env python3
"""
End-to-end zero-dependency verification suite for `ffxi-weather`.

Verifies:
  1. 1999 `MT19937` (`sgenrand(4357)`) exact PRNG test vectors.
  2. Worked Ronfaure (`base_01`, roll `r = 2093`) numerical pick, duration, and fade offset.
  3. All 76 weather pools in `models/weather_pools.yaml` (291 unique zones, 275,904 uint8 bytes).
  4. Exact terminal roll `last_r == end_roll` across all 75 standard 2,160-day pools.
  5. `0` misses across all empirical rolls in `data/rolls/*.tsv` (start minute, q, and weather ID).
  6. `0` errors across all 626,400 client `.DAT` 3-slot forecast zone-days (`290` zones x `2,160` days).

Usage:
    python -I scripts/verify.py
"""
from __future__ import annotations

import gzip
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
    WEATHER_NAME_TO_ID,
    build_stream,
    compute_3slot_forecast,
    generate_pool_schedule,
    load_weather_pools,
)


def _load_client_forecasts(gz_path: Path) -> dict[int, list[tuple[int, int, int]]]:
    def _to_wid(val: str | None) -> int:
        if val is None:
            return -1
        if val == "clear":
            return 0
        return WEATHER_NAME_TO_ID[val.replace(" ", "_")]

    out: dict[int, list[tuple[int, int, int]]] = {}
    with gzip.open(gz_path, "rt", encoding="utf-8") as fh:
        for line in fh:
            obj = json.loads(line)
            if "zone_id" in obj:
                out[int(obj["zone_id"])] = [
                    (_to_wid(d[0]), _to_wid(d[1]), _to_wid(d[2])) for d in obj["days"]
                ]
    return out


def main() -> None:
    t0 = time.perf_counter()

    yaml_path = REPO_ROOT / "models/weather_pools.yaml"
    rolls_dir = REPO_ROOT / "data/rolls"
    forecasts_path = REPO_ROOT / "data/forecasts/client_forecasts.ndjson.gz"

    pools = load_weather_pools(yaml_path)
    assert len(pools) == 76, f"Expected 76 pools, found {len(pools)}"

    max_end_roll = max(p.end_roll for p in pools.values())
    stream = build_stream(3 * (max_end_roll + 2))

    # 1. Verify 1999 MT19937 sgenrand(4357) test vectors
    assert list(stream[:5]) == [
        2867219139, 1585203162, 3113124129, 2953900839, 2463794868
    ], f"MT19937 head mismatch: {list(stream[:5])}"
    assert list(stream[6279:6282]) == [
        3590887837, 1341669867, 2589196798
    ], f"MT19937 r=2093 mismatch: {list(stream[6279:6282])}"

    client_forecasts = _load_client_forecasts(forecasts_path)

    seen_zones: set[int] = set()
    total_bytes = 0
    total_empirical_rolls = 0
    total_roll_files = 0
    total_forecast_zone_days = 0
    roll_misses = 0
    forecast_errors = 0

    for pid, pool in pools.items():
        for zid in pool.zones:
            assert zid not in seen_zones, f"Duplicate zone {zid} in {pid}"
            seen_zones.add(zid)
        total_bytes += pool.num_bytes

        sched = generate_pool_schedule(pool, stream, CYCLE_MINUTES)

        # 2. Worked example check on base_01 (West Ronfaure, r = 2093)
        if pid == "base_01":
            r2093 = sched[2093]
            assert (r2093.roll, r2093.start_time, WEATHER_NAMES[r2093.weather], r2093.duration, r2093.offset_time) == (
                2093, 442246, "fog", 207, 28
            ), f"Worked example r=2093 mismatch: {r2093}"

        # 4. Terminal roll invariant on all 75 standard 2,160-day pools
        if pid != "rov_01":
            assert sched[-1].roll == pool.end_roll, (
                f"{pid}: terminal roll {sched[-1].roll} != expected {pool.end_roll}"
            )

        by_roll = {item.roll: item for item in sched}

        # 5. Verify empirical rolls TSV if present (all 63 multi-weather pools)
        roll_file = rolls_dir / f"{pid}.tsv"
        if roll_file.exists():
            total_roll_files += 1
            for raw_ln in roll_file.read_text(encoding="utf-8").splitlines():
                if not raw_ln or raw_ln.startswith("#"):
                    continue
                t_s, q_s, w_s, r_s, _ = raw_ln.split("\t")
                t_obs, q_obs, w_obs, r_obs = int(t_s), int(q_s), int(w_s), int(r_s)
                assert q_obs == (int(stream[3 * r_obs]) % 100000), f"{pid} r={r_obs}: q mismatch"
                pred = by_roll.get(r_obs)
                if pred is None or pred.start_time != t_obs or pred.weather != w_obs:
                    roll_misses += 1
                total_empirical_rolls += 1
        else:
            assert len(pool.weathers) == 1, f"Missing empirical roll TSV for multi-weather pool {pid}"

        # 6. Verify 3-slot client .DAT forecast across all 75 standard pools (290 zones x 2,160 days)
        if pid != "rov_01":
            pred_forecast = compute_3slot_forecast(sched)
            for zid in pool.zones:
                assert zid in client_forecasts, f"{pid}: missing client forecast for zone {zid}"
                if pred_forecast != client_forecasts[zid]:
                    forecast_errors += 1
                total_forecast_zone_days += len(pred_forecast)

    assert len(seen_zones) == 291, f"Expected 291 unique zones, got {len(seen_zones)}"
    assert roll_misses == 0, f"Empirical roll verification failed with {roll_misses} misses"
    assert forecast_errors == 0, f"Client .DAT forecast verification failed with {forecast_errors} errors"

    elapsed = time.perf_counter() - t0
    summary = {
        "status": "ALL_CHECKS_PASSED",
        "pools_verified": len(pools),
        "unique_zones_verified": len(seen_zones),
        "total_uint8_weight_bytes": total_bytes,
        "empirical_roll_files_verified": total_roll_files,
        "empirical_rolls_verified": total_empirical_rolls,
        "empirical_roll_misses": roll_misses,
        "client_forecast_zone_days_verified": total_forecast_zone_days,
        "client_forecast_errors": forecast_errors,
        "elapsed_seconds": round(elapsed, 2),
    }
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
