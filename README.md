# ffxi-weather

Deterministic retail *Final Fantasy XI* weather engine, unified `76`-pool (`291`-zone) `uint8` weight tables, `638,851` aligned empirical retail weather rolls, and `2,160`-day client `.DAT` forecast ground truth.

Zero third-party dependencies — runs on **Python 3.10+ standard library only**.

---

## Highlights (Snapshot Status)

- **Unified 5-step integer engine (`ffxi_weather/`):** Reproduces retail's repeating **6-Vana'diel-year (`2,160`-day / `3,110,400`-minute)** weather cycle standalone from `t = 0` using Matsumoto & Nishimura's **1999 `MT19937` `sgenrand(4357)`** PRNG, unnormalized `0..255` `uint8` bilinear keyframe tables, a pre-gate `10 / 256` (`3.90625%`) low-share cutoff, predecessor transition gates, and IEEE-754 binary32 `2.4f` (`0x4019999A`) Unix clock conversion.
- **Complete world coverage (`models/weather_pools.yaml`):** All **`76` weather pools** covering all **`291` named zones** (`63` multi-weather pools + `13` single-weather constant stream pools) in `275,904` `uint8` weight bytes (`188.4 KB` across the `75` standard calendar pools).
- **Verified parity (`scripts/verify.py`):**
  - **`0` misses** across all **`638,851` aligned empirical retail rolls** (`data/rolls/*.tsv`).
  - **`0` errors** across all **`626,400` client `.DAT` 3-slot daily forecast zone-days** (`290` standard zones × `2,160` days).
- **Snapshot completeness (`models/convergence_status.json`):** While all `76` pools satisfy `100%` of captured rolls and `100%` of client `.DAT` forecasts, **`50 / 73`** target outdoor/regional pools are practically pinned (`35` uniquely locked to a single 6-year schedule + `6` `>= 99%` captured + `9` on multi-pull `0`-miss out-of-sample streaks) and **`98.95%`** (`32,692 / 33,040`) of `(season, hour)` grid knots have direct empirical coverage; the remaining `23` pools have minor `uint8` slack in sparsely sampled seasonal windows.

---

## Quickstart

### 1. Run the Full Verification Suite
Replays all `76` pools from `t = 0` in pure Python (~5–8 seconds) and verifies `0` misses on all `638,851` empirical rolls and `0` errors on all `626,400` client `.DAT` forecast zone-days:

```sh
python -I scripts/verify.py
```

### 2. Predict Live, Historical, or Future Retail Weather
Query current live retail weather and upcoming transitions (in UTC and Vana'diel calendar dates) for any zone name, zone ID, or pool ID:

```sh
python -I scripts/predict.py --zone "West Ronfaure"
python -I scripts/predict.py --zone "Reisenjima" --next 12
python -I scripts/predict.py --zone 102 --day 307
python -I scripts/predict.py --pool wotg_05 --cycle-minute 1729272
```

### 3. Inspect Empirical Roll Corpus & Multi-Source Overlap
```sh
python -I scripts/provenance.py --summary
python -I scripts/provenance.py --inspect base_01 --limit 15
```

### 4. Use as a Python Library
```python
import time
from ffxi_weather import (
    WEATHER_NAMES,
    build_stream,
    coalesce_runs,
    generate_pool_schedule,
    load_weather_pools,
    lookup_weather_at,
    unix_to_cycle_minute,
)

pools = load_weather_pools("models/weather_pools.yaml")
pool = pools["base_01"]  # West/East Ronfaure, San d'Oria, etc.

stream = build_stream(3 * (pool.end_roll + 2))
runs = coalesce_runs(generate_pool_schedule(pool, stream))

_, cycle_min = unix_to_cycle_minute(time.time())
current_run, previous_run, _ = lookup_weather_at(runs, cycle_min)
print(WEATHER_NAMES[current_run.weather], "since cycle minute", current_run.start_time)
```

---

## Repository Layout

| Path | Description |
|---|---|
| [`models/weather_pools.yaml`](models/weather_pools.yaml) | Canonical `76`-pool (`291`-zone) `uint8` bilinear weather dataset (`1.55 MB`) |
| [`models/convergence_status.json`](models/convergence_status.json) | Per-pool roll coverage, knot coverage, schedule uniqueness, and byte-slack audit |
| [`data/pool_registry.json`](data/pool_registry.json) | Pool metadata mapping `<era>_<NN>` to expansion, grid shape, roll slice, and zone IDs/names |
| [`data/rolls/`](data/rolls/) | `63` tab-separated empirical roll files (`base_01.tsv .. rov_02.tsv`, `638,851` rows) |
| [`data/forecasts/client_forecasts.ndjson.gz`](data/forecasts/client_forecasts.ndjson.gz) | Extracted `2,160`-day 3-slot `(Normal, Common, Rare)` client `.DAT` forecasts (`318 KB`) |
| [`ffxi_weather/`](ffxi_weather/) | Zero-dependency Python package (`mt19937.py`, `clock.py`, `engine.py`) |
| [`scripts/`](scripts/) | CLI tools: [`verify.py`](scripts/verify.py), [`predict.py`](scripts/predict.py), [`provenance.py`](scripts/provenance.py), [`refit.py`](scripts/refit.py) |
| [`scripts/refit/`](scripts/refit/) | Reference inverse L-BFGS / DP-Rebridge / OR-Tools CP-SAT `uint8` refit solver (`pip install -e ".[refit]"`) |
| [`docs/HOW_FFXI_WEATHER_WORKS.md`](docs/HOW_FFXI_WEATHER_WORKS.md) | Detailed technical specification & worked numerical example |
| [`docs/DATA_FORMAT.md`](docs/DATA_FORMAT.md) | Schema documentation for YAML models, TSV empirical rolls, and provenance codes |
