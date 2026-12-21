# Data & Model Format Reference

This document specifies the schemas of all model and dataset files in `ffxi-weather`.

---

## 1. `models/weather_pools.yaml`

Single human-readable YAML file containing all `76` retail weather pools (`291` named zones).

### Top-Level Fields
- `engine`: `"pure_linear_b1_base256"`
- `prng`: `"mt19937_seed_4357"` (1999 Matsumoto & Nishimura `sgenrand(4357)`)
- `cycle_minutes`: `3110400` (`2,160` Vana'diel days × `1,440` minutes)
- `pre_gate_cutoff`: `"10/256"` (`256 * raw[k] < 10 * sum(raw) -> 0`)
- `weather_ids`: mapping of the 20 canonical weather names (`none..darkness`) to integer IDs `0..19`.
- `pools`: mapping of canonical pool ID `<era>_<NN>` (`base_01..rov_02`) to pool definitions.

### Per-Pool Fields (`pools.<era>_<NN>`)
- `zones`: list of client zone IDs sharing this pool's schedule.
- `rolls`: `[start_roll, end_roll]` inclusive roll index slice in `MT19937(4357)`.
- `initial_weather`: weather name active at `t = 0` (`r = start_roll`).
- `weathers`: mapping `<weather_name>: [base_min, span_min]` where `duration = base_min + (S[3*r + 1] % span_min)`.
- `gates` *(optional)*: mapping `<target_weather>: [<allowed_prev_weather>, ...]`. Omitted when a pool has no transition gates.
- `weights`: unnormalized `uint8` (`0..255`) keyframe table for each weather in `weathers`:
  - **1D / Constant pools (`Mh == 1`, shapes `1x1`, `24x1`, `72x1`):** flat list `[v_0, ..., v_{Md-1}]` of length `Md`.
  - **2D pools (`Mh > 1`, shapes `12x24`, `24x24`, `36x24`, `72x24`, `72x144`):** mapping `day_DDD: [v_0, ..., v_{Mh-1}]` for `DDD = 000, hd, 2*hd, ...` (`hd = 360 // Md`).

---

## 2. `data/rolls/<era>_<NN>.tsv` (Empirical Roll Corpus)

Tab-separated files for all **`63` multi-weather pools** (`638,034` aligned retail rolls in total; the remaining `13` pools are constant single-weather zones that never emit weather-change transitions).

### Columns
```text
# t	q	weather_id	roll	source
0	19139	2	0	s1+s2
162	839	0	1	s1+s2
```

| Column | Type | Meaning |
|---|---|---|
| `t` | `int` (`0..3,110,399`) | Exact Vana'diel cycle minute when roll `roll` started |
| `q` | `int` (`0..99,999`) | `S[3 * roll] % 100000` draw value from 1999 `MT19937(4357)` |
| `weather_id` | `int` (`0..19`) | Observed retail weather ID (`0 = none .. 19 = darkness`) |
| `roll` | `int` | Roll index `r` inside the pool's `[start_roll, end_roll]` stream slice |
| `source` | `str` | Neutral provenance tag(s) joined by `+` (see below) |

### Neutral Provenance Codes (`s1..s8` and `*_run`)
To preserve multi-source scientific provenance (how many independent capture corpora recorded a roll, and whether a row was a direct weather-change observation vs. an inferred same-weather repeat) without exposing contributor or machine names in git:

- **`s1` .. `s7`**: Seven independent retail packet/memory capture corpora (`s1+s2+s7` means three independent corpora recorded the exact same roll).
- **`s8`**: Stream-chain boundary link.
- **`<code_i>_run`** (e.g. `s3_run`, `s7_run`): An intervening **same-weather repeat roll** uniquely determined by exact duration stepping (`t + base + DD % span`) between two directly observed transitions in corpus `code_i` (retail suppresses `0x057` packets when consecutive rolls pick the same weather ID).
- **Sea-ferry alignment tags** (`toau_01.tsv`, `toau_03.tsv`): Mathematical stream-alignment descriptors (`chain-unique`, `chain-repeat`, `chain-interp`, `chain-reach-unique`, `pair-linked-unique`, `singleton-unique`, `singleton-mod30`).

*(Maintainers with a local, gitignored `provenance.local.json` file at the repo root can run `python -I scripts/provenance.py --summary` or `--inspect <pool_id>` to view decoded internal corpus names locally.)*

---

## 3. `data/pool_registry.json`

JSON array of all `76` pools in canonical order with:
- `pool_id`, `region_index` (`0..75`), `era`, `expansion`, `grid_shape`, `rolls`, `initial_weather`, `weathers`, `is_constant_single_weather`, and `zones` (`[{"id": 100, "name": "West Ronfaure"}, ...]`).

---

## 4. `data/forecasts/client_forecasts.ndjson.gz`

Gzipped NDJSON extracted from the retail client's forecast `.DAT` files (`0x1B78/0x1B79` and `0x1B7C/0x1B7D`). Each line has:
- `zone_id`: client zone ID (`0..299`)
- `days`: `2,160`-element array of `[normal, common, rare]` weather name triples (`null` for empty slots; `"clear"` corresponds to `none`).

---

## 5. `models/convergence_status.json`

Snapshot completeness report across all `76` pools, recording:
- `roll_coverage_pct`, `recorded_rolls`, `unpinned_rolls`
- `total_knots`, `untouched_knots` (how many `(season, hour)` bilinear grid knots have zero empirical roll support yet)
- `median_byte_slack_0_255` (tightness of valid `0..255` integer intervals at constrained knots)
- `practical_status`: `LOCKED_UNIQUE` (`35` pools with a single unique 6-year schedule), `VIRTUALLY_COMPLETE_99PCT` (`6` pools `>= 99%` captured), `PRACTICALLY_PINNED_STREAK` (`9` pools on multi-pull `0`-miss out-of-sample streaks), `ACTIVE_REFINING` (`23` pools still tightening remaining seasonal windows), or `IGNORED_IRRELEVANT` (`3` pools: sea ferries `toau_01`/`toau_03` and battlefield `rov_01`).
