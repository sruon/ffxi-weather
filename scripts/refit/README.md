# Inverse `uint8` Weather Table Solver & Refit Pipeline

This directory contains the reference inverse-solver modules used to recover and incrementally refit the `0..255` `uint8` bilinear (`B1`) keyframe weight tables in [`models/weather_pools.yaml`](../../models/weather_pools.yaml) from empirical roll observations and `2,160`-day client `.DAT` 3-slot daily weather forecasts.

---

## Dependencies

While the forward engine (`ffxi_weather/`), `scripts/verify.py`, and `scripts/predict.py` run on the Python 3.10+ standard library alone, the inverse solver uses `numpy`, `scipy` (L-BFGS-B), and `ortools` (CP-SAT):

```sh
pip install -e ".[refit]"
```

Run via [`scripts/refit.py`](../refit.py):

```sh
python -I scripts/refit.py --audit              # Fast 0-dependency audit of all 76 pools
python -I scripts/refit.py --progress           # Recompute models/convergence_status.json
python -I scripts/refit.py                      # Refit any pool with new rolls in data/rolls/*.tsv
python -I scripts/refit.py wotg_06 --fast       # Run multi-round CP-SAT closer directly
```

---

## 4-Stage Inverse Solver Architecture

Because a 6-year schedule spans `10,000–35,000` sequentially coupled rolls (`t_next = t + base[w] + DD % span[w]`) and empirical captures on newer expansions cover a subset of the cycle, recovering exact `0..255` byte tables requires jointly solving **unobserved gap trajectories** and **global `uint8` bilinear weights**:

1. **DP Gap Bridging Under 3-Slot `.DAT` Daily Constraints (`gap_bridge_solver.py`, `gap_polisher.py`):**
   - Between two anchored empirical rolls `(r_a, t_a, w_a)` and `(r_b, t_b, w_b)`, dynamic-programming beam search finds valid roll sequences `r_a .. r_b` whose durations sum to `t_b - t_a`, satisfy every predecessor transition gate, and match all 3 daily `.DAT` forecast slots `(Normal, Common, Rare)` on every spanned day `0..2,159`.
2. **Smooth Bilinear `B1` EM with `10 / 256` Cutoff Barriers (`smooth_em_solver.py`, `bilinear_em_solver.py`):**
   - Alternates L-BFGS-B optimization of continuous `Md × Mh × K` weights (maximizing exact log-margin across all `[100000 * cum_{k-1} <= q * tot_wc < 100000 * cum_k]` pick inequalities and `256 * raw[k] vs 10 * tot_raw` cutoff margins, with heavy protection on empirical ground-truth rows) with wide cross-year gap re-bridging (`rebridge_around_errors_wide`) so unobserved gap choices align across all 6 years of the cycle.
3. **Exact `0..255` `uint8` Box Quantization & Tie Removal via CP-SAT (`cpsat_packer.py`, `lp_uint8_solver.py`, `cross_era_solver.py`):**
   - Formulates exact integer linear constraints in OR-Tools CP-SAT over `uint8` variables `A[d, m, k] in [0..255]` (`cpsat_repair_soft`, `exact_box_cpsat_step`, `remove_ties_u8`), repairing rounding boundary collisions and eliminating exact `256 * raw[k] == 10 * tot_raw` ties.
4. **Surgical Incremental Re-Locking (`incremental_relocker.py`, `cpsat_fast_closer.py`):**
   - When new rolls arrive in `data/rolls/<pool_id>.tsv`, attempts minimal-perturbation repairs first:
     1. Direct same-duration pick substitution + local CP-SAT byte nudge (`~1–2s`, typically `1–15` bytes changed),
     2. Local `pad = 2..60` DP interval re-bridging around drifted gap segments (`~2–15s`),
     3. Cross-year `wide(18, 28)` neighborhood re-bridging & `SideA` / `SideB` `q_r`-aware cell-flip repair,
     4. Full-cycle unspliced EM + warm CP-SAT fallback (`cpsat_fast_closer.py`) if a sparsely sampled seasonal column requires broader re-alignment.

---

## Module Guide

- **Engine & Export:** `b1_engine.py`, `yaml_exporter.py`, `witness_promoter.py`, `convergence_metrics.py`
- **Complete-Pool 2D Solvers:** `complete_2d_solver.py`, `boosted_2d_solver.py`, `spatial_2d_solver.py`, `tail_2d_closer.py`, `regional_b1_solver.py`
- **DP Gap Bridgers & Outlier Screening:** `anchored_b1_solver.py`, `gap_bridge_solver.py`, `gap_polisher.py`, `outlier_refiner.py`
- **CP-SAT `uint8` Packers & Closers:** `cpsat_packer.py`, `grid_shrinker.py`, `cross_era_solver.py`, `turbo_closer.py`, `bilinear_em_solver.py`, `lp_uint8_solver.py`, `surgical_ratchet.py`, `smooth_em_solver.py`, `cpsat_fast_closer.py`, `incremental_relocker.py`
