# How Final Fantasy XI Generates Weather

Retail *Final Fantasy XI* precomputes weather for the entire game world in repeating **6-Vana'diel-year cycles** (`2,160` Vana'diel days = `3,110,400` Vana'diel minutes, or roughly `86.4` Earth days). Nothing is rolled randomly on the fly when a player zones in. At startup (or cycle wrap), a deterministic Mersenne Twister stream generates the full schedule for every weather region from minute `0` to minute `3,110,400`, and both the live server `0x057` / `0x00A` weather packets and the client's 3-slot Weather Reporter `.DAT` forecast tables derive from that schedule.

---

## 1. World Structure: Zones vs. Weather Pools

FFXI has `291` named client zones grouped into **`76` weather pools** (`0..75`), all defined in [`models/weather_pools.yaml`](../models/weather_pools.yaml) under `pools:` as **`<era>_<NN>`** (`base_01..20`, `zilart_01..12`, `cop_01..08`, `toau_01..09`, `wotg_01..14`, `adoulin_01..11`, `rov_01..02`):

1. **63 multi-weather dynamic pools (`228` zones):**
   - Includes all regional climates across Vana'diel, both Treasures of Aht Urhgan sea-ferry routes (`toau_01` Open Sea route `z46/z47` and `toau_03` Silver Sea route `z58/z59`), the 3 equal-weight `1×1` pools (`cop_02` Promyvion, `cop_05` Al'Taieu, `toau_05` Nashmau), and `rov_01` (`Reisenjima Sanctorium`, Zone 293).
2. **13 single-weather constant stream pools (`63` zones):**
   - Regions fixed to a single permanent weather (e.g., all 6 Avatar Cloisters, Dynamis, Apollyon, Temenos, Airships, Abyssea, Nyzul Isle, Mog Garden/Escha, and Ra'Kaznar). Even though their weather ID never changes (`weights: {<w>: [1]}`), they still advance through the shared `MT19937(4357)` stream using `duration = 60 + (DD % 60)` (~`34,770` rolls per cycle), bridging the exact stream indices between neighboring dynamic pools within an expansion's chain.
3. **One instance-clock battlefield pool (`rov_01`, Reisenjima Sanctorium / Zone 293):**
   - Uses the same weight lookup and PRNG draw math, with `15..19` Vana'diel minute durations (`15 + DD % 5`). All other `75` pools run on the standard 2002 calendar cycle below.

---

## 2. Calendar, Server Clock, and the IEEE-754 `2.4f` Drift

### The Vana'diel Calendar
- `1` Vana'diel hour = `60` Vana'diel minutes
- `1` Vana'diel day = `24` hours = `1,440` Vana'diel minutes
- `1` Vana'diel month = `30` days; `1` Vana'diel year = `12` months = `360` days (`518,400` Vana'diel minutes)
- `1` full weather cycle = `6` Vana'diel years = `2,160` days = **`3,110,400` Vana'diel minutes**

Given an integer Vana'diel minute `t` inside the current cycle (`0 <= t < 3,110,400`):
- **Day of year (`0..359`):** `d = (t // 1440) % 360`
- **Minute of day (`0..1439`):** `m = t % 1440`

Notice `d` is an integer day (`0..359`), while `m` is the exact minute of the day (`0..1439`). Seasonal weights step once per Vana'diel day; diurnal weights interpolate minute by minute across the 24-hour clock.

### Converting Unix Time to Vana'diel Minutes (`2.4f`)
The calendar epoch is **`1009810800`** Unix seconds (`2002-01-01 00:00:00 JST`). Nominal documentation states that `1` Vana'diel minute equals `2.4` Earth seconds (`25×` real time). In C/C++, `2.4` cannot be represented exactly in binary floating point, and Square Enix wrote the 32-bit `float` literal `2.4f`:

- IEEE-754 binary32 `2.4f` (`0x4019999A`) = `5,033,165 / 2,097,152` = **`2.400000095367431640625` seconds**

Because `2.4f` is `9.537e-8` seconds longer than exact `2.4`, the retail Vana'diel clock runs `1.254` Earth seconds slower per real year than an exact `12 / 5` clock (~`31.2` Earth seconds / `13` Vana'diel minutes behind by late 2026). Dividing elapsed Unix seconds by `float(2.4f)` promoted to 64-bit float lands within `< 0.4` Earth seconds of live retail `0x057` weather packets:

```python
import math, struct

EPOCH_JST_2002 = 1_009_810_800
VANA_SEC_PER_MIN = struct.unpack("<f", struct.pack("<f", 2.4))[0]  # 2.400000095367431640625
CYCLE_MINUTES = 3_110_400

abs_vana_min = math.floor((unix_ts - EPOCH_JST_2002) / VANA_SEC_PER_MIN)
cycle_number, t = divmod(abs_vana_min, CYCLE_MINUTES)
```

---

## 3. The PRNG Stream (1999 `MT19937`, `sgenrand(4357)`)

Every weather roll comes from one 32-bit Mersenne Twister initialized with Matsumoto & Nishimura's **1999 `mt19937int.c` `sgenrand(4357)`** routine (`69069 * seed + 1` filling two 16-bit halves per word — **not** the 2002 `1812433253` `init_genrand` used by C++11 `std::mt19937(4357)` or Python `random.Random(4357)`).

- Test vectors (`S[0..4]`): `[2867219139, 1585203162, 3113124129, 2953900839, 2463794868]`

Each pool owns a fixed contiguous slice of roll indices `r = start_roll .. end_roll` inside `S`. Within each expansion generation (`base+zilart`, `cop`, `toau`, `wotg`, `adoulin`, `rov`), pools sit back to back (`next.start_roll = prev.end_roll + 1`), with each generation chain starting at `r = 0` of the same `MT19937(4357)` stream.

**One weather roll `r` consumes 3 consecutive `uint32` values:**

| Offset | Value | How the engine uses it |
|---|---|---|
| `S[3*r]` | `q = S[3*r] % 100000` | Weather selection draw (`0 .. 99,999`) |
| `S[3*r + 1]` | `dd = S[3*r + 1]` | Duration draw in Vana'diel minutes: `duration = base + (dd % span)` |
| `S[3*r + 2]` | `do = S[3*r + 2]` | Client visual fade offset (`0x057` / `0x00A`): `offset = fade_base + (do % fade_span)` (per pool & weather; e.g. `6 + do % 24` in Ronfaure, `30 + do % 30` in Promyvion, `3 + do % 5` for `base_16` rain) |

At `t = 0` (`r = start_roll`), a pool boots directly into its `initial_weather` without evaluating the weight table, consumes `S[3*r + 1]` for that boot weather's duration, and evaluates the weight table for every subsequent roll `r > start_roll` until `t >= 3,110,400`. When consecutive rolls pick the same weather ID, the server extends the active weather silently without sending a redundant `0x057` change packet.

> [!NOTE]
> **Cycle-end wrap on the live server vs. client `.DAT` forecasts:** All generated rolls with `t < 3,110,400` advance `r` through `end_roll` and contribute to the client's `2,160`-day `.DAT` forecast tables. On the live server, however, the run coalescer only flushes an accumulated run into the circular event table when a subsequent roll changes weather (`w != cur_w`), leaving the final open coalesced run (`runs[-1]`) unflushed when `t >= 3,110,400` exits. As a result, in every multi-weather pool (`len(runs) > 1`), `runs[-2]` stays active until minute `0` and is reported as `previous` weather right after minute `0` (without re-coalescing with `runs[0]` even if both share the same weather ID).

---

## 4. Regional Table Shapes & Raw `uint8` (`0..255`) Weights

All dynamic pools run through one unified bilinear keyframe lookup over an unnormalized `uint8` (`0 .. 255`) table `A[Md][Mh][K]`:

| Pattern | Grid `(Md × Mh)` | Step spacing `(hd × hm)` | Behaviour |
|---|---|---|---|
| **Constant / Equal-weight** | `1 × 1` | Constant | Single static weather (`K = 1`) or equal-probability multi-weather (`cop_02`, `cop_05`, `toau_05`). |
| **1D Seasonal (day-only)** | `24 × 1` or `72 × 1` | `15d` or `5d` × all-day | Depends on season (`d`), independent of time of day (`Mh = 1`). |
| **2D Season × Clock** | `12×24`, `24×24`, `36×24`, `72×24` | `30d` / `15d` / `10d` / `5d` × `60m` | Full interaction between season and whole hour of day (`00:00 .. 23:00`). |

Keyframe weights in a time slot are **unnormalized `0..255` bytes** — they do not have to sum to `100` or `256`. Letting the slot sum float allows high-total keyframes (such as peak monsoon months) to pull midpoints more strongly during linear interpolation and push background weathers below the `10 / 256` cutoff without extra on/off window flags.

---

## 5. The 5-Step Pure-Integer Weather Draw Algorithm

Suppose a pool has `K` candidate weathers sorted in **strictly ascending weather-ID order** `ws = [w_0 < w_1 < ... < w_{K-1}]`, keyframe array `A[Md][Mh][K]`, predecessor gate map `gates`, and per-weather durations `(base, span)`.

At minute `t > 0`, roll `r`, with immediately preceding weather `pw`:

### Step 1 — Integer Bilinear Interpolation (`raw[k]`)
Let `hd = 360 // Md` and `hm = 1440 // Mh`:
- `d = 0 if Md == 1 else (t // 1440) % 360`
- `m = 0 if Mh == 1 else t % 1440`
- `d0 = (d // hd) % Md`, `d1 = (d0 + 1) % Md`, `fd = d % hd`, `wd0 = hd - fd`, `wd1 = fd`
- `m0 = (m // hm) % Mh`, `m1 = (m0 + 1) % Mh`, `fm = m % hm`, `wm0 = hm - fm`, `wm1 = fm`

For each weather `k = 0 .. K - 1` (no division needed, as `hd * hm` cancels out in ratios):

```text
raw[k] = wd0 * (wm0 * A[d0][m0][k] + wm1 * A[d0][m1][k])
       + wd1 * (wm0 * A[d1][m0][k] + wm1 * A[d1][m1][k])
```

Let `tot_raw = sum(raw)`.

### Step 2 — Pre-Gate `10 / 256` Low-Share Cutoff
Before applying transition gates, prune any weather whose interpolated share is strictly below **`10 / 256` (`3.90625%`)** of `tot_raw`:

```text
pruned[k] = 0 if (256 * raw[k] < 10 * tot_raw) else raw[k]
```

### Step 3 — Predecessor Gate Filter (`wc[k]`)
A gate entry `w_target: [allowed_prev_1, ...]` means `w_target` can **only** roll if `pw` is in its allowed list; otherwise its weight becomes `0`:

```text
wc[k] = 0 if (ws[k] in gates and pw not in gates[ws[k]]) else pruned[k]
```

*(Note: Step 2 MUST run before Step 3. Zeroing a large gated weather like `clouds` before the `10/256` check would shrink `tot_raw` and allow sub-threshold `3.89%` tails to survive.)*

### Step 4 — Ascending Weather-ID Cumulative Draw
Let `tot_wc = sum(wc)` and `q = S[3*r] % 100000`. Walk `k = 0 .. K - 1` in ascending weather-ID order:

```text
cum = 0
picked_w = ws[K - 1]
for k in range(K):
    cum += wc[k]
    if q * tot_wc < 100000 * cum:
        picked_w = ws[k]
        break
```

### Step 5 — Duration Roll and Clock Advance
Using `dd = S[3*r + 1]`:

```text
duration_min = base[picked_w] + (dd % span[picked_w])
t_next = t + duration_min
r_next = r + 1
pw_next = picked_w
```

---

## 6. Worked Example: Ronfaure (`base_01`, Roll `r = 2093`)

In `base_01` (`Md = 12, Mh = 24`, `ws = [0 none, 1 sunshine, 2 clouds, 3 fog]`, gate `clouds: [sunshine]`):
- Roll `r = 2093` arrives at **`t = 442,246`** right after **`pw = 0` (`none`)**.
- `S[6279..6281] = [3590887837, 1341669867, 2589196798]`, so `q = 87,837` and `dd = 1,341,669,867`.
- **Coords:** `d = 307` (`day_300..day_330`, `wd0 = 23, wd1 = 7`), `m = 166` (`02:00..03:00`, `wm0 = 14, wm1 = 46`).
- **4 corners `[none, sunshine, clouds, fog]`:**
  - `day_300 @ 02:00 = [30, 9, 57, 75]`, `day_300 @ 03:00 = [27, 7, 53, 76]`
  - `day_330 @ 02:00 = [31, 3, 62, 73]`, `day_330 @ 03:00 = [29, 3, 60, 73]`
- **Bilinear `raw`:** `[50602, 11564, 99824, 135218]`, `tot_raw = 297,208`.
- **Pre-gate `10 / 256` cutoff (`10 * tot_raw = 2,972,080`):** `sunshine` has `256 * 11,564 = 2,960,384 < 2,972,080` (`3.891%`) -> **pruned to `0`**.
- **Gate (`clouds: [sunshine]`):** `pw = none (0) != sunshine (1)` -> **`clouds` zeroed to `0`**.
- **Active weights:** `wc = [50602, 0, 0, 135218]`, `tot_wc = 185,820`.
- **Draw:** `q * tot_wc = 16,321,871,340` exceeds `100,000 * 50,602` (`none`) and falls inside `100,000 * 185,820` -> **picks `fog (3)`**.
- **Duration & Fade:** `120 + (1341669867 % 180) = 207` minutes (`t_next = 442,453`), `fade = 6 + (2589196798 % 24) = 28`.

---

## 7. Deriving the Client `.DAT` 3-Slot Daily Forecast

Each zone's client `.DAT` file stores `2,160` daily triples `(Normal, Common, Rare)` derived from the 6-year schedule:

1. For day `D` (`minutes [1440*D, 1440*(D+1))`), count minutes `m[0..19]` spent in each weather ID.
2. **Slot 3 (`Rare`):** Among tier-2 storm weathers (odd IDs `5, 7, 9, 11, 13, 15, 17, 19`), pick the highest-minute weather with **`m[w] >= 60`** (ties broken by ascending weather ID), else `null` (`-1`).
3. **Slots 1 & 2 (`Normal, Common`):** Group minutes into base families:
   - `score[1] = m[0] + m[1]` (`sunshine`, combining `none + sunshine`)
   - `score[2] = m[2] + m[3]` (`clouds`, combining `clouds + fog`)
   - For each elemental pair `k in {4, 6, 8, 10, 12, 14, 16, 18}`: `score[k] = (5 * (m[k] + m[k + 1])) // 4`
   - Sort `k` by `(-score[k], k)`: **Slot 1** is `order[0]`; **Slot 2** is `order[1]` if `score[order[1]] >= 300`, else `null` (`-1`).
