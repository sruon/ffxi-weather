"""
Zero-dependency retail FFXI `Pure-Linear B1 + Base-256 (10/256 cutoff) + Gate` engine.

Reproduces all 76 retail weather pools (covering all 291 named client zones) over the
full 2,160-day (`3,110,400`-minute) cycle standalone from `t = 0`, as well as the
client's 3-slot `(Normal, Common, Rare)` `.DAT` daily weather forecast tables.
"""
from __future__ import annotations

from bisect import bisect_right
from dataclasses import dataclass
from pathlib import Path
from typing import Sequence

from .clock import CYCLE_DAYS, CYCLE_MINUTES, MINUTES_PER_DAY

WEATHER_NAMES: tuple[str, ...] = (
    "none", "sunshine", "clouds", "fog",
    "hot_spell", "heat_wave", "rain", "squall",
    "dust_storm", "sand_storm", "wind", "gales",
    "snow", "blizzards", "thunder", "thunderstorms",
    "auroras", "stellar_glare", "gloom", "darkness",
)
WEATHER_NAME_TO_ID: dict[str, int] = {nm: idx for idx, nm in enumerate(WEATHER_NAMES)}


@dataclass(frozen=True)
class PoolSpec:
    pool_id: str
    zones: tuple[int, ...]
    start_roll: int
    end_roll: int
    initial_weather: int
    weathers: tuple[int, ...]
    durations: dict[int, tuple[int, int]]          # weather_id -> (base_min, span_min)
    gates: dict[int, frozenset[int]]               # target_weather_id -> allowed_prev_ids
    weights: tuple[tuple[tuple[int, ...], ...], ...]  # [Md][Mh][K] uint8 (0..255)
    fades: dict[int, tuple[int, int]] | None = None   # optional weather_id -> (fade_base, fade_span)

    @property
    def md(self) -> int:
        return len(self.weights)

    @property
    def mh(self) -> int:
        return len(self.weights[0])

    @property
    def shape(self) -> str:
        return f"{self.md}x{self.mh}"

    @property
    def num_bytes(self) -> int:
        return self.md * self.mh * len(self.weathers)


@dataclass(frozen=True)
class ScheduledRoll:
    start_time: int     # Vana'diel minute in cycle (0 .. 3,110,399)
    weather: int        # Weather ID (0 .. 19)
    roll: int           # Roll index r in MT19937(4357) (consumes S[3r .. 3r+2])
    duration: int       # Duration in Vana'diel minutes: base + (S[3r+1] % span)
    offset_time: int    # Visual transition fade offset: fade_base + (S[3r+2] % fade_span)


@dataclass(frozen=True)
class WeatherRun:
    start_time: int     # Cycle minute when this distinct weather run began
    end_time: int       # Cycle minute when this run ends (may exceed 3,110,400 on final run)
    weather: int        # Weather ID (0 .. 19)
    offset_time: int    # Fade offset from the first roll of the run
    first_roll: int     # First roll index r of the coalesced run
    roll_count: int     # Number of consecutive same-weather rolls merged into this run


def generate_pool_schedule(
    pool: PoolSpec,
    stream: Sequence[int],
    cycle_minutes: int = CYCLE_MINUTES,
) -> list[ScheduledRoll]:
    """
    Pure-integer standalone `t = 0 .. cycle_minutes` schedule generator.
    - Step 1: Integer bilinear interpolation over `A[Md][Mh][K]` with modulo wrap-around.
    - Step 2: Pre-gate `10 / 256` cutoff (`256 * raw[k] < 10 * sum(raw) -> 0`).
    - Step 3: Predecessor gate filter (`ws[k] in gates and prev_w not in gates[ws[k]] -> 0`).
    - Step 4: Ascending weather-ID cumulative pick using `q = S[3*r] % 100000`.
    - Step 5: Duration `dt = base + (S[3*r + 1] % span)` and fade `fade_base + (S[3*r + 2] % fade_span)`
      (per-pool, per-weather `(fade_base, fade_span)` when supplied on `pool.fades`, else `(6, 24)`).
    """
    A = pool.weights
    ws = pool.weathers
    dur = pool.durations
    fades = pool.fades
    gates = pool.gates
    Md, Mh, K = len(A), len(A[0]), len(ws)
    hd, hm = 360 // Md, 1440 // Mh

    t = 0
    r = pool.start_roll
    pw = pool.initial_weather
    out: list[ScheduledRoll] = []

    while t < cycle_minutes:
        idx3 = 3 * r
        q = int(stream[idx3]) % 100000
        dd = int(stream[idx3 + 1])
        do_val = int(stream[idx3 + 2])

        if t == 0 and r == pool.start_roll:
            w = pool.initial_weather
        elif K == 1:
            w = ws[0]
        else:
            d = 0 if Md == 1 else (t // 1440) % 360
            m = 0 if Mh == 1 else t % 1440
            d0, fd = (d // hd) % Md, d % hd
            d1 = (d0 + 1) % Md
            m0, fm = (m // hm) % Mh, m % hm
            m1 = (m0 + 1) % Mh
            wd0, wd1 = hd - fd, fd
            wm0, wm1 = hm - fm, fm

            A00, A01 = A[d0][m0], A[d0][m1]
            A10, A11 = A[d1][m0], A[d1][m1]
            raw = [
                wd0 * (wm0 * A00[k] + wm1 * A01[k]) + wd1 * (wm0 * A10[k] + wm1 * A11[k])
                for k in range(K)
            ]
            tot_raw = sum(raw)
            thresh10 = 10 * tot_raw
            wc = [
                (0 if 256 * raw[k] < thresh10 else raw[k])
                if (ws[k] not in gates or pw in gates[ws[k]])
                else 0
                for k in range(K)
            ]
            tot_wc = sum(wc)
            q_scaled = q * tot_wc
            cum = 0
            w = ws[-1]
            for k in range(K):
                cum += wc[k]
                if q_scaled < 100000 * cum:
                    w = ws[k]
                    break

        lo, spn = dur[w]
        dt = lo + (dd % spn)
        f_lo, f_spn = fades[w] if (fades and w in fades) else (6, 24)
        fade = f_lo + (do_val % f_spn)
        out.append(ScheduledRoll(t, w, r, dt, fade))
        t += dt
        r += 1
        pw = w

    return out


def coalesce_runs(schedule: Sequence[ScheduledRoll], live_server: bool = False) -> list[WeatherRun]:
    """
    Coalesce consecutive rolls with the same weather ID into unbroken weather runs.
    On retail, `0x057` weather-change packets are only emitted when `weather` changes.

    When `live_server=True` and `len(runs) > 1`, drops the final open coalesced run
    (`runs[-1]`) to match the live retail server's circular event table, where `runs[-2]`
    stays active until minute `0` and wraps directly into `runs[0]` without re-coalescing
    across the cycle seam (whereas client `.DAT` 3-slot forecasts include `runs[-1]`).
    """
    runs: list[WeatherRun] = []
    for item in schedule:
        if runs and runs[-1].weather == item.weather:
            prev = runs[-1]
            runs[-1] = WeatherRun(
                start_time=prev.start_time,
                end_time=item.start_time + item.duration,
                weather=prev.weather,
                offset_time=prev.offset_time,
                first_roll=prev.first_roll,
                roll_count=prev.roll_count + 1,
            )
        else:
            runs.append(
                WeatherRun(
                    start_time=item.start_time,
                    end_time=item.start_time + item.duration,
                    weather=item.weather,
                    offset_time=item.offset_time,
                    first_roll=item.roll,
                    roll_count=1,
                )
            )
    if live_server and len(runs) > 1:
        runs.pop()
    return runs


def lookup_weather_at(runs: Sequence[WeatherRun], cycle_minute: int) -> tuple[WeatherRun, WeatherRun, int]:
    """
    Binary-search `runs` at `0 <= cycle_minute < 3,110,400`.
    Returns `(current_run, previous_run, run_index)`.
    """
    starts = [rn.start_time for rn in runs]
    idx = bisect_right(starts, cycle_minute) - 1
    if idx < 0:
        idx = 0
    cur = runs[idx]
    prev = runs[idx - 1] if idx > 0 else (runs[-1] if len(runs) > 1 else cur)
    return cur, prev, idx


def compute_3slot_forecast(schedule: Sequence[ScheduledRoll]) -> list[tuple[int, int, int]]:
    """
    Derive the 2,160-day client `.DAT` 3-slot `(Normal, Common, Rare)` forecast table
    from a pool's generated 6-year schedule (`-1` denotes an empty slot).
    """
    mins = [[0] * 20 for _ in range(CYCLE_DAYS)]
    for item in schedule:
        cur_t = item.start_time
        end_t = min(CYCLE_MINUTES, item.start_time + item.duration)
        w = item.weather
        while cur_t < end_t:
            day_idx = cur_t // MINUTES_PER_DAY
            stop_t = min(end_t, (day_idx + 1) * MINUTES_PER_DAY)
            mins[day_idx][w] += stop_t - cur_t
            cur_t = stop_t

    out: list[tuple[int, int, int]] = []
    for m in mins:
        sc = [0] * 20
        sc[1] = m[0] + m[1]
        sc[2] = m[2] + m[3]
        for k in range(4, 20, 2):
            sc[k] = 5 * (m[k] + m[k + 1]) // 4
        order = sorted(range(20), key=lambda k: (-sc[k], k))
        rare = max(range(5, 20, 2), key=lambda k: (m[k], -k))
        out.append((
            order[0],
            order[1] if sc[order[1]] >= 300 else -1,
            rare if m[rare] >= 60 else -1,
        ))
    return out


def _parse_yaml_fast(yaml_path: Path) -> dict:
    """Fast zero-dependency parser for the canonical `models/weather_pools.yaml` format."""
    raw_text = yaml_path.read_text(encoding="utf-8")
    doc: dict = {"weather_ids": {}, "pools": {}}
    section = ""
    cur_pool: dict | None = None
    sub_sec = ""
    cur_w_dict: dict | None = None
    cur_w_list: list[int] | None = None

    def _strip(s: str) -> str:
        return s.split("#", 1)[0].strip() if "#" in s else s.strip()

    for raw_ln in raw_text.splitlines():
        ln = _strip(raw_ln)
        if not ln:
            continue
        indent = len(raw_ln) - len(raw_ln.lstrip(" "))

        if indent == 0:
            cur_w_list = None
            k, _, v = ln.partition(":")
            k, v = k.strip(), v.strip().strip('"')
            if k in ("weather_ids", "pools"):
                section = k
            else:
                doc[k] = int(v) if v.isdigit() else v
        elif section == "weather_ids" and indent == 2:
            k, _, v = ln.partition(":")
            doc["weather_ids"][k.strip()] = int(v.strip())
        elif section == "pools":
            if indent == 2 and ln.endswith(":"):
                pid = ln[:-1].strip()
                cur_pool = {}
                doc["pools"][pid] = cur_pool
                sub_sec = ""
                cur_w_dict = None
                cur_w_list = None
            elif indent == 4 and cur_pool is not None:
                cur_w_list = None
                k, _, v = ln.partition(":")
                k, v = k.strip(), v.strip()
                if not v:
                    sub_sec = k
                    cur_pool[k] = {}
                elif v.startswith("[") and v.endswith("]"):
                    cur_pool[k] = [int(x.strip()) for x in v[1:-1].split(",") if x.strip()]
                else:
                    cur_pool[k] = v
            elif indent == 6 and cur_pool is not None:
                if cur_w_list is not None and ln == "]":
                    cur_w_list = None
                    continue
                k, _, v = ln.partition(":")
                k, v = k.strip(), v.strip()
                if sub_sec == "weathers":
                    vals = [int(x.strip()) for x in v[1:-1].split(",")]
                    cur_pool["weathers"][k] = vals
                elif sub_sec == "gates":
                    vals = [x.strip() for x in v[1:-1].split(",") if x.strip()]
                    cur_pool["gates"][k] = vals
                elif sub_sec == "weights":
                    if not v:
                        cur_w_dict = {}
                        cur_pool["weights"][k] = cur_w_dict
                        cur_w_list = None
                    elif v == "[":
                        cur_w_list = []
                        cur_pool["weights"][k] = cur_w_list
                        cur_w_dict = None
                    elif v.startswith("[") and v.endswith("]"):
                        cur_pool["weights"][k] = [int(x.strip()) for x in v[1:-1].split(",") if x.strip()]
                        cur_w_dict = None
                        cur_w_list = None
            elif indent >= 8 and cur_pool is not None and sub_sec == "weights":
                if cur_w_list is not None:
                    if ln.endswith("]"):
                        ln = ln[:-1].strip()
                        if ln:
                            cur_w_list.extend(int(x.strip()) for x in ln.split(",") if x.strip())
                        cur_w_list = None
                    else:
                        cur_w_list.extend(int(x.strip()) for x in ln.split(",") if x.strip())
                elif cur_w_dict is not None:
                    k, _, v = ln.partition(":")
                    cur_w_dict[k.strip()] = [int(x.strip()) for x in v.strip()[1:-1].split(",") if x.strip()]

    return doc


def load_weather_pools(yaml_path: Path | str) -> dict[str, PoolSpec]:
    """Load all 76 `PoolSpec` definitions from `models/weather_pools.yaml`."""
    yp = Path(yaml_path)
    doc = _parse_yaml_fast(yp)
    name_to_id = {str(k): int(v) for k, v in doc["weather_ids"].items()} or dict(WEATHER_NAME_TO_ID)
    pools: dict[str, PoolSpec] = {}

    for pid, pdoc in doc["pools"].items():
        w_items = sorted(
            ((name_to_id[wname], wname, dur_pair) for wname, dur_pair in pdoc["weathers"].items()),
            key=lambda x: x[0],
        )
        ws = tuple(wid for wid, _, _ in w_items)
        durations = {wid: (int(dp[0]), int(dp[1])) for wid, _, dp in w_items}
        fades = {
            wid: (int(dp[2]), int(dp[3]))
            for wid, _, dp in w_items
            if len(dp) >= 4
        } or None
        gates = {
            name_to_id[g_w]: frozenset(name_to_id[p] for p in allow)
            for g_w, allow in (pdoc.get("gates") or {}).items()
        }

        wt = pdoc["weights"]
        first_val = next(iter(wt.values()))
        if isinstance(first_val, list):
            nd, nh = len(first_val), 1
        else:
            nd = len(first_val)
            nh = len(next(iter(first_val.values())))
        hd = 360 // nd

        grid = [[[0] * len(ws) for _ in range(nh)] for _ in range(nd)]
        for k_idx, (_, wname, _) in enumerate(w_items):
            w_block = wt[wname]
            if nh == 1 and isinstance(w_block, list):
                if len(w_block) != nd:
                    raise ValueError(f"{pid}.{wname}: expected {nd} day weights, got {len(w_block)}")
                for di in range(nd):
                    val = int(w_block[di])
                    if not (0 <= val <= 255):
                        raise ValueError(f"{pid}.{wname}[{di}] out of uint8 range: {val}")
                    grid[di][0][k_idx] = val
            else:
                for di in range(nd):
                    row = w_block[f"day_{di * hd:03d}"]
                    if len(row) != nh:
                        raise ValueError(f"{pid}.{wname}.day_{di*hd:03d}: expected {nh} weights, got {len(row)}")
                    for mi in range(nh):
                        val = int(row[mi])
                        if not (0 <= val <= 255):
                            raise ValueError(f"{pid}.{wname} out of uint8 range: {val}")
                        grid[di][mi][k_idx] = val

        weights_tuple = tuple(tuple(tuple(cell) for cell in day_row) for day_row in grid)
        pools[pid] = PoolSpec(
            pool_id=pid,
            zones=tuple(int(z) for z in pdoc["zones"]),
            start_roll=int(pdoc["rolls"][0]),
            end_roll=int(pdoc["rolls"][1]),
            initial_weather=name_to_id[str(pdoc["initial_weather"])],
            weathers=ws,
            durations=durations,
            gates=gates,
            weights=weights_tuple,
            fades=fades,
        )

    return pools
