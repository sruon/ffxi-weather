"""
Vana'diel calendar clock and IEEE-754 binary32 `2.4f` (`0x4019999A`) Unix conversion.

Both the retail FFXI server and client divide elapsed Unix seconds since
`2002-01-01 00:00:00 JST` (`1009810800`) by the 32-bit float literal `2.4f`
(`5,033,165 / 2,097,152 = 2.400000095367431640625` Earth seconds per Vana'diel minute),
producing a +1.254 s/year drift relative to an exact `2.4` clock (~31.2 s by late 2026).
"""
from __future__ import annotations

import math
import struct

EPOCH_JST_2002 = 1_009_810_800
VANA_SEC_PER_MIN_F32: float = struct.unpack("<f", struct.pack("<f", 2.4))[0]
MINUTES_PER_DAY = 1_440
DAYS_PER_YEAR = 360
YEARS_PER_CYCLE = 6
CYCLE_DAYS = DAYS_PER_YEAR * YEARS_PER_CYCLE          # 2,160 Vana'diel days
CYCLE_MINUTES = CYCLE_DAYS * MINUTES_PER_DAY          # 3,110,400 Vana'diel minutes


def unix_to_vana_minute(unix_ts: float) -> int:
    """Convert a Unix timestamp (seconds) to absolute Vana'diel minutes since 2002-01-01 JST."""
    return math.floor((unix_ts - EPOCH_JST_2002) / VANA_SEC_PER_MIN_F32)


def unix_to_cycle_minute(unix_ts: float) -> tuple[int, int]:
    """Return `(cycle_index, cycle_minute_t)` where `0 <= cycle_minute_t < 3,110,400`."""
    abs_min = unix_to_vana_minute(unix_ts)
    return divmod(abs_min, CYCLE_MINUTES)


def cycle_minute_to_unix(cycle_index: int, cycle_minute: int) -> float:
    """Return the exact Earth Unix timestamp when `(cycle_index, cycle_minute)` begins."""
    abs_min = cycle_index * CYCLE_MINUTES + cycle_minute
    return EPOCH_JST_2002 + abs_min * VANA_SEC_PER_MIN_F32


def format_vana_time(cycle_minute: int) -> str:
    """Format a cycle minute `0..3,110,399` as `Y<1..6>-M<01..12>-D<01..30> HH:MM`."""
    total_days, m_of_day = divmod(cycle_minute, MINUTES_PER_DAY)
    yr, day_of_year = divmod(total_days, DAYS_PER_YEAR)
    month, day = divmod(day_of_year, 30)
    hh, mm = divmod(m_of_day, 60)
    return f"Y{yr + 1}-{month + 1:02d}-{day + 1:02d} {hh:02d}:{mm:02d} (day {total_days:04d})"
