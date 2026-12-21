"""
1999 Matsumoto & Nishimura Mersenne Twister (`mt19937int.c`, `sgenrand(4357)`).

IMPORTANT: Retail Final Fantasy XI does NOT use the 2002 `init_genrand` routine
found in C++11 `std::mt19937(4357)` or Python `random.Random(4357)`. It uses the
original 1999 `mt19937int.c` two-16-bit-halves LCG `69069 * seed + 1`.
"""
from __future__ import annotations

from array import array

DEFAULT_SEED = 4357

_N = 624
_M = 397
_MATRIX_A = 0x9908B0DF
_UPPER_MASK = 0x80000000
_LOWER_MASK = 0x7FFFFFFF


def sgenrand_1999(seed: int = DEFAULT_SEED) -> list[int]:
    """Initialize the 624-word state vector using 1999 `mt19937int.c` `sgenrand`."""
    mt = [0] * _N
    s = seed & 0xFFFFFFFF
    for i in range(_N):
        mt[i] = s & 0xFFFF0000
        s = (69069 * s + 1) & 0xFFFFFFFF
        mt[i] |= (s & 0xFFFF0000) >> 16
        s = (69069 * s + 1) & 0xFFFFFFFF
    return mt


def build_stream(count: int, seed: int = DEFAULT_SEED) -> array:
    """
    Generate the first `count` uint32 draws from 1999 `MT19937(seed)` into a compact
    stdlib `array('I')` (~4.36 MB for the 1,142,667 draws covering all 76 pools).
    """
    mt = sgenrand_1999(seed)
    mag01 = (0, _MATRIX_A)
    out = array("I")
    full_blocks, rem = divmod(count, _N)

    for _ in range(full_blocks + (1 if rem else 0)):
        for kk in range(_N - _M):
            y = (mt[kk] & _UPPER_MASK) | (mt[kk + 1] & _LOWER_MASK)
            mt[kk] = mt[kk + _M] ^ (y >> 1) ^ mag01[y & 1]
        for kk in range(_N - _M, _N - 1):
            y = (mt[kk] & _UPPER_MASK) | (mt[kk + 1] & _LOWER_MASK)
            mt[kk] = mt[kk - 227] ^ (y >> 1) ^ mag01[y & 1]
        y = (mt[623] & _UPPER_MASK) | (mt[0] & _LOWER_MASK)
        mt[623] = mt[396] ^ (y >> 1) ^ mag01[y & 1]

        limit = _N if full_blocks > 0 else rem
        full_blocks -= 1
        block = [0] * limit
        for i in range(limit):
            y = mt[i]
            y ^= y >> 11
            y ^= (y << 7) & 0x9D2C5680
            y ^= (y << 15) & 0xEFC60000
            y ^= y >> 18
            block[i] = y & 0xFFFFFFFF
        out.extend(block)

    return out
