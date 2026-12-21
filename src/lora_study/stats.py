"""Small-sample statistics for seed-level results (95% t-intervals, paired differences,
exact McNemar test). Implemented from first principles to avoid a SciPy dependency."""

from __future__ import annotations

import math
from collections.abc import Sequence

# Two-sided 95% critical values of Student's t for df = 1..30.
_T95 = [
    12.706, 4.303, 3.182, 2.776, 2.571, 2.447, 2.365, 2.306, 2.262, 2.228,
    2.201, 2.179, 2.160, 2.145, 2.131, 2.120, 2.110, 2.101, 2.093, 2.086,
    2.080, 2.074, 2.069, 2.064, 2.060, 2.056, 2.052, 2.048, 2.045, 2.042,
]  # fmt: skip


def t_critical_95(df: int) -> float:
    if df < 1:
        raise ValueError("need at least 2 observations for an interval")
    return _T95[df - 1] if df <= len(_T95) else 1.96


def mean_ci(values: Sequence[float]) -> tuple[float, float]:
    """``(mean, half_width)`` of the 95% t-interval; half-width is NaN for a single value."""
    n = len(values)
    if n == 0:
        return (math.nan, math.nan)
    mean = sum(values) / n
    if n == 1:
        return (mean, math.nan)
    var = sum((v - mean) ** 2 for v in values) / (n - 1)
    return (mean, t_critical_95(n - 1) * math.sqrt(var / n))


def paired_difference(a: dict[int, float], b: dict[int, float]) -> tuple[float, float, int]:
    """Mean of ``a - b`` over shared seeds with its 95% half-width and the number of pairs.

    Pairing is by seed: runs with the same seed share the data order and classifier-head
    initialisation, so the paired interval is tighter and fairer than comparing two means.
    """
    seeds = sorted(set(a) & set(b))
    mean, half = mean_ci([a[s] - b[s] for s in seeds])
    return mean, half, len(seeds)


def mcnemar_exact(b: int, c: int) -> float:
    """Two-sided exact McNemar p-value; ``b``/``c`` count documents only A / only B got right."""
    n = b + c
    if n == 0:
        return 1.0
    k = min(b, c)
    tail = sum(math.comb(n, i) for i in range(k + 1)) / 2**n
    return min(1.0, 2 * tail)


def format_ci(mean: float, half: float, digits: int = 3) -> str:
    if math.isnan(mean):
        return "n/a"
    if math.isnan(half):
        return f"{mean:.{digits}f}"
    return f"{mean:.{digits}f} ± {half:.{digits}f}"
