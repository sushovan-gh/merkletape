"""Interval estimates for paired fault-injection experiments (docs/architecture.md 4.3).

* Wilson score interval for a proportion (Wilson 1927).
* Newcombe's hybrid score interval for a difference of independent proportions (Newcombe 1998,
  method 10), built from the two Wilson intervals.
* Seeded percentile bootstrap for ratios such as retry amplification (deterministic given seed).
* Holm step-down adjustment for families of p-values.
"""

from __future__ import annotations

import math
import random
from collections.abc import Callable, Sequence
from dataclasses import dataclass

#: Two-sided 95% standard normal quantile.
Z95 = 1.959963984540054


@dataclass(frozen=True)
class Interval:
    estimate: float
    low: float
    high: float

    def to_dict(self) -> dict[str, float]:
        return {"estimate": self.estimate, "low": self.low, "high": self.high}


def wilson(successes: int, n: int, z: float = Z95) -> Interval | None:
    """Wilson score interval; None when n == 0."""
    if n <= 0:
        return None
    if not 0 <= successes <= n:
        raise ValueError("successes must be within 0..n")
    p = successes / n
    z2 = z * z
    denom = 1 + z2 / n
    center = (p + z2 / (2 * n)) / denom
    half = z * math.sqrt(p * (1 - p) / n + z2 / (4 * n * n)) / denom
    return Interval(p, max(0.0, center - half), min(1.0, center + half))


def newcombe_diff(s1: int, n1: int, s2: int, n2: int, z: float = Z95) -> Interval | None:
    """Newcombe hybrid score interval for p1 - p2; None when either n is 0."""
    a, b = wilson(s1, n1, z), wilson(s2, n2, z)
    if a is None or b is None:
        return None
    d = a.estimate - b.estimate
    low = d - math.sqrt((a.estimate - a.low) ** 2 + (b.high - b.estimate) ** 2)
    high = d + math.sqrt((a.high - a.estimate) ** 2 + (b.estimate - b.low) ** 2)
    return Interval(d, max(-1.0, low), min(1.0, high))


def percentile(sorted_values: Sequence[float], q: float) -> float:
    """Linear-interpolation percentile (type 7) of already sorted values."""
    if not sorted_values:
        raise ValueError("no values")
    pos = (len(sorted_values) - 1) * q
    lo = math.floor(pos)
    hi = min(lo + 1, len(sorted_values) - 1)
    return sorted_values[lo] + (sorted_values[hi] - sorted_values[lo]) * (pos - lo)


def ratio_of_means(xs: Sequence[float], ys: Sequence[float]) -> float | None:
    if not xs or not ys:
        return None
    my = sum(ys) / len(ys)
    if my == 0:
        return None
    return (sum(xs) / len(xs)) / my


def bootstrap(
    statistic: Callable[[Sequence[int]], float | None],
    n: int,
    *,
    resamples: int = 10_000,
    seed: int = 0,
    alpha: float = 0.05,
) -> tuple[float, float, int] | None:
    """Percentile bootstrap over index resamples of 0..n-1 (seeded, so fully deterministic).

    Returns (low, high, used) where used counts resamples with a defined statistic, or None.
    """
    if n <= 0 or resamples <= 0:
        return None
    rng = random.Random(seed)
    values = []
    for _ in range(resamples):
        idx = [rng.randrange(n) for _ in range(n)]
        v = statistic(idx)
        if v is not None:
            values.append(v)
    if not values:
        return None
    values.sort()
    return percentile(values, alpha / 2), percentile(values, 1 - alpha / 2), len(values)


def paired_ratio_bootstrap(
    fault: Sequence[float],
    control: Sequence[float],
    *,
    resamples: int = 10_000,
    seed: int = 0,
) -> Interval | None:
    """Ratio of means fault/control with a paired (by trial index) percentile bootstrap CI."""
    n = min(len(fault), len(control))
    point = ratio_of_means(fault[:n], control[:n])
    if point is None:
        return None

    def stat(idx: Sequence[int]) -> float | None:
        return ratio_of_means([fault[i] for i in idx], [control[i] for i in idx])

    ci = bootstrap(stat, n, resamples=resamples, seed=seed)
    if ci is None:
        return None
    return Interval(point, ci[0], ci[1])


def holm(pvalues: Sequence[float]) -> list[float]:
    """Holm step-down adjusted p-values (same order as the input)."""
    m = len(pvalues)
    order = sorted(range(m), key=lambda i: pvalues[i])
    adjusted = [0.0] * m
    running = 0.0
    for rank, i in enumerate(order):
        running = max(running, min(1.0, (m - rank) * pvalues[i]))
        adjusted[i] = running
    return adjusted
