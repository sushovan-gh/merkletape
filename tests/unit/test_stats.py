"""Interval formulas checked against published reference values.

Wilson single-proportion intervals: Newcombe RG (1998), "Two-sided confidence intervals for the
single proportion: comparison of seven methods", Statistics in Medicine 17:857-872, Table I.
Newcombe hybrid score intervals for a difference: Newcombe RG (1998), "Interval estimation for
the difference between independent proportions: comparison of eleven methods", Statistics in
Medicine 17:873-890, Table II (method 10).
"""

from __future__ import annotations

import math

import pytest

from merkletape.chaos.stats import (
    Z95,
    bootstrap,
    holm,
    newcombe_diff,
    paired_ratio_bootstrap,
    percentile,
    ratio_of_means,
    wilson,
)


@pytest.mark.parametrize(("s", "n", "low", "high"), [
    (81, 263, 0.2553, 0.3662),
    (15, 148, 0.0624, 0.1605),
    (0, 20, 0.0000, 0.1611),
    (1, 29, 0.0061, 0.1718),
])
def test_wilson_matches_newcombe_table_1(s: int, n: int, low: float, high: float) -> None:
    w = wilson(s, n)
    assert w is not None
    assert (round(w.low, 4), round(w.high, 4)) == (low, high)
    assert w.estimate == s / n


@pytest.mark.parametrize(("a", "low", "high"), [
    ((56, 70, 48, 80), 0.0524, 0.3339),
    ((9, 10, 3, 10), 0.1705, 0.8090),
    ((5, 56, 0, 29), -0.0381, 0.1926),
    ((0, 10, 0, 20), -0.1611, 0.2775),
    ((0, 10, 0, 10), -0.2775, 0.2775),
    ((10, 10, 0, 20), 0.6791, 1.0000),
    ((10, 10, 0, 10), 0.6075, 1.0000),
])
def test_newcombe_matches_table_2(a: tuple[int, int, int, int], low: float, high: float) -> None:
    d = newcombe_diff(*a)
    assert d is not None
    assert (round(d.low, 4), round(d.high, 4)) == (low, high)


def test_wilson_closed_form_independent_recomputation() -> None:
    # Score-test inversion: the bounds solve (p - x)^2 = z^2 x (1 - x) / n.
    for s, n in [(3, 17), (40, 41), (12, 12)]:
        w = wilson(s, n)
        assert w is not None
        p = s / n
        for x in (w.low, w.high):
            if 0 < x < 1:
                assert math.isclose((p - x) ** 2, Z95**2 * x * (1 - x) / n, rel_tol=1e-9)


def test_degenerate_inputs() -> None:
    assert wilson(0, 0) is None
    assert newcombe_diff(1, 0, 1, 2) is None
    with pytest.raises(ValueError):
        wilson(3, 2)
    assert ratio_of_means([1, 2], [0, 0]) is None
    assert paired_ratio_bootstrap([1, 1], [0, 0]) is None


def test_bootstrap_is_deterministic_given_the_seed() -> None:
    fault = [3, 4, 2, 5, 3, 3, 6, 2, 4, 3]
    control = [2, 2, 2, 3, 2, 2, 2, 2, 3, 2]
    a = paired_ratio_bootstrap(fault, control, resamples=2000, seed=11)
    b = paired_ratio_bootstrap(fault, control, resamples=2000, seed=11)
    c = paired_ratio_bootstrap(fault, control, resamples=2000, seed=12)
    assert a == b and a is not None and c is not None
    mean_idx = lambda idx: sum(idx) / len(idx)  # noqa: E731
    assert bootstrap(mean_idx, 50, resamples=200, seed=1) != bootstrap(
        mean_idx, 50, resamples=200, seed=2
    )
    assert a.estimate == pytest.approx(35 / 22)
    assert a.low <= a.estimate <= a.high


def test_bootstrap_percentiles() -> None:
    assert percentile([1.0, 2.0, 3.0, 4.0], 0.5) == 2.5
    assert percentile([5.0], 0.975) == 5.0
    res = bootstrap(lambda idx: 1.0, 5, resamples=10, seed=0)
    assert res == (1.0, 1.0, 10)
    assert bootstrap(lambda idx: None, 5, resamples=10, seed=0) is None


def test_holm() -> None:
    assert holm([0.01, 0.04, 0.03]) == pytest.approx([0.03, 0.06, 0.06])
    assert holm([]) == []
