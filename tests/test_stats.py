"""Exact tests and resampling, checked against independent calculations."""
from __future__ import annotations

import itertools
import math
from fractions import Fraction

import numpy as np
import pytest

from der_safeagent.evaluation import stats as S


def mcnemar_by_hand(b: int, c: int) -> float:
    return min(1.0, 2 * sum(math.comb(b + c, k) for k in range(min(b, c) + 1)) / 2 ** (b + c))


@pytest.mark.parametrize("b, c", [(82, 43), (81, 57), (73, 48), (14, 0), (1, 86), (0, 0), (1, 0), (5, 5)])
def test_exact_paired_test(b, c):
    assert S.mcnemar_exact(b, c) == pytest.approx(mcnemar_by_hand(b, c), rel=1e-9)
    assert S.mcnemar_exact(b, c) == S.mcnemar_exact(c, b)


@pytest.mark.parametrize("k, n", [(0, 70), (7, 70), (52, 70), (70, 70), (33, 360)])
def test_exact_limits_solve_the_binomial_equations(k, n):
    lo, hi = S.clopper_pearson(k, n)
    tail = lambda p, ks: sum(math.comb(n, i) * p ** i * (1 - p) ** (n - i) for i in ks)                 # noqa: E731
    assert lo == 0 if k == 0 else tail(lo, range(k, n + 1)) == pytest.approx(0.025, abs=1e-9)
    assert hi == 1 if k == n else tail(hi, range(0, k + 1)) == pytest.approx(0.025, abs=1e-9)


def test_limits_of_an_empty_sample_are_undefined():
    assert all(math.isnan(x) for x in S.clopper_pearson(0, 0))


def test_sign_flip_test_equals_complete_enumeration():
    d = [1.5, -0.2, 0.7, 0.0, 2.2, -1.1, 0.4]
    sums = [abs(sum(s * x for s, x in zip(signs, d))) for signs in itertools.product((1, -1), repeat=len(d))]
    assert S.signflip_exact(d)["p"] == pytest.approx(np.mean([s >= abs(sum(d)) - 1e-12 for s in sums]))
    assert S.signflip([0.0] * 72)["p"] == 1.0                                    # tied pairs are no evidence of equivalence, only of no difference


@pytest.mark.parametrize("seed", range(4))
def test_enumeration_by_halves_equals_enumeration_of_every_assignment(seed):
    d = [float(x) for x in np.random.default_rng(seed).integers(-6, 7, 13)] + [0.1, -0.3]                       # repeated values give many ties of sums
    whole = [sum(s * Fraction(x) for s, x in zip(signs, d)) for signs in itertools.product((1, -1), repeat=len(d))]
    observed = abs(sum(map(Fraction, d)))
    assert S.signflip_exact(d)["p"] == sum(abs(w) >= observed for w in whole) / len(whole)


def test_the_planned_rule_enumerates_up_to_22_pairs_and_draws_above():
    assert S.signflip([1.0] * 22) == {"p": 2 / 2**22, "n": 22, "nonzero": 22, "method": "complete enumeration"}
    many = S.signflip([1.0] * 31 + [0.0] * 5)
    assert many["extreme_draws"] == 0 and many["p"] == 1 / 200_001 and S.signflip_exact([1.0] * 31)["p"] == 2 / 2**31    # the smallest value that the draws can give


def test_small_differences_can_be_declared_ties():
    assert S.signflip([0.0005, -0.0004, 2.0], tie=0.001)["nonzero"] == 1


def test_monte_carlo_version_is_close_to_the_exact_one():
    d = np.random.default_rng(5).normal(0.4, 1.0, 18)
    assert S.signflip_monte_carlo(d)["p"] == pytest.approx(S.signflip_exact(d)["p"], abs=0.005)


def test_paired_cells_need_equal_lengths():
    assert S.paired_cells([1, 1, 0, 0], [1, 0, 1, 0]) == {"only_final": 1, "only_comparator": 1, "both": 1, "neither": 1}
    with pytest.raises(ValueError):
        S.paired_cells([1, 0], [1])


def test_the_bootstrap_is_reproducible_and_covers_the_estimate():
    d = np.random.default_rng(1).choice([-1.0, 0.0, 1.0], p=[0.1, 0.7, 0.2], size=(16, 8))
    first, second = S.block_bootstrap(d, blocks=10), S.block_bootstrap(d, blocks=10)
    assert first == second and first[0] <= d.mean() <= first[1]


def test_a_constant_difference_has_an_interval_of_zero_width():
    assert S.block_bootstrap(np.ones((4, 8)), blocks=2) == (1.0, 1.0)
    assert S.stratified_bootstrap([2.0] * 6, ["a", "b"] * 3, draws=50) == (2.0, 2.0)


def test_macro_f1_counts_a_prediction_outside_the_labels_as_a_miss():
    assert S.macro_f1(["a", "b"], ["a", "c"], ["a", "b"]) == pytest.approx(0.5)
    assert S.macro_f1(["a", "a"], ["a", "a"], ["a", "b"]) == 1.0                 # a class without cases is not averaged in


def test_holm_adjustment():
    assert S.holm([0.01, 0.04]) == [0.02, 0.04] and S.holm([0.9, 0.8]) == [1.0, 1.0]
