"""Exact tests and resampling used in the study."""
from __future__ import annotations

import math
from bisect import bisect_left, bisect_right
from fractions import Fraction
from functools import lru_cache
from typing import Iterable, Sequence

import numpy as np
from scipy import stats

TIE = 1e-9


def clopper_pearson(k: int, n: int, alpha: float = 0.05) -> tuple[float, float]:
    """Exact binomial confidence limits."""
    if n == 0:
        return float("nan"), float("nan")
    lo = 0.0 if k == 0 else float(stats.beta.ppf(alpha / 2, k, n - k + 1))
    hi = 1.0 if k == n else float(stats.beta.ppf(1 - alpha / 2, k + 1, n - k))
    return lo, hi


def mcnemar_exact(b: int, c: int) -> float:
    """Exact two-sided McNemar test on the discordant counts."""
    if b + c == 0:
        return 1.0
    return float(min(1.0, 2 * stats.binom.cdf(min(b, c), b + c, 0.5)))


def holm(p_values: Sequence[float]) -> list[float]:
    order = sorted(range(len(p_values)), key=lambda i: p_values[i])
    adjusted, running = [0.0] * len(p_values), 0.0
    for rank, i in enumerate(order):
        running = max(running, (len(p_values) - rank) * p_values[i])
        adjusted[i] = min(1.0, running)
    return adjusted


def paired_cells(final: Sequence[bool], comparator: Sequence[bool]) -> dict[str, int]:
    """Four cells of a paired binary comparison."""
    if len(final) != len(comparator):
        raise ValueError("paired comparison needs equally long sequences")
    f, c = np.asarray(final, bool), np.asarray(comparator, bool)
    return {"only_final": int((f & ~c).sum()), "only_comparator": int((~f & c).sum()), "both": int((f & c).sum()),
            "neither": int((~f & ~c).sum())}


def signflip_exact(diff: Iterable[float], tie: float = TIE) -> dict:
    """Two-sided paired sign-flip test on the mean by complete enumeration of all sign assignments.

    Differences of at most ``tie`` in absolute value are ties and take no part. The sums are integers after scaling, so that
    no assignment is miscounted by rounding. The assignments are split into two halves whose sums are combined by
    bisection; 2**k assignments cost about 2**(k/2) steps."""
    d = [float(x) for x in diff]
    nz = [Fraction(x) for x in d if abs(x) > tie]
    k = len(nz)
    if k == 0:
        return {"p": 1.0, "n": len(d), "nonzero": 0, "method": "all differences are ties"}
    if k > 44:
        raise ValueError(f"{k} non-zero differences: complete enumeration is not feasible")
    scale = math.lcm(*(x.denominator for x in nz))
    values = [int(x * scale) for x in nz]
    observed = abs(sum(values))

    def sums(part: list[int]) -> list[int]:
        out = [0]
        for a in part:
            out = [s + a for s in out] + [s - a for s in out]
        return out

    left, right = sums(values[: k // 2]), sorted(sums(values[k // 2:]))
    # |t + u| >= observed  <=>  u >= observed - t  or  u <= -observed - t; observed is positive here unless the sum is zero
    extreme = 2**k if observed == 0 else sum(len(right) - bisect_left(right, observed - t) + bisect_right(right, -observed - t) for t in left)
    return {"p": extreme / 2**k, "n": len(d), "nonzero": k, "method": "complete enumeration"}


def signflip_monte_carlo(diff: Iterable[float], draws: int = 200_000, seed: int = 20261217, tie: float = TIE) -> dict:
    """The same test with random sign assignments; the observed assignment is counted as one of the draws."""
    d = np.asarray(list(diff), float)
    nz = np.abs(d[np.abs(d) > tie])
    observed = abs(float(d.sum()))
    signs = np.random.default_rng(seed).choice([-1.0, 1.0], size=(draws, len(nz)))
    extreme = int(np.sum(np.abs((signs * nz).sum(axis=1)) >= observed - TIE))
    return {"p": (extreme + 1) / (draws + 1), "n": len(d), "nonzero": len(nz), "extreme_draws": extreme, "method": f"Monte Carlo, {draws} draws"}


def signflip(diff: Iterable[float], tie: float = TIE) -> dict:
    """The rule fixed before the closed loops were run: complete enumeration up to 22 non-zero pairs, 200,000 draws above."""
    d = list(diff)
    return signflip_exact(d, tie) if sum(abs(x) > tie for x in d) <= 22 else signflip_monte_carlo(d, tie=tie)


def stratified_bootstrap(diff: Iterable[float], strata: Sequence, draws: int = 10_000, seed: int = 20261217,
                         alpha: float = 0.05) -> tuple[float, float]:
    """Percentile interval of the mean paired difference, resampling within each stratum."""
    d, s = np.asarray(list(diff), float), np.asarray(list(strata))
    rng, total = np.random.default_rng(seed), np.zeros(draws)
    for label in sorted(set(s.tolist())):
        x = d[s == label]
        total += x[rng.integers(0, len(x), size=(draws, len(x)))].sum(axis=1)
    m = total / len(d)
    return float(np.quantile(m, alpha / 2)), float(np.quantile(m, 1 - alpha / 2))


@lru_cache(maxsize=2)
def _resampling_counts(n_strata: int, n_hist: int, blocks: int, per_block: int, seed: int) -> np.ndarray:
    """How often each history is drawn in each resample; shape (resamples, strata, histories)."""
    rng = np.random.default_rng(seed)
    out = np.zeros((blocks * per_block, n_strata, n_hist), dtype=np.uint8)
    for b in range(blocks):
        idx = rng.integers(0, n_hist, (per_block, n_strata, n_hist))
        for h in range(n_hist):
            out[b * per_block:(b + 1) * per_block, :, h] = (idx == h).sum(axis=2)
    return out


def block_bootstrap(diff: np.ndarray, blocks: int = 100, per_block: int = 200, seed: int = 192706) -> tuple[float, float]:
    """Percentile interval used for the reading task. ``diff`` has shape (strata, histories per stratum); histories are
    resampled within strata. The draw order (blocks of 200) is part of the definition, because it fixes the interval."""
    counts = _resampling_counts(*diff.shape, blocks, per_block, seed)
    means = np.tensordot(counts, diff.astype(float), axes=([1, 2], [0, 1])) / diff.size
    lo, hi = np.percentile(means, [2.5, 97.5])
    return float(lo), float(hi)


def multinomial_bootstrap(diff: np.ndarray, draws: int = 20_000, seed: int = 261219) -> tuple[float, float]:
    """Percentile interval of the second reading study: multinomial resampling counts per cell, cells in ascending order."""
    n_cells, per_cell = diff.shape
    rng = np.random.default_rng(seed)
    sums = np.zeros(draws)
    for c in range(n_cells):
        sums += rng.multinomial(per_cell, [1.0 / per_cell] * per_cell, size=draws) @ diff[c].astype(float)
    lo, hi = np.quantile(sums / diff.size, [0.025, 0.975])
    return float(lo), float(hi)


def bootstrap_macro_f1(truth: Sequence[str], predictions: dict[str, Sequence[str]], strata: Sequence, labels: Sequence[str], draws: int, rng) -> dict[str, np.ndarray]:
    """Resampled macro F1 of several classifiers on the same resamples. Configurations are resampled within strata, the
    strata taken in the order of their first appearance in ``strata``."""
    y, members = np.asarray(truth), {}
    for i, g in enumerate(strata):
        members.setdefault(g, []).append(i)
    groups = [np.asarray(v) for v in members.values()]
    index = np.stack([np.concatenate([rng.choice(g, size=len(g), replace=True) for g in groups]) for _ in range(draws)])
    out = {}
    for name, p in predictions.items():
        p, total, present = np.asarray(p), np.zeros(draws), np.zeros(draws)
        for label in labels:
            t_, p_ = (y == label)[index], (p == label)[index]
            tp, support, predicted = (t_ & p_).sum(axis=1), t_.sum(axis=1), p_.sum(axis=1)
            total += np.where(support > 0, 2 * tp / np.maximum(support + predicted, 1), 0.0)
            present += support > 0
        out[name] = total / present
    return out


def percentile(values: Sequence[float], q: float) -> float:
    """Linear-interpolation percentile."""
    return float(np.percentile(np.asarray(values, float), q))


def macro_f1(truth: Sequence[str], predicted: Sequence[str], labels: Sequence[str]) -> float:
    """Unweighted mean F1 over ``labels``; a prediction outside the labels counts as a miss."""
    scores = []
    for label in labels:
        tp = sum(t == label and p == label for t, p in zip(truth, predicted))
        fp = sum(t != label and p == label for t, p in zip(truth, predicted))
        fn = sum(t == label and p != label for t, p in zip(truth, predicted))
        if tp + fn:
            scores.append(2 * tp / (2 * tp + fp + fn))
    return math.fsum(scores) / len(scores)
