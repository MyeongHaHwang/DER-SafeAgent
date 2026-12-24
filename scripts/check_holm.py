"""Check the four Holm families in Supplementary Section S1 from a verification export.

    python scripts/check_holm.py outputs/verify/results.json

Reads closed-loop summaries only. This check does not rerun the simulations.
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path


def holm(values: list[float | None]) -> list[float | None]:
    """Retain every planned slot in the multiplier. Never assign a p to a missing test."""
    result = [None] * len(values)
    floor = 0.0
    for rank, (p, i) in enumerate(sorted((p, i) for i, p in enumerate(values) if p is not None)):
        if not 0 <= p <= 1:
            raise ValueError("invalid p-value")
        floor = min(1.0, max(floor, (len(values) - rank) * p))
        result[i] = floor
    return result


def mcnemar(a: int, b: int) -> float:
    """Two-sided exact test from paired discordant counts."""
    n = a + b
    tail = sum(math.comb(n, k) for k in range(min(a, b) + 1))
    return min(1.0, 2 * tail / 2**n)


def check(label: str, actual, expected) -> None:
    if actual != expected or isinstance(actual, bool):
        raise ValueError(f"{label}: expected {expected}, found {actual}")


def energy(loop: dict, contrast: str, n: int) -> float:
    row = loop["contrasts"][contrast + ", attack"]
    check(contrast + " pairs", row["n"], n)
    check(contrast + " sign-flip p", row["p"], row["p_complete_enumeration"])
    return row["p"]


def report(results: dict) -> list[tuple]:
    loops = results["closed_loops"]
    first, second = loops["first"], loops["second"]
    primary = "policy_llm - policy"
    gate = second["benign_control"]["policy_dupwarn - policy"]
    for key, expected in {"n": 96, "first": 0, "second": 38, "only_final": 0,
                          "only_comparator": 38, "both": 0, "neither": 58}.items():
        check(f"second loop benign gate {key}", gate[key], expected)
    gate_p = mcnemar(gate["only_final"], gate["only_comparator"])
    check("second loop benign gate p", gate["p_exact"], gate_p)

    # First-loop summary has margins only. Direct intervened in zero cases,
    # so overlap is necessarily zero and the discordant counts are identified.
    benign = first["benign_control"]
    for arm, k in (("direct", 0), ("policy", 22), ("policy_llm", 22)):
        check(f"first loop benign {arm} pairs", benign[arm]["n"], 48)
        check(f"first loop benign {arm} interventions", benign[arm]["k"], k)
    comparators = ("policy", "policy_llm")
    attacks = [energy(first, a + " - direct", 72) for a in comparators]
    interventions = [mcnemar(benign[a]["k"], benign["direct"]["k"]) for a in comparators]
    check("stored first-loop Holm p", first["p_holm_policy_against_direct"], holm(attacks)[0])

    # Expected adjusted values are the unrounded equivalents of the S1 figures.
    families = [
        ("L1 primary", ("Qwen vs Policy", "Llama vs Policy (unavailable)"),
         [energy(first, primary, 72), None], [1.0, None]),
        ("L2 primary", ("Qwen vs Policy", "Warning vs original gate"),
         [energy(second, primary, 144), gate_p], [1.0, 2**-36]),
        ("L1 secondary attack", ("Policy vs Direct", "Policy+LLM vs Direct"),
         attacks, [2**-12, 2**-12]),
        ("L1 secondary benign", ("Policy vs Direct", "Policy+LLM vs Direct"),
         interventions, [2**-20, 2**-20]),
    ]
    rows = []
    for family, labels, nominal, expected in families:
        adjusted = holm(nominal)
        for label, raw, adj, target in zip(labels, nominal, adjusted, expected, strict=True):
            check(f"{family} {label} adjusted p", adj, target)
            # A step-down correction can obscure a change to a raw p-value.
            if family == "L1 secondary attack":
                check(f"{family} {label} nominal p", raw, 2**-13)
            if "primary" in family and label == "Qwen vs Policy":
                check(f"{family} {label} nominal p", raw, 1.0)
            rows.append((family, label, raw, adj))
    return rows


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("results", type=Path, help="results.json from verify with the closed_loops section")
    args = parser.parse_args()
    try:
        rows = report(json.loads(args.results.read_text(encoding="utf-8")))
    except (OSError, KeyError, TypeError, ValueError) as exc:
        print(f"Holm check failed: {exc}", file=sys.stderr)
        return 1
    print(f"{'Family':<21} {'Comparison':<31} {'Nominal p':>17} {'Holm p':>17}")
    for family, label, raw, adj in rows:
        values = ["NA" if p is None else f"{p:.10g}" for p in (raw, adj)]
        print(f"{family:<21} {label:<31} {values[0]:>17} {values[1]:>17}")
    print("L1 Llama-3.1-8B weights were unavailable. The planned slot has no result.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
