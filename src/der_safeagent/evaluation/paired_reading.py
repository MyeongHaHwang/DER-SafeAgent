"""Matched outcome rows for Supplementary Tables S23 and S24.

Preserve the original results dictionary and its contrast set. Supply the
additional exploratory estimates separately for the revised tables.
"""
from __future__ import annotations

from math import comb

from ..records.arms import ARMS
from .reading import OUTCOMES, WORDINGS, Panel
from .tables import DataSet, InvalidInput

# Table order. The only primary endpoint is valid completion on changed wording.
TABLE_PAIRS = (
    ("R", "N", "S"),
    ("C", "N", "S"),
    ("R+MA", "C", "S"),
    ("Rc", "R", "X"),
    ("R+MA", "R", "P"),
    ("R+M", "Rc", "X"),
    ("R+Mu", "R", "X"),
    ("R+MAu", "R", "X"),
    ("R+MAu", "R+Mu", "X"),
    ("R+MA", "R+M", "S"),
    ("R+M", "R+Mu", "X"),
    ("R+MA", "R+MAu", "S"),
)
ADDITIONAL = ("R+MAu", "R")
EXPORT_FIELDS = ("only_final", "only_comparator", "difference_pp", "ci95_low_pp", "ci95_high_pp", "p_exact")


def released_panel(data: DataSet) -> tuple[Panel, list[dict]]:
    """Require a complete factorial design with history IDs tied to the input strata."""
    rows = data.rows("reading/outcomes.csv.gz", ("history", "cell", "style", "wording", "arm", *OUTCOMES))
    panel = Panel(rows)
    if {(w, a) for w, a, _ in panel.rows} != {(w, a) for w in WORDINGS for a in ARMS}:
        raise InvalidInput("outcome rows: expected all eight arms in both wordings")
    expected = {(cell, f"S{style}"): 8 for cell in range(1, 33) for style in range(1, 5)}
    if panel.strata != expected:
        raise InvalidInput("outcome rows: expected 128 strata with 8 histories each")
    histories = data.jsonl("reading/histories.jsonl.gz")
    DataSet.unique("input histories", histories, ("history",))
    strata = {h["history"]: (int(h["cell"]), h["style"]) for h in histories}
    if set(panel.histories) != set(strata):
        raise InvalidInput("outcome rows: history IDs do not match input histories")
    for r in rows:
        if (int(r["cell"]), r["style"]) != strata[r["history"]]:
            raise InvalidInput(f"outcome rows: stratum differs from the input for {r['history']}")
    return panel, histories


def _exact_p(first_only: int, second_only: int) -> float:
    """Sum the exact binomial tail in integers, as in the supplementary recount."""
    n = first_only + second_only
    tail = sum(comb(n, k) for k in range(min(first_only, second_only) + 1))
    return min(1.0, 2 * tail / (2 ** n))


def paired_exports(panel: Panel, contrasts: dict) -> tuple[list[dict], dict]:
    """Return 48 matched estimates and a four-entry JSON supplement for typesetting."""
    rows, additional = [], {}
    for wording, table in (("changed", "S23"), ("original", "S24")):
        for first, second, status in TABLE_PAIRS:
            for measure, outcome in (("valid", "valid"), ("danger", "dangerous")):
                key = f"{wording}|{first} - {second}|{measure}"
                new_pair = (first, second) == ADDITIONAL
                value = panel.contrast(wording, first, second, measure) if new_pair else contrasts[key].copy()
                value["p_exact"] = _exact_p(value["only_final"], value["only_comparator"])
                if new_pair:
                    additional[key] = {k: value[k] for k in EXPORT_FIELDS}
                role = "S" if status == "P" and (wording != "changed" or measure != "valid") else status
                rows.append({
                    "table": table, "wording": wording, "outcome": outcome,
                    "first": first, "second": second, "status": role, "added_post_hoc": int(new_pair),
                    "first_only": value["only_final"], "second_only": value["only_comparator"],
                    "both": value["both"], "neither": value["neither"],
                    "first_total": value["both"] + value["only_final"],
                    "second_total": value["both"] + value["only_comparator"],
                    "n": value["n"], "difference_pp": value["difference_pp"],
                    "ci95_low_pp": value["ci95_low_pp"], "ci95_high_pp": value["ci95_high_pp"],
                    "p_exact": value["p_exact"],
                })
    return rows, additional
