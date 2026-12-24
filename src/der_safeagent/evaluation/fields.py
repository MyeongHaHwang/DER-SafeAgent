"""Field-level reading of the released records: time windows and equipment scopes against the stated facts.

Counted per record and wording: whether the rule readings N and R give the stated window and scope, how often R marks
a group as not interpreted, and what verified adoption takes from the recorded model answers.
"""
from __future__ import annotations

from collections import Counter

from ..records import extract as X
from ..records import structure as SG
from ..records.arms import ARMS, Reader, Rules, StoredGenerations
from .reading import WORDINGS, load_generations
from .replay_response import parallel
from .tables import DataSet


def _window(row: dict):
    return row.get("start"), row.get("end"), int(row.get("day_offset") or 0)


def _scope(row: dict):
    """Included and excluded units. Whether a reading also says that the scope is *not stated* is not compared."""
    refs = row.get("refs")
    return None if not refs else frozenset(refs), frozenset(row.get("exclude") or ())


def _count(task) -> Counter:
    directory, histories, wording = task
    data = DataSet(directory)
    rules = Rules(data.json("reading/lexicon.json"))
    reader = Reader(ARMS["R+MA"], rules, StoredGenerations(load_generations(data, wording)))
    c = Counter()
    for h in histories:
        ctx = {"feeder": h["feeder"], "sig_kind": h["signature"]["kind"], "rated_kw": None, "date": h["date"]}
        adopted_here = 0
        for r in h["records"]:
            text, facts = r["text"][wording], r["facts"]
            c["records"] += 1
            n_row = X.read_rule(text, ctx, rules.known, 5, 0.0)[0]
            r_row, _, analysis, _, _ = rules.read("R", text, ctx)
            final, trace = reader.read({"text": text}, ctx, "T")
            for name, get, bundle in (("window", _window, "W"), ("scope", _scope, "S")):
                truth, open_ = get(facts), analysis[bundle]["state"] == SG.UNPARSED
                c[f"{name}_right_N"] += get(n_row) == truth
                c[f"{name}_right_R"] += get(r_row) == truth
                c[f"{name}_right_R+MA"] += get(final) == truth
                c[f"{name}_wrong_R"] += get(r_row) != truth
                c[f"{name}_marked_not_interpreted"] += open_
                c[f"{name}_wrong_R_and_not_marked"] += get(r_row) != truth and not open_
                if trace.get("adopted", {}).get(bundle):
                    c[f"{name}_adopted"] += 1
                    c[f"{name}_adopted_right"] += get(final) == truth
                    adopted_here += 1
                elif open_ and trace.get("bundles"):
                    c[f"{name}_marked_and_refused"] += 1
                    c[f"{name}_refused: {trace['bundles'][bundle]['reason']}"] += 1
        c["histories_with_an_adoption"] += adopted_here > 0
    return c


def field_readings(data: DataSet, workers: int | None = None, directory: str | None = None) -> dict:
    histories = data.jsonl("reading/histories.jsonl.gz")
    size = max(1, len(histories) // 32)
    out = {}
    for w in WORDINGS:
        total = Counter()
        for c in parallel(_count, [(directory, histories[i:i + size], w) for i in range(0, len(histories), size)], workers):
            total.update(c)
        out[w] = {k: total[k] for k in sorted(total)}
    return out
