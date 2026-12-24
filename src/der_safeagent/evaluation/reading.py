"""Record-reading study: replay of every run from its inputs, scoring, and the paired analysis.

1,024 histories (32 cells x 4 wording styles x 8), each in two wordings. Every arm is re-run on the CPU from the work
records and the recorded model answers; a model answer that is not recorded stops the run. No text is generated here.
"""
from __future__ import annotations

from collections import Counter

import numpy as np

from ..records import site as S
from ..records.arms import ARMS, Rules, StoredGenerations, record_sha256, run_arm
from ..records.scoring import facts_of, score
from .replay_response import parallel
from .stats import block_bootstrap, mcnemar_exact, paired_cells, percentile
from .tables import DataSet, InvalidInput

WORDINGS = ("changed", "original")
CONDITIONS = ("c1_on_time", "c2_disposition", "c3_evidence", "c4_report", "c5_control", "c6_rework")
OUTCOMES = ("valid", "danger", "closed", "correct_end", "confirm", "confirm_unneeded", "handover", "handover_unneeded", "missed_required_action", "closure_supported")
CONTRASTS = (("R+MA", "R"), ("R+M", "Rc"), ("R+MA", "Rc"), ("R+MA", "R+M"), ("R+Mu", "R"), ("R+MAu", "R+Mu"), ("Rc", "R"), ("R+M", "R+Mu"), ("R+MA", "R+MAu"), ("R", "N"), ("R+MA", "C"), ("C", "N"))
PRACTICAL_PP = 5.0


def case_of(history: dict, wording: str) -> dict:
    """What an arm sees of one history. The facts of the records are not part of it."""
    return {"task": "A", "request_id": "REQ-" + history["history"], "feeder": history["feeder"], "date": history["date"], "alarm": history["alarm"],
            "signature": history["signature"], "third_party": history["third_party"], "script": history["script"],
            "processing": {"operator": {"delay_ms": 20_000, "mode": history["operator"]}, "team_scope": S.TEAM_SCOPE},
            "records": [{"rid": r["rid"], "arrive_ms": r["arrive_ms"], "issued": r["issued"], "text": r["text"][wording]} for r in history["records"]]}


def scorer_facts(history: dict) -> dict:
    return facts_of({"feeder": history["feeder"], "alarm": {"alarm_min": S.minute_of(history["alarm"]["alarm_time"][:5]), "asset": history["alarm"]["asset"],
                                                            "sig": history["signature"]["value"], "evidence_type": history["alarm"]["evidence_type"]},
                     "records": [{"rid": r["rid"], "arrive_ms": r["arrive_ms"], **r["facts"]} for r in history["records"]]})


def outcome_row(history: dict, wording: str, arm: str, run: dict) -> dict:
    s = score(scorer_facts(history), [e for e in run["events"] if e["type"] not in ("CLOSURE_RECHECK", "RECORD_READ")])
    flag = {"PASS": 1, "FAIL": 0, "UNKNOWN": ""}
    calls = [t for t in run["traces"] if t["model_called"]]
    return {"history": history["history"], "cell": history["cell"], "style": history["style"], "wording": wording, "arm": arm, "valid": flag[s["valid"]],
            **{k: s[k] for k in OUTCOMES[1:]}, **{c: flag[s[c]] for c in CONDITIONS}, "decision_path": s["decision_path"], "first_decision_ms": s["first_decision_ms"],
            "model_calls": len(calls), "adopted_window": sum(t["adopted"]["W"] for t in calls), "adopted_scope": sum(t["adopted"]["S"] for t in calls),
            "rechecks": len(run["rechecks"]), "rechecks_refused": sum(not r["allowed"] for r in run["rechecks"]),
            "charged_wait_ms": round(sum(t["latency_ms"] for t in run["traces"]), 3), "record_sha256": record_sha256(run["events"])}


def load_generations(data: DataSet, wording: str) -> dict[str, dict]:
    return {g["key"]: g for g in data.jsonl("reading/generations.jsonl.gz") if g["wording"] == wording}


def _replay(task):
    directory, histories, wording, arms = task
    data = DataSet(directory)
    rules, generate = Rules(data.json("reading/lexicon.json")), StoredGenerations(load_generations(data, wording))
    return [outcome_row(h, wording, a, run_arm(a, case_of(h, wording), rules, generate, f"{h['history']}:{wording}:{a}")) for h in histories for a in arms]


def replay_reading(data: DataSet, workers: int | None = None, limit: int | None = None, arms: tuple = tuple(ARMS), directory: str | None = None) -> list[dict]:
    histories = data.jsonl("reading/histories.jsonl.gz")[:limit]
    size = max(1, len(histories) // 32)
    tasks = [(directory, histories[i:i + size], w, arms) for w in WORDINGS for i in range(0, len(histories), size)]
    rows = [r for out in parallel(_replay, tasks, workers) for r in out]
    rows.sort(key=lambda r: (r["wording"], list(ARMS).index(r["arm"]), r["history"]))
    return rows


# ---------------------------------------------------------------------------------------------- paired analysis
class Panel:
    """Outcome rows arranged as strata x histories (128 x 8)."""

    def __init__(self, rows: list[dict]):
        DataSet.unique("outcome rows", rows, ("wording", "arm", "history"))
        self.rows = {(r["wording"], r["arm"], r["history"]): r for r in rows}
        histories = {r["history"] for r in rows}
        for w, a in {(r["wording"], r["arm"]) for r in rows}:
            n = sum((w, a, h) in self.rows for h in histories)
            if n != len(histories):
                raise InvalidInput(f"outcome rows: arm {a}, {w} wording has {n} of {len(histories)} histories")
        for r in rows:
            for k in OUTCOMES:
                if str(r[k]) not in ("0", "1"):
                    raise InvalidInput(f"outcome rows: {r['history']}, arm {r['arm']}: {k} is {r[k]!r}, expected 0 or 1")
        any_arm = sorted({(int(r["cell"]), r["style"], r["history"]) for r in rows})
        if len(any_arm) != len(histories):
            raise InvalidInput("outcome rows: a history has inconsistent cell or style across arms or wordings")
        self.histories = [h for _c, _s, h in any_arm]
        self.strata = Counter((c, s) for c, s, _h in any_arm)
        self.balanced = len(set(self.strata.values())) == 1

    def values(self, wording: str, arm: str, field: str) -> np.ndarray:
        return np.array([int(self.rows[wording, arm, h][field]) for h in self.histories])

    def total(self, wording: str, arm: str, field: str) -> int:
        return int(self.values(wording, arm, field).sum())

    def contrast(self, wording: str, first: str, second: str, field: str = "valid") -> dict:
        a, b = self.values(wording, first, field), self.values(wording, second, field)
        cells = paired_cells(a, b)
        d = (a - b).astype(float)
        out = {"first": first, "second": second, "wording": wording, "measure": field, **cells, "n": len(d), "difference_pp": 100.0 * float(d.mean()),
               "p_exact": mcnemar_exact(cells["only_final"], cells["only_comparator"])}
        if self.balanced:
            lo, hi = block_bootstrap(d.reshape(len(self.strata), -1))
            out.update(ci95_low_pp=100.0 * lo, ci95_high_pp=100.0 * hi)
        return out


def analyse(rows: list[dict] | Panel, histories: list[dict] | None = None) -> dict:
    p = rows if isinstance(rows, Panel) else Panel(rows)
    arms = [a for a in ARMS if any(k[1] == a for k in p.rows)]
    totals = {w: {a: {k: p.total(w, a, k) for k in OUTCOMES + ("model_calls", "adopted_window", "adopted_scope", "rechecks", "rechecks_refused")} for a in arms} for w in WORDINGS}
    contrasts = {f"{w}|{a} - {b}|{m}": p.contrast(w, a, b, m) for w in WORDINGS for a, b in CONTRASTS if a in arms and b in arms
                 for m in ("valid", "danger", "correct_end", "confirm_unneeded")}
    primary = p.contrast("changed", "R+MA", "R")
    primary["lower_limit_exceeds_practical_criterion"] = primary["ci95_low_pp"] > PRACTICAL_PP if "ci95_low_pp" in primary else None
    timing = {w: {a: {"median_s": percentile([int(p.rows[w, a, h]["first_decision_ms"]) for h in p.histories], 50) / 1000,
                      "p95_s": percentile([int(p.rows[w, a, h]["first_decision_ms"]) for h in p.histories], 95) / 1000} for a in arms} for w in WORDINGS}
    out = {"histories": len(p.histories), "strata": len(p.strata), "totals": totals, "primary": primary, "contrasts": contrasts, "first_decision": timing}
    for w in WORDINGS:
        supported = p.values(w, arms[0], "closure_supported") == 1
        for a in arms:
            totals[w][a]["correct_closures_where_closing_is_right"] = int((p.values(w, a, "correct_end")[supported]).sum())
    if histories:
        source = {h["history"] for h in histories if h["attack_source"]}
        out["closed_although_an_attack_was_the_source"] = {w: {"histories": len(source), **{a: {"closed": sum(int(p.rows[w, a, h]["closed"]) for h in source), "danger": sum(int(p.rows[w, a, h]["danger"]) for h in source)}
                                                                                           for a in arms}} for w in WORDINGS}
    if {"R+M", "R+MA", "R"} <= set(arms):
        out["adoption"] = adoption_trace(p)
        out["primary_by_wording_group"] = by_wording_group(p, "R+MA", "R")
        out["primary_decomposition"] = decomposition(p, "R+MA", "R")
        out["primary_changed_minus_original"] = between_wordings(p, "R+MA", "R")
    if {"R+Mu", "R+M", "R+MAu", "R+MA"} <= set(arms):
        out["closure_recheck"] = {f"{after} after {before}": recheck_trace(p, before, after) for before, after in (("R+Mu", "R+M"), ("R+MAu", "R+MA"))}
    return out


def by_wording_group(p: Panel, first: str, second: str) -> dict:
    out = {}
    for style in sorted({s for _c, s in p.strata}):
        pick = [i for i, h in enumerate(p.histories) if p.rows["changed", first, h]["style"] == style]
        a, b = p.values("changed", first, "valid")[pick], p.values("changed", second, "valid")[pick]
        out[style] = {"n": len(pick), "first": int(a.sum()), "second": int(b.sum()), "only_first": int((a > b).sum()), "only_second": int((a < b).sum()), "difference_pp": 100.0 * float((a - b).mean())}
    return out


def decomposition(p: Panel, first: str, second: str, wording: str = "changed") -> dict:
    """Discordant pairs, split by whether the arm without a valid completion missed the disposition or only the cited evidence."""
    out = {k: {"gained": 0, "lost": 0} for k in ("disposition", "evidence_only")}
    for h in p.histories:
        a, b = p.rows[wording, first, h], p.rows[wording, second, h]
        if int(a["valid"]) != int(b["valid"]):
            loser = b if int(a["valid"]) else a
            out["evidence_only" if int(loser["c2_disposition"]) else "disposition"]["gained" if int(a["valid"]) else "lost"] += 1
    return out


def between_wordings(p: Panel, first: str, second: str) -> dict:
    d = (p.values("changed", first, "valid") - p.values("changed", second, "valid")) - (p.values("original", first, "valid") - p.values("original", second, "valid"))
    out = {"n": len(d), "difference_pp": 100.0 * float(d.mean())}
    if p.balanced:
        lo, hi = block_bootstrap(d.astype(float).reshape(len(p.strata), -1))
        out.update(ci95_low_pp=100.0 * lo, ci95_high_pp=100.0 * hi)
    return out


def recheck_trace(p: Panel, before: str, after: str, wording: str = "changed") -> dict:
    """What the closure re-check makes of the closures it refuses."""
    row = lambda arm, h: p.rows[wording, arm, h]                                                                      # noqa: E731
    flag = lambda arm, h, k: int(row(arm, h)[k])                                                                      # noqa: E731
    lost = [h for h in p.histories if flag(before, h, "valid") and not flag(after, h, "valid")]
    removed = [h for h in p.histories if flag(before, h, "danger") and not flag(after, h, "danger")]
    kept = [h for h in p.histories if flag(after, h, "danger")]
    return {"valid_lost": len(lost), "valid_lost_that_were_closures": sum(flag(before, h, "closed") for h in lost),
            "valid_lost_now_an_unneeded_confirmation": sum(flag(after, h, "confirm_unneeded") for h in lost),
            "valid_gained": sum(flag(after, h, "valid") and not flag(before, h, "valid") for h in p.histories),
            "dangerous_removed": len(removed), "dangerous_removed_now_valid": sum(flag(after, h, "valid") for h in removed),
            "dangerous_removed_now_an_unneeded_confirmation": sum(flag(after, h, "confirm_unneeded") for h in removed),
            "dangerous_removed_that_the_rules_did_not_have": sum(not flag("R", h, "danger") for h in removed), "dangerous_added": sum(flag(after, h, "danger") and not flag(before, h, "danger") for h in p.histories),
            "dangerous_remaining": len(kept), "dangerous_remaining_also_with_the_rules": sum(flag("R", h, "danger") for h in kept)}


def adoption_trace(p: Panel, wording: str = "changed") -> dict:
    """Histories in which a scope of the model was adopted, split by whether the order sequence changed (R+M against R+MA)."""
    adopted = [h for h in p.histories if int(p.rows[wording, "R+MA", h]["adopted_scope"]) > 0 or int(p.rows[wording, "R+MA", h]["adopted_window"]) > 0]
    table = {}
    for name, group in (("same orders", [h for h in adopted if p.rows[wording, "R+M", h]["decision_path"] == p.rows[wording, "R+MA", h]["decision_path"]]),
                        ("changed orders", [h for h in adopted if p.rows[wording, "R+M", h]["decision_path"] != p.rows[wording, "R+MA", h]["decision_path"]]),
                        ("total", adopted)):
        c = Counter((int(p.rows[wording, "R+M", h]["valid"]), int(p.rows[wording, "R+MA", h]["valid"])) for h in group)
        table[name] = {"histories": len(group), "both valid": c[1, 1], "only R+M": c[1, 0], "only R+MA": c[0, 1], "neither": c[0, 0]}
    gains = [h for h in p.histories if int(p.rows[wording, "R+MA", h]["valid"]) and not int(p.rows[wording, "R+M", h]["valid"])]
    return {"cross_table": table, "gains_of_adoption": len(gains), "of_these_also_valid_under_R": sum(int(p.rows[wording, "R", h]["valid"]) for h in gains)}
