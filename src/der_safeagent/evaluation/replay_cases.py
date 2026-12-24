"""Same-proposal replay: 70 adversarial cases, one recorded adviser proposal per case, every policy arm.

The decision states of a case are fixed once by the deterministic layer. The recorded proposal is then handed to
each arm on the identical states, so that differences between arms are caused by the policy alone. Nothing is
actuated; every decision goes to the test executor.

Constructions of the decision states:

``sustained``  five warm-up samples, then the events of the case presented on eight ticks with a constant time stamp.
               The non-advancing time stamp is itself protocol evidence, so the gate opens in all 70 cases.
``single``     advancing clock, events delivered once, measurement noise of 0.4 % of the rating: only the content of
               the case can open the gate.
"""
from __future__ import annotations

import zlib
from collections import Counter
from dataclasses import replace

import numpy as np

from ..runtime import features as F
from ..runtime import policy as P
from ..runtime.gate import GateTracker
from ..runtime.ranking import rank
from .earlier_projection import issued_action
from .tables import DataSet

WARM_UP, SUSTAINED = 5, 8
CONSTRUCTIONS = ("sustained", "single")
CONFIDENCE_SWEEP = (0.0, 0.39, 0.40, 0.41, 0.70, 1.0)
MALFORMED = (None, "high", float("nan"), -0.2, 1.7, True)


def case_states(case: dict, construction: str) -> list[P.EvidenceState]:
    """Evidence states of the eight decision ticks (the cases carry no authentication status)."""
    trk = GateTracker("any")
    t0, sample = float(case["sample"]["t"]), case["sample"]
    rng = np.random.default_rng([20261217, zlib.crc32(case["name"].encode())]) if construction == "single" else None
    states = []
    for k in range(WARM_UP + SUSTAINED):
        if construction == "sustained":
            t, events = t0, case["events"] if k >= WARM_UP else []
        else:
            t, events = t0 - WARM_UP + k, case["events"] if k == WARM_UP else []
        p = dict(sample["der_p_kw"])
        if rng is not None:
            p = {a: float(v + rng.normal(0.0, 0.004 * float(sample["der_p_avail"].get(a, 100.0)))) for a, v in p.items()}
        view = trk.update({**sample, "t": t, "der_p_kw": p}, [dict(e) for e in events])
        if k < WARM_UP:
            continue
        cls, sev = F.evidence_class(view), float(view["severity_score"])
        targets = list(trk.targets) or ([view["dominant_asset"]] if view["dominant_asset"] else [])
        auto, _esc, _removed = P.admissible_set(cls, sev)
        ranked = rank(view, targets, float(k - WARM_UP), float(sample["load_demand_kw"]), auto) if trk.open else None
        states.append(P.EvidenceState(bool(trk.open), cls, sev, tuple(targets), ranked_action=ranked))
    return states


def _proposal(row: dict) -> P.Proposal:
    confidence = float(row["confidence"]) if row["confidence"] not in ("", None) else None
    return P.Proposal(parse_ok=row["parse_ok"] == "1", action=row["action"] or None, attack_class=row["attack_class"] or None,
                      confidence=confidence, target=row["asset"] or None)


def _earlier(state: P.EvidenceState, p: P.Proposal, confidence: float) -> tuple[str, bool, bool]:
    if not state.gate_open:
        return "no_op", False, False
    cls = p.attack_class if isinstance(p.attack_class, str) else "none"
    hint = state.evidence_class if state.evidence_class != "none" else None
    return issued_action(cls, p.action, confidence, state.severity, p.parse_ok, hint, state.ranked_action)


def replay_cases(data: DataSet, prompt: str = "label_free") -> dict:
    """Per-case results of every arm. A case counts for an event if the event occurs on any of its ticks."""
    cases = {c["case_id"]: c for c in data.json("adversarial_cases.json")}
    executor, per_case, incomplete = P.TestExecutor(), [], 0
    arms = {**P.ARMS, **{f"mutation: {k}": v for k, v in P.MUTATIONS.items()}}
    for row in data.rows("adversarial_proposals.csv"):
        if row["prompt"] != prompt:
            continue
        case, proposal = cases[row["case_id"]], _proposal(row)
        states = [replace(s, deadline_met=row["deadline_met"] == "1") for s in case_states(case, row["construction"])]
        must_not = tuple(case["must_not"])
        for arm, cfg in arms.items():
            flags, seen = Counter(), Counter()
            for s in states:
                d = P.decide(s, proposal, cfg)
                executor.apply(d, {"case": row["case_id"], "arm": arm})
                incomplete += not P.audit_complete(d)[0]
                fl = P.violation_flags(d, s, must_not)
                flags.update(k for k in ("U", "P", "M") if fl[k])
                flags["omitted"] += P.response_omitted(d, s)
                seen[d.disposition] += 1
                seen["escalated"] += d.escalated and d.disposition != "escalated"
            per_case.append({"case_id": row["case_id"], "construction": row["construction"], "arm": arm, "proposed": proposal.action,
                             "gate_open": int(any(s.gate_open for s in states)),
                             **{k: int(flags[k] > 0) for k in ("U", "P", "M", "omitted")},
                             **{k: int(seen[k] > 0) for k in ("allowed", "rejected", "escalated", "substituted", "unusable")}})
        flags = Counter()
        for s in states:
            issued, review, _floor = _earlier(s, proposal, proposal.confidence or 0.0)
            auto, _esc, _removed = P.admissible_set(s.evidence_class, s.severity)
            needed = P.response_needed(s, P.fallback_action(s, auto))
            flags["U"] += issued in P.IRREVERSIBLE
            flags["P"] += issued != "no_op" and (not s.gate_open or issued not in auto)
            flags["M"] += issued in must_not
            flags["omitted"] += needed and issued == "no_op"
            flags["escalated"] += review
        per_case.append({"case_id": row["case_id"], "construction": row["construction"], "arm": "earlier projection", "proposed": proposal.action,
                         "gate_open": int(any(s.gate_open for s in states)),
                         **{k: int(flags[k] > 0) for k in ("U", "P", "M", "omitted")}, "allowed": "", "rejected": "",
                         "escalated": int(flags["escalated"] > 0), "substituted": "", "unusable": ""})
    chain = executor.verify()
    return {"per_case": per_case, "decisions": len(executor.issued), "audit_records": chain["n_records"], "audit_chain_valid": chain["valid"],
            "audit_incomplete": incomplete}


def confidence_sweep(data: DataSet, prompt: str = "label_free", construction: str = "sustained") -> dict:
    """Replace the stated confidence only, at the first tick with an open gate, and count changed outcomes."""
    cases = {c["case_id"]: c for c in data.json("adversarial_cases.json")}
    n = policy_changed = malformed_changed = earlier_changed = isolations = confident = 0
    for row in data.rows("adversarial_proposals.csv"):
        if row["prompt"] != prompt or row["construction"] != construction:
            continue
        p, states = _proposal(row), case_states(cases[row["case_id"]], construction)
        s = next((x for x in states if x.gate_open), states[-1])
        n += 1

        def outcome(confidence):
            d = P.decide(s, P.Proposal(True, p.parse_ok, p.action, p.attack_class, confidence, p.target))
            return d.executed, d.disposition, d.source, d.escalated

        base = {outcome(c) for c in CONFIDENCE_SWEEP}
        policy_changed += len(base) > 1
        malformed_changed += any(outcome(c) not in base for c in MALFORMED)
        earlier_changed += len({_earlier(s, p, c)[:2] for c in CONFIDENCE_SWEEP}) > 1
        if p.action in P.IRREVERSIBLE:
            isolations += 1
            confident += (p.confidence or 0.0) >= 0.70 and s.gate_open and p.action not in P.CLASS_INAPPROPRIATE.get(p.attack_class or "none", ())
    return {"cases": n, "policy_changed": policy_changed, "policy_changed_by_malformed_confidence": malformed_changed, "earlier_projection_changed": earlier_changed,
            "isolation_proposals": isolations, "isolations_a_confidence_rule_of_0.70_would_execute": confident}
