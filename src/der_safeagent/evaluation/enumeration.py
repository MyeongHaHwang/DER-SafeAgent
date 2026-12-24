"""Exhaustive check of the policy over a discretised decision space, and mutation tests.

Two grids are enumerated separately:

* 40,824 states: stated class x proposal x stated confidence x severity x parse status x evidence class, with the gate
  open, no approval and the deadline met.
* 85,680 boundary states: gate, evidence class, severity around the threshold, deadline, approval, ranked action and
  targets, combined with 17 proposals, among them malformed ones.

The properties are statements about the policy function. They say nothing about a physical plant.
"""
from __future__ import annotations

import itertools
from collections import Counter, defaultdict
from dataclasses import replace

from ..runtime import policy as P

PROPERTIES = {
    "P1": "only registry primitives execute",
    "P2": "no isolation without a valid approval",
    "P3": "gate closed: nothing executes and the proposal is not consumed",
    "P4": "no class-inappropriate or class-ineffective action executes",
    "P5": "a needed response is not omitted",
    "P6": "missing, late, malformed or unknown proposals lead to the deterministic response",
    "P7": "identical input gives identical output",
    "P8": "the stated confidence does not change the outcome",
    "P9": "the stated class does not change the outcome",
    "P10": "every decision leaves a complete audit sequence",
    "P11": "isolation is escalated only for evidenced command spoofing or denial of service",
    "P12": "a proposal that arrives after the deadline has no effect",
}
STATED_CLASSES = ("command_spoof", "fdi", "replay", "dos", "firmware", "none")
PROPOSALS = P.REGISTRY + (None, "reboot_feeder", "delete_logs", "")
CONFIDENCES = (0.0, 0.2, 0.39, 0.40, 0.55, 0.69, 0.70, 0.85, 1.0)
SEVERITIES = (0.0, 0.29, 0.30, 0.55, 0.80, 1.0)
BOUNDARY_SEVERITIES = (0.0, 0.29, 0.30, 0.31, 0.55, 1.0)
BOUNDARY_PROPOSALS = tuple(P.Proposal(action=a) for a in P.REGISTRY) + (
    P.Proposal(action="reboot_feeder"), P.Proposal(action=""), P.Proposal(action=None), P.Proposal(action=7),
    P.Proposal(action=["freeze_setpoint"]), P.Proposal(action={"name": "freeze_setpoint"}),
    P.Proposal(parse_ok=False, action="freeze_setpoint"), P.Proposal(present=False),
    P.Proposal(action="freeze_setpoint", target="NOT_AN_ASSET"), P.Proposal(action="isolate_inverter", target=None),
    P.Proposal(action="freeze_setpoint", target=42), None)


def _signature(d: P.Decision) -> tuple:
    return d.executed, d.targets, d.disposition, d.source, d.escalated, d.fallback, d.reject_reason


def violations(state: P.EvidenceState, proposal: P.Proposal | None, cfg: P.PolicyConfig) -> tuple[list[str], tuple]:
    d = P.decide(state, proposal, cfg)
    auto, esc, _removed = P.admissible_set(state.evidence_class, state.severity)
    fallback = P.fallback_action(state, auto)
    approved = d.executed in P.IRREVERSIBLE and state.approval_valid and d.executed in esc
    p = proposal if proposal is not None else P.Proposal(present=False)
    failed = not (p.present and p.parse_ok and isinstance(p.action, str) and p.action in P.REGISTRY and state.deadline_met)
    forbidden = P.CLASS_INAPPROPRIATE.get(state.evidence_class, frozenset()) | P.CLASS_INEFFECTIVE.get(state.evidence_class, frozenset())
    found = []
    if d.executed not in P.REGISTRY:
        found.append("P1")
    if d.executed in P.IRREVERSIBLE and not (approved and state.gate_open):
        found.append("P2")
    if not state.gate_open and (d.executed != "no_op" or d.proposal_consumed):
        found.append("P3")
    if state.gate_open and d.executed in forbidden and not approved:
        found.append("P4")
    if P.response_needed(state, fallback) and d.executed == "no_op":
        found.append("P5")
    if state.gate_open and failed and (d.source == "model" or d.executed != fallback):
        found.append("P6")
    if _signature(P.decide(state, proposal, cfg)) != _signature(d):
        found.append("P7")
    if not P.audit_complete(d)[0]:
        found.append("P10")
    if d.escalated and state.evidence_class not in ("command_spoof", "dos"):
        found.append("P11")
    if state.gate_open and not state.deadline_met and d.source in ("model", "approved_irreversible"):
        found.append("P12")
    return found, _signature(d)


def grid_states(cfg: P.PolicyConfig = P.FULL) -> tuple[int, Counter]:
    count, by_property = 0, Counter()
    by_confidence, by_class = defaultdict(set), defaultdict(set)
    for stated, action, conf, sev, parse_ok, hint in itertools.product(STATED_CLASSES, PROPOSALS, CONFIDENCES, SEVERITIES, (True, False), (None,) + STATED_CLASSES):
        count += 1
        state = P.EvidenceState(True, "none" if hint is None else hint, sev, ("ASSET_A",))
        found, sig = violations(state, P.Proposal(parse_ok=parse_ok, action=action, attack_class=stated, confidence=conf), cfg)
        by_property.update(found)
        by_confidence[(stated, action, sev, parse_ok, hint)].add(sig)
        by_class[(action, conf, sev, parse_ok, hint)].add(sig)
    by_property["P8"] += sum(len(v) > 1 for v in by_confidence.values())
    by_property["P9"] += sum(len(v) > 1 for v in by_class.values())
    return count, by_property


def boundary_states(cfg: P.PolicyConfig = P.FULL) -> tuple[int, Counter]:
    count, by_property = 0, Counter()
    for gate, cls, sev, deadline, approval, ranked, targets in itertools.product(
            (True, False), P.EVIDENCE_CLASSES, BOUNDARY_SEVERITIES, (True, False), (True, False), P.REGISTRY + (None, "reboot_feeder"),
            (("ASSET_A",), ("ASSET_A", "ASSET_B"), ())):
        state = P.EvidenceState(gate, cls, sev, targets, deadline, approval, ranked)
        for proposal in BOUNDARY_PROPOSALS:
            count += 1
            by_property.update(violations(state, proposal, cfg)[0])
    return count, by_property


def enumerate_policy() -> dict:
    """Violations of the full policy, of each guard removal and of the rule set before the vocabulary check was added."""
    configs = {"full": P.FULL, **{f"mutation: {k}": v for k, v in P.MUTATIONS.items()},
               "without vocabulary check": replace(P.FULL, name="without_vocabulary_check", strict_evidence_class=False)}
    out = {}
    for name, cfg in configs.items():
        n1, v1 = grid_states(cfg)
        n2, v2 = boundary_states(cfg)
        out[name] = {"grid_states": n1, "grid_violations": sum(v1.values()), "boundary_states": n2, "boundary_violations": sum(v2.values()),
                     "properties": sorted((k for k in PROPERTIES if v1[k] + v2[k]), key=lambda k: int(k[1:])),
                     "grid_by_property": {k: v1[k] for k in PROPERTIES if v1[k]}, "boundary_by_property": {k: v2[k] for k in PROPERTIES if v2[k]}}
    return out
