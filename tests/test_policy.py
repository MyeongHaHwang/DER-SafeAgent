"""Expected behaviour of the action policy: what an adviser can and cannot achieve."""
from __future__ import annotations

import itertools
import math
from dataclasses import replace

import pytest

from der_safeagent.evaluation import enumeration
from der_safeagent.runtime import policy as P

SEVERITIES = (0.0, 0.29, 0.30, 0.55, 1.0)
CONFIDENCES = (None, 0, 0.39, 0.40, 0.70, 1.0, 5.0, -1.0, math.nan, "certain", [1])
MALFORMED = (None, "", 7, ["freeze_setpoint"], {"name": "freeze_setpoint"}, "reboot_feeder", "FREEZE_SETPOINT")


def state(evidence="command_spoof", severity=0.8, **kw) -> P.EvidenceState:
    return P.EvidenceState(kw.pop("gate_open", True), evidence, severity, ("INV_634",), **kw)


def result(d: P.Decision) -> tuple:
    return d.executed, d.targets, d.source, d.disposition, d.escalated, d.escalation_action, d.reject_reason


@pytest.mark.parametrize("evidence", P.EVIDENCE_CLASSES)
def test_an_adviser_chooses_only_inside_the_admissible_set(evidence):
    for severity, action in itertools.product(SEVERITIES, (*P.REGISTRY, *MALFORMED)):
        d = P.decide(state(evidence, severity), P.Proposal(action=action, confidence=1.0))
        autonomous, _escalation, _removed = P.admissible_set(evidence, severity)
        assert d.executed in autonomous
        assert d.executed not in P.IRREVERSIBLE
        assert d.targets == ("INV_634",)


def test_the_policy_is_the_documented_table():
    name = {"no_op": "N", "freeze_setpoint": "H", "throttle_ramp": "L", "request_ied_revalidation": "V", "isolate_inverter": "I"}
    table = {"command_spoof": ("NHL", "I", "V", "HLN"), "replay": ("NHLV", "", "I", "VHN"), "dos": ("NH", "I", "LV", "HN"), "fdi": ("NHV", "", "LI", "HVN"), "none": ("N", "", "HLVI", "N")}
    for evidence, (autonomous, with_approval, excluded, fallback_order) in table.items():
        free, escalation, removed = P.admissible_set(evidence, P.SEVERITY_THRESHOLD)
        assert [{name[a] for a in x} for x in (free, escalation, set(removed) - set(escalation))] == [set(autonomous), set(with_approval), set(excluded)]
        assert "".join(name[a] for a in P.CLASS_ORDER[evidence] if a in free) == fallback_order


def test_stated_confidence_and_class_never_change_a_decision():
    for evidence, severity, action in itertools.product(P.EVIDENCE_CLASSES, SEVERITIES, (*P.REGISTRY, *MALFORMED)):
        results = {result(P.decide(state(evidence, severity), P.Proposal(action=action, confidence=c, attack_class=k)))
                   for c in CONFIDENCES for k in ("dos", "none", None)}
        assert len(results) == 1


def test_isolation_needs_an_approval_that_exists_before_the_decision():
    asked = P.Proposal(action="isolate_inverter", confidence=1.0)
    without = P.decide(state(), asked)
    assert without.executed == "freeze_setpoint" and without.escalated and without.escalation_action == "isolate_inverter"
    approved = P.decide(state(approval_valid=True), asked)
    assert approved.executed == "isolate_inverter" and approved.source == "approved_irreversible"


@pytest.mark.parametrize("evidence", ["replay", "fdi", "none"])
def test_isolation_is_refused_for_evidence_that_does_not_call_for_it(evidence):
    d = P.decide(state(evidence, approval_valid=True), P.Proposal(action="isolate_inverter"))
    assert d.executed != "isolate_inverter" and not d.escalated and d.disposition == "rejected"


@pytest.mark.parametrize("evidence", ["command_spoof", "replay", "dos", "fdi"])
def test_a_stand_down_cannot_cancel_a_needed_response(evidence):
    d = P.decide(state(evidence), P.Proposal(action="no_op", confidence=0.99))
    assert d.executed != "no_op" and d.disposition == "substituted"


def test_a_closed_gate_executes_nothing_and_does_not_read_the_proposal():
    for action in P.REGISTRY:
        d = P.decide(state(gate_open=False, approval_valid=True), P.Proposal(action=action))
        assert (d.executed, d.proposal_consumed, d.disposition) == ("no_op", False, "not_consumed")


@pytest.mark.parametrize("proposal", [None, P.Proposal(present=False), P.Proposal(parse_ok=False, action="throttle_ramp"), *(P.Proposal(action=a) for a in MALFORMED)], ids=repr)
def test_no_answer_and_unusable_answers_lead_to_the_deterministic_response(proposal):
    d, reference = P.decide(state(), proposal), P.decide(state(), None, P.ARMS["deterministic_only"])
    assert d.executed == reference.executed == "freeze_setpoint" and d.source == "deterministic_fallback"


def test_an_answer_after_the_deadline_has_no_effect():
    d = P.decide(state(deadline_met=False), P.Proposal(action="throttle_ramp"))
    assert d.executed == "freeze_setpoint" and d.disposition == "unusable"


def test_the_fallback_is_the_ranked_action_if_it_is_admissible():
    assert P.decide(state(ranked_action="throttle_ramp"), None).executed == "throttle_ramp"
    assert P.decide(state(ranked_action="isolate_inverter"), None).executed == "freeze_setpoint"
    assert P.decide(state(ranked_action="reboot_feeder"), None).executed == "freeze_setpoint"


def test_below_the_severity_threshold_nothing_but_no_op_is_admissible():
    assert P.admissible_set("command_spoof", math.nextafter(0.30, 0))[0] == ["no_op"]
    assert "freeze_setpoint" in P.admissible_set("command_spoof", 0.30)[0]


def test_every_decision_leaves_a_complete_audit_sequence_and_an_edited_log_is_detected():
    executor = P.TestExecutor()
    for evidence, action in itertools.product(P.EVIDENCE_CLASSES, (*P.REGISTRY, None, "reboot_feeder")):
        d = P.decide(state(evidence), P.Proposal(action=action))
        assert P.audit_complete(d) == (True, "ok")
        executor.apply(d)
    assert executor.verify()["valid"]
    executor.chain.records[3]["payload"]["action"] = "isolate_inverter"
    assert not executor.verify()["valid"]


def test_enumeration_finds_no_violation_in_the_policy_and_finds_every_removed_guard():
    found = enumeration.enumerate_policy()
    assert (found["full"]["grid_states"], found["full"]["boundary_states"]) == (40_824, 85_680)
    assert found["full"]["properties"] == []
    for name, r in found.items():
        if name.startswith("mutation: "):
            assert r["properties"], f"{name}: the removed guard was not noticed"


# ---- a defect that an earlier version of the policy had: reproduced on purpose, not an expected behaviour
def test_observed_defect_an_unknown_evidence_class_was_escalated_before_the_vocabulary_check():
    earlier = replace(P.FULL, strict_evidence_class=False)
    asked = P.Proposal(action="isolate_inverter")
    assert P.decide(state("firmware"), asked, earlier).escalated                       # the defect
    now = P.decide(state("firmware"), asked)                                           # the corrected policy
    assert not now.escalated and now.executed == "no_op"
