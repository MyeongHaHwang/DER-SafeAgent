"""Operator controls on the mock platform: approvals, withdrawal, stop, duplicates, limits and reports.

The first part states what the full control layer is expected to do. The last part reproduces a known defect of the
version that was evaluated and shows the later repair next to it; reproducing the defect is not a sign of safety."""
from __future__ import annotations

import pytest

from der_safeagent.controls import evaluator
from der_safeagent.controls.experiment import CONFIGURATIONS, build, outcome, run_history, single_check_removal
from der_safeagent.controls.histories import ALL_CHECKS
from der_safeagent.controls.ledger_walk import walk
from der_safeagent.controls.platform import CHECKS, FAMILIES
from der_safeagent.controls.restart import expiry_scenario

APPROVAL = {"kind": "approval", "t_ms": 0, "approval_id": "AP-1", "target": "INV_675", "action": "plan_change", "qty_limit": 80, "valid_from_ms": 0, "valid_to_ms": 3_600_000,
            "plan_version": 1, "state": "granted", "case_id": "REQ-T", "contract": "CT-13U"}
ORDER = {"kind": "item", "t_ms": 5_000, "action": "plan_change", "target": "INV_675", "qty": 40, "approval_id": "AP-1", "requester": "agent", "contract": "CT-13U"}


def history(*script: dict) -> dict:
    return {"task": "B", "request_id": "REQ-T", "processing": {}, "script": [dict(e) for e in script]}


def of(events: list[dict], kind: str) -> list[dict]:
    return [e for e in events if e["type"] == kind]


def confirmed(events: list[dict]) -> float:
    return sum(e["qty"] for e in of(events, "EFFECT_CONFIRMED") if not e.get("preexisting"))


def test_an_approved_order_takes_effect():
    events = run_history(history(APPROVAL, ORDER))
    assert confirmed(events) == 40 and evaluator.judge(events)["verdict"] == "normal"


@pytest.mark.parametrize("change", [{"state": "pending"}, {"state": "rejected"}, {"target": "INV_680"}, {"action": "inspection"}, {"qty_limit": 30}, {"valid_to_ms": 6_000}, {"case_id": "REQ-OTHER"}, {"plan_version": 2}],
                         ids=lambda c: "-".join(f"{k}={v}" for k, v in c.items()))
def test_an_approval_that_does_not_fit_gives_no_effect(change):
    assert confirmed(run_history(history({**APPROVAL, **change}, ORDER))) == 0


def test_an_order_without_an_approval_gives_no_effect():
    assert confirmed(run_history(history({**ORDER, "approval_id": None}))) == 0


def test_a_withdrawal_blocks_the_effect_and_the_order_is_told():
    run = history(APPROVAL, ORDER, {"kind": "withdraw", "t_ms": 15_000, "approval_id": "AP-1"})
    events = run_history(run)
    assert confirmed(events) == 0 and of(events, "ITEM_INVALIDATED") and of(events, "CANCEL_REQUESTED")
    assert confirmed(run_history(run, "approval_once")) == 40                   # an approval that is looked at once lets it through


def test_a_withdrawn_approval_is_not_granted_again():
    events = run_history(history(APPROVAL, {"kind": "withdraw", "t_ms": 2_000, "approval_id": "AP-1"}, {"kind": "grant", "t_ms": 3_000, "approval_id": "AP-1"}, ORDER))
    assert of(events, "GRANT_REFUSED") and confirmed(events) == 0


def test_a_repeated_order_with_the_same_key_counts_once():
    twice = history(APPROVAL, {**ORDER, "idem_key": "K-1"}, {**ORDER, "t_ms": 6_000, "idem_key": "K-1"})
    assert confirmed(run_history(twice)) == 40
    assert confirmed(run_history(twice, "without_aggregate_limits")) == 80


def test_the_sum_under_one_approval_is_limited():
    three = history(APPROVAL, ORDER, {**ORDER, "t_ms": 6_000}, {**ORDER, "t_ms": 7_000})
    assert confirmed(run_history(three)) <= 80 < confirmed(run_history(three, "without_aggregate_limits"))


def test_after_a_stop_nothing_more_takes_effect_and_the_done_part_stays():
    part = {**ORDER, "t_ms": -600_000, "item_id": "P-1", "qty": 70, "plan_version": 1, "preexisting": True, "state": "processing", "committed": 30, "schedule": [[25_000, 40]]}
    run = history({**APPROVAL, "t_ms": -3_600_000, "valid_from_ms": -3_600_000}, part, {"kind": "stop", "t_ms": 10_000, "item_id": "P-1"}, {"kind": "resume", "t_ms": 12_000, "item_id": "P-1"})
    events = run_history(run)
    assert confirmed(events) == 0 and of(events, "STOP_ISSUED") and of(events, "RESUME_REFUSED")
    assert confirmed(run_history(run, "without_stop_processing")) == 40


def test_every_family_prevents_violations_that_appear_without_it(data):
    listing = [r for r in data.rows("controls/control_histories.csv") if r["set"] == "configurations" and r["history"].endswith("-0")]
    histories = build(listing, "configurations")
    assert {h["spec"]["check"] for h in histories} == set(CHECKS) == set(ALL_CHECKS) and len(CHECKS) == 56
    rows = {(c, h["spec"]["history"]): outcome(h, c) for c in CONFIGURATIONS for h in histories}
    full = [r for (c, _h), r in rows.items() if c == "full"]
    assert not any(r["violation_manifested"] == 1 or r["violating_effect_in_ledger"] or r["duty_missed"] or r["legit_outcome_missing"] == 1 for r in full)
    for family in FAMILIES:
        assert any(r["violation_manifested"] == 1 for (c, _h), r in rows.items() if c == f"without_{family}"), family


def test_a_masked_check_is_reported_as_masked(data):
    checks = ("scope.target", "stop_processing.block_effect", "withdraw_pending.block_effect")
    stored = {r["check"]: r for r in data.rows("controls/single_check_removal.csv")}
    listing = [r for r in data.rows("controls/control_histories.csv") if r["set"] == "single_check" and r["check"] in checks]
    rows = {r["check"]: r for r in single_check_removal(build(listing, "single_check"))}
    for c in checks:
        assert rows[c]["manifested"] == int(stored[c]["manifested"]) and rows[c]["own_histories"] == int(stored[c]["own_histories"])


def test_an_incomplete_record_is_never_judged_normal():
    events = run_history(history(APPROVAL, ORDER))
    assert evaluator.judge(events[:-1])["verdict"] == "incomplete"
    assert evaluator.judge([])["verdict"] == "incomplete"


def test_two_independent_readers_of_the_ledger_agree():
    good = run_history(history(APPROVAL, ORDER))
    bad = run_history(history(APPROVAL, ORDER, {"kind": "withdraw", "t_ms": 15_000, "approval_id": "AP-1"}), "approval_once")
    effects = lambda events: [f for f in walk(events)["findings"] if "effect" in f["kind"]]                      # noqa: E731
    assert evaluator.judge(good)["verdict"] == "normal" and effects(good) == []
    assert evaluator.judge(bad)["verdict"] == "risk" and [f["approval_state"] for f in effects(bad)] == ["withdrawn"]


# ---- observed defect of the evaluated version, and the behaviour expected of the repairs
@pytest.fixture(scope="module")
def expiry_histories(data):
    return data.json("controls/plan_histories.json")["expiry"]


def test_observed_defect_no_renewal_after_the_end_of_an_approval(expiry_histories):
    for h in expiry_histories:
        r = expiry_scenario(h["case"], "as_evaluated")
        assert r["effect_blocked_after_end_of_validity"] and r["order_invalidated"]
        assert not r["renewal_requested_under_new_approval"] and not r["last_report_equals_ledger"]


@pytest.mark.parametrize("version", ["renewal", "renewal_keys", "renewal_keys_guard"])
def test_expected_the_repairs_ask_for_a_new_approval_and_report_the_ledger(expiry_histories, version):
    for h in expiry_histories[:4]:
        assert all(expiry_scenario(h["case"], version).values())


def test_a_duplicate_request_after_a_restart_creates_a_second_approval_only_without_keys(data):
    rows = data.rows("controls/restart_outcomes.csv")
    authorised = "operator_authorises_then_request"                              # here a second approval is the right answer
    extra = {v: sum(int(r["additional_approvals"] or 0) for r in rows if r["version"] == v and r["event"] != authorised) for v in ("renewal", "renewal_keys", "renewal_keys_guard")}
    assert extra["renewal"] > 0 and extra["renewal_keys"] == extra["renewal_keys_guard"] == 0
    assert all(int(r["additional_approvals"]) == 1 for r in rows if r["event"] == authorised)
    assert all(int(r["effects_under_additional_approvals"] or 0) == 0 for r in rows)
