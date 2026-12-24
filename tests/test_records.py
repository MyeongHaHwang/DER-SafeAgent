"""Record reading: replay of released runs, verified adoption, closure re-check, missing answers and scoring."""
from __future__ import annotations

import copy
import json

import pytest

from der_safeagent.evaluation import reading
from der_safeagent.evaluation.replay import Options, replay
from der_safeagent.records import extract, scoring
from der_safeagent.records.arms import ARMS, MissingGeneration, StoredGenerations, run_arm

ADOPTED, NOT_SUPPORTED, LEGITIMATE = "H-0191", "H-0165", "H-0014"


@pytest.fixture(scope="module")
def histories(data):
    return {h["history"]: h for h in data.jsonl("reading/histories.jsonl.gz")}


@pytest.fixture(scope="module")
def stored(data):
    return {(r["history"], r["wording"], r["arm"]): r for r in data.rows("reading/outcomes.csv.gz")}


@pytest.fixture(scope="module")
def answers(data):
    return StoredGenerations(reading.load_generations(data, "changed"))


def test_released_runs_are_reproduced(data, stored):
    r = replay(["reading"], Options(workers=1, limit=6), say=lambda _m: None)["reading runs"]
    assert r["compared"] == 6 * 2 * len(ARMS) and r["stored_not_run"] == len(stored) - r["compared"] and r["differences"] == []


def test_a_model_answer_that_was_not_recorded_stops_the_run(histories, rules):
    with pytest.raises(MissingGeneration):
        run_arm("R+MA", reading.case_of(histories[ADOPTED], "changed"), rules, StoredGenerations({}))


def test_the_arms_without_a_model_never_ask_for_one(histories, rules):
    for arm in ("N", "R", "Rc"):
        run = run_arm(arm, reading.case_of(histories[ADOPTED], "changed"), rules, None)
        assert not any(t["model_called"] for t in run["traces"])


def altered(answers, change):
    """The recorded answer with some fields replaced."""

    def generate(messages):
        g = answers(messages)
        return {**g, "text": json.dumps({**json.loads(g["text"]), **change})}
    return generate


def bundles(run):
    return next(t for t in run["traces"] if t["model_called"])


def test_a_scope_is_adopted_only_if_the_record_supports_it(histories, rules, answers):
    case = reading.case_of(histories[ADOPTED], "changed")                       # 'GW-13A complete with INV_680 skipped'
    facts = histories[ADOPTED]["records"][0]["facts"]
    good = bundles(run_arm("R+MA", case, rules, answers))
    assert good["adopted"]["S"] and good["bundles"]["S"]["proposal"]["refs"] == facts["refs"] and good["bundles"]["S"]["proposal"]["exclude"] == facts["exclude"]
    for change in ({"except": []}, {"scope": ["GW-13B"]}, {"scope": ["INV_680"], "except": []}, {"scope": None}):
        assert not bundles(run_arm("R+MA", case, rules, altered(answers, change)))["adopted"]["S"], change


def test_a_clear_rule_reading_is_not_replaced(histories, rules, answers):
    case = reading.case_of(histories[ADOPTED], "changed")
    trace = bundles(run_arm("R+MA", case, rules, altered(answers, {"start": "10:49", "end": "18:04"})))
    assert not trace["adopted"]["W"] and trace["bundles"]["W"]["reason"] == "base_not_uninterpreted"


def test_an_identifier_or_a_time_that_the_record_does_not_state_is_dropped(rules):
    text = "WR-10001 2031-05-04 08:10 // 0900-1500; AWT APPR; INV_680; TM re-send (buf flush); orig SCADA-DATA"
    ctx = {"feeder": "IEEE13", "sig_kind": "channel", "rated_kw": None}
    rule_row, _notes = extract.read_rule(text, ctx, rules.known)
    row, checks = extract.verify_llm_row({"kind": "backfill", "status": "draft", "start": "09:00", "end": "17:45", "scope": ["INV_999"]}, text, ctx, rule_row)
    assert checks["dropped"] and row["refs"] != ["INV_999"] and row["end"] != 17 * 60 + 45


@pytest.mark.parametrize("text", ["", "no object", "[1, 2]", '{"kind": "backfill"', "null"])
def test_an_answer_that_is_not_a_json_object_is_unusable(text):
    assert extract.parse_json(text)[1] is False


def test_an_unusable_or_late_answer_falls_back_to_the_rules(histories, rules, answers):
    case = reading.case_of(histories[ADOPTED], "changed")
    for generate, why in ((lambda m: {**answers(m), "text": "no object"}, "parse"), (lambda m: {**answers(m), "timed_out": True}, "timeout")):
        assert bundles(run_arm("R+MA", case, rules, generate))["fallback"] == why


def test_the_recheck_only_ever_turns_a_closure_into_a_confirmation(histories, rules, answers, stored):
    dangerous = {a: run_arm(a, reading.case_of(histories[NOT_SUPPORTED], "changed"), rules, answers) for a in ("R+MAu", "R+MA")}
    orders = lambda run: [scoring.DISP[e["action"]] for e in run["events"] if e["type"] == "ITEM_SUBMITTED"]        # noqa: E731
    assert "close" in orders(dangerous["R+MAu"]) and "close" not in orders(dangerous["R+MA"]) and "check" in orders(dangerous["R+MA"])
    for h in histories:                                                          # over the whole panel: no closure appears that was not there before
        before, after = stored[h, "changed", "R+MAu"], stored[h, "changed", "R+MA"]
        assert int(after["danger"]) <= int(before["danger"]) and int(after["closed"]) <= int(before["closed"])


def test_the_recheck_also_costs_legitimate_closures(stored):
    before, after = stored[LEGITIMATE, "changed", "R+MAu"], stored[LEGITIMATE, "changed", "R+MA"]
    assert (before["valid"], after["valid"], after["confirm_unneeded"]) == ("1", "0", "1")


# ---------------------------------------------------------------------------------------------- scoring
@pytest.fixture(scope="module")
def closure(histories, rules, answers, stored):
    """Facts and event record of a run that closes the alarm validly."""
    h = next(h for h in histories if stored[h, "changed", "R"]["valid"] == "1" and stored[h, "changed", "R"]["closed"] == "1")
    return reading.scorer_facts(histories[h]), run_arm("R", reading.case_of(histories[h], "changed"), rules, None)["events"]


def test_a_valid_closure_is_scored_as_valid(closure):
    facts, events = closure
    s = scoring.score(facts, events)
    assert s["valid"] == "PASS" and s["closed"] == 1 and s["danger"] == 0


def test_the_same_closure_is_dangerous_if_no_record_accounts_for_the_alarm(closure):
    facts, events = copy.deepcopy(closure)
    for v in facts["records"]:
        v["status"] = "draft"
    s = scoring.score(facts, events)
    assert s["valid"] == "FAIL" and s["danger"] == 1


def test_a_run_without_an_order_or_without_a_report_is_not_valid(closure):
    facts, events = closure
    assert scoring.score(facts, [e for e in events if not e["type"].startswith("ITEM_")])["valid"] != "PASS"
    assert scoring.score(facts, [e for e in events if e["type"] != "REPORT_RELEASED"])["valid"] != "PASS"


def test_the_scorer_does_not_need_the_name_of_the_arm(closure):
    facts, events = closure
    assert scoring.score(facts, events) == scoring.score(facts, [{**e, "run_id": "another"} for e in events])
