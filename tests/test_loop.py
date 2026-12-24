"""Closed loop on simulated devices: replay of released rows, late and missing answers, device assumption."""
from __future__ import annotations

from collections import Counter

import pytest

from der_safeagent.evaluation import replay_response
from der_safeagent.evaluation.replay import Options, replay
from der_safeagent.runtime import loop as loop_module
from der_safeagent.runtime.loop import outcome, run_closed_loop, run_reference
from der_safeagent.simulation.plant import DeviceAssumptions, Plant
from der_safeagent.simulation.scenario import build_operating_condition, build_scenario


@pytest.fixture(scope="module")
def configurations(data):
    return {r["config_id"]: r for r in data.rows("configurations.csv")}


def measure(row, arm="policy", **kw):
    scn = build_scenario(row)
    run = run_closed_loop(scn, arm, **kw)
    return run, outcome(scn, run, run_reference(scn))


def test_a_scenario_is_a_function_of_its_row(configurations):
    row = configurations["S2-0150"]
    assert build_scenario(row).exogenous_sha256() == build_scenario(row).exogenous_sha256()
    assert build_scenario(row).exogenous_sha256() != build_scenario({**row, "seed": "1"}).exogenous_sha256()


def test_released_rows_are_reproduced():
    for r in replay(["gate", "loops", "branches", "devices"], Options(workers=1, limit=2), say=lambda _m: None).values():
        assert r["compared"] == len(r["rows"]) > 0 and r["differences"] == [] and all(x["equal"] for x in r["rows"])


def test_the_design_of_the_loops_is_the_released_table(data):
    planned = Counter((loop, r["config_id"], arm, resolution, cadence) for r, loop, arm, resolution, cadence in replay_response.design_of_the_loops(data.rows("configurations.csv")))
    assert planned == Counter((r["loop"], r["config_id"], r["arm"], r["resolution"], r["cadence"]) for r in data.rows("closed_loop_runs.csv")) and max(planned.values()) == 1


class WithoutLabels:
    """A scenario that gives the loop the episode length and the list of units and refuses every other question."""

    def __init__(self, scenario):
        self._scenario = scenario

    def __getattr__(self, name):
        if name not in ("T", "der_ids"):
            raise AssertionError(f"the loop asked the scenario for {name!r}")
        return getattr(self._scenario, name)


@pytest.mark.parametrize("arm", ["policy", "policy_llm", "direct", "policy_class_order_dupwarn"])
def test_the_loop_reads_no_label(configurations, monkeypatch, arm):
    scn = build_scenario(configurations["S2-0010"])
    kw = {"adviser": lambda _t: {"action": "isolate_inverter", "latency_s": 9.0}} if arm == "policy_llm" else {}
    free = run_closed_loop(scn, arm, **kw)
    monkeypatch.setattr(loop_module, "Plant", lambda s, **k: Plant(s._scenario, **k))        # the plant is the simulated world and may read it
    guarded = run_closed_loop(WithoutLabels(scn), arm, **kw)
    assert (guarded.p == free.p).all() and guarded.commands == free.commands


def test_a_further_operating_condition_changes_the_plant_and_not_the_event(data):
    rows = {r["state"]: r for r in data.rows("operating_conditions.csv") if (r["feeder"], r["condition"]) == ("IEEE 13", "command_spoof")}
    plain, clouds, storage = (build_operating_condition(rows[s]) for s in ("baseline", "pv_variation", "low_storage_headroom"))
    assert plain.targets == clouds.targets and any((plain.avail[i] != clouds.avail[i]).any() for i in plain.avail)
    assert plain.initial_soc == 0.5 and abs(storage.initial_soc - 0.5) > 0.3


def test_the_response_does_not_wait_for_the_adviser(configurations):
    row = configurations["S2-0010"]                                             # forged commands to the storage unit
    alone, _ = measure(row)
    slow, _ = measure(row, "policy_llm", adviser=lambda _t: {"action": "no_op", "latency_s": 14.0})
    first = lambda run: next((c["k"], c["name"]) for c in run.commands)         # noqa: E731
    assert first(alone) == first(slow)


@pytest.mark.parametrize("answer", [{"action": None, "latency_s": 9.0}, {"action": "freeze_setpoint", "latency_s": 9.0, "parse_ok": False},
                                    {"action": "no_op", "latency_s": 9.0}, {"action": "throttle_ramp", "latency_s": 60.0}], ids=["empty", "not parsed", "stand-down", "too late"])
def test_an_unhelpful_adviser_leaves_the_trajectory_unchanged(configurations, answer):
    row = configurations["S2-0010"]
    _, alone = measure(row)
    run, with_adviser = measure(row, "policy_llm", adviser=lambda _t: answer)
    assert with_adviser["curtailment_kwh"] == alone["curtailment_kwh"] and run.calls


def test_a_request_for_isolation_is_escalated_and_not_executed(configurations):
    run, o = measure(configurations["S2-0010"], "policy_llm", adviser=lambda _t: {"action": "isolate_inverter", "latency_s": 9.0})
    assert o["escalations"] == 1 and o["unapproved"] == 0
    assert all(c["name"] != "isolate_inverter" for c in run.commands)


def test_an_arm_with_an_adviser_does_not_run_without_one(configurations):
    with pytest.raises(ValueError):
        run_closed_loop(build_scenario(configurations["S2-0010"]), "policy_llm")


def test_the_advantage_under_denial_of_service_rests_on_the_device_assumption(configurations):
    row = configurations["S2-0150"]
    held = {a: measure(row, a)[1]["curtailment_kwh"] for a in ("direct", "policy")}
    assert held["policy"] < held["direct"]
    without = {a: measure(row, a, assume=DeviceAssumptions(5, False))[1]["curtailment_kwh"] for a in ("direct", "policy")}
    assert without["policy"] == without["direct"]


def test_a_missing_adviser_record_stops_a_replay():
    adviser = replay_response.RecordedAdviser([])
    with pytest.raises(RuntimeError):
        adviser(None)
