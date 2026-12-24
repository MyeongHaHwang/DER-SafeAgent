"""Replay of the gate samples, the closed loops, the candidate branches, the device-assumption sweep and the power flow.

Every trajectory is regenerated from its configuration row and seed with the deterministic code of this package.
Adviser answers are not generated here: the recorded action, parse status and latency of each call are replayed.
The functions return rows in the form of the released tables. Which runs belong to an experiment is derived from the
configurations and the design below, never from the table of outcomes with which the rows are compared afterwards.
"""
from __future__ import annotations

import math
import multiprocessing as mp
import os
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor

import numpy as np

from ..runtime import features as F
from ..runtime import policy as P
from ..runtime.gate import POLICIES, GateTracker
from ..runtime.loop import outcome, run_closed_loop, run_reference
from ..simulation.plant import DeviceAssumptions, Plant, wire_to_dicts
from ..simulation.powerflow import VOLT_BAND
from ..simulation.scenario import BENIGN_CONDITIONS, Scenario, build_operating_condition, build_scenario
from .tables import DataSet, InvalidInput, MissingInput

SETTINGS = {"primary": {}, "attacker_has_key": {"auth_variant": "attacker_has_key"}, "benign_key_mismatch": {"auth_variant": "benign_key_mismatch"},
            "reported_power_0.1kW": {}, "storage_idle": {"idle_storage": True}}
SENSITIVITY = {"attacker_has_key": ("command_spoof",), "benign_key_mismatch": ("benign_command", "benign_burst"),      # conditions run in the settings beside the primary one
               "reported_power_0.1kW": BENIGN_CONDITIONS, "storage_idle": BENIGN_CONDITIONS}


def available_processors() -> int:
    """Processors that this process may use, which can be fewer than the machine has."""
    return len(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else os.cpu_count() or 1


def parallel(task, items: list, workers: int | None) -> list:
    """Ordered map over a process pool; ``workers=1`` runs in this process. Default: one process less than there are processors."""
    workers = min(workers or max(1, available_processors() - 1), max(1, len(items)))
    if os.name == "nt":
        # Windows limits the number of worker processes in ProcessPoolExecutor.
        workers = min(workers, 61)
    if workers == 1:
        return [task(x) for x in items]
    with ProcessPoolExecutor(workers, mp_context=mp.get_context("spawn")) as pool:
        return list(pool.map(task, items, chunksize=max(1, len(items) // (workers * 8))))


# ---------------------------------------------------------------------------------------------- gate
def gate_trace(scn: Scenario, settings: list[tuple[str, str, int | None]], attack: bool = True) -> dict:
    """Feed one undefended wire stream to one tracker per (command policy, duplicate rule, decimals)."""
    plant = Plant(scn, attack=attack)
    trackers = {s: GateTracker(*s) for s in settings}
    out = {s: {"open": np.zeros(scn.T, bool), "reasons": [None] * scn.T} for s in settings}
    for k in range(scn.T):
        obs, _truth = plant.advance(k)
        with_auth, without = wire_to_dicts(obs, True), wire_to_dicts(obs, False)
        for s, trk in trackers.items():
            view = trk.update(*(without if s[0] == "unavailable" else with_auth))
            out[s]["open"][k], out[s]["reasons"][k] = trk.open, F.reasons(view)
    return out


def _event(scn: Scenario, tr: dict) -> dict:
    window = tr["open"][scn.t0: scn.t1]
    delay = int(np.argmax(window)) if window.any() else None
    return {"open_in_event": int(window.any()), "first_open_delay_s": "" if delay is None else str(delay),
            "reasons": "" if delay is None else "+".join(tr["reasons"][scn.t0 + delay]), "open_before_event": int(tr["open"][: scn.t0].any())}


def _gate_sample1(task):
    row, setting = task
    scn = build_scenario(row, **SETTINGS[setting])
    decimals = 1 if setting == "reported_power_0.1kW" else None
    combos = [(p, "evidence", decimals) for p in POLICIES]
    tr = gate_trace(scn, combos)
    twin = gate_trace(scn, combos, attack=False) if scn.is_attack else None
    out = []
    for c in combos:
        e = _event(scn, tr[c])
        e.update(config_id=row["config_id"], setting=setting, command_policy=c[0],
                 twin_open="" if twin is None else _event(scn, twin[c])["open_in_event"])
        out.append(e)
    return out


def _gate_samples23(row):
    scn = build_scenario(row)
    combos = [(p, d, q) for p in POLICIES for d in ("evidence", "warning") for q in (None, 1)]
    tr = gate_trace(scn, combos)
    out = []
    for p, d, q in combos:
        e = _event(scn, tr[(p, d, q)])
        del e["reasons"]                                     # not part of the released rows of these samples
        e.update(config_id=row["config_id"], duplicates=d, resolution="native" if q is None else "0.1 kW", command_policy=p)
        out.append(e)
    return out


def replay_gate(data: DataSet, workers: int | None = None, limit: int | None = None) -> tuple[list[dict], list[dict]]:
    """(rows of the first sample, rows of the second and third sample). Every setting runs under three policies for command evidence."""
    conf = data.rows("configurations.csv")
    jobs = [(r, s) for s in SETTINGS for r in conf if r["sample"] == "1" and (s == "primary" or r["condition"] in SENSITIVITY[s])][:limit]
    first = [x for out in parallel(_gate_sample1, jobs, workers) for x in out]
    later = [x for out in parallel(_gate_samples23, [r for r in conf if r["sample"] in ("2", "3")][:limit], workers) for x in out]
    return first, later


# ---------------------------------------------------------------------------------------------- closed loops
class RecordedAdviser:
    """Returns the recorded answers in order; it never invents one."""

    def __init__(self, calls: list[dict]):
        self.calls, self.used = calls, 0

    def __call__(self, _tracker) -> dict:
        if self.used >= len(self.calls):
            raise RuntimeError("the replay asked for more adviser calls than were recorded")
        c = self.calls[self.used]
        self.used += 1
        return {"action": c["action"] or None, "latency_s": float(c["latency_s"]), "parse_ok": c["parse_ok"] == "1"}


def design_of_the_loops(conf: list[dict]) -> list[tuple[dict, str, str, str, str]]:
    """(configuration, loop, arm, resolution, cadence) of every trajectory of the two closed loops."""
    out = []
    for r in conf:
        if (r["sample"], r["group"]) == ("1", "closed_loop"):
            out += [(r, "1", a, "native", "once") for a in ("direct", "policy", "policy_llm")] + [(r, "1", "policy_llm", "native", "every_tick")]
        elif (r["sample"], r["group"]) == ("2", "core"):
            out += [(r, "2", a, "native", "once") for a in ("direct", "policy", "policy_llm", "policy_dupwarn", "policy_llm_dupwarn", "policy_class_order")]
            out += [(r, "2", a, "0.1 kW", "once") for a in ("policy", "policy_dupwarn")]
            if r["condition"] in ("command_spoof", "dos"):
                out += [(r, "2", a, "native", "once") for a in ("direct_dos_hold", "direct_all_implicated")]
        elif r["group"] == "additional_attack" and r["condition"] == "command_spoof":
            out += [(r, "2", a, "native", "once") for a in ("policy", "policy_llm", "policy_dupwarn", "policy_llm_dupwarn")]
    return out


def recorded_calls(data: DataSet) -> dict[tuple, list[dict]]:
    calls = defaultdict(list)
    for c in data.rows("adviser_calls.csv"):
        calls[c["loop"], c["config_id"], c["arm"], c["cadence"]].append(c)
    for v in calls.values():
        v.sort(key=lambda c: int(c["call"]))
        if [int(c["call"]) for c in v] != list(range(len(v))):
            raise InvalidInput(f"adviser_calls.csv: the calls of {v[0]['config_id']}, {v[0]['arm']} are not numbered 0, 1, 2, ...")
    return calls


def _closed_loop(task):
    row, jobs = task
    scn = build_scenario(row)
    reference, out = run_reference(scn), []
    for loop, arm, resolution, cadence, calls in jobs:
        adviser = RecordedAdviser(calls) if calls is not None else None
        run = run_closed_loop(scn, arm, decimals=1 if resolution == "0.1 kW" else None, adviser=adviser, consult_every_tick=cadence == "every_tick")
        o = outcome(scn, run, reference)
        if o["audit_incomplete"] or (adviser is not None and adviser.used != len(calls)):
            raise InvalidInput(f"{row['config_id']}, {arm}, {cadence}: {o['audit_incomplete']} incomplete audit records, {adviser.used if adviser else 0} of {len(calls or ())} recorded calls used")
        out.append({"loop": loop, "config_id": row["config_id"], "arm": arm, "resolution": resolution, "cadence": cadence, "curtailment_kwh": o["curtailment_kwh"], "control": o["control"],
                    "blocked_frames": o["blocked_frames"], "calls": o["n_calls"], "escalations": o["escalations"], "unapproved": o["unapproved"], "forbidden": o["forbidden"],
                    "omitted": o["omitted"], "decisions": o["decisions"]})
    return out


def replay_closed_loops(data: DataSet, workers: int | None = None, limit: int | None = None) -> list[dict]:
    calls, jobs, rows = recorded_calls(data), defaultdict(list), {}
    for r, loop, arm, resolution, cadence in design_of_the_loops(data.rows("configurations.csv")):
        rows[r["config_id"]] = r
        jobs[r["config_id"]].append((loop, arm, resolution, cadence, calls.get((loop, r["config_id"], arm, cadence), []) if "llm" in arm else None))
    return [x for out in parallel(_closed_loop, [(rows[c], j) for c, j in list(jobs.items())[:limit]], workers) for x in out]


def _branches(task):
    row, points = task
    scn = build_scenario(row)
    reference, out = run_reference(scn), []
    for duplicates, name, request, arrival in points:
        for candidate in sorted(P.REGISTRY):
            run = run_closed_loop(scn, "policy" if duplicates == "evidence" else "policy_dupwarn", candidate={"action": candidate, "request_k": request, "arrival_k": None if arrival == request else arrival})
            used = run.calls[0] if run.calls else None
            out.append({"config_id": row["config_id"], "duplicates": duplicates, "timepoint": name, "candidate": candidate, "request_s": request, "arrival_s": arrival,
                        "inject_state": "arrived" if used else "discarded", "disposition": used["disposition"] if used else "", "executed": used["executed"] if used else "",
                        "curtailment_kwh": outcome(scn, run, reference)["curtailment_kwh"]})
    return out


def replay_branches(data: DataSet, workers: int | None = None, limit: int | None = None) -> list[dict]:
    """Every action of the registry in place of the recorded proposal, for the first consultation of each configuration: at
    the step of the request and, unless the incident had ended by then, at the step in which the recorded answer arrived."""
    points = defaultdict(list)
    for (loop, c, arm, cadence), calls in recorded_calls(data).items():
        if loop == "2" and cadence == "once":
            duplicates, first = {"policy_llm": "evidence", "policy_llm_dupwarn": "warning"}[arm], calls[0]
            request = int(first["request_s"])
            points[c].append((duplicates, "TP1_immediate", request, request))
            if not first["disposition"].startswith("discarded"):
                points[c].append((duplicates, "TP2_arrival", request, request + max(1, math.ceil(float(first["latency_s"])))))
    by_id = {r["config_id"]: r for r in data.rows("configurations.csv")}
    return [x for out in parallel(_branches, [(by_id[c], points[c]) for c in sorted(points)[:limit]], workers) for x in out]


# ---------------------------------------------------------------------------------------------- power flow (optional)
SECOND_SAMPLE, FURTHER = "240 configurations of the second sample", "48 further conditions"


def _power_flow(task):
    """One configuration under every arm. Reference: the same exogenous series without the event and without any response.
    Row ``no_response``: the event with no response at all (computed later than the other rows)."""
    from ..simulation.powerflow import FeederPowerFlow
    name, row, arms, calls, feeders = task
    scn = build_operating_condition(row) if name == FURTHER else build_scenario(row)
    circuit = lambda: FeederPowerFlow(scn.feeder, feeders)                         # noqa: E731  a new circuit for every run
    w = slice(scn.t0, scn.T)
    reference = run_reference(scn, power_flow=circuit())
    live = (reference.grid["v_nodes"][w] > 0.1).all(axis=0)

    def outside(run):
        v = run.grid["v_nodes"][w][:, live]
        return v, (v < VOLT_BAND[0]) | (v > VOLT_BAND[1])

    v_ref, out_ref = outside(reference)
    overload = lambda run: int((run.grid["xfmr_loading_max"][w] > 1.0).sum())      # noqa: E731
    out = []
    for arm in ("no_response", *arms):
        adviser = RecordedAdviser(calls) if arm == "policy_llm" else None
        run = run_reference(scn, attack=True, power_flow=circuit()) if arm == "no_response" else run_closed_loop(scn, arm, adviser=adviser, power_flow=circuit())
        v, o = outside(run)
        second, second_ref = o.any(axis=1), out_ref.any(axis=1)
        out.append({"set": name, "config_id": row["config_id"], "arm": arm, "curtailment_kwh": outcome(scn, run, reference)["curtailment_kwh"], "voltage_out_of_band_s": int(second.sum()),
                    "voltage_out_of_band_reference_s": int(second_ref.sum()), "voltage_out_of_band_new_s": int((second & ~second_ref).sum()), "transformer_overload_s": overload(run),
                    "transformer_overload_reference_s": overload(reference), "non_converged": int((run.grid["converged"] == 0).sum()), "voltage_min_pu": round(float(v.min()), 5),
                    "voltage_max_pu": round(float(v.max()), 5), "transformer_loading_max_pu": round(float(run.grid["xfmr_loading_max"][w].max()), 5),
                    "node_s_out_of_band_run_only": int((o & ~out_ref).sum()), "node_s_out_of_band_reference_only": int((out_ref & ~o).sum()), "node_s_out_of_band_both": int((o & out_ref).sum()),
                    "largest_voltage_change_pu": round(float(np.abs(v - v_ref).max()), 5)})
    return out


def replay_power_flow(data: DataSet, feeders: str | None, workers: int | None = None, limit: int | None = None) -> list[dict]:
    """Quasi-static power flow on the IEEE feeders: 240 configurations of the second sample and 48 further operating conditions."""
    if not feeders:
        raise MissingInput("the power flow needs the OpenDSS files of the IEEE 13- and 34-node test feeders: pass their folder with --feeders DIR")
    calls = defaultdict(list)
    for c in data.rows("operating_condition_calls.csv", ("config_id", "call", "action", "parse_ok", "latency_s")):
        calls[c["config_id"]].append(c)
    core = [r for r in data.rows("configurations.csv") if r["sample"] == "2" and r["group"] == "core"][:limit]
    tasks = [(SECOND_SAMPLE, r, ("direct", "policy", "policy_dupwarn", "policy_class_order", "policy_class_order_dupwarn"), None, feeders) for r in core]
    tasks += [(FURTHER, r, ("policy", "policy_llm", "policy_dupwarn", "policy_class_order_dupwarn"), calls[r["config_id"]], feeders) for r in data.rows("operating_conditions.csv")[:limit]]
    return [x for out in parallel(_power_flow, tasks, workers) for x in out]


# ---------------------------------------------------------------------------------------------- device assumptions
DEVICE_SETTINGS = [(w, e) for w in (3, 5, 10) for e in (True, False)]


def _device(row):
    scn = build_scenario(row)
    reference = run_reference(scn)
    out = []
    for watchdog, exempt in DEVICE_SETTINGS:
        for arm in ("direct", "policy", "policy_class_order"):
            run = run_closed_loop(scn, arm, assume=DeviceAssumptions(watchdog, exempt))
            out.append({"config_id": row["config_id"], "condition": row["condition"], "watchdog_s": watchdog, "hold_exempt": int(exempt), "arm": arm,
                        "curtailment_kwh": outcome(scn, run, reference)["curtailment_kwh"]})
    return out


def device_sweep(data: DataSet, workers: int | None = None, limit: int | None = None) -> list[dict]:
    """72 stored configurations (denial of service, replay, repeated legitimate command) under six device settings."""
    rows = [r for r in data.rows("configurations.csv") if r["sample"] == "2" and r["group"] == "core" and r["condition"] in ("dos", "replay", "benign_burst")]
    return [x for out in parallel(_device, rows[:limit], workers) for x in out]
