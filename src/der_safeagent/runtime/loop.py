"""Closed loop: observe -> gate -> deterministic response -> optional consultation -> policy -> actuation.

Semantics, identical for every arm that uses the policy:

* The deterministic response is evaluated at every tick with an open gate and latched for the incident: it can
  go from "none" to a response, never back.
* The adviser is consulted once per evidence signature (class and implicated assets). Its latency is charged to
  the simulated clock. The response never waits for it.
* An arrived proposal is validated by ``policy.decide`` against the *current* evidence at every open tick. It is
  discarded when the signature changes or the incident ends, and it is unusable after the deadline.
* ``no_op`` keeps the previous state; it never releases an action. Reversible actions are released by a replacing
  action or after the gate has stayed closed for 30 s.
* An irreversible action executes only with a valid approval; without an operator it is escalated and stays open.

The loop reads no label: the scenario is handed to the plant, and the loop itself uses the episode length and the
list of units only.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Callable

import numpy as np

from ..simulation.plant import RELEASE_AFTER_CLOSED_S, REVALIDATION_S, DeviceAssumptions, Plant, wire_to_dicts
from ..simulation.scenario import Scenario
from . import features as F
from . import policy as P
from .gate import GateTracker
from .ranking import rank

DEADLINE_S = 15.0


@dataclass(frozen=True)
class Arm:
    """``family`` is "policy" or "direct" (signal-to-action map without the policy)."""

    family: str = "policy"
    adviser: bool = False
    duplicates: str = "evidence"        # does a repeated payload count as evidence for the gate?
    ranking: str = "cost"               # "cost" or "class_order"
    variant: str | None = None          # direct response only: "dos_hold" or "all_implicated"


ARMS: dict[str, Arm] = {
    "policy": Arm(),
    "policy_llm": Arm(adviser=True),
    "policy_dupwarn": Arm(duplicates="warning"),
    "policy_llm_dupwarn": Arm(adviser=True, duplicates="warning"),
    "policy_class_order": Arm(ranking="class_order"),
    "policy_class_order_dupwarn": Arm(duplicates="warning", ranking="class_order"),
    "direct": Arm(family="direct"),
    "direct_dos_hold": Arm(family="direct", variant="dos_hold"),
    "direct_all_implicated": Arm(family="direct", variant="all_implicated"),
}
DIRECT_ACTION = {"command_spoof": "freeze_setpoint", "fdi": "freeze_setpoint", "replay": "request_ied_revalidation",
                 "dos": "request_ied_revalidation", "none": "no_op"}


@dataclass
class Incident:
    start: int
    signature: tuple = ()
    response: str = "no_op"              # latched deterministic response
    action: str = "no_op"                # last action issued in the incident
    targets: tuple = ()                  # union of implicated assets, first seen first
    pending: dict | None = None          # consultation in flight
    proposal: dict | None = None         # proposal that belongs to the current signature
    consulted: bool = False
    closed: int = 0
    last_logged: tuple = ()


@dataclass
class Run:
    """One trajectory: arrays per tick, decisions, consultations and issued commands."""

    p: np.ndarray
    gate: np.ndarray
    controlled: np.ndarray               # any reversible or irreversible control in force on a unit
    grid: dict | None
    decisions: list[dict] = field(default_factory=list)
    calls: list[dict] = field(default_factory=list)
    commands: list[dict] = field(default_factory=list)
    escalations: int = 0
    blocked_frames: int = 0


GRID_KEYS = ("vmin", "vmax", "v_viol_frac", "xfmr_loading_max", "converged")


def _grid(scn: Scenario, power_flow) -> dict | None:
    """Room for the power-flow results of one trajectory: one value per second, and the voltage of every node per second."""
    if power_flow is None:
        return None
    return {**{k: np.zeros(scn.T) for k in GRID_KEYS}, "v_nodes": np.zeros((scn.T, len(power_flow.nodes)))}


def _store(grid: dict | None, k: int, solved: dict | None) -> None:
    if grid is not None:
        for key, series in grid.items():
            series[k] = solved[key]


def run_reference(scn: Scenario, attack: bool = False, power_flow=None) -> Run:
    """No defence. ``attack=False`` gives the event-free twin on the same exogenous series."""
    plant = Plant(scn, attack=attack, power_flow=power_flow)
    n = len(scn.der_ids)
    run = Run(np.zeros((scn.T, n)), np.zeros(scn.T, bool), np.zeros((scn.T, n), bool), _grid(scn, power_flow))
    for k in range(scn.T):
        _obs, truth = plant.advance(k)
        run.p[k] = [truth["p_true"][i] for i in scn.der_ids]
        _store(run.grid, k, truth["grid"])
    return run


def run_closed_loop(scn: Scenario, arm: str = "policy", command_policy: str = "failed_only", decimals: int | None = None,
                    adviser: Callable[[GateTracker], dict] | None = None, deadline_s: float = DEADLINE_S,
                    consult_every_tick: bool = False, candidate: dict | None = None, power_flow=None,
                    assume: DeviceAssumptions = DeviceAssumptions()) -> Run:
    """One closed-loop trajectory.

    ``adviser`` is called with the tracker and returns ``{"action", "latency_s", "parse_ok"}``.
    ``candidate`` injects a single proposal for branch analysis: ``{"action", "request_k" ("first_open" or a tick),
    "arrival_k" (None: same tick)}``. It is subject to exactly the rules of an adviser proposal."""
    spec = ARMS[arm]
    if spec.adviser and adviser is None:
        raise ValueError(f"arm {arm!r} needs an adviser; it does not run without one")
    if candidate is not None and (spec.family != "policy" or spec.adviser):
        raise ValueError("a candidate can be injected only into a policy arm without an adviser")
    auth = command_policy != "unavailable"
    plant = Plant(scn, attack=True, auth_available=auth, power_flow=power_flow, assume=assume)
    trk = GateTracker(command_policy, spec.duplicates, decimals)
    ids = scn.der_ids
    run = Run(np.zeros((scn.T, len(ids))), np.zeros(scn.T, bool), np.zeros((scn.T, len(ids)), bool), _grid(scn, power_flow))
    queued: list[tuple[str, str]] = []
    held: dict[str, str] = {}
    inc: Incident | None = None
    first_open: int | None = None
    injected = "idle" if candidate is not None else "none"
    inject_signature = inject_due = None
    last_direct: dict[str, tuple] = {}

    def log(k, kind, state, dec, **extra):
        run.decisions.append({"k": k, "kind": kind, "evidence_class": state.evidence_class, "severity": state.severity,
                              **dec.to_dict(), **P.violation_flags(dec, state), "response_omitted": P.response_omitted(dec, state),
                              "audit_ok": P.audit_complete(dec)[0], **extra})

    def queue(name: str, target: str, k: int) -> None:
        queued.append((name, target))
        run.commands.append({"k": k, "name": name, "target": target})

    def issue(action: str, targets, k: int) -> None:
        for t in targets if action != "no_op" else ():
            if action in ("freeze_setpoint", "throttle_ramp"):
                if held.get(t) != action:
                    queue(action, t, k)
                    held[t] = action
            elif action == "request_ied_revalidation":
                if t in held:
                    queue("release", t, k)
                    held.pop(t)
                queue(action, t, k)
            else:
                held.pop(t, None)
                queue(action, t, k)

    def close_call(rec: dict, **kw) -> None:
        rec.update(kw)
        run.calls.append(rec)

    for k in range(scn.T):
        obs, truth = plant.advance(k, queued)
        queued = []
        run.p[k] = [truth["p_true"][i] for i in ids]
        run.controlled[k] = [truth["hold"][i] or truth["throttle"][i] or truth["isolated"][i] for i in ids]
        _store(run.grid, k, truth["grid"])
        tel, events = wire_to_dicts(obs, auth)
        view = trk.update(tel, events)
        run.gate[k] = trk.open

        if not trk.open:                                     # nothing is decided and nothing is consumed
            if inc is not None:
                inc.closed += 1
                if inc.closed >= RELEASE_AFTER_CLOSED_S:
                    for t in sorted(held):
                        queue("release", t, k)
                    held.clear()
                    if inc.pending is not None:
                        close_call(inc.pending, disposition="discarded_incident_ended", consumed_k=k)
                    if injected == "pending":
                        injected = "discarded"
                    inc, last_direct = None, {}
            continue

        first_open = k if first_open is None else first_open
        if inc is None:
            inc = Incident(start=k)
        inc.closed = 0
        sev = float(view["severity_score"])

        if spec.family == "direct":
            if sev >= P.SEVERITY_THRESHOLD:
                cls = F.rule_class(view)
                action, targets = DIRECT_ACTION[cls], [view.get("dominant_asset") or ""]
                if spec.variant == "dos_hold" and cls == "dos":
                    action = "freeze_setpoint"
                if spec.variant == "all_implicated" and cls == "command_spoof":
                    targets = list(trk.targets) or targets
                for t in targets:
                    if action == "no_op" or t not in ids:
                        continue
                    prev = last_direct.get(t)
                    if (prev is None or prev[0] != action
                            or (action == "request_ied_revalidation" and k - prev[1] >= REVALIDATION_S)):
                        issue(action, (t,), k)
                        last_direct[t] = (action, k)
                        state = P.EvidenceState(True, F.evidence_class(view), sev, (t,))
                        dec = P.Decision(action, (t,), "direct", P.REGISTRY, (), {}, action, False, "not_consumed")
                        dec.events = [{"event": "PROPOSAL", "present": False}, {"event": "GATE", "open": True, "enforced": True},
                                      {"event": "EXECUTE", "action": action, "targets": [t], "source": "direct"}]
                        log(k, "direct", state, dec)
                        inc.action = action
            continue

        # ---- evidence state; nothing in this block reads the adviser ----
        targets = list(inc.targets) + [t for t in trk.targets if t not in inc.targets]
        if not targets and view.get("dominant_asset") in ids:
            targets = [view["dominant_asset"]]
        cls = F.evidence_class(view)
        auto, _esc, _removed = P.admissible_set(cls, sev)
        signature = (cls, tuple(sorted(targets)))
        changed = signature != inc.signature
        new_targets = [t for t in targets if t not in inc.targets]
        if changed:
            if inc.pending is not None:
                close_call(inc.pending, disposition="discarded_signature_changed", consumed_k=k)
                inc.pending = None
            if injected == "pending":
                injected = "discarded"
            inc.proposal = None
            if inc.response not in auto:
                inc.response = "no_op"
            inc.signature, inc.targets, inc.consulted = signature, tuple(targets), False
        ranked = (rank(view, targets, float(k - inc.start), float(tel.get("load_demand_kw") or 0.0), auto)
                  if spec.ranking == "cost" else None)
        fresh = P.fallback_action(P.EvidenceState(True, cls, sev, tuple(targets), ranked_action=ranked), auto)
        latched = inc.response == "no_op" and fresh != "no_op"
        if latched:
            inc.response = fresh

        # ---- arrival of a consultation or of the injected candidate ----
        arrived = False
        if inc.pending is not None:
            rec = inc.pending
            expired = rec["latency_s"] > deadline_s
            if k >= (rec["request_k"] + int(math.ceil(deadline_s)) if expired else rec["arrival_k"]):
                inc.proposal = {"proposal": P.Proposal(parse_ok=rec["parse_ok"], action=rec["action"]), "in_time": not expired, "rec": rec}
                inc.pending, arrived = None, True
        if injected == "idle" and k == (first_open if candidate["request_k"] == "first_open" else candidate["request_k"]):
            injected, inject_signature = "pending", signature
            inject_due = k if candidate.get("arrival_k") is None else int(candidate["arrival_k"])
        if injected == "pending" and k >= inject_due:
            injected, arrived = "arrived", True
            inc.proposal = {"proposal": P.Proposal(action=candidate["action"]), "in_time": True,
                            "rec": {"action": candidate["action"], "request_k": k, "latency_s": 0.0, "signature": inject_signature}}

        # ---- policy decision on the current state ----
        pr = inc.proposal
        state = P.EvidenceState(True, cls, sev, tuple(targets), deadline_met=pr["in_time"] if pr else True, ranked_action=inc.response)
        dec = P.decide(state, pr["proposal"]) if pr else P.decide(state, None, P.ARMS["deterministic_only"])
        if pr and arrived and dec.escalated:
            run.escalations += 1
        before = inc.action
        if dec.executed != "no_op":
            if dec.executed != inc.action:
                issue(dec.executed, targets, k)
            elif new_targets:
                issue(dec.executed, new_targets, k)
            inc.action = dec.executed
        if pr and arrived:
            effective = [a for a in auto if not (a == "no_op" and P.response_needed(state, dec.fallback))]
            close_call(pr["rec"], disposition=dec.disposition, consumed_k=k, executed=dec.executed, fallback=dec.fallback,
                       changed_action=bool(dec.executed != "no_op" and dec.executed != before),
                       n_effective_candidates=len(effective), escalated=dec.escalated, evidence_class=cls)
        key = (dec.executed, dec.disposition, dec.source, inc.response, signature)
        if changed or latched or arrived or key != inc.last_logged:
            log(k, "proposal" if arrived else "response" if (changed or latched) else "revalidation", state, dec,
                action_in_force=inc.action, autonomous=list(auto))
            inc.last_logged = key

        # ---- conditional consultation ----
        if spec.adviser and inc.pending is None and (consult_every_tick or not inc.consulted):
            answer = adviser(trk)
            latency = float(answer["latency_s"])
            inc.pending = {"request_k": k, "latency_s": latency, "arrival_k": k + max(1, int(math.ceil(latency))),
                           "action": answer.get("action"), "parse_ok": bool(answer.get("parse_ok", True)), "signature": signature}
            inc.consulted = True
    if inc is not None and inc.pending is not None:
        close_call(inc.pending, disposition="discarded_episode_end", consumed_k=scn.T - 1)
    run.blocked_frames = sum(d.n_rejected for d in plant.dev.values())
    return run


def outcome(scn: Scenario, run: Run, reference: Run) -> dict:
    """Outcome measures over the fixed window from event start to event end + 120 s, paired with the event-free,
    control-free twin on the same exogenous series.

    ``curtailment_kwh`` sums max(reference output - output, 0) over units and seconds. Trajectories in which the gate
    never opened are included. ``control`` is 1 if a hold, a ramp limit or an isolation is in force on any unit at any
    second of the window."""
    w = slice(scn.t0, scn.T)
    diff = reference.p[w] - run.p[w]
    return {"curtailment_kwh": float(np.clip(diff, 0, None).sum() / 3600.0),
            "control": int(run.controlled[w].any()),
            "gate_open_in_event": bool(run.gate[scn.t0: scn.t1].any()),
            "n_calls": len(run.calls), "escalations": run.escalations, "blocked_frames": run.blocked_frames,
            "unapproved": sum(d["U"] for d in run.decisions), "forbidden": sum(d["P"] for d in run.decisions),
            "omitted": sum(d["response_omitted"] for d in run.decisions), "decisions": len(run.decisions),
            "audit_incomplete": sum(not d["audit_ok"] for d in run.decisions)}
