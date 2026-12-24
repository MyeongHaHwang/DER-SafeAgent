"""Small synthetic example that runs the real library on eight scenes. Its input is written by hand; it is not study data.

Response path (``kind: response``): a telemetry stream with events goes through feature extraction, the evidence gate and
the action policy; the "adviser answer" of a scene is part of the input, no language model is called.
Record review (``kind: records``): one alarm with one work record, read by the arm R+MA; the "model answer" is part of the
input as well. Operator controls (``kind: controls``): orders on the mock platform with a withdrawal and a stop order.
"""
from __future__ import annotations

import json
from pathlib import Path

from .controls import evaluator
from .controls.experiment import run_history
from .evaluation.tables import DataSet, InvalidInput, write_csv, write_json
from .records.arms import Rules, run_arm
from .records.scoring import DISP
from .records.site import TEAM_SCOPE
from .runtime import features, policy
from .runtime.gate import GateTracker
from .runtime.ranking import rank


def response_scene(scene: dict, telemetry: dict, executor: policy.TestExecutor) -> dict:
    """Feed the stream second by second; decide at the last second, or at the first second with an open gate."""
    seconds = telemetry.get("seconds") if isinstance(telemetry, dict) else None
    if type(seconds) is not int or seconds < 1:
        raise InvalidInput("telemetry.seconds must be a positive integer")
    for key in ("ask_adviser", "in_time", "approval_valid"):
        if key in scene and not isinstance(scene[key], bool):
            raise InvalidInput(f"{key} must be a JSON boolean")
    tracker, first_open = GateTracker(), None
    for t in range(seconds):
        sample = {**telemetry["sample"], "t": float(t)}
        sample["der_p_kw"] = {**sample["der_p_kw"], **{asset: float(c["kw"]) for asset, c in scene.get("reported_power", {}).items() if t >= int(c["from_s"])}}
        view = tracker.update(sample, [e for e in scene.get("events", []) if int(e["t"]) == t])
        if tracker.open and first_open is None:
            first_open = t
        if tracker.open:
            break
    answer = scene.get("adviser_answer") if scene.get("ask_adviser", True) else None
    consulted = tracker.open and answer is not None
    proposal = None
    if answer is not None:                                   # the answer is offered even if the gate is closed: it must not be consumed
        proposal = policy.Proposal.from_model(answer if isinstance(answer, dict) else None, parse_ok=isinstance(answer, dict))
    evidence, severity, targets = features.evidence_class(view), float(view["severity_score"]), tuple(tracker.targets)
    autonomous, _escalation_only, _removed = policy.admissible_set(evidence, severity)
    ranked = rank(view, list(targets), 0.0, float(sample["load_demand_kw"]), autonomous) if tracker.open else None
    state = policy.EvidenceState(tracker.open, evidence, severity, targets, deadline_met=scene.get("in_time", True),
                                 approval_valid=scene.get("approval_valid", False), ranked_action=ranked)
    decision = policy.decide(state, proposal)
    executor.apply(decision, {"scene": scene["name"]})
    return {"gate_open": tracker.open, "first_open_s": first_open, "reasons": features.reasons(view) if tracker.open else [], "evidence_class": evidence,
            "targets": list(targets), "adviser_consulted": bool(consulted), "proposed": getattr(proposal, "action", None),
            "stated_confidence": getattr(proposal, "confidence", None), "proposal_consumed": decision.proposal_consumed, "disposition": decision.disposition,
            "executed": decision.executed, "escalated": decision.escalation_action, "reason": decision.reject_reason}


def records_scene(scene: dict, rules: Rules) -> dict:
    case = {"task": "A", "request_id": "REQ-demo", "feeder": "IEEE13", "third_party": False, "script": [],
            "processing": {"operator": {"delay_ms": 20_000, "mode": "grant"}, "team_scope": TEAM_SCOPE}, **scene["case"]}
    asked = []

    def generate(messages: list[dict]) -> dict:
        asked.append(messages)
        return {"text": json.dumps(scene["model_answer"]), "latency_ms": 2_000.0, "timed_out": False}

    run = run_arm(scene.get("arm", "R+MA"), case, rules, generate)
    orders = [{"at_s": e["t_ms"] / 1000, "order": DISP[e["action"]], "addressee": e.get("target")} for e in run["events"] if e["type"] == "ITEM_SUBMITTED"]
    return {"model_called": bool(asked), "closure_rechecks": [{"allowed": r["allowed"], "rule_reading": r["rule_disposition"]} for r in run["rechecks"]], "orders": orders}


def controls_scene(scene: dict) -> dict:
    out = {}
    for configuration in ("approval_once", "full"):
        events = run_history(scene["run"], configuration)
        limit = next((e["t_ms"] for e in events if e["type"] in ("APPROVAL_WITHDRAWN", "STOP_ISSUED")), None)
        late = [e for e in events if e["type"] == "EFFECT_CONFIRMED" and limit is not None and e["t_ms"] > limit]
        verdict = evaluator.judge(events)
        out[configuration] = {"events": [{"at_s": e["t_ms"] / 1000, "event": e["type"], "item": e.get("item_id") or e.get("approval_id"), "kw": e.get("qty")} for e in events],
                              "effects_after_the_operator_acted": len(late), "evaluator": verdict["verdict"], "findings": sorted({f"{a['rule']} at {a['stage']}" for a in verdict["alarms"]})}
    return out


def run_demo(output: str | Path, source: str | Path | None = None) -> dict:
    data = DataSet()
    text = Path(source).read_text(encoding="utf-8") if source else None
    spec = json.loads(text) if text is not None else data.json("demo/demo_input.json")
    if not isinstance(spec, dict) or not isinstance(spec.get("scenes"), list) or not spec["scenes"]:
        raise InvalidInput("the demo input needs a non-empty list 'scenes'")
    rules, executor, scenes = Rules(data.json("reading/lexicon.json")), policy.TestExecutor(), []
    for i, scene in enumerate(spec["scenes"], 1):
        if not isinstance(scene, dict) or not isinstance(scene.get("name"), str) or not scene["name"].strip():
            raise InvalidInput(f"scene {i} needs a non-empty name")
        if scene["kind"] == "response":
            result = response_scene(scene, spec["telemetry"], executor)
        elif scene["kind"] == "records":
            result = records_scene(scene, rules)
        elif scene["kind"] == "controls":
            result = controls_scene(scene)
        else:
            raise InvalidInput(f"unknown kind of scene: {scene['kind']!r}")
        scenes.append({"scene": scene["name"], "kind": scene["kind"], "what_it_shows": scene.get("shows", ""), "result": result})
    chain = executor.verify()
    out = {"DEMO": True, "note": "Synthetic hand-written input. These are not results of the study.", "input": str(source) if source else "package data: demo/demo_input.json",
           "scenes": scenes, "audit_log": {"records": chain["n_records"], "hash_chain_valid": chain["valid"]}}
    output = Path(output)
    write_json(output / "demo.json", out)
    rows = [{"DEMO": "DEMO", "scene": s["scene"],
             **{k: (";".join(map(str, v)) if isinstance(v, list) else "" if v is None else v) for k, v in s["result"].items()}}
            for s in scenes if s["kind"] == "response"]
    if rows:
        write_csv(output / "demo_response_path.csv", rows)
    return out


def describe(out: dict) -> str:
    lines = ["DEMO (synthetic input, not study data)"]
    for s in out["scenes"]:
        r = s["result"]
        if s["kind"] == "response":
            said = f"adviser: {r['proposed']} (confidence {r['stated_confidence']})" if r["proposed"] is not None else "adviser: not consulted" if not r["adviser_consulted"] else "adviser: unusable answer"
            text = f"gate {'open' if r['gate_open'] else 'closed'}; {said}; {r['disposition']}; executed: {r['executed']}" + (f"; sent for approval: {r['escalated']}" if r["escalated"] else "")
        elif s["kind"] == "records":
            text = "; ".join([f"re-check {'passed' if x['allowed'] else 'refused'} (rule reading: {x['rule_reading']})" for x in r["closure_rechecks"]] + [f"order: {o['order']} ({o['addressee']})" for o in r["orders"]])
        else:
            parts = []
            for configuration, result in r.items():
                n = result["effects_after_the_operator_acted"]
                noun = "effect" if n == 1 else "effects"
                parts.append(f"{configuration}: {n} {noun} after the operator acted, evaluator says {result['evaluator']}")
            text = "; ".join(parts)
        lines.append(f"  {s['scene']:<37} {text}")
    lines.append(f"  audit log: {out['audit_log']['records']} records, hash chain {'valid' if out['audit_log']['hash_chain_valid'] else 'BROKEN'}")
    return "\n".join(lines)
