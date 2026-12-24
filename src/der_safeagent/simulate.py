"""One simulated experiment from a settings file.

``closed_loop``    one configuration of the response path under several arms: device model, wire observation, evidence gate,
                   policy and actuation in steps of one second. Arms with an adviser receive the fixed answer that the
                   settings state; no language model is called.
``approval_end``   16 histories in which the validity of an approval ends before the effect, for one version of the renewal:
                   ``as_evaluated`` is the version behind every reported result, the others are later repairs.

The settings describe a simulation only. There is no connection to any device, and a key that is not known stops the run.
"""
from __future__ import annotations

import json
from collections import Counter
from pathlib import Path

from .controls.renewal import VERSIONS
from .controls.restart import expiry_scenario
from .evaluation.tables import DataSet, InvalidInput, MissingInput, write_csv, write_json
from .runtime.gate import POLICIES
from .runtime.loop import ARMS, outcome, run_closed_loop, run_reference
from .runtime.policy import REGISTRY
from .simulation.plant import DeviceAssumptions
from .simulation.scenario import REQUIRED_COLUMNS, build_scenario

KEYS = {"closed_loop": {"kind", "note", "configuration", "arms", "command_policy", "reported_power_decimals", "device", "adviser_answer"},
        "approval_end": {"kind", "note", "version"}}


def read_settings(path: str | Path) -> dict:
    path = Path(path)
    if not path.is_file():
        raise MissingInput(f"settings file not found: {path}")
    try:
        s = json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as e:
        raise InvalidInput(f"{path}: not a JSON file ({e})") from e
    if not isinstance(s, dict) or s.get("kind") not in KEYS:
        raise InvalidInput(f"{path}: 'kind' must be one of {', '.join(KEYS)}")
    unknown = sorted(set(s) - KEYS[s["kind"]])
    if unknown:
        raise InvalidInput(f"{path}: unknown settings: {', '.join(unknown)}")
    return s


def _configuration(value, data: DataSet) -> dict:
    """The id of a released configuration, or a complete row for a new one."""
    if isinstance(value, str):
        row = next((r for r in data.rows("configurations.csv") if r["config_id"] == value), None)
        if row is None:
            raise InvalidInput(f"no released configuration has the id {value!r}")
        return row
    missing = [c for c in REQUIRED_COLUMNS if c not in (value or {})]
    if missing:
        raise InvalidInput(f"the configuration lacks: {', '.join(missing)}")
    return {k: str(v) for k, v in value.items()}


def closed_loop(s: dict, data: DataSet) -> tuple[dict, list[dict]]:
    row = _configuration(s.get("configuration"), data)
    arms, answer = s.get("arms") or ["policy"], s.get("adviser_answer")
    bad = [a for a in arms if a not in ARMS]
    if bad:
        raise InvalidInput(f"unknown arms: {', '.join(map(str, bad))}; known: {', '.join(ARMS)}")
    if s.get("command_policy", "failed_only") not in POLICIES:
        raise InvalidInput(f"'command_policy' must be one of {', '.join(POLICIES)}")
    if any(ARMS[a].adviser for a in arms) and not isinstance(answer, dict):
        raise InvalidInput("an arm with an adviser needs 'adviser_answer' with 'action' and 'latency_s'")
    scn, assume = build_scenario(row), DeviceAssumptions(**s.get("device", {}))
    reference = run_reference(scn)
    out, series = {}, []
    for arm in arms:
        run = run_closed_loop(scn, arm, s.get("command_policy", "failed_only"), s.get("reported_power_decimals"),
                              adviser=(lambda _tracker: answer) if ARMS[arm].adviser else None, assume=assume)
        o = outcome(scn, run, reference)
        out[arm] = {**o, "commands": [{"second": c["k"], "command": c["name"], "unit": c["target"]} for c in run.commands],
                    "proposals": [{"asked_at": c["request_k"], "action": c["action"], "in_registry": c["action"] in REGISTRY, "disposition": c["disposition"],
                                   "decided_at": c["consumed_k"], "executed": c.get("executed")} for c in run.calls]}
        for k in range(scn.T):
            series.append({"arm": arm, "second": k, "event": int(scn.t0 <= k < scn.t1), "gate_open": int(run.gate[k]),
                           **{f"{u}_kw": round(float(run.p[k, j]), 3) for j, u in enumerate(scn.der_ids)},
                           **{f"{u}_controlled": int(run.controlled[k, j]) for j, u in enumerate(scn.der_ids)}})
    return {"configuration": row, "event_seconds": [scn.t0, scn.t1], "seconds": scn.T, "device": {"watchdog_s": assume.watchdog_s, "hold_exempt": assume.hold_exempt}, "arms": out}, series


def approval_end(s: dict, data: DataSet) -> tuple[dict, list[dict]]:
    version = s.get("version")
    if version not in VERSIONS:
        raise InvalidInput(f"'version' must be one of {', '.join(VERSIONS)}")
    rows = [{"history": h["id"], **{k: int(bool(v)) for k, v in expiry_scenario(h["case"], version).items()}} for h in data.json("controls/plan_histories.json")["expiry"]]
    met = Counter(k for r in rows for k, v in r.items() if k != "history" and v)
    return {"version": version, "part_of_the_reported_results": version == VERSIONS[0], "histories": len(rows), "checks_met_in": {k: met[k] for k in rows[0] if k != "history"}}, rows


def simulate(settings: str | Path, output: str | Path, directory: str | None = None) -> dict:
    s, data = read_settings(settings), DataSet(directory)
    result, rows = (closed_loop if s["kind"] == "closed_loop" else approval_end)(s, data)
    out = {"simulation": True, "settings": s, "result": result}
    write_json(Path(output) / "simulate.json", out)
    write_csv(Path(output) / ("trajectories.csv" if s["kind"] == "closed_loop" else "histories.csv"), rows)
    return out


def describe(out: dict) -> str:
    r = out["result"]
    if out["settings"]["kind"] == "approval_end":
        return "\n".join([f"end of an approval before its effect, version {r['version']}, {r['histories']} histories"]
                         + [f"  {k.replace('_', ' '):<44} met in {v}" for k, v in r["checks_met_in"].items()])
    c = r["configuration"]
    lines = [f"simulated closed loop: {c['config_id']}, {c['feeder']}, {c['condition']}, event from second {r['event_seconds'][0]} to {r['event_seconds'][1]}"]
    for arm, o in r["arms"].items():
        lines.append(f"  {arm:<28} curtailed {o['curtailment_kwh']:.3f} kWh; control in force: {'yes' if o['control'] else 'no'}; sent for approval: {o['escalations']}; unapproved irreversible actions: {o['unapproved']}")
    return "\n".join(lines)
