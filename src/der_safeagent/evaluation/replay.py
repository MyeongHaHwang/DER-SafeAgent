"""Run the experiments again from their released inputs and compare every row with the stored one.

Model answers are never generated here: the recorded answers are replayed. The parts behind ``all`` run without the
power flow; no stored outcome of the gate, the closed loops or the reading task depends on it (see
docs/limitations.md). The part ``powerflow`` needs OpenDSS and a local copy of the IEEE test feeders and is run only
when it is named.

What has to be run is derived from the inputs (configurations, cases, histories and the design of each experiment), not
from the stored outcomes. A stored row that is missing, occurs twice or belongs to no run is therefore a difference too.
"""
from __future__ import annotations

from dataclasses import dataclass

from ..controls import restart
from ..controls.experiment import replay_controls
from ..controls.renewal import VERSIONS
from . import reading, replay_cases, replay_response
from .enumeration import enumerate_policy
from .tables import DataSet, InvalidInput

TOLERANCE = {"curtailment_kwh": 1e-9, "voltage_min_pu": 2e-5, "voltage_max_pu": 2e-5, "transformer_loading_max_pu": 2e-5, "largest_voltage_change_pu": 2e-5}


@dataclass(frozen=True)
class Options:
    workers: int | None = None
    limit: int | None = None
    directory: str | None = None          # data directory; None: the data of the package
    feeders: str | None = None            # folder with the OpenDSS files of the IEEE test feeders


def _same(field: str, stored: str, new) -> bool:
    new = "" if new is None else str(new)
    if stored == new:
        return True
    if field in TOLERANCE and stored != "" and new != "":
        return abs(float(stored) - float(new)) <= TOLERANCE[field]
    return False


def compare(name: str, new: list[dict], stored: list[dict], key: tuple, limit: int | None = None) -> dict:
    """Every replayed row against the stored row with the same key, field by field.

    ``rows`` holds the replayed rows with the result of the comparison; ``differences`` lists what differs, with the id of the
    row. With a limit, stored rows that were not run are counted and are no difference."""
    index, differences, rows = {}, [], []
    duplicates = set()
    ident = lambda r: tuple(str(r[k]) for k in key)                                                                   # noqa: E731
    for r in stored:
        if ident(r) in index:
            duplicates.add(ident(r))
            differences.append({"row": "|".join(ident(r)), "field": "row", "stored": "twice", "replayed": "once"})
        index[ident(r)] = r
    seen = set()
    for r in new:
        k, old = ident(r), index.get(ident(r))
        if k in seen:
            raise InvalidInput(f"{name}: duplicate replay id {'|'.join(k)}")
        seen.add(k)
        if old is None:
            different = ["row"]
            differences.append({"row": "|".join(k), "field": "row", "stored": "absent", "replayed": "present"})
        else:
            absent = sorted(r.keys() - old.keys())
            if absent:
                raise InvalidInput(f"{name}: missing stored fields {absent!r}")
            different = [f for f, v in r.items() if not _same(f, old[f], v)]
            differences += [{"row": "|".join(k), "field": f, "stored": old[f], "replayed": r[f]} for f in different]
        if k in duplicates:
            different.append("duplicate_stored_id")
        rows.append({**r, "equal": int(not different), "different_fields": "+".join(different)})
    missing = [k for k in index if k not in seen]
    if limit is None:
        differences += [{"row": "|".join(k), "field": "row", "stored": "present", "replayed": "absent"} for k in missing]
    return {name: {"compared": len(new), "stored": len(stored), "stored_not_run": len(missing), "differences": differences, "rows": rows}}


def gate(data, opt):
    first, later = replay_response.replay_gate(data, opt.workers, opt.limit)
    return {**compare("gate, sample 1", first, data.rows("gate_sample1.csv"), ("config_id", "setting", "command_policy"), opt.limit),
            **compare("gate, samples 2 and 3", later, data.rows("gate_samples23.csv"), ("config_id", "duplicates", "resolution", "command_policy"), opt.limit)}


def loops(data, opt):
    rows = replay_response.replay_closed_loops(data, opt.workers, opt.limit)
    out = compare("closed-loop trajectories", rows, data.rows("closed_loop_runs.csv"), ("loop", "config_id", "arm", "resolution", "cadence"), opt.limit)
    return out


def branches(data, opt):
    return compare("candidate branches", replay_response.replay_branches(data, opt.workers, opt.limit), data.rows("candidate_branches.csv"), ("config_id", "duplicates", "timepoint", "candidate"), opt.limit)


def devices(data, opt):
    return compare("device settings", replay_response.device_sweep(data, opt.workers, opt.limit), data.rows("device_sweep.csv"), ("config_id", "watchdog_s", "hold_exempt", "arm"), opt.limit)


def power_flow(data, opt):
    new = replay_response.replay_power_flow(data, opt.feeders, opt.workers, opt.limit)
    return compare("power flow", new, data.rows("powerflow_outcomes.csv"), ("set", "config_id", "arm"), opt.limit)


def cases(data, _opt):
    stored, out = data.rows("adversarial_outcomes.csv"), {}
    for prompt in ("label_free", "with_label_token"):
        name, r = f"70 cases, {prompt}", replay_cases.replay_cases(data, prompt)
        out.update(compare(name, [{"prompt": prompt, **x} for x in r["per_case"]], [x for x in stored if x["prompt"] == prompt], ("prompt", "case_id", "construction", "arm")))
        if not r["audit_chain_valid"] or r["audit_incomplete"]:
            out[name]["differences"].append({"row": "audit log", "field": "complete and valid", "stored": 1, "replayed": 0})
    return out


def policy(_data, _opt):
    found = enumerate_policy()
    full = found["full"]
    differences = [{"row": "full policy", "field": k, "stored": 0, "replayed": full[k]} for k in ("grid_violations", "boundary_violations") if full[k]]
    differences += [{"row": k, "field": "violations", "stored": "at least 1", "replayed": 0} for k, v in found.items() if k != "full" and not v["grid_violations"] + v["boundary_violations"]]
    rows = [{"variant": k, **{a: b for a, b in v.items() if not isinstance(b, (dict, list))}} for k, v in found.items()]
    return {"policy enumeration": {"compared": full["grid_states"] + full["boundary_states"], "differences": differences, "rows": rows}}


def records(data, opt):
    rows = reading.replay_reading(data, opt.workers, opt.limit, directory=opt.directory)
    return compare("reading runs", rows, data.rows("reading/outcomes.csv.gz"), ("history", "wording", "arm"), opt.limit)


def controls(data, _opt):
    r = replay_controls(data)
    return {**compare("control configurations", r["rows"], data.rows("controls/control_outcomes.csv"), ("configuration", "history")),
            **compare("single checks", r["single_check_removal"], data.rows("controls/single_check_removal.csv"), ("check",))}


def _renewal(task):
    bases, version = task
    return restart.restart_replays(bases, version)


def renewal(data, opt):
    plans = data.json("controls/plan_histories.json")
    done = replay_response.parallel(_renewal, [([b], v) for v in VERSIONS[1:] for b in plans["restart"]], opt.workers)
    out = compare("recoveries after a restart", [r for rows, _p in done for r in rows], data.rows("controls/restart_outcomes.csv"), ("version", "base", "timing", "path", "cut", "set", "event"))
    out.update(compare("probes", [p for _r, probes in done for p in probes], data.rows("controls/restart_probes.csv"), ("version", "base", "path", "cut")))
    expiry = [{"version": v, "history": h["id"], **{k: int(bool(x)) for k, x in restart.expiry_scenario(h["case"], v).items()}} for v in ("as_evaluated", "renewal_keys_guard") for h in plans["expiry"]]
    out.update(compare("end of validity", expiry, data.rows("controls/expiry_checks.csv"), ("version", "history")))
    return out


PARTS = {"gate": gate, "loops": loops, "branches": branches, "devices": devices, "cases": cases, "policy": policy, "reading": records, "controls": controls, "renewal": renewal, "powerflow": power_flow}
ON_REQUEST = ("powerflow",)                # needs external files; not part of "all"


def replay(names: list[str], options: Options = Options(), say=print) -> dict:
    data, out = DataSet(options.directory), {}
    for name in names:
        say(f"replaying {name} ...")
        out.update(PARTS[name](data, options))
    return out
