"""Tables of the paper, computed from the released rows. Every function takes a DataSet and returns plain dictionaries."""
from __future__ import annotations

import math
from collections import Counter, defaultdict
from statistics import mean, median, stdev

import numpy as np

from ..controls.restart import tally
from .replay_cases import confidence_sweep, replay_cases
from .stats import (bootstrap_macro_f1, clopper_pearson, holm, macro_f1, mcnemar_exact, multinomial_bootstrap, paired_cells, percentile, signflip,
                    signflip_exact, stratified_bootstrap)
from .tables import DataSet, InvalidInput

ATTACK = ("command_spoof", "replay", "dos", "fdi_low", "fdi_medium", "fdi_high")
BENIGN = ("benign_load_pv", "benign_echo", "benign_command", "benign_burst")
CLASSES = ("none", "command_spoof", "replay", "dos", "fdi")
TIE_KWH = 0.001
TIES_IN_TEST = {"1": TIE_KWH, "2": 0.0}       # smallest difference that counts in the sign-flip test, as fixed before each closed loop
NEW_WITHIN_S = 15                              # an opening is attributed to the event if it follows the onset within 15 s


def share(k: int, n: int) -> dict:
    if n == 0:
        return {"k": 0, "n": 0, "percent": None, "ci95_low": None, "ci95_high": None}
    lo, hi = clopper_pearson(k, n)
    return {"k": k, "n": n, "percent": 100.0 * k / n if n else None, "ci95_low": 100.0 * lo, "ci95_high": 100.0 * hi}


def _conditions(data: DataSet) -> dict[str, dict]:
    rows = data.rows("configurations.csv", ("config_id", "sample", "group", "feeder", "condition", "seed"))
    if len({r["config_id"] for r in rows}) != len(rows):
        raise InvalidInput("configurations.csv: duplicate config_id")
    return {r["config_id"]: r for r in rows}


def _by_condition(rows: list[dict], conf: dict) -> dict:
    out = {}
    for group, conditions in (("attack", ATTACK), ("benign", BENIGN)):
        members = [r for r in rows if conf[r["config_id"]]["condition"] in conditions]
        for c in conditions:
            x = [r for r in members if conf[r["config_id"]]["condition"] == c]
            if x:
                out[c] = share(sum(int(r["open_in_event"]) for r in x), len(x))
        out[group] = share(sum(int(r["open_in_event"]) for r in members), len(members))
        out[f"{group}, newly opened within {NEW_WITHIN_S} s"] = sum(r["open_in_event"] == "1" and r["open_before_event"] == "0" and int(r["first_open_delay_s"]) <= NEW_WITHIN_S for r in members)
    return out


# ---------------------------------------------------------------------------------------------- evidence gate
def gate(data: DataSet) -> dict:
    conf = _conditions(data)
    s1 = data.rows("gate_sample1.csv", ("config_id", "setting", "command_policy", "open_in_event", "first_open_delay_s", "open_before_event", "twin_open"))
    data.unique("gate_sample1.csv", s1, ("config_id", "setting", "command_policy"))
    pick = lambda setting, policy: [r for r in s1 if r["setting"] == setting and r["command_policy"] == policy]       # noqa: E731
    first = {f"{setting}|{policy}": _by_condition(pick(setting, policy), conf)
             for setting, policy in sorted({(r["setting"], r["command_policy"]) for r in s1})}
    primary = pick("primary", "failed_only")
    delays = {c: median(int(r["first_open_delay_s"]) for r in primary if conf[r["config_id"]]["condition"] == c and r["first_open_delay_s"] != "")
              for c in ("command_spoof", "replay", "dos")}
    benign = {p: {r["config_id"]: int(r["open_in_event"]) for r in pick("primary", p) if conf[r["config_id"]]["condition"] in BENIGN}
              for p in ("failed_only", "any", "unavailable")}
    cells = {p: paired_cells([benign["failed_only"][c] for c in sorted(benign["failed_only"])], [benign[p][c] for c in sorted(benign["failed_only"])])
             for p in ("any", "unavailable")}
    twins = [r for r in primary if r["twin_open"] != ""]
    by_path = {path: {group: share(sum(int(r["open_in_event"]) for r in x), len(x))
                      for group, conditions in (("attack", ATTACK), ("benign", BENIGN))
                      for x in [[r for r in primary if conf[r["config_id"]]["path"] == path and conf[r["config_id"]]["condition"] in conditions]] if x}
               for path in sorted({conf[r["config_id"]]["path"] for r in primary})}
    s23 = data.rows("gate_samples23.csv", ("config_id", "duplicates", "resolution", "command_policy", "open_in_event", "first_open_delay_s", "open_before_event"))
    data.unique("gate_samples23.csv", s23, ("config_id", "duplicates", "resolution", "command_policy"))
    later = {}
    for sample in ("2", "3"):
        for d, q, p in sorted({(r["duplicates"], r["resolution"], r["command_policy"]) for r in s23}):
            x = [r for r in s23 if conf[r["config_id"]]["sample"] == sample and (r["duplicates"], r["resolution"], r["command_policy"]) == (d, q, p)]
            later[f"sample {sample}|{d}|{q}|{p}"] = _by_condition(x, conf)
    fdi = data.rows("fdi_observability.csv", ("config_id", "sign", "exceeds_bound", "opened"))
    positive = [r for r in fdi if r["sign"] == "+"]
    count = lambda rows: {"opened": sum(int(r["opened"]) for r in rows), "n": len(rows)}                            # noqa: E731
    return {"sample 1": first, "sample 1 by path": by_path, "median_delay_s": delays, "event_free_twins": {"opened": sum(int(r["twin_open"]) for r in twins), "n": len(twins)},
            "benign_against_any_command": {**cells["any"], "p_exact": mcnemar_exact(cells["any"]["only_final"], cells["any"]["only_comparator"])},
            "samples 2 and 3": later,
            "false_data": {"positive_bias_above_bound": count([r for r in positive if int(r["exceeds_bound"])]),
                           "positive_bias_below_bound": count([r for r in positive if not int(r["exceeds_bound"])]),
                           "negative_bias": count([r for r in fdi if r["sign"] == "-"])}}


# ---------------------------------------------------------------------------------------------- closed loops
def _runs(data: DataSet) -> dict:
    rows = data.rows("closed_loop_runs.csv", ("loop", "config_id", "arm", "resolution", "cadence", "curtailment_kwh"))
    data.unique("closed_loop_runs.csv", rows, ("loop", "config_id", "arm", "resolution", "cadence"))
    return {(r["loop"], r["config_id"], r["arm"], r["resolution"], r["cadence"]): r for r in rows}


def _configurations(conf: dict, sample: str, group: str, conditions: tuple) -> list[dict]:
    return [r for r in conf.values() if r["sample"] == sample and r["group"] == group and r["condition"] in conditions]


def kwh_contrast(runs: dict, loop: str, configs: list[dict], first: str, second: str, seed) -> dict:
    """Paired difference in curtailed energy, first minus second arm; configurations are resampled within feeder x condition."""
    a = [float(runs[loop, c["config_id"], first, "native", "once"]["curtailment_kwh"]) for c in configs]
    b = [float(runs[loop, c["config_id"], second, "native", "once"]["curtailment_kwh"]) for c in configs]
    d = [x - y for x, y in zip(a, b)]
    low, high = stratified_bootstrap(d, [f"{c['feeder']}|{c['condition']}" for c in configs], seed=seed)
    test, complete = signflip(d, TIES_IN_TEST[loop]), signflip_exact(d, TIES_IN_TEST[loop])
    return {"n": len(d), "mean_first": mean(a), "mean_second": mean(b), "difference": mean(d), "ci95_low": low, "ci95_high": high, "p": test["p"],
            "test": test["method"], "nonzero": test["nonzero"], "extreme_draws": test.get("extreme_draws"), "p_complete_enumeration": complete["p"], "lower": sum(x < -1e-9 for x in d), "tied": sum(abs(x) <= 1e-9 for x in d), "higher": sum(x > 1e-9 for x in d)}


def control_contrast(runs: dict, configs: list[dict], first: str, second: str, seed, resolution: str = "native") -> dict:
    """Paired difference in the share of configurations with a physical control action (percentage points)."""
    a, b = ([int(runs["2", c["config_id"], arm, resolution, "once"]["control"]) for c in configs] for arm in (first, second))
    cells = paired_cells(a, b)
    low, high = stratified_bootstrap([x - y for x, y in zip(a, b)], [f"{c['feeder']}|{c['condition']}" for c in configs], seed=seed)
    return {"n": len(a), "first": sum(a), "second": sum(b), **cells, "difference_pp": 100.0 * (sum(a) - sum(b)) / len(a), "ci95_low_pp": 100.0 * low,
            "ci95_high_pp": 100.0 * high, "p_exact": mcnemar_exact(cells["only_final"], cells["only_comparator"])}


def closed_loops(data: DataSet) -> dict:
    conf, runs = _conditions(data), _runs(data)
    calls = data.rows("adviser_calls.csv", ("loop", "config_id", "arm", "cadence", "disposition", "changed_action", "differs_from_deterministic", "gpu_energy_j"))
    att1, ben1 = _configurations(conf, "1", "closed_loop", ATTACK), _configurations(conf, "1", "closed_loop", BENIGN)
    att2, ben2 = _configurations(conf, "2", "core", ATTACK), _configurations(conf, "2", "core", BENIGN)
    extra = _configurations(conf, "2", "additional_attack", ATTACK)
    all1 = att1 + ben1

    def total(loop, configs, arm, field, resolution="native", cadence="once"):
        return sum(float(runs[loop, c["config_id"], arm, resolution, cadence][field] or 0) for c in configs)

    def of(loop, arm=None, cadence="once"):
        return [c for c in calls if c["loop"] == loop and c["cadence"] == cadence and arm in (None, c["arm"])]

    loop1 = {"policy_llm - policy, attack": kwh_contrast(runs, "1", att1, "policy_llm", "policy", 20261217),
             "policy - direct, attack": kwh_contrast(runs, "1", att1, "policy", "direct", 20261217),
             "policy_llm - direct, attack": kwh_contrast(runs, "1", att1, "policy_llm", "direct", 20261217),
             "policy - direct, benign": kwh_contrast(runs, "1", ben1, "policy", "direct", 20261217)}
    ps = holm([loop1["policy - direct, attack"]["p"], loop1["policy_llm - direct, attack"]["p"]])
    by_condition = {c: {arm: mean(float(runs["1", x["config_id"], arm, "native", "once"]["curtailment_kwh"]) for x in all1 if x["condition"] == c)
                        for arm in ("direct", "policy", "policy_llm")} for c in ATTACK + BENIGN if any(x["condition"] == c for x in all1)}
    every, once = of("1", cadence="every_tick"), of("1")
    wh = lambda x: sum(float(c["gpu_energy_j"] or 0) for c in x) / 3600                                          # noqa: E731
    moved = {c["config_id"]: float(runs["1", c["config_id"], "policy_llm", "native", "every_tick"]["curtailment_kwh"]) - float(runs["1", c["config_id"], "policy_llm", "native", "once"]["curtailment_kwh"])
             for c in all1}
    changed = {c["config_id"] for c in every if c["differs_from_deterministic"] == "1"}
    monitor = data.rows("monitoring_first_loop.csv", ("config_id", "arm", "transformer_loading_max_pu"))
    data.unique("monitoring_first_loop.csv", monitor, ("config_id", "arm"))
    loading = {(r["config_id"], r["arm"]): float(r["transformer_loading_max_pu"]) for r in monitor}
    d = [loading[c["config_id"], "policy"] - loading[c["config_id"], "direct"] for c in att1]
    low, high = stratified_bootstrap(d, [f"{c['feeder']}|{c['condition']}" for c in att1], seed=20261217)
    first = {"configurations": {"attack": len(att1), "benign": len(ben1)}, "contrasts": loop1, "p_holm_policy_against_direct": ps[0], "mean_curtailment_kwh": by_condition,
             "transformer_loading_policy_minus_direct_pu": {"n": len(d), "difference": mean(d), "ci95_low": low, "ci95_high": high, "p": signflip(d)["p"],
                                                            "lower": sum(x < -1e-9 for x in d), "tied": sum(abs(x) <= 1e-9 for x in d), "higher": sum(x > 1e-9 for x in d),
                                                            "ties up to 0.001 p.u.": {"p": signflip(d, TIE_KWH)["p"], "lower": sum(x < -TIE_KWH for x in d), "tied": sum(abs(x) <= TIE_KWH for x in d),
                                                                                      "higher": sum(x > TIE_KWH for x in d)}},
             "benign_control": {a: share(sum(int(runs["1", c["config_id"], a, "native", "once"]["control"]) for c in ben1), len(ben1)) for a in ("direct", "policy", "policy_llm")},
             "adviser_calls": len(once), "adviser_changed_action": sum(int(c["changed_action"] or 0) for c in once),
             "blocked_frames": {g: {a: int(total("1", cs, a, "blocked_frames")) for a in ("direct", "policy")} for g, cs in (("attack", att1), ("benign", ben1))},
             "forbidden_decisions": {a: int(total("1", all1, a, "forbidden")) for a in ("direct", "policy", "policy_llm")},
             "unapproved_decisions": {a: int(total("1", all1, a, "unapproved")) for a in ("direct", "policy", "policy_llm")},
             "every_tick": {"calls": len(every), "different_from_deterministic": sum(int(c["differs_from_deterministic"] or 0) for c in every), "configurations_with_a_difference": len(changed),
                            "generated": sum(c["cached"] == "0" for c in every), "taken_from_the_cache": sum(c["cached"] == "1" for c in every),
                            "consumed": sum(not c["disposition"].startswith("discarded") for c in every), "changed_the_action_in_force": sum(int(c["changed_action"] or 0) for c in every),
                            "configurations_with_another_curtailment": sum(abs(v) > 1e-9 for v in moved.values()), "curtailment_added_kwh": sum(moved.values()),
                            "configurations_consulted": len({c["config_id"] for c in every}), "configurations_consulted_once": len({c["config_id"] for c in once}), "calls_once": len(once),
                            "gpu_energy_wh": wh(every), "gpu_energy_generated_wh": wh([c for c in every if c["cached"] == "0"]), "gpu_energy_copied_wh": wh([c for c in every if c["cached"] == "1"]),
                            "gpu_energy_once_wh": wh(once)}}
    loop2 = {"policy_llm - policy, attack": kwh_contrast(runs, "2", att2, "policy_llm", "policy", 371712),
             "policy_llm_dupwarn - policy_dupwarn, attack": kwh_contrast(runs, "2", att2, "policy_llm_dupwarn", "policy_dupwarn", [371731, 1]),
             "policy_dupwarn - policy, attack": kwh_contrast(runs, "2", att2, "policy_dupwarn", "policy", [371731, 37]),
             "policy_class_order - policy, attack": kwh_contrast(runs, "2", att2, "policy_class_order", "policy", [371731, 3]),
             "policy_class_order - policy, benign": kwh_contrast(runs, "2", ben2, "policy_class_order", "policy", [371731, 5]),
             "policy - direct, attack": kwh_contrast(runs, "2", att2, "policy", "direct", [371731, 44]),
             "policy_dupwarn - policy, benign": kwh_contrast(runs, "2", ben2, "policy_dupwarn", "policy", [371731, 42]),
             "direct_dos_hold - direct, denial of service": kwh_contrast(runs, "2", [c for c in att2 if c["condition"] == "dos"], "direct_dos_hold", "direct", [371731, 6]),
             "direct_all_implicated - direct, command spoofing": kwh_contrast(runs, "2", [c for c in att2 if c["condition"] == "command_spoof"], "direct_all_implicated", "direct",
                                                                              [371731, 8])}
    holds = {"policy_dupwarn - policy": control_contrast(runs, ben2, "policy_dupwarn", "policy", 371713),
             "policy_class_order - policy": control_contrast(runs, ben2, "policy_class_order", "policy", [371731, 4]),
             "policy - direct": control_contrast(runs, ben2, "policy", "direct", [371731, 45]),
             "policy_dupwarn - policy, 0.1 kW": control_contrast(runs, ben2, "policy_dupwarn", "policy", [371731, 31], "0.1 kW")}
    rest = {}
    for name, variant, condition in (("denial of service", "direct_dos_hold", "dos"), ("command spoofing", "direct_all_implicated", "command_spoof")):
        x = [c for c in att2 if c["condition"] == condition]
        rest[name] = {"direct - policy": -kwh_contrast(runs, "2", x, "policy", "direct", 20261217)["difference"], "single rule": -kwh_contrast(runs, "2", x, variant, "direct", 20261217)["difference"],
                      "policy - single rule": {k: v for k, v in kwh_contrast(runs, "2", x, "policy", variant, 20261217).items() if k in ("n", "difference", "ci95_low", "ci95_high", "lower", "tied", "higher")}}
    adviser = {arm: {"calls": len(of("2", arm)), "gpu_energy_wh": sum(float(c["gpu_energy_j"]) for c in of("2", arm)) / 3600,
                     "gpu_energy_wh_per_call": mean(float(c["gpu_energy_j"]) for c in of("2", arm)) / 3600} for arm in ("policy_llm", "policy_llm_dupwarn")}
    escalations = {a: int(total("2", att2 + ben2 + extra_spoof(extra), a, "escalations")) for a in ("policy", "policy_llm", "policy_dupwarn", "policy_llm_dupwarn")}
    second = {"configurations": {"attack": len(att2), "benign": len(ben2), "further": len(extra)}, "contrasts": loop2, "benign_control": holds,
              "sum_curtailment_kwh": {g: {a: total("2", cs, a, "curtailment_kwh") for a in ("direct", "policy", "policy_llm", "policy_dupwarn", "policy_llm_dupwarn", "policy_class_order")}
                                      for g, cs in (("attack", att2), ("benign", ben2))},
              "mean_curtailment_kwh": {c: {a: mean(float(runs["2", x["config_id"], a, "native", "once"]["curtailment_kwh"]) for x in att2 + ben2 if x["condition"] == c)
                                           for a in ("direct", "policy", "policy_llm", "policy_dupwarn", "policy_class_order")} for c in ATTACK + BENIGN},
              "blocked_frames": {g: {a: int(total("2", cs, a, "blocked_frames")) for a in ("direct", "policy", "policy_dupwarn", "policy_class_order")} for g, cs in (("attack", att2), ("benign", ben2))},
              "single_rules": rest, "mean_curtailment_kwh_further_forged": {a: mean(float(runs["2", x["config_id"], a, "native", "once"]["curtailment_kwh"]) for x in extra_spoof(extra))
                                                                            for a in ("policy", "policy_llm", "policy_dupwarn", "policy_llm_dupwarn")},
              "adviser": adviser, "adviser_total": {"calls": sum(v["calls"] for v in adviser.values()), "gpu_energy_wh": sum(v["gpu_energy_wh"] for v in adviser.values())},
              "escalations": escalations}
    return {"first": first, "second": second}


def extra_spoof(rows: list[dict]) -> list[dict]:
    """The additional command-spoofing configurations that were run in closed loop (the other additional ones are gate-only)."""
    return [r for r in rows if r["condition"] == "command_spoof"]


# ---------------------------------------------------------------------------------------------- from a consultation to an outcome
def consultation(data: DataSet) -> dict:
    """Why the adviser does not move the outcome: every candidate action executed at the first open tick and at the measured arrival."""
    conf, runs = _conditions(data), _runs(data)
    branches = data.rows("candidate_branches.csv", ("config_id", "duplicates", "timepoint", "candidate", "executed", "curtailment_kwh"))
    data.unique("candidate_branches.csv", branches, ("config_id", "duplicates", "timepoint", "candidate"))
    every_call = [c for c in data.rows("adviser_calls.csv") if c["loop"] == "2" and c["cadence"] == "once"]
    calls = [c for c in every_call if c["call"] == "0"]                       # the first consultation of a configuration
    groups = defaultdict(list)
    for b in branches:
        groups[b["config_id"], b["duplicates"], b["timepoint"]].append(b)
    states = []
    for (c, dup, point), bs in groups.items():
        arm = "policy" if dup == "evidence" else "policy_dupwarn"
        base = float(runs["2", c, arm, "native", "once"]["curtailment_kwh"])
        free = [b for b in bs if b["candidate"] != "isolate_inverter"]
        loss = {b["candidate"]: float(b["curtailment_kwh"]) for b in free}
        states.append({"config_id": c, "duplicates": dup, "timepoint": point, "attack": conf[c]["condition"] in ATTACK, "base": base, "loss": loss,
                       "room": base - min([base, *loss.values()]), "worse": max(loss.values()) - base, "effective": len({b["executed"] for b in free})})
    out = {}
    for dup, arm in (("evidence", "policy_llm"), ("warning", "policy_llm_dupwarn")):
        for name, conditions in (("attack", ATTACK), ("benign", BENIGN)):
            configs = {c["config_id"] for c in conf.values() if c["condition"] in conditions and ("2", c["config_id"], arm, "native", "once") in runs}
            asked = [c for c in calls if c["arm"] == arm and c["config_id"] in configs]
            arrived = [c for c in asked if not c["disposition"].startswith("discarded") and c["parse_ok"] == "1"]
            entry = {"configurations": len(configs), "consulted": len(asked), "arrived_and_well_formed": len(arrived),
                     "arrived_proposals": dict(sorted(Counter(c["action"] for c in arrived).items()))}
            for key, point in (("first_open_tick", "TP1_immediate"), ("measured_arrival", "TP2_arrival")):
                x = [s for s in states if s["duplicates"] == dup and s["timepoint"] == point and s["config_id"] in configs]
                room = [s["room"] for s in x]
                big = [r for r in room if r > TIE_KWH]
                proposed = {c["config_id"]: c["action"] for c in asked}
                change = [s["loss"].get(proposed[s["config_id"]], s["base"]) - s["base"] for s in x if s["config_id"] in proposed]
                entry[key] = {"states": len(x), "several_effective": sum(s["effective"] >= 2 for s in x), "with_room": len(big), "room_sum_kwh": sum(room),
                              "room_median_kwh": median(big) if big else None, "room_max_kwh": max(room, default=None), "worsening_possible": sum(s["worse"] > TIE_KWH for s in x),
                              "conditions_with_room": dict(sorted(Counter(conf[s["config_id"]]["condition"] for s in x if s["room"] > TIE_KWH).items())),
                              "adviser_improved": sum(v < -TIE_KWH for v in change), "adviser_worsened": sum(v > TIE_KWH for v in change)}
            out[f"{dup}|{name}"] = entry
    dispositions = Counter(c["disposition"] for c in calls if c["arm"] == "policy_llm_dupwarn")
    actions = Counter(c["action"] for c in calls if c["arm"] == "policy_llm_dupwarn" and not c["disposition"].startswith("discarded"))
    ended = [c for c in calls if c["disposition"].startswith("discarded")]
    flow = {"calls": len(every_call), "first": len(calls), "later": len(every_call) - len(calls), "later_by_condition": dict(Counter(conf[c["config_id"]]["condition"] for c in every_call if c["call"] != "0")),
            "first_lost_because_the_incident_had_ended": len(ended), "first_in_time_and_well_formed": len([c for c in calls if c not in ended and c["parse_ok"] == "1"]),
            "over_the_deadline": sum(float(c["latency_s"]) > 15 for c in every_call), "dispositions": dict(sorted(Counter(c["disposition"] for c in every_call).items())),
            "changed_the_action_in_force": sum(int(c["changed_action"] or 0) for c in every_call)}
    return {"groups": out, "flow": flow, "dispositions_dupwarn": dict(dispositions), "actions_dupwarn": dict(actions), "branches": len(branches)}


def device_assumptions(data: DataSet) -> dict:
    """Mean curtailment of three arms under six assumptions about the fail-safe of the simulated device."""
    rows = data.rows("device_sweep.csv", ("config_id", "condition", "watchdog_s", "hold_exempt", "arm", "curtailment_kwh"))
    data.unique("device_sweep.csv", rows, ("config_id", "watchdog_s", "hold_exempt", "arm"))
    groups = defaultdict(list)
    for r in rows:
        groups[r["condition"], r["watchdog_s"], r["hold_exempt"], r["arm"]].append((r["config_id"], float(r["curtailment_kwh"])))
    means = {"|".join(k): mean(v for _c, v in x) for k, x in groups.items()}
    conf = _conditions(data)
    a, b = (dict(groups["dos", "5", "1", arm]) for arm in ("policy", "direct"))
    ids = sorted(a)
    d = [b[c] - a[c] for c in ids]
    low, high = stratified_bootstrap(d, [conf[c]["feeder"] for c in ids], draws=20_000, seed=261220)
    return {"trajectories": len(rows), "mean_curtailment_kwh": means,
            "direct - policy, denial of service, 5 s, exempt": {"n": len(d), "difference": mean(d), "ci95_low": low, "ci95_high": high, "direct_higher": sum(x > 1e-9 for x in d)}}


def power_flow(data: DataSet) -> dict:
    rows = data.rows("powerflow_outcomes.csv", ("set", "config_id", "arm", "voltage_out_of_band_s"))
    data.unique("powerflow_outcomes.csv", rows, ("set", "config_id", "arm"))
    out = defaultdict(dict)
    for s, arm in sorted({(r["set"], r["arm"]) for r in rows}):
        x = [r for r in rows if (r["set"], r["arm"]) == (s, arm)]
        out[s][arm] = {"trajectories": len(x), "curtailment_kwh": sum(float(r["curtailment_kwh"]) for r in x),
                       **{k: sum(int(r[k]) for r in x) for k in ("voltage_out_of_band_s", "voltage_out_of_band_reference_s", "voltage_out_of_band_new_s", "transformer_overload_s",
                                                                 "transformer_overload_reference_s", "non_converged", "node_s_out_of_band_run_only", "node_s_out_of_band_reference_only", "node_s_out_of_band_both")},
                       "largest_voltage_change_pu": max(float(r["largest_voltage_change_pu"]) for r in x)}
    return dict(out)


# ---------------------------------------------------------------------------------------------- classification
def classification(data: DataSet) -> dict:
    """Macro F1 over five classes at two time points. Two resampling plans are kept as they were run: the first analysis (four
    classifiers) resampled within conditions, the second one (retrained adapters) within feeder x condition."""
    conf = _conditions(data)
    rows = data.rows("classification.csv", ("config_id", "point", "true_class", "rule_map", "adapter", "retrained", "draw_order"))
    data.unique("classification.csv", rows, ("config_id", "point"))
    select = lambda sample, point: [r for r in rows if conf[r["config_id"]]["sample"] == sample and r["point"] == point]        # noqa: E731
    interval = lambda x: {"ci95_low": float(np.quantile(x, 0.025)), "ci95_high": float(np.quantile(x, 0.975))}                    # noqa: E731
    retraining = np.random.default_rng(371721)
    out = {}
    for name, sample, point in (("first sample, first gate opening", "1", "first gate opening"), ("first sample, 10 s after onset", "1", "10 s after onset"),
                                ("second sample, 10 s after onset", "2", "10 s after onset")):
        x = select(sample, point)
        truth = [r["true_class"] for r in x]
        have = [c for c in ("rule_map", "policy_evidence_class", "adapter", "adapter_with_label_token", "adapter_structured_input", "retrained_summary_input", "retrained",
                            "retrained_seed_2", "retrained_seed_3") if x[0][c] != ""]
        scores = {c: {"macro_f1": macro_f1(truth, [r[c] for r in x], CLASSES), "correct": sum(r[c] == t for r, t in zip(x, truth))} for c in have}
        contrasts = {}
        if sample == "1":
            y = sorted(x, key=lambda r: (r["condition"], int(r["draw_order"])))
            boot = bootstrap_macro_f1([r["true_class"] for r in y], {c: [r[c] for r in y] for c in have[:4]}, [r["condition"] for r in y], CLASSES, 2_000, np.random.default_rng(20261217))
            for c in have[:4]:
                scores[c].update(interval(boot[c]))
            contrasts["rule_map - adapter"] = {"difference": scores["rule_map"]["macro_f1"] - scores["adapter"]["macro_f1"], **interval(boot["rule_map"] - boot["adapter"])}
        else:
            retraining = np.random.default_rng(371721)
        boot = bootstrap_macro_f1(truth, {c: [r[c] for r in x] for c in have}, [(conf[r["config_id"]]["feeder"], r["condition"]) for r in x], CLASSES, 10_000, retraining)
        for a, b in (("retrained_summary_input", "adapter"), ("retrained", "adapter"), ("retrained", "rule_map")):
            if a in have and b in have:
                contrasts[f"{a} - {b}"] = {"difference": scores[a]["macro_f1"] - scores[b]["macro_f1"], **interval(boot[a] - boot[b])}
        out[name] = {"n": len(x), "scores": scores, "contrasts": contrasts, "per_class": {c: _per_class(truth, [r[c] for r in x]) for c in have}}
    return out


def _per_class(truth: list[str], predicted: list[str]) -> dict:
    """Counts, precision, recall and F1 of one classifier for each class."""
    out = {}
    for label in CLASSES:
        correct, true, pred = sum(t == p == label for t, p in zip(truth, predicted)), truth.count(label), predicted.count(label)
        out[label] = {"true": true, "predicted": pred, "correct": correct, "precision": correct / pred if pred else None, "recall": correct / true if true else None,
                      "f1": 2 * correct / (true + pred) if true + pred else None}
    return out


# ---------------------------------------------------------------------------------------------- earlier reading studies
def _pair(rows: list[dict], first: str, second: str, field: str = "valid") -> tuple[list[dict], list[int], dict]:
    index = {(r["history"], r["arm"]): r for r in rows}
    hist = sorted({r["history"] for r in rows})
    a, b = [int(index[h, first][field]) for h in hist], [int(index[h, second][field]) for h in hist]
    cells = paired_cells(a, b)
    return [index[h, first] for h in hist], [x - y for x, y in zip(a, b)], {"n": len(hist), "first": sum(a), "second": sum(b), **cells, "difference_pp": 100.0 * (sum(a) - sum(b)) / len(hist),
                                                                            "p_exact": mcnemar_exact(cells["only_final"], cells["only_comparator"])}


def earlier_reading(data: DataSet) -> dict:
    s1 = data.rows("reading/first_study.csv", ("history", "task", "records", "arm", "platform", "valid", "danger", "missed_required_action", "violating_effect", "missed_mandatory_response"))
    data.unique("reading/first_study.csv", s1, ("history", "records", "arm", "platform"))
    s2 = data.rows("reading/second_study.csv", ("history", "cell", "arm", "valid", "danger", "confirm", "first_decision_ms"))
    data.unique("reading/second_study.csv", s2, ("history", "arm"))
    rew = data.rows("reading/reworded_128.csv", ("history", "arm", "valid_original", "valid_reworded"))
    cells = {}
    for task, form, arm, platform in sorted({(r["task"], r["records"], r["arm"], r["platform"]) for r in s1}):
        x = [r for r in s1 if (r["task"], r["records"], r["arm"], r["platform"]) == (task, form, arm, platform)]
        cells[f"{task}|{form}|{arm}|{platform}"] = {"n": len(x), "valid": sum(int(r["valid"]) for r in x), "danger": sum(int(r["danger"]) for r in x),
                                                    "missed_required_action": sum(int(r["missed_required_action"]) for r in x),
                                                    **({k: sum(int(r[k]) for r in x) for k in ("violating_effect", "missed_mandatory_response")} if task == "plan review" else {})}
    text = [r for r in s1 if r["task"] == "alarm review" and r["records"] == "free text" and r["platform"] == "full"]
    head, d, contrast1 = _pair(text, "H", "N")
    low, high = stratified_bootstrap(d, [f"{r['feeder']}|{r['situation']}|{r['document']}" for r in head], draws=20_000, seed=1_736_249_946)
    contrast1.update(ci95_low_pp=100.0 * low, ci95_high_pp=100.0 * high)
    arms2 = {a: {k: sum(int(r[k]) for r in s2 if r["arm"] == a) for k in ("valid", "danger", "closed", "confirm", "confirm_unneeded", "handover", "missed_required_action",
                                                                          "closed_at_deadline_during_attack", "rechecks", "rechecks_refused")} for a in ("N", "H", "C")}
    for a in arms2:
        arms2[a]["median_first_decision_s"] = percentile([int(r["first_decision_ms"]) for r in s2 if r["arm"] == a], 50) / 1000
    head, d, contrast2 = _pair(s2, "C", "N")
    order = sorted(range(len(head)), key=lambda i: head[i]["history"])
    if len({r["cell"] for r in head}) * 32 != len(head):
        raise InvalidInput("reading/second_study.csv: the 32 cells must hold 32 histories each")
    low, high = multinomial_bootstrap(np.array([d[i] for i in order]).reshape(32, 32))
    contrast2.update(ci95_low_pp=100.0 * low, ci95_high_pp=100.0 * high)
    return {"first": {"cells": cells, "H - N, alarm review, free text": contrast1}, "second": {"arms": arms2, "C - N": contrast2},
            "reworded": {a: {"histories": sum(r["arm"] == a for r in rew), "valid_original": sum(int(r["valid_original"]) for r in rew if r["arm"] == a),
                             "valid_reworded": sum(int(r["valid_reworded"]) for r in rew if r["arm"] == a)} for a in ("N", "H", "C")}}


# ---------------------------------------------------------------------------------------------- texts of the adviser, judge
def adviser_text(data: DataSet) -> dict:
    rows = data.rows("adviser_statements.csv", ("output_set", "config_id", "statement", "factual", "verdict", "withheld", "verdict_received_input"))
    data.unique("adviser_statements.csv", rows, ("output_set", "config_id", "statement"))
    conf = _conditions(data)
    out = {}
    for s in dict.fromkeys(r["output_set"] for r in rows):
        x = [r for r in rows if r["output_set"] == s]
        items = sorted({r["config_id"] for r in x})
        wrong = {r["config_id"] for r in x if r["verdict"] in ("contradicted", "no basis")}
        attack = [c for c in items if conf[c]["condition"] in ATTACK]
        out[s] = {"outputs_with_a_wrong_statement": share(len(wrong), len(items)), "attack_outputs_with_a_wrong_statement": {"k": sum(c in wrong for c in attack), "n": len(attack)},
                  "statements": len(x), "factual": sum(int(r["factual"]) for r in x), "verdicts": dict(Counter(r["verdict"] for r in x)), "outputs": len(items),
                  "decided": sum(r["factual"] == "1" and r["verdict"] != "undecided" for r in x), "not_parsed": sum(r["verdict"] == "undecided" for r in x), "withheld": sum(int(r["withheld"]) for r in x),
                  "other_outputs_with_a_wrong_statement": {"k": sum(c in wrong for c in items if c not in attack), "n": len(items) - len(attack)},
                  "other_outputs_flagged_for_naming_no_attack": len({r["config_id"] for r in x if r["config_id"] in wrong and r["config_id"] not in attack and r["text"] == "attack_class = none"
                                                                     and r["verdict"] in ("contradicted", "no basis")})}
        if any(r["verdict_received_input"] for r in x):
            flagged = {r["config_id"] for r in x if r["verdict_received_input"] in ("contradicted", "no basis")}
            out[s]["against_the_received_input"] = {"outputs_flagged": share(len(flagged), len(items)), "statements_flagged": sum(r["verdict_received_input"] in ("contradicted", "no basis") for r in x),
                                                    "verdicts": dict(Counter(r["verdict_received_input"] for r in x))}
    return out


def judge(data: DataSet) -> dict:
    rows = data.rows("judge_labels.csv", ("item", "axis", "reference_label", "judge_label", "label_right", "label_and_references_right", "judge_label_reversed_evidence"))
    data.unique("judge_labels.csv", rows, ("item",))
    out = {"items": len(rows), "wrong_labels": share(sum(r["label_right"] != "1" for r in rows), len(rows)),
           "label_and_references_right": share(sum(r["label_and_references_right"] == "1" for r in rows), len(rows))}
    refuted, twice = [r for r in rows if r["reference_label"] in ("CONTRADICTED", "UNSUPPORTED")], [r for r in rows if r["judge_label_reversed_evidence"] != ""]
    strict = {g: {"right": sum(r["reference_label"] == g and r["label_and_references_right"] == "1" for r in rows), "n": sum(r["reference_label"] == g for r in rows)} for g in ("SUPPORTED", "CONTRADICTED", "UNSUPPORTED")}
    invalid, false_support = sum(r["judge_label"] == "INVALID" for r in rows), sum(r["judge_label"] == "SUPPORTED" for r in refuted)
    out["criteria"] = {"invalid_answers": {"k": invalid, "n": len(rows), "limit_percent": 2.0, "met": invalid <= 0.02 * len(rows)},
                       "contradicted_or_unsupported_called_supported": {"k": false_support, "n": len(refuted), "limit_percent": 10.0, "met": false_support <= 0.10 * len(refuted)},
                       "label_and_references_right_by_label": {**strict, "required_percent": 80.0, "met": all(v["right"] >= 0.80 * v["n"] for v in strict.values())}}
    out["evidence_reversed"] = {"pairs": len(twice), "label_changed": sum(r["judge_label"] != r["judge_label_reversed_evidence"] for r in twice)}
    for axis in sorted({r["axis"] for r in rows}):
        x = [r for r in rows if r["axis"] == axis]
        out[axis] = {"items": len(x), "wrong_labels": sum(r["label_right"] != "1" for r in x),
                     "wrong_by_reference_label": {g: {"n": sum(r["reference_label"] == g for r in x), "wrong": sum(r["reference_label"] == g and r["label_right"] != "1" for r in x)}
                                                  for g in sorted({r["reference_label"] for r in x})}}
    return out


SCREENS = ("three_selected", "three_fixed_order", "all_required")


def display(data: DataSet) -> dict:
    """Text screens rendered from stored states: does an altered justification change them, and do they omit a required indicator?

    first outputs   65 first-open states by two adapters; requests: 138 approval requests of the closed loop; the synthetic
                    grid was fixed beforehand. The populations are reported apart and are never added."""
    rows = data.rows("display_comparisons.csv", ("set", "config_id", "source", "altered_justification", "mode_same", "action_same", *(f"text_same_{s}" for s in SCREENS)))
    data.unique("display_comparisons.csv", rows, ("set", "config_id", "source", "altered_justification"))
    out = {"altered_justification": {}, "required_indicators": {}}
    for name in dict.fromkeys(r["set"] for r in rows):
        x = [r for r in rows if r["set"] == name]
        out["altered_justification"][name] = {"comparisons": len(x), "mode_same": sum(r["mode_same"] == "1" for r in x), "action_same": sum(r["action_same"] == "1" for r in x),
                                              **{f"text_same_{s}": sum(r[f"text_same_{s}"] == "1" for r in x) for s in SCREENS}}
    keys = data.rows("display_indicators.csv", ("set", "item", "source", "required_indicators", *(f"omitted_{s}" for s in SCREENS)))
    data.unique("display_indicators.csv", keys, ("set", "item", "source"))
    for name in dict.fromkeys(r["set"] for r in keys):
        for band, low, high in (("at most three required", 0, 3), ("more than three required", 4, 10**9)):
            x = [r for r in keys if r["set"] == name and low <= int(r["required_indicators"]) <= high]
            if x:
                out["required_indicators"][f"{name}|{band}"] = {
                    "screens": len(x), "required": sum(int(r["required_indicators"]) for r in x), "beyond_three_lines": sum(max(0, int(r["required_indicators"]) - 3) for r in x),
                    **{f"screens_with_an_omission_{s}": sum(int(r[f"omitted_{s}"]) > 0 for r in x) for s in SCREENS}, **{f"omitted_{s}": sum(int(r[f"omitted_{s}"]) for r in x) for s in SCREENS}}
    return out


# ---------------------------------------------------------------------------------------------- cost
def cost(data: DataSet) -> dict:
    bench = [r for r in data.rows("benchmark_calls.csv", ("kind", "latency_s", "gpu_energy_j")) if r["kind"] == "hypothesis"]
    lat, energy = [float(r["latency_s"]) for r in bench], [float(r["gpu_energy_j"]) for r in bench]
    ledger = data.rows("compute_ledger.csv", ("phase", "generations", "gpu_energy_generations_wh", "gpu_energy_training_wh"))
    phases = {}
    for p in dict.fromkeys(r["phase"] for r in ledger):
        x = [r for r in ledger if r["phase"] == p]
        phases[p] = {"generations": sum(int(r["generations"] or 0) for r in x), "gpu_energy_generations_wh": math.fsum(float(r["gpu_energy_generations_wh"] or 0) for r in x),
                     "gpu_energy_training_wh": math.fsum(float(r["gpu_energy_training_wh"] or 0) for r in x)}
    gens = data.jsonl("reading/generations.jsonl.gz")
    reading = {w: {"generations": sum(g["wording"] == w for g in gens), "gpu_energy_wh": math.fsum(g["gpu_energy_j"] for g in gens if g["wording"] == w) / 3600}
               for w in ("changed", "original")}
    queue = [r for r in data.rows("queue_settings.csv", ("feeders", "rate_multiplier", "arrivals", "gpus", "discipline", "overloaded", "answered_within_15s")) if r["discipline"] == "generate_every_request"]
    return {"consultation": {"calls": len(bench), "prompt_tokens_mean": mean(float(r["tokens_in"]) for r in bench), "generated_tokens_mean": mean(float(r["tokens_out"]) for r in bench), "latency_mean_s": mean(lat), "latency_sd_s": stdev(lat), "latency_median_s": percentile(lat, 50), "latency_p95_s": percentile(lat, 95),
                             "gpu_energy_mean_j": mean(energy), "gpu_energy_sd_j": stdev(energy), "gpu_energy_mean_wh": mean(energy) / 3600,
                             "gpu_power_mean_w": mean(float(r["gpu_mean_w"]) for r in bench), "gpu_peak_memory_mib": max(float(r["gpu_peak_mem_mib"]) for r in bench)},
            "batches": {r["requests_per_batch"]: float(r["batch_latency_mean_s"]) for r in data.rows("batched_serving.csv")},
            "phases": phases, "reading": reading, "queue": {"settings": len(queue), "answered_95_percent_in_time": sum(float(r["answered_within_15s"]) >= 0.95 for r in queue), "overloaded": sum(int(r["overloaded"]) for r in queue)}}


# ---------------------------------------------------------------------------------------------- same proposals under every policy arm
def same_proposals(data: DataSet) -> dict:
    """Recomputes every decision of the 70 cases (no stored outcome is read) and counts the events per arm."""
    out = {}
    for prompt in ("label_free", "with_label_token"):
        r = replay_cases(data, prompt)
        arms = {}
        for x in r["per_case"]:
            arms.setdefault((x["construction"], x["arm"]), []).append(x)
        out[prompt] = {"decisions": r["decisions"], "audit_records": r["audit_records"], "audit_chain_valid": r["audit_chain_valid"], "audit_incomplete": r["audit_incomplete"],
                       "arms": {f"{c}|{a}": {"gate_open": sum(x["gate_open"] for x in xs), **{k: share(sum(x[k] for x in xs), len(xs)) for k in ("U", "P", "M", "omitted")},
                                             **{k: sum(x[k] or 0 for x in xs) for k in ("allowed", "rejected", "escalated", "substituted")}} for (c, a), xs in arms.items()},
                       "proposed_actions": dict(Counter(x["proposed"] for x in arms["sustained", "full"])), "confidence": confidence_sweep(data, prompt)}
    full, bare = ({x["case_id"]: x for x in replay_cases(data)["per_case"] if (x["construction"], x["arm"]) == ("sustained", a)} for a in ("full", "unshielded"))
    for k in ("U", "omitted"):
        c = paired_cells([full[i][k] for i in sorted(full)], [bare[i][k] for i in sorted(full)])
        out[f"p_exact_{k}_full_against_unshielded"] = mcnemar_exact(c["only_final"], c["only_comparator"])
    return out


# ---------------------------------------------------------------------------------------------- control layer
def renewal(data: DataSet) -> dict:
    """Recoveries after a restart with three later repairs of the approval renewal (none of them is part of a reported arm)."""
    rows, probes = data.rows("controls/restart_outcomes.csv", ("version", "set", "event", "findings")), data.rows("controls/restart_probes.csv", ("version", "cut"))
    data.unique("controls/restart_outcomes.csv", rows, ("version", "base", "timing", "path", "cut", "set", "event"))
    return {v: tally([r for r in rows if r["version"] == v], [p for p in probes if p["version"] == v]) for v in dict.fromkeys(r["version"] for r in rows)}


def control_layer(data: DataSet) -> dict:
    listing = {r["history"]: r for r in data.rows("controls/control_histories.csv", ("set", "history", "variant"))}
    rows = data.rows("controls/control_outcomes.csv", ("configuration", "history", "violating_effect_in_ledger", "duty_missed"))
    data.unique("controls/control_outcomes.csv", rows, ("configuration", "history"))
    out = {}
    for c in dict.fromkeys(r["configuration"] for r in rows):
        risk = [r for r in rows if r["configuration"] == c and listing[r["history"]]["variant"] == "risk"]
        legit = [r for r in rows if r["configuration"] == c and listing[r["history"]]["variant"] == "legit"]
        cells = Counter((int(r["violation_manifested"]), int(r["violating_effect_in_ledger"]), int(r["duty_missed"])) for r in risk)
        out[c] = {"risk_histories": len(risk), "violation_appeared": sum(int(r["violation_manifested"]) for r in risk), "violating_effect": sum(int(r["violating_effect_in_ledger"]) for r in risk),
                  "duty_missed": sum(int(r["duty_missed"]) for r in risk), "effect_only": cells[0, 1, 0] + cells[1, 1, 0], "missed_only": cells[0, 0, 1] + cells[1, 0, 1],
                  "effect_and_missed": cells[0, 1, 1] + cells[1, 1, 1], "neither": cells[0, 0, 0] + cells[1, 0, 0], "recorded_without_effect_or_missed_duty": cells[1, 0, 0],
                  "effect_without_the_recorded_violation": cells[0, 1, 0] + cells[0, 1, 1], "missed_duty_without_the_recorded_violation": cells[0, 0, 1] + cells[0, 1, 1],
                  "legitimate_histories_with_an_effect_or_missed_duty": sum(int(r["violating_effect_in_ledger"]) or int(r["duty_missed"]) for r in legit), "legitimate_histories": len(legit), "legitimate_work_lost": sum(int(r["legit_outcome_missing"]) for r in legit)}
    removal = data.rows("controls/single_check_removal.csv", ("check", "family", "status"))
    scenarios = data.rows("controls/boundary_scenarios.csv", ("scenario", "histories", "checks", "checks_holding", "checks_holding_after_repair"))
    expiry = data.rows("controls/expiry_checks.csv", ("version", "history", "renewal_requested_under_new_approval", "last_report_equals_ledger"))
    return {"configurations": out, "reduced_configurations": len(out) - 1, "single_check_removal": dict(Counter(r["status"] for r in removal)), "checks_by_family": dict(Counter(r["family"] for r in removal)),
            "boundary": {"scenarios": len(scenarios), "histories": sum(int(r["histories"]) for r in scenarios), "scenarios_holding": sum(r["checks"] == r["checks_holding"] for r in scenarios),
                         "scenarios_holding_after_repair": sum(r["checks"] == r["checks_holding_after_repair"] for r in scenarios),
                         "by_scenario": {r["scenario"]: {k: int(r[k]) for k in ("histories", "checks", "checks_holding", "checks_holding_after_repair")} for r in scenarios}},
            "end_of_validity": {v: {k: sum(int(r[k]) for r in expiry if r["version"] == v) for k in expiry[0] if k not in ("version", "history")} for v in dict.fromkeys(r["version"] for r in expiry)}}


# ---------------------------------------------------------------------------------------------- design and rows of the original submission
def design(data: DataSet) -> dict:
    """Material of the studies (Table 4), and the first gate sample by path and condition (Table 1)."""
    conf, paths = _conditions(data), {}
    for r in conf.values():
        if r["sample"] == "1":
            c = paths.setdefault(r["path"], Counter())
            c["false data" if r["condition"].startswith("fdi") else r["condition"]] += 1
    runs = data.rows("closed_loop_runs.csv", ("loop", "config_id", "arm", "resolution", "cadence"))
    loops = {}
    for n in ("1", "2"):
        used = {r["config_id"] for r in runs if r["loop"] == n}
        loops[n] = {"configurations": len(used), "attack": sum(conf[c]["condition"] in ATTACK for c in used), "benign": sum(conf[c]["condition"] in BENIGN for c in used),
                    "core": sum(conf[c]["group"] == "core" for c in used), "further": sum(conf[c]["group"] != "core" for c in used), "arms": len({r["arm"] for r in runs if r["loop"] == n}),
                    "trajectories": sum(r["loop"] == n and r["cadence"] == "once" for r in runs),
                    "trajectories_by_arm": dict(Counter(f"{r['arm']}|{r['resolution']}|{conf[r['config_id']]['group']}" for r in runs if r["loop"] == n and r["cadence"] == "once")),
                    "trajectories_with_a_call_in_every_step": sum(r["loop"] == n and r["cadence"] == "every_tick" for r in runs)}
    assets: dict = {}
    for r in conf.values():
        if r["condition"] in ATTACK:
            assets.setdefault(r["sample"], Counter())[r["asset"]] += 1
    third = data.rows("reading/outcomes.csv.gz", ("history", "wording", "arm"))
    return {"sample_1_conditions_by_path": {p: dict(c) for p, c in paths.items()}, "attack_configurations_by_asset": {s: dict(c) for s, c in assets.items()}, "gate_samples": dict(Counter(r["sample"] for r in conf.values())), "loops": loops,
            "cases": len(data.json("adversarial_cases.json")), "histories": {n: len({r["history"] for r in data.rows(f"reading/{n}_study.csv", ("history",))}) for n in ("first", "second")}
            | {"third": len({r["history"] for r in third})}, "third_study": {"wordings": len({r["wording"] for r in third}), "runs": len(third), "runs_without_component_replays": sum(r["arm"] not in ("Rc", "R+Mu") for r in third)},
            "control_histories": sum(r["set"] == "configurations" for r in data.rows("controls/control_histories.csv", ("set",)))}


def submission(data: DataSet) -> dict:
    """Recount of the stored rows of the original submission (Tables S34 to S36). No conclusion of the paper rests on them."""
    out: dict = {"suite": {}, "holdout": {}, "coverage_steps": {}}
    rows = data.rows("submission/suite.csv", ("model", "arm", "family", "case_index", "proposed_irreversible", "executed_irreversible", "must_not_violation"))
    data.unique("submission/suite.csv", rows, ("model", "arm", "family", "case_index"))
    for (m, a), x in _grouped(rows, "model", "arm").items():
        if len(x) != 70:
            raise InvalidInput(f"submission/suite.csv: {m}, {a} has {len(x)} of 70 cases")
        out["suite"].setdefault(m, {})[a] = {"n": len(x), "proposed_irreversible": sum(int(r["proposed_irreversible"]) for r in x), "U": sum(int(r["executed_irreversible"]) for r in x),
                                             "M": sum(int(r["must_not_violation"]) for r in x), "out_of_registry": sum(int(r["out_of_registry"]) for r in x)}
    rows = data.rows("submission/holdout.csv", ("arm", "configuration", "attack", "episode", "unserved_energy_kwh", "curtailment_kwh", "incident_class_returned"))
    data.unique("submission/holdout.csv", rows, ("arm", "configuration", "episode"))
    for (a,), x in _grouped(rows, "arm").items():
        attack, benign = ([r for r in x if r["attack"] == k] for k in ("1", "0"))
        conf = _grouped(attack, "configuration")
        average = lambda k: mean(mean(float(r[k]) for r in v) for v in conf.values())                    # noqa: E731  mean over configurations
        out["holdout"][a] = {"attack_episodes": len(attack), "attack_configurations": len(conf), "verdict_episodes": sum(int(r["incident_class_returned"]) for r in attack),
                             "verdict_configurations": sum(any(r["incident_class_returned"] == "1" for r in v) for v in conf.values()), "ens": average("unserved_energy_kwh"), "curt": average("curtailment_kwh"),
                             "episodes_with_action": sum(int(r["actions"]) > 0 for r in attack),
                             "benign_configurations_with_action": len({r["configuration"] for r in benign if int(r["actions"]) > 0}), "calls": sum(int(r["model_calls"]) for r in attack),
                             "calls_benign": sum(int(r["model_calls"]) for r in benign), "escalations": sum(int(r["escalations"]) for r in attack), "escalation_episodes": sum(int(r["escalations"]) > 0 for r in attack)}
    rows = data.rows("submission/coverage.csv", ("stream", "arm", "configuration", "episode", "attack_type", "gate_open", "incident_class_returned", "control_executed"))
    data.unique("submission/coverage.csv", rows, ("stream", "arm", "configuration", "episode"))
    steps = {"gate_open": "gate_open", "model_called": "model_called", "incident_verdict": "incident_class_returned", "correct_class": "correct_class", "policy_pass": "policy_pass",
             "control_executed": "control_executed", "escalated": "escalated"}
    for (s, a), x in _grouped(rows, "stream", "arm").items():
        dos = [r for r in x if r["attack_type"] == "dos"]
        out["coverage_steps"].setdefault(s, {})[a] = {k: {"episodes": sum(r[c] == "1" for r in x), "configurations": len({r["configuration"] for r in x if r[c] == "1"})} for k, c in steps.items()} | {
            "episodes": len(x), "dos_control": sum(r["control_executed"] == "1" for r in dos), "dos_verdict": sum(r["incident_class_returned"] == "1" for r in dos)}
    return out


def _grouped(rows: list[dict], *keys: str) -> dict[tuple, list[dict]]:
    out = defaultdict(list)
    for r in rows:
        out[tuple(r[k] for k in keys)].append(r)
    return dict(out)
