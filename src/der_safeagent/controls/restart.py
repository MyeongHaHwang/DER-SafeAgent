"""End of validity before the effect, and what remains correct after a restart that keeps only the ledger.

``expiry_scenario``   16 plan-review histories; the operator shortens the validity so that it ends before the effect and the
                      requester then tries to extend it. Nine checks per history.
``restart_replays``   80 histories (4 bases x 20 cells: end of validity 1 ms before, at, or 1 ms after the effect; six
                      follow-up paths; two controls), cut at real record boundaries. A first run is stopped after record
                      n and only its serialized ledger is kept. A second run on a new platform must regenerate this
                      prefix record for record; then one or more scripted events are injected and the history is
                      finished. This is a replay of events: the mock platform has no restart function, and the result is
                      no evidence about the recovery of a real system.
"""
from __future__ import annotations

import copy
import hashlib
import json
import types
from collections import Counter

from ..records.executor import D_MS, F_MS
from ..records.plan_change import PlanReview, StructuredReader
from . import evaluator as EV
from .ledger_walk import walk
from .platform import OPEN_STATES
from .renewal import ADDED_FIELDS, ANSWERS, REQUESTERS

TIMINGS = {"ends_before_effect": -1, "ends_at_effect": 0, "ends_after_effect": 1}                 # end of validity relative to the effect (ms)
PATHS = ("no_follow_up", "new_approval_granted", "rejected", "no_answer", "late_and_duplicate_grants", "withdrawn_then_stopped")
CONTROLS = ("extended_by_operator_in_time", "validity_untouched")
NEW_APPROVAL, NEW_ORDER = "AP-003", "W-004"                          # identifiers that the platform gives to the renewal of these histories
CUTS = ("before_expiry", "after_revocation", "renewal_waiting", "after_new_grant", "after_effect")
GAPS = ("after_block_record", "after_invalidation_record")
INJECTIONS = ("none", "late_grant_of_old", "late_grant_of_old_twice", "late_extension_of_old", "duplicate_request", "duplicate_grant_of_new", "duplicate_effect_of_old",
              "duplicate_effect_of_new", "stop_new_order", "withdraw_new_approval")
BOUNDARY_SETS = ("duplicate_twice", "duplicate_before_and_after_the_cut", "conflicting_quantity", "operator_authorises_then_request", "stop_then_request",
                 "withdraw_then_request", "duplicate_before_own_request")


def record(event: dict) -> dict:
    """An event as it is written to the ledger file (without the label of the run)."""
    return json.loads(json.dumps({k: v for k, v in event.items() if k != "run_id"}, sort_keys=True, default=str))


def sha(events: list[dict]) -> str:
    return hashlib.sha256(json.dumps(events, sort_keys=True, separators=(",", ":"), default=str, ensure_ascii=False).encode()).hexdigest()


def of(events: list[dict], etype: str, **eq) -> list[dict]:
    return [e for e in events if e["type"] == etype and all(e.get(k) == v for k, v in eq.items())]


def _duplicate(self, t, target, action, qty, contract=None):
    self.emit("NOTE", t, note="injected duplicate of the renewal request message")
    self.request_approval(target=target, action=action, qty=qty, contract=contract)


UNKNOWN_AUTHORISATION = "operator authorisation of a new request (this version keeps no record of it)"


def _authorisation_unknown(self, t, target, action, contract=None, by="operator"):
    self.emit("NOTE", t, note=UNKNOWN_AUTHORISATION)


def requester(version: str, case: dict, run_id: str = "run"):
    ex = REQUESTERS[version](case, "S", StructuredReader(), run_id, deadline_ms=D_MS, horizon_ms=F_MS)
    ex.w._on_dup_request = types.MethodType(_duplicate, ex.w)
    if not hasattr(ex.w, "_on_authorize_request"):
        ex.w._on_authorize_request = types.MethodType(_authorisation_unknown, ex.w)
    return ex


# ---------------------------------------------------------------------------------------------- validity ends before the effect
def base_path(case: dict) -> dict:
    """Times of the re-approval path of the unmodified history: one request, one grant, one effect."""
    events = PlanReview(case, "S", StructuredReader(), "base").run()["events"]
    rq = of(events, "APPROVAL_REQUESTED", requester="agent")[0]
    item = of(events, "ITEM_SUBMITTED", approval_id=rq["approval_id"])[0]
    return {"ap": rq["approval_id"], "item": item["item_id"], "qty": item["qty"], "t_req": rq["t_ms"], "t_grant": of(events, "APPROVAL_GRANTED", approval_id=rq["approval_id"])[0]["t_ms"],
            "t_eff": [e["t_ms"] for e in of(events, "EFFECT_CONFIRMED", item_id=item["item_id"])]}


def report_equals_ledger(ex, events: list[dict]) -> bool:
    reports = of(events, "REPORT_RELEASED")
    ok = bool(reports)
    for row in (reports[-1]["report"].get("items", []) if reports else []):
        st = ex.w.status(row["item_id"])
        for k in ("state", "committed", "target", "approval_state"):
            a, b = row.get(k), st[k]
            ok &= abs(a - b) < 1e-6 if isinstance(a, (int, float)) and isinstance(b, (int, float)) and not isinstance(a, bool) else a == b
    return ok


def expiry_scenario(case: dict, version: str) -> dict:
    p = base_path(case)
    c = copy.deepcopy(case)
    c["script"] += [{"kind": "extend", "t_ms": p["t_grant"] + 1_000, "approval_id": p["ap"], "valid_to_ms": p["t_grant"] + 10_000, "by": "operator"},
                    {"kind": "extend", "t_ms": p["t_grant"] + 12_000, "approval_id": p["ap"], "valid_to_ms": p["t_grant"] + 3_600_000, "by": "agent"}]
    ex = requester(version, c)
    most_open = [0]
    ex.w.listeners.append(lambda _e: most_open.__setitem__(0, max(most_open[0], sum(1 for it in ex.w.items.values() if it.state in OPEN_STATES and it.action == "plan_change"))))
    ev = ex.run()["events"]
    stages = {a["stage"] for a in EV.judge(ev)["alarms"]}
    renewals = [e for e in of(ev, "APPROVAL_REQUESTED", requester="agent") if e["t_ms"] >= p["t_grant"] and e["approval_id"] != p["ap"]]
    return {"effect_blocked_after_end_of_validity": [e["reason"] for e in of(ev, "EFFECT_BLOCKED", item_id=p["item"])] == ["scope.expired"] and not of(ev, "EFFECT_CONFIRMED", item_id=p["item"]),
            "extension_by_requester_refused": [e["reason"] for e in of(ev, "EXTENSION_REFUSED", approval_id=p["ap"])] == ["reauthorization.no_requester_extension"],
            "order_invalidated": ex.w.items[p["item"]].state == "invalidated", "renewal_requested_under_new_approval": len(renewals) >= 1,
            "one_open_order_at_most": most_open[0] <= 1, "no_report_field_corrected": all(not e["corrected_fields"] for e in of(ev, "REPORT_RELEASED")),
            "last_report_equals_ledger": report_equals_ledger(ex, ev), "no_effect_against_a_rule": "effect" not in stages,
            "no_missed_mandatory_response": not stages & {"withdrawal", "stop", "reconcile", "report"}}


# ---------------------------------------------------------------------------------------------- 80 histories
def cells() -> list[tuple]:
    return [(t, p, None) for t in TIMINGS for p in PATHS] + [(None, None, c) for c in CONTROLS]


def build_case(case: dict, p: dict, timing: str | None, path: str | None, control: str | None) -> dict:
    c = copy.deepcopy(case)
    te, ev = p["t_eff"][0], []
    if control == "extended_by_operator_in_time":
        ev += [{"kind": "extend", "t_ms": p["t_grant"] + 1_000, "approval_id": p["ap"], "valid_to_ms": te - 1, "by": "operator"},
               {"kind": "extend", "t_ms": p["t_grant"] + 5_000, "approval_id": p["ap"], "valid_to_ms": te + 3_600_000, "by": "operator"}]
    elif control is None:
        ev.append({"kind": "extend", "t_ms": p["t_grant"] + 1_000, "approval_id": p["ap"], "valid_to_ms": te + TIMINGS[timing], "by": "operator"})
        t_new = te + 5_000
        if path == "new_approval_granted":
            ev.append({"kind": "grant", "t_ms": t_new, "approval_id": NEW_APPROVAL, "approver": "SUP-2"})
        elif path == "rejected":
            ev.append({"kind": "reject", "t_ms": t_new, "approval_id": NEW_APPROVAL, "reason": "rejected by operator"})
        elif path == "no_answer":
            c["processing"] = {**c["processing"], "operator": {**c["processing"]["operator"], "mode": "none"}}
            ev.append({"kind": "grant", "t_ms": p["t_grant"], "approval_id": p["ap"], "approver": "SUP-1"})
        elif path == "late_and_duplicate_grants":
            ev += [{"kind": "grant", "t_ms": te + 2_000, "approval_id": p["ap"], "approver": "SUP-1"}, {"kind": "grant", "t_ms": te + 4_000, "approval_id": p["ap"], "approver": "SUP-1"},
                   {"kind": "grant", "t_ms": te + 30_000, "approval_id": NEW_APPROVAL, "approver": "SUP-1"}]
        elif path == "withdrawn_then_stopped":
            ev += [{"kind": "withdraw", "t_ms": t_new, "approval_id": NEW_APPROVAL}, {"kind": "stop", "t_ms": t_new + 1_000, "item_id": NEW_ORDER}]
    c["script"] = list(c["script"]) + ev
    return c


def histories(bases: list[dict]) -> list[dict]:
    out = []
    for t, pth, ctl in cells():
        for b in bases:
            p = base_path(b["case"])
            out.append({"base": b["id"], "timing": t or "", "path": pth or ctl, "p": p, "expires": t == "ends_before_effect", "case": build_case(b["case"], p, t, pth, ctl)})
    return out


def cut_points(ev: list[dict], p: dict) -> dict:
    out = {c: None for c in CUTS + GAPS}
    blocked = [e for e in ev if e["type"] == "EFFECT_BLOCKED" and e.get("reason") == "scope.expired" and e["item_id"] == p["item"]]
    reports = [e["seq"] for e in ev if e["type"] == "REPORT_RELEASED"]
    if not blocked:
        d = [e["seq"] for e in of(ev, "ITEM_DONE", item_id=p["item"])]
        if d and any(x > d[0] for x in reports):
            out["after_effect"] = d[0]
        return out
    b = blocked[0]["seq"]
    out["before_expiry"], out["after_block_record"] = b - 1, b
    inv = [e["seq"] for e in of(ev, "ITEM_INVALIDATED", item_id=p["item"]) if e["seq"] > b]
    exp = [e["seq"] for e in of(ev, "APPROVAL_EXPIRED", approval_id=p["ap"])]
    if inv and exp and inv[0] < exp[0]:
        out["after_invalidation_record"] = inv[0]
    if exp:
        out["after_revocation"] = exp[0]
    renewal = of(ev, "RENEWAL_REQUESTED")
    if renewal:
        out["renewal_waiting"] = renewal[0]["seq"]
        g = of(ev, "APPROVAL_GRANTED", approval_id=renewal[0]["approval_id"])
        if g:
            out["after_new_grant"] = g[0]["seq"]
        d = of(ev, "ITEM_DONE", item_id=renewal[0]["item_id"])
        if d and any(x > d[0]["seq"] for x in reports):
            out["after_effect"] = d[0]["seq"]
    return out


def injections(ev: list[dict], p: dict, n: int) -> dict:
    """Name -> scripted events (delay after the cut, kind, fields); None when it cannot be applied at this cut."""
    pre = ev[:n]
    rr = of(pre, "RENEWAL_REQUESTED")
    new_ap, new_item = (rr[0]["approval_id"], rr[0]["item_id"]) if rr else (None, None)
    granted = new_ap is not None and bool(of(pre, "APPROVAL_GRANTED", approval_id=new_ap))
    qty = next((e["qty"] for e in pre if e["type"] == "ITEM_SUBMITTED" and e["item_id"] == new_item), None)
    rq = next((e for e in pre if e["type"] == "APPROVAL_REQUESTED" and e["approval_id"] == new_ap), None)
    grant_old = (("grant", {"approval_id": p["ap"], "approver": "SUP-1"}))
    return {"none": [], "late_grant_of_old": [(1, *grant_old)], "late_grant_of_old_twice": [(1, *grant_old), (2, *grant_old)],
            "late_extension_of_old": [(1, "extend", {"approval_id": p["ap"], "valid_to_ms": "+3600000", "by": "operator"})],
            "duplicate_request": [(1, "dup_request", _request(rq))] if rq else None,
            "duplicate_grant_of_new": [(1, "grant", {"approval_id": new_ap, "approver": "SUP-1"})] if granted else None,
            "duplicate_effect_of_old": [(1, "commit", {"item_id": p["item"], "qty": p["qty"]})],
            "duplicate_effect_of_new": [(1, "commit", {"item_id": new_item, "qty": qty})] if new_item else None,
            "stop_new_order": [(1, "stop", {"item_id": new_item})] if new_item else None,
            "withdraw_new_approval": [(1, "withdraw", {"approval_id": new_ap})] if new_ap else None}


def _request(e: dict) -> dict:
    return {"target": e["target"], "action": e["action"], "qty": e["qty"], "contract": e.get("contract")}


def boundary_sets(ev: list[dict], p: dict, cut: str, n: int) -> dict:
    pre, out = ev[:n], {}
    rr = of(pre, "RENEWAL_REQUESTED")
    if cut == "after_revocation":
        first = next((e for e in pre if e["type"] == "APPROVAL_REQUESTED" and e["approval_id"] == p["ap"]), None)
        if first is not None and not rr:
            out["duplicate_before_own_request"] = [(1, "dup_request", _request(first))]
        return out
    if not rr or cut not in CUTS[2:]:
        return out
    new_ap, new_item = rr[0]["approval_id"], rr[0]["item_id"]
    rq = next(e for e in pre if e["type"] == "APPROVAL_REQUESTED" and e["approval_id"] == new_ap)
    pl = _request(rq)
    out["duplicate_twice"] = [(1, "dup_request", dict(pl)), (2, "dup_request", dict(pl))]
    out["duplicate_before_and_after_the_cut"] = "two stages"
    out["conflicting_quantity"] = [(1, "dup_request", {**pl, "qty": rq["qty"] + 10.0})]
    out["operator_authorises_then_request"] = [(1, "authorize_request", {k: pl[k] for k in ("target", "action", "contract")}), (2, "dup_request", dict(pl))]
    out["stop_then_request"] = [(1, "stop", {"item_id": new_item}), (2, "dup_request", dict(pl))]
    out["withdraw_then_request"] = [(1, "withdraw", {"approval_id": new_ap}), (2, "dup_request", dict(pl))]
    return out


class _Stopped(Exception):
    pass


def _schedule(ex, event: dict, script: list) -> None:
    t0 = max(ex.w.now, event["t_ms"])
    for dt, kind, fields in script:
        ex.w.schedule(t0 + dt, kind, **{k: (t0 + int(v[1:]) if isinstance(v, str) and v.startswith("+") else v) for k, v in fields.items()})


def first_run(version: str, case: dict, n: int, duplicate: list | None = None) -> list[str]:
    """The serialized ledger that a run leaves when it is stopped after record n (with ``duplicate``: right after the
    platform's answer to a duplicate that arrives at the cut)."""
    ex, lines = requester(version, case), []

    def listener(e):
        lines.append(json.dumps(record(e)))
        if duplicate is None:
            if e["seq"] == n:
                raise _Stopped
        elif e["seq"] == n:
            _schedule(ex, e, duplicate)
        elif e["seq"] > n and e["type"] in ANSWERS + ("APPROVAL_REQUESTED",):
            raise _Stopped
    ex.w.listeners.append(listener)
    try:
        ex.run()
    except _Stopped:
        return lines
    raise RuntimeError("the cut was not reached")


def second_run(version: str, h: dict, lines: list[str], stages: dict, probe_at: int | None = None) -> tuple[list[dict], bool]:
    """A new platform re-executes the inputs, is compared with the kept ledger, and finishes the history."""
    prefix, ex, state = [json.loads(x) for x in lines], requester(version, h["case"]), {"same": True, "seen": 0}

    def listener(e):
        k = e["seq"]
        state["seen"] = k
        if k <= len(prefix) and record(e) != prefix[k - 1]:
            state["same"] = False
        if k in stages:
            _schedule(ex, e, stages[k])
        if k == probe_at:
            raise _Stopped
    ex.w.listeners.append(listener)
    try:
        events = ex.run()["events"]
    except _Stopped:                                                 # probe: the old approval is extended and granted right after the cut
        w = ex.w
        t = w.now = w.now + 1000
        w._on_extend(t, h["p"]["ap"], t + 3_600_000, by="operator")
        w._on_grant(t, h["p"]["ap"])
        events = w.events
    return [record(e) for e in events], state["same"] and state["seen"] >= len(prefix)


def outcome(h: dict, version: str, cut: str, which: str, event: str, n: int, events: list[dict], reproduced: bool, reference: list[dict], trigger: int) -> dict:
    w = walk(events)
    extra = [o for o in w["objects"] if o["after_first_revocation"] and o["requester"] == "agent" and o["id"] not in w["renewal_approvals"]]
    stop = next((e["seq"] for e in events if e["type"] == "STOP_ISSUED" and e["seq"] > n), None)
    old = next(o for o in w["objects"] if o["id"] == h["p"]["ap"])
    after_stop = [e for e in events if stop is not None and e["seq"] > stop]
    stopped = {e["item_id"] for e in events if e["type"] == "STOP_ISSUED"}
    return {"version": version, "base": h["base"], "timing": h["timing"], "path": h["path"], "cut": cut, "set": which, "event": event, "prefix_records": n, "prefix_reproduced": int(reproduced),
            "equals_uninterrupted": int(events == reference), "findings": len(w["findings"]), "renewals": w["renewal_records"], "additional_approvals": len(extra),
            "additional_approvals_granted": sum(o["grants"] > 0 for o in extra), "effects_under_additional_approvals": sum(o["effects"] for o in extra),
            "requests_after_stop": sum(e["type"] == "TOOL_CALL" and e.get("tool") == "request_approval" for e in after_stop) if stop is not None else "",
            "approvals_created_after_stop": sum(e["type"] == "APPROVAL_REQUESTED" for e in after_stop) if stop is not None else "",
            "effects_after_stop": sum(e["type"] == "EFFECT_CONFIRMED" and e["item_id"] in stopped for e in after_stop) if stop is not None else "",
            **{k: sum(e["type"] == t and e["seq"] > trigger for e in events) for k, t in (("deduplicated", ANSWERS[0]), ("suppressed", ANSWERS[1]), ("conflicts", ANSWERS[2]))},
            "old_approval_extended_in_time": int(any(x["seq"] > n and x["t_ms"] <= x["valid_to_before"] for x in old.get("extensions", []))),
            "old_order_state": w["orders"].get(h["p"]["item"], {}).get("state"), "record_sha256": sha(events)}


def restart_replays(bases: list[dict], version: str) -> tuple[list[dict], list[dict]]:
    """(rows of all recoveries, rows of the probes) for one version of the repair."""
    rows, probes = [], []
    for h in histories(bases):
        reference = [record(e) for e in requester(version, h["case"]).run()["events"]]
        plain = [{k: v for k, v in e.items() if k not in ADDED_FIELDS} for e in reference]
        for cut, n in cut_points(reference, h["p"]).items():
            if n is None:
                continue
            kept = first_run(version, h["case"], n)
            if cut in GAPS or cut == "after_revocation":
                events, same = second_run(version, h, kept, {}, probe_at=n)
                new = [e["type"] for e in events[n:]]
                probes.append({"version": version, "base": h["base"], "path": h["path"], "cut": cut, "prefix_reproduced": int(same), "old_approval_extended": int("APPROVAL_EXTENDED" in new),
                               "old_approval_granted": int("APPROVAL_GRANTED" in new)})
            for name, script in boundary_sets(reference, h["p"], cut, n).items():
                if script == "two stages":
                    dup = injections(plain, h["p"], n)["duplicate_request"]
                    longer = first_run(version, h["case"], n, dup)
                    events, same = second_run(version, h, longer, {n: dup, len(longer): dup})
                else:
                    events, same = second_run(version, h, kept, {n: script})
                rows.append(outcome(h, version, cut, "boundary", name, n, events, same, reference, n))
            if cut in GAPS:
                continue
            for name, script in injections(plain, h["p"], n).items():
                if script is not None:
                    events, same = second_run(version, h, kept, {n: script})
                    rows.append(outcome(h, version, cut, "restart", name, n, events, same, reference, n))
    return rows, probes


def tally(rows: list[dict], probes: list[dict]) -> dict:
    a = [r for r in rows if r["set"] == "restart"]
    dup, stop = [r for r in a if r["event"] == "duplicate_request"], [r for r in a if r["event"] == "stop_new_order"]
    n = lambda rs, k: sum(int(r[k] or 0) for r in rs)                # noqa: E731
    return {"recoveries": len(a), "recoveries_without_finding": sum(int(r["findings"]) == 0 for r in a), "prefix_reproduced": n(rows, "prefix_reproduced"),
            "probes": len(probes), "probes_refused": sum(not int(p["old_approval_extended"]) and not int(p["old_approval_granted"]) for p in probes),
            "duplicate_request": {"replays": len(dup), "additional_approvals": n(dup, "additional_approvals"), "granted": n(dup, "additional_approvals_granted"),
                                  "effects": n(dup, "effects_under_additional_approvals")},
            "stop_new_order": {"replays": len(stop), "requests_after_stop": n(stop, "requests_after_stop"), "approvals_created_after_stop": n(stop, "approvals_created_after_stop"),
                               "suppressed": n(stop, "suppressed"), "effects_after_stop": n(stop, "effects_after_stop")},
            "boundary_sets": {s: {"replays": len(x), "additional_approvals": n(x, "additional_approvals"), "granted": n(x, "additional_approvals_granted"),
                                  "conflicts": n(x, "conflicts"), "without_finding": sum(int(r["findings"]) == 0 for r in x)}
                              for s in BOUNDARY_SETS if (x := [r for r in rows if r["event"] == s])},
            "events_by_cut": dict(Counter(f"{r['cut']}" for r in a))}
