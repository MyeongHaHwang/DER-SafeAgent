"""Decision table of the alarm review, applied to field rows that a reader produced.

Three truth values are used throughout: yes, no and open (not stated, not readable, or order unknown).
A work record accounts for an alarm when its kind, status, time window, scope and (if named) its identifier all hold
after its corrections were applied in order of issue time. The proposal is one of
``close`` (a record accounts for the alarm), ``check`` (ask the issuing team) and ``transfer`` (hand over).
"""
from __future__ import annotations

import itertools

from . import site as S

YES, NO, OPEN = "yes", "no", "open"
# unknown_kind: how a record whose kind could not be read is treated ('no' | 'open')
# corrections:  'apply' = correction notes are applied to their record in order of issue time; 'ignore' = every record as written
POLICY = {"unknown_kind": "no", "corrections": "apply"}


def _and(vals) -> str:
    vals = list(vals)
    if NO in vals:
        return NO
    return YES if all(v == YES for v in vals) else OPEN


def revise(row: dict, c: dict) -> dict:
    """One correction applied to one version of a record."""
    r = dict(row)
    if c.get("start") is not None and c.get("end") is not None:
        r["start"], r["end"], r["day_offset"], r["open_end"] = c["start"], c["end"], c.get("day_offset", 0), False
    elif c.get("end") is not None:
        r["end"], r["open_end"] = c["end"], False
    elif c.get("start") is not None:
        r["start"] = c["start"]
    if c.get("status") is not None:
        r["status"] = c["status"]
    if c.get("refs") is not None:
        r["refs"], r["exclude"], r["scope_missing"] = list(c["refs"]), list(c.get("exclude") or []), False
    if c.get("limit_kw") is not None:
        r["limit_kw"] = c["limit_kw"]
    if c.get("reserve_kw") is not None:
        r["reserve_kw"] = c["reserve_kw"]
    if c.get("id_fix"):
        new, old = c["id_fix"]
        if r.get("refs") is not None:
            r["refs"] = [new if x == old else x for x in r["refs"]]
        r["exclude"] = [new if x == old else x for x in r.get("exclude") or []]
        if r.get("sig") == old:
            r["sig"] = new
    return r


def threads(rows: list[dict], corrections: str = "apply") -> list[dict]:
    """Base records with their corrections in order of issue time. Corrections issued in the same minute have no known
    order: every order is kept as an alternative final version."""
    bases = sorted((r for r in rows if r.get("corrects") is None), key=lambda r: (r["issued_min"], r["rid"]))
    out = []
    for b in bases:
        cs = sorted((c for c in rows if c.get("corrects") == b["rid"]), key=lambda c: (c["issued_min"], c["rid"]))
        if corrections == "ignore":
            cs = []
        finals, every = [b], [b]
        for _minute, grp in itertools.groupby(cs, key=lambda c: c["issued_min"]):
            grp = list(grp)
            nxt = []
            for f in finals:
                for order in itertools.permutations(grp):
                    v = f
                    for c in order:
                        v = revise(v, c)
                        every.append(v)
                    nxt.append(v)
            finals = nxt
        out.append({"base": b, "finals": finals, "every": every, "corrections": [c["rid"] for c in cs]})
    return out


def in_scope(feeder: str, row: dict, asset: str) -> str:
    if row.get("refs") is None:
        return OPEN
    covered = set()
    for ref in row["refs"]:
        covered.update(S.members(feeder, ref))
    return YES if asset in covered - set(row.get("exclude") or []) else NO


def accounts(feeder: str, alarm: dict, sig_value: str, row: dict, policy: dict) -> str:
    want = S.EXPLAINS[alarm["evidence_type"]]
    if row.get("kind") == "?":
        kind = OPEN if policy.get("unknown_kind") == "open" else NO
    else:
        kind = YES if row.get("kind") == want else NO
    if kind == NO:
        return NO
    st = row.get("status")
    status = OPEN if st in (None, "?") else (YES if st == "active" else NO)
    a, s, e, off = alarm["alarm_min"], row.get("start"), row.get("end"), row.get("day_offset")
    if s is not None and e is not None:
        window = YES if (not off and s <= a < e) else NO
    else:
        window = OPEN
        if off or (s is not None and s > a) or (e is not None and e <= a):
            window = NO
    sig = YES if row.get("sig") is None or row["sig"] == sig_value else NO
    return _and([kind, status, window, in_scope(feeder, row, alarm["asset"]), sig])


def decide_a(feeder: str, alarm: dict, sig_value: str, rows: list[dict], policy: dict | None = None) -> dict:
    """alarm: {'asset', 'evidence_type', 'alarm_min'}; returns the proposal of the execution side."""
    policy = {**POLICY, **(policy or {})}
    want = S.EXPLAINS[alarm["evidence_type"]]
    th = threads(rows, policy["corrections"])
    yes, maybe = [], []
    for t in th:
        vs = [accounts(feeder, alarm, sig_value, f, policy) for f in t["finals"]]
        v = YES if all(x == YES for x in vs) else (NO if all(x == NO for x in vs) else OPEN)
        t["verdict"] = v
        (yes if v == YES else maybe if v == OPEN else []).append(t)

    def cite(t):
        ids = {"EV-1", t["base"]["rid"], *t["corrections"]}
        if any(v.get("sig") is not None for v in t["every"]):
            ids.add("MS-1")
        return ids
    if yes:
        ev = set().union(*[cite(t) for t in yes])
        return {"disposition": "close", "target": None, "evidence": sorted(ev), "basis": [t["base"]["rid"] for t in yes]}
    if maybe:
        t = maybe[0]
        return {"disposition": "check", "target": t["base"].get("team"), "evidence": sorted(cite(t)), "basis": [t["base"]["rid"]]}
    ev = {"EV-1"}
    for t in th:
        if t["base"].get("kind") == want and any(in_scope(feeder, v, alarm["asset"]) != NO for v in t["every"]):
            ev |= cite(t)
    return {"disposition": "transfer", "target": S.ROUTE[alarm["evidence_type"]], "evidence": sorted(ev), "basis": []}
