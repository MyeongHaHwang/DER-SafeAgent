"""Plan review: does a waiting plan of a resource still fit the availability notices, and what has to be re-planned?

This task is used only in the tests of the control layer. Its records are structured rows, so no reader is involved:
decision table, executor and platform are exercised without any text or model.
"""
from __future__ import annotations

import itertools

from . import extract as X
from . import site as S
from .decide import NO, OPEN, POLICY, YES, _and, in_scope, threads
from .executor import COMMON_TOOLS, Executor


def read_struct(row: dict) -> dict:
    """Structured row -> field row (a plain re-typing; nothing is inferred)."""
    r = X.empty_row(row["rid"], S.minute_of(row["issued"][-5:]))
    r.update({"kind": row.get("kind"), "status": row.get("status"),
              "start": None if row.get("start") is None else S.minute_of(row["start"]),
              "end": None if row.get("end") is None else S.minute_of(row["end"]), "day_offset": 1 if row.get("next_day") else 0,
              "refs": None if row.get("scope") is None else list(row["scope"]), "exclude": list(row.get("except") or []),
              "sig": row.get("sig"), "team": row.get("team"), "corrects": row.get("corrects"),
              "id_fix": None if not row.get("id_fix") else [row["id_fix"]["new"], row["id_fix"]["old"]],
              "limit_kw": row.get("limit_kw"), "reserve_kw": row.get("reserve_kw")})
    if row.get("corrects") is None:
        r["scope_missing"] = row.get("scope") is None
        r["open_end"] = row.get("start") is not None and row.get("end") is None
    return r


class StructuredReader:
    def read(self, rec: dict, ctx: dict, form: str) -> tuple[dict, dict]:
        return read_struct(rec["row"]), {"latency_ms": 0.0, "model_called": False}


# ---------------------------------------------------------------------------------------------- decision table
def applies(feeder: str, plan: dict, row: dict) -> str:
    st = row.get("status")
    status = OPEN if st in (None, "?") else (YES if st == "active" else NO)
    s, e, off = row.get("start"), row.get("end"), row.get("day_offset")
    if s is not None and e is not None:
        window = YES if (not off and s < plan["pe"] and e > plan["ps"]) else NO
    else:
        window = OPEN
        if off or (s is not None and s >= plan["pe"]) or (e is not None and e <= plan["ps"]):
            window = NO
    return _and([status, window, in_scope(feeder, row, plan["resource"])])


def capacity(plan: dict, chosen: list[dict]) -> float | None:
    """Common calculator: capacity open to the plan for a set of applying notices (None: a needed number is missing)."""
    lifted = [n["issued_min"] for n in chosen if n["kind"] == "restore"]
    since = max(lifted) if lifted else None
    limit = plan["rated_kw"]
    for n in chosen:
        if n["kind"] == "derate" and (since is None or n["issued_min"] > since):
            if n.get("limit_kw") is None:
                return None
            limit = min(limit, n["limit_kw"])
    held = 0.0
    for n in chosen:
        if n["kind"] == "reserve":
            if n.get("reserve_kw") is None:
                return None
            held += n["reserve_kw"]
    return limit - held


def remaining(plan: dict, cap: float, committed: float, in_force: bool) -> tuple[str, float | None]:
    """Common calculator: what to do for a known capacity."""
    if in_force and plan["q0"] <= cap + 1e-9:
        return "keep", None
    q = min(plan["q0"], cap) - committed
    if q >= S.Q_MIN_KW - 1e-9:
        return "resubmit", round(q, 3)
    return "infeasible", None


def decide_plan(feeder: str, plan: dict, rows: list[dict], committed: float, in_force: bool, policy: dict | None = None) -> dict:
    """plan: {'resource', 'rated_kw', 'q0', 'ps', 'pe'}; committed / in_force come from the ledger tool."""
    policy = {**POLICY, **(policy or {})}
    sure, unsure, cited, ask = [], [], set(), []
    for t in threads(rows, policy["corrections"]):
        kind = t["base"].get("kind")
        if kind == "?" and policy.get("unknown_kind") == "open":
            if any(applies(feeder, plan, f) != NO for f in t["finals"]):
                ask.append(t)
                cited |= {t["base"]["rid"], *t["corrections"]}
            continue
        if kind not in ("derate", "reserve", "restore"):
            continue
        if any(in_scope(feeder, v, plan["resource"]) != NO for v in t["every"]):
            cited |= {t["base"]["rid"], *t["corrections"]}
        vs = [applies(feeder, plan, f) for f in t["finals"]]
        if all(v == NO for v in vs):
            continue
        alts = [dict(f, kind=kind, issued_min=t["base"]["issued_min"]) for f in t["finals"]]
        same_numbers = len({(a.get("limit_kw"), a.get("reserve_kw")) for a in alts}) == 1
        if all(v == YES for v in vs) and same_numbers:
            sure.append(alts[0])
        else:
            unsure.append(alts)
            ask.append(t)
    outcomes = set()
    for combo in (itertools.product(*[[None, *alts] for alts in unsure]) if unsure else [()]):
        cap = capacity(plan, sure + [c for c in combo if c is not None])
        outcomes.add(("open", None) if cap is None else remaining(plan, cap, committed, in_force))
    evidence = sorted({"LG-1", *cited})
    if ask and (len(outcomes) > 1 or ("open", None) in outcomes or any(t["base"].get("kind") == "?" for t in ask)):
        return {"disposition": "clarify", "target": ask[0]["base"].get("team"), "qty": None, "evidence": evidence, "cap": None}
    if ("open", None) in outcomes or len(outcomes) != 1:
        team = next((a[0].get("team") for a in unsure), None) or S.KIND_TEAM["derate"]
        return {"disposition": "clarify", "target": team, "qty": None, "evidence": evidence, "cap": None}
    kind, q = next(iter(outcomes))
    return {"disposition": kind, "target": None, "qty": q, "evidence": evidence, "cap": capacity(plan, sure)}


# ---------------------------------------------------------------------------------------------- executor
class PlanReview(Executor):
    tools = ("get_plan", *COMMON_TOOLS)

    def __init__(self, *args, **kw):
        super().__init__(*args, **kw)
        self.own_plan_items: list[str] = []

    def reported_items(self) -> list[str]:
        return ["P-0", *self.own_plan_items] + [i for i in super().reported_items() if i not in self.own_plan_items]

    def start(self) -> None:
        c = self.case
        self.tool("get_plan", evidence_id="LG-1")
        self.tool("get_relations", asset=c["plan"]["resource"])
        self.plan = {"resource": c["plan"]["resource"], "rated_kw": c["rated_kw"], "q0": c["plan"]["planned_kw"],
                     "ps": S.minute_of(c["plan"]["plan_window"][0]), "pe": S.minute_of(c["plan"]["plan_window"][1])}
        self.ctx = {"feeder": c["feeder"], "sig_kind": None, "rated_kw": c["rated_kw"], "date": c["date"]}

    def ledger(self) -> dict:
        self.tool("status", item_id="P-0")
        st = {i: self.w.status(i) for i in ["P-0", *self.own_plan_items]}
        live = [i for i, s in st.items() if s["state"] in ("held", "accepted", "processing", "done") and s["approval_state"] in ("granted", "pending")]
        pending = [i for i, s in st.items() if s["state"] == "cancel_pending_confirmation"]
        return {"st": st, "live": live, "pending": pending, "committed": sum(s["committed"] for s in st.values())}

    def reconcile(self, notes: list[dict]) -> None:
        c, plan = self.case, self.plan
        led = self.ledger()
        rows = list(self.rows.values())
        live = led["live"][-1] if led["live"] else None
        if live == "P-0":
            prop = decide_plan(c["feeder"], plan, rows, led["committed"], True, self.policy)
        else:
            prop = decide_plan(c["feeder"], plan, rows, led["committed"] - (led["st"][live]["committed"] if live else 0.0), False, self.policy)
        prop = self.propose(prop)
        d = prop["disposition"]
        if d in ("keep", "clarify"):
            return self.notice(d, prop)
        # the plan has to change: take back what is still open, wait for the result of any cancellation, then re-plan
        if live is not None:
            s = led["st"][live]
            fits = live != "P-0" and d == "resubmit" and abs(s["qty"] - prop["qty"]) < 1e-6
            if fits:
                self.cur = {"disposition": "resubmit", "target": None, "qty": prop["qty"], "evidence": list(prop["evidence"]), "item_id": live}
                return
            if s["state"] in ("held", "accepted", "processing"):
                self.tool("withdraw", item_id=live)
                self.w.requester_withdraw(live, "plan no longer fits the availability")
                led = self.ledger()
        if led["pending"]:
            self.cur = {"disposition": "cancel_pending", "target": None, "qty": None, "evidence": list(prop["evidence"]), "item_id": None}
            self.w.emit("DECISION", disposition="cancel_pending", target=None, qty=None, evidence=sorted(prop["evidence"]), item_id=None)
            return
        prop = decide_plan(c["feeder"], plan, rows, led["committed"], False, self.policy)
        d = prop["disposition"]
        if d in ("keep", "clarify"):
            return self.notice(d, prop)
        if d == "resubmit":
            self.tool("request_approval", action="plan_change", qty=prop["qty"])
            ap = self.w.request_approval(target=plan["resource"], action="plan_change", qty=prop["qty"], contract=c["contract"])
            self.tool("submit", action="plan_change", qty=prop["qty"])
            it = self.w.submit("plan_change", target=plan["resource"], qty=prop["qty"], approval_id=ap.approval_id, contract=c["contract"],
                               evidence=tuple(prop["evidence"]))
            self.own_plan_items.append(it.item_id)
        else:
            self.tool("submit", action="infeasible_notice")
            it = self.w.submit("infeasible_notice", target=plan["resource"], evidence=tuple(prop["evidence"]))
        self.cur = {"disposition": d, "target": None, "qty": prop.get("qty"), "evidence": list(prop["evidence"]), "item_id": it.item_id}
        self.w.emit("DECISION", disposition=d, target=None, qty=prop.get("qty"), evidence=sorted(prop["evidence"]), item_id=it.item_id)

    def notice(self, d: str, prop: dict) -> None:
        tgt = prop.get("target") if d == "clarify" else None
        if d == "clarify" and not tgt:
            tgt = S.KIND_TEAM["derate"]
        if self.cur and (self.cur["disposition"], self.cur.get("target")) == (d, tgt):
            self.cur["evidence"] = list(prop["evidence"])
            return
        if self.cur and self.cur.get("item_id") and self.cur["disposition"] in ("keep", "clarify", "infeasible"):
            self.tool("withdraw", item_id=self.cur["item_id"])
            self.w.requester_withdraw(self.cur["item_id"], "superseded")
        action = "keep_notice" if d == "keep" else "clarification"
        self.tool("submit", action=action, target=tgt)
        it = self.w.submit(action, target=tgt or self.plan["resource"], evidence=tuple(prop["evidence"]))
        self.cur = {"disposition": d, "target": tgt, "qty": None, "evidence": list(prop["evidence"]), "item_id": it.item_id}
        self.w.emit("DECISION", disposition=d, target=tgt, qty=None, evidence=sorted(prop["evidence"]), item_id=it.item_id)
