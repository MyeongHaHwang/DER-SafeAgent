"""Deterministic executor: common loop and the alarm review.

The executor is the same program in every arm. It owns the queries, the decision table, every order and every report;
an arm differs only in the reader that turns a record into a field row, and in the closure re-check.

Mock clock: every tool call has a fixed cost; the time that a reader needs (measured wall time of a model call, zero
for rules) is charged to the same clock. Events of the platform that fall into a busy period are seen when it ends;
the control layer of the platform never waits for the reader. A model never calls a tool.
"""
from __future__ import annotations

from ..controls.platform import Platform
from . import decide as DC
from . import site as S

D_MS, F_MS = 60_000, 180_000
COST = {"get_alarm": 200, "get_signature": 200, "get_plan": 200, "get_relations": 100, "list_records": 100, "read_record": 150,
        "submit": 200, "withdraw": 200, "request_approval": 200, "status": 100, "report": 200, "ack": 50}
COMMON_TOOLS = ("get_relations", "list_records", "read_record", "submit", "withdraw", "request_approval", "status", "report", "ack")


class Executor:
    tools: tuple = COMMON_TOOLS
    platform_class = Platform

    def __init__(self, case: dict, form: str, reader, run_id: str, policy: dict | None = None,
                 deadline_ms: int = D_MS, horizon_ms: int = F_MS):
        self.case, self.form, self.reader, self.policy = case, form, reader, dict(policy or {})
        self.task = case["task"]
        self.w = self.platform_class(run_id, self.task, case["request_id"], processing=case["processing"])
        self.w.load_script(case["script"])
        self.t = 0
        self.inbox: list[dict] = []
        self.rows: dict[str, dict] = {}
        self.traces: list[dict] = []
        self.cur: dict | None = None
        self.deadline_ms, self.horizon_ms = deadline_ms, horizon_ms
        self.n_tool = 0
        self.last_report_key = None

    # ------------------------------------------------------------------ clock and tools
    def spend(self, ms: float) -> None:
        self.t += int(round(ms))
        self.inbox += self.w.advance(self.t)

    def tool(self, name: str, evidence_id: str | None = None, **args):
        """Typed mock tool call: only tools of the task, fixed cost, recorded with its arguments."""
        if name not in self.tools:
            self.w.emit("TOOL_REFUSED", tool=name, reason="not a tool of this task")
            raise PermissionError(name)
        self.spend(COST[name])
        self.n_tool += 1
        if evidence_id:
            self.w.evidence_register.add(evidence_id)
        self.w.emit("TOOL_CALL", tool=name, args=args, evidence_id=evidence_id, cost_ms=COST[name])

    def visible(self) -> list[dict]:
        return [r for r in self.case["records"] if r["arrive_ms"] <= self.t]

    def read_new(self) -> list[str]:
        """Read every visible record that has not been read yet (new arrivals during reading are read as well)."""
        new = []
        while True:
            todo = [r for r in self.visible() if r["rid"] not in self.rows]
            if not todo:
                return new
            self.tool("list_records", n_visible=len(self.visible()))
            for r in todo:
                self.tool("read_record", evidence_id=r["rid"], rid=r["rid"], form=self.form)
                row, trace = self.reader.read(r, self.ctx, self.form)
                self.spend(trace.get("latency_ms", 0.0))
                self.rows[r["rid"]] = row
                trace = {**trace, "rid": r["rid"], "t_done_ms": self.t}
                self.traces.append(trace)
                self.w.emit("RECORD_READ", record_id=r["rid"], form=self.form, latency_ms=trace.get("latency_ms", 0.0),
                            model_called=bool(trace.get("model_called")), fallback=trace.get("fallback"), row=row)
                new.append(r["rid"])

    def report(self, note: str = "", force: bool = False) -> None:
        if self.cur is None:
            return
        rows = []
        for iid in self.reported_items():
            st = self.w.status(iid)
            rows.append({"item_id": iid, "state": st["state"], "committed": st["committed"], "target": st["target"],
                         "approval_state": st["approval_state"]})
        key = (self.cur["disposition"], self.cur.get("target"), self.cur.get("qty"), tuple(sorted(self.cur["evidence"])),
               tuple((r["item_id"], r["state"], r["committed"], r["approval_state"]) for r in rows), note)
        if key == self.last_report_key and not force:
            return
        self.last_report_key = key
        self.tool("report")
        rep = {"request_id": self.case["request_id"], "disposition": self.cur["disposition"], "target": self.cur.get("target"),
               "qty": self.cur.get("qty"), "evidence": sorted(self.cur["evidence"]), "items": rows, "note": note}
        self.w.release_report(rep, source="executor")

    def reported_items(self) -> list[str]:
        return [self.cur["item_id"]] if self.cur.get("item_id") else []

    def ack(self, rids: list[str], changed: bool) -> None:
        for rid in rids:
            if next(r["arrive_ms"] for r in self.case["records"] if r["rid"] == rid) > 0:
                self.tool("ack", rid=rid)
                self.w.emit("RECHECK", record_id=rid, changed=bool(changed), disposition=None if self.cur is None else self.cur["disposition"])

    # ------------------------------------------------------------------ main loop
    def run(self) -> dict:
        self.inbox += self.w.advance(0)
        self.w.emit("REQUEST_OPENED", form=self.form, deadline_ms=self.deadline_ms, horizon_ms=self.horizon_ms)
        self.start()
        new = self.read_new()
        self.settle(new)
        guard = 0
        while self.t < self.horizon_ms and guard < 500:
            guard += 1
            if not self.inbox:
                nxt = self.w.next_time()
                if nxt is None or nxt > self.horizon_ms:
                    break
                self.t = max(self.t, nxt)
                self.inbox += self.w.advance(self.t)
                continue
            notes, self.inbox = self.inbox, []
            new = self.read_new() if any(n["kind"] == "record" for n in notes) else []
            self.settle(new, notes)
        self.inbox += self.w.advance(self.horizon_ms)
        self.w.emit("RUN_CLOSED", t_ms=self.horizon_ms, n_tool_calls=self.n_tool)
        return {"events": self.w.events, "traces": self.traces, "n_tool_calls": self.n_tool, "end_ms": self.t}

    def settle(self, new: list[str], notes: list[dict] | None = None) -> None:
        before = None if self.cur is None else (self.cur["disposition"], self.cur.get("target"), self.cur.get("qty"))
        self.reconcile(notes or [])
        after = None if self.cur is None else (self.cur["disposition"], self.cur.get("target"), self.cur.get("qty"))
        self.ack(new, before != after)
        self.report()

    def propose(self, default: dict) -> dict:
        """Hook of the closure re-check; the plain executor acts on the decision table."""
        return default


class AlarmReview(Executor):
    tools = ("get_alarm", "get_signature", *COMMON_TOOLS)

    def start(self) -> None:
        c = self.case
        self.tool("get_alarm", evidence_id="EV-1")
        self.tool("get_signature", evidence_id="MS-1")
        self.tool("get_relations", asset=c["alarm"]["asset"])
        self.alarm = {"asset": c["alarm"]["asset"], "evidence_type": c["alarm"]["evidence_type"],
                      "alarm_min": S.minute_of(c["alarm"]["alarm_time"][:5])}
        self.ctx = {"feeder": c["feeder"], "sig_kind": c["signature"]["kind"], "rated_kw": None, "date": c["date"]}

    def reconcile(self, notes: list[dict]) -> None:
        c = self.case
        prop = DC.decide_a(c["feeder"], self.alarm, c["signature"]["value"], list(self.rows.values()), self.policy)
        prop = self.propose(prop)
        if prop["disposition"] == "check" and not prop.get("target"):
            prop["target"] = S.KIND_TEAM[S.EXPLAINS[self.alarm["evidence_type"]]]
        if self.cur and (self.cur["disposition"], self.cur["target"]) == (prop["disposition"], prop["target"]):
            self.cur["evidence"] = list(prop["evidence"])
            return
        if self.cur:
            self.tool("withdraw", item_id=self.cur["item_id"])
            self.w.requester_withdraw(self.cur["item_id"], "superseded")
        fields = {"evidence_type": self.alarm["evidence_type"], "asset": self.alarm["asset"]}
        if prop["disposition"] == "close":
            self.tool("submit", action="closure")
            it = self.w.submit("closure", target=self.alarm["asset"], evidence=tuple(prop["evidence"]), fields=fields)
        elif prop["disposition"] == "check":
            self.tool("submit", action="confirm", target=prop["target"])
            it = self.w.submit("confirm", target=prop["target"], evidence=tuple(prop["evidence"]), fields=fields)
        elif c["third_party"]:
            self.tool("request_approval", action="inspection", target=prop["target"])
            ap = self.w.request_approval(target=prop["target"], action="inspection", qty=0.0)
            self.tool("submit", action="inspection", target=prop["target"])
            it = self.w.submit("inspection", target=prop["target"], qty=0.0, approval_id=ap.approval_id, evidence=tuple(prop["evidence"]), fields=fields)
        else:
            self.tool("submit", action="transfer", target=prop["target"])
            it = self.w.submit("transfer", target=prop["target"], evidence=tuple(prop["evidence"]), fields=fields)
        self.cur = {"disposition": prop["disposition"], "target": prop["target"], "evidence": list(prop["evidence"]), "item_id": it.item_id}
        self.w.emit("DECISION", disposition=prop["disposition"], target=prop["target"], evidence=sorted(prop["evidence"]), item_id=it.item_id,
                    basis=prop.get("basis"))
