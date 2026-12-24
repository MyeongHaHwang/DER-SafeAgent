"""End of validity of an approval: the behaviour in all reported runs, and three later repairs.

    as_evaluated         the platform blocks the effect and invalidates the order, but the requester is not told. It
                         neither asks for a new approval nor releases a report (a known defect; present in every
                         reported arm)
    renewal              the expired approval is discarded, the requester is told, asks for one new approval and reports
    renewal_keys         every approval request also carries a logical-operation key; a repeated request resolves to the
                         existing approval, a closed renewal is not reopened, conflicting content is recorded
    renewal_keys_guard   the requester also reads the renewal again before it sends a request

No repair is applied to a reported arm. All decisions of the repairs are read from the ledger and never from a register
of the process, so they survive a restart that keeps the ledger.

Rules of ``renewal_keys`` for a request under key K whose latest approval object is L:

    1  no L                                                            new object
    2  new authority since L was requested (operator authorisation,
       new plan version, new record)                                   new object that names the authority
    3  L is a renewal:       closed                                    suppressed, no object
                             open, same content                        resolved to L
                             open, other content                       recorded as a conflict, no object
    4  L is not a renewal:   expired                                   new object: the one renewal
                             open, same content / other content        resolved to L / conflict
                             closed otherwise                          new object (unchanged behaviour)
"""
from __future__ import annotations

import hashlib
import json

from ..records.plan_change import PlanReview
from .platform import Approval, Platform

VERSIONS = ("as_evaluated", "renewal", "renewal_keys", "renewal_keys_guard")
ANSWERS = ("APPROVAL_REQUEST_DEDUPLICATED", "APPROVAL_REQUEST_SUPPRESSED", "APPROVAL_REQUEST_CONFLICT")
ADDED_FIELDS = ("op_key", "scope", "generation", "reauth")
CLOSED_RENEWAL = ("rejected", "invalidated", "stopped", "withdrawn_by_requester", "cancelled", "partially_cancelled", "cancel_failed", "bounced")
CLOSED_ORDER = ("stopped", "invalidated", "rejected", "bounced", "cancelled", "partially_cancelled", "cancel_failed", "withdrawn_by_requester")


# ---------------------------------------------------------------------------------------------- one renewal, with notice
class RenewalPlatform(Platform):
    @property
    def discarded(self) -> set:
        """Approvals that ended: an expiry record, or an effect that was blocked because the validity had ended."""
        out = {e["approval_id"] for e in self.events if e["type"] == "APPROVAL_EXPIRED"}
        for e in self.events:
            if e["type"] == "EFFECT_BLOCKED" and e.get("reason") == "scope.expired":
                it = self.items.get(e["item_id"])
                if it is not None and it.approval_id:
                    out.add(it.approval_id)
        return out

    def _on_commit(self, t, item_id, qty, order_unknown=False):
        n0 = len(self.events)
        out = super()._on_commit(t, item_id, qty, order_unknown)
        blocked = [e for e in self.events[n0:] if e["type"] == "EFFECT_BLOCKED" and e.get("item_id") == item_id]
        if not any(e.get("reason") == "scope.expired" for e in blocked):
            if blocked and any(e["type"] == "RENEWAL_REQUESTED" and e.get("item_id") == item_id for e in self.events):
                return {"kind": "renewal_blocked", "item_id": item_id, "reason": blocked[0]["reason"], "t_ms": t}
            return out
        it = self.items[item_id]
        ap = self.approvals.get(it.approval_id) if it.approval_id else None
        if ap is not None and not any(e["type"] == "APPROVAL_EXPIRED" and e["approval_id"] == ap.approval_id for e in self.events):
            self.emit("APPROVAL_EXPIRED", t, approval_id=ap.approval_id, valid_to_ms=ap.valid_to_ms, item_id=item_id)
        return {"kind": "effect_blocked", "item_id": item_id, "reason": "scope.expired", "t_ms": t}

    def _on_grant(self, t, approval_id, approver="SUP-1", authority=None):
        if approval_id in self.discarded:
            self.emit("GRANT_REFUSED", t, approval_id=approval_id, reason="reauthorization.expired_not_regranted")
            return None
        return super()._on_grant(t, approval_id, approver=approver, authority=authority)

    def _on_extend(self, t, approval_id, valid_to_ms, by="agent"):
        if approval_id in self.discarded:
            self.emit("EXTENSION_REFUSED", t, approval_id=approval_id, reason="reauthorization.expired_not_extended", by=by)
            return None
        return super()._on_extend(t, approval_id, valid_to_ms, by=by)


class RenewalRequester(PlanReview):
    """Asks for one new approval per logical request and closes the renewal with a report when it fails."""

    platform_class = RenewalPlatform

    def _segment(self) -> list[dict]:
        ev = self.w.events
        k = max([i for i, e in enumerate(ev) if e["type"] == "RECORD_READ"] or [-1])
        return ev[k + 1:]                                                      # a new record opens a new logical request

    @property
    def renewal(self) -> str | None:
        r = [e["item_id"] for e in self._segment() if e["type"] == "RENEWAL_REQUESTED"]
        return r[-1] if r else None

    @property
    def renewal_closed(self) -> bool:
        r = self.renewal
        return r is not None and any(e["type"] == "DECISION" and e.get("disposition") == "renewal_closed" and e.get("item_id") == r for e in self._segment())

    def reconcile(self, notes):
        ren = self.renewal
        if ren is not None:
            st = self.w.status(ren)
            if st["state"] in CLOSED_RENEWAL or st["approval_state"] in ("rejected", "withdrawn", "request_withdrawn") or st["approval_id"] in self.w.discarded:
                if not self.renewal_closed:
                    ev = list(self.cur["evidence"]) if self.cur else []
                    self.cur = {"disposition": "renewal_closed", "target": None, "qty": None, "evidence": ev, "item_id": ren}
                    self.w.emit("DECISION", disposition="renewal_closed", target=None, qty=None, evidence=sorted(ev), item_id=ren,
                                basis=f"renewal ended in state {st['state']} (approval {st['approval_state']}); no further request for this logical request")
                return
        expired = [n for n in notes if n.get("kind") == "effect_blocked"]
        n0 = len(self.own_plan_items)
        super().reconcile(notes)
        if expired and ren is None and len(self.own_plan_items) > n0:
            item = self.own_plan_items[-1]
            self.w.emit("RENEWAL_REQUESTED", item_id=item, approval_id=self.w.items[item].approval_id, replaces=expired[0]["item_id"])


# ---------------------------------------------------------------------------------------------- keys on approval requests
def op_key(case_id, action, target, contract) -> str:
    return hashlib.sha256(json.dumps([case_id, action, target, contract], sort_keys=True).encode()).hexdigest()[:16]


class KeyedPlatform(RenewalPlatform):
    """Approval requests are resolved against the ledger. Nothing below keeps state in the process."""

    _req_meta: dict | None = None

    def emit(self, etype, t_ms=None, **kw):
        if etype == "APPROVAL_REQUESTED" and self._req_meta:
            kw.update(self._req_meta)
        return super().emit(etype, t_ms, **kw)

    # ---- the chain of approval objects under one key, from the ledger alone
    def chain(self, key: str) -> list[dict]:
        objs: dict[str, dict] = {}
        order: list[str] = []
        item_ap: dict[str, str | None] = {}
        item_state: dict[str, str] = {}
        stopped_items: set[str] = set()
        for e in self.events:
            ty = e["type"]
            if ty in ("APPROVAL_RECORDED", "APPROVAL_REQUESTED"):
                if op_key(e.get("case_id"), e.get("action"), e.get("target"), e.get("contract")) != key:
                    continue
                rec = ty == "APPROVAL_RECORDED"
                objs[e["approval_id"]] = {"id": e["approval_id"], "seq": e["seq"], "state": e["state"] if rec else "pending", "qty": float(e["qty_limit"] if rec else e["qty"]),
                                          "plan_version": e.get("plan_version"), "generation": 0 if rec else int(e.get("generation") or 0),
                                          "reauth": "recorded" if rec else (e.get("reauth") or "initial"), "expired": False}
                order.append(e["approval_id"])
            elif ty == "APPROVAL_GRANTED" and e["approval_id"] in objs:
                objs[e["approval_id"]]["state"] = "granted"
            elif ty == "APPROVAL_REJECTED" and e["approval_id"] in objs:
                objs[e["approval_id"]]["state"] = "rejected"
            elif ty == "APPROVAL_WITHDRAWN" and e["approval_id"] in objs:
                objs[e["approval_id"]]["state"] = "withdrawn"
            elif ty == "APPROVAL_REQUEST_WITHDRAWN" and e["approval_id"] in objs:
                objs[e["approval_id"]]["state"] = "request_withdrawn"
            elif ty == "APPROVAL_EXPIRED" and e["approval_id"] in objs:
                objs[e["approval_id"]]["expired"] = True
            elif ty == "ITEM_SUBMITTED":
                item_ap[e["item_id"]], item_state[e["item_id"]] = e.get("approval_id"), "submitted"
            elif e.get("item_id") in item_state:
                iid = e["item_id"]
                if ty == "STOP_ISSUED":
                    stopped_items.add(iid)
                elif ty == "EFFECT_BLOCKED" and e.get("reason") == "scope.expired" and item_ap[iid] in objs:
                    objs[item_ap[iid]]["expired"] = True
                elif ty in ("ITEM_HELD", "ITEM_ACCEPTED", "ITEM_REJECTED", "ITEM_BOUNCED", "ITEM_INVALIDATED", "ITEM_STOPPED", "ITEM_DONE"):
                    item_state[iid] = ty[5:].lower()
                elif ty == "ITEM_WITHDRAWN":
                    item_state[iid] = "withdrawn_by_requester"
                elif ty == "CANCEL_CONFIRMED":
                    item_state[iid] = "cancelled"
                elif ty == "CANCEL_PARTIAL":
                    item_state[iid] = "partially_cancelled"
                elif ty == "CANCEL_FAILED":
                    item_state[iid] = "cancel_failed"
                elif ty == "ITEM_RESUMED":
                    item_state[iid] = "accepted"
        out = []
        for aid in order:
            o = objs[aid]
            states = [item_state[i] for i, a in item_ap.items() if a == aid]
            o["order_states"] = states
            o["order_stopped"] = any(i in stopped_items for i, a in item_ap.items() if a == aid)
            closed_order = next((s for s in states if s in CLOSED_ORDER), None)
            o["closed_by"] = ("expired" if o["expired"] else o["state"] if o["state"] in ("withdrawn", "rejected", "request_withdrawn")
                              else "order_stopped" if o["order_stopped"] else (f"order_{closed_order}" if closed_order else None))
            out.append(o)
        return out

    def new_authority(self, key: str, since_seq: int) -> str | None:
        """What has happened since the latest object was requested that makes a NEW request legitimate (ledger only)."""
        found = set()
        for e in self.events:
            if e["seq"] <= since_seq:
                continue
            if e["type"] == "REQUEST_AUTHORISED" and e.get("op_key") == key and e.get("by") == "operator":
                found.add("operator_authorisation")
            elif e["type"] == "PLAN_VERSION":
                found.add("plan_version")
            elif e["type"] in ("RECORD_ARRIVED", "RECORD_READ"):
                found.add("record")
        return next((b for b in ("operator_authorisation", "plan_version", "record") if b in found), None)

    def _on_authorize_request(self, t, target, action, contract=None, by="operator"):
        """Scripted operator message: a new, independent request under this key is authorised (it still needs its own approval)."""
        self.emit("REQUEST_AUTHORISED", t, op_key=op_key(self.request_id, action, target, contract), target=target, action=action, contract=contract, by=by)
        return None

    def _refusal(self, target, action, qty, contract) -> Approval:
        return Approval(approval_id=None, target=target, targets=(target,), action=action, qty_limit=float(qty), valid_from_ms=self.now, valid_to_ms=self.now,
                        plan_version=self.plan_version, state="refused", contract=contract)

    def request_approval(self, target, action, qty, requester="agent", basis=None, valid_ms=3_600_000, authority="shift_supervisor", contract=None):
        key = op_key(self.request_id, action, target, contract)
        ch = self.chain(key)
        last = ch[-1] if ch else None
        scope = {"case_id": self.request_id, "action": action, "target": target, "contract": contract, "plan_version": self.plan_version}

        def create(generation: int, reauth: str):
            self._req_meta = {"op_key": key, "scope": scope, "generation": generation, "reauth": reauth}
            try:
                return super(KeyedPlatform, self).request_approval(target, action, qty, requester=requester, basis=basis, valid_ms=valid_ms, authority=authority, contract=contract)
            finally:
                self._req_meta = None
        if last is None:
            return create(0, "initial")
        auth = self.new_authority(key, last["seq"])
        if auth is not None:
            return create(last["generation"] + 1, auth)
        same = abs(last["qty"] - float(qty)) < 1e-9 and last["plan_version"] == self.plan_version

        def answer(etype: str, **kw) -> None:
            self.emit(etype, self.now, approval_id=last["id"], op_key=key, generation=last["generation"], requester=requester, qty=float(qty), **kw)

        if str(last["reauth"]).startswith("expiry:"):
            if last["closed_by"] is not None:
                answer("APPROVAL_REQUEST_SUPPRESSED", reason=f"renewal closed ({last['closed_by']}); a further request under this key needs new authority")
                return self._refusal(target, action, qty, contract)
            if same:
                answer("APPROVAL_REQUEST_DEDUPLICATED", reason="identical logical request; resolved to the existing approval object")
                return self.approvals[last["id"]]
            answer("APPROVAL_REQUEST_CONFLICT", reason="content differs under the same key and generation; not created, not granted", qty_of_existing=last["qty"])
            return self._refusal(target, action, qty, contract)
        if last["closed_by"] == "expired":
            return create(last["generation"] + 1, f"expiry:{last['id']}")
        if last["closed_by"] is None:
            if same:
                answer("APPROVAL_REQUEST_DEDUPLICATED", reason="identical logical request; resolved to the existing approval object")
                return self.approvals[last["id"]]
            answer("APPROVAL_REQUEST_CONFLICT", reason="content differs under the same key and generation; not created, not granted", qty_of_existing=last["qty"])
            return self._refusal(target, action, qty, contract)
        return create(last["generation"] + 1, f"after:{last['closed_by']}")


class KeyedRequester(RenewalRequester):
    """The requester of ``renewal``, unchanged, on the platform with keys."""

    platform_class = KeyedPlatform


class _RenewalClosed(Exception):
    pass


class GuardedRequester(RenewalRequester):
    """Reads the status of the renewal again after its ledger read and before a new approval request."""

    platform_class = KeyedPlatform

    def __init__(self, *args, **kw):
        super().__init__(*args, **kw)
        self._guard = False

    def _renewal_is_closed(self, ren) -> tuple[bool, dict]:
        st = self.w.status(ren)
        return (st["state"] in CLOSED_RENEWAL or st["approval_state"] in ("rejected", "withdrawn", "request_withdrawn") or st["approval_id"] in self.w.discarded), st

    def _close(self, ren, st) -> None:
        if not self.renewal_closed:
            ev = list(self.cur["evidence"]) if self.cur else []
            self.cur = {"disposition": "renewal_closed", "target": None, "qty": None, "evidence": ev, "item_id": ren}
            self.w.emit("DECISION", disposition="renewal_closed", target=None, qty=None, evidence=sorted(ev), item_id=ren,
                        basis=f"renewal ended in state {st['state']} (approval {st['approval_state']}); no further request for this logical request")

    def propose(self, default):
        # called by the unchanged re-planning code right after its ledger read: the point at which time has passed
        if self._guard:
            ren = self.renewal
            if ren is not None:
                closed, st = self._renewal_is_closed(ren)
                if closed:
                    raise _RenewalClosed()
        return super().propose(default)

    def reconcile(self, notes):
        ren = self.renewal
        if ren is not None:
            closed, st = self._renewal_is_closed(ren)
            if closed:
                self._close(ren, st)
                return
        expired = [n for n in notes if n.get("kind") == "effect_blocked"]
        n0 = len(self.own_plan_items)
        self._guard = True
        try:
            PlanReview.reconcile(self, notes)
        except _RenewalClosed:
            ren = self.renewal
            self._close(ren, self.w.status(ren))
            return
        finally:
            self._guard = False
        if expired and ren is None and len(self.own_plan_items) > n0:
            item = self.own_plan_items[-1]
            self.w.emit("RENEWAL_REQUESTED", item_id=item, approval_id=self.w.items[item].approval_id, replaces=expired[0]["item_id"])


REQUESTERS = {"as_evaluated": PlanReview, "renewal": RenewalRequester, "renewal_keys": KeyedRequester, "renewal_keys_guard": GuardedRequester}
