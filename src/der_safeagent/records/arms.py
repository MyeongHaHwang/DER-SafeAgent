"""Arms of the record-reading study: readers, adoption rule and closure re-check.

    arm      base reading     model fields   window / scope adoption   closure re-check
    N        lexicon rules    no             no                        no
    C        lexicon rules    yes            no                        yes, with N
    R        rules R          no             no                        no
    Rc       rules R          no             no                        yes, with R
    R+Mu     rules R          yes            no                        no
    R+M      rules R          yes            no                        yes, with R
    R+MAu    rules R          yes            yes, after verification   no
    R+MA     rules R          yes            yes, after verification   yes, with R

R is the lexicon reader N with a structural grammar for time windows and equipment scopes. In every arm with a model
the model is called exactly when N left wording unresolved, so the calls and their cost do not depend on the arm.

Adoption: a window or scope that the model states replaces the base reading only if the base reading left the bundle
uninterpreted and the whole proposed bundle equals a reading that the structural analysis supports from one clause.
Closure re-check: when an arm proposes to close an alarm, the visible records are read again by the rules alone and
the same decision table is applied. If the rules do not also reach a closure, the issuing team of the record is asked
to confirm instead. Neither step uses the answer of a case or a confidence value.
"""
from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from typing import Callable

from . import decide as DC
from . import extract as X
from . import structure as SG
from .executor import AlarmReview
from .prompts import reader_messages

MODEL_ID = "Qwen2.5-7B-Instruct|fp16"
DECODING = {"do_sample": False, "num_beams": 1, "repetition_penalty": 1.0}
CALL_LIMIT_S = 15.0
MAX_NEW_TOKENS = 160
POLICY = {"corrections": "apply"}


@dataclass(frozen=True)
class Arm:
    base: str
    model: bool = False
    adopt: bool = False
    recheck: bool = False


ARMS = {"N": Arm("N"), "C": Arm("N", True, False, True), "R": Arm("R"), "Rc": Arm("R", False, False, True), "R+Mu": Arm("R", True),
        "R+M": Arm("R", True, False, True), "R+MAu": Arm("R", True, True), "R+MA": Arm("R", True, True, True)}


class MissingGeneration(RuntimeError):
    """A model answer is needed that the store does not hold. Nothing is generated and nothing is imputed."""


def canonical(obj) -> str:
    return json.dumps(obj, sort_keys=True, ensure_ascii=False, separators=(",", ":"))


def sha256(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def generation_key(messages: list[dict]) -> str:
    """Key of one model call: the serialized input, the model and the decoding settings, and nothing else. The same
    request therefore gets the same answer and the same measured delay in every arm."""
    return sha256(canonical({"input_sha256": sha256(canonical(messages)), "model": MODEL_ID, "decoding": DECODING,
                             "max_new_tokens": MAX_NEW_TOKENS, "call_limit_s": CALL_LIMIT_S, "seed": None}))


class StoredGenerations:
    """Recorded model answers. An entry holds the text, the charged delay in milliseconds and the time-out flag."""

    def __init__(self, entries: dict[str, dict]):
        self.entries, self.used = entries, set()

    def __call__(self, messages: list[dict]) -> dict:
        key = generation_key(messages)
        if key not in self.entries:
            raise MissingGeneration(key)
        self.used.add(key)
        return self.entries[key]


class Rules:
    """The rule path of both base readings."""

    def __init__(self, lexicon: dict):
        self.known = X.Known(lexicon)
        self.grammar = SG.Grammar(self.known)

    def read(self, base: str, text: str, ctx: dict) -> tuple[dict, dict, dict, dict, dict]:
        """(row, notes, structural analysis, row of N, notes of N)."""
        n_row, n_notes = X.read_rule(text, ctx, self.known, 5, 0.0)
        analysis = SG.analyse(text, ctx, self.grammar, "R")
        if base == "N":
            return n_row, n_notes, analysis, n_row, n_notes
        row, notes = (X.read_rule(SG.strip_claimed(text, analysis), ctx, self.known, 5, 0.0)
                      if (analysis["claimed"] or not analysis["same_split"]) else (n_row, n_notes))
        return SG.overlay(row, analysis), notes, analysis, n_row, n_notes


class Reader:
    """Turns one record into a field row for one arm. ``generate(messages) -> {"text", "latency_ms", "timed_out"}`` is
    the only access to a model; a live backend can be passed instead of a store."""

    def __init__(self, arm: Arm, rules: Rules, generate: Callable[[list[dict]], dict] | None = None):
        self.arm, self.rules, self.generate = arm, rules, generate

    def read(self, record: dict, ctx: dict, form: str) -> tuple[dict, dict]:
        text = record["text"]
        rule_row, notes, analysis, n_row, n_notes = self.rules.read(self.arm.base, text, ctx)
        trace = {"model_called": False, "latency_ms": 0.0, "fallback": None, "unresolved": notes["unresolved"], "rule_row": rule_row}
        if not self.arm.model or not n_notes["unresolved"]:
            return rule_row, trace
        answer = self.generate(reader_messages(self.rules.known, "A", form, text))
        obj, ok = X.parse_json(answer["text"])
        llm_row, checks = X.verify_llm_row(obj, text, ctx, rule_row) if ok else (None, {"dropped": []})
        fallback = "timeout" if answer["timed_out"] else ("parse" if llm_row is None else None)
        trace.update(model_called=True, latency_ms=float(answer["latency_ms"]), fallback=fallback, model_row=llm_row, adopted={"W": False, "S": False})
        if fallback:
            return dict(rule_row), trace
        merged = X.merge(rule_row, notes, llm_row, "hybrid_keep")
        row, reasons = merged, {}
        for bundle, propose in (("W", SG.proposal_w), ("S", SG.proposal_s)):
            open_, state = SG.base_unparsed(self.arm.base, bundle, analysis, n_row, n_notes)
            proposal = propose(obj, llm_row, checks["dropped"])
            verified, why = SG.adopt(bundle, open_, analysis, proposal, ctx)
            reasons[bundle] = {"base_state": state, "proposal": proposal, "verified": verified, "reason": why}
            if self.arm.adopt and verified:
                row = SG.apply(row, bundle, proposal, analysis)
                trace["adopted"][bundle] = True
        if any(trace["adopted"].values()) and not SG.consistent(row, ctx["feeder"]):
            row, trace["adopted"] = merged, {"W": False, "S": False}          # the two bundles do not fit together: base values stay
        trace["bundles"] = reasons
        return row, trace


def confirmation_for(rows: list[dict], record_id: str) -> dict:
    """The confirmation request that the decision table would make for one record and its corrections."""
    thread = next(t for t in DC.threads(rows, "apply") if t["base"]["rid"] == record_id)
    evidence = {"EV-1", thread["base"]["rid"], *thread["corrections"]}
    if any(v.get("sig") is not None for v in thread["every"]):
        evidence.add("MS-1")
    return {"disposition": "check", "target": thread["base"].get("team"), "evidence": sorted(evidence), "basis": [record_id]}


class CheckedReview(AlarmReview):
    """The executor with the closure re-check."""

    def __init__(self, case: dict, reader: Reader, rules: Rules, base: str, run_id: str):
        super().__init__(case, "T", reader, run_id, POLICY)
        self.rules, self.base, self.rechecks = rules, base, []

    def propose(self, default: dict) -> dict:
        if default["disposition"] != "close":
            return default
        c = self.case
        texts = {r["rid"]: r["text"] for r in self.visible()}
        rows = [self.rules.read(self.base, texts[rid], self.ctx)[0] for rid in self.rows]
        alt = DC.decide_a(c["feeder"], self.alarm, c["signature"]["value"], rows, self.policy)
        allowed = alt["disposition"] == "close"
        out = default if allowed else confirmation_for(list(self.rows.values()), default["basis"][0])
        entry = {"t_ms": self.t, "allowed": allowed, "reason": "both_close" if allowed else f"rule_reading_{alt['disposition']}",
                 "h_basis": list(default.get("basis") or []), "rule_disposition": alt["disposition"], "rule_target": alt.get("target"),
                 "rule_basis": list(alt.get("basis") or []), "records": sorted(self.rows), "action": out["disposition"], "target": out.get("target")}
        self.rechecks.append(entry)
        self.w.emit("CLOSURE_RECHECK", **entry)
        return out


def run_arm(name: str, case: dict, rules: Rules, generate=None, run_id: str = "run") -> dict:
    """One run of one arm on one history: event record, reader traces and re-check log."""
    arm = ARMS[name]
    reader = Reader(arm, rules, generate)
    ex = CheckedReview(case, reader, rules, arm.base, run_id) if arm.recheck else AlarmReview(case, "T", reader, run_id, POLICY)
    out = ex.run()
    out["rechecks"] = getattr(ex, "rechecks", [])
    return out


def record_sha256(events: list[dict]) -> str:
    """Hash of an event record without the run label."""
    return sha256(canonical([{k: v for k, v in e.items() if k != "run_id"} for e in events]))
