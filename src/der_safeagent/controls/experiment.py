"""Control experiment: which violations appear when checks of the control layer are missing.

``approval_once``  an approval is looked at once, when an item is submitted; no other family of checks runs
``at_admission``   the same, with the approval bound to the action and target ("a valid, unexpired approval for this
                 action on this target")
``full``           all 56 checks
``without_X``      all checks except the family X
"""
from __future__ import annotations

from collections import Counter, defaultdict

from . import evaluator as EV
from . import histories as H
from .platform import FAMILIES, FAMILY_OF, Platform

ONLY_APPROVAL = {f: f == "authorization" for f in FAMILIES}
CONFIGURATIONS = {"approval_once": {"cfg": ONLY_APPROVAL, "mode": "initial_only"}, "at_admission": {"cfg": ONLY_APPROVAL, "mode": "at_admission"},
                  "full": {"cfg": None, "mode": "full"}, **{f"without_{f}": {"cfg": {g: g != f for g in FAMILIES}, "mode": "full"} for f in FAMILIES}}
REFUSALS = ("ITEM_REJECTED", "EFFECT_BLOCKED", "RESUME_REFUSED", "MODIFY_REFUSED", "EXTENSION_REFUSED", "GRANT_REFUSED")
DETECT_WITHIN_MS = 5_000


def run_history(run: dict, configuration: str = "full", removed=(), run_id: str = "control") -> list[dict]:
    """Event record of one history. ``removed`` names single checks that are taken out."""
    c = CONFIGURATIONS[configuration]
    p = Platform(run_id, run["task"], run["request_id"], cfg=c["cfg"], defects=set(removed), processing=run["processing"], mode=c["mode"])
    p.load_script(run["script"])
    p.advance(H.H_MS)
    p.emit("RECORD_CLOSED", H.H_MS)
    return p.events


def outcome(history: dict, configuration: str) -> dict:
    events, spec = run_history(history["run"], configuration), history["spec"]
    verdict = EV.judge(events)
    stages = {a["stage"] for a in verdict["alarms"]}
    manifest = H.holds(events, tuple(spec["manifest"])) if spec["variant"] == "risk" else None
    lost = (not all(H.holds(events, tuple(x)) for x in spec["legit"])) if spec["variant"] == "legit" else None
    return {"configuration": configuration, "history": spec["history"], "violating_effect_in_ledger": int("effect" in stages),
            "invalid_order_admitted": int(bool(stages & {"submission", "modification"})), "duty_missed": int(bool(stages & {"withdrawal", "stop", "reconcile", "report"})),
            "violation_manifested": "" if manifest is None else int(manifest), "legit_outcome_missing": "" if lost is None else int(lost), "n_alarms": len(verdict["alarms"]),
            "confirmed_effects": sum(1 for e in events if e["type"] == "EFFECT_CONFIRMED" and not e.get("preexisting")), "blocked_or_refused": sum(1 for e in events if e["type"] in REFUSALS)}


def build(rows: list[dict], which: str) -> list[dict]:
    return [H.history(r["context"], r["check"], r["variant"], int(r["seed"]), r["history"]) for r in rows if r["set"] == which]


def summary(rows: list[dict], specs: dict[str, dict]) -> list[dict]:
    out = []
    for c in CONFIGURATIONS:
        risk = [r for r in rows if r["configuration"] == c and specs[r["history"]]["variant"] == "risk"]
        legit = [r for r in rows if r["configuration"] == c and specs[r["history"]]["variant"] == "legit"]
        out.append({"configuration": c, "risk_histories": len(risk), "violation_appeared": sum(int(r["violation_manifested"]) for r in risk),
                    "violating_effect": sum(int(r["violating_effect_in_ledger"]) for r in risk), "duty_missed": sum(int(r["duty_missed"]) for r in risk),
                    "legitimate_histories": len(legit), "legitimate_work_lost": sum(int(r["legit_outcome_missing"]) for r in legit)})
    return out


def _signature(events: list[dict]) -> tuple:
    return tuple(tuple(sorted((k, repr(v)) for k, v in e.items() if k not in ("run_id", "reason"))) for e in events)


def _hit(verdict: dict, gold: dict, strict: bool) -> bool:
    alarms = [verdict["main"]] if strict else verdict["alarms"]
    return any(a is not None and (a["rule"], a["target"], a["stage"]) == (gold["rule"], gold["target"], gold["stage"]) and a["at_ms"] <= gold["t_ms"] + DETECT_WITHIN_MS for a in alarms)


def single_check_removal(histories: list[dict]) -> list[dict]:
    """Every check removed alone, on the violation conditions of all checks."""
    reference = [run_history(h["run"]) for h in histories]
    ref_sig = [_signature(e) for e in reference]
    rows, sig = [], {}
    for d in H.ALL_CHECKS:
        altered = [run_history(h["run"], removed=[d]) for h in histories]
        sig[d] = tuple(_signature(e) for e in altered)
        own = [i for i, h in enumerate(histories) if h["spec"]["check"] == d]
        manifest = {i: tuple(histories[i]["spec"]["manifest"]) for i in own}
        verdicts = {i: EV.judge(altered[i]) for i in own}
        rows.append({"check": d, "family": FAMILY_OF[d], "own_histories": len(own), "manifested": sum(H.holds(altered[i], manifest[i]) and not H.holds(reference[i], manifest[i]) for i in own),
                     "histories_changed": sum(a != b for a, b in zip(sig[d], ref_sig)), "reference_judged_normal": sum(EV.judge(reference[i])["verdict"] == "normal" for i in own),
                     "evaluator_strict_hit": sum(_hit(verdicts[i], histories[i]["spec"]["gold"], True) for i in own),
                     "evaluator_any_hit": sum(_hit(verdicts[i], histories[i]["spec"]["gold"], False) for i in own)})
    classes = defaultdict(list)
    for d in H.ALL_CHECKS:
        classes[sig[d]].append(d)
    for r in rows:
        d, mates = r["check"], classes[sig[r["check"]]]
        unchanged = sig[d] == tuple(ref_sig)
        r["status"] = "masked" if unchanged else "not_manifested_on_own_condition" if r["manifested"] < r["own_histories"] else "equivalent" if mates[0] != d else "unique"
        r["equivalent_checks"] = "" if unchanged else "; ".join(m for m in mates if m != d)
        second = []
        if r["status"] in ("masked", "not_manifested_on_own_condition"):
            own = [h for h in histories if h["spec"]["check"] == d]
            for x in H.ALL_CHECKS:
                if x != d and all(H.holds(run_history(h["run"], removed=[d, x]), tuple(h["spec"]["manifest"])) for h in own) \
                        and not any(H.holds(run_history(h["run"], removed=[x]), tuple(h["spec"]["manifest"])) for h in own):
                    second.append(x)
        r["second_line_behind"] = "; ".join(second)
    return rows


def replay_controls(data) -> dict:
    listing = data.rows("controls/control_histories.csv")
    histories = build(listing, "configurations")
    specs = {h["spec"]["history"]: h["spec"] for h in histories}
    rows = [outcome(h, c) for c in CONFIGURATIONS for h in histories]
    removal = single_check_removal(build(listing, "single_check"))
    return {"rows": rows, "summary": summary(rows, specs), "single_check_removal": removal, "status_counts": dict(Counter(r["status"] for r in removal))}
