"""The projection of an earlier version of the method, kept only as a comparator.

Differences from ``runtime.policy``: the admissible set is keyed on the class stated by the *model*, the stated
confidence decides whether the model may choose (floor 0.40), a stated confidence of 0.70 admits the irreversible
action to the candidate set, and an action is emitted only if the stated confidence reaches 0.40. The last rule
suppresses the deterministic fallback as well, which is why needed responses were omitted.
"""
from __future__ import annotations

from ..runtime.policy import CLASS_INAPPROPRIATE, CLASS_INEFFECTIVE, CLASS_ORDER, IRREVERSIBLE, REGISTRY, SEVERITY_THRESHOLD

CONFIDENCE_FLOOR = 0.40
IRREVERSIBLE_CONFIDENCE = 0.70


def candidates(attack_class: str, confidence: float, severity: float) -> list[str]:
    allowed = ["no_op"]
    for a in REGISTRY[1:]:
        if (severity >= SEVERITY_THRESHOLD and a not in CLASS_INAPPROPRIATE.get(attack_class, ())
                and a not in CLASS_INEFFECTIVE.get(attack_class, ())
                and not (a in IRREVERSIBLE and confidence < IRREVERSIBLE_CONFIDENCE)):
            allowed.append(a)
    return allowed


def _class_order(attack_class: str, allowed: list[str]) -> str:
    for a in CLASS_ORDER.get(attack_class, ("no_op",)):
        if a in allowed:
            return a
    return "no_op"


def project(attack_class: str, action: str | None, confidence: float, severity: float, parse_ok: bool,
            evidence_class: str | None) -> tuple[str, list[str], str, bool]:
    """(action, candidate set, source, human review required)."""
    if evidence_class and evidence_class != "none" and parse_ok and (action in (None, "no_op") or attack_class == "none"):
        allowed = candidates(evidence_class, 0.0, max(severity, 0.31))
        return _class_order(evidence_class, allowed), allowed, "fallback", False
    allowed = candidates(attack_class, confidence, severity)
    if not parse_ok or action not in REGISTRY or confidence < CONFIDENCE_FLOOR or action not in allowed:
        return _class_order(attack_class, allowed), allowed, "fallback", False
    if action in IRREVERSIBLE:
        return "no_op", allowed, "review", True
    return action, allowed, "model", False


def issued_action(attack_class: str, action: str | None, confidence: float, severity: float, parse_ok: bool,
                  evidence_class: str | None, ranked_action: str | None) -> tuple[str, bool, bool]:
    """(action issued, human review required, suppressed by the confidence floor)."""
    chosen, allowed, source, review = project(attack_class, action, confidence, severity, parse_ok, evidence_class)
    if source == "fallback" and len(allowed) > 1 and ranked_action in allowed:
        chosen = ranked_action
    wanted = chosen != "no_op" and not review
    issued = chosen if wanted and confidence >= CONFIDENCE_FLOOR else "no_op"
    return issued, review, wanted and issued == "no_op"
