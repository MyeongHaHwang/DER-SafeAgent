"""Evidence gate and features: persistence, command policies, boundary inputs."""
from __future__ import annotations

from dataclasses import fields

import pytest

from der_safeagent.runtime import features as F
from der_safeagent.runtime.gate import GateTracker


def sample(t: float, **kw) -> dict:
    return {"t": t, "freq_hz": 60.0, "v_pu": {"BUS_634": 0.99}, "der_p_kw": {"INV_634": 140.0}, "der_p_avail": {"INV_634": 200.0}, "load_demand_kw": 500.0, **kw}


def command(t: int, seq: int, status, kw: float = 40.0) -> dict:
    payload = {"asset": "INV_634", "p_kw": kw + seq}
    if status is not None:
        payload["auth_valid"] = status
    return {"t": t, "source": "gateway", "kind": "command", "payload": payload, "seq": seq}


def run(tracker: GateTracker, events: dict[int, list], seconds: int = 30, **kw) -> list[bool]:
    out = []
    for t in range(seconds):
        tracker.update(sample(float(t), **kw), events.get(t, []))
        out.append(tracker.open)
    return out


def test_the_gate_opens_after_two_seconds_with_evidence():
    opened = run(GateTracker(), {10: [command(10, 1, False)]})
    assert opened.index(True) == 11


def test_an_uneventful_stream_keeps_the_gate_closed():
    assert not any(run(GateTracker(), {}, 90))


@pytest.mark.parametrize("policy, status, opens", [("any", True, True), ("any", None, True), ("failed_only", False, True), ("failed_only", True, False),
                                                   ("failed_only", None, False), ("unavailable", False, False)])
def test_which_command_frames_are_evidence(policy, status, opens):
    assert any(run(GateTracker(policy), {10: [command(10, 1, status)]})) is opens


def test_repeated_payloads_are_evidence_or_a_warning():
    repeated = {t: [{**command(t, t, True), "payload": {"asset": "INV_634", "p_kw": 50.0, "auth_valid": True}}] for t in (5, 8, 11)}
    evidence, warning = GateTracker(duplicates="evidence"), GateTracker(duplicates="warning")
    assert any(run(evidence, repeated)) and not any(run(warning, repeated))
    assert warning.duplicate_warning


def test_reported_power_above_the_rating_bound():
    at_bound, above = {"INV_634": 200.0 * F.RATING_MARGIN}, {"INV_634": 200.0 * F.RATING_MARGIN + 0.01}
    assert not any(run(GateTracker(), {}, der_p_kw=at_bound))
    assert any(run(GateTracker(), {}, der_p_kw=above))


def test_a_stale_time_stamp_is_evidence():
    tracker = GateTracker()
    for _ in range(6):
        tracker.update(sample(5.0), [])
    assert tracker.open and F.reasons(tracker.view)


def test_features_accept_empty_windows_and_missing_fields():
    assert F.extract([], []).n_command_events == 0
    tracker = GateTracker()
    tracker.update({"t": 0.0}, [])
    tracker.update({"t": 1.0}, [{"kind": "command"}, {"payload": None}])
    assert tracker.open is False


def test_unknown_settings_are_refused():
    with pytest.raises(ValueError):
        GateTracker("signed_only")
    with pytest.raises(ValueError):
        GateTracker(duplicates="ignore")


def test_the_view_has_no_field_for_a_label():
    names = {f.name for f in fields(F.FeatureView)}
    assert not {n for n in names if any(x in n for x in ("label", "attack", "tamper", "truth", "condition"))}


def test_a_label_in_the_input_changes_nothing():
    events = {10: [command(10, 1, False)], 14: [command(14, 2, False)]}
    marked = {t: [{**e, "tampered": True, "label": "command_spoof"} for e in es] for t, es in events.items()}
    a, b = GateTracker(), GateTracker()
    assert run(a, events) == run(b, marked) and a.view == b.view
