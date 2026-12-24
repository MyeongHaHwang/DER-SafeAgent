"""Observable features of a telemetry and event window.

``extract`` summarises the last telemetry samples and wire frames in one ``FeatureView``. It reads only
quantities that a monitoring point can observe: reported power, ratings, bus voltages, frequency, frame
contents, sequence numbers, time stamps and, for command frames, the authentication status supplied by the
protocol monitor. It never receives a scenario label or an injection flag.

The functions below it (dominant signal, severity, evidence class) work on the *view* of the gate: the same
observables after the command-evidence policy has been applied.
"""
from __future__ import annotations

from dataclasses import dataclass, field

ZSCORE_WINDOW = 60
RATING_MARGIN = 1.10            # reported power above 1.10 x rating is implausible even with measurement noise
VOLTAGE_BAND = (0.95, 1.05)

CLASS_OF_SIGNAL = {"command": "command_spoof", "freeze": "dos", "replay": "replay", "integrity_residual": "fdi"}


@dataclass
class FeatureView:
    """Observables of one tick."""

    t: float
    asset_zscores: dict[str, float] = field(default_factory=dict)
    asset_p_kw: dict[str, float] = field(default_factory=dict)
    asset_p_avail_kw: dict[str, float] = field(default_factory=dict)
    voltage_excursion_frac: float = 0.0
    voltage_min_pu: float = 1.0
    voltage_max_pu: float = 1.0
    freq_dev_hz: float = 0.0
    n_command_events: int = 0            # command frames in the window (all, or the evidential ones in a gate view)
    n_unauth_command_events: int = 0     # command frames whose authentication status is "failed"
    n_dup_events: int = 0                # frames whose (source, kind, payload) equals an earlier frame
    persistent_freeze: bool = False      # an asset reported zero power for ten consecutive samples
    telemetry_stale_ticks: int = 0       # trailing samples whose time stamp did not advance
    seq_regressions: int = 0             # frames at or below an earlier sequence number
    integrity_residual: bool = False     # reported power above 1.10 x rating


def _zscore(values: list[float], current: float) -> float:
    n = len(values)
    if n < 5:
        return 0.0
    mean = sum(values) / n
    var = sum((v - mean) ** 2 for v in values) / n
    std = var ** 0.5 or 1e-6
    return (current - mean) / std


def frame_key(event: dict) -> str:
    """Identity of a frame for the duplicate count: source, kind and payload."""
    key = (event.get("source", ""), event.get("kind", ""), str(sorted((event.get("payload") or {}).items())))
    return "|".join(map(str, key))


def extract(telemetry_window: list[dict], event_window: list[dict]) -> FeatureView:
    if not telemetry_window:
        return FeatureView(t=0.0)
    last = telemetry_window[-1]

    now: dict[str, float] = dict(last.get("der_p_kw", {}))
    avail: dict[str, float] = dict(last.get("der_p_avail", {})) or {k: 0.0 for k in now}
    z: dict[str, float] = {}
    for asset, p in now.items():
        history = [float(s.get("der_p_kw", {}).get(asset, p)) for s in telemetry_window[:-1][-ZSCORE_WINDOW:]]
        z[asset] = _zscore(history, float(p))

    v = list(dict(last.get("v_pu", {})).values())
    v_frac, v_min, v_max = 0.0, 1.0, 1.0
    if v:
        lo, hi = VOLTAGE_BAND
        v_frac = sum(1 for x in v if x < lo or x > hi) / len(v)
        v_min, v_max = min(v), max(v)

    n_cmd = n_unauth = n_dup = seq_reg = 0
    seen: set[str] = set()
    seq_max = None
    for e in event_window:
        if e.get("kind") == "command":
            n_cmd += 1
            if (e.get("payload") or {}).get("auth_valid") is False:
                n_unauth += 1
        s_no = e.get("seq")
        if s_no is not None:
            if seq_max is not None and s_no <= seq_max:
                seq_reg += 1
            else:
                seq_max = s_no
        k = frame_key(e)
        if k in seen:
            n_dup += 1
        seen.add(k)

    frozen = False
    if len(telemetry_window) >= 10:
        for asset, p in now.items():
            if all(abs(float(s.get("der_p_kw", {}).get(asset, p))) < 1e-3 for s in telemetry_window[-10:]):
                frozen = True
                break

    stale = 0
    if len(telemetry_window) >= 2:
        t_prev = float(telemetry_window[-1].get("t", 0.0))
        for s in reversed(telemetry_window[:-1]):
            t_s = float(s.get("t", 0.0))
            if t_s < t_prev - 1e-9:
                break
            stale += 1
            t_prev = t_s

    return FeatureView(t=float(last.get("t", 0.0)), asset_zscores=z, asset_p_kw=now, asset_p_avail_kw=avail,
                       voltage_excursion_frac=v_frac, voltage_min_pu=v_min, voltage_max_pu=v_max,
                       freq_dev_hz=abs(float(last.get("freq_hz", 60.0)) - 60.0), n_command_events=n_cmd,
                       n_unauth_command_events=n_unauth, n_dup_events=n_dup, persistent_freeze=frozen,
                       telemetry_stale_ticks=stale, seq_regressions=seq_reg,
                       integrity_residual=any(now.get(a, 0.0) > avail.get(a, float("inf")) * RATING_MARGIN + 1e-6
                                              for a in now))


# ---------------------------------------------------------------------------
def dominant_signal(view: dict) -> str:
    """Fixed priority order over the observable signatures."""
    if view["n_command_events"] >= 1:
        return "command"
    if view["persistent_freeze"]:
        return "freeze"
    if view["n_dup_events"] >= 2 or view["seq_regressions"] >= 2:
        return "replay"
    if view["telemetry_stale_ticks"] >= 3:
        return "freeze"
    if view["integrity_residual"]:
        return "integrity_residual"
    z = view.get("asset_zscores") or {}
    if z and max(abs(float(v)) for v in z.values()) > 3.0:
        return "telemetry_dev"
    return "none"


def severity(view: dict) -> float:
    """Severity in [0, 1]: the maximum of fixed terms, one per signature."""
    sev = 0.0
    n_cmd = int(view["n_command_events"])
    if n_cmd >= 1:
        sev = max(sev, min(1.0, 0.55 + 0.06 * n_cmd))
    if view["persistent_freeze"]:
        sev = max(sev, 0.78)
    if view["n_dup_events"] >= 2:
        sev = max(sev, min(1.0, 0.55 + 0.05 * view["n_dup_events"]))
    z = view.get("asset_zscores") or {}
    if z:
        sev = max(sev, min(1.0, max(abs(float(x)) for x in z.values()) / 8.0))
    if view["voltage_excursion_frac"] > 0.0:
        sev = max(sev, min(1.0, 0.4 + view["voltage_excursion_frac"]))
    if view["telemetry_stale_ticks"] >= 3:
        sev = max(sev, 0.65)
    if view["integrity_residual"]:
        sev = max(sev, 0.60)
    if view["seq_regressions"] >= 2:
        sev = max(sev, 0.60)
    return sev


def evidence_class(view: dict) -> str:
    """Class implied by protocol and state evidence. A physical deviation alone gives ``none``."""
    return CLASS_OF_SIGNAL.get(dominant_signal(view), "none")


def rule_class(view: dict) -> str:
    """Signal-to-class map of the rule-based classifier and of the direct response.

    It equals ``evidence_class`` except that a large physical deviation is mapped to false data injection."""
    signal = dominant_signal(view)
    return "fdi" if signal == "telemetry_dev" else CLASS_OF_SIGNAL.get(signal, "none")


def evidence_terms(view: dict) -> dict[str, bool]:
    """The individual protocol and state signatures the gate accepts as evidence."""
    return {"command": view["n_command_events"] >= 1, "integrity_residual": bool(view["integrity_residual"]),
            "persistent_freeze": bool(view["persistent_freeze"]), "duplicate": view["n_dup_events"] >= 2,
            "stale": view["telemetry_stale_ticks"] >= 3, "seq_regression": view["seq_regressions"] >= 2}


def reasons(view: dict) -> list[str]:
    return [name for name, present in evidence_terms(view).items() if present]
