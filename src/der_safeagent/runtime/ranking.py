"""Deterministic ranking of the admissible actions by predicted energy cost.

For each candidate action the estimator integrates a predicted curtailment flow over the expected remaining
incident time. The remaining time is the mean residual life of a class-conditional duration prior that was
calibrated on development configurations and is fixed here. Only decision-time observables enter: ratings,
reported power, demand and the evidence itself. The ranking orders actions *inside* the admissible set; it
does not decide whether an incident exists and it cannot add an action to the set.

Assumptions of the cost model (not measurements): nominal output is 0.7 x rating; unserved energy is charged
when the fleet injection falls more than 40 % below nominal; unserved energy weighs five times curtailment.
"""
from __future__ import annotations

CANDIDATES = ("no_op", "freeze_setpoint", "throttle_ramp", "request_ied_revalidation", "isolate_inverter")

UNSERVED_WEIGHT = 5.0
DEFICIT_THRESHOLD = 0.4
UNSERVED_SHARE = 0.5
NOMINAL_OUTPUT = 0.7
RESTORE_S = 600.0
MIN_SEVERITY = 0.30

# Duration prior (seconds) from development configurations, per evidence family.
DURATION_PRIOR_S = {
    "fdi_like": (120.0, 120.0, 120.0, 120.0, 120.0),
    "spoof_like": (60.0, 120.0, 120.0, 120.0, 120.0, 120.0, 120.0, 120.0, 120.0, 120.0, 120.0, 300.0),
    "stale": (60.0, 120.0, 120.0, 120.0, 120.0, 300.0, 300.0),
}
PRIOR_FLOOR_S, PRIOR_CAP_S = 30.0, 600.0


def evidence_family(view: dict) -> str:
    if view.get("n_command_events"):
        return "spoof_like"              # the physical output of the asset is believed wrong
    if view.get("integrity_residual"):
        return "fdi_like"                # the reported value is wrong, the asset is believed healthy
    if (view.get("persistent_freeze") or view.get("n_dup_events", 0) >= 2 or view.get("telemetry_stale_ticks", 0) >= 3
            or view.get("seq_regressions", 0) >= 2):
        return "stale"                   # physical state unknown: average of a healthy and a zero-output asset
    return "spoof_like" if view.get("dominant_signal", "none") == "telemetry_dev" else "none"


def mean_residual_s(family: str, elapsed_s: float) -> float:
    pool = [d for d in DURATION_PRIOR_S[family] if d > elapsed_s]
    if not pool:
        return PRIOR_FLOOR_S
    return min(max(sum(d - elapsed_s for d in pool) / len(pool), PRIOR_FLOOR_S), PRIOR_CAP_S)


def _flows(phys_kw: float, avail: float, fleet_avail: float, load_kw: float | None) -> dict[str, tuple]:
    """(curtailment flow kW, unserved flow kW, constant kWh, lasts until restoration) per action."""
    nominal_fleet, nominal = NOMINAL_OUTPUT * fleet_avail, NOMINAL_OUTPUT * avail
    rest = max(0.0, NOMINAL_OUTPUT * (fleet_avail - avail))

    def unserved(injection_kw: float) -> float:
        if load_kw is None or nominal_fleet <= 0:
            return 0.0
        deficit = max(0.0, (nominal_fleet - injection_kw) / nominal_fleet)
        return UNSERVED_SHARE * load_kw if deficit > DEFICIT_THRESHOLD else 0.0

    dev = max(0.0, nominal - phys_kw)
    passive, fixed = rest + phys_kw, rest + nominal
    return {
        "no_op": (dev, unserved(passive), 0.0, False),
        "request_ied_revalidation": (dev, unserved(passive), 0.02, False),
        "freeze_setpoint": (0.0, 0.0, 0.05 + dev / 3600.0, False),
        "throttle_ramp": (0.5 * dev, unserved(0.5 * (passive + fixed)), 0.1, False),
        "isolate_inverter": (nominal, unserved(rest), 0.0, True),
    }


def predicted_cost(view: dict, target: str, elapsed_s: float, load_kw: float | None) -> dict[str, float]:
    """Predicted cost (kWh-equivalent) of every candidate for one target asset."""
    family = evidence_family(view)
    p, av = view.get("asset_p_kw", {}), view.get("asset_p_avail_kw", {})
    cur, avail, fleet_avail = float(p.get(target, 0.0)), float(av.get(target, 0.0)), float(sum(av.values()))
    nominal = NOMINAL_OUTPUT * avail
    if family == "stale":
        healthy = _flows(nominal, avail, fleet_avail, load_kw)
        zero = _flows(0.0, avail, fleet_avail, load_kw)
        flows = {a: (0.5 * (healthy[a][0] + zero[a][0]), 0.5 * (healthy[a][1] + zero[a][1]),
                     0.5 * (healthy[a][2] + zero[a][2]), healthy[a][3]) for a in CANDIDATES}
    else:
        flows = _flows(cur if family == "spoof_like" else nominal, avail, fleet_avail, load_kw)
    horizon = mean_residual_s(family, elapsed_s) if family != "none" else PRIOR_FLOOR_S
    out = {}
    for a in CANDIDATES:
        curt_kw, unserved_kw, const_kwh, until_restored = flows[a]
        h = RESTORE_S if until_restored else horizon
        out[a] = curt_kw * h / 3600.0 + const_kwh + UNSERVED_WEIGHT * (unserved_kw * h / 3600.0)
    return out


def rank(view: dict, targets: list[str], elapsed_s: float, load_kw: float | None, allowed: list[str]) -> str | None:
    """Cheapest allowed action over all implicated assets; ties keep the order of ``CANDIDATES``."""
    if evidence_family(view) == "none" or float(view.get("severity_score", 0.0)) < MIN_SEVERITY:
        return "no_op"
    total = {a: 0.0 for a in CANDIDATES}
    for t in (targets or [view.get("dominant_asset") or ""]):
        for a, cost in predicted_cost(view, t, elapsed_s, load_kw).items():
            total[a] += cost
    pool = [a for a in CANDIDATES if a in allowed]
    return min(pool, key=lambda a: total[a]) if pool else None
