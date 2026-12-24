"""Evidence Gate: is there an evidenced incident at all?

The gate sits in front of every response and every model call. It opens only when protocol or state evidence
persists for two consecutive ticks; no model text, model class or model confidence is an input. While it is
closed, no action is chosen and the adviser is not consulted.

``policy`` states which command frames count as evidence:

=====================  =====================================================================
``any``                every command frame
``failed_only``        frames whose authentication status is "failed" (default)
``unavailable``        none: no authentication status can be supplied, the command branch is off
=====================  =====================================================================

``duplicates`` is ``"evidence"`` (repeated payloads count as evidence) or ``"warning"`` (they only raise a local
observation warning). ``decimals`` rounds the reported power, for example 1 for a 0.1 kW reporting resolution.
"""
from __future__ import annotations

from dataclasses import dataclass

from . import features as F

POLICIES = ("any", "failed_only", "unavailable")
DUPLICATES = ("evidence", "warning")
WINDOW = 60                     # samples and frames kept by the monitor
PERSISTENCE = 2                 # consecutive ticks with evidence before the gate opens
TARGET_TAIL = 10


@dataclass
class EvidenceGate:
    """Two-tick persistence over the evidence terms of a view."""

    persistence: int = PERSISTENCE
    run: int = 0
    open: bool = False

    def update(self, view: dict) -> bool:
        self.run = self.run + 1 if any(F.evidence_terms(view).values()) else 0
        self.open = self.run >= self.persistence
        return self.open


def round_reported_power(tel: dict, events: list[dict], decimals: int) -> tuple[dict, list[dict]]:
    """Reporting resolution, applied to reported power only (sample and telemetry frames)."""
    tel = {**tel, "der_p_kw": {a: round(float(v), decimals) for a, v in (tel.get("der_p_kw") or {}).items()}}
    out = []
    for e in events:
        p = (e.get("payload") or {}).get("p_kw")
        if e.get("kind") == "telemetry" and isinstance(p, (int, float)) and not isinstance(p, bool):
            e = {**e, "payload": {**e["payload"], "p_kw": round(float(p), decimals)}}
        out.append(e)
    return tel, out


class GateTracker:
    """Per-stream state: rolling windows, sequence high-water mark, gate and implicated assets."""

    def __init__(self, policy: str = "failed_only", duplicates: str = "evidence", decimals: int | None = None):
        if policy not in POLICIES:
            raise ValueError(f"unknown command-evidence policy {policy!r}; expected one of {POLICIES}")
        if duplicates not in DUPLICATES:
            raise ValueError(f"duplicates must be one of {DUPLICATES}")
        self.policy, self.duplicates, self.decimals = policy, duplicates, decimals
        self.gate = EvidenceGate()
        self.telemetry: list[dict] = []
        self.events: list[dict] = []
        self.sequence_mark = -1
        self.view: dict = {}
        self.targets: list[str] = []
        self.open = False
        self.duplicate_warning = False

    def is_evidential_command(self, e: dict) -> bool:
        if e.get("kind") != "command" or self.policy == "unavailable":
            return False
        return self.policy == "any" or (e.get("payload") or {}).get("auth_valid") is False

    def update(self, tel: dict, events: list[dict]) -> dict:
        if self.decimals is not None:
            tel, events = round_reported_power(tel, events, self.decimals)
        self.telemetry = (self.telemetry + [tel])[-WINDOW:]
        self.events = (self.events + events)[-WINDOW:]
        fv = F.extract(self.telemetry, self.events)

        regressions, regressed_assets = 0, []
        for e in events:
            s_no = e.get("seq")
            if s_no is None:
                continue
            if s_no <= self.sequence_mark:
                regressions += 1
                regressed_assets.append((e.get("payload") or {}).get("asset"))
            else:
                self.sequence_mark = s_no
        if regressions:
            fv.seq_regressions = max(fv.seq_regressions, regressions + 1)

        view = dict(vars(fv))
        view["n_command_events_all"] = fv.n_command_events
        view["n_command_events"] = {"any": fv.n_command_events, "failed_only": fv.n_unauth_command_events}.get(self.policy, 0)
        view["n_dup_events_observed"] = fv.n_dup_events
        self.duplicate_warning = fv.n_dup_events >= 2
        if self.duplicates == "warning":
            view["n_dup_events"] = 0
        view["severity_score"] = F.severity(view)
        view["dominant_signal"] = F.dominant_signal(view)
        view["dominant_asset"] = self._dominant_asset(view)
        self.view = view
        self.open = self.gate.update(view)
        self.targets = self._targets(view, regressed_assets)
        return view

    def _dominant_asset(self, view: dict) -> str | None:
        z = view["asset_zscores"]
        largest = max(z.items(), key=lambda kv: abs(kv[1]))[0] if z else None
        if view["dominant_signal"] == "command":
            for e in self.events:
                if self.is_evidential_command(e):
                    return (e.get("payload") or {}).get("asset", largest)
        return largest

    def _targets(self, view: dict, regressed_assets: list) -> list[str]:
        """Assets implicated by the observable evidence, in the order in which the evidence names them."""
        now = self.telemetry[-1].get("der_p_kw") or {}
        avail = self.telemetry[-1].get("der_p_avail") or {}
        found: list[str] = []

        def add(asset) -> None:
            if asset and asset in now and asset not in found:
                found.append(asset)

        for e in self.events:
            if self.is_evidential_command(e):
                add((e.get("payload") or {}).get("asset"))
        seen: set[str] = set()
        for e in self.events:
            key = F.frame_key(e)
            if key in seen and view["n_dup_events"] >= 2:
                add((e.get("payload") or {}).get("asset"))
            seen.add(key)
        if view["seq_regressions"] >= 2:
            for asset in regressed_assets:
                add(asset)
        if view["integrity_residual"]:
            for asset in now:
                if now[asset] > avail.get(asset, float("inf")) * F.RATING_MARGIN + 1e-6:
                    add(asset)
        if view["persistent_freeze"] and len(self.telemetry) >= TARGET_TAIL:
            for asset in now:
                if all(abs(float(s.get("der_p_kw", {}).get(asset, 1.0))) < 1e-3 for s in self.telemetry[-TARGET_TAIL:]):
                    add(asset)
        if view["telemetry_stale_ticks"] >= 3:           # staleness of the whole sample cannot be localised
            for asset in now:
                add(asset)
        return found
