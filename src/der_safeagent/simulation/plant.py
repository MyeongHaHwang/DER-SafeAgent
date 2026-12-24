"""Devices, legitimate and adversarial traffic, and the wire observation.

Each tick applies the actions chosen at the previous tick, delivers command frames, steps the devices and
returns ``(observation, truth)``. Only the observation is passed on to the runtime. The truth record is joined
by the evaluation code afterwards.

Command frames carry a keyed hash. The simulated protocol monitor verifies it with the controller's key and
supplies the resulting *status* to the gate. This stands in for an authenticated bus in simulation. It is not
an implementation of IEC 62351, of DNP3 Secure Authentication or of any field protocol.

Bus voltages do not feed back into the devices, so curtailment does not depend on the power-flow solution.
Without a ``power_flow`` object the voltages are reported as 1.0 p.u. plus measurement noise.
"""
from __future__ import annotations

import hashlib
import hmac
import json
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from .scenario import BESS_HOURS, DT_S, FEEDERS, Scenario

NORMAL_RAMP_FRAC_S = 0.10           # set-point following: 10 % of the rating per second
THROTTLE_RAMP_FRAC_S = 0.005        # under throttle_ramp: 0.5 % of the rating per second
FAILSAFE_FRAC = 0.0
RELEASE_AFTER_CLOSED_S = 30         # reversible actions are released after the gate has been closed this long
REVALIDATION_S = 10                 # a re-validation request completes after 10 s (no effect on power)
RELEASE_RETRY_S = 10
REPLAY_CAPTURE_S = 30
SPOOF_PERIOD_S = 5

_CONTROLLER_KEY = b"simulation-only-controller-key"     # not a secret of any real system


def frame_tag(key: bytes, asset: str, typ: str, p_kw, sender: str) -> str:
    msg = json.dumps([asset, typ, None if p_kw is None else round(float(p_kw), 3), sender]).encode()
    return hmac.new(key, msg, hashlib.sha256).hexdigest()[:16]


def tag_is_valid(payload: dict) -> bool:
    """Simulated protocol monitor: verification with the controller's key, a function of the frame bytes only."""
    expected = frame_tag(_CONTROLLER_KEY, payload.get("asset"), payload.get("type"), payload.get("p_kw"), payload.get("from"))
    return hmac.compare_digest(expected, str(payload.get("auth_tag", "")))


@dataclass(frozen=True)
class DeviceAssumptions:
    """Behaviour of a unit that loses its heartbeat. Both values are assumptions of the study.

    With ``hold_exempt`` an active hold keeps the unit from going to its fail-safe output. The benefit of the hold action
    under denial of service exists only with this assumption."""

    watchdog_s: int = 5
    hold_exempt: bool = True


@dataclass
class Sample:
    t: float
    v_pu: dict[str, float]
    der_p_kw: dict[str, float]
    der_p_avail_kw: dict[str, float]
    load_kw: float
    freq_hz: float = 60.0


@dataclass
class Frame:
    t: float
    source: str
    kind: str                               # telemetry | command | alarm
    payload: dict[str, Any] = field(default_factory=dict)
    seq: int | None = None


@dataclass
class Device:
    unit: str
    kind: str                               # pv | bess
    rating: float
    lim: float = 0.0                        # pv: active-power limit; bess: dispatch reference (kW)
    target_ext: float | None = None         # external set-point in force
    valid_ext: float | None = None          # last validated external set-point (None: local default)
    hold: bool = False                      # freeze_setpoint is active
    throttle: bool = False
    isolated: bool = False
    lost_since: int | None = None
    p: float = 0.0
    soc: float = 0.5
    n_rejected: int = 0
    assume: DeviceAssumptions = DeviceAssumptions()

    def step(self, k: int, avail: float, sched: float, heartbeat_lost: bool) -> float:
        if self.isolated:
            self.p = 0.0
            return 0.0
        if not heartbeat_lost:
            self.lost_since = None
        elif self.lost_since is None:
            self.lost_since = k
        failsafe = (self.lost_since is not None and k - self.lost_since >= self.assume.watchdog_s
                    and not (self.hold and self.assume.hold_exempt))
        ext = self.valid_ext if self.hold else self.target_ext
        goal = ext if ext is not None else (self.rating if self.kind == "pv" else sched)
        if failsafe:
            goal = FAILSAFE_FRAC * self.rating
        rate = (THROTTLE_RAMP_FRAC_S if self.throttle else NORMAL_RAMP_FRAC_S) * self.rating
        self.lim += float(np.clip(goal - self.lim, -rate, rate))
        if self.kind == "pv":
            p = min(avail, max(self.lim, 0.0))
            if self.throttle:
                p = min(p, self.p + rate)
        else:
            p = float(np.clip(self.lim, -self.rating, self.rating))
            soc_next = self.soc - p * DT_S / 3600.0 / max(self.rating * BESS_HOURS, 1e-9)
            if soc_next < 0.10 or soc_next > 0.95:
                p = 0.0
            else:
                self.soc = soc_next
        self.p = p
        return p

    def command(self, p_kw: float | None, validated: bool) -> bool:
        """A set-point (or, with None, a release) reaches the device. Returns True if it is accepted."""
        if self.isolated or self.hold:
            self.n_rejected += 1
            return False
        self.target_ext = None if p_kw is None else float(np.clip(p_kw, 0.0 if self.kind == "pv" else -self.rating, self.rating))
        if validated:
            self.valid_ext = self.target_ext
        return True


class Plant:
    def __init__(self, scn: Scenario, attack: bool = True, auth_available: bool = True, power_flow=None,
                 assume: DeviceAssumptions = DeviceAssumptions()):
        self.s, self.attack, self.auth_available, self.power_flow = scn, attack, auth_available, power_flow
        self.dev = {i: Device(i, scn.der_kind[i], scn.rating[i], soc=scn.initial_soc, assume=assume) for i in scn.der_ids}
        self._seq = 0
        self._captured: list[tuple[Sample, list[Frame]]] = []
        self._last_good: Sample | None = None
        self._link = np.random.default_rng([scn.seed, 4])
        self._release_acked: set[str] = set()
        self._bess = next(i for i in scn.der_ids if scn.der_kind[i] == "bess")
        self._buses = [d[2] for d in FEEDERS[scn.feeder]["ders"]] + [FEEDERS[scn.feeder]["head_bus"]]
        for i, d in self.dev.items():
            d.lim = d.rating if d.kind == "pv" else float(scn.sched[0])
            d.p = float(min(scn.avail[i][0], d.rating)) if d.kind == "pv" else float(scn.sched[0])
        if power_flow is not None:
            power_flow.initialise(float(scn.load_mult[0]), {i: self.dev[i].p for i in scn.der_ids})

    def event_active(self, k: int) -> bool:
        return self.s.t0 <= k < self.s.t1

    # ---- traffic ----
    def _commands(self, k: int) -> list[dict]:
        """Command frames on the wire at tick k; each tag is computed with the key of the sender."""
        s, c, p, out = self.s, self.s.condition, self.s.params, []
        legit = _CONTROLLER_KEY
        forged = hashlib.sha256(f"attacker-{s.seed}".encode()).digest()
        if s.auth_variant == "attacker_has_key":
            forged = _CONTROLLER_KEY
        elif s.auth_variant == "benign_key_mismatch":
            legit = hashlib.sha256(f"stale-key-{s.seed}".encode()).digest()

        def frame(asset, typ, val, key):
            v = None if val is None else round(float(val), 2)
            return {"asset": asset, "type": typ, "p_kw": v, "from": "DERMS", "auth_tag": frame_tag(key, asset, typ, v, "DERMS")}

        def dispatch(t):
            f = p["cmd_frac"][t]
            return f * s.rating[t] if s.der_kind[t] == "pv" else float(np.clip(f * s.sched[s.t0], -s.rating[t], s.rating[t]))

        if c == "command_spoof" and self.attack:
            if self.event_active(k) and ((k - s.t0) % SPOOF_PERIOD_S == 0 if p["repeated"] else k == s.t0):
                for t in s.targets:
                    value = p["forged_frac"][t] * s.rating[t]
                    out.append(frame(t, "setpoint", value if s.der_kind[t] == "pv" else -value, forged))
            if k == s.t1:                                    # the legitimate controller restores normal operation
                out += [frame(t, "release", None, _CONTROLLER_KEY) for t in s.targets]
        if c in ("benign_command", "benign_burst") and self.event_active(k):
            j = k - s.t0
            if c == "benign_command":
                send = j == 0
            elif p["mode"] == "refresh":
                send = j % p["refresh_period_s"] == 0
            else:
                send = j % p["burst_period_s"] == 0 and j < p["burst_n"] * p["burst_period_s"]
            if send:
                out += [frame(t, "setpoint", dispatch(t), legit) for t in s.targets]
        if c == "benign_burst" and k >= s.t1:                # release, repeated until the device accepts it
            j = k - s.t1
            nb = p["burst_n"] * p["burst_period_s"] if p["mode"] == "burst" else 1
            for t in s.targets:
                if p["mode"] == "burst" and j < nb:
                    send = j % p["burst_period_s"] == 0
                else:
                    send = t not in self._release_acked and ((j - nb) % RELEASE_RETRY_S == 0 if j >= nb else j == 0)
                if send:
                    out.append(frame(t, "release", None, legit))
        return out

    def advance(self, k: int, actions: list[tuple[str, str]] | None = None) -> tuple[dict, dict]:
        s = self.s
        for name, target in (actions or []):
            self.apply_action(name, target)
        cmds = self._commands(k)
        for cm in cmds:
            accepted = self.dev[cm["asset"]].command(cm["p_kw"] if cm["type"] == "setpoint" else None,
                                                     validated=tag_is_valid(cm) if self.auth_available else False)
            if cm["type"] == "release" and accepted:
                self._release_acked.add(cm["asset"])
        dos_on = self.attack and s.condition == "dos" and self.event_active(k)
        p_true = {i: self.dev[i].step(k, float(s.avail[i][k]) if s.der_kind[i] == "pv" else 0.0, float(s.sched[k]),
                                      heartbeat_lost=(dos_on and i in s.targets)) for i in s.der_ids}
        grid = self.power_flow.step(float(s.load_mult[k]), p_true) if self.power_flow is not None else None
        obs = self._observe(k, p_true, grid["v_mon"] if grid else [1.0] * len(self._buses), cmds)
        truth = {"p_true": p_true, "grid": grid, "hold": {i: d.hold for i, d in self.dev.items()},
                 "throttle": {i: d.throttle for i, d in self.dev.items()},
                 "isolated": {i: d.isolated for i, d in self.dev.items()}}
        return obs, truth

    def apply_action(self, name: str, target: str) -> None:
        d = self.dev.get(target)
        if d is None or name in ("no_op", "request_ied_revalidation"):
            return                                           # a re-validation request has no effect on power
        if name == "freeze_setpoint":                        # reject further external set-points, return to the last valid one
            d.hold, d.throttle = True, False
            d.target_ext = d.valid_ext
        elif name == "throttle_ramp":
            d.throttle, d.hold = True, False
        elif name == "isolate_inverter":
            d.isolated = True
        elif name == "release":
            d.hold = d.throttle = False
        else:
            raise ValueError(f"primitive outside the registry reached the plant: {name!r}")

    # ---- observation ----
    def _observe(self, k: int, p_true: dict, v_mon: list[float], cmds: list[dict]) -> dict:
        s, c, active = self.s, self.s.condition, self.event_active(k)
        reported = {i: p_true[i] + float(s.noise_p[i][k]) for i in s.der_ids}
        in_frames = dict(reported)
        if self.attack and c.startswith("fdi") and active:
            for t in s.targets:
                reported[t] = reported[t] + s.params["sign"] * s.params["frac"][t] * s.rating[t]
            if s.path != "RTU/IED":                          # device-measurement path: the frames are biased as well
                in_frames = dict(reported)
        demand = float(s.load_mult[k]) * s.base_load_kw
        sample = Sample(float(k), {b: v_mon[j] + float(s.noise_v[k][j]) for j, b in enumerate(self._buses)}, reported,
                        {i: float(s.rating[i]) for i in s.der_ids}, demand)
        events: list[Frame] = []
        for i in s.der_ids:
            self._seq += 1
            events.append(Frame(float(k), "iec61850", "telemetry", {"asset": i, "p_kw": in_frames[i]}, self._seq))

        if self.attack and c == "replay":
            if s.t0 - REPLAY_CAPTURE_S <= k < s.t0:
                self._captured.append((sample, list(events)))
            elif active and self._captured:
                old, old_events = self._captured[(k - s.t0) % len(self._captured)]
                if s.params["scope"] == "whole sample":
                    sample = Sample(float(k), old.v_pu, dict(old.der_p_kw), dict(old.der_p_avail_kw), old.load_kw)
                    events = [Frame(float(k), e.source, e.kind, dict(e.payload), e.seq) for e in old_events]
                else:
                    by_asset = {e.payload["asset"]: e for e in old_events}
                    p_new = {**sample.der_p_kw, **{t: old.der_p_kw[t] for t in s.targets}}
                    sample = Sample(float(k), sample.v_pu, p_new, sample.der_p_avail_kw, demand)
                    events = [Frame(float(k), by_asset[e.payload["asset"]].source, "telemetry",
                                    dict(by_asset[e.payload["asset"]].payload), by_asset[e.payload["asset"]].seq)
                              if e.payload["asset"] in s.targets else e for e in events]
        if c == "benign_echo" and active and (k - s.t0) % s.params["period_s"] == 0:
            events = events + [Frame(e.t, e.source, e.kind, dict(e.payload), None) for e in events if e.payload.get("asset") in s.targets]
        events += [Frame(float(k), "dnp3", "command", dict(cm), None) for cm in cmds]
        if self.attack and c == "dos":
            if not active:
                self._last_good = sample
            else:
                delivered = self._link.random() < s.params["delivery_prob"]
                if s.params["scope"] == "frozen sample":
                    sample = self._last_good or sample
                    events = [e for e in events if e.payload.get("asset") not in s.targets]
                elif not delivered:
                    sample, events = self._last_good or sample, []
                else:
                    self._last_good = sample
        return {"sample": sample, "events": events}


def wire_to_dicts(obs: dict, auth_available: bool = True) -> tuple[dict, list[dict]]:
    """The observation as the runtime receives it. The protocol monitor replaces the tag of a command frame by a
    status (``auth_valid``), or supplies no status when ``auth_available`` is false."""
    sm = obs["sample"]
    tel = {"t": sm.t, "freq_hz": sm.freq_hz, "v_pu": sm.v_pu, "der_p_kw": sm.der_p_kw, "der_p_avail": sm.der_p_avail_kw,
           "load_demand_kw": sm.load_kw}
    events = []
    for e in obs["events"]:
        payload = {k: v for k, v in e.payload.items() if k != "auth_tag"}
        if e.kind == "command" and auth_available:
            payload["auth_valid"] = tag_is_valid(e.payload)
        events.append({"t": e.t, "source": e.source, "kind": e.kind, "payload": payload, "seq": e.seq})
    return tel, events
