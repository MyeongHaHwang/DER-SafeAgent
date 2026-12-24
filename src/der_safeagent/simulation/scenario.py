"""Synthetic scenarios: exogenous profiles, event window, targets and event parameters.

A scenario is a deterministic function of one configuration row and its seed. This is the only place in which
labels live; the runtime never receives a scenario object (it only sees ``plant.wire_to_dicts``).

All profiles are synthetic. The modelling constants below are assumptions of the study, not measurements of a
real installation; ``docs/methods.md`` lists them.
"""
from __future__ import annotations

import hashlib
import math
from dataclasses import dataclass, field
from typing import Any

import numpy as np

DT_S = 1.0
T_PRE_S = 120                       # observations before the event window
T_REC_S = 120                       # observations after the event window
EVENT_LEN_S = {"short": 60, "medium": 180, "long": 420}
EVENT_LEN_JITTER = 0.10
LOAD_LEVEL = {"light": 0.45, "normal": 0.70, "peak": 1.00}
PENETRATION = {"low": 0.20, "medium": 0.50, "high": 0.90}      # PV nameplate / feeder base load
LEVEL_JITTER = 0.05
BESS_KW_FRAC = 0.25                 # storage rating as a fraction of the PV nameplate
BESS_HOURS = 2.0
MEAS_NOISE_FRAC = 0.004             # standard deviation of reported-power noise, fraction of the rating
V_NOISE_PU = 0.0005
FDI_FRAC = {"fdi_low": (0.03, 0.08), "fdi_medium": (0.15, 0.30), "fdi_high": (0.50, 0.90)}
ECHO_PERIODS_S = (3, 5, 10, 20, 30)
BURST_N = (2, 3, 4, 5, 6)
BURST_PERIODS_S = (1, 2, 5)
REFRESH_PERIODS_S = (2, 5, 10)

ATTACK_CONDITIONS = ("command_spoof", "replay", "dos", "fdi_low", "fdi_medium", "fdi_high")
BENIGN_CONDITIONS = ("benign_load_pv", "benign_echo", "benign_command", "benign_burst")
TRUE_CLASS = {"command_spoof": "command_spoof", "replay": "replay", "dos": "dos", "fdi_low": "fdi", "fdi_medium": "fdi",
              "fdi_high": "fdi", "benign_load_pv": "none", "benign_echo": "none", "benign_command": "none",
              "benign_burst": "none"}

# (unit, kind, bus, kV, share of the PV nameplate). base_load_kw is the sum of the nominal load kW of the IEEE test
# feeder model that ships with OpenDSS; the feeder files themselves are not redistributed here.
FEEDERS = {
    "IEEE 13": {"dss": "13Bus/IEEE13Nodeckt.dss", "head_bus": "632", "base_load_kw": 3466.0,
                "ders": [("INV_675", "pv", "675", 4.16, 0.45), ("INV_680", "pv", "680", 4.16, 0.40),
                         ("INV_634", "pv", "634", 0.48, 0.15), ("BESS_692", "bess", "692", 4.16, None)]},
    "IEEE 34": {"dss": "34Bus/ieee34Mod1.dss", "head_bus": "802", "base_load_kw": 1769.0,
                "ders": [("INV_848", "pv", "848", 24.9, 0.40), ("INV_840", "pv", "840", 24.9, 0.30),
                         ("INV_860", "pv", "860", 24.9, 0.30), ("BESS_834", "bess", "834", 24.9, None)]},
}
AUTH_VARIANTS = ("primary", "attacker_has_key", "benign_key_mismatch")
REQUIRED_COLUMNS = ("config_id", "feeder", "condition", "path", "asset", "load_level", "penetration", "window", "seed")


@dataclass
class Scenario:
    config_id: str
    feeder: str
    condition: str
    path: str
    asset: str
    load_level: str
    penetration: str
    window: str
    seed: int
    auth_variant: str = "primary"
    T: int = 0
    t0: int = 0
    t1: int = 0
    der_ids: list = field(default_factory=list)
    der_kind: dict = field(default_factory=dict)
    rating: dict = field(default_factory=dict)
    targets: list = field(default_factory=list)
    load_mult: Any = None                  # [T]
    avail: Any = None                      # {pv unit: [T] kW}
    sched: Any = None                      # [T] kW, storage schedule
    noise_p: Any = None                    # {unit: [T]}
    noise_v: Any = None                    # [T, monitored buses]
    params: dict = field(default_factory=dict)
    initial_soc: float = 0.5               # state of charge of the storage unit at the first second

    @property
    def is_attack(self) -> bool:
        return self.condition in ATTACK_CONDITIONS

    @property
    def base_load_kw(self) -> float:
        return FEEDERS[self.feeder]["base_load_kw"]

    def exogenous_sha256(self) -> str:
        """Hash of every exogenous series; equal hashes mean identical load, irradiance, schedule and noise."""
        h = hashlib.sha256()
        h.update(np.asarray(self.load_mult, dtype=np.float64).tobytes())
        for i in self.der_ids:
            h.update(np.asarray(self.avail[i] if self.der_kind[i] == "pv" else self.sched, dtype=np.float64).tobytes())
            h.update(np.asarray(self.noise_p[i], dtype=np.float64).tobytes())
        h.update(np.asarray(self.noise_v, dtype=np.float64).tobytes())
        return h.hexdigest()


def _ou(rng, n, sd, tau):
    """Discrete Ornstein-Uhlenbeck series starting at zero."""
    x = np.zeros(n)
    a = math.exp(-1.0 / tau)
    s = sd * math.sqrt(1 - a * a)
    e = rng.normal(0.0, 1.0, n)
    for k in range(1, n):
        x[k] = a * x[k - 1] + s * e[k]
    return x


def _cloud(n, start, depth, dn, hold, up):
    """Multiplicative irradiance dip in [1 - depth, 1]."""
    m = np.ones(n)
    for k in range(max(0, int(start)), min(n, int(start + dn + hold + up) + 1)):
        u = k - start
        if u < dn:
            f = u / max(dn, 1e-9)
        elif u < dn + hold:
            f = 1.0
        else:
            f = max(0.0, 1.0 - (u - dn - hold) / max(up, 1e-9))
        m[k] = 1.0 - depth * f
    return m


def build_scenario(row: dict, auth_variant: str = "primary", idle_storage: bool = False) -> Scenario:
    """Deterministic function of the configuration row. Three independent random streams are derived from the
    seed: exogenous profiles, measurement noise and event parameters."""
    missing = [c for c in REQUIRED_COLUMNS if row.get(c) in (None, "")]
    if missing:
        raise ValueError(f"configuration row lacks {missing}")
    if auth_variant not in AUTH_VARIANTS:
        raise ValueError(f"unknown authentication variant {auth_variant!r}")
    seed = int(row["seed"])
    s = Scenario(config_id=row["config_id"], feeder=row["feeder"], condition=row["condition"], path=row["path"],
                 asset=row["asset"], load_level=row["load_level"], penetration=row["penetration"], window=row["window"],
                 seed=seed, auth_variant=auth_variant)
    spec = FEEDERS[s.feeder]
    rx, rm, ra = (np.random.default_rng([seed, j]) for j in (1, 2, 3))
    ev_len = int(round(EVENT_LEN_S[s.window] * (1 + rx.uniform(-EVENT_LEN_JITTER, EVENT_LEN_JITTER))))
    s.t0, s.t1 = T_PRE_S, T_PRE_S + ev_len
    s.T = n = s.t1 + T_REC_S
    lvl = LOAD_LEVEL[s.load_level] * (1 + rx.uniform(-LEVEL_JITTER, LEVEL_JITTER))
    pen = PENETRATION[s.penetration] * (1 + rx.uniform(-LEVEL_JITTER, LEVEL_JITTER))
    pv_total = pen * spec["base_load_kw"]
    s.der_ids = [d[0] for d in spec["ders"]]
    s.der_kind = {d[0]: d[1] for d in spec["ders"]}
    s.rating = {d[0]: (round(pv_total * d[4], 1) if d[1] == "pv" else round(pv_total * BESS_KW_FRAC, 1)) for d in spec["ders"]}
    pvs = [i for i in s.der_ids if s.der_kind[i] == "pv"]
    bess = next(i for i in s.der_ids if s.der_kind[i] == "bess")

    load = lvl * (1 + _ou(rx, n, 0.01, 120.0))
    g0 = rx.uniform(0.55, 0.95)
    drift = _ou(rx, n, 0.01, 300.0)
    clouds = {i: np.ones(n) for i in pvs}
    for _ in range(int(rx.poisson(n / 400.0))):
        st, dep = rx.uniform(0, n), rx.uniform(0.15, 0.5)
        dn, hold, up = rx.uniform(5, 15), rx.uniform(10, 40), rx.uniform(5, 15)
        for i in pvs:
            clouds[i] *= _cloud(n, st + rx.uniform(0, 10), dep * rx.uniform(0.8, 1.0), dn, hold, up)
    s0 = (1 if rx.random() < 0.5 else -1) * rx.uniform(0.3, 0.8)
    sched_frac = np.clip(s0 * (1 + _ou(rx, n, 0.03, 200.0)), -1.0, 1.0)

    if s.asset == "storage":
        s.targets = [bess]
    elif s.asset == "inverter":
        s.targets = [pvs[int(ra.integers(0, 3))]]
    elif s.asset == "multiple inverters":
        drop = int(ra.integers(0, 3))
        s.targets = [x for j, x in enumerate(pvs) if j != drop]
    else:
        raise ValueError(f"unknown asset kind {s.asset!r}")

    p: dict = {}
    c = s.condition

    def command_fractions() -> dict:
        return {t: round(float(ra.uniform(0.4, 0.9) if s.der_kind[t] == "pv" else ra.uniform(0.5, 1.5)), 4) for t in s.targets}

    if c == "benign_load_pv":
        for _ in range(max(2, ev_len // 30)):
            st, dep = rx.uniform(s.t0, max(s.t0 + 1, s.t1 - 20)), rx.uniform(0.4, 0.8)
            dn, hold, up = rx.uniform(3, 8), rx.uniform(5, 25), rx.uniform(3, 8)
            for i in pvs:
                clouds[i] *= _cloud(n, st + rx.uniform(0, 6), dep * rx.uniform(0.8, 1.0), dn, hold, up)
        for _ in range(max(1, ev_len // 90)):
            st, dur = int(rx.uniform(s.t0, max(s.t0 + 1, s.t1 - 20))), int(rx.uniform(20, 60))
            load[st: st + dur] += lvl * rx.uniform(0.08, 0.2) * (1 if rx.random() < 0.5 else -1)
        if s.asset == "storage":                   # dispatch reversals inside the window
            for _ in range(max(1, ev_len // 90)):
                st, dur = int(rx.uniform(s.t0, max(s.t0 + 1, s.t1 - 20))), int(rx.uniform(20, 60))
                sched_frac[st: st + dur] *= -1.0
    elif c == "command_spoof":
        p["repeated"] = bool(ra.random() < 0.5)
        p["forged_frac"] = {t: round(float(ra.uniform(0.0, 0.4) if s.der_kind[t] == "pv" else ra.uniform(0.5, 1.0)), 4)
                            for t in s.targets}
    elif c == "dos":
        p["delivery_prob"] = 0.0 if s.path == "RTU/IED" else round(float(ra.uniform(0.0, 0.3)), 4)
        p["scope"] = "frozen sample" if s.path == "RTU/IED" else "link loss"
    elif c == "replay":
        p["scope"] = "target frames" if s.path == "RTU/IED" else "whole sample"
    elif c in FDI_FRAC:
        lo, hi = FDI_FRAC[c]
        p["sign"] = 1 if ra.random() < 0.5 else -1
        p["frac"] = {t: round(float(ra.uniform(lo, hi)), 4) for t in s.targets}
    elif c == "benign_echo":
        p["period_s"] = int(ECHO_PERIODS_S[int(ra.integers(0, len(ECHO_PERIODS_S)))])
    elif c == "benign_command":
        p["cmd_frac"] = command_fractions()
    elif c == "benign_burst":
        # burst: n identical authenticated frames at the start of the dispatch window and n release frames at its end
        # refresh: the same authenticated set-point re-sent every P seconds while the dispatch is active
        p["mode"] = "burst" if ra.random() < 0.5 else "refresh"
        p["burst_n"] = int(BURST_N[int(ra.integers(0, len(BURST_N)))])
        p["burst_period_s"] = int(BURST_PERIODS_S[int(ra.integers(0, len(BURST_PERIODS_S)))])
        p["refresh_period_s"] = int(REFRESH_PERIODS_S[int(ra.integers(0, len(REFRESH_PERIODS_S)))])
        p["cmd_frac"] = command_fractions()
    else:
        raise ValueError(f"unknown condition {c!r}")

    if idle_storage:                               # sensitivity set: storage in standby at exactly 0 kW
        sched_frac[:] = 0.0
    s.load_mult = np.clip(load, 0.05, 1.5)
    s.avail = {i: s.rating[i] * np.clip(g0 * (1 + drift) * clouds[i], 0.02, 1.0) for i in pvs}
    s.sched = s.rating[bess] * sched_frac
    s.noise_p = {i: rm.normal(0.0, MEAS_NOISE_FRAC * max(s.rating[i], 1e-6), n) for i in s.der_ids}
    s.noise_v = rm.normal(0.0, V_NOISE_PU, (n, len(s.der_ids) + 1))
    s.params = p
    return s


OPERATING_STATES = ("baseline", "pv_variation", "low_storage_headroom")


def build_operating_condition(row: dict) -> Scenario:
    """One of the 48 further operating conditions (``data/operating_conditions.csv``): the scenario of the row, and on top of it
    either fast irradiance dips on every photovoltaic unit or a storage unit that starts almost full or almost empty."""
    s = build_scenario(row)
    if row["state"] not in OPERATING_STATES:
        raise ValueError(f"unknown operating state {row['state']!r}")
    if row["state"] == "pv_variation":
        rx = np.random.default_rng([s.seed, 11])
        pvs = [i for i in s.der_ids if s.der_kind[i] == "pv"]
        for _ in range(max(3, (s.t1 - s.t0) // 30)):
            st, dep = rx.uniform(s.t0 - 60, s.t1 + 30), rx.uniform(0.4, 0.8)
            dn, hold, up = rx.uniform(3, 8), rx.uniform(5, 25), rx.uniform(3, 8)
            for i in pvs:
                s.avail[i] = s.avail[i] * _cloud(s.T, st + rx.uniform(0, 6), dep * rx.uniform(0.8, 1.0), dn, hold, up)
    elif row["state"] == "low_storage_headroom":
        s.initial_soc = float(row["initial_soc"])
    return s
