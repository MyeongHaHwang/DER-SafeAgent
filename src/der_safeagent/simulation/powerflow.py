"""Optional three-phase power flow on the IEEE 13- and 34-bus test feeders (quasi-static, 1 s steps).

Needs ``pip install der-safeagent[powerflow]`` and a local copy of the IEEE test feeder files that ship with
OpenDSS. The files are third-party material and are not part of this repository. The power flow supplies bus
voltages and transformer loading for monitoring; it does not feed back into the devices, so the curtailment
results are the same with and without it.
"""
from __future__ import annotations

import math
import os
from pathlib import Path

import numpy as np

from .scenario import FEEDERS

VOLT_BAND = (0.95, 1.05)            # service-voltage band, per unit


class FeederPowerFlow:
    """One OpenDSS circuit; use one object per process."""

    def __init__(self, feeder: str, feeder_dir: str | os.PathLike):
        try:
            import opendssdirect as dss
        except ImportError as exc:
            raise ImportError("the power flow needs the optional package opendssdirect.py: python -m pip install '.[powerflow]'") from exc
        spec = FEEDERS[feeder]
        path = Path(feeder_dir).expanduser().resolve() / spec["dss"]
        if not path.is_file():
            raise FileNotFoundError(f"feeder file not found: {path} (expected the OpenDSS IEEETestCases folder)")
        self.dss = dss
        cwd = os.getcwd()
        dss.Basic.ClearAll()
        try:
            dss.Text.Command(f'Compile "{path}"')
        finally:
            os.chdir(cwd)
        dss.Text.Command("Set maxcontroliter=100")
        dss.Text.Command("Set maxiterations=50")
        self.base_load_kw = self._sum_loads()
        if abs(self.base_load_kw - spec["base_load_kw"]) > 1e-6:
            raise ValueError(f"{feeder}: the feeder file has {self.base_load_kw} kW of load, expected {spec['base_load_kw']} kW")
        for unit, _kind, bus, kv, _share in spec["ders"]:
            dss.Text.Command(f"New Generator.{unit} bus1={bus} phases=3 kV={kv} kW=0.001 pf=1 model=1 Vminpu=0.80 Vmaxpu=1.20")
        nodes = self.nodes = list(dss.Circuit.AllNodeNames())
        self._mon = [[k for k, nn in enumerate(nodes) if nn.split(".")[0].lower() == b.lower()]
                     for b in [d[2] for d in spec["ders"]] + [spec["head_bus"]]]
        self._xfmr = []
        i = dss.Transformers.First()
        while i > 0:
            self._xfmr.append((dss.Transformers.Name(), float(dss.Transformers.kVA())))
            i = dss.Transformers.Next()

    def _sum_loads(self) -> float:
        total = 0.0
        i = self.dss.Loads.First()
        while i > 0:
            total += float(self.dss.Loads.kW())
            i = self.dss.Loads.Next()
        return total

    def _set(self, load_mult: float, der_kw: dict) -> None:
        self.dss.Text.Command(f"Set loadmult={load_mult:.6f}")
        for unit, kw in der_kw.items():
            self.dss.Text.Command(f"Edit Generator.{unit} kW={kw:.4f}")

    def initialise(self, load_mult: float, der_kw: dict) -> bool:
        """Settle regulators at the initial operating point, then switch to time-stepped control."""
        d = self.dss
        self._set(load_mult, der_kw)
        d.Text.Command("Set mode=snap controlmode=static")
        d.Solution.Solve()
        converged = bool(d.Solution.Converged())
        d.Text.Command("Set mode=daily stepsize=1s number=1 controlmode=time")
        d.Text.Command("Set time=(12,0)")
        return converged

    def step(self, load_mult: float, der_kw: dict) -> dict:
        d = self.dss
        self._set(load_mult, der_kw)
        d.Solution.Solve()
        v = np.asarray(d.Circuit.AllBusMagPu(), dtype=float)
        live = v[v > 0.1]                              # nodes without a source are left out
        loading = 0.0
        for name, kva in self._xfmr:
            d.Circuit.SetActiveElement(f"Transformer.{name}")
            pw = d.CktElement.Powers()
            half = len(pw) // 2
            if kva > 0:
                loading = max(loading, math.hypot(sum(pw[0:half:2]), sum(pw[1:half:2])) / kva)
        return {"converged": bool(d.Solution.Converged()), "vmin": float(live.min()), "vmax": float(live.max()),
                "v_viol_frac": float(((live < VOLT_BAND[0]) | (live > VOLT_BAND[1])).mean()), "v_nodes": v,
                "v_mon": [float(np.mean(v[idx])) for idx in self._mon], "xfmr_loading_max": loading}
