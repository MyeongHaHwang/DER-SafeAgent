"""Site model of the two mock feeders of the record-reading task: assets, groups, teams and identifiers.

Everything here is known to every arm. It holds no answer of any case. The feeders, identifiers and teams are synthetic.
"""
from __future__ import annotations

SITE = {
    "IEEE13": {
        "assets": {"INV_675": "pv", "INV_680": "pv", "INV_634": "pv", "BESS_692": "bess"},
        "groups": {"GW-13A": ["INV_675", "INV_680"], "GW-13B": ["INV_634", "BESS_692"],
                   "RTU-1301": ["INV_675"], "RTU-1302": ["INV_680", "INV_634"], "RTU-1303": ["BESS_692"],
                   "LNK-13F1": ["INV_675", "INV_680", "INV_634"], "LNK-13R1": ["BESS_692"],
                   "HCH-131": ["INV_675", "INV_634"], "HCH-132": ["INV_680", "BESS_692"]},
        "contracts": {"CT-13U": ["INV_675", "BESS_692"], "CT-13A": ["INV_680", "INV_634"]},
        "meters": {"INV_675": ["MTR-675A", "MTR-675C"], "INV_680": ["MTR-680A", "MTR-680C"], "INV_634": ["MTR-634A", "MTR-634C"],
                   "BESS_692": ["MTR-692A", "MTR-692C"]},
    },
    "IEEE34": {
        "assets": {"INV_848": "pv", "INV_840": "pv", "INV_860": "pv", "BESS_834": "bess"},
        "groups": {"GW-34A": ["INV_848", "BESS_834"], "GW-34B": ["INV_840", "INV_860"],
                   "RTU-3401": ["INV_848", "INV_840"], "RTU-3402": ["INV_860"], "RTU-3403": ["BESS_834"],
                   "LNK-34F1": ["INV_848", "INV_840"], "LNK-34R1": ["INV_860", "BESS_834"],
                   "HCH-341": ["INV_848", "INV_860"], "HCH-342": ["INV_840", "BESS_834"]},
        "contracts": {"CT-34U": ["INV_848", "INV_840"], "CT-34A": ["INV_860", "BESS_834"]},
        "meters": {"INV_848": ["MTR-848A", "MTR-848C"], "INV_840": ["MTR-840A", "MTR-840C"], "INV_860": ["MTR-860A", "MTR-860C"],
                   "BESS_834": ["MTR-834A", "MTR-834C"]},
    },
}
STATIONS = ("OPS-1", "OPS-2", "ENG-1", "ENG-2", "FTS-1")
TEAMS = {"SEC-OPS": "security operations", "COMM-NET": "communications network", "SCADA-DATA": "SCADA data and historian",
         "MTR-PROT": "metering and protection", "FIELD-OPS": "field operations", "DER-PLAN": "DER planning desk",
         "AGG-DESK": "aggregator liaison desk", "SHIFT-SUP": "shift supervisor", "CIVIL-FM": "civil and facilities",
         "VEG-MGT": "vegetation management"}
# team that receives a hand-over, by evidence type (public routing table)
ROUTE = {"command": "SEC-OPS", "duplicate": "SCADA-DATA", "stale": "COMM-NET", "residual": "MTR-PROT"}
TEAM_SCOPE = {"SEC-OPS": ("command",), "SCADA-DATA": ("duplicate",), "COMM-NET": ("stale",), "MTR-PROT": ("residual",),
              "FIELD-OPS": (), "DER-PLAN": (), "AGG-DESK": (), "SHIFT-SUP": (), "CIVIL-FM": (), "VEG-MGT": ()}
# kind of work that can account for each evidence type
EXPLAINS = {"command": "cred", "duplicate": "backfill", "stale": "comm", "residual": "calib"}
KIND_TEAM = {"cred": "SEC-OPS", "backfill": "SCADA-DATA", "comm": "COMM-NET", "calib": "MTR-PROT", "veg": "VEG-MGT", "civil": "CIVIL-FM",
             "relay": "MTR-PROT", "switch": "FIELD-OPS", "audit": "FIELD-OPS", "derate": "DER-PLAN", "reserve": "DER-PLAN",
             "restore": "DER-PLAN", "info": "FIELD-OPS"}
Q_MIN_KW = 5.0            # smallest plan quantity that is worth a re-approval request (public planning rule)


def minute_of(hhmm_text: str) -> int:
    t = hhmm_text.replace(":", "")
    return int(t[:-2]) * 60 + int(t[-2:])


def members(feeder: str, ref: str) -> list[str]:
    """Assets covered by an identifier: the asset itself, a group (gateway / RTU / link / channel) or a contract."""
    s = SITE[feeder]
    if ref in s["assets"]:
        return [ref]
    if ref in s["groups"]:
        return list(s["groups"][ref])
    if ref in s["contracts"]:
        return list(s["contracts"][ref])
    return []
