"""Hash-chained audit log.

Each record stores the hash of its predecessor and ``SHA256(prev_hash || canonical_json(payload))``.
Recomputing the chain exposes an edited, reordered, inserted or deleted record to anyone who holds a later
record hash. The chain is an integrity check only: it is not a signature, it carries no trusted time, and it
does not protect against a party that rewrites the whole file together with every copy of the head hash.
"""
from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, field
from typing import Any, Iterable

GENESIS = "GENESIS"


def canonical(payload: dict[str, Any]) -> str:
    return json.dumps(payload, sort_keys=True, separators=(",", ":"), default=str)


def link_hash(prev_hash: str, payload: dict[str, Any]) -> str:
    return hashlib.sha256((prev_hash + canonical(payload)).encode()).hexdigest()


@dataclass
class AuditChain:
    """Append-only chain of records."""

    records: list[dict] = field(default_factory=list)

    @property
    def head(self) -> str:
        return self.records[-1]["record_hash"] if self.records else GENESIS

    def append(self, payload: dict[str, Any]) -> dict:
        rec = {"prev_hash": self.head, "payload": payload}
        rec["record_hash"] = link_hash(rec["prev_hash"], payload)
        self.records.append(rec)
        return rec


def verify_chain(records: Iterable[dict]) -> dict:
    """Recompute every link; ``valid`` is true only if the whole chain is intact."""
    recs = list(records)
    expected = GENESIS
    for i, rec in enumerate(recs):
        if rec.get("prev_hash") != expected:
            return {"valid": False, "n_records": len(recs), "broken_at": i,
                    "reason": "prev_hash does not match the previous record (inserted, deleted or reordered record)"}
        if link_hash(rec["prev_hash"], rec["payload"]) != rec.get("record_hash"):
            return {"valid": False, "n_records": len(recs), "broken_at": i,
                    "reason": "record_hash does not match its payload (payload modified after writing)"}
        expected = rec["record_hash"]
    return {"valid": True, "n_records": len(recs), "broken_at": None, "head": expected,
            "reason": "all links recomputed and matched"}
