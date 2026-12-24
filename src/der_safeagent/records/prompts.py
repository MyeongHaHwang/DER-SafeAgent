"""Prompt of the language model that reads one work record.

The prompt is built from fixed text, the category definitions and eight worked examples that use known wording. No case
answer, class or seed enters it. The model returns stated facts; it is told not to judge or decide anything.
"""
from __future__ import annotations

import json

from . import extract as X
from . import site as S

READER_SYSTEM = """You read ONE entry of a distribution-utility work log (a work record or an availability notice) and return the facts it states as a single JSON object. You do not judge or decide anything.

Give only the fields that the entry states; leave out every other field. Fields:
- "kind": the kind of work or notice, one of: {kinds}.
- "status": one of: {statuses}.
- "start", "end": the time window of the work as "HH:MM". Clock times may be written as 14:05 or as 1405. If a start and a duration are given, compute the end. A note that only changes the end gives only "end". Time ranges that belong to something else (side remarks) are not the window.
- "next_day": true only if the window is on the following day.
- "scope": list of the identifiers the entry applies to (units, groups or contracts), as written. "except": identifiers that are explicitly left out of the scope.
- "work_id": the station, data channel, link, remote terminal or meter that the work itself uses or acts on. Do not give an identifier that is only mentioned as unused, locked, unaffected, on standby, a reference or a recipient.
- "team": the team that issued or owns the entry (not a team that is only copied or informed).
- "corrects": the id of the entry that this entry amends.
- "id_fix": {{"new": ..., "old": ...}} when the entry says that an identifier was wrong and gives the right one.
- "qty_role", "qty_value", "qty_unit": for availability notices only. "limit" = the new maximum available power; "reduction" = the amount by which the available power is lowered from rated; "reserve" = an amount set aside for another service. Value and unit as written (kW, MW or %).

Identifiers: entries WR-12345 / AN-12345; units INV_123, BESS_123; groups GW-12A, RTU-1234, LNK-12F1, HCH-123; contracts CT-12A; meters MTR-123A; stations OPS-1, ENG-1, FTS-1; teams {teams}.

Meaning of the kinds:
{kind_defs}
Meaning of the statuses:
{status_defs}

Answer with the JSON object only."""


def reader_messages(known, task: str, form: str, entry: str) -> list[dict]:
    kinds = X.KINDS_A if task == "A" else X.KINDS_B
    sys = READER_SYSTEM.format(kinds=", ".join(kinds), statuses=", ".join(X.STATUSES), teams=", ".join(sorted(S.TEAMS)),
                               kind_defs="\n".join(f"- {k}: {X.DEFINITIONS[k]}" for k in kinds),
                               status_defs="\n".join(f"- {k}: {X.DEFINITIONS[k]}" for k in X.STATUSES))
    msgs = [{"role": "system", "content": sys}]
    ex = [e for e in known.examples if e["task"] == task] + ([e for e in known.examples if e["task"] == "A" and "corrects" in e["answer"]] if task == "B" else [])
    for e in ex:
        shown = e["text"] if form == "T" else json.dumps(e["row"])
        ans = e["answer"] if form == "T" else e["answer_s"]
        msgs.append({"role": "user", "content": "Entry:\n" + shown})
        msgs.append({"role": "assistant", "content": json.dumps(ans)})
    msgs.append({"role": "user", "content": "Entry:\n" + entry})
    return msgs
