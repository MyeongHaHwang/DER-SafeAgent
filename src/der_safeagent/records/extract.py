"""Rule reader, and verification and merging of a language model's reading.

A reader turns one work record (free text) into a field row:

    rid, issued_min, kind, status, start, end, day_offset, refs, exclude, scope_missing, sig, team, corrects, id_fix,
    limit_kw, reserve_kw, open_end

``kind`` and ``status`` take the value "?" when the record states something that the reader could not determine; None
means "not stated in this record". The rule reader uses a lexicon of known wordings, then a keyword vote learned from
the same wordings, then a TF-IDF / logistic-regression classifier (level 5). Identifier, clock and quantity notations
and clause frames are conventions that every arm shares; they also verify what a language model returns.
"""
from __future__ import annotations

import json
import re

from . import site as S

KINDS_A = ("cred", "backfill", "comm", "calib", "veg", "civil", "relay", "audit", "switch")
KINDS_B = ("derate", "reserve", "restore", "info")
STATUSES = ("active", "cancelled", "postponed", "draft")
DEFINITIONS = {
    "cred": "work that changes the keys, certificates, tokens or other credentials used to authenticate control commands",
    "backfill": "re-sending, replaying or uploading stored or buffered measurement data into the archive or historian",
    "comm": "work that interrupts or takes out of service a communication link, modem, router, switch or polling of a remote terminal",
    "calib": "work on the measuring chain itself: calibration, re-scaling, replacement or test of a meter, sensor, transducer or instrument transformer",
    "veg": "vegetation work such as trimming, mowing or tree clearance",
    "civil": "civil or facility work such as fences, roads, painting, drainage, lighting or roofs",
    "relay": "tests or inspections of protection and switchgear equipment",
    "audit": "read-only inspection, inventory, review or survey that changes nothing on site and moves no data",
    "switch": "planned switching or maintenance of primary equipment such as capacitor banks, regulators or fuses",
    "derate": "the available power of the unit is limited to a stated value, or reduced by a stated amount",
    "reserve": "a stated amount of power is set aside for another service or contract",
    "restore": "a previous limitation is lifted and the unit is back at full capability",
    "info": "an information-only notice without any effect on the available power",
    "active": "the work is approved, authorised, released, in progress or going ahead",
    "cancelled": "the work is cancelled, withdrawn, abandoned or will not take place",
    "postponed": "the work is postponed, deferred or moved to a later, possibly unknown, date",
    "draft": "the work is only a draft, a proposal or still waiting for approval",
}
RE = {
    "rec": r"(?:WR|AN)-\d{5}",
    "asset": r"(?:INV|BESS)_\d{3}",
    "group": r"(?:GW-\d{2}[A-Z]|RTU-\d{4}|LNK-\d{2}[A-Z]\d|HCH-\d{3}|CT-\d{2}[A-Z])",
    "meter": r"MTR-\d{3}[A-Z]",
    "station": r"(?:OPS|ENG|FTS)-\d",
    "team": "(?:" + "|".join(sorted(S.TEAMS, key=len, reverse=True)) + ")",
}
ID_ANY = re.compile("|".join(f"(?P<{k}>{v})" for k, v in RE.items()))
HDR = re.compile(r"^\[?((?:WR|AN)-\d{5}) (\d{4}-\d{2}-\d{2}) (\d{2}):(\d{2})\]?")
T_COLON = r"\d{2}:\d{2}"
QTY = re.compile(r"(\d+(?:\.\d+)?) ?(kW|MW)")
PCT = re.compile(r"(\d+) ?% (?:of )?rated")
SIG_CLASS = {"station": ("station",), "channel": ("group",), "element": ("group",), "meter": ("meter",)}
SCOPE_PREFIX = ("scope: ", "applies to ", "affected equipment: ", "the work concerns ", "equipment involved: ", "carried out on ",
                "unit: ", "resource: ", "concerns ")
KIND_PREFIX = ("job: ", "subject: ", "work planned: ", "this note covers ")
STATUS_PREFIX = ("status: ", "current state: ")


def empty_row(rid=None, issued_min=None) -> dict:
    return {"rid": rid, "issued_min": issued_min, "kind": None, "status": None, "start": None, "end": None, "day_offset": 0, "refs": None,
            "exclude": [], "scope_missing": False, "sig": None, "team": None, "corrects": None, "id_fix": None, "limit_kw": None,
            "reserve_kw": None, "open_end": False}


def ids_in(text: str) -> list[tuple[str, str, int]]:
    return [(m.lastgroup, m.group(0), m.start()) for m in ID_ANY.finditer(text)]


def norm(clause: str) -> str:
    """Wording of a clause with every identifier, clock time and quantity replaced by a typed placeholder."""
    t = clause.strip().rstrip(".").strip()
    t = QTY.sub("<Q>", t)
    t = re.sub(r"\d+ ?% ?(?:of )?rated", "<Q>", t)
    t = ID_ANY.sub(lambda m: {"rec": "<R>", "asset": "<A>", "group": "<G>", "meter": "<M>", "station": "<S>", "team": "<T>"}[m.lastgroup], t)
    t = re.sub(r"\b\d{2}:\d{2}\b|\b\d{4}\b", "<C>", t)
    return re.sub(r"\s+", " ", t).lower()


def split_clauses(body: str, abbreviated: bool) -> list[str]:
    if abbreviated:
        return [c.strip() for c in re.split(r"\s\|\s|\s//\s|;\s", body) if c.strip()]
    out = []
    for c in re.split(r"(?<=\.)\s+", body):
        m = re.match(r"^(Re (?:WR|AN)-\d{5}:)\s+(.*)$", c)
        out += [m.group(1), m.group(2)] if m else [c]
    return [c.strip() for c in out if c.strip()]


class Known:
    """What is known before any record is read: lexicon of known wordings, shared conventions, classifier training rows."""

    def __init__(self, d: dict):
        self.lex: dict[str, dict[str, str]] = d["lexicon"]            # role -> {normalised wording: label}
        self.frames = d["frames"]
        self.filler = {norm(x) for x in d["frames"]["FILLER"]} | {norm(x) for x in d["frames"]["CAUSE"]}
        self.extra_norm = {norm(x.format(s="00:00", e="00:00")) for x in d["frames"]["EXTRA_RANGE"]}
        self.derate_unknown = {norm(x) for x in d["frames"]["DERATE_UNKNOWN"]} | {"derate, lim tba"}
        self.scope_missing = {norm(x) for x in d["frames"]["SCOPE_MISSING"]} | {"scope tbc"}
        self.train_rows = d["train_rows"]                               # [{text: normalised clause, role, label}]
        self.examples = d["examples"]
        self._votes = None
        self._clf = None

    # ---- level 3: keyword votes
    def votes(self) -> dict:
        if self._votes is None:
            stop = set("a an the of for to on in at and or with by from is are be as no not this that it its".split())
            tab: dict = {}
            for r in self.train_rows:
                if r["role"] not in ("kind", "status", "qty"):
                    continue
                for w in set(re.findall(r"[a-z][a-z/&-]+", r["text"])) - stop:
                    tab.setdefault(w, {}).setdefault(f"{r['role']}:{r['label']}", 0)
                    tab[w][f"{r['role']}:{r['label']}"] += 1
            self._votes = {w: next(iter(c)) for w, c in tab.items() if len(c) == 1}     # words seen with one meaning only
        return self._votes

    def vote(self, text: str, roles: tuple) -> str | None:
        tally: dict = {}
        for w in set(re.findall(r"[a-z][a-z/&-]+", text)):
            lab = self.votes().get(w)
            if lab and lab.split(":")[0] in roles:
                tally[lab] = tally.get(lab, 0) + 1
        if not tally:
            return None
        best = sorted(tally.items(), key=lambda kv: (-kv[1], kv[0]))
        if len(best) > 1 and best[0][1] == best[1][1]:
            return None
        return best[0][0]

    # ---- level 4: light classifier
    def clf(self):
        if self._clf is None:
            from sklearn.feature_extraction.text import TfidfVectorizer
            from sklearn.linear_model import LogisticRegression
            from sklearn.pipeline import make_pipeline, make_union
            x = [r["text"] for r in self.train_rows]
            y = [f"{r['role']}:{r['label']}" for r in self.train_rows]
            vec = make_union(TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 5), sublinear_tf=True),
                             TfidfVectorizer(analyzer="word", token_pattern=r"[A-Za-z<>/&-]+", ngram_range=(1, 2), sublinear_tf=True))
            self._clf = make_pipeline(vec, LogisticRegression(C=20.0, max_iter=2000, random_state=0)).fit(x, y)
        return self._clf

    def classify(self, text: str, roles: tuple) -> tuple[str | None, float]:
        c = self.clf()
        p = c.predict_proba([text])[0]
        cand = [(pp, lab) for pp, lab in zip(p, c.classes_) if lab.split(":")[0] in roles]
        if not cand:
            return None, 0.0
        tot = sum(pp for pp, _ in cand)
        pp, lab = max(cand)
        return lab, float(pp / tot) if tot > 0 else 0.0


def _clock(tok: str) -> int:
    return S.minute_of(tok)


def _qty_kw(text: str) -> list[float]:
    return [float(v) * (1000.0 if u == "MW" else 1.0) for v, u in QTY.findall(text)]


def read_rule(text: str, ctx: dict, known: Known, level: int = 4, tau: float = 0.0) -> tuple[dict, dict]:
    """Non-LLM reader. ctx: {'feeder', 'sig_kind' (task A) | None, 'rated_kw' (task B) | None}. Returns (field row, notes);
    notes['unresolved'] lists the fields whose wording was not in the known lexicon (resolved by a guess or left '?')."""
    m = HDR.match(text)
    row = empty_row(m.group(1), int(m.group(3)) * 60 + int(m.group(4)))
    abbreviated = not text.startswith("[")
    body = re.sub(r"^(\s\|\s|\s//\s|;\s|\s)", "", text[m.end():]).strip()
    groups = S.SITE[ctx["feeder"]]["groups"] | S.SITE[ctx["feeder"]]["contracts"]
    sig_classes = SIG_CLASS.get(ctx.get("sig_kind") or "", ())
    notes = {"unresolved": [], "guessed": {}, "clauses": 0}
    pending: list[tuple[str, str]] = []                 # (normalised clause, raw) with wording not yet understood
    team_clauses, sig_clauses = [], []
    for raw in split_clauses(body, abbreviated):
        notes["clauses"] += 1
        n = norm(raw)
        ids = ids_in(raw)
        kinds = [k for k, _v, _p in ids]
        low = raw.lower()
        bare = ID_ANY.sub("#", raw)
        times = re.findall(T_COLON, bare) if not abbreviated else re.findall(r"(?<![\d.])\d{4}(?![\d.kM])", bare)
        if n in known.filler or n in known.extra_norm:
            continue
        if n in known.scope_missing:
            row["scope_missing"] = True
            continue
        if n in known.derate_unknown:
            row["kind"] = "derate"
            continue
        if "rec" in kinds:                                # link to the record that is corrected
            row["corrects"] = next(v for k, v, _p in ids if k == "rec")
            if n not in known.lex["corrects"]:
                notes["unresolved"].append("corrects")
            continue
        same = [k for k in set(kinds) if kinds.count(k) == 2 and k != "team"]
        is_scope = low.startswith(SCOPE_PREFIX) if not abbreviated else bool(re.match(rf"^(?:{RE['asset']}$|{RE['group']} grp\b)", raw))
        if same and not is_scope:                          # correction of an identifier: which one is new?
            a, b = [v for k, v, _p in ids if k == same[0]]
            n2 = re.sub(r"<[agms]>", "<I>", n)
            lab = known.lex["id_fix"].get(n2)
            if lab is None:
                notes["unresolved"].append("id_fix")
                lab, _p = (known.classify(n2, ("id_fix",)) if level >= 4 else (None, 0.0))
                lab = lab.split(":")[1] if lab else "new_first"
                notes["guessed"]["id_fix"] = lab
            row["id_fix"] = [a, b] if lab == "new_first" else [b, a]
            continue
        if is_scope:
            refs = [v for k, v, _p in ids if k in ("asset", "group")]
            if refs:
                first = refs[0]
                row["refs"] = [first]
                row["exclude"] = [v for v in refs[1:] if first in groups and v in groups[first]]
                extra = [v for v in refs[1:] if v not in row["exclude"]]
                row["refs"] += extra
            continue
        if len(times) >= 2 or re.search(r"-TBA|for \d+ min|end time to be advised|end not yet known", raw):
            t0 = _clock(times[0]) if times else None
            dur = re.search(r"for (\d+) min", raw)
            row["start"] = t0
            if dur:
                row["end"] = t0 + int(dur.group(1))
            elif len(times) >= 2:
                row["end"] = _clock(times[1])
            else:
                row["open_end"] = True
            if raw.startswith("+1d") or re.search(r" on \d{4}-\d{2}-\d{2}", raw):
                row["day_offset"] = 1
            continue
        if len(times) == 1:                                # a single clock time: the end of the window is changed
            row["end"] = _clock(times[0])
            if n not in known.lex["end"]:
                notes["unresolved"].append("end_change")
            continue
        if "team" in kinds:
            team_clauses.append((n, next(v for k, v, _p in ids if k == "team")))
            continue
        if any(k in sig_classes for k in kinds) or (kinds and kinds[0] in ("station", "meter", "group")):
            sig_clauses.append((n, ids[0][1]))
            continue
        if QTY.search(raw) or PCT.search(raw):             # availability quantity: limit, reduction or reservation
            n2 = n.replace(" (was <q>)", "")
            for pre in KIND_PREFIX:
                if n2.startswith(pre):
                    n2 = n2[len(pre):]
            lab = known.lex["qty"].get(n2)
            if lab is None:
                notes["unresolved"].append("qty")
                if level in (3, 5):
                    v = known.vote(n2, ("qty",))
                    lab = v.split(":")[1] if v else None
                if lab is None and level >= 4:
                    lab, p = known.classify(n2, ("qty",))
                    lab = lab.split(":")[1] if lab and p >= tau else None
                notes["guessed"]["qty"] = lab
            notes["qty_stated"] = {"values_kw": _qty_kw(raw), "pct": (float(PCT.search(raw).group(1)) if PCT.search(raw) else None)}
            pct = PCT.search(raw)
            q = _qty_kw(raw)
            if lab is None:
                row["kind"] = "?"
            elif lab == "reserve":
                row["kind"], row["reserve_kw"] = "reserve", q[0]
            elif lab == "delta":
                row["kind"] = "derate"
                row["limit_kw"] = None if ctx.get("rated_kw") is None else ctx["rated_kw"] - q[0]
            else:
                row["kind"] = "derate"
                row["limit_kw"] = (ctx["rated_kw"] * float(pct.group(1)) / 100.0) if (pct and not q) else q[0]
            continue
        pending.append((n, raw))
    # ---- team / copy
    if len(team_clauses) == 1:
        row["team"] = team_clauses[0][1]
    elif team_clauses:
        lab = [("team" if n in known.lex["team"] else "cc" if n in known.lex["cc"] else None) for n, _v in team_clauses]
        if "team" in lab:
            row["team"] = team_clauses[lab.index("team")][1]
        elif lab.count("cc") == len(lab) - 1:
            row["team"] = team_clauses[lab.index(None)][1]
        else:
            notes["unresolved"].append("team")
            if level >= 4:
                sc = [known.classify(n, ("team", "cc")) for n, _v in team_clauses]
                pt = [p if l == "team:team" else 1.0 - p for l, p in sc]
                row["team"] = team_clauses[pt.index(max(pt))][1]
            else:
                row["team"] = team_clauses[0][1]
    # ---- identifier of the work itself vs another identifier
    if len(sig_clauses) == 1:
        row["sig"] = sig_clauses[0][1]
        if sig_clauses[0][0] in known.lex["sig_other"]:
            row["sig"] = None
    elif sig_clauses:
        lab = [("sig" if n in known.lex["sig"] else "other" if n in known.lex["sig_other"] else None) for n, _v in sig_clauses]
        if "sig" in lab:
            row["sig"] = sig_clauses[lab.index("sig")][1]
        elif lab.count("other") == len(lab) - 1:
            row["sig"] = sig_clauses[lab.index(None)][1]
        else:
            notes["unresolved"].append("sig")
            if level >= 4:
                sc = [known.classify(n, ("sig", "sig_other")) for n, _v in sig_clauses]
                ps = [p if l == "sig:sig" else 1.0 - p for l, p in sc]
                row["sig"] = sig_clauses[ps.index(max(ps))][1]
            else:
                row["sig"] = sig_clauses[0][1]
    # ---- kind and status wordings
    for n, raw in pending:
        slot = None
        for pre in KIND_PREFIX:
            if n.startswith(pre):
                slot, n = "kind", n[len(pre):]
        for pre in STATUS_PREFIX:
            if n.startswith(pre):
                slot, n = "status", n[len(pre):]
        lab = None
        if slot in (None, "kind") and n in known.lex["kind"]:
            lab = "kind:" + known.lex["kind"][n]
        elif slot in (None, "status") and n in known.lex["status"]:
            lab = "status:" + known.lex["status"][n]
        if lab is None:
            roles = (slot,) if slot else ("kind", "status")
            if level in (3, 5):
                lab = known.vote(n, roles)
            if lab is None and level >= 4:
                lab, p = known.classify(n, roles)
                if p < tau:
                    lab = None
            role = slot or (lab.split(":")[0] if lab else ("kind" if row["kind"] is None and row["corrects"] is None else "status"))
            notes["unresolved"].append(role)
            notes["guessed"][role] = lab.split(":")[1] if lab else "?"
            lab = lab or f"{role}:?"
        role, val = lab.split(":")
        if role == "kind" and (row["kind"] is None or row["kind"] == "?"):
            row["kind"] = val
        elif role == "status" and (row["status"] is None or row["status"] == "?"):
            row["status"] = val
        elif role == "kind":
            row["status"] = row["status"] or "?"
        else:
            row["kind"] = row["kind"] or "?"
    return row, notes


# --------------------------------------------------------------------------- language-model output -> field row
LLM_KEYS = ("kind", "status", "start", "end", "next_day", "scope", "except", "work_id", "team", "corrects", "id_fix", "qty_role", "qty_value",
            "qty_unit")


def _hhmm(v) -> int | None:
    if not isinstance(v, str):
        return None
    m = re.fullmatch(r"(\d{1,2}):?(\d{2})", v.strip())
    if not m or int(m.group(1)) > 23 or int(m.group(2)) > 59:
        return None
    return int(m.group(1)) * 60 + int(m.group(2))


def stated_times(text: str) -> set[int]:
    """Clock times that the record states (colon or 4-digit notation; a start plus a stated duration counts)."""
    bare = ID_ANY.sub("#", HDR.sub("", text))
    bare = re.sub(r"\d{4}-\d{2}-\d{2}", "#", bare)
    out = {S.minute_of(x) for x in re.findall(T_COLON, bare)}
    out |= {S.minute_of(x) for x in re.findall(r"(?<![\d.:])\d{4}(?![\d.kM:])", bare) if int(x[:2]) < 24 and int(x[2:]) < 60}
    for m in re.finditer(rf"({T_COLON}) for (\d+) min", bare):
        out.add(S.minute_of(m.group(1)) + int(m.group(2)))
    return out


def verify_llm_row(obj, text: str, ctx: dict, rule_row: dict) -> tuple[dict | None, dict]:
    """Typed validation of a model's JSON for one record and grounding in the record: an identifier or a clock time
    that the record does not state is dropped (the field falls back to the format parser). Quantities are normalised
    by the common calculator from the stated role, value and unit. Returns (field row | None if unusable, notes)."""
    notes = {"dropped": [], "typed_ok": isinstance(obj, dict)}
    if not isinstance(obj, dict):
        return None, notes
    row = empty_row(rule_row["rid"], rule_row["issued_min"])
    present = {v for _k, v, _p in ids_in(text)}
    times = stated_times(text)
    nothing = (None, "", "null", "none", "None")
    k = obj.get("kind")
    row["kind"] = k if k in KINDS_A + KINDS_B else (None if k in nothing else "?")
    st = obj.get("status")
    row["status"] = st if st in STATUSES else (None if st in nothing else "?")
    for f in ("start", "end"):
        v = _hhmm(obj.get(f))
        if v is not None and v in times:
            row[f] = v
        elif obj.get(f) not in nothing:
            notes["dropped"].append(f)
            row[f] = rule_row.get(f)
    row["day_offset"] = 1 if obj.get("next_day") is True else 0
    sc = obj.get("scope")
    sc = [sc] if isinstance(sc, str) else sc
    if isinstance(sc, list):
        good = [x for x in sc if isinstance(x, str) and x in present]
        if len(good) != len(sc):
            notes["dropped"].append("scope")
        row["refs"] = good or None
    elif sc is not None:
        notes["dropped"].append("scope")
    ex = obj.get("except") or []
    ex = [ex] if isinstance(ex, str) else ex
    if isinstance(ex, list):
        row["exclude"] = [x for x in ex if isinstance(x, str) and x in present]
        if len(row["exclude"]) != len(ex):
            notes["dropped"].append("except")
    if row["refs"] is not None:
        row["refs"] = [x for x in row["refs"] if x not in row["exclude"]] or None
    for f, key in (("sig", "work_id"), ("team", "team"), ("corrects", "corrects")):
        v = obj.get(key)
        if isinstance(v, str) and v in present and v != rule_row["rid"]:
            row[f] = v
        elif v not in nothing:
            notes["dropped"].append(key)
    fx = obj.get("id_fix")
    if isinstance(fx, dict) and isinstance(fx.get("new"), str) and isinstance(fx.get("old"), str) and {fx["new"], fx["old"]} <= present \
            and fx["new"] != fx["old"]:
        row["id_fix"] = [fx["new"], fx["old"]]
    elif fx not in (None, "", "null", "none", {}):
        notes["dropped"].append("id_fix")
    role, val, unit = obj.get("qty_role"), obj.get("qty_value"), obj.get("qty_unit")
    if role in ("limit", "reduction", "reserve") and isinstance(val, (int, float)) and not isinstance(val, bool):
        kw = None
        if unit in ("kW", "MW"):
            kw = float(val) * (1000.0 if unit == "MW" else 1.0)
        elif unit == "%" and ctx.get("rated_kw") is not None:
            kw = ctx["rated_kw"] * float(val) / 100.0
        if kw is None or not (0 <= kw <= 1e5):
            notes["dropped"].append("qty")
        elif role == "reserve":
            row["reserve_kw"] = kw
        elif role == "limit":
            row["limit_kw"] = kw
        elif ctx.get("rated_kw") is not None:
            row["limit_kw"] = ctx["rated_kw"] - kw
    elif role not in nothing or val not in nothing:
        notes["dropped"].append("qty")
    row["scope_missing"] = bool(rule_row.get("scope_missing")) and row["refs"] is None
    row["open_end"] = row["start"] is not None and row["end"] is None and row["corrects"] is None
    return row, notes


def merge(rule_row: dict, rule_notes: dict, llm_row: dict | None, mode: str) -> dict:
    """Field row of an arm with a language model.
    mode 'llm'     the model's (verified) reading of every field
         'hybrid'  the format parser and the exact known lexicon first; the model only for wording that was not known
         'hybrid_keep'  as 'hybrid', but a field for which the model states nothing keeps the guess of the rule reader"""
    if llm_row is None:
        return dict(rule_row)
    if mode == "llm":
        return dict(llm_row)
    out = dict(rule_row)
    un = set(rule_notes.get("unresolved", ()))
    keep = mode == "hybrid_keep"                 # the rule guess stays when the model states no value for the field
    if ("kind" in un or out["kind"] == "?") and not (keep and llm_row["kind"] in (None, "?")):
        out["kind"] = llm_row["kind"]
    if ("status" in un or out["status"] == "?") and not (keep and llm_row["status"] in (None, "?")):
        out["status"] = llm_row["status"]
    if "sig" in un and not (keep and llm_row["sig"] is None):
        out["sig"] = llm_row["sig"]
    if "team" in un and llm_row["team"] is not None:
        out["team"] = llm_row["team"]
    if "id_fix" in un and llm_row["id_fix"] is not None and rule_row["id_fix"] is not None and set(llm_row["id_fix"]) == set(rule_row["id_fix"]):
        out["id_fix"] = llm_row["id_fix"]
    if "qty" in un and not (keep and llm_row["limit_kw"] is None and llm_row["reserve_kw"] is None):
        out["limit_kw"], out["reserve_kw"] = llm_row["limit_kw"], llm_row["reserve_kw"]
        if llm_row["kind"] in ("derate", "reserve"):
            out["kind"] = llm_row["kind"]
        elif llm_row["reserve_kw"] is not None:
            out["kind"] = "reserve"
        elif llm_row["limit_kw"] is not None:
            out["kind"] = "derate"
    return out


def parse_json(text: str) -> tuple[object, bool]:
    """The outermost {...} of a generated text must be a JSON object."""
    try:
        obj = json.loads(text[text.index("{"): text.rindex("}") + 1])
    except ValueError:
        return None, False
    return (obj, True) if isinstance(obj, dict) else (None, False)
