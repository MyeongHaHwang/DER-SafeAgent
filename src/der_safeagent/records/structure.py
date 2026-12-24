"""Structural analysis of the time window (W) and the equipment scope (S) of one work record.

W is the bundle (start, end, day offset, open end); S is the bundle (included identifiers, excluded identifiers, "not
stated yet"). ``analyse`` reads a record at one of two grammar levels and returns, per bundle,

    EXPLICIT   exactly one reading is supported by a known frame (level N), or by a frame or a cue (level R)
    ABSENT     the record states nothing for the bundle
    UNPARSED   the record carries tokens of the bundle in a wording that the level cannot settle; ``candidates`` lists
               every reading that is consistent with the tokens, their clause and the constraints below

Level N knows the frames of the lexicon only. Level R adds cue-based rules for direction, duration, open end, day,
polarity of an identifier inside a scope clause, and collective nouns. A candidate is built from the tokens of one
clause, in the roles that the clause allows; the answer of a case is never an input.

Constraints (also applied to a proposal of the model)
    W   both clock times are tokens of the same clause; start < end on the same day; the day offset is the stated one
    S   every identifier is a token of the same clause and has a role; an excluded unit is a member of an included
        group; "not stated" is never turned into "everything"
"""
from __future__ import annotations

import re
from datetime import date, timedelta

from . import extract as X
from . import site as S

EXPLICIT, ABSENT, UNPARSED = "EXPLICIT", "ABSENT", "UNPARSED"
CLOCK = re.compile(r"(?<![\d.:])(\d{1,2})[:h](\d{2})(?![\d:])|(?<![\d.:])(\d{2})(\d{2})(?![\d.:kM])")
DELIM = re.compile(r"\s+[|/\u00b7\u2022~\u2014\u2013*#\u00a6=]+\s+|;\s+|\s*[\n\t]+\s*")       # clause delimiters of the short form (any recurring punctuation token)
DURATION = re.compile(r"(?<![\d.:])(\d+(?:\.\d+)?)\s?(minutes?|mins?|hours?|hrs?|h|m)\b(?:\s?(\d{1,2})\s?(?:minutes?|mins?|m)?\b)?", re.I)
DATE = re.compile(r"\d{4}-\d{2}-\d{2}")
OPEN_CUE = re.compile(r"\b(tba|tbc|tbd|to be advised|to be confirmed|to be announced|not yet known|unknown|open[- ]ended|open end|until further notice|no end|"
                      r"end (?:time )?(?:not|to be|unknown|open)|onwards?)\b", re.I)
END_CUE = re.compile(r"\b(ends?|ended|ending|until|till|finish\w*|complet\w*|done|wrapped|extend\w*|ext|over-?run\w*|closes?|closed|cleared|clr|fin|compl|stop\w*|"
                     r"up to|no later than|by|cont)\b|->", re.I)
START_CUE = re.compile(r"\b(start\w*|from|begin\w*|began|commenc\w*|as of|opens?|kick\w*)\b", re.I)
NEXT_DAY = re.compile(r"\+1d\b|\b(next day|following day|tomorrow|day after|d\+1)\b", re.I)
NEG = re.compile(r"\b(except\w*|exclud\w*|excl|exc|not|without|less|minus|apart from|save|but|other than|leaving out|left out|omit\w*|bar|barring|ex|"
                 r"outside|unaffected|untouched|stays?|remains?|exempt\w*|skip\w*)\b|w/o", re.I)
POS = re.compile(r"\b(and|plus|including|incl|also|as well as|together with|both|with)\b|[&+]", re.I)
SCOPE_CUE = re.compile(r"\b(scope|appl\w+ to|affect\w*|equipment|concern\w*|cover\w*|carried out on|performed on|involv\w*|units?|devices?|assets?|resources?|"
                       r"perimeter|extent)\b", re.I)
COLLECTIVE = re.compile(r"\b(all|every|everything|whole|entire|each|units|devices|equipment|group|grp|members?|behind|served|connected|downstream)\b", re.I)
MISSING_CUE = re.compile(r"\b(tbc|tba|tbd|to be confirmed|to be advised|not yet|unknown|pending|to follow|not stated)\b", re.I)
SIG_GROUP = {"channel": ("HCH-",), "element": ("RTU-", "LNK-")}
ABBR_W = re.compile(r"^(\+1d )?\d{4}-(?:\d{4}|TBA)$")


def _frame_regex(frame: str) -> re.Pattern:
    body = re.escape(frame.rstrip("."))
    body = body.replace(r"\{s\}", r"\d{2}:\d{2}").replace(r"\{e\}", r"\d{2}:\d{2}").replace(r"\{d\}", r"\d+")
    return re.compile("^" + body + r"(?: on \d{4}-\d{2}-\d{2})?\.?$")


class Grammar:
    """What level N knows about W and S: the shared frames of the lexicon file."""

    def __init__(self, known: X.Known):
        fr = known.frames
        self.known = known
        self.window = [_frame_regex(f) for f in fr["WINDOW_FRAME"] + fr["WINDOW_OPEN"]]
        self.sig_known = set(known.lex["sig"]) | set(known.lex["sig_other"])
        self.end_known = set(known.lex["end"])


def split_r(body: str, abbreviated: bool) -> list[str]:
    """Clauses of a record body. Short form: any punctuation-only delimiter token, ';' or a line break. Sentence form:
    the sentence split of the lexicon reader, also across line breaks."""
    if abbreviated:
        return [c.strip() for c in DELIM.split(body) if c.strip()]
    out = []
    for part in re.split(r"\s*[\n\t]+\s*", body):
        out += X.split_clauses(part, False)
    return out


def _clocks(masked: str) -> list[tuple[int, int, int]]:
    out = []
    for m in CLOCK.finditer(masked):
        h, mi = (m.group(1), m.group(2)) if m.group(1) is not None else (m.group(3), m.group(4))
        if int(h) < 24 and int(mi) < 60:
            out.append((int(h) * 60 + int(mi), m.start(), m.end()))
    return out


def _durations(masked: str, clocks: list) -> list[tuple[int, int, int]]:
    out = []
    spans = [(a, b) for _v, a, b in clocks]
    for m in DURATION.finditer(masked):
        if any(a <= m.start() < b for a, b in spans):
            continue
        v, unit = float(m.group(1)), m.group(2).lower()
        minutes = v * 60 if unit[0] == "h" else v
        if unit[0] == "h" and m.group(3):
            minutes += int(m.group(3))
        if 0 < minutes < 24 * 60 and float(minutes).is_integer():
            out.append((int(minutes), m.start(), m.end()))
    return out


def _w(start, end, day=0, open_end=False) -> dict:
    return {"start": start, "end": end, "day_offset": day, "open_end": bool(open_end)}


def _s(refs, exclude=(), missing=False) -> dict:
    return {"refs": None if refs is None else list(refs), "exclude": list(exclude), "scope_missing": bool(missing)}


def w_key(v: dict | None):
    return None if v is None else (v.get("start"), v.get("end"), int(v.get("day_offset") or 0), bool(v.get("open_end")))


def s_key(v: dict | None):
    return None if v is None else (None if v.get("refs") is None else frozenset(v["refs"]), frozenset(v.get("exclude") or ()), bool(v.get("scope_missing")))


def _uniq(cands: list[dict], key) -> list[dict]:
    seen, out = set(), []
    for c in cands:
        k = key(c)
        if k not in seen:
            seen.add(k)
            out.append(c)
    return out


def _day(raw: str, ctx: dict) -> int:
    if NEXT_DAY.search(raw):
        return 1
    for d in DATE.findall(raw):
        if ctx.get("date") and d != ctx["date"]:
            try:
                return 1 if date.fromisoformat(d) == date.fromisoformat(ctx["date"]) + timedelta(days=1) else 0
            except ValueError:
                return 0
    return 0


def _w_clause(raw: str, masked: str, ctx: dict, level: str, corrects: bool) -> tuple[dict | None, list[dict]]:
    """(unique reading | None, candidates) of one clause with clock tokens."""
    clocks = _clocks(masked)
    durs = _durations(masked, clocks)
    day = _day(raw, ctx)
    vals = [c[0] for c in clocks]
    cands: list[dict] = []
    if len(set(vals)) >= 3:
        vs = sorted(set(vals))
        return None, [_w(a, b, day) for i, a in enumerate(vs) for b in vs[i + 1:]]
    if len(set(vals)) == 2:
        a, b = min(vals), max(vals)
        return _w(a, b, day), [_w(a, b, day)]                    # start < end on the same day: one reading at either level
    if len(vals) >= 1:
        a, pos = clocks[0][0], clocks[0][1]
        before = masked[:pos]
        if durs:
            d = durs[0][0]
            fwd = _w(a, a + d, day) if a + d < 24 * 60 else None
            back = _w(a - d, a, day) if a - d >= 0 else None
            cands = [c for c in (fwd, back) if c is not None]
            if level == "R" and cands:
                end_first = bool(END_CUE.search(before)) and not START_CUE.search(before)
                pick = back if (end_first and back is not None) else fwd
                if pick is not None:
                    return pick, [pick]
            return None, cands
        # one clock time and no duration: without a cue the role of the single number cannot be restored from the text
        as_end, as_start = {**_w(None, a, day), "weak": True}, {**_w(a, None, day, not corrects), "weak": True}
        cands = [as_end, as_start]
        if level == "R":
            op, en, st = bool(OPEN_CUE.search(masked)), bool(END_CUE.search(before)), bool(START_CUE.search(before))
            if op and not (en and not st):
                v = _w(a, None, day, True)
                return v, [v]
            if en and not st:
                return as_end, [as_end]
            if st and not en:
                return as_start, [as_start]
        return None, cands
    return None, []


PRED = re.compile(r"^\s*(is|are|stays?|remains?|was|will be|to be)\b", re.I)


def _polarity(raw: str, ids: list[tuple[str, str, int]], j: int) -> str:
    """'neg' | 'pos' for the j-th identifier of a scope clause, from the words that belong to it: the words before it
    (after the last comma / semicolon since the previous identifier) and a predicate that follows it ("X is exempt")."""
    start = ids[j][2]
    prev_end = ids[j - 1][2] + len(ids[j - 1][1]) if j else 0
    nxt = ids[j + 1][2] if j + 1 < len(ids) else len(raw)
    gap, tail = raw[prev_end:start], raw[start + len(ids[j][1]):nxt]
    cut = max(gap.rfind(","), gap.rfind(";"))
    before = gap[cut + 1:] if cut >= 0 else ("" if (j and PRED.match(gap)) else gap)
    after = re.split(r"[,;]", tail)[0] if PRED.match(tail) else ""
    if NEG.search(before) or (after and PRED.match(after) and NEG.search(after)):
        return "neg"
    return "pos"


def _s_clause(raw: str, ids: list[tuple[str, str, int]], ctx: dict, level: str, known_frame: bool) -> tuple[dict | None, list[dict]]:
    """(unique reading | None, candidates) of one clause whose unit / group identifiers are `ids` (text order).

    Known frame: the structural rule of the lexicon reader. Otherwise two independent rules are applied and the clause
    is read only if they agree: (P) polarity words around each identifier, (T) structure - a unit that is a member of a
    listed group is the excluded one. If they disagree both readings are candidates."""
    feeder = ctx["feeder"]
    groups = S.SITE[feeder]["groups"] | S.SITE[feeder]["contracts"]
    names = [v for _k, v, _p in ids]
    first = names[0]
    if known_frame:
        ex = [v for v in names[1:] if first in groups and v in groups[first]]
        v = _s([first] + [x for x in names[1:] if x not in ex], ex)
        return v, [v]
    gs = [v for v in names if v in groups]
    t_ex = [v for v in names if v not in groups and any(v in groups[g] for g in gs)]
    t = _s([v for v in names if v not in t_ex], t_ex)
    pol = [_polarity(raw, ids, j) for j in range(len(names))]
    p_ex = [n for n, q in zip(names, pol) if q == "neg"]
    pr = _s([n for n in names if n not in p_ex], p_ex)
    cands = [c for c in _uniq([pr, t, _s(names)], s_key) if _s_ok(c, feeder)]
    if _s_ok(pr, feeder) and _s_ok(t, feeder) and s_key(pr) == s_key(t):
        return pr, [pr]
    return None, cands


def _s_ok(v: dict, feeder: str) -> bool:
    if not v.get("refs"):
        return False
    covered = set()
    for r in v["refs"]:
        covered.update(S.members(feeder, r))
    return all(x in covered for x in v.get("exclude") or []) and not (set(v["refs"]) & set(v.get("exclude") or []))


def consistent(row: dict, feeder: str) -> bool:
    """Is a row with adopted bundles consistent as a whole?"""
    return w_ok(row) and (row.get("refs") is None or _s_ok({"refs": row["refs"], "exclude": row.get("exclude") or []}, feeder))


def w_ok(v: dict) -> bool:
    s, e = v.get("start"), v.get("end")
    return not (s is not None and e is not None and not s < e)


def analyse(text: str, ctx: dict, gram: Grammar, level: str) -> dict:
    assert level in ("N", "R")
    known = gram.known
    m = X.HDR.match(text)
    abbreviated = not text.startswith("[")
    body = re.sub(r"^\s*(?:[|/\u00b7\u2022~\u2014\u2013*#\u00a6=]+|;)?\s*", "", text[m.end():]).strip()
    clauses = split_r(body, abbreviated)
    same_split = clauses == X.split_clauses(re.sub(r"^(\s\|\s|\s//\s|;\s|\s)", "", text[m.end():]).strip(), abbreviated)
    corrects = any(k == "rec" for c in clauses for k, _v, _p in X.ids_in(c))
    sig_prefix = SIG_GROUP.get(ctx.get("sig_kind") or "", ())
    w_parts, s_parts, claimed, missing_explicit, missing_idx = [], [], [], False, None
    for i, raw in enumerate(clauses):
        n = X.norm(raw)
        ids = X.ids_in(raw)
        kinds = [k for k, _v, _p in ids]
        if n in known.filler or n in known.extra_norm or "rec" in kinds:
            continue
        if n in known.scope_missing:
            missing_explicit, missing_idx = True, i
            continue
        masked = DATE.sub(lambda k: "#" * len(k.group(0)), X.ID_ANY.sub(lambda k: "#" * len(k.group(0)), raw))
        masked = X.QTY.sub(lambda k: "#" * len(k.group(0)), masked)
        sids = [t for t in ids if t[0] in ("asset", "group")]
        low = raw.lower()
        n_known_scope = low.startswith(X.SCOPE_PREFIX) if not abbreviated else bool(re.match(rf"^(?:{X.RE['asset']}$|{X.RE['group']} grp\b)", raw))
        # ---- scope
        if sids and n_known_scope:
            v, c = _s_clause(raw, sids, ctx, level, True)
            s_parts.append({"clause": i, "known": True, "value": v, "candidates": c})
            continue
        same = [k for k in set(kinds) if kinds.count(k) == 2 and k != "team"]
        if sids and not _clocks(masked):
            id_fix_like = bool(same) and len(ids) == 2 and not SCOPE_CUE.search(masked) and not COLLECTIVE.search(masked)
            only_groups = all(k == "group" for k, _v, _p in sids)
            sig_capable = only_groups and len(sids) == 1 and sids[0][1].startswith(sig_prefix) if sig_prefix else False
            non_scope_ids = [t for t in ids if t[0] in ("meter", "station")]
            if id_fix_like or non_scope_ids:
                pass                                              # an identifier correction or a clause about a meter / station: left to the lexicon reader
            elif sig_capable and n in gram.sig_known:
                pass                                              # known wording of the identifier the work uses
            elif sig_capable and not (level == "R" and (COLLECTIVE.search(masked) or SCOPE_CUE.search(masked))):
                # may be the scope or the identifier the work uses: one candidate, never unique
                s_parts.append({"clause": i, "known": False, "value": None, "candidates": [{**_s([sids[0][1]]), "weak": True}], "role_open": True})
            else:
                v, c = _s_clause(raw, sids, ctx, level, False)
                s_parts.append({"clause": i, "known": False, "value": v, "candidates": c})
            continue
        if not ids and SCOPE_CUE.search(masked) and MISSING_CUE.search(masked) and not _clocks(masked) and not START_CUE.search(masked):
            if level == "R":
                missing_explicit, missing_idx = True, i
                claimed.append(i)
            else:                                                 # level N: wording not known; the only reading is "not stated yet"
                s_parts.append({"clause": i, "known": False, "value": None, "candidates": [_s(None, (), True)]})
            continue
        # ---- window
        clocks = _clocks(masked)
        if clocks and not any(k in ("asset", "group", "meter", "station", "team") for k in kinds):
            if abbreviated:
                n_known_w = bool(ABBR_W.match(raw))
            else:
                n_known_w = any(p.match(raw) for p in gram.window)
            single_known = len(clocks) == 1 and not _durations(masked, clocks) and n in gram.end_known
            v, c = _w_clause(raw, masked, ctx, "R" if (n_known_w or single_known) else level, corrects)
            if single_known:
                v = _w(None, clocks[0][0], _day(raw, ctx))
                c = [v]
            if level == "N" and not (n_known_w or single_known):
                v = None
            w_parts.append({"clause": i, "known": bool(n_known_w or single_known), "value": v, "candidates": c})
    out = {"clauses": clauses, "abbreviated": abbreviated, "corrects": corrects, "level": level, "same_split": same_split}
    # ---- W
    if not w_parts:
        out["W"] = {"state": ABSENT, "value": None, "candidates": [], "clauses": []}
    else:
        cands = [c for p in w_parts for c in p["candidates"] if w_ok(c)]
        cands = _uniq(cands, w_key)
        settled = [p for p in w_parts if p["value"] is not None and w_ok(p["value"])]
        if len(w_parts) == 1 and settled:
            out["W"] = {"state": EXPLICIT, "value": settled[0]["value"], "candidates": [settled[0]["value"]], "clauses": [w_parts[0]["clause"]]}
            if level == "R" and not w_parts[0]["known"]:
                claimed.append(w_parts[0]["clause"])
        elif len(w_parts) > 1 and len([p for p in w_parts if p["known"]]) == 1 and level == "N":
            k = next(p for p in w_parts if p["known"])
            out["W"] = {"state": EXPLICIT, "value": k["value"], "candidates": [k["value"]], "clauses": [k["clause"]]}
        else:
            out["W"] = {"state": UNPARSED, "value": None, "candidates": cands, "clauses": [p["clause"] for p in w_parts]}
    # ---- S
    if not s_parts:
        if missing_explicit:
            out["S"] = {"state": EXPLICIT, "value": _s(None, (), True), "candidates": [], "clauses": [missing_idx]}
        else:
            out["S"] = {"state": ABSENT, "value": None, "candidates": [], "clauses": []}
    else:
        settled = [p for p in s_parts if p["value"] is not None]
        knowns = [p for p in s_parts if p["known"]]
        if len(knowns) == 1:
            out["S"] = {"state": EXPLICIT, "value": knowns[0]["value"], "candidates": [knowns[0]["value"]], "clauses": [knowns[0]["clause"]]}
        elif level == "R" and len(settled) == 1 and all(p.get("role_open") for p in s_parts if p is not settled[0]):
            # one clause states the scope; a lone group identifier elsewhere is then the identifier the work uses
            out["S"] = {"state": EXPLICIT, "value": settled[0]["value"], "candidates": [settled[0]["value"]], "clauses": [settled[0]["clause"]]}
            claimed.append(settled[0]["clause"])
        else:
            cands = _uniq([c for p in s_parts for c in p["candidates"]], s_key)
            out["S"] = {"state": UNPARSED, "value": None, "candidates": cands, "clauses": [p["clause"] for p in s_parts],
                        "role_open": any(p.get("role_open") for p in s_parts)}
    out["claimed"] = sorted(set(claimed)) if level == "R" else []
    return out


def strip_claimed(text: str, an: dict) -> str:
    """The record without the clauses level R reads by itself (what the lexicon reader then gets)."""
    if not an["claimed"] and an["same_split"]:
        return text
    m = X.HDR.match(text)
    keep = [c for i, c in enumerate(an["clauses"]) if i not in an["claimed"]]
    if an["abbreviated"]:
        return text[:m.end()] + " | " + " | ".join(keep)
    return text[:m.end()] + " " + " ".join(keep)


def overlay(row: dict, an: dict) -> dict:
    """Field row with the bundles level R settled."""
    out = dict(row)
    if an["W"]["state"] == EXPLICIT and an["W"]["clauses"] and set(an["W"]["clauses"]) <= set(an["claimed"]):
        v = an["W"]["value"]
        out.update(start=v["start"], end=v["end"], day_offset=v["day_offset"], open_end=v["open_end"])
    if an["S"]["state"] == EXPLICIT and an["S"]["clauses"] and set(an["S"]["clauses"]) <= set(an["claimed"]):
        v = an["S"]["value"]
        out.update(refs=v["refs"], exclude=list(v["exclude"]), scope_missing=v["scope_missing"])
    return out


def read_r(text: str, ctx: dict, known: X.Known, gram: Grammar, level: int = 5, tau: float = 0.0) -> tuple[dict, dict, dict]:
    """Strengthened rule reader R: the lexicon reader on the record without the clauses level R settles, plus those
    bundles. Returns (field row, notes of the lexicon reader, analysis)."""
    an = analyse(text, ctx, gram, "R")
    row, notes = X.read_rule(strip_claimed(text, an), ctx, known, level, tau)
    return overlay(row, an), notes, an


# --------------------------------------------------------------------------- proposals of the model
def proposal_w(obj, llm_row: dict | None, dropped: list[str]) -> dict | None:
    """The W bundle the model states (None: nothing stated, or a stated time was not a token of the record)."""
    if llm_row is None or not isinstance(obj, dict) or "start" in dropped or "end" in dropped:
        return None
    s, e = X._hhmm(obj.get("start")), X._hhmm(obj.get("end"))
    if s is None and e is None:
        return None
    return _w(s, e, 1 if obj.get("next_day") is True else 0, s is not None and e is None)


def proposal_s(obj, llm_row: dict | None, dropped: list[str]) -> dict | None:
    if llm_row is None or not isinstance(obj, dict) or "scope" in dropped or "except" in dropped or llm_row.get("refs") is None:
        return None
    return _s(llm_row["refs"], llm_row.get("exclude") or [])


def base_unparsed(base: str, bundle: str, an: dict, n_row: dict | None = None, n_notes: dict | None = None) -> tuple[bool, str]:
    """Did the base reading leave the bundle as 'wording not interpreted'?  (flag, state of the base reading)

    base 'R'  the analysis itself: UNPARSED.
    base 'N'  the record carries tokens of the bundle, and the lexicon reader either returned no value for it or
              marked its own value as a guess (note 'end_change' for a single clock time in unknown wording)."""
    st = an[bundle]["state"]
    if st == ABSENT:
        return False, "absent"
    if base == "R":
        return st == UNPARSED, "uninterpreted" if st == UNPARSED else "explicit"
    if bundle == "W":
        empty = n_row.get("start") is None and n_row.get("end") is None
        guess = "end_change" in (n_notes.get("unresolved") or [])
        return (empty or guess), ("uninterpreted" if empty else ("guess" if guess else "explicit"))
    if n_row.get("scope_missing"):
        return False, "explicit_missing"
    empty = n_row.get("refs") is None
    return empty, "uninterpreted" if empty else "explicit"


def adopt(bundle: str, uninterpreted: bool, an: dict, prop: dict | None, ctx: dict) -> tuple[bool, str]:
    """May the proposal replace the bundle of the base reading?  (decision, reason)

    The whole proposed bundle must equal a reading the analysis supports from ONE clause: the explicit reading, or one
    of the candidates whose roles can be restored (a candidate that rests on a single number or a single identifier of
    open role is never enough). The answer of a case and the confidence of the model are not inputs."""
    st = an[bundle]
    if not uninterpreted:
        return False, "base_not_uninterpreted"
    if prop is None:
        return False, "no_proposal"
    key = w_key if bundle == "W" else s_key
    if bundle == "W" and not w_ok(prop):
        return False, "end_not_after_start"
    if bundle == "S" and not _s_ok(prop, ctx["feeder"]):
        return False, "scope_inconsistent"
    k = key(prop)
    ks = [k]
    if bundle == "W" and prop.get("end") is None and prop.get("start") is not None:
        ks.append((k[0], k[1], k[2], not k[3]))               # the output format cannot say "open end"; start-only matches either form
    if st["state"] == EXPLICIT:
        return (True, "equals_explicit_reading") if key(st["value"]) in ks else (False, "contradicts_explicit_reading")
    strong = [key(c) for c in st["candidates"] if not c.get("weak")]
    weak = [key(c) for c in st["candidates"] if c.get("weak")]
    if any(x in strong for x in ks):
        return True, "equals_candidate"
    if any(x in weak for x in ks):
        return False, "role_not_restorable"
    return False, "not_a_candidate"


def apply(row: dict, bundle: str, prop: dict, an: dict) -> dict:
    """The row with the adopted bundle (the stored form of the matching supported reading, so that an open end keeps its flag)."""
    out = dict(row)
    key = w_key if bundle == "W" else s_key
    pool = [an[bundle]["value"]] if an[bundle]["state"] == EXPLICIT else [c for c in an[bundle]["candidates"] if not c.get("weak")]
    k = key(prop)
    v = next((c for c in pool if key(c) == k), None)
    if v is None and bundle == "W":
        v = next(c for c in pool if key(c)[:3] == k[:3])
    if bundle == "W":
        out.update(start=v["start"], end=v["end"], day_offset=v["day_offset"], open_end=v["open_end"])
    else:
        out.update(refs=list(v["refs"]) if v["refs"] is not None else None, exclude=list(v["exclude"]), scope_missing=v["scope_missing"])
    return out
