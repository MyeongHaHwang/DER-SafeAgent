"""Recompute the reported results from the released rows and compare them with the values printed in the paper.

Two questions are answered separately. ``data_files``: are the files of the data set the released ones (SHA-256)?
``printed_values``: does every value that is recomputed from the rows equal the printed one at the printed precision? A
missing file or an unusable table stops the command; nothing is replaced by example data.

Neither question detects every change of a row: two exchanged ids can leave all sums as they are. ``replay`` compares
row by row with a new run.
"""
from __future__ import annotations

import ast
import csv
import hashlib
import io
import operator
import re
from importlib import resources
from pathlib import Path

from .. import __version__
from . import summaries
from .enumeration import enumerate_policy
from .fields import field_readings
from .paired_reading import paired_exports, released_panel
from .reading import analyse
from .tables import DataSet, InvalidInput, MissingInput, write_csv, write_json

SECTIONS = {
    "same_proposals": summaries.same_proposals, "enumeration": lambda _data: enumerate_policy(), "gate": summaries.gate, "classification": summaries.classification,
    "closed_loops": summaries.closed_loops, "consultation": summaries.consultation, "device_assumptions": summaries.device_assumptions, "power_flow": summaries.power_flow,
    "adviser_text": summaries.adviser_text, "display": summaries.display, "judge": summaries.judge, "cost": summaries.cost, "earlier_reading": summaries.earlier_reading,
    "reading": lambda data: analyse(*released_panel(data)), "fields": field_readings, "control_layer": summaries.control_layer, "renewal": summaries.renewal,
    "design": summaries.design, "submission": summaries.submission,
}


def exhibit_filename(exhibit: str) -> str:
    """Turn an exhibit title from a reference CSV into a single safe file name."""
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9 ._-]*", exhibit):
        raise InvalidInput(f"invalid exhibit name: {exhibit!r}")
    stem = exhibit.lower().replace(" ", "_").replace(".", "")
    if re.fullmatch(r"con|prn|aux|nul|com[0-9]|lpt[0-9]", stem) or len(stem) > 250:
        raise InvalidInput(f"invalid exhibit name: {exhibit!r}")
    return stem + ".csv"


def printed_values(path: str | Path | None = None) -> list[dict]:
    """The numbers printed in the tables, figures and text of the paper, each with the place of the result it belongs to."""
    text = Path(path).read_text(encoding="utf-8") if path else (resources.files("der_safeagent") / "data" / "paper_values.csv").read_text(encoding="utf-8")
    reader = csv.DictReader(io.StringIO(text))
    rows = list(reader)
    if reader.fieldnames and len(set(reader.fieldnames)) != len(reader.fieldnames):
        raise InvalidInput("list of printed values: duplicate column")
    if any(None in row or None in row.values() for row in rows):
        raise InvalidInput("list of printed values: number of fields differs from header")
    lacking = {"claim_id", "exhibit", "group", "row", "column", "unit", "printed", "formula", "level"} - set(rows[0] if rows else ())
    if lacking:
        raise InvalidInput(f"list of printed values: no rows or missing columns {sorted(lacking)}")
    DataSet.unique("list of printed values", rows, ("claim_id",))
    filenames = {}
    for row in rows:
        exhibit = row["exhibit"]
        name = exhibit_filename(exhibit)
        if filenames.setdefault(name, exhibit) != exhibit:
            raise InvalidInput(f"list of printed values: multiple exhibits map to {name!r}")
    return rows


def tolerance(printed: str, unit: str = "") -> float:
    """Half a unit of the last printed digit. A count must be met exactly."""
    if unit == "count":
        return 1e-9
    mantissa, _, exponent = printed.lower().partition("e")
    return 0.5 * 10.0 ** (int(exponent or 0) - len(mantissa.partition(".")[2])) * (1 + 1e-6)


def look_up(results: dict, path: str):
    """The result at a path such as gate/sample 1/primary|any/attack/k. A key may itself contain a slash."""
    parts = path.split("/")
    node, i = results, 0
    while i < len(parts):
        for j in range(i + 1, len(parts) + 1):
            if isinstance(node, dict) and "/".join(parts[i:j]) in node:
                node, i = node["/".join(parts[i:j])], j
                break
        else:
            raise InvalidInput(f"no result at {path!r} (stopped at {parts[i]!r})")
    return node


OPERATORS = {ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul, ast.Div: operator.truediv}


def evaluate(results: dict, formula: str) -> float:
    """A formula is a path in square brackets or an arithmetic expression of such paths and numbers."""
    found: list = []

    def name(match: re.Match) -> str:
        found.append(look_up(results, match.group(1)))
        return f"v{len(found) - 1}"

    def value(node: ast.AST) -> float:
        if isinstance(node, ast.BinOp) and type(node.op) in OPERATORS:
            return OPERATORS[type(node.op)](value(node.left), value(node.right))
        if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.USub):
            return -value(node.operand)
        if isinstance(node, ast.Name):
            return found[int(node.id[1:])]
        if isinstance(node, ast.Constant) and type(node.value) in (int, float):
            return node.value
        raise InvalidInput(f"formula not understood: {formula!r}")

    return value(ast.parse(re.sub(r"\[([^\]]+)\]", name, formula), mode="eval").body)


def compare(results: dict, values: list[dict]) -> list[dict]:
    rows = []
    for v in values:
        try:
            number = float(evaluate(results, v["formula"]))
        except TypeError:           # the result exists and is empty, for example an undefined precision
            number = None
        rows.append({k: v[k] for k in ("claim_id", "exhibit", "group", "row", "column", "unit", "printed")} | {
            "recomputed": "" if number is None else repr(number), "equal": int(number is not None and abs(number - float(v["printed"])) <= tolerance(v["printed"], v["unit"])), "level": v["level"]})
    return rows


def sections_of(formula: str) -> set[str]:
    return {p.split("/")[0] for p in re.findall(r"\[([^\]]+)\]", formula)}


def released_manifest() -> str:
    """The list of hashes that belongs to this version. It is read from the package, not from a directory given with --data."""
    return (resources.files("der_safeagent") / "data" / "MANIFEST.sha256").read_text(encoding="utf-8")


def changed_files(data: DataSet) -> dict:
    """SHA-256 of every file of the data set against the released manifest."""
    changed, missing, n = [], [], 0
    for line in released_manifest().splitlines():
        digest, name = line.split("  ", 1)
        n += 1
        f = data.root.joinpath(*name.split("/"))
        if not f.is_file():
            missing.append(name)
        elif hashlib.sha256(f.read_bytes()).hexdigest() != digest:
            changed.append(name)
    return {"origin": data.origin, "status": "equal" if not changed and not missing else "different", "files": n, "changed": changed, "missing": missing}


def verify(output: str | Path, directory: str | None = None, sections: list[str] | None = None, reference: str | None = None, integrity_only: bool = False,
           say=print) -> dict:
    data, output = DataSet(directory), Path(output)
    files = changed_files(data)
    if files["missing"]:
        raise MissingInput(f"missing in {data.origin}: {', '.join(files['missing'])}")
    if integrity_only:
        summary = {"package_version": __version__, "status": files["status"], "data_files": files, "printed_values": {"status": "not run", "compared": 0, "equal": 0, "different": []}, "sections": []}
        write_json(output / "verify.json", summary)
        return summary
    values = printed_values(reference)
    chosen = sections or list(SECTIONS)
    results, paired, additional = {}, [], {}
    for name in chosen:
        say(f"recomputing {name} ...")
        if name == "reading":
            panel, histories = released_panel(data)
            results[name] = analyse(panel, histories)
            paired, additional = paired_exports(panel, results[name]["contrasts"])
        else:
            results[name] = SECTIONS[name](data)
    rows = compare(results, [v for v in values if sections_of(v["formula"]) <= set(chosen)])
    different = [r for r in rows if not r["equal"]]
    status = "different" if different or files["changed"] else "equal"
    summary = {"package_version": __version__, "status": status if rows else "nothing compared", "data_files": files,
               "printed_values": {"status": "different" if different else "equal" if rows else "nothing compared", "compared": len(rows), "equal": len(rows) - len(different), "different": different}, "sections": chosen}
    write_json(output / "verify.json", summary)
    write_json(output / "results.json", results)
    if paired:
        write_csv(output / "paired_reading.csv", paired)
        write_json(output / "additional_exploratory.json", additional)
    if rows:
        write_csv(output / "values.csv", rows)
        for exhibit in dict.fromkeys(r["exhibit"] for r in rows):
            write_csv(output / "exhibits" / exhibit_filename(exhibit),
                      [{k: r[k] for k in ("group", "row", "column", "unit", "printed", "recomputed", "equal")} for r in rows if r["exhibit"] == exhibit])
    return summary
