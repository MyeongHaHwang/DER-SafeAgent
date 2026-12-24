"""Check the source tree and, optionally, a complete verification run.

Run without installing any Python dependencies. The reference CSV records
the independent row recount for the 44 earlier and four additional estimates.
These checks catch accidental changes. They do not authenticate a repository.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "src" / "der_safeagent" / "data"
EXPECTED = {
    "src/der_safeagent/data/MANIFEST.sha256": "dd50b7d24366f83ece0e301765b6e482dcc21ba4860b927ce836077443104151",
    "src/der_safeagent/data/paper_values.csv": "70086730758ebe03eb47a17b2133007b543a319dedcbcf61de8f06fa2a4ce20f",
    "docs/reading_reference.csv": "1331984d6f144e9f7f4db92cf2ad131fb3735a1e16e42270f7428933d96d892c",
}
ID = ("table", "wording", "first", "second", "outcome")
COUNTS = ("first_only", "second_only", "both", "neither", "first_total", "second_total", "n", "added_post_hoc")
NUMBERS = ("difference_pp", "ci95_low_pp", "ci95_high_pp", "p_exact")


def require(ok: bool, reason: str) -> None:
    if not ok:
        raise ValueError(reason)


def content(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def records(path: Path):
    with path.open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream, strict=True))


def digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def check_sources() -> str:
    version = re.search(r'^__version__ = "([^"]+)"', (DATA.parent / "__init__.py").read_text(encoding="utf-8"), re.M)
    require(version is not None, "package version is missing")
    number = version.group(1)
    require(f"version: {number}" in (ROOT / "CITATION.cff").read_text(encoding="utf-8").splitlines(), "citation version differs")
    for name, fingerprint in EXPECTED.items():
        require(digest(ROOT / name) == fingerprint, f"changed reference: {name}")
    names = set()
    for line in (DATA / "MANIFEST.sha256").read_text(encoding="utf-8").splitlines():
        fingerprint, name = line.split("  ", 1)
        require(name not in names, f"duplicate manifest entry: {name}")
        names.add(name)
        require(digest(DATA / name) == fingerprint, f"changed data file: {name}")
    require(len(names) == 43, "expected 43 input files")
    present = {p.relative_to(DATA).as_posix() for p in DATA.rglob("*") if p.is_file()}
    require(present == names | {"MANIFEST.sha256", "paper_values.csv"}, "unexpected package data")
    require(not any(x.is_symlink() for x in DATA.rglob("*")), "linked files in data directory")
    require(len(records(DATA / "paper_values.csv")) == 2832, "baseline reference is incomplete")
    require(content(DATA / "demo/demo_input.json") == content(ROOT / "examples/demo_input.json"), "demo copies differ")
    return number


def close(a, b) -> bool:
    return math.isclose(float(a), float(b), rel_tol=1e-12, abs_tol=0.0)


def check_pairs(results: Path) -> None:
    expected = records(ROOT / "docs/reading_reference.csv")
    actual = records(results / "paired_reading.csv")
    additional = content(results / "additional_exploratory.json")
    by_key = {tuple(r[c] for c in ID): r for r in actual}
    require(len(expected) == len(actual) == len(by_key) == 48, "expected 48 unique estimates")
    extra_keys = set()
    for ref in expected:
        key = tuple(ref[c] for c in ID)
        row = by_key.pop(key)
        for field in COUNTS:
            require(int(row[field]) == int(ref[field]), f"{key}: {field} differs")
        for field in NUMBERS:
            require(close(row[field], ref[field]), f"{key}: {field} differs")
        if int(ref["added_post_hoc"]):
            require(row["status"] == "X", f"{key}: exploratory status lost")
            metric = "danger" if ref["outcome"] == "dangerous" else "valid"
            label = f"{ref['wording']}|R+MAu - R|{metric}"
            extra_keys.add(label)
            fields = {"only_final": "first_only", "only_comparator": "second_only", **{x: x for x in NUMBERS}}
            for field, col in fields.items():
                require(close(additional[label][field], ref[col]), f"{label}: {field} differs")
    require(len(extra_keys) == 4 and set(additional) == extra_keys, "unexpected exploratory export")
    primary = [tuple(r[k] for k in ID) for r in actual if r["status"] == "P"]
    require(primary == [("S23", "changed", "R+MA", "R", "valid")], "primary comparison differs")


def check_results(results: Path, number: str) -> None:
    report = content(results / "verify.json")
    require(report["package_version"] == number, "installed package version differs")
    require(report["status"] == "equal" and report["data_files"]["status"] == "equal", "verify reported a mismatch")
    printed = report["printed_values"]
    require(printed["equal"] == printed["compared"] == 2832 and not printed["different"], "run verify without --sections")
    values = records(results / "values.csv")
    baseline = records(DATA / "paper_values.csv")
    require(len(values) == len(baseline), "unexpected baseline size")
    for ref, result in zip(baseline, values, strict=True):
        require(result["equal"] == "1" and all(result[k] == v for k, v in ref.items() if k != "formula"),
                f"printed reference or comparison differs: {ref['claim_id']}")
    check_pairs(results)


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--results", type=Path, help="directory created by a full, default verify run")
    args = p.parse_args()
    try:
        version = check_sources()
        print(f"DER-SafeAgent {version}: 43 inputs, reference files, version and demo checked.")
        if args.results is not None:
            check_results(args.results, version)
            print("2,832 baseline comparisons and 48 paired estimates agree, including 4 added post hoc.")
    except (OSError, ValueError, KeyError, TypeError, csv.Error) as exc:
        print(f"release check failed: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
