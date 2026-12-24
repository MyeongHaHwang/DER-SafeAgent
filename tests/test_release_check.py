"""Check the independent reference against a small, isolated verification run."""
import csv
import importlib.util
import json

import pytest

from conftest import REPOSITORY
from der_safeagent.evaluation.verify import verify


def load_checker():
    spec = importlib.util.spec_from_file_location("check_release", REPOSITORY / "scripts/check_release.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_source_baseline():
    assert load_checker().check_sources()


def test_paired_reference_and_mismatches(tmp_path):
    verify(tmp_path, sections=["reading"], say=lambda _: None)
    checker = load_checker()
    checker.check_pairs(tmp_path)
    fp = tmp_path / "paired_reading.csv"
    raw = fp.read_bytes()
    for damage in ("missing", "p", "label"):
        with fp.open(encoding="utf-8") as src:
            rows = list(csv.DictReader(src))
        if damage == "missing":
            rows.pop()
        elif damage == "p":
            rows[0]["p_exact"] = "0"
        else:
            next(r for r in rows if r["added_post_hoc"] == "1")["status"] = "P"
        with fp.open("w", newline="", encoding="utf-8") as stream:
            writer = csv.DictWriter(stream, list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
        with pytest.raises(ValueError):
            checker.check_pairs(tmp_path)
        fp.write_bytes(raw)
    fp = tmp_path / "additional_exploratory.json"
    added = json.loads(fp.read_text(encoding="utf-8"))
    next(iter(added.values()))["only_final"] += 1
    fp.write_text(json.dumps(added), encoding="utf-8")
    with pytest.raises(ValueError):
        checker.check_pairs(tmp_path)
