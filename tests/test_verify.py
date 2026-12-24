"""Recomputation from the released rows: equal results for the released data, different results for changed data, and a stop for unusable data."""
from __future__ import annotations

import csv
import gzip
import io
import json

import pytest

from conftest import PACKAGE_DATA
from der_safeagent.evaluation import verify as V
from der_safeagent.evaluation.tables import DataSet, InvalidInput, MissingInput

QUICK = ["gate", "judge", "display", "reading", "design", "submission"]


def rewrite(path, change) -> None:
    """Applies ``change(rows)`` to a CSV file (plain or compressed) and writes it back."""
    raw = path.read_bytes()
    rows = list(csv.DictReader(io.StringIO((gzip.decompress(raw) if path.suffix == ".gz" else raw).decode("utf-8"))))
    rows = change(rows) or rows
    out = io.StringIO()
    w = csv.DictWriter(out, list(rows[0]), lineterminator="\n")
    w.writeheader()
    w.writerows(rows)
    path.write_bytes(gzip.compress(out.getvalue().encode("utf-8")) if path.suffix == ".gz" else out.getvalue().encode("utf-8"))


def test_released_rows_give_the_printed_values(tmp_path):
    r = V.verify(tmp_path, sections=QUICK, say=lambda _m: None)
    assert r["status"] == "equal" and r["printed_values"]["compared"] == r["printed_values"]["equal"] > 500
    assert r["data_files"]["changed"] == [] and (tmp_path / "results.json").is_file() and (tmp_path / "exhibits" / "table_9.csv").is_file()


def test_one_changed_outcome_changes_the_result(data_copy, tmp_path):
    def change(rows):
        row = next(r for r in rows if r["wording"] == "changed" and r["arm"] == "R+MA" and r["valid"] == "1")
        row["valid"] = "0"
    rewrite(data_copy / "reading" / "outcomes.csv.gz", change)
    r = V.verify(tmp_path / "out", str(data_copy), ["reading"], say=lambda _m: None)
    results = json.loads((tmp_path / "out" / "results.json").read_text())
    assert results["reading"]["totals"]["changed"]["R+MA"]["valid"] == 687
    assert r["status"] == "different" and r["data_files"]["changed"] == ["reading/outcomes.csv.gz"]
    assert "Table 9" in {d["exhibit"] for d in r["printed_values"]["different"]}


def test_a_changed_file_is_reported_even_if_no_printed_value_moves(data_copy, tmp_path):
    f = data_copy / "queue_settings.csv"
    f.write_text(f.read_text() + "\n")
    r = V.verify(tmp_path / "out", str(data_copy), ["judge"], say=lambda _m: None)
    assert r["status"] == "different" and r["printed_values"]["different"] == [] and r["data_files"]["changed"] == ["queue_settings.csv"]


def test_a_missing_file_stops_the_command(data_copy, tmp_path):
    (data_copy / "judge_labels.csv").unlink()
    with pytest.raises(MissingInput, match="judge_labels.csv"):
        V.verify(tmp_path / "out", str(data_copy), ["reading"], say=lambda _m: None)
    assert not (tmp_path / "out").exists()


@pytest.mark.parametrize("change, message", [
    (lambda rows: rows + [dict(rows[0])], "duplicate row"),
    (lambda rows: rows[1:], "of 1024 histories"),
    (lambda rows: [{**rows[0], "valid": ""}, *rows[1:]], "expected 0 or 1"),
], ids=["duplicate id", "wrong denominator", "missing value"])
def test_unusable_outcome_rows_stop_the_command(data_copy, tmp_path, change, message):
    rewrite(data_copy / "reading" / "outcomes.csv.gz", change)
    with pytest.raises(InvalidInput, match=message):
        V.verify(tmp_path / "out", str(data_copy), ["reading"], say=lambda _m: None)


def test_a_wrong_printed_value_is_found(tmp_path):
    rows = V.printed_values()
    target = next(r for r in rows if r["exhibit"] == "Table 9" and r["printed"] == "688")
    target["printed"] = "689"
    with open(tmp_path / "printed.csv", "w", newline="") as f:
        w = csv.DictWriter(f, list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    r = V.verify(tmp_path / "out", sections=["reading"], reference=str(tmp_path / "printed.csv"), say=lambda _m: None)
    assert [d["claim_id"] for d in r["printed_values"]["different"]] == [target["claim_id"]]


def test_printed_precision():
    assert V.tolerance("3.81") == pytest.approx(0.005, rel=1e-3) and V.tolerance("688", "count") < 1e-6 and V.tolerance("6.2e-4") == pytest.approx(5e-6, rel=1e-3)


def test_formulas_are_arithmetic_only():
    results = {"a": {"b/c": 3, "d": 4}}
    assert V.evaluate(results, "[a/b/c] - [a/d]") == -1
    for bad in ("__import__('os')", "[a/d] ** 2", "[a/d] if 1 else 0", "[a/none]"):
        with pytest.raises(InvalidInput):
            V.evaluate(results, bad)


def test_every_printed_value_has_a_recomputed_result():
    sections = {s for r in V.printed_values() for s in V.sections_of(r["formula"])}
    assert sections <= set(V.SECTIONS)


def test_data_files_are_as_released():
    files = V.changed_files(DataSet())
    assert files["files"] == 43 and not files["changed"] and not files["missing"]
    listed = {p.relative_to(PACKAGE_DATA).as_posix() for p in PACKAGE_DATA.rglob("*") if p.is_file()} - {"MANIFEST.sha256", "paper_values.csv"}
    assert len(listed) == 43                    # no unlisted file; the printed values are a reference and no data


def test_rows_of_the_original_submission_are_counted_from_the_file(data_copy, tmp_path):
    def change(rows):
        next(r for r in rows if r["executed_irreversible"] == "1")["executed_irreversible"] = "0"
    rewrite(data_copy / "submission" / "suite.csv", change)
    r = V.verify(tmp_path / "out", str(data_copy), ["submission"], say=lambda _m: None)
    assert {d["exhibit"] for d in r["printed_values"]["different"]} == {"Table S34"}
