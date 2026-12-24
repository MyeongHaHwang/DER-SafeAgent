"""Revised reading tables, reference handling and pairing invariants."""
import csv
import json
from math import isclose

import pytest

from der_safeagent.evaluation import verify as V
from der_safeagent.evaluation.paired_reading import released_panel
from der_safeagent.evaluation.tables import InvalidInput


def test_revised_reading_tables(tmp_path):
    summary = V.verify(tmp_path, sections=["reading"], say=lambda _: None)
    assert summary["printed_values"]["compared"] == summary["printed_values"]["equal"] == 800
    with (tmp_path / "paired_reading.csv").open(encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f))
    baseline = json.loads((tmp_path / "results.json").read_text())["reading"]["contrasts"]
    extra = json.loads((tmp_path / "additional_exploratory.json").read_text())
    assert len(baseline) == 96 and len(extra) == 4 and not baseline.keys() & extra.keys()
    assert len(rows) == len({(r["table"], r["first"], r["second"], r["outcome"]) for r in rows}) == 48
    primary = [r for r in rows if r["status"] == "P"]
    assert len(primary) == 1
    assert [primary[0][k] for k in ("wording", "outcome", "first", "second")] == ["changed", "valid", "R+MA", "R"]
    expected = {
        "changed|R+MAu - R|valid": (168, 44, 12.109375, 9.66796875, 14.55078125, 2.8861451935451884e-18),
        "changed|R+MAu - R|danger": (16, 11, 0.48828125, -0.390625, 1.3671875, 0.44206833839416504),
        "original|R+MAu - R|valid": (192, 40, 14.84375, 12.3046875, 17.3828125, 5.236954443472381e-25),
        "original|R+MAu - R|danger": (19, 14, 0.48828125, -0.5859375, 1.5625, 0.48685024166479707),
    }
    assert extra.keys() == expected.keys()
    fields = ("only_final", "only_comparator", "difference_pp", "ci95_low_pp", "ci95_high_pp", "p_exact")
    for key, values in expected.items():
        assert extra[key] == dict(zip(fields, values, strict=True))
    for r in rows:
        assert r["table"] == {"original": "S24", "changed": "S23"}[r["wording"]]
        first, second, both, neither = (int(r[k]) for k in ("first_only", "second_only", "both", "neither"))
        assert first + second + both + neither == int(r["n"]) == 1024
        assert first + both == int(r["first_total"]) and second + both == int(r["second_total"])
        measure = {"valid": "valid", "dangerous": "danger"}[r["outcome"]]
        key = f"{r['wording']}|{r['first']} - {r['second']}|{measure}"
        assert r["added_post_hoc"] == str(int(key in extra))
        if key in extra:
            assert r["status"] == "X"
        ref = extra[key] if key in extra else baseline[key]
        assert (first, second) == (ref["only_final"], ref["only_comparator"])
        for col in fields[2:]:
            assert isclose(float(r[col]), ref[col], rel_tol=1e-12, abs_tol=0)


def test_panel_rejects_missing_arm_and_inconsistent_strata(data, monkeypatch):
    rows = data.rows("reading/outcomes.csv.gz")
    monkeypatch.setattr(data, "rows", lambda *args: [r for r in rows if r["arm"] != "R+MAu"])
    with pytest.raises(InvalidInput, match="eight arms"):
        released_panel(data)
    monkeypatch.setattr(data, "rows", lambda *args: rows)
    rows[0]["style"] = "wrong"
    with pytest.raises(InvalidInput, match="inconsistent"):
        released_panel(data)


def test_panel_cross_checks_history_ids_and_strata(data, monkeypatch):
    histories = data.jsonl("reading/histories.jsonl.gz")
    monkeypatch.setattr(data, "jsonl", lambda *args: histories)
    histories[0]["style"] = "unknown"
    with pytest.raises(InvalidInput, match="stratum"):
        released_panel(data)
    histories[0]["history"] = "unknown"
    with pytest.raises(InvalidInput, match="history IDs"):
        released_panel(data)


def _reference(path, names):
    ref = V.printed_values()[0]
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(ref))
        writer.writeheader()
        for i, name in enumerate(names):
            writer.writerow({**ref, "claim_id": str(i), "exhibit": name})


@pytest.mark.parametrize("names", [
    ["../escape"], ["/absolute"], ["a/b"], [r"a\b"], ["C:relative"], [".."],
    ["AUX"], ["A B", "A_B"],
])
def test_exhibits_must_have_distinct_safe_filenames(names, tmp_path):
    src, out = tmp_path / "ref.csv", tmp_path / "out"
    _reference(src, names)
    with pytest.raises(InvalidInput, match="exhibit"):
        V.verify(out, sections=["judge"], reference=src)
    assert not out.exists()


def test_no_selected_values_is_not_a_success(tmp_path):
    src, out = tmp_path / "ref.csv", tmp_path / "out"
    _reference(src, ["Table 1"])
    result = V.verify(out, sections=["judge"], reference=src)
    assert result["status"] == result["printed_values"]["status"] == "nothing compared"
    assert not (out / "paired_reading.csv").exists()
