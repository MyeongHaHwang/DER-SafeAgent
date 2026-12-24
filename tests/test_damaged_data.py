"""Deliberate damage to a copy of the released rows. Each kind of damage must be noticed, also when the list of hashes is brought into line with it."""
from __future__ import annotations

import csv
import gzip
import hashlib
import io

import pytest

from der_safeagent.evaluation import verify as V
from der_safeagent.evaluation.replay import Options, replay
from der_safeagent.evaluation.tables import InvalidInput, MissingInput

QUIET = {"say": lambda _m: None}
READING = "reading/outcomes.csv.gz"


def rewrite(path, change) -> None:
    raw = path.read_bytes()
    rows = list(csv.DictReader(io.StringIO((gzip.decompress(raw) if path.suffix == ".gz" else raw).decode("utf-8"))))
    rows = change(rows) or rows
    out = io.StringIO()
    w = csv.DictWriter(out, list(rows[0]), lineterminator="\n")
    w.writeheader()
    w.writerows(rows)
    path.write_bytes(gzip.compress(out.getvalue().encode("utf-8")) if path.suffix == ".gz" else out.getvalue().encode("utf-8"))


@pytest.fixture
def matching_hashes(data_copy, monkeypatch):
    """After the call the released list of hashes agrees with the damaged copy."""

    def apply():
        lines = [f"{hashlib.sha256(p.read_bytes()).hexdigest()}  {p.relative_to(data_copy).as_posix()}" for p in sorted(data_copy.rglob("*")) if p.is_file() and p.name not in ("MANIFEST.sha256", "paper_values.csv")]
        monkeypatch.setattr(V, "released_manifest", lambda: "\n".join(lines) + "\n")
    return apply


def find(rows, **keys):
    return next(r for r in rows if all(r[k] == v for k, v in keys.items()))


def check(data_copy, out, *sections):
    return V.verify(out, str(data_copy), list(sections), **QUIET)


def run_again(data_copy, part, limit=2):
    return replay([part], Options(workers=1, limit=limit, directory=str(data_copy)), **QUIET)


def test_a_binary_outcome_is_changed(data_copy, matching_hashes, tmp_path):
    def change(rows):
        r = find(rows, history="H-0001", wording="changed", arm="R")
        r["valid"] = str(1 - int(r["valid"]))
    rewrite(data_copy / READING, change)
    assert check(data_copy, tmp_path / "a", "reading")["data_files"]["status"] == "different"
    matching_hashes()
    r = check(data_copy, tmp_path / "b", "reading")
    assert r["data_files"]["status"] == "equal" and r["printed_values"]["status"] == "different"
    assert [(d["row"], d["field"]) for d in run_again(data_copy, "reading")["reading runs"]["differences"]] == [("H-0001|changed|R", "valid")]


def test_two_ids_are_exchanged(data_copy, matching_hashes, tmp_path):
    """Both histories belong to the same stratum and every sum stays the same: only the comparison by id can notice it."""
    def change(rows):
        a, b = (find(rows, history=h, wording="changed", arm="R+MA") for h in ("H-0001", "H-0002"))
        assert (a["cell"], a["style"]) == (b["cell"], b["style"])
        a["history"], b["history"] = b["history"], a["history"]
    rewrite(data_copy / READING, change)
    matching_hashes()
    assert check(data_copy, tmp_path / "out", "gate", "judge")["status"] == "equal"
    found = run_again(data_copy, "reading")["reading runs"]["differences"]
    assert {d["row"] for d in found} == {"H-0001|changed|R+MA", "H-0002|changed|R+MA"}


def test_a_row_is_deleted(data_copy, matching_hashes, tmp_path):
    rewrite(data_copy / "gate_sample1.csv", lambda rows: rows[1:])
    matching_hashes()
    assert check(data_copy, tmp_path / "a", "gate")["printed_values"]["status"] == "different"
    assert run_again(data_copy, "gate")["gate, sample 1"]["differences"][0] == {"row": "S1-0001|primary|any", "field": "row", "stored": "absent", "replayed": "present"}
    rewrite(data_copy / READING, lambda rows: rows[1:])
    with pytest.raises(InvalidInput, match="of 1024 histories"):
        check(data_copy, tmp_path / "b", "reading")


def test_a_row_occurs_twice(data_copy, matching_hashes, tmp_path):
    rewrite(data_copy / "closed_loop_runs.csv", lambda rows: rows + [dict(rows[0])])
    matching_hashes()
    with pytest.raises(InvalidInput, match="duplicate row"):
        check(data_copy, tmp_path / "out", "closed_loops")
    assert any(d["stored"] == "twice" for d in run_again(data_copy, "loops", 1)["closed-loop trajectories"]["differences"])


def test_a_recorded_answer_is_missing(data_copy):
    rewrite(data_copy / "adviser_calls.csv", lambda rows: [r for r in rows if not (r["loop"] == "1" and r["config_id"] == "S1-0001" and r["arm"] == "policy_llm")])
    with pytest.raises(RuntimeError, match="more adviser calls than were recorded"):
        run_again(data_copy, "loops", 1)


@pytest.mark.parametrize("name", [READING, "judge_labels.csv"])
def test_a_file_is_cut_off(data_copy, tmp_path, name):
    raw = (data_copy / name).read_bytes()
    (data_copy / name).write_bytes(raw[: len(raw) // 2 + 3])
    with pytest.raises(InvalidInput):
        check(data_copy, tmp_path / "out", "reading" if name == READING else "judge")


def test_an_input_is_missing(data_copy, cli):
    (data_copy / "reading" / "histories.jsonl.gz").unlink()
    with pytest.raises(MissingInput, match="histories.jsonl.gz"):
        run_again(data_copy, "reading")
    p = cli("replay", "reading", "--data", data_copy, "--output", "out")
    assert p.returncode == 2 and "histories.jsonl.gz" in p.stderr
