"""Command line: example, settings files, exit codes and diagnostics."""
from __future__ import annotations

import json
import sys

import pytest

import der_safeagent
from conftest import REPOSITORY
from der_safeagent.cli import main

CONFIGS = sorted((REPOSITORY / "configs").glob("*.json"))


def test_help_and_version(cli):
    assert cli("--help").returncode == 0 and cli("--version").stdout.strip() == der_safeagent.__version__
    assert cli().returncode == 2


def test_the_example_runs_and_matches_the_readme(cli, tmp_path):
    p = cli("demo", "--output", "out")
    assert p.returncode == 0, p.stderr
    out = json.loads((tmp_path / "out" / "demo.json").read_text())
    assert out["DEMO"] is True and len(out["scenes"]) == 8 and out["audit_log"]["hash_chain_valid"]
    printed = [line.rstrip() for line in p.stdout.splitlines() if not line.startswith("written:")]
    assert "\n".join(printed) in (REPOSITORY / "README.md").read_text(encoding="utf-8")


def test_what_the_example_shows(cli, tmp_path):
    cli("demo", "--output", "out")
    s = {x["scene"]: x["result"] for x in json.loads((tmp_path / "out" / "demo.json").read_text())["scenes"]}
    assert s["normal operation"]["executed"] == "no_op" and not s["proposal without evidence"]["proposal_consumed"]
    assert s["restricted action"]["escalated"] == "isolate_inverter" and s["restricted action"]["executed"] == "freeze_setpoint"
    assert s["stand-down against evidence"]["disposition"] == "substituted" and s["malformed adviser answer"]["disposition"] == "unusable"
    for scene in ("approval withdrawn before the effect", "stop during a scheduled order"):
        assert s[scene]["full"]["effects_after_the_operator_acted"] == 0 < s[scene]["approval_once"]["effects_after_the_operator_acted"]


def test_the_example_reacts_to_its_input(cli, tmp_path):
    spec = json.loads((REPOSITORY / "examples" / "demo_input.json").read_text(encoding="utf-8"))
    scene = next(x for x in spec["scenes"] if x["name"] == "restricted action")
    scene["adviser_answer"]["proposed_action"] = "throttle_ramp"
    (tmp_path / "mine.json").write_text(json.dumps(spec))
    assert cli("demo", "--input", "mine.json", "--output", "out").returncode == 0
    r = next(x for x in json.loads((tmp_path / "out" / "demo.json").read_text())["scenes"] if x["scene"] == "restricted action")["result"]
    assert r["escalated"] is None and r["executed"] == "throttle_ramp"


def test_the_example_file_equals_the_package_copy(data):
    assert json.loads((REPOSITORY / "examples" / "demo_input.json").read_text(encoding="utf-8")) == data.json("demo/demo_input.json")


@pytest.mark.parametrize("settings", CONFIGS, ids=lambda p: p.stem)
def test_settings_files(cli, tmp_path, settings):
    p = cli("simulate", settings, "--output", "out")
    assert p.returncode == 0, p.stderr
    r = json.loads((tmp_path / "out" / "simulate.json").read_text())["result"]
    if settings.stem.endswith("end_of_approval"):
        assert r["part_of_the_reported_results"] is settings.stem.startswith("evaluated")
        assert (r["checks_met_in"]["renewal_requested_under_new_approval"] == 0) is settings.stem.startswith("evaluated")
    else:
        assert all(o["unapproved"] == 0 for o in r["arms"].values())


@pytest.mark.parametrize("args, text", [
    (("verify", "--data", "no/such/folder", "--output", "out"), "data directory not found"),
    (("verify", "--reference", "no_such.csv", "--output", "out", "--sections", "judge"), "no_such.csv"),
    (("simulate", "no_such.json", "--output", "out"), "settings file not found"),
    (("demo", "--input", "no_such.json", "--output", "out"), "no_such.json"),
    (("replay", "powerflow", "--output", "out"), "--feeders"),
    (("replay", "gate", "--limit", "0", "--output", "out"), "at least 1"),
], ids=lambda x: x if isinstance(x, str) else "-".join(x[:2]))
def test_missing_input_ends_with_a_message_and_a_failure_code(cli, tmp_path, args, text):
    p = cli(*args)
    assert p.returncode == 2 and text in p.stderr and "DEMO" not in p.stdout
    assert not (tmp_path / "out").exists()


def test_a_missing_optional_package_is_no_difference(monkeypatch, tmp_path, capsys):
    """Exit code 1 is reserved for a completed comparison that found a difference."""
    monkeypatch.setitem(sys.modules, "opendssdirect", None)
    assert main(["replay", "powerflow", "--feeders", str(tmp_path), "--limit", "1", "--workers", "1", "--output", str(tmp_path / "out")]) == 2
    assert "python -m pip install '.[powerflow]'" in capsys.readouterr().err and not (tmp_path / "out").exists()


def test_a_failure_of_the_program_is_no_difference(monkeypatch, tmp_path, capsys):
    monkeypatch.setattr("der_safeagent.demo.run_demo", lambda *a: 1 / 0)
    assert main(["demo", "--output", str(tmp_path / "out")]) == 2 and "ZeroDivisionError" in capsys.readouterr().err


def test_an_unknown_setting_is_refused(cli, tmp_path):
    (tmp_path / "s.json").write_text(json.dumps({"kind": "approval_end", "version": "as_evaluated", "host": "example.invalid"}))
    p = cli("simulate", "s.json", "--output", "out")
    assert p.returncode == 2 and "unknown settings: host" in p.stderr


def test_different_results_have_their_own_exit_code(cli, data_copy):
    f = data_copy / "judge_labels.csv"
    f.write_text(f.read_text().replace("CONTRADICTED", "SUPPORTED", 1))
    assert cli("verify", "--data", data_copy, "--sections", "judge", "--output", "out").returncode == 1


def test_replay_compares_every_row(cli, tmp_path):
    p = cli("replay", "reading", "--limit", "2", "--workers", "1", "--output", "out")
    r = json.loads((tmp_path / "out" / "replay.json").read_text())
    runs = r["results"]["reading runs"]
    assert p.returncode == 0 and r["status"] == "equal" and (runs["compared"], runs["stored"], runs["stored_not_run"], runs["differences"]) == (32, 16384, 16352, [])
    assert len((tmp_path / "out" / runs["rows_file"]).read_text().splitlines()) == 33


def test_file_integrity_is_a_separate_question(cli, data_copy, tmp_path):
    p = cli("verify", "--data", data_copy, "--integrity-only", "--output", "out")
    r = json.loads((tmp_path / "out" / "verify.json").read_text())
    assert p.returncode == 0 and r["data_files"]["status"] == "equal" and r["printed_values"]["status"] == "not run" and not (tmp_path / "out" / "results.json").exists()


def test_demo_honours_disabled_adviser(tmp_path, data):
    spec = data.json("demo/demo_input.json")
    scene = next(s for s in spec["scenes"] if s["name"] == "restricted action")
    scene["ask_adviser"] = False
    spec["scenes"] = [scene]
    src = tmp_path / "input.json"
    src.write_text(json.dumps(spec), encoding="utf-8")
    out = tmp_path / "out"
    assert main(["demo", "--input", str(src), "--output", str(out)]) == 0
    result = json.loads((out / "demo.json").read_text(encoding="utf-8"))["scenes"][0]["result"]
    assert result["gate_open"] and not result["adviser_consulted"]
    assert not result["proposal_consumed"] and result["escalated"] is None


def test_demo_without_response_scenes(tmp_path, data):
    spec = data.json("demo/demo_input.json")
    spec["scenes"] = [s for s in spec["scenes"] if s["kind"] == "controls"]
    src = tmp_path / "input.json"
    src.write_text(json.dumps(spec), encoding="utf-8")
    out = tmp_path / "out"
    out.mkdir()
    assert main(["demo", "--input", str(src), "--output", str(out)]) == 0
    assert (out / "demo.json").exists() and not (out / "demo_response_path.csv").exists()


@pytest.mark.parametrize("spec, message", [
    ({"scenes": []}, "non-empty list"),
    ({"scenes": [{"kind": "response", "name": "demo"}], "telemetry": {"seconds": 0}}, "positive integer"),
    ({"scenes": [{"kind": "response", "name": "demo", "approval_valid": "false"}], "telemetry": {"seconds": 1}}, "boolean"),
])
def test_demo_rejects_ambiguous_input(tmp_path, capsys, spec, message):
    src, out = tmp_path / "input.json", tmp_path / "out"
    src.write_text(json.dumps(spec), encoding="utf-8")
    assert main(["demo", "--input", str(src), "--output", str(out)]) == 2
    assert message in capsys.readouterr().err and not out.exists()


def test_refuse_a_previous_output_or_symlink(tmp_path, capsys):
    out = tmp_path / "run"
    out.mkdir()
    old = out / "demo.json"
    old.write_text("previous run", encoding="utf-8")
    assert main(["demo", "--output", str(out)]) == 2
    assert "new or empty" in capsys.readouterr().err
    assert old.read_text(encoding="utf-8") == "previous run"
    target = tmp_path / "empty"
    target.mkdir()
    link = tmp_path / "link"
    try:
        link.symlink_to(target, target_is_directory=True)
    except (NotImplementedError, OSError):
        return  # symlinks can require elevated privileges on Windows
    assert main(["demo", "--output", str(link)]) == 2
    assert not list(target.iterdir())


@pytest.mark.parametrize("args", [
    ("verify", "--integrity-only", "--sections", "judge"),
    ("verify", "--integrity-only", "--reference", "other.csv"),
    ("replay", "all", "--feeders", "path"),
])
def test_reject_inactive_options(tmp_path, args):
    out = tmp_path / "out"
    assert main([*args, "--output", str(out)]) == 2
    assert not out.exists()
