"""Cross-check the independent adjustment script against the released summaries."""
import json
import subprocess
import sys

from conftest import REPOSITORY
from der_safeagent.evaluation.summaries import closed_loops


def run(tmp_path, results):
    src = tmp_path / "results.json"
    src.write_text(json.dumps(results), encoding="utf-8")
    return subprocess.run([sys.executable, str(REPOSITORY / "scripts" / "check_holm.py"), str(src)],
                          capture_output=True, text=True, cwd=tmp_path)


def test_holm_families_and_conflicts(data, tmp_path):
    results = {"closed_loops": closed_loops(data)}
    p = run(tmp_path, results)
    assert p.returncode == 0, p.stderr
    lines = p.stdout.splitlines()
    assert sum("secondary" in row for row in lines) == 4
    assert sum("primary" in row for row in lines) == 4
    assert any("Llama" in row and row.split()[-2:] == ["NA", "NA"] for row in lines)
    assert "1.455191523e-11" in p.stdout and "9.536743164e-07" in p.stdout
    assert "0.000244140625" in p.stdout
    first = results["closed_loops"]["first"]
    for obj, key, value in [
        (first["benign_control"]["direct"], "k", 1),
        (first, "p_holm_policy_against_direct", 0.0),
        (first["contrasts"]["policy_llm - policy, attack"], "p", 0.01),
        (results["closed_loops"]["second"]["benign_control"]["policy_dupwarn - policy"], "only_final", 1),
    ]:
        previous, obj[key] = obj[key], value
        p = run(tmp_path, results)
        assert p.returncode != 0 and "Holm check failed" in p.stderr and not p.stdout
        obj[key] = previous


def test_holm_requires_closed_loop_results(tmp_path):
    p = run(tmp_path, {})
    assert p.returncode != 0 and "closed_loops" in p.stderr
