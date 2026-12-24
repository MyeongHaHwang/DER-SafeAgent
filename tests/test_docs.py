"""The documents describe the released files: data dictionary, list of results, commands, links and version."""
from __future__ import annotations

import csv
import gzip
import io
import json
import re
import shlex
from collections import Counter

import pytest

import der_safeagent
from conftest import PACKAGE_DATA, REPOSITORY
from der_safeagent import cli as command_line
from der_safeagent.evaluation import verify as V

DOCUMENTS = [REPOSITORY / "README.md", REPOSITORY / "THIRD_PARTY_NOTICES.md", REPOSITORY / "data" / "README.md", *sorted((REPOSITORY / "docs").glob("*.md"))]
FILES = [line.split("  ", 1)[1] for line in (PACKAGE_DATA / "MANIFEST.sha256").read_text(encoding="utf-8").splitlines()]
RESULTS = list(csv.DictReader(open(REPOSITORY / "docs" / "paper_results.csv", encoding="utf-8")))


def read(name: str) -> bytes:
    raw = (PACKAGE_DATA / name).read_bytes()
    return gzip.decompress(raw) if name.endswith(".gz") else raw


def entry(name: str) -> tuple[str, str]:
    """Heading and body of a file in the data dictionary."""
    text = (REPOSITORY / "data" / "README.md").read_text(encoding="utf-8")
    m = re.search(r"(?m)^### `" + re.escape(name) + r"`(.*)$", text)
    assert m, f"{name} is not described"
    return m.group(1), re.split(r"(?m)^##+ ", text[m.end():])[0]


@pytest.mark.parametrize("name", [f for f in FILES if f.endswith((".csv", ".csv.gz")) and f != "paper_values.csv"])
def test_every_column_is_described_and_the_row_count_is_right(name):
    rows = list(csv.DictReader(io.StringIO(read(name).decode("utf-8"))))
    heading, body = entry(name)
    assert f"({len(rows):,} rows)" in heading
    named = {c.strip() for line in body.splitlines() if line.startswith("|") for c in re.findall(r"`([^`]+)`", line.split("|")[1])}
    assert named == set(rows[0])


@pytest.mark.parametrize("name", [f for f in FILES if f.endswith(".jsonl.gz")])
def test_every_key_of_the_line_files_is_described(name):
    lines = [json.loads(line) for line in read(name).decode("utf-8").splitlines()]
    heading, body = entry(name)
    assert f"({len(lines):,} " in heading
    assert set().union(*(set(x) for x in lines)) <= set(re.findall(r"`([^`]+)`", body))


def test_the_list_of_results_covers_every_printed_value():
    count = Counter(v["exhibit"] for v in V.printed_values())
    assert {r["exhibit"]: int(r["values_compared"]) for r in RESULTS if r["values_compared"] != "0"} == dict(count)
    for r in RESULTS:
        assert set(filter(None, r["input_files"].split("; "))) <= set(FILES) or r["calculation"] == "enumeration"
        assert (r["level"] == "no calculated value") is (r["values_compared"] == "0") and (r["remark"] or r["command"])


def commands() -> list[str]:
    found = [r[k] for r in RESULTS for k in ("command", "run_again_command") if r[k]]
    for f in DOCUMENTS:
        found += [re.split(r"\s+#", line)[0] for block in re.findall(r"(?s)```bash\n(.*?)```", f.read_text(encoding="utf-8")) for line in block.splitlines() if line.startswith("python -m der_safeagent")]
    return list(dict.fromkeys(found))


def test_documented_commands_are_accepted_by_the_parser():
    assert len(commands()) > 20
    for c in commands():
        words = shlex.split(c)[3:]
        if words != ["--help"]:
            args = command_line.parser().parse_args(words)
            assert args.command != "simulate" or (REPOSITORY / args.settings).is_file()


def test_links_point_to_files():
    for f in DOCUMENTS:
        for target in re.findall(r"\]\(([^)#]+)", f.read_text(encoding="utf-8")):
            assert (f.parent / target).exists(), f"{f.name}: {target}"


def test_one_version_in_all_places():
    assert f"\nversion: {der_safeagent.__version__}\n" in (REPOSITORY / "CITATION.cff").read_text(encoding="utf-8")
    n = len(V.printed_values())
    assert f"`{n} of {n}`" in (REPOSITORY / "docs" / "reproduction.md").read_text(encoding="utf-8") and f"{n:,} printed values" in (REPOSITORY / "README.md").read_text(encoding="utf-8")
    assert f"`{len(FILES)} of {len(FILES)}` files" in (REPOSITORY / "docs" / "reproduction.md").read_text(encoding="utf-8")
