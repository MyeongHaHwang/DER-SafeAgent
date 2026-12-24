"""Shared fixtures. The tests use the installed package; they need no network, no GPU and no model."""
from __future__ import annotations

import os
import shutil
import subprocess
import sys
from pathlib import Path

for name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):  # before numpy is loaded; the tests start worker processes
    os.environ.setdefault(name, "1")

import pytest  # noqa: E402

import der_safeagent  # noqa: E402
from der_safeagent.evaluation.tables import DataSet  # noqa: E402
from der_safeagent.records.arms import Rules  # noqa: E402

REPOSITORY = Path(__file__).resolve().parents[1]
PACKAGE_DATA = Path(der_safeagent.__file__).parent / "data"


@pytest.fixture(scope="session")
def data() -> DataSet:
    return DataSet()


@pytest.fixture(scope="session")
def rules(data) -> Rules:
    return Rules(data.json("reading/lexicon.json"))


@pytest.fixture
def data_copy(tmp_path) -> Path:
    """A private copy of the released rows that a test may change."""
    target = tmp_path / "data"
    shutil.copytree(PACKAGE_DATA, target)
    return target


@pytest.fixture
def cli(tmp_path):
    """Runs the command line in an empty working directory and returns the finished process."""

    def run(*args, timeout: int = 600) -> subprocess.CompletedProcess:
        return subprocess.run([sys.executable, "-m", "der_safeagent", *map(str, args)], cwd=tmp_path, capture_output=True, text=True, timeout=timeout)

    return run
