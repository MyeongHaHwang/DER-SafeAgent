"""Access to the released rows. Files are read from the package, or from ``--data DIR`` when a directory is given."""
from __future__ import annotations

import csv
import gzip
import io
import json
import zlib
from importlib import resources
from pathlib import Path


class MissingInput(FileNotFoundError):
    """A required input is absent; the command stops with a diagnostic instead of guessing a value."""


class InvalidInput(ValueError):
    """An input exists but cannot be used: duplicate keys, wrong denominators, unreadable values."""


class DataSet:
    def __init__(self, directory: str | Path | None = None):
        self.root = Path(directory) if directory else resources.files("der_safeagent") / "data"
        self.origin = str(directory) if directory else "package data"
        if directory and not Path(directory).is_dir():
            raise MissingInput(f"data directory not found: {directory}")

    def _bytes(self, name: str) -> bytes:
        f = self.root.joinpath(*name.split("/"))
        if not f.is_file():
            raise MissingInput(f"required input {name!r} is missing in {self.origin}")
        raw = f.read_bytes()
        if not name.endswith(".gz"):
            return raw
        try:
            return gzip.decompress(raw)
        except (EOFError, OSError, zlib.error) as e:
            raise InvalidInput(f"{name}: damaged file ({type(e).__name__}: {e})") from e

    def rows(self, name: str, required: tuple[str, ...] = ()) -> list[dict]:
        try:
            reader = csv.DictReader(io.StringIO(self._bytes(name).decode("utf-8-sig")), strict=True)
            header = reader.fieldnames or []
            if any(not c.strip() for c in header) or len(set(header)) != len(header):
                raise InvalidInput(f"{name}: blank or duplicate column name")
            out = list(reader)
        except (UnicodeError, csv.Error) as exc:
            raise InvalidInput(f"{name}: malformed UTF-8 CSV ({exc})") from exc
        if not out:
            raise MissingInput(f"{name}: no rows")
        lacking = [c for c in required if c not in out[0]]
        if lacking:
            raise MissingInput(f"{name}: missing columns {lacking}")
        broken = next((i for i, r in enumerate(out, 2) if None in r or None in r.values()), None)
        if broken:
            raise InvalidInput(f"{name}: row {broken} has another number of fields than the header")
        return out

    @staticmethod
    def unique(name: str, rows: list[dict], key: tuple[str, ...]) -> None:
        seen = set()
        for r in rows:
            k = tuple(r[c] for c in key)
            if k in seen:
                raise InvalidInput(f"{name}: duplicate row {'|'.join(k)}")
            seen.add(k)

    def json(self, name: str):
        return json.loads(self._bytes(name).decode("utf-8"))

    def jsonl(self, name: str) -> list[dict]:
        return [json.loads(line) for line in self._bytes(name).decode("utf-8").splitlines() if line.strip()]


def write_csv(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        w.writeheader()
        w.writerows(rows)


def write_json(path: Path, obj) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=2, ensure_ascii=False, sort_keys=False) + "\n", encoding="utf-8")
