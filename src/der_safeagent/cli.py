"""Command line: ``python -m der_safeagent {demo,simulate,verify,replay}``."""
from __future__ import annotations

import argparse
import os
import re
import sys
import traceback
from pathlib import Path

from . import __version__
from .evaluation.tables import InvalidInput, MissingInput, write_json

EQUAL, DIFFERENT, UNUSABLE = 0, 1, 2                      # 1: only after a completed comparison; 2: an input or an optional package is missing or unusable, nothing was compared, or the command failed
THREAD_SETTINGS = ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS")


def _demo(args) -> int:
    from .demo import describe, run_demo
    print(describe(run_demo(args.output, args.input)))
    print(f"written: {Path(args.output) / 'demo.json'}")
    return EQUAL


def _simulate(args) -> int:
    from .simulate import describe, simulate
    print(describe(simulate(args.settings, args.output, args.data)))
    print(f"written: {Path(args.output) / 'simulate.json'}")
    return EQUAL


def _verify(args) -> int:
    from .evaluation.verify import verify
    r = verify(args.output, args.data, args.sections, args.reference, args.integrity_only)
    v, f = r["printed_values"], r["data_files"]
    print(f"1. file integrity: {f['status']}; {f['files'] - len(f['changed'])} of {f['files']} files as released" + (f"; changed: {', '.join(f['changed'])}" if f["changed"] else ""))
    if not args.integrity_only:
        print(f"2. recomputation from the rows: {v['status']}; {v['equal']} of {v['compared']} printed values equal at the printed precision")
        for d in v["different"][:20]:
            print(f"  different: {d['exhibit']}, {' / '.join(x for x in (d['group'], d['row'], d['column']) if x)}: printed {d['printed']}, recomputed {d['recomputed']}")
    print(f"written: {Path(args.output) / 'verify.json'}")
    if not args.integrity_only and not v["compared"]:
        print("error: no printed value belongs to the chosen sections; nothing was compared", file=sys.stderr)
        return UNUSABLE
    return EQUAL if r["status"] == "equal" else DIFFERENT


def _replay(args) -> int:
    from .evaluation.replay import ON_REQUEST, PARTS, Options, replay
    from .evaluation.tables import write_csv
    names = list(dict.fromkeys(p for part in args.part for p in ([x for x in PARTS if x not in ON_REQUEST] if part == "all" else [part])))
    out = replay(names, Options(args.workers, args.limit, args.data, args.feeders))
    output, n, empty = Path(args.output), 0, []
    for name, r in out.items():
        rows = r.pop("rows")
        if rows:
            r["rows_file"] = "rows/" + re.sub(r"[^a-z0-9]+", "_", name.lower()).strip("_") + ".csv"
            write_csv(output / r["rows_file"], rows)
        n += len(r["differences"])
        empty += [name] * (not r["compared"])
        left = f"; {r['stored_not_run']} stored rows not run" if r.get("stored_not_run") else ""
        print(f"{name}: {r['compared']} compared, {len(r['differences'])} different{left}")
        for d in r["differences"][:5]:
            print(f"  {d['row']} {d['field']}: stored {d['stored']}, replayed {d['replayed']}")
    if not out:
        raise InvalidInput("replay produced no comparisons")
    write_json(output / "replay.json", {"package_version": __version__, "parts": names, "limit": args.limit, "status": "different" if n else "nothing compared" if empty else "equal", "results": out})
    print(f"written: {output / 'replay.json'} and the replayed rows in {output / 'rows'}")
    if empty:
        print(f"error: nothing was compared for: {', '.join(empty)}", file=sys.stderr)
    return DIFFERENT if n else UNUSABLE if empty else EQUAL


def parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="der-safeagent", description="Deterministic action policy, record review and operator controls for DER incident response: example, recomputation and replay.")
    p.add_argument("--version", action="version", version=__version__)
    sub = p.add_subparsers(dest="command", required=True)
    d = sub.add_parser("demo", help="run eight small synthetic scenes through the library")
    d.add_argument("--output", required=True, help="new or empty output directory")
    d.add_argument("--input", help="scene file; default: the example in the package")
    d.set_defaults(run=_demo)
    s = sub.add_parser("simulate", help="run one simulated experiment from a settings file (see configs/)")
    s.add_argument("settings", help="settings file (JSON)")
    s.add_argument("--output", required=True, help="new or empty output directory")
    s.add_argument("--data", help="directory with the data files; default: the package data")
    s.set_defaults(run=_simulate)
    v = sub.add_parser("verify", help="check the released files (SHA-256) and, separately, recompute the reported results from their rows")
    v.add_argument("--output", required=True, help="new or empty output directory")
    v.add_argument("--data", help="directory with the data files; default: the package data")
    v.add_argument("--reference", help="CSV file with printed values; default: the list in the package")
    from .evaluation.verify import SECTIONS
    v.add_argument("--sections", nargs="+", choices=list(SECTIONS), metavar="SECTION", help="only these sections: " + ", ".join(SECTIONS))
    v.add_argument("--integrity-only", action="store_true", help="compare the SHA-256 of the data files only; recompute nothing")
    v.set_defaults(run=_verify)
    r = sub.add_parser("replay", help="run experiments again from their released inputs and compare every row, by id and field")
    from .evaluation.replay import PARTS
    r.add_argument("part", nargs="+", choices=[*PARTS, "all"], metavar="PART", help="one or more of: " + ", ".join([*PARTS, "all"]) + " (all: every part except powerflow)")
    r.add_argument("--output", required=True, help="new or empty output directory")
    r.add_argument("--data", help="directory with the data files; default: the package data")
    r.add_argument("--workers", type=int, help="worker processes; default: one less than the available processors")
    r.add_argument("--limit", type=int, help="first N inputs for gate, loops, branches, devices, reading and powerflow; cases, policy, controls and renewal always run in full")
    r.add_argument("--feeders", help="folder with the OpenDSS files of the IEEE 13- and 34-node test feeders (part powerflow only)")
    r.set_defaults(run=_replay)
    return p


def main(argv: list[str] | None = None) -> int:
    for name in THREAD_SETTINGS:  # one thread per process, because the worker processes share the processors; read when numpy is loaded
        os.environ.setdefault(name, "1")
    args = parser().parse_args(argv)
    try:
        if args.command == "verify" and args.integrity_only and (args.sections or args.reference):
            raise InvalidInput("--integrity-only cannot be combined with --sections or --reference")
        if args.command == "replay":
            if any(n is not None and n < 1 for n in (args.workers, args.limit)):
                raise InvalidInput("--limit and --workers must be at least 1")
            if "powerflow" in args.part and not args.feeders:
                raise MissingInput("replay powerflow requires --feeders DIR")
            if args.feeders and "powerflow" not in args.part:
                raise InvalidInput("--feeders requires the explicit powerflow part, even with all")
        # Mixing two runs can leave stale rows, especially after --sections or --limit.
        output = Path(args.output)
        if output.is_symlink() or (output.exists() and (not output.is_dir() or any(output.iterdir()))):
            raise InvalidInput(f"choose a new or empty output directory: {output}")
        return args.run(args)
    except (MissingInput, InvalidInput, ImportError, OSError, KeyError, ValueError) as e:
        print(f"error: {type(e).__name__}: {e}", file=sys.stderr)
        return UNUSABLE
    except Exception:                                     # a failure of the program is not the finding 'different'
        traceback.print_exc()
        return UNUSABLE
