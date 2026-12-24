"""Check the external reference feeder layout without executing any DSS file."""
from __future__ import annotations

import argparse
import hashlib
import sys
from pathlib import Path

REDIRECT = "40ef533dfcb22738edb1125b1e15e4a1a5d41b2cca4a2f969f5d955c9784daeb"
FILES = {
    "IEEELineCodes.DSS": "71bc16ef9c6084b9e3bab74fbdf967080b79624683465e1483b787ff160f58b3",
    "13Bus/IEEELineCodes.DSS": REDIRECT,
    "34Bus/IEEELineCodes.DSS": REDIRECT,
    "13Bus/IEEE13Nodeckt.dss": "033ccd4005c6538e9de5b2218e83001802ce14fbc5b6c312896ae8cbc5d4a504",
    "34Bus/ieee34Mod1.dss": "648f12f7f611ccf89bce68aea2142f0225ddcba78e81d16bd02e52e3a4b058f8",
    "13Bus/IEEE13Node_BusXY.csv": "f8dd1528c72f339ebf41bf1355ed64ef12fbe30864fcc839ed5e5e9dc527846e",
}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path, help="IEEETestCases directory containing 13Bus and 34Bus")
    args = parser.parse_args()
    failed = 0
    for name, expected in FILES.items():
        try:
            observed = hashlib.sha256((args.directory / name).read_bytes()).hexdigest()
        except OSError as exc:
            print(f"{name}: {exc}", file=sys.stderr)
            failed += 1
            continue
        if observed != expected:
            print(f"{name}: different SHA-256 ({observed})", file=sys.stderr)
            failed += 1
    print(f"{len(FILES) - failed}/{len(FILES)} reference feeder files match.")
    return int(bool(failed))


if __name__ == "__main__":
    sys.exit(main())
