#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-or-later
"""Recount a full compare.py report without changing the frozen script or its manifest.

    python3 -I summary.py results/compare_exact2.txt

An OK in the old output only means that the call passed its own rule in common.py.
For an unlisted option the report does not say which of the two routes passed.
"""
from collections import Counter
import json
from pathlib import Path
import sys


def main(report):
    calls = json.loads(Path(__file__).with_name("calls.json").read_text())
    outcomes = {}
    for line in Path(report).read_text().splitlines():
        if line.startswith("#"): continue
        name, status, _ = line.split("\t", 2)
        if name in outcomes or status not in ("OK", "DIFF"):
            sys.exit("invalid or duplicate result for " + name)
        outcomes[name] = status
    if set(outcomes) != {c["name"] for c in calls}:
        sys.exit("expected one result per call in calls.json")

    counts = Counter()
    for c in calls:
        group = ("refusal required, no GEMMA run" if c["skip_orig"] else
                 "GEMMA match or refusal allowed" if c["kind"] == "unlisted" else
                 "GEMMA match required")
        counts[group, outcomes[c["name"]]] += 1
    print("rule\tpassed\tfailed")
    for group in sorted({g for g, status in counts}):
        print(group, counts[group, "OK"], counts[group, "DIFF"], sep="\t")
    bad = sum(v == "DIFF" for v in outcomes.values())
    print("total", len(calls) - bad, bad, sep="\t")
    return int(bad != 0)


if __name__ == "__main__":
    if len(sys.argv) != 2: sys.exit(__doc__)
    sys.exit(main(sys.argv[1]))
