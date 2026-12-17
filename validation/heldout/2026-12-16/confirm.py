"""Reconstruct the audit table from the saved 0.1.0 runs and verify their full contents."""
import csv
import hashlib
import json
from pathlib import Path
import re
import sys

import check
from check import no_clock
from helpers import files, load, norm, sha


def output_digest(batch, outputs):
    """Hash all of a 0.1.0 run, including content beyond each first difference."""
    comparable = no_clock(outputs, batch)
    return {p: hashlib.sha256(norm(p, data)).hexdigest() for p, data in comparable.items()}


def aggregate(records):
    return hashlib.sha256(json.dumps(records, sort_keys=True).encode()).hexdigest()


def position(diff):
    """First differing file and one-based byte, line and column."""
    if not diff:
        return "-"
    name, detail = next(iter(diff.items()))
    m = re.match(r"byte (\d+) \(line (\d+), column (\d+)\)", detail)
    return name + " " + (":".join(m.groups()) if m else detail)


if __name__ == "__main__":
    if not __debug__:
        sys.exit("Use Python with assertions enabled")
    assert sha("manifest.json") == check.MANIFEST
    check.manifest = m = load("manifest.json")
    check.verify_first(m)
    # Only the last column (the reviewer's assessment) is manual.
    with (check.HERE / "results/audit.tsv").open() as source:
        table = csv.reader(source, delimiter="\t")
        labels = next(table)
        saved = list(table)
    notes = {r[1]: r[-1] for r in saved}
    records = {}
    rows = []
    for name, batch in check.pairs(m):
        x, y = (files(Path(mode) / name) for mode in ("exact", "default"))
        records[name] = [output_digest(batch, f) for f in (x, y)]
        audit = check.score(batch, name, no_clock(x, batch), check.header(no_clock(y, batch)))
        if any(audit.values()) or batch:
            ref = batch["expected_exit"] if batch else m["calls"][name]["exit"]
            rows.append([
                "batch" if batch else "single", name, str(ref),
                str(int(x["exit"])), str(int(y["exit"])), position(audit["exact"]),
                position(audit["default_vs_exact"]), position(audit["default_vs_gemma"]),
                notes.get(name, ""),
            ])
    assert aggregate(records) == "976b88ad33cc8f47ad569c67d9c10e5be56e6b8531a14a649384410867be420d"
    assert rows == saved, "0.1.0 audit differs"
    with Path("audit.tsv").open("w") as out:
        csv.writer(out, delimiter="\t", lineterminator="\n").writerows([labels, *rows])
    print("Verified both modes for", len(records), "calls and batches and checked", len(rows), "audit rows.")
