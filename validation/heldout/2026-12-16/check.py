"""Replay a candidate against GEMMA and the first run. Never replace the first run."""
import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import csv
import io
import json
import os
from pathlib import Path
import re
import resource
from threading import Lock

import verdict
from audit import header
from helpers import differences, expected, files, load, sha

HERE = Path(__file__).resolve().parent
MANIFEST = "16499d6a1d330f2715847c09ebd4afb3f6870f85ff7903c0a806b7ef855e296c"
FIRST = "8f8514e613a6adaa614fdf6ccea31440b95feb01b5c5566eb508f4d7186d38f0"


def pairs(m):
    for name in m["case_order"]:
        yield name, None
    for batch in m["batches"]:
        yield batch["name"], batch


def no_clock(outputs, batch):
    if not batch:
        return outputs
    # The last line of the batch report ends in the elapsed wall time.
    stderr = re.sub(rb" \([0-9.]+ s\)\n\Z", b"\n", outputs["stderr"])
    return dict(outputs, stderr=stderr)


def score(batch, name, exact, default):
    if batch:
        def compare(outputs, mode):
            return verdict.batchdiff(manifest, batch, outputs, mode)
    else:
        original = expected(name)

        def compare(outputs, mode):
            return differences(original, outputs, mode)
    return {
        "exact": compare(exact, False),
        "default_vs_gemma": compare(default, True),
        "default_vs_exact": differences(exact, default, True),
    }


def verify_first(m):
    """Use the frozen checker on the saved 0.1.0 files before testing the new binary."""
    verdict.validate(m)
    frozen = HERE / "results/first.json"
    assert sha(frozen) == FIRST
    first = load(frozen)
    assert set(first["calls"]) == set(m["calls"]) == set(m["case_order"])
    assert set(first["batch"]) == {b["name"] for b in m["batches"]}
    for name, batch in pairs(m):
        x, y = files(Path("exact") / name), files(Path("default") / name)
        old = first["batch" if batch else "calls"][name]
        actual = score(batch, name, x, y)
        if batch:
            # When rerunning 0.1.0 its two elapsed times may newly agree or disagree.
            assert no_clock(x, batch)["stderr"] == no_clock(y, batch)["stderr"], name
            for item in (old, actual):
                item["default_vs_exact"].pop("stderr", None)
        assert actual == old, name
    print("Verified the frozen GEMMA answers and the first comparison.", flush=True)


def run(m, binary, out, digest):
    out.mkdir()
    (out / "binary.sha256").write_text(digest + "\n")
    (out / "data").symlink_to(Path("data").resolve(), target_is_directory=True)
    (out / "gemma_fast").symlink_to(binary)
    for mode in ("exact", "default"):
        (out / mode).mkdir()
    tasks = [(name, batch or m["calls"][name], bool(batch)) for name, batch in pairs(m)]

    def cost(task):
        if task[2]:
            return 0
        return sum(float(t) for p, data in expected(task[0]).items() if p.endswith(".log.txt")
                   for t in re.findall(rb"total computation time = (\S+)", data))

    tasks.sort(key=cost, reverse=True)
    resource.setrlimit(resource.RLIMIT_CORE, (0, 0))
    verdict.lock = Lock()
    before = Path.cwd()
    try:
        os.chdir(out)
        with ThreadPoolExecutor(2) as pool:
            list(pool.map(verdict.execute, tasks))
    finally:
        os.chdir(before)


def check_rows(batch, actual):
    """Compare ns_test with association rows independently of GEMMA's log count."""
    table = actual["output/" + batch["name"] + ".jobs.tsv"]
    rows = list(csv.DictReader(io.StringIO(table.decode()), delimiter="\t"))
    assert len(rows) == len(batch["slots"])
    counts = {}
    for job in rows:
        if job["exit"] == "0":
            key = job["job_id"]
            data = actual["output/" + key + ".assoc.txt"]
            counts[key] = [int(job["ns_test"]), len(data.splitlines()) - 1]
    return counts


def report(m, out):
    details = {}
    problems = []
    for name, batch in pairs(m):
        current = {mode: files(out / mode / name) for mode in ("exact", "default")}
        for mode, outputs in current.items():
            assert {"exit", "stdout", "stderr"} <= outputs.keys(), (name, mode)
            assert int(outputs["exit"]) != 124, ("timeout", name, mode)
        x, y = current["exact"], current["default"]
        # Retain the frozen comparison as well as the separate audit of the mode line.
        audit = score(batch, name, no_clock(x, batch), header(no_clock(y, batch)))
        item = {"raw": score(batch, name, x, y), "audit": audit, "changes": {}}
        for mode, outputs in current.items():
            old = files(Path(mode) / name)
            # Compare the complete mode line and notices here, too.
            change = differences(no_clock(old, batch), no_clock(outputs, batch))
            if change:
                item["changes"][mode] = change
            if batch:
                counts = check_rows(batch, outputs)
                item[mode + "_counts"] = counts
                for key, (declared, rows) in counts.items():
                    if declared != rows:
                        problems.append((mode, key, declared, rows))
        details[name] = item
    (out / "comparisons.json").write_text(json.dumps(details, indent=1) + "\n")
    for kind, names in [("calls", m["case_order"]), ("batch", [b["name"] for b in m["batches"]])]:
        print(kind, len(names))
        for table in ("raw", "audit", "changes"):
            counts = Counter(key for name in names for key, diff in details[name][table].items() if diff)
            print(" ", table, dict(counts))
        print("  changed cases", [n for n in names if details[n]["changes"]])
    print("Batch ns_test mismatches", problems)
    if problems:
        raise SystemExit("incorrect job table counts")
    if any(v["changes"] for v in details.values()):
        raise SystemExit("Changes from 0.1.0 require inspection. See comparisons.json.")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("baseline", type=Path, help="frozen working directory with GEMMA and 0.1.0 outputs")
    p.add_argument("binary", type=Path, help="candidate executable")
    p.add_argument("out", type=Path, help="new candidate output directory")
    p.add_argument("--compare-only", action="store_true", help="check an existing candidate output directory")
    args = p.parse_args()
    if not __debug__:
        p.error("Use Python with assertions enabled")
    binary = args.binary.resolve(strict=True)
    out = args.out.resolve()
    os.chdir(args.baseline)
    assert sha("manifest.json") == MANIFEST
    manifest = load("manifest.json")
    for script in ("helpers.py", "verdict.py"):
        assert sha(HERE / script) == manifest["scripts"][script]
    verify_first(manifest)
    digest = sha(binary)
    print("Candidate SHA-256", digest, flush=True)
    if not args.compare_only:
        run(manifest, binary, out, digest)
    assert (out / "binary.sha256").read_text().strip() == digest == sha(binary)
    verdict.validate(manifest)
    report(manifest, out)
