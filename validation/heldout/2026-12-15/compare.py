#!/usr/bin/env python3
"""Compare a run of the tool with expected/ by the rules of common.py.

  python3 -I compare.py SET_DIR EXPECTED_DIR RUN_DIR [--only a,b]

Prints one line per call: OK, or DIFF with the first difference (file, byte offset, line and
column, both sides' line), and a summary by kind. Exit status 0 when every call is OK."""
import json, os, re, sys, collections
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import norm_log, is_log

setd, exp, run = sys.argv[1:4]
only = set()
if len(sys.argv) > 5 and sys.argv[4] == "--only": only = set(sys.argv[5].split(","))
calls = json.load(open(os.path.join(setd, "calls.json")))

def first_diff(a: bytes, b: bytes, label):
    if a == b: return None
    n = min(len(a), len(b)); i = 0
    while i < n and a[i] == b[i]: i += 1
    line = a[:i].count(b"\n") + 1; col = i - (a.rfind(b"\n", 0, i) + 1) + 1
    la = a.split(b"\n")[line - 1][:200] if line - 1 < len(a.split(b"\n")) else b"<end>"
    lb = b.split(b"\n")[line - 1][:200] if line - 1 < len(b.split(b"\n")) else b"<end>"
    return f"{label}: byte {i} (line {line}, col {col}; lengths {len(a)} vs {len(b)}); expected {la!r} got {lb!r}"

def read(p):
    with open(p, "rb") as f: return f.read()

def written(case):
    out = []
    for root, dirs, files in os.walk(case):
        dirs[:] = [d for d in dirs if not os.path.islink(os.path.join(root, d))]
        if root == case: continue
        for f in files:
            p = os.path.join(root, f)
            if not os.path.islink(p): out.append(os.path.relpath(p, case))
    return sorted(out)

def has_line(case, pattern):
    for f in ("stdout.bin", "stderr.bin"):
        p = os.path.join(case, f)
        if os.path.exists(p) and re.search(pattern, read(p), re.M): return True
    return False

def status(case):
    p = os.path.join(case, "status")
    return read(p).decode().strip() if os.path.exists(p) else "<none>"

def plain(c, e, case):
    d = first_diff(read(os.path.join(e, "status")), read(os.path.join(case, "status")), "status")
    if d: return d
    for f in ("stdout.bin", "stderr.bin"):
        d = first_diff(read(os.path.join(e, f)), read(os.path.join(case, f)), f)
        if d: return d
    ef = sorted(os.path.relpath(os.path.join(r, f), os.path.join(e, "files")) for r, _, fs in os.walk(os.path.join(e, "files")) for f in fs) if os.path.isdir(os.path.join(e, "files")) else []
    gf = written(case)
    if ef != gf: return f"files: expected {ef} got {gf}"
    for rel in ef:
        a = read(os.path.join(e, "files", rel)); b = read(os.path.join(case, rel))
        if is_log(rel): b = norm_log(b)
        d = first_diff(a, b, rel)
        if d: return d
    return None

def batch(c, e, case):
    args = c["args"]; outdir = args[args.index("-outdir") + 1] if "-outdir" in args else "output"
    d = first_diff(read(os.path.join(e, "status")), read(os.path.join(case, "status")), "status")
    if d: return d
    rows = [l.split("\t") for l in read(os.path.join(e, "jobs_expected.tsv")).decode().splitlines()]
    tab = os.path.join(case, read(os.path.join(e, "jobs_table_path")).decode().strip())
    if not os.path.exists(tab): return f"no table {tab}"
    got = [l.split("\t") for l in read(tab).decode().splitlines()]
    hdr = got[0]
    try: ix = {k: hdr.index(k) for k in rows[0]}
    except ValueError as x: return f"jobs table header {hdr}: {x}"
    if len(got) - 1 != len(rows) - 1: return f"jobs table: {len(got) - 1} rows, expected {len(rows) - 1}"
    for er, gr in zip(rows[1:], got[1:]):
        for k, v in zip(rows[0], er):
            if k in ("ni_test", "n_cvt", "ns_test") and er[2] != "ok": continue
            if gr[ix[k]] != v: return f"jobs table, job {er[0]}, column {k}: expected {v!r} got {gr[ix[k]]!r}"
    for er in rows[1:]:
        for ext in ("assoc.txt", "log.txt"):
            p = os.path.join(case, outdir, f"{er[0]}.{ext}")
            q = os.path.join(e, outdir, f"{er[0]}.{ext}")
            if er[2] != "ok":
                if os.path.exists(p): return f"job {er[0]} stopped in GEMMA but {ext} exists"
                continue
            if not os.path.exists(p): return f"job {er[0]}: no {ext}"
            b = read(p)
            if ext == "log.txt": b = norm_log(b, program_word=True)
            d = first_diff(read(q), b, f"{er[0]}.{ext}")
            if d: return d
    return None

def judge(c, k, e, case):
    if not os.path.isdir(case): return "not run"
    if k == "notported":
        opt = next(a for a in c["args"] if a in ("-bslmm", "-vc", "-gxe", "-predict", "-debug"))
        ok = status(case) == "2" and has_line(case, rb"^gemma_fast: the option " + re.escape(opt.encode()) + rb" of GEMMA is not ported")
        return None if ok else f"expected status 2 and the not-ported line for {opt}; status {status(case)}"
    if k == "undefined":
        ok = status(case) == "2" and has_line(case, rb"^gemma_fast:")
        return None if ok else f"expected status 2 and a gemma_fast: line; status {status(case)}"
    if k == "batch": return batch(c, e, case)
    if k == "unlisted":
        r = plain(c, e, case)
        if r and status(case) == "2" and has_line(case, rb"^gemma_fast:"): return None
        return r
    return plain(c, e, case)

res = collections.defaultdict(lambda: [0, 0]); bad = 0
for c in calls:
    if only and c["name"] not in only: continue
    e = os.path.join(exp, c["name"]); case = os.path.join(run, "cases", c["name"])
    k = c["kind"]
    try:
        r = judge(c, k, e, case)
    except Exception as x:
        r = f"comparison could not be made: {type(x).__name__}: {x}"
    res[k][0 if r is None else 1] += 1
    if r is not None: bad += 1
    print(f"{c['name']}\t{'OK' if r is None else 'DIFF'}\t{r or ''}")
print("# kind\tidentical\tdiffering")
for k, (o, d) in sorted(res.items()): print(f"# {k}\t{o}\t{d}")
print(f"# total\t{sum(v[0] for v in res.values())}\t{bad}")
sys.exit(1 if bad else 0)

