#!/usr/bin/env python3
"""Phase 2 aid (not part of the fixed set): describe every difference between the default-mode
run and the expected files, so that each can be classified by hand.

  python3 -I classify_default.py SET_DIR EXPECTED_DIR RUN_DIR > out.tsv

Per call: status, stdout and stderr (stderr with the tool's 'gemma_fast: <name>:' lines set
apart), every file: logs without the tool's '## gemma_fast ' lines, numeric tables column by
column (largest relative difference, nan pattern, rows)."""
import json, math, os, re, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import norm_log, is_log

setd, exp, run = sys.argv[1:4]
calls = json.load(open(os.path.join(setd, "calls.json")))

def rd(p):
    with open(p, "rb") as f: return f.read()

def num(s):
    try: return float(s)
    except ValueError: return None

def table_diff(a, b):
    la, lb = a.decode().split("\n"), b.decode().split("\n")
    if len(la) != len(lb): return f"rows {len(la)} vs {len(lb)}"
    hdr = la[0].split("\t") if "\t" in la[0] else None
    worst = {}; nanpat = 0; textdiff = 0; ndiff = 0; maxabs = 0.0
    for x, y in zip(la, lb):
        if x == y: continue
        fx, fy = x.split("\t") if "\t" in x else x.split(), y.split("\t") if "\t" in y else y.split()
        if len(fx) != len(fy): return f"fields differ: {x[:120]!r} vs {y[:120]!r}"
        for j, (u, v) in enumerate(zip(fx, fy)):
            if u == v: continue
            nu, nv = num(u), num(v)
            if nu is None or nv is None: textdiff += 1; continue
            if math.isnan(nu) != math.isnan(nv): nanpat += 1; continue
            ndiff += 1
            r = abs(nu - nv) / max(abs(nu), abs(nv), 1e-300)
            maxabs = max(maxabs, abs(nu - nv))
            name = hdr[j] if hdr and j < len(hdr) else str(j)
            worst[name] = max(worst.get(name, 0.0), r)
    w = ",".join(f"{k}:{v:.2g}" for k, v in sorted(worst.items(), key=lambda t: -t[1]))
    return f"numbers {ndiff} (maxabs {maxabs:.2g}) rel[{w}] nanpattern {nanpat} text {textdiff}"

def log_diff(a, b):
    lb = [l for l in b.split(b"\n") if not l.startswith(b"## gemma_fast ")]
    b2 = b"\n".join(lb)
    if a == b2: return None
    la, lb = a.split(b"\n"), b2.split(b"\n")
    out = []
    for x, y in zip(la, lb):
        if x != y: out.append(f"{x.decode()[:90]!r}->{y.decode()[:90]!r}")
    if len(la) != len(lb): out.append(f"lines {len(la)} vs {len(lb)}")
    return " | ".join(out[:4])

def gf_lines(b):
    return [l for l in b.split(b"\n") if l.startswith(b"## gemma_fast ") and not l.startswith(b"## gemma_fast mode")]

for c in calls:
    e = os.path.join(exp, c["name"]); case = os.path.join(run, "cases", c["name"])
    if c["kind"] in ("notported", "undefined") or c["skip_orig"]: continue
    notes = []
    if c["kind"] == "batch":
        args = c["args"]; od = args[args.index("-outdir") + 1] if "-outdir" in args else "output"
        for j in c["jobs"]:
            for ext in ("assoc.txt", "log.txt"):
                q = os.path.join(e, od, f"{j['job_id']}.{ext}"); p = os.path.join(case, od, f"{j['job_id']}.{ext}")
                if not os.path.exists(q):
                    if os.path.exists(p): notes.append(f"{j['job_id']}.{ext} exists, GEMMA stopped")
                    continue
                if not os.path.exists(p): notes.append(f"{j['job_id']}.{ext} missing"); continue
                a, b = rd(q), rd(p)
                if ext == "log.txt":
                    notes += [f"{j['job_id']}: {l.decode()[:160]}" for l in gf_lines(b)]
                    d = log_diff(a, norm_log(b, program_word=True))
                else:
                    d = None if a == b else table_diff(a, b)
                if d: notes.append(f"{j['job_id']}.{ext}: {d}")
        print(f"{c['name']}\t{c['kind']}\t" + (" ;; ".join(notes) if notes else "SAME")); continue
    s_e, s_g = rd(os.path.join(e, "status")).strip(), rd(os.path.join(case, "status")).strip()
    if s_e != s_g: notes.append(f"status {s_e.decode()}->{s_g.decode()}")
    if rd(os.path.join(e, "stdout.bin")) != rd(os.path.join(case, "stdout.bin")): notes.append("stdout differs")
    ee, eg = rd(os.path.join(e, "stderr.bin")), rd(os.path.join(case, "stderr.bin"))
    gl = [l for l in eg.split(b"\n") if l.startswith(b"gemma_fast:")]
    eg2 = b"\n".join(l for l in eg.split(b"\n") if not l.startswith(b"gemma_fast:"))
    if gl: notes.append("stderr notes: " + " / ".join(l.decode()[:110] for l in gl))
    if ee != eg2: notes.append("stderr differs beyond gemma_fast lines")
    ef = []
    if os.path.isdir(os.path.join(e, "files")):
        for r_, _, fs in os.walk(os.path.join(e, "files")):
            for f in fs: ef.append(os.path.relpath(os.path.join(r_, f), os.path.join(e, "files")))
    for rel in sorted(ef):
        p = os.path.join(case, rel)
        if not os.path.exists(p): notes.append(f"{rel} missing"); continue
        a, b = rd(os.path.join(e, "files", rel)), rd(p)
        if is_log(rel):
            notes += [l.decode()[:160] for l in gf_lines(b)]
            d = log_diff(a, norm_log(b))
        else:
            d = None if a == b else table_diff(a, b)
        if d: notes.append(f"{rel}: {d}")
    print(f"{c['name']}\t{c['kind']}\t" + (" ;; ".join(notes) if notes else "SAME"))
