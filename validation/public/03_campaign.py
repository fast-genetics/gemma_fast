#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-or-later
"""The public campaign: every case of cases.tsv run by GEMMA 0.98.5 and by gemma_fast, timed.

    python3 validation/public/03_campaign.py [--work DIR] [--programs gemma,exact,default]
            [--lanes 3] [--only REGEX] [--cases FILE]

Programs (each has its own directory DIR/runs/<program>, in which its cases run in the
order of the table, so that a later case reads output/<earlier case>.* of the same program,
as a user chains the steps):

    gemma      the pinned original, one thread, Haswell kernels (GEMMA=/path/to/gemma-0.98.5)
    exact      gemma_fast -exact (GEMMA_FAST_EXACT=1), one thread
    default    gemma_fast, one thread
    exact4, default4    the same on four threads
    routes     gemma_fast on four threads with GEMMA_FAST_TEST_ROUTES=1: its standard error
               counts, for the tests of one trait, the SNPs that the default mode computed
               by GEMMA's own route, and why (not part of the benchmark)

Programs on one thread run side by side, one lane each (--lanes at once, default 3: on four
cores a core stays free); a program on four threads runs alone, after the others.
GEMMA_FAST=/path/to/gemma_fast (default target/release/gemma_fast of this repository).

A case of the kind `batch` is the tests of one trait for many phenotype columns: gemma_fast
runs it as `gemma_fast batch ... --traits A-B`, GEMMA as one run per column (`-n C -o
<case>_C`), whose times are added and whose largest peak memory is taken.

Every run is recorded in DIR/runs/<program>/times.tsv: wall seconds, CPU seconds (user plus
system) and peak resident memory, from the rusage the kernel gives for the process when it
ends, and its exit status. Standard output and error are kept as <case>.stdout and
<case>.stderr beside output/. A case that is already in times.tsv is not run again.
04_compare.py compares the results.
"""
import argparse, hashlib, os, re, subprocess, sys, threading, time

HERE = os.path.dirname(os.path.abspath(__file__))
GEMMA_SHA256 = "ad3f3f43a2f8a1c00e71fae8f43676614170e06c99fc766a947acfe45605969b"
PROGRAMS = {
    "gemma": (1, None),
    "exact": (1, {"GEMMA_FAST_EXACT": "1"}),
    "default": (1, {}),
    "exact4": (4, {"GEMMA_FAST_EXACT": "1"}),
    "default4": (4, {}),
    "routes": (4, {"GEMMA_FAST_TEST_ROUTES": "1"}),
}

def read_cases(path):
    cases = []
    for line in open(path):
        if not line.strip() or line.startswith("#"): continue
        f = line.rstrip("\n").split("\t")
        if f[0] == "case": continue
        cases.append(dict(case=f[0], data=f[1], kind=f[2], gemma=f[3], args=f[4].split()))
    return cases

def timed(cmd, cwd, env, out, err):
    """Run cmd; wall seconds, CPU seconds, peak MB and exit status of that one process."""
    with open(out, "wb") as o, open(err, "wb") as e:
        t0 = time.time()
        p = subprocess.Popen(cmd, cwd=cwd, env=env, stdout=o, stderr=e, stdin=subprocess.DEVNULL)
        _, status, ru = os.wait4(p.pid, 0)
        wall = time.time() - t0
    p.returncode = 0  # reaped above
    code = os.waitstatus_to_exitcode(status)
    if code < 0: code = 128 - code  # died of a signal: what a shell reports
    return wall, ru.ru_utime + ru.ru_stime, ru.ru_maxrss / 1024.0, code

def traits_of(spec):
    cols = []
    for part in spec.split(","):
        a, _, b = part.partition("-")
        cols.extend(range(int(a), int(b or a) + 1))
    return cols

def lane(program, cases, work, gemma, gemma_fast, lock):
    threads, extra = PROGRAMS[program]
    d = os.path.join(work, "runs", program)
    os.makedirs(os.path.join(d, "output"), exist_ok=True)
    if not os.path.islink(os.path.join(d, "data")): os.symlink(os.path.join("..", "..", "data"), os.path.join(d, "data"))
    table = os.path.join(d, "times.tsv")
    done = set()
    if os.path.exists(table):
        done = {l.split("\t")[0] for l in open(table)}
    else:
        open(table, "w").write("case\tprogram\tthreads\truns\twall_s\tcpu_s\tpeak_mb\tstatus\n")
    env = dict(os.environ)
    for k in [k for k in env if k.startswith("GEMMA_FAST_")]: env.pop(k)
    if program == "gemma":
        env.update(OPENBLAS_CORETYPE="Haswell", OPENBLAS_NUM_THREADS="1")
        head = ["env", "--default-signal=INT", gemma]
    else:
        env.update(extra); env["GEMMA_FAST_THREADS"] = str(threads)
        head = [gemma_fast]
    for c in cases:
        name = c["case"]
        if name in done: continue
        if program == "gemma" and c["gemma"] == "skip": continue
        out, err = os.path.join(d, name + ".stdout"), os.path.join(d, name + ".stderr")
        if c["kind"] == "batch" and program == "gemma":
            i = c["args"].index("--traits")
            cols, rest = traits_of(c["args"][i + 1]), c["args"][:i] + c["args"][i + 2:]
            wall = cpu = peak = 0.0; status = 0
            for col in cols:
                job = "%s_%d" % (name, col)
                # the command line that the job's log of `gemma_fast batch` names
                w, u, m, s = timed(head + rest + ["-outdir", "output", "-n", str(col), "-o", job], d, env,
                                   os.path.join(d, job + ".stdout"), os.path.join(d, job + ".stderr"))
                open(os.path.join(d, job + ".status"), "w").write("%d\n" % s)
                wall += w; cpu += u; peak = max(peak, m); status = max(status, s)
            runs = len(cols)
        else:
            cmd = head + (["batch"] if c["kind"] == "batch" else []) + c["args"] + ["-outdir", "output", "-o", name]
            wall, cpu, peak, status = timed(cmd, d, env, out, err)
            runs = 1
        line = "%s\t%s\t%d\t%d\t%.2f\t%.2f\t%.0f\t%d\n" % (name, program, threads, runs, wall, cpu, peak, status)
        with open(table, "a") as f: f.write(line)
        with lock: sys.stderr.write(line); sys.stderr.flush()

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--work", default=os.environ.get("GEMMA_FAST_PUBLIC", os.path.expanduser("~/.cache/gemma_fast/public")))
    ap.add_argument("--programs", default="gemma,exact,default,default4")
    ap.add_argument("--lanes", type=int, default=3)
    ap.add_argument("--only", default="")
    ap.add_argument("--cases", default=os.path.join(HERE, "cases.tsv"))
    a = ap.parse_args()
    programs = a.programs.split(",")
    gemma = os.path.abspath(os.environ.get("GEMMA", ""))
    gemma_fast = os.path.abspath(os.environ.get("GEMMA_FAST", os.path.join(HERE, "..", "..", "target", "release", "gemma_fast")))
    if "gemma" in programs:
        if hashlib.sha256(open(gemma, "rb").read()).hexdigest() != GEMMA_SHA256:
            sys.exit("GEMMA must name the static executable of GEMMA 0.98.5 (SHA-256 %s)" % GEMMA_SHA256)
    cases = [c for c in read_cases(a.cases) if re.search(a.only, c["case"])]
    lock = threading.Lock()
    single = [p for p in programs if PROGRAMS[p][0] == 1]
    multi = [p for p in programs if PROGRAMS[p][0] > 1]
    for i in range(0, len(single), a.lanes):
        ts = [threading.Thread(target=lane, args=(p, cases, a.work, gemma, gemma_fast, lock)) for p in single[i:i + a.lanes]]
        for t in ts: t.start()
        for t in ts: t.join()
    for p in multi: lane(p, cases, a.work, gemma, gemma_fast, lock)

if __name__ == "__main__": main()
