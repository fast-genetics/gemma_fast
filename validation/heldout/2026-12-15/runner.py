#!/usr/bin/env python3
"""Run a program (GEMMA 0.98.5 or the tool under review) on every call of calls.json.

  python3 -I runner.py --prog EXE --mode orig|exact|default --calls calls.json --in IN_DIR --out RUN_DIR [--only a,b]

Each call runs in RUN_DIR/cases/<name>/ with the symlink in -> IN_DIR and, for every call it
depends on, dep_<call> -> that call's output directory (the chain uses the outputs of the
same program). The program is called through RUN_DIR/gemma (a symlink), as ../../gemma, so that
the command line it logs is the same for every program. Written per call: stdout.bin,
stderr.bin, status (128 + signal for a death by a signal, as a shell reports it), seconds.
mode orig: env --default-signal=INT OPENBLAS_CORETYPE=Haswell OPENBLAS_NUM_THREADS=1, and a
batch call is run as one GEMMA run per job (<options> -n <column> -o <job>).
mode exact: the same environment and GEMMA_FAST_EXACT=1. mode default: without it."""
import argparse, json, os, shutil, subprocess, sys, time

ap = argparse.ArgumentParser()
ap.add_argument("--prog", required=True); ap.add_argument("--mode", required=True, choices=["orig", "exact", "default"])
ap.add_argument("--calls", required=True); ap.add_argument("--in", dest="indir", required=True)
ap.add_argument("--out", required=True); ap.add_argument("--only", default="")
ap.add_argument("--threads", default="")
a = ap.parse_args()
calls = json.load(open(a.calls))
only = set(x for x in a.only.split(",") if x)
run = os.path.abspath(a.out); os.makedirs(os.path.join(run, "cases"), exist_ok=True)
link = os.path.join(run, "gemma")
if os.path.lexists(link): os.remove(link)
os.symlink(os.path.abspath(a.prog), link)

def outdir_of(c):
    args = c["args"]
    return args[args.index("-outdir") + 1] if "-outdir" in args else "output"

by_name = {c["name"]: c for c in calls}
env = {"PATH": "/usr/bin:/bin", "LANG": "C", "LC_ALL": "C", "OPENBLAS_CORETYPE": "Haswell", "OPENBLAS_NUM_THREADS": "1"}
if a.mode == "exact": env["GEMMA_FAST_EXACT"] = "1"
if a.threads: env["GEMMA_FAST_THREADS"] = a.threads

def run_one(argv, case, tag=""):
    t0 = time.time()
    with open(os.path.join(case, f"stdout{tag}.bin"), "wb") as so, open(os.path.join(case, f"stderr{tag}.bin"), "wb") as se:
        p = subprocess.run(["env", "--default-signal=INT"] + argv, cwd=case, env=env, stdout=so, stderr=se, stdin=subprocess.DEVNULL, timeout=3600)
    st = p.returncode if p.returncode >= 0 else 128 - p.returncode
    open(os.path.join(case, f"status{tag}"), "w").write(f"{st}\n")
    return st, time.time() - t0

for c in calls:
    if only and c["name"] not in only: continue
    case = os.path.join(run, "cases", c["name"])
    if os.path.lexists(case): shutil.rmtree(case)
    os.makedirs(case)
    if a.mode == "orig" and c["skip_orig"]:
        open(os.path.join(case, "skipped"), "w").write("not run with the original\n"); continue
    os.symlink(os.path.abspath(a.indir), os.path.join(case, "in"))
    for d in c["deps"]:
        os.symlink(os.path.join("..", d, outdir_of(by_name[d])), os.path.join(case, "dep_" + d))
    argv0 = "../../gemma"
    if c["kind"] == "batch" and a.mode == "orig":
        total = 0.0; sts = []
        for j in c["jobs"]:
            st, sec = run_one([argv0] + j["args"], case, tag="." + j["job_id"]); total += sec; sts.append(st)
        open(os.path.join(case, "status"), "w").write("batch-orig\n")
        open(os.path.join(case, "seconds"), "w").write(f"{total:.2f}\n")
        print(f"{c['name']}\tjobs {sts}\t{total:.1f}s", flush=True)
        continue
    st, sec = run_one([argv0] + c["args"], case)
    open(os.path.join(case, "seconds"), "w").write(f"{sec:.2f}\n")
    print(f"{c['name']}\t{st}\t{sec:.1f}s", flush=True)
