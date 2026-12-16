#!/usr/bin/env python3
"""Make expected/ from a run of the original, and the manifest.

  python3 -I collect.py RUN_DIR SET_DIR EXPECTED_DIR MANIFEST

expected/<call>/ holds status, stdout.bin, stderr.bin and every file the run wrote, logs
normalised by common.norm_log; for batch, per job the two files and jobs_expected.tsv."""
import hashlib, json, os, re, shutil, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import norm_log, is_log

run, setd, exp, manifest = sys.argv[1:5]
calls = json.load(open(os.path.join(setd, "calls.json")))
if os.path.exists(exp): shutil.rmtree(exp)
os.makedirs(exp)

def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""): h.update(b)
    return h.hexdigest()

def written_files(case):
    out = []
    for root, dirs, files in os.walk(case):
        dirs[:] = [d for d in dirs if not os.path.islink(os.path.join(root, d))]
        for f in files:
            p = os.path.join(root, f)
            if os.path.islink(p): continue
            rel = os.path.relpath(p, case)
            if root == case: continue          # the runner's own files
            out.append(rel)
    return sorted(out)

def log_value(text, key):
    m = re.search(r"^## " + re.escape(key) + r"\s*=\s*(\S+)", text, re.M)
    return m.group(1) if m else ""

for c in calls:
    case = os.path.join(run, "cases", c["name"]); e = os.path.join(exp, c["name"]); os.makedirs(e)
    if c["skip_orig"]:
        open(os.path.join(e, "not_run_with_original"), "w").write(c["kind"] + "\n"); continue
    if c["kind"] == "batch":
        args = c["args"]; outdir = args[args.index("-outdir") + 1] if "-outdir" in args else "output"
        prefix = args[args.index("-o") + 1]
        rows = [["job_id", "n", "status", "exit", "ni_test", "n_cvt", "ns_test"]]
        allok = True
        for j in c["jobs"]:
            st = int(open(os.path.join(case, "status." + j["job_id"])).read())
            allok &= st == 0
            ni = nc = ns = ""
            for ext in ("assoc.txt", "log.txt"):
                src = os.path.join(case, outdir, f"{j['job_id']}.{ext}")
                if st == 0:
                    data = open(src, "rb").read()
                    if ext == "log.txt":
                        txt = data.decode("latin-1")
                        ni, nc, ns = log_value(txt, "number of analyzed individuals"), log_value(txt, "number of covariates"), log_value(txt, "number of analyzed SNPs/var")
                        data = norm_log(data, program_word=True)
                    os.makedirs(os.path.join(e, outdir), exist_ok=True)
                    open(os.path.join(e, outdir, f"{j['job_id']}.{ext}"), "wb").write(data)
            rows.append([j["job_id"], j["n"], "ok" if st == 0 else "error", str(st), ni, nc, ns])
        open(os.path.join(e, "jobs_expected.tsv"), "w").write("".join("\t".join(r) + "\n" for r in rows))
        open(os.path.join(e, "status"), "w").write("0\n" if allok else "1\n")
        open(os.path.join(e, "jobs_table_path"), "w").write(f"{outdir}/{prefix}.jobs.tsv\n")
        continue
    shutil.copy(os.path.join(case, "status"), os.path.join(e, "status"))
    shutil.copy(os.path.join(case, "stdout.bin"), os.path.join(e, "stdout.bin"))
    shutil.copy(os.path.join(case, "stderr.bin"), os.path.join(e, "stderr.bin"))
    for rel in written_files(case):
        dst = os.path.join(e, "files", rel); os.makedirs(os.path.dirname(dst), exist_ok=True)
        data = open(os.path.join(case, rel), "rb").read()
        if is_log(rel): data = norm_log(data)
        open(dst, "wb").write(data)

# the manifest
here = os.path.dirname(os.path.abspath(__file__))
L = []
L.append("# held-out set for the review of gemma_fast against GEMMA 0.98.5 (phase 1, fixed before the tool is run)")
L.append("# the comparison rules are the docstring of common.py; the original is run by runner.py --mode orig")
L.append("original\tgemma-0.98.5 static release binary\tad3f3f43a2f8a1c00e71fae8f43676614170e06c99fc766a947acfe45605969b\tenv --default-signal=INT OPENBLAS_CORETYPE=Haswell OPENBLAS_NUM_THREADS=1, run directly (no container)")
for f in ("make_set.py", "simulate.py", "runner.py", "common.py", "collect.py", "compare.py"):
    L.append(f"script\t{f}\t{sha(os.path.join(here, f))}")
for f in ("kg/chr21.vcf.gz", "kg/panel.txt"):
    L.append(f"download\t{f}\t{sha(os.path.join(here, 'dl', f))}")
L.append(f"calls\tcalls.json\t{sha(os.path.join(setd, 'calls.json'))}")
for f in sorted(os.listdir(os.path.join(setd, "in"))):
    L.append(f"input\tin/{f}\t{sha(os.path.join(setd, 'in', f))}")
for c in calls:
    L.append("call\t" + "\t".join([c["name"], c["kind"], " ".join(c["args"]), ",".join(c["deps"]) or "-", c["note"] or "-"]))
    e = os.path.join(exp, c["name"])
    for root, dirs, files in os.walk(e):
        dirs.sort()
        for f in sorted(files):
            p = os.path.join(root, f)
            L.append(f"expected\t{c['name']}\t{os.path.relpath(p, e)}\t{sha(p)}")
open(manifest, "w").write("\n".join(L) + "\n")
print(len(calls), "calls;", sum(1 for l in L if l.startswith("expected")), "expected files")
