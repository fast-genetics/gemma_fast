#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-or-later
"""Odd values of the options: 0, negative, huge, fractional, not a number, for every option
that takes a number, on the smallest sets of the bundled key, under every analysis. Each
command line is run by the pinned GEMMA and by gemma_fast with -exact, and the two must end
alike: the same exit status, standard output, standard error and files (the log through
validation/key/log_filter.py), or gemma_fast refuses the run with status 2 and a line that
starts with `gemma_fast:` where GEMMA died of a signal other than its own SIGINT (a division
by zero, a read outside its arrays), ran out of time or of memory, or where GEMMA computes
from memory it never wrote (docs/GEMMA_NOTES.md, 5.7: its output there changes from run to
run, so the refusals where GEMMA ended in order are listed one by one, to be read against
that note). A run whose every byte is GEMMA's but for the sign of a NaN (`nan` for `-nan`)
is listed apart and is not a failure: docs/GEMMA_NOTES.md, 5.8. gemma_fast must never end with another status than GEMMA's or 2: a panic of the
program is status 101.

    GEMMA=/path/to/gemma-0.98.5 python3 validation/sweep/odd_values.py WORKDIR [--bin target/release/gemma_fast] [--only NAME]

Prints a line per command line that is not identical, and a summary; ends with status 1 if
one of them is a failure. Needs the pinned binary, so it is not a part of `cargo test`.
"""
import hashlib, os, re, shutil, subprocess, sys

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
GEMMA = os.environ.get("GEMMA")
LIMIT = 120  # seconds; a run of these sets takes under one, GEMMA up to 25 where a search never ends early (-emp 0)

ANALYSES = [
    ("gk_plink", "-bfile data/small -gk 1"),
    ("gk_bimbam", "-g data/small.geno.txt -p data/small.pheno.txt -gk 2"),
    ("eigen", "-bfile data/small -k K.cXX.txt -eigen"),
    ("lmm_plink", "-bfile data/small -k K.cXX.txt -c data/small.covar.txt -lmm 4"),
    ("lmm_bimbam", "-g data/small.geno.txt -p data/small.pheno.txt -a data/small.anno.txt -k K.cXX.txt -lmm 4"),
    ("lmm_tiny", "-g data/tiny.geno.txt -p data/tiny.pheno.txt -k KT.cXX.txt -lmm 1"),
    ("mv_plink", "-bfile data/small -k K.cXX.txt -n 1 2 -lmm 4"),
    ("mv_bimbam", "-g data/small.geno.txt -p data/small.pheno.txt -k K.cXX.txt -n 1 2 -lmm 1"),
    ("lm_plink", "-bfile data/small -lm 4"),
    ("lm_bimbam", "-g data/small.geno.txt -p data/small.pheno.txt -lm 1"),
]
VALUES = ["0", "-1", "1", "3", "0.5", "-0.5", "99999999999", "-99999999999", "1e300", "abc", "nan", "inf"]
OPTIONS = ["-pace", "-n", "-km", "-miss", "-maf", "-hwe", "-r2", "-lmin", "-lmax", "-region", "-pnr", "-emi", "-nri",
           "-emp", "-nrp", "-seed", "-gk", "-lmm", "-lm", "-eigen", "-loco", "-crt", "-notsnp"]


def log_filter(text):
    drop = ("## Build profile", "## GCC version", "## OpenBlas", "##   arch", "##   threads", "##   parallel type", "## Date")
    out = []
    for line in text.splitlines(True):
        if line.startswith("## Computation Time:"): break
        if line.startswith(drop): continue
        head = "## Command Line Input = "
        if line.startswith(head): line = head + "gemma " + (line[len(head):].split(" ", 1) + [""])[1]
        out.append(line)
    return "".join(out)


def limits():
    import resource
    resource.setrlimit(resource.RLIMIT_AS, (6 << 30, 6 << 30))
    resource.setrlimit(resource.RLIMIT_CORE, (0, 0))
    resource.setrlimit(resource.RLIMIT_FSIZE, (1 << 30, 1 << 30))


def without_nan_sign(data):
    return re.sub(rb"(?<![\w.-])-nan(?![\w.-])", b"nan", data)


def run(program, env, args, work, name):
    d = os.path.join(work, name)
    shutil.rmtree(d, ignore_errors=True)
    os.makedirs(d)
    for f in ("data", "K.cXX.txt", "KT.cXX.txt"): os.symlink(os.path.join(work, f), os.path.join(d, f))
    e = dict(os.environ); e.update(env)
    try:
        p = subprocess.run(program + args + ["-outdir", "out", "-o", "r"], cwd=d, env=e, capture_output=True, timeout=LIMIT, preexec_fn=limits)
        status = p.returncode if p.returncode >= 0 else 128 - p.returncode
        res = {"status": status, "stdout": p.stdout, "stderr": p.stderr}
        unsigned = {"status": status, "stdout": without_nan_sign(p.stdout), "stderr": without_nan_sign(p.stderr)}
    except subprocess.TimeoutExpired:
        return {"status": "time"}
    o = os.path.join(d, "out")
    for f in sorted(os.listdir(o)) if os.path.isdir(o) else []:
        b = open(os.path.join(o, f), "rb").read()
        if f.endswith(".log.txt"): b = log_filter(b.decode("latin-1")).encode("latin-1")
        res["file " + f] = hashlib.sha256(b).hexdigest()
        unsigned["file " + f] = hashlib.sha256(without_nan_sign(b)).hexdigest()
    res["unsigned"] = unsigned
    return res


def main():
    if not GEMMA or len(sys.argv) < 2: sys.exit(__doc__)
    work = os.path.abspath(sys.argv[1])
    binary = os.path.join(ROOT, "target/release/gemma_fast")
    only = None
    a = sys.argv[2:]
    while a:
        if a[0] == "--bin": binary = os.path.abspath(a[1])
        elif a[0] == "--only": only = a[1]
        a = a[2:]
    os.makedirs(work, exist_ok=True)
    if not os.path.exists(os.path.join(work, "data")): os.symlink(os.path.join(ROOT, "tests/key/data"), os.path.join(work, "data"))
    gemma = ["env", "--default-signal=INT", GEMMA]
    genv = {"OPENBLAS_CORETYPE": "Haswell", "OPENBLAS_NUM_THREADS": "1"}
    for k, args in (("K", "-bfile data/small -gk 1"), ("KT", "-g data/tiny.geno.txt -p data/tiny.pheno.txt -gk 1")):
        subprocess.run(gemma + args.split() + ["-outdir", ".", "-o", k], cwd=work, env={**os.environ, **genv}, capture_output=True, check=True)
    cases = []
    for an, base in ANALYSES:
        words = base.split()
        for opt in OPTIONS:
            for v in VALUES:
                if opt in ("-crt", "-notsnp") and v != "0": continue
                # the option with this value after the command line, and in the place of the same option in it
                if opt in words:
                    i = words.index(opt)
                    rest = words[:i] + words[i + 1:] if (i + 1 == len(words) or words[i + 1].startswith("-")) else words[:i] + words[i + 2:]
                else: rest = words
                tail = [opt] if opt in ("-crt", "-notsnp") else [opt, v]
                cases.append(("%s %s %s" % (an, opt, v), rest + tail))
    counts = {"identical": 0, "identical but for the sign of NaN": 0, "refused": 0, "both out of time": 0, "FAILED": 0}
    refused = {}
    for name, args in cases:
        if only and only not in name: continue
        g = run(gemma, genv, args, work, "g")
        f = run([binary], {"GEMMA_FAST_EXACT": "1", "GEMMA_FAST_THREADS": "2"}, args, work, "f")
        said = f.get("stderr", b"").decode("latin-1").strip().splitlines()
        said = [l for l in said if l.startswith("gemma_fast:")]
        gu, fu = g.pop("unsigned", None), f.pop("unsigned", None)
        if g["status"] == "time" and f["status"] == "time": kind = "both out of time"
        elif f == g: kind = "identical"
        elif gu is not None and gu == fu and f["status"] == g["status"]:
            # every byte but the sign of a NaN (docs/GEMMA_NOTES.md, 5.8): listed, not a failure
            kind = "identical but for the sign of NaN"
            print("sign of NaN: %s: gemma %s (status %s)" % (name, " ".join(args), g["status"]))
        elif f["status"] == 2 and said and (g["status"] == "time" or g["status"] in (134, 135, 136, 137, 139)):
            kind = "refused"
            refused.setdefault((said[0][:110], g["status"]), []).append(name)
        elif f["status"] == 2 and said:
            kind = "refused"
            refused.setdefault((said[0][:110], g["status"]), []).append(name)
            if g["status"] not in ("time",) and not isinstance(g["status"], str) and g["status"] < 128:
                # a refusal where GEMMA ended in order: listed apart, it must be a documented one
                print("refused where GEMMA ended with status %s: %s: %s" % (g["status"], name, said[0]))
        else:
            kind = "FAILED"
            diff = [k for k in sorted(set(f) | set(g)) if f.get(k) != g.get(k)]
            print("FAILED %s: gemma %s: GEMMA status %s, gemma_fast status %s; differ: %s" % (name, " ".join(args), g["status"], f["status"], ", ".join(diff)))
            if f["status"] not in ("time",) and f.get("stderr"): print("    gemma_fast stderr: " + f["stderr"].decode("latin-1").strip().splitlines()[-1][:200])
        counts[kind] += 1
    if not sum(counts.values()): sys.exit("no matching command lines")
    print("%d command lines: %s" % (sum(counts.values()), ", ".join("%d %s" % (v, k) for k, v in counts.items())))
    for (msg, st), names in sorted(refused.items(), key=lambda x: str(x)):
        print("refused (GEMMA: %s) %d times: %s\n    e.g. %s" % (st, len(names), msg, "; ".join(names[:4])))
    sys.exit(1 if counts["FAILED"] else 0)


if __name__ == "__main__": main()
