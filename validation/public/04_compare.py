#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-or-later
"""The comparisons of the public campaign, on what 03_campaign.py left in the work directory.

    python3 validation/public/04_compare.py [--work DIR] [--out DIR] [--only REGEX] [--cases FILE]
    python3 validation/public/04_compare.py --plant CASE [--work DIR]

Every selected case needs an exact and a default run, and a GEMMA run unless the case
explicitly says skip. If an optional lane is present, it must cover the selection too.
Use --only for a subset. Missing runs, streams or required outputs are errors.

1. The exact mode against GEMMA (runs/exact against runs/gemma): the exit status, standard
   output, standard error and every file of every case, byte for byte. Of a log the lines
   on the program, the machine and the clock are left out (the rule of
   validation/key/log_filter.py). The first difference is reported with its file and line.
   A case of `gemma_fast batch` is compared job by job with GEMMA's run of that trait: the
   two files of the job and its exit status (the table of jobs is not GEMMA's).
2. The default mode against the exact mode (runs/default against runs/exact). What must be
   equal: the exit status, the files that exist, the rows of every table, every field that
   is not a number, every `nan`, the side of 5e-8 and of 0.05 on which a p-value lies, and
   the optimum of lambda (`l_remle`, `l_mle`: two values more than 1e-3 apart, relative, a
   hundred times the tolerance of GEMMA's search, are two optima).
   What may differ is counted and measured: per column of the tables of results the
   numbers that differ as printed and the largest relative difference (of `beta`: the
   difference over `se`); of a matrix the elements that differ and the largest difference
   over its largest element; of a log and of standard output the largest relative
   difference of a number. A line `## gemma_fast <name> = ...` of a log is a correction
   that acted for this job. For a stopped run without a log the notice must be on
   standard error. The counts and the differences explained by a correction are listed
   separately.
3. Threads: runs/default4 against runs/default and runs/exact4 against runs/exact, where
   they exist: every byte (of the standard error of a batch, which ends with the seconds it
   took, every byte but those seconds).
4. runs/routes, where it exists: the SNPs that the default mode computed by GEMMA's route.

--out DIR writes the tables: times.tsv (every run), exact_vs_gemma.tsv, default_vs_exact.tsv
(per case), default_columns.tsv (per column), corrections.tsv, summary.txt (what is printed,
without the rows that a correction changed: the tables hold counts, no result of a variant). Exit status 1
if the exact mode differs from GEMMA anywhere or the default mode from the exact mode in
anything discrete that no correction explains.

--plant CASE shows that the comparison sees what it is to see: it copies the files of one
case, changes one digit of one number in the copy of the exact mode's table (comparison 1
must name the file and the line), and in the copy of the default mode's table moves one
p-value across 5e-8, makes one number `nan`, doubles one lambda, changes one name and drops the last row
(comparison 2 must report each as discrete). Exit status 0 if all are found.
"""
import argparse, itertools, math, os, re, shutil, sys, tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
DROP = ("## Build profile", "## GCC version", "## OpenBlas", "##   arch", "##   threads", "##   parallel type", "## Date")
CORRECTIONS = ("failed_fit", "sqrt_negative", "gsl_handler", "bed_truncated", "last_line", "na_cr", "lmm_multiple_20000", "output_truncated")
LAMBDA_APART = 1e-3
NOT_NUMBERS = ("chr", "rs", "ps", "n_miss", "n_mis", "n_obs", "allele1", "allele0")

def read_cases(path):
    cases = []
    for line in open(path):
        if not line.strip() or line.startswith("#"): continue
        f = line.rstrip("\n").split("\t")
        if f[0] != "case": cases.append(dict(case=f[0], data=f[1], kind=f[2], gemma=f[3], args=f[4].split()))
    return cases

def read_times(d):
    t = {}
    p = os.path.join(d, "times.tsv")
    if os.path.exists(p):
        for l in open(p):
            f = l.rstrip("\n").split("\t")
            if f[0] == "case": continue
            if f[0] in t or f[1] != os.path.basename(d):
                sys.exit("duplicate run or wrong program in %s: %s" % (p, f[0]))
            t[f[0]] = dict(threads=int(f[2]), runs=int(f[3]), wall=float(f[4]), cpu=float(f[5]), peak=float(f[6]), status=int(f[7]))
    return t

def log_lines(path, mode_lines=False):
    """A log without the lines on the program, the machine and the clock; with mode_lines
    False also without the lines of gemma_fast on its mode and its corrections."""
    out, timing = [], False
    for line in open(path, "rb"):
        if line.startswith(b"## Computation Time:"): timing = True
        if timing or line.startswith(tuple(x.encode() for x in DROP)): continue
        head = b"## Command Line Input = "
        if line.startswith(head): line = head + b"gemma " + line[len(head):].split(b" ", 1)[1]
        if not mode_lines and line.startswith(b"## gemma_fast "): continue
        out.append(line)
    return out

def first_difference(a, b, is_log):
    """None if the two files hold the same bytes (logs: the same lines after the filter),
    else (line number, line of a, line of b)."""
    if is_log:
        la, lb = log_lines(a, True), log_lines(b, True)
    else:
        if os.path.getsize(a) == os.path.getsize(b):
            with open(a, "rb") as fa, open(b, "rb") as fb:
                while True:
                    x, y = fa.read(1 << 22), fb.read(1 << 22)
                    if x != y: break
                    if not x: return None
        la, lb = open(a, "rb"), open(b, "rb")
    for i, (x, y) in enumerate(itertools.zip_longest(la, lb), 1):
        if x != y: return (i, x, y)
    return None

def show(x):
    if x is None: return "(no such line)"
    s = x.decode("utf-8", "replace").rstrip("\n")
    return s if len(s) <= 160 else s[:160] + " ..."

def files_of(d, case, kind):
    """The files of a case in runs/<program>/output, by name."""
    out = os.path.join(d, "output")
    if not os.path.isdir(out): return {}
    pat = re.compile(re.escape(case) + (r"(_\d+)?\." if kind == "batch" else r"\."))
    return {f: os.path.join(out, f) for f in sorted(os.listdir(out)) if pat.match(f)}

def jobs_table(path):
    rows = {}
    if os.path.exists(path):
        lines = [l.rstrip("\n").split("\t") for l in open(path)]
        for r in lines[1:]:
            if r[0] in rows: sys.exit("duplicate job in " + path + ": " + r[0])
            rows[r[0]] = dict(zip(lines[0], r))
    return rows

def require_run(c, program, d, row):
    """Do not count an absent run, or two equally missing outputs, as agreement."""
    name, args = c["case"], c["args"]
    label = program + "/" + name
    if row is None: sys.exit("missing run in times.tsv: " + label)
    if row["threads"] != (4 if program in ("exact4", "default4", "routes") else 1):
        sys.exit("wrong thread count: " + label)

    def require(path, nonempty=False):
        if not os.path.isfile(path) or (nonempty and not os.path.getsize(path)):
            sys.exit("missing validation output: " + path)

    def streams(prefix):
        for ext in (".stdout", ".stderr"): require(os.path.join(d, prefix + ext))

    def output(prefix, ext):
        path = os.path.join(d, "output", prefix + "." + ext + ".txt")
        require(path, nonempty=True)
        return path

    expected_runs = 1
    if program != "gemma" or c["kind"] != "batch": streams(name)
    if c["kind"] == "batch":
        traits = []
        for part in args[args.index("--traits") + 1].split(","):
            a, _, b = part.partition("-")
            traits.extend(range(int(a), int(b or a) + 1))
        if not traits: sys.exit("empty batch: " + label)
        jobs = {name + "_" + str(n): str(n) for n in traits}
        if program == "gemma":
            expected_runs = len(jobs)
        else:
            table = jobs_table(os.path.join(d, "output", name + ".jobs.tsv"))
            if list(table) != list(jobs): sys.exit("missing or unexpected jobs: " + label)
        statuses = []
        for job, trait in jobs.items():
            if program == "gemma":
                streams(job)
                path = os.path.join(d, job + ".status")
                require(path, nonempty=True)
                with open(path) as f: status = int(f.read())
            else:
                entry = table[job]
                status = int(entry["exit"])
                if entry["n"] != trait or entry["status"] != ("error" if status else "ok"):
                    sys.exit("inconsistent job: " + program + "/" + job)
            statuses.append(status)
            if not status:
                output(job, "log")
                table_path = output(job, "assoc")
                if program != "gemma":
                    with open(table_path, "rb") as f: rows = sum(1 for _ in f) - 1
                    if int(entry["ns_test"]) != rows:
                        sys.exit("ns_test differs from row count: " + program + "/" + job)
        if row["status"] != (max(statuses) if program == "gemma" else int(any(statuses))):
            sys.exit("batch status differs from job statuses: " + label)
    elif row["status"] == 0 and not (program == "gemma" and c["gemma"] == "undefined"):
        output(name, "log")
        if c["kind"] == "eigen":
            output(name, "eigenD")
            output(name, "eigenU")
        elif c["kind"] == "gk":
            output(name, "cXX" if args[args.index("-gk") + 1] == "1" else "sXX")
        else:
            output(name, "assoc")
    if row["runs"] != expected_runs:
        sys.exit("wrong number of runs: " + label)

# ---------------------------------------------------------------- 1. the exact mode against GEMMA

def exact_vs_gemma(case, kind, dg, de, tg, te):
    """(outputs compared, outputs identical, list of differences)."""
    n = same = 0; diffs = []
    def check(label, a, b, is_log=False):
        nonlocal n, same
        n += 1
        if not os.path.exists(a) or not os.path.exists(b):
            diffs.append("%s: %s" % (label, "GEMMA has it, gemma_fast has not" if os.path.exists(a) else "gemma_fast has it, GEMMA has not")); return
        d = first_difference(a, b, is_log)
        if d is None: same += 1
        else: diffs.append("%s: line %d\n      GEMMA:      %s\n      gemma_fast: %s" % (label, d[0], show(d[1]), show(d[2])))
    fg, fe = files_of(dg, case, kind), files_of(de, case, kind)
    if kind == "batch":
        jobs = jobs_table(os.path.join(de, "output", case + ".jobs.tsv"))
        fe.pop(case + ".jobs.tsv", None)
        for job in sorted({f.split(".")[0] for f in fg} | set(jobs), key=lambda j: int(j.rsplit("_", 1)[1])):
            n += 1
            sp = os.path.join(dg, job + ".status")
            sg = open(sp).read().strip() if os.path.exists(sp) else "?"
            se = jobs.get(job, {}).get("exit", "?")
            if sg == se: same += 1
            else: diffs.append("%s: exit status %s in GEMMA, %s in the table of jobs" % (job, sg, se))
    else:
        n += 1
        if tg["status"] == te["status"]: same += 1
        else: diffs.append("exit status: %d in GEMMA, %d in gemma_fast" % (tg["status"], te["status"]))
        check("standard output", os.path.join(dg, case + ".stdout"), os.path.join(de, case + ".stdout"))
        check("standard error", os.path.join(dg, case + ".stderr"), os.path.join(de, case + ".stderr"))
    for f in sorted(set(fg) | set(fe)):
        check(f, fg.get(f, "/nonexistent"), fe.get(f, "/nonexistent"), f.endswith(".log.txt"))
    return n, same, diffs

# ---------------------------------------------------------------- 2. the default mode against the exact mode

def number(s):
    try: return float(s)
    except ValueError: return None

def rel(a, b):
    if a == b: return 0.0
    m = max(abs(a), abs(b))
    return abs(a - b) / m if m > 0 and math.isfinite(m) else math.inf

class Columns:
    """Per column of the tables of results: numbers, numbers that differ, largest difference."""
    def __init__(self): self.c = {}
    def add(self, col, numbers, differ, worst):
        x = self.c.setdefault(col, [0, 0, 0.0])
        x[0] += numbers; x[1] += differ; x[2] = max(x[2], worst)

def compare_assoc(a, b, cols):
    """The exact mode's table a and the default mode's b. Returns (rows, rows that differ,
    list of discrete differences); the numeric differences go to cols."""
    discrete = []
    fa, fb = open(a, "rb"), open(b, "rb")
    ha, hb = fa.readline(), fb.readline()
    if ha != hb: return 0, 0, ["header: %s | %s" % (show(ha), show(hb))]
    names = ha.decode().split()
    is_num = [not (x in NOT_NUMBERS) for x in names]
    se_of = {i: names.index("se") for i, x in enumerate(names) if x == "beta" and "se" in names}
    rows = differ = 0
    per = {i: [0, 0.0] for i, x in enumerate(is_num) if x}
    i_remle = names.index("l_remle") if "l_remle" in names else None
    for ln, (x, y) in enumerate(itertools.zip_longest(fa, fb), 2):
        if x is None or y is None:
            discrete.append("line %d: a row that only the %s mode has" % (ln, "default" if x is None else "exact"))
            if len(discrete) > 20: break
            continue
        rows += 1
        if x == y: continue
        differ += 1
        u, v = x.decode().split("\t"), y.decode().split("\t")
        if len(u) != len(v) or len(u) != len(names):
            discrete.append("line %d: %d fields against %d" % (ln, len(u), len(v))); continue
        for i, (s, t) in enumerate(zip(u, v)):
            s, t = s.strip(), t.strip()
            if s == t: continue
            if not is_num[i]:
                discrete.append("line %d, %s: %s | %s" % (ln, names[i], s, t)); continue
            p, q = number(s), number(t)
            if p is None or q is None or math.isnan(p) or math.isnan(q) or math.isinf(p) or math.isinf(q):
                # failed_fit: GEMMA's search for the REML lambda of the SNP failed (l_remle is nan in
                # the exact mode) and the default mode has nan where the exact mode has the numbers
                # of the SNP before; sqrt_negative: a standard error that is nan in the default mode
                why = ""
                if t == "nan" and p is not None and math.isfinite(p):
                    if names[i] in ("beta", "se", "p_wald") and i_remle is not None and u[i_remle].strip() == "nan": why = "failed_fit"
                    elif names[i] == "se" or names[i].startswith("Vbeta"): why = "sqrt_negative"
                discrete.append((why, "line %d, %s: %s | %s" % (ln, names[i], s, t))); continue
            if names[i].startswith("p_"):
                for bound in (5e-8, 0.05):
                    if (p < bound) != (q < bound): discrete.append("line %d, %s: %s | %s lie on two sides of %g" % (ln, names[i], s, t, bound))
            if names[i] in ("l_remle", "l_mle") and rel(p, q) > LAMBDA_APART:
                discrete.append("line %d, %s: %s | %s are two optima of lambda" % (ln, names[i], s, t)); continue
            if i in se_of:
                sd = number(u[se_of[i]])
                r = abs(p - q) / sd if sd and math.isfinite(sd) and sd > 0 else rel(p, q)
            else: r = rel(p, q)
            per[i][0] += 1; per[i][1] = max(per[i][1], r)
    for i, (d, w) in per.items(): cols.add(names[i] if not re.search(r"_\d", names[i]) else re.sub(r"_\d+(_\d+)?$", "_i", names[i]), rows, d, w)
    return rows, differ, discrete

NEAR_ZERO = [0]

def compare_numbers(la, lb):
    """Two lists of lines that should hold the same text but for last digits: (lines that
    differ, largest relative difference of a number, discrete differences)."""
    n = 0; worst = 0.0; discrete = []
    for ln, (x, y) in enumerate(itertools.zip_longest(la, lb), 1):
        if x == y: continue
        n += 1
        if x is None or y is None: discrete.append("line %d: %s | %s" % (ln, show(x), show(y))); continue
        u, v = re.split(rb"([\s,=]+)", x), re.split(rb"([\s,=]+)", y)
        if len(u) != len(v): discrete.append("line %d: %s | %s" % (ln, show(x), show(y))); continue
        for s, t in zip(u, v):
            if s == t: continue
            p, q = number(s.decode("utf-8", "replace")), number(t.decode("utf-8", "replace"))
            if p is None or q is None or not math.isfinite(p) or not math.isfinite(q):
                discrete.append("line %d: %s | %s" % (ln, show(x), show(y))); break
            # two values of rounding size (the mean effect of a centred trait in the log,
            # -6.8e-17 against 1.4e-16) have no relative difference that says anything
            if max(abs(p), abs(q)) < 1e-12: NEAR_ZERO[0] += 1
            else: worst = max(worst, rel(p, q))
    return n, worst, discrete

def compare_matrix(a, b, absolute=False):
    """(elements, elements that differ, largest difference over the largest element (with
    absolute: the largest difference), discrete)."""
    n = differ = 0; worst = big = 0.0; discrete = []
    for ln, (x, y) in enumerate(itertools.zip_longest(open(a, "rb"), open(b, "rb")), 1):
        if x is None or y is None: discrete.append("line %d: a row that one matrix lacks" % ln); break
        u = x.split()
        n += len(u)
        if x == y:
            if ln <= 50: big = max(big, max((abs(float(s)) for s in u), default=0.0))
            continue
        v = y.split()
        if len(u) != len(v): discrete.append("line %d: %d elements against %d" % (ln, len(u), len(v))); continue
        for s, t in zip(u, v):
            p, q = number(s.decode()), number(t.decode())
            if p is None or q is None or not math.isfinite(p) or not math.isfinite(q):
                if s != t: discrete.append("line %d: %s | %s" % (ln, s.decode(), t.decode()))
                continue
            big = max(big, abs(p))
            if s != t: differ += 1; worst = max(worst, abs(p - q))
    return n, differ, (worst if absolute else worst / big if big > 0 else 0.0), discrete

def notes_of(path, stderr=False):
    """The corrections that a log or a stopped run's stderr says acted: {name: count}."""
    out = {}
    pattern = rb"gemma_fast: (\w+): (.*)" if stderr else rb"## gemma_fast (\w+)\s*= (.*)"
    for line in open(path, "rb"):
        m = re.match(pattern, line)
        if m and m.group(1).decode() in CORRECTIONS:
            c = re.match(rb"(\d+) ", m.group(2))
            out[m.group(1).decode()] = int(c.group(1)) if c else 1
    return out

def default_vs_exact(case, kind, de, dd, te, td, cols):
    """A dict of the case: what is equal, what differs within last digits, what is discrete."""
    r = dict(case=case, kind=kind, rows=0, rows_differ=0, elements=0, elements_differ=0, matrix_rel=0.0,
             text_rel=0.0, files=0, files_same=0, discrete=[], notes={}, rows_by={}, corrected=[], eig=0, eig_differ=0, eigd_rel=0.0, eigu_abs=0.0)
    fe, fd = files_of(de, case, kind), files_of(dd, case, kind)
    # The case total is for reporting only. A batch correction belongs to one job.
    notes = {}
    for f in fd:
        if f.endswith(".log.txt"):
            job = f[:-len(".log.txt")]
            notes[job] = notes_of(fd[f])
            for k, v in notes[job].items(): r["notes"][k] = r["notes"].get(k, 0) + v
    if kind != "batch" and not notes and td["status"] != 0:
        r["notes"] = notes_of(os.path.join(dd, case + ".stderr"), stderr=True)
    # A discrete difference is the work of a correction only where it is of the kind that
    # correction makes and the run says the correction acted: an item is a text, or
    # (corrections that make such a difference, text). Everything else is discrete.
    def disc(label, items, by=()):
        allowed = notes.get(label.rsplit(".", 2)[0], {}) if kind == "batch" else r["notes"]
        for bucket in ("corrected", "discrete"):
            mine = []
            for i in items:
                why, text = (i if isinstance(i, tuple) else ("", i))
                why = [w for w in (why.split() if why else list(by)) if w in allowed]
                if (bucket == "corrected") == bool(why):
                    mine.append(text)
                    if why: r["rows_by"][why[0]] = r["rows_by"].get(why[0], 0) + 1
            r[bucket].extend("%s: %s" % (label, i) for i in mine[:8])
            if len(mine) > 8: r[bucket].append("%s: and %d more" % (label, len(mine) - 8))
    def root_gone(item):
        # a line of the log or of standard output whose only change is that numbers which were
        # roots (so not negative) in the exact mode are nan in the default mode
        m = re.match(r"line \d+: (.*) \| (.*)$", item, re.S)
        if not m: return False
        ta, tb = m.group(1).split(), m.group(2).split()
        if len(ta) != len(tb): return False
        changed = 0
        for x, y in zip(ta, tb):
            if x == y: continue
            x, y = x.lstrip("="), y.lstrip("=")
            if y != "nan" or number(x) is None or not number(x) >= 0: return False
            changed += 1
        return changed > 0
    def text_items(d):
        return [("sqrt_negative" if root_gone(i) else "", i) for i in d]
    if te["status"] != td["status"]: disc("exit status", ["%d in the exact mode, %d in the default mode" % (te["status"], td["status"])], by=("gsl_handler", "bed_truncated", "lmm_multiple_20000"))
    if kind == "batch":
        je, jd = jobs_table(fe.pop(case + ".jobs.tsv", "/nonexistent")), jobs_table(fd.pop(case + ".jobs.tsv", "/nonexistent"))
        for j in sorted(set(je) | set(jd)):
            a, b = je.get(j, {}), jd.get(j, {})
            for k in ("status", "exit", "group", "group_size", "ni_test", "n_cvt", "ns_test", "message"):
                if a.get(k) != b.get(k): disc("table of jobs", ["%s, %s: %s | %s" % (j, k, a.get(k), b.get(k))])
    else:
        for name in ("stdout", "stderr"):
            la = open(os.path.join(de, case + "." + name), "rb").readlines()
            lb = [l for l in open(os.path.join(dd, case + "." + name), "rb") if name != "stderr" or not re.match(rb"gemma_fast: (%s): " % "|".join(CORRECTIONS).encode(), l)]
            r["files"] += 1
            n, w, d = compare_numbers(la, lb)
            if n == 0: r["files_same"] += 1
            r["text_rel"] = max(r["text_rel"], w)
            if d: disc("standard " + ("output" if name == "stdout" else "error"), text_items(d))
    for f in sorted(set(fe) | set(fd)):
        r["files"] += 1
        if f not in fe or f not in fd: disc(f, ["only the %s mode wrote it" % ("exact" if f in fe else "default")], by=("gsl_handler", "bed_truncated", "lmm_multiple_20000")); continue
        if f.endswith(".log.txt"):
            n, w, d = compare_numbers(log_lines(fe[f]), log_lines(fd[f]))
            if n == 0: r["files_same"] += 1
            r["text_rel"] = max(r["text_rel"], w)
            if d: disc(f, text_items(d))
        elif f.endswith(".assoc.txt"):
            if first_difference(fe[f], fd[f], False) is None:
                rows = sum(1 for _ in open(fe[f], "rb")) - 1
                r["rows"] += rows; r["files_same"] += 1
                names = open(fe[f]).readline().split()
                for x in names:
                    if x not in NOT_NUMBERS: cols.add(x if not re.search(r"_\d", x) else re.sub(r"_\d+(_\d+)?$", "_i", x), rows, 0, 0.0)
                continue
            rows, differ, d = compare_assoc(fe[f], fd[f], cols)
            r["rows"] += rows; r["rows_differ"] += differ
            if d: disc(f, d)
        elif f.endswith((".cXX.txt", ".sXX.txt")):
            n, differ, w, d = compare_matrix(fe[f], fd[f])
            r["elements"] += n; r["elements_differ"] += differ; r["matrix_rel"] = max(r["matrix_rel"], w)
            if differ == 0 and not d: r["files_same"] += 1
            if d: disc(f, d)
        elif f.endswith((".eigenD.txt", ".eigenU.txt")):
            # the default mode decomposes its own matrix: where that differs in a last digit
            # the eigenvalues do, and eigenvectors of equal eigenvalues are another basis
            n, differ, w, d = compare_matrix(fe[f], fd[f], absolute=f.endswith("U.txt"))
            r["eig"] += n; r["eig_differ"] += differ
            if f.endswith("U.txt"): r["eigu_abs"] = max(r["eigu_abs"], w)
            else: r["eigd_rel"] = max(r["eigd_rel"], w)
            if differ == 0 and not d: r["files_same"] += 1
            if d: disc(f, d)
        else:
            n, w, d = compare_numbers(open(fe[f], "rb").readlines(), open(fd[f], "rb").readlines())
            if n == 0: r["files_same"] += 1
            r["text_rel"] = max(r["text_rel"], w)
            if d: disc(f, d)
    return r

# ---------------------------------------------------------------- 3 and 4

def same_bytes(case, kind, da, db, ta, tb):
    n = same = 0; diffs = []
    fa, fb = files_of(da, case, kind), files_of(db, case, kind)
    pairs = [(f, fa.get(f, "/nonexistent"), fb.get(f, "/nonexistent")) for f in sorted(set(fa) | set(fb))]
    pairs += [(x, os.path.join(da, case + "." + x), os.path.join(db, case + "." + x)) for x in ("stdout", "stderr")]
    n += 1
    if ta["status"] == tb["status"]: same += 1
    else: diffs.append("exit status")
    for f, a, b in pairs:
        n += 1
        if kind == "batch" and f == "stderr" and os.path.exists(a) and os.path.exists(b):
            # the last line of a batch says how long it took: the seconds are left out
            sec = lambda p: re.sub(rb"\(\d+(\.\d+)? s\)", b"", open(p, "rb").read())
            if sec(a) == sec(b): same += 1
            else: diffs.append(f)
        elif os.path.exists(a) and os.path.exists(b) and first_difference(a, b, f.endswith(".log.txt")) is None: same += 1
        else: diffs.append(f)
    return n, same, diffs

def routes_of(d, case):
    snps = own = 0; why = {}
    p = os.path.join(d, case + ".stderr")
    if not os.path.exists(p): return None
    for l in open(p, errors="replace"):
        m = re.match(r"gemma_fast routes: (\d+) SNPs, (\d+) by GEMMA's route \((.*)\)", l)
        if m:
            snps += int(m.group(1)); own += int(m.group(2))
            for part in filter(None, m.group(3).split(", ")):
                k, _, reason = part.partition(" "); why[reason] = why.get(reason, 0) + int(k)
    return snps, own, why

# ---------------------------------------------------------------- the planted differences

def plant(work, cases, name):
    c = next((c for c in cases if c["case"] == name), None)
    if c is None or c["kind"] != "lmm": sys.exit("--plant needs a case of the kind lmm")
    runs = os.path.join(work, "runs")
    tmp = tempfile.mkdtemp()
    ok = True
    try:
        for prog in ("gemma", "exact", "default"):
            os.makedirs(os.path.join(tmp, prog, "output"))
            for f, p in files_of(os.path.join(runs, prog), name, c["kind"]).items(): shutil.copy(p, os.path.join(tmp, prog, "output", f))
            for x in ("stdout", "stderr"): shutil.copy(os.path.join(runs, prog, name + "." + x), os.path.join(tmp, prog))
        t = {p: read_times(os.path.join(runs, p))[name] for p in ("gemma", "exact", "default")}
        d = {p: os.path.join(tmp, p) for p in t}
        n, same, diffs = exact_vs_gemma(name, c["kind"], d["gemma"], d["exact"], t["gemma"], t["exact"])
        print("before: the exact mode against GEMMA, %d of %d outputs identical" % (same, n))
        r = default_vs_exact(name, c["kind"], d["exact"], d["default"], t["exact"], t["default"], Columns())
        print("before: the default mode against the exact mode, %d discrete differences" % len(r["discrete"] + r["corrected"]))
        ok = ok and same == n and not r["discrete"] and not r["corrected"]
        # 1. one digit of one number of the exact mode's table
        table = os.path.join(d["exact"], "output", name + ".assoc.txt")
        lines = open(table).read().split("\n")
        row = len(lines) // 2
        f = lines[row].split("\t")
        col = lines[0].split("\t").index("p_wald") if "p_wald" in lines[0] else len(f) - 1
        old = f[col]
        i = old.index("e") - 1
        f[col] = old[:i] + ("1" if old[i] != "1" else "2") + old[i + 1:]
        lines[row] = "\t".join(f)
        open(table, "w").write("\n".join(lines))
        print("planted in the exact mode's table, line %d: %s for %s" % (row + 1, f[col], old))
        n, same, diffs = exact_vs_gemma(name, c["kind"], d["gemma"], d["exact"], t["gemma"], t["exact"])
        print("after:  the exact mode against GEMMA, %d of %d outputs identical" % (same, n))
        for x in diffs: print("    " + x)
        ok = ok and same == n - 1 and len(diffs) == 1 and ("line %d" % (row + 1)) in diffs[0] and name + ".assoc.txt" in diffs[0]
        # 2. in the default mode's table
        lines[row] = "\t".join(f[:col] + [old] + f[col + 1:])
        open(table, "w").write("\n".join(lines))
        table = os.path.join(d["default"], "output", name + ".assoc.txt")
        lines = open(table).read().split("\n")
        head = lines[0].split("\t")
        pc = next(i for i, x in enumerate(head) if x.startswith("p_"))
        rows = [l.split("\t") for l in lines[1:] if l]
        a = next(i for i, x in enumerate(rows) if float(x[pc]) >= 5e-8)
        rows[a][pc] = "4.999999e-08"
        b = a + 3; rows[b][head.index("af") + 1] = "nan"
        e = a + 6; rows[e][head.index("rs")] += "x"
        lc = next((i for i, x in enumerate(head) if x in ("l_remle", "l_mle")), None)
        g = a + 9
        if lc is not None: rows[g][lc] = "%e" % (2 * float(rows[g][lc]))
        dropped = len(rows) + 1
        rows.pop()
        open(table, "w").write("\n".join([lines[0]] + ["\t".join(x) for x in rows]) + "\n")
        print("planted in the default mode's table: a p-value below 5e-8 in line %d, nan in line %d, another name in line %d, line %d dropped%s" % (a + 2, b + 2, e + 2, dropped, "" if lc is None else ", twice the lambda in line %d" % (g + 2)))
        r = default_vs_exact(name, c["kind"], d["exact"], d["default"], t["exact"], t["default"], Columns())
        for x in r["discrete"]: print("    " + x)
        text = "\n".join(r["discrete"])
        for want in ("line %d, %s" % (a + 2, head[pc]), "two sides of 5e-08", "line %d, %s" % (b + 2, head[head.index("af") + 1]), "line %d, rs" % (e + 2), "line %d: a row" % dropped) + (() if lc is None else ("line %d, %s" % (g + 2, head[lc]),)):
            if want not in text: print("NOT FOUND: " + want); ok = False
    finally:
        shutil.rmtree(tmp)
    print("the planted differences were all found" if ok else "FAILED: a planted difference was not found")
    sys.exit(0 if ok else 1)

# ---------------------------------------------------------------- main

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--work", default=os.environ.get("GEMMA_FAST_PUBLIC", os.path.expanduser("~/.cache/gemma_fast/public")))
    ap.add_argument("--out", default="")
    ap.add_argument("--only", default="")
    ap.add_argument("--cases", default=os.path.join(HERE, "cases.tsv"))
    ap.add_argument("--plant", default="")
    a = ap.parse_args()
    cases = [c for c in read_cases(a.cases) if re.search(a.only, c["case"])]
    if not cases: sys.exit("no cases selected")
    if len({c["case"] for c in cases}) != len(cases): sys.exit("duplicate selected case")
    if a.plant: plant(a.work, cases, a.plant)
    runs = os.path.join(a.work, "runs")
    progs = ["gemma", "exact", "default"]
    progs += [p for p in ("exact4", "default4", "routes") if os.path.isdir(os.path.join(runs, p))]
    d = {p: os.path.join(runs, p) for p in progs}
    t = {p: read_times(d[p]) for p in progs}
    for c in cases:
        for p in progs:
            if p == "gemma" and c["gemma"] == "skip": continue
            require_run(c, p, d[p], t[p].get(c["case"]))
    report = []; bad = False
    def say(s=""): report.append(s); print(s)

    # 1
    say("1. The exact mode against GEMMA 0.98.5")
    ev = []; n_all = same_all = n_cases = 0; status = {}
    refused = []
    for c in cases:
        name = c["case"]
        if c["gemma"] == "skip": continue
        if c["gemma"] == "undefined":
            # GEMMA reads memory it has not written on this input: gemma_fast must refuse it
            err = os.path.join(d["exact"], name + ".stderr")
            said = os.path.exists(err) and b"has no defined result" in open(err, "rb").read()
            if t["exact"][name]["status"] == 2 and said: refused.append((name, t["gemma"][name]["status"]))
            else: say("   DIFFERS %s: GEMMA has no defined result here, and gemma_fast did not refuse the run (status %d)" % (name, t["exact"][name]["status"])); bad = True
            continue
        n, same, diffs = exact_vs_gemma(name, c["kind"], d["gemma"], d["exact"], t["gemma"][name], t["exact"][name])
        n_all += n; same_all += same; n_cases += 1
        status[t["gemma"][name]["status"]] = status.get(t["gemma"][name]["status"], 0) + 1
        ev.append((name, c["data"], c["kind"], t["gemma"][name]["runs"], t["gemma"][name]["status"], n, same))
        for x in diffs: say("   DIFFERS %s, %s" % (name, x)); bad = True
    say("   %d cases (%d runs of GEMMA; exit status of the cases: %s), %d outputs compared, %d identical" % (
        n_cases, sum(e[3] for e in ev), ", ".join("%d with %d" % (v, k) for k, v in sorted(status.items())), n_all, same_all))
    for name, sg in refused:
        say("   refused by gemma_fast with status 2, because GEMMA reads memory it has not written there (GEMMA ended with status %d): %s" % (sg, name))
    not_run = [c["case"] for c in cases if c["gemma"] == "skip"]
    if not_run: say("   not run by GEMMA, so not compared: " + ", ".join(not_run))

    # 2
    say(); say("2. The default mode against the exact mode")
    cols = Columns(); dv = []; notes_runs = {k: [0, 0, []] for k in CORRECTIONS}
    for c in cases:
        name = c["case"]
        r = default_vs_exact(name, c["kind"], d["exact"], d["default"], t["exact"][name], t["default"][name], cols)
        dv.append(r)
        for k, v in r["notes"].items(): notes_runs[k][0] += 1; notes_runs[k][1] += v; notes_runs[k][2].append(name)
        for x in r["discrete"]: say("   DISCRETE %s, %s" % (name, x)); bad = True
        # the rows themselves are printed and not kept in summary.txt, which holds counts only
        for x in r["corrected"]: print("   changed by a correction (%s): %s, %s" % (", ".join(r["notes"]), name, x))
    say("   %d cases, %d files and streams compared, %d the same bytes; %d discrete differences that no correction explains" % (
        len(dv), sum(r["files"] for r in dv), sum(r["files_same"] for r in dv), sum(len(r["discrete"]) for r in dv)))
    lm = [r for r in dv if r["kind"] in ("lmm", "batch")]
    say("   tests of one trait (lmm_sums, lmm_logdet): %d cases, %d rows, %d rows differ as printed (in %d cases)" % (
        len(lm), sum(r["rows"] for r in lm), sum(r["rows_differ"] for r in lm), sum(1 for r in lm if r["rows_differ"])))
    ot = [r for r in dv if r["kind"] in ("mvlmm", "lm")]
    say("   several traits and the linear model: %d cases, %d rows, %d rows differ as printed" % (len(ot), sum(r["rows"] for r in ot), sum(r["rows_differ"] for r in ot)))
    gk = [r for r in dv if r["kind"] == "gk"]
    say("   relationship matrices: %d cases, %d elements, %d differ as printed (in %d cases), at most %.1e of the largest element" % (
        len(gk), sum(r["elements"] for r in gk), sum(r["elements_differ"] for r in gk), sum(1 for r in gk if r["elements_differ"]), max([r["matrix_rel"] for r in gk] or [0])))
    eg = [r for r in dv if r["kind"] == "eigen"]
    say("   eigendecompositions (of the mode's own matrix): %d cases, %d numbers, %d differ as printed (in %d cases); eigenvalues by at most %.1e of the largest, elements of eigenvectors by at most %.1e" % (
        len(eg), sum(r["eig"] for r in eg), sum(r["eig_differ"] for r in eg), sum(1 for r in eg if r["eig_differ"]), max([r["eigd_rel"] for r in eg] or [0]), max([r["eigu_abs"] for r in eg] or [0])))
    say("   logs and standard output: largest relative difference of a number %.1e (%d numbers below 1e-12 in both modes that differ are not counted in it)" % (max([r["text_rel"] for r in dv] or [0]), NEAR_ZERO[0]))
    say("   per column of the tables of results (numbers, differ as printed, largest relative difference):")
    for k, (n, df, w) in cols.c.items(): say("      %-10s %12d %10d   %.1e" % (k, n, df, w))
    fields = {k: sum(r["rows_by"].get(k, 0) for r in dv) for k in CORRECTIONS}
    say("   corrections that acted (runs, the count in logs or on standard error, fields and lines found changed by them, cases):")
    for k in CORRECTIONS: say("      %-20s %3d %8d %8d   %s" % (k, notes_runs[k][0], notes_runs[k][1], fields[k], " ".join(notes_runs[k][2])))

    # 3
    say(); say("3. Threads")
    for four, one in (("default4", "default"), ("exact4", "exact")):
        if four not in t: continue
        n_all = same_all = k = 0
        for c in cases:
            name = c["case"]
            n, same, diffs = same_bytes(name, c["kind"], d[one], d[four], t[one][name], t[four][name])
            n_all += n; same_all += same; k += 1
            for x in diffs: say("   DIFFERS %s, %s: %s on four threads against one" % (name, x, one)); bad = True
        say("   %s on four threads against one thread: %d cases, %d outputs, %d identical" % (one, k, n_all, same_all))

    # 4
    if "routes" in t:
        say(); say("4. The SNPs of the tests of one trait that the default mode computed by GEMMA's route")
        snps = own = 0; why = {}; k = 0
        for c in cases:
            x = routes_of(d["routes"], c["case"]) if c["case"] in t["routes"] else None
            if x is None: continue
            k += 1; snps += x[0]; own += x[1]
            for reason, n in x[2].items(): why[reason] = why.get(reason, 0) + n
        say("   %d cases, %d tests, %d by GEMMA's route (%s)" % (k, snps, own, ", ".join("%d %s" % (v, r) for r, v in sorted(why.items())) or "none"))

    if a.out:
        os.makedirs(a.out, exist_ok=True)
        kinds = {c["case"]: (c["data"], c["kind"]) for c in cases}
        with open(os.path.join(a.out, "times.tsv"), "w") as o:
            o.write("case\tdata\tkind\tprogram\tthreads\truns\twall_s\tcpu_s\tpeak_mb\tstatus\n")
            for c in cases:
                for p in progs:
                    if p == "routes" or c["case"] not in t[p]: continue
                    x = t[p][c["case"]]
                    o.write("%s\t%s\t%s\t%s\t%d\t%d\t%.2f\t%.2f\t%.0f\t%d\n" % (c["case"], c["data"], c["kind"], p, x["threads"], x["runs"], x["wall"], x["cpu"], x["peak"], x["status"]))
        with open(os.path.join(a.out, "exact_vs_gemma.tsv"), "w") as o:
            o.write("case\tdata\tkind\truns_of_gemma\tstatus\toutputs\tidentical\n")
            for e in ev: o.write("%s\t%s\t%s\t%d\t%d\t%d\t%d\n" % e)
        with open(os.path.join(a.out, "default_vs_exact.tsv"), "w") as o:
            o.write("case\tkind\tfiles\tsame_bytes\trows\trows_differ\tmatrix_elements\telements_differ\tmatrix_largest_rel\teigen_numbers\teigen_differ\teigenvalues_largest_rel\teigenvectors_largest_abs\ttext_largest_rel\tdiscrete\tcorrections\n")
            for r in dv:
                o.write("%s\t%s\t%d\t%d\t%d\t%d\t%d\t%d\t%.1e\t%d\t%d\t%.1e\t%.1e\t%.1e\t%d\t%s\n" % (r["case"], r["kind"], r["files"], r["files_same"], r["rows"], r["rows_differ"],
                        r["elements"], r["elements_differ"], r["matrix_rel"], r["eig"], r["eig_differ"], r["eigd_rel"], r["eigu_abs"], r["text_rel"], len(r["discrete"]), ",".join("%s:%d" % x for x in r["notes"].items()) or "-"))
        with open(os.path.join(a.out, "default_columns.tsv"), "w") as o:
            o.write("column\tnumbers\tdiffer_as_printed\tlargest_relative_difference\n")
            for k, (n, df, w) in cols.c.items(): o.write("%s\t%d\t%d\t%.1e\n" % (k, n, df, w))
        with open(os.path.join(a.out, "corrections.tsv"), "w") as o:
            o.write("correction\truns\tcount_in_notices\tfields_and_lines_changed\tcases\n")
            for k in CORRECTIONS: o.write("%s\t%d\t%d\t%d\t%s\n" % (k, notes_runs[k][0], notes_runs[k][1], fields[k], ",".join(notes_runs[k][2]) or "-"))
        open(os.path.join(a.out, "summary.txt"), "w").write("\n".join(report) + "\n")
    sys.exit(1 if bad else 0)

if __name__ == "__main__": main()
