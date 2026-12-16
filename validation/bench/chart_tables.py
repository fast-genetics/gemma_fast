#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-or-later
"""The tables of the charts, from the committed result tables.

    python3 validation/bench/chart_tables.py

Reads docs/results/public/times.tsv (the public campaign) and docs/results/scaling/times.tsv
(the simulated cohorts), both written by validation/public/04_compare.py --out, and writes to
docs/results/charts the tables that validation/bench/plot_bench.py draws (its header says
what their columns are; validation/bench/charts.json names the charts):

    cpu-public.tsv       CPU seconds on one thread, public data, the groups of the README's table
    cpu-public-all.tsv   the same for every group of "By analysis" in docs/BENCHMARKS.md
    scaling-cpu.tsv      simulated cohorts: CPU seconds on one thread against people and SNPs
    scaling-wall4.tsv    simulated cohorts: seconds on the clock, gemma_fast on four threads
    scaling-memory.tsv   simulated cohorts: peak memory on one thread

It runs no benchmark: every number written is a number of those two tables, or a sum of them,
and every command in them was run once. A case of the public campaign counts as in
05_tables.py: only if every program ran it and all ended with the same exit status.
"""
import os

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
OUT = os.path.join(ROOT, "docs", "results", "charts")

GROUPS = [  # title, data, kind (None: every counted case)
    ("The whole public campaign", None, None),
    ("449 people, -lmm with one trait", "geuv", "lmm"),
    ("449 people, 40 and 20 traits in a batch", "geuv", "batch"),
    ("449 people, -lmm with several traits", "geuv", "mvlmm"),
    ("449 people, -gk", "geuv", "gk"),
    ("449 people, -eigen", "geuv", "eigen"),
    ("449 people, -lm", "geuv", "lm"),
    ("1,940 mice, -lmm with one trait", "mouse", "lmm"),
    ("1,940 mice, 6 traits in a batch", "mouse", "batch"),
    ("1,940 mice, -lmm with several traits", "mouse", "mvlmm"),
    ("1,940 mice, -gk", "mouse", "gk"),
    ("1,940 mice, -eigen", "mouse", "eigen"),
    ("1,940 mice, -lm", "mouse", "lm"),
]
README_GROUPS = [0, 1, 2, 3, 4, 6, 7, 9]   # the rows of the README's table, in its order
KINDS = [("lmm4", "-lmm 4, one trait"), ("gk1", "-gk 1"), ("mv4", "-lmm 4, two traits"), ("lm4", "-lm 4")]
LADDERS = [
    ("by people", "simulated people, 20,000 SNPs", [("n500", 500), ("n1000", 1000), ("n2000", 2000), ("n4000", 4000), ("n8000", 8000)]),
    ("by SNPs", "simulated SNPs, 1,000 people", [("n1000", 20000), ("m40k", 40000), ("m80k", 80000), ("m160k", 160000)]),
]


def read(path):
    rows = [l.rstrip("\n").split("\t") for l in open(path)]
    by = {}
    for r in rows[1:]:
        by.setdefault(r[0], {})[r[3]] = dict(zip(rows[0], r))
    return by


def write(name, header, rows):
    os.makedirs(OUT, exist_ok=True)
    with open(os.path.join(OUT, name), "w") as f:
        f.write("\t".join(header) + "\n")
        for r in rows:
            f.write("\t".join(str(c) for c in r) + "\n")


def bars(by, which, name):
    progs = ("gemma", "exact", "default", "default4")
    cases = [c for c in by if all(p in by[c] for p in progs) and len({by[c][p]["status"] for p in progs}) == 1]
    rows = []
    for title, data, kind in [GROUPS[i] for i in which]:
        sel = [c for c in cases if data is None or (by[c]["gemma"]["data"], by[c]["gemma"]["kind"]) == (data, kind)]
        for p in ("gemma", "exact", "default"):
            rows.append(("%s (%d cases)" % (title, len(sel)), p, "%.2f" % sum(float(by[c][p]["cpu_s"]) for c in sel), "public"))
    write(name, ("group", "program", "value", "source"), rows)


def lines(by, name, programs, column):
    rows = []
    for kind, ktitle in KINDS:
        for how, xlabel, ladder in LADDERS:
            for p in programs:
                for cohort, x in ladder:
                    rows.append(("%s, %s" % (ktitle, how), p, x, by["%s_%s" % (cohort, kind)][p][column], xlabel, "simulated"))
    write(name, ("panel", "program", "x", "value", "xlabel", "source"), rows)


def main():
    pub = read(os.path.join(ROOT, "docs", "results", "public", "times.tsv"))
    sim = read(os.path.join(ROOT, "docs", "results", "scaling", "times.tsv"))
    bars(pub, README_GROUPS, "cpu-public.tsv")
    bars(pub, range(len(GROUPS)), "cpu-public-all.tsv")
    lines(sim, "scaling-cpu.tsv", ("gemma", "exact", "default"), "cpu_s")
    lines(sim, "scaling-wall4.tsv", ("gemma", "exact4", "default4"), "wall_s")
    lines(sim, "scaling-memory.tsv", ("gemma", "default"), "peak_mb")


if __name__ == "__main__":
    main()
