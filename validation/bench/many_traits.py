#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-or-later
"""A .fam file with K traits that share the missing values of the first: trait 1 as it is,
traits 2 to K the values of trait 1 shuffled among the people who have it (seed 7). For the
timing of `gemma_fast batch` on a set of validation/synthetic/make_bench_data.py.

    python3 validation/bench/many_traits.py DATA/wide.fam WORK/bwide.fam 10

Link DATA/wide.bed and DATA/wide.bim beside it as WORK/bwide.bed and WORK/bwide.bim.
"""
import random, sys

def main():
    src, dst, k = sys.argv[1], sys.argv[2], int(sys.argv[3])
    rows = [l.split() for l in open(src)]
    have = [i for i, r in enumerate(rows) if r[5] not in ("-9", "NA")]
    vals = [rows[i][5] for i in have]
    rnd = random.Random(7)
    cols = [[r[5] for r in rows]]
    for _ in range(1, k):
        v = vals[:]
        rnd.shuffle(v)
        c = ["-9"] * len(rows)
        for i, x in zip(have, v):
            c[i] = x
        cols.append(c)
    with open(dst, "w") as f:
        for i, r in enumerate(rows):
            f.write(" ".join(r[:5] + [c[i] for c in cols]) + "\n")

if __name__ == "__main__":
    main()
