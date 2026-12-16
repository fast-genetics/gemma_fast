#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-or-later
"""Simulated cohorts for timing, in the style of validation/key/make_data.py: a generator of
its own (no numpy), the same files on every machine. Nothing here is real data, and nothing
it writes belongs in the repository.

    python3 validation/synthetic/make_bench_data.py OUTDIR NAME PEOPLE SNPS [SEED]

Writes OUTDIR/NAME.bed, .bim, .fam (three traits in columns 6 to 8), NAME.covar.txt
(intercept, age, sex) and NAME.snps_mv.txt (every 5th SNP, for the multivariate test, whose
cost per SNP is too high to time on all of them). People are founders of two populations
and children of two earlier people; a few SNPs are causal for each trait; 0.5% of the
genotypes and 1% of the phenotypes are missing.

The cohorts of the benchmark are listed in scaling_cohorts.tsv beside this file (name,
people, SNPs, seed), and the SHA-256 of each fileset in scaling_cohorts.sha256;
validation/bench/scaling.sh makes them, checks the hashes and runs them.

Why this script and not the reference simulator of the port-tool skill (simulate.py): this
one was written first, and every committed result on simulated data (docs/results/scaling,
the three earlier measurements of docs/BENCHMARKS.md, the hashes beside this file) is of
its cohorts; another generator would make other cohorts and leave those numbers without
their data. It uses no library, so its files do not depend on a version of numpy, whose
stream is not promised across versions. What it does not do, and the reference does: more
than two populations, admixture, another frequency spectrum, a share of missing genotypes
that can be set, linkage disequilibrium. The loci here are independent, which the analyses
of this tool sum over; the benchmark varies the people and the SNPs and nothing else, and
says so (docs/BENCHMARKS.md, "Scaling"). New cohorts for a new question are to be made
with the reference simulator, copied here as simulate.py, not by extending this script.
"""
import os, sys

M64 = (1 << 64) - 1
class Rng:
    def __init__(self, seed): self.s = (0x1234567 + 7919 * seed) & M64
    def next(self):
        self.s = (self.s + 0x9E3779B97F4A7C15) & M64
        z = self.s
        z = ((z ^ (z >> 30)) * 0xBF58476D1CE4E5B9) & M64
        z = ((z ^ (z >> 27)) * 0x94D049BB133111EB) & M64
        return z ^ (z >> 31)
    def u(self): return (self.next() >> 11) / float(1 << 53)
    def below(self, n): return self.next() % n
    def normal(self): return sum(self.u() for _ in range(12)) - 6.0

def main():
    out, name, n, m = sys.argv[1], sys.argv[2], int(sys.argv[3]), int(sys.argv[4])
    seed = int(sys.argv[5]) if len(sys.argv) > 5 else 1
    rng = Rng(seed)
    os.makedirs(out, exist_ok=True)
    p = os.path.join(out, name)
    ntrait, nchr = 3, 22
    parents = []
    for i in range(n):
        parents.append((rng.below(i), rng.below(i)) if i >= 4 and rng.u() < 0.4 else None)
    pop = [rng.below(2) for _ in range(n)]
    causal = [sorted(set(rng.below(m) for _ in range(8))) for _ in range(ntrait)]
    eff = [[rng.normal() * 0.4 for _ in c] for c in causal]
    gen = [[0.0] * n for _ in range(ntrait)]   # the genetic part of each trait
    code = {0: 3, 1: 2, 2: 0, None: 1}          # the count is of A1, the first allele of .bim
    u, below = rng.u, rng.below
    with open(p + ".bed", "wb") as bed, open(p + ".bim", "w") as bim, open(p + ".snps_mv.txt", "w") as sub:
        bed.write(bytes([0x6c, 0x1b, 0x01]))
        pos, last_chr = 0, 0
        for j in range(m):
            chrom = 1 + j * nchr // m
            pos = pos + 1 + below(5000) if chrom == last_chr else 1000 + below(5000)
            last_chr = chrom
            f = 0.05 + 0.9 * u()
            shift = 0.1 * (u() - 0.5)
            f0, f1 = min(0.99, max(0.01, f - shift)), min(0.99, max(0.01, f + shift))
            h0, h1 = [0] * n, [0] * n
            for i in range(n):
                par = parents[i]
                if par is None:
                    fi = f1 if pop[i] else f0
                    h0[i] = 1 if u() < fi else 0
                    h1[i] = 1 if u() < fi else 0
                else:
                    a, b = par
                    h0[i] = (h0[a], h1[a])[below(2)]
                    h1[i] = (h0[b], h1[b])[below(2)]
            g = [a + b for a, b in zip(h0, h1)]
            for t in range(ntrait):
                if j in causal[t]:
                    e = eff[t][causal[t].index(j)]
                    col = gen[t]
                    for i in range(n): col[i] += e * g[i]
            row = bytearray((n + 3) // 4)
            nmiss = below(1 + n // 100)             # 0.5% missing on average
            miss = set(below(n) for _ in range(nmiss))
            for i in range(n):
                row[i >> 2] |= (1 if i in miss else code[g[i]]) << (2 * (i & 3))
            bed.write(row)
            a1, a0 = "ACGT"[below(4)], "ACGT"[below(4)]
            if a1 == a0: a0 = "T" if a1 != "T" else "C"
            bim.write("%d\trs%d\t0\t%d\t%s\t%s\n" % (chrom, j + 1, pos, a1, a0))
            if j % 5 == 0: sub.write("rs%d\n" % (j + 1))
    sex = [1 + rng.below(2) for _ in range(n)]
    age = [20 + rng.below(50) + rng.below(100) / 100.0 for _ in range(n)]
    phen = []
    for t in range(ntrait):
        phen.append([gen[t][i] + 0.02 * (age[i] - 45) * (t % 2) + 0.4 * (sex[i] - 1.5) + rng.normal() for i in range(n)])
    phen[1] = [0.6 * a + 0.8 * b for a, b in zip(phen[0], phen[1])]   # the second trait follows the first
    with open(p + ".fam", "w") as f:
        for i in range(n):
            cols = ["-9" if rng.u() < 0.01 else repr(round(phen[t][i], 6)) for t in range(ntrait)]
            f.write("F%d I%d 0 0 %d %s\n" % (i // 3 + 1, i + 1, sex[i], " ".join(cols)))
    with open(p + ".covar.txt", "w") as f:
        for i in range(n): f.write("1\t%s\t%d\n" % (repr(round(age[i], 6)), sex[i]))

if __name__ == "__main__": main()
