#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-or-later
"""The input data of the bundled answer key: small synthetic cohorts, made the same on
every machine (a generator of its own, no numpy). Nothing here is real data.

    python3 validation/key/make_data.py tests/key/data

Sets (each as a PLINK fileset and as BIMBAM files, with phenotypes and covariates):
  small   150 people in families, 400 SNPs on 3 chromosomes, 4 traits; missing genotypes and
          phenotypes, SNPs that fail every filter (monomorphic, rare, mostly missing)
  tiny     12 people, 40 SNPs: the smallest runs, and those with nearly nothing left
  wide     60 people, 21,000 SNPs: more SNPs than one block of 20,000
  tall    600 people, 120 SNPs: matrices large enough for the blocked LAPACK routines
  flat    100 unrelated people, 3,000 SNPs, 8 traits, as a PLINK fileset only: traits that the
          relationship matrix of these SNPs explains nothing of, so that the likelihood is flat in
          lambda and the search for it wanders by rounding (the SNPs of flat.snps.txt, of which
          rs1279 ends without a result in GEMMA)
"""
import math, os, sys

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
    def normal(self):  # the sum of 12 uniforms: no library function, the same bits everywhere
        return sum(self.u() for _ in range(12)) - 6.0

def cohort(rng, n, m, nchr, ntrait, fam_share, miss_rate, odd):
    """Genotypes (m x n, None for missing), SNP table, phenotypes (n x ntrait), covariates."""
    # people: founders and children of two earlier people
    parents = []
    for i in range(n):
        if i >= 4 and rng.u() < fam_share: parents.append((rng.below(i), rng.below(i)))
        else: parents.append(None)
    pop = [rng.below(2) for _ in range(n)]
    geno, snps = [], []
    pos = 0
    for j in range(m):
        chrom = 1 + j * nchr // m
        pos = pos + 1 + rng.below(5000) if (j * nchr // m) == ((j - 1) * nchr // m) and j else 1000 + rng.below(5000)
        f = 0.02 + 0.96 * rng.u()
        shift = 0.15 * (rng.u() - 0.5)
        hap = []
        for i in range(n):
            if parents[i] is None:
                fi = min(0.99, max(0.01, f + (shift if pop[i] else -shift)))
                hap.append((1 if rng.u() < fi else 0, 1 if rng.u() < fi else 0))
            else:
                a, b = parents[i]
                hap.append((hap[a][rng.below(2)], hap[b][rng.below(2)]))
        g = [h[0] + h[1] for h in hap]
        kind = rng.below(40) if odd else 99
        if kind == 0: g = [0] * n                                   # monomorphic
        elif kind == 1: g = [2] * n
        elif kind == 2: g = [1 if i == j % n else 0 for i in range(n)]   # one carrier
        elif kind == 3: g = [1] * n                                 # all heterozygous
        g = [None if rng.u() < miss_rate else x for x in g]
        if kind == 4: g = [None if rng.u() < 0.5 else x for x in g]  # mostly missing
        if kind == 5: g = [None] * n
        geno.append(g)
        a1, a0 = "ACGT"[rng.below(4)], "ACGT"[rng.below(4)]
        if a1 == a0: a0 = "T" if a1 != "T" else "C"
        snps.append((chrom, "rs%d" % (j + 1), pos, a1, a0))
    # traits: a few causal SNPs, a family effect through them, noise; covariates age and sex
    sex = [1 + rng.below(2) for _ in range(n)]
    age = [20 + rng.below(50) + rng.below(100) / 100.0 for _ in range(n)]
    phen = []
    for t in range(ntrait):
        causal = [rng.below(m) for _ in range(5)]
        eff = [rng.normal() * 0.6 for _ in causal]
        col = []
        for i in range(n):
            y = 0.3 * rng.normal() if t else 0.0
            for c, e in zip(causal, eff):
                if geno[c][i] is not None: y += e * geno[c][i]
            y += 0.02 * (age[i] - 45) * (t % 2) + 0.4 * (sex[i] - 1.5) + rng.normal()
            col.append(y)
        phen.append(col)
    if ntrait > 1:  # the second trait follows the first, so that the two are correlated
        phen[1] = [0.6 * a + 0.8 * b for a, b in zip(phen[0], phen[1])]
    return geno, snps, phen, sex, age

def num(x): return repr(round(x, 6))

def write_set(out, name, rng, n, m, nchr, ntrait, fam_share=0.5, miss_rate=0.01, odd=True, pheno_miss=0.04, dosage=True, plink_only=None):
    geno, snps, phen, sex, age = cohort(rng, n, m, nchr, ntrait, fam_share, miss_rate, odd)
    miss = [[rng.u() < pheno_miss * (1 + t) for t in range(ntrait)] for _ in range(n)]
    p = os.path.join(out, name)
    # PLINK: .bed (variant-major; 00 hom A1, 10 het, 11 hom A2, 01 missing), .bim, .fam
    with open(p + ".bed", "wb") as f:
        f.write(bytes([0x6c, 0x1b, 0x01]))
        code = {0: 3, 1: 2, 2: 0, None: 1}   # the count is of A1, the first allele of .bim
        for g in geno:
            row = bytearray((n + 3) // 4)
            for i, x in enumerate(g): row[i // 4] |= code[x] << (2 * (i % 4))
            f.write(row)
    with open(p + ".bim", "w") as f:
        for c, rs, pos, a1, a0 in snps: f.write("%d\t%s\t0\t%d\t%s\t%s\n" % (c, rs, pos, a1, a0))
    with open(p + ".fam", "w") as f:   # every trait as a further column, -9 for missing
        for i in range(n):
            cols = ["-9" if miss[i][t] else num(phen[t][i]) for t in range(ntrait)]
            f.write("F%d I%d 0 0 %d %s\n" % (i // 3 + 1, i + 1, sex[i], " ".join(cols)))
    if plink_only is not None:   # the fileset and a list of SNPs for -snps, nothing else
        with open(p + ".snps.txt", "w") as f:
            for j in plink_only: f.write(snps[j][1] + "\n")
        return
    # BIMBAM: mean genotypes (the count of the first allele named), phenotypes, annotation
    with open(p + ".geno.txt", "w") as f:
        for (c, rs, pos, a1, a0), g in zip(snps, geno):
            f.write("%s, %s, %s, %s\n" % (rs, a1, a0, ", ".join("NA" if x is None else str(x) for x in g)))
    if dosage:
      with open(p + ".dosage.txt", "w") as f:   # the same with fractional dosages, tab-separated
        r2 = Rng(n * 31 + m)
        for (c, rs, pos, a1, a0), g in zip(snps, geno):
          f.write("%s\t%s\t%s\t%s\n" % (rs, a1, a0, "\t".join("NA" if x is None else ("%.3f" % min(2.0, max(0.0, x + 0.2 * (r2.u() - 0.5)))) for x in g)))
    with open(p + ".pheno.txt", "w") as f:
        for i in range(n): f.write("\t".join("NA" if miss[i][t] else num(phen[t][i]) for t in range(ntrait)) + "\n")
    with open(p + ".anno.txt", "w") as f:
        for c, rs, pos, a1, a0 in snps: f.write("%s, %d, %d\n" % (rs, pos, c))
    with open(p + ".covar.txt", "w") as f:   # intercept, age, sex; a missing covariate now and then
        for i in range(n):
            a = "NA" if rng.u() < 0.02 else num(age[i])
            f.write("1\t%s\t%d\n" % (a, sex[i]))
    with open(p + ".covar_noint.txt", "w") as f:
        for i in range(n): f.write("%s\t%d\n" % (num(age[i]), sex[i]))
    with open(p + ".snps.txt", "w") as f:    # a subset of SNPs, for -snps and -ksnps
        for j, s in enumerate(snps):
            if j % 3 != 1: f.write(s[1] + "\n")
    with open(p + ".gxe.txt", "w") as f:
        for i in range(n): f.write("%s\n" % num(rng.normal()))
    with open(p + ".weights.txt", "w") as f:
        for i in range(n): f.write("%s\n" % num(0.5 + rng.u()))

def main():
    out = sys.argv[1]
    os.makedirs(out, exist_ok=True)
    write_set(out, "small", Rng(1), 150, 400, 3, 4)
    write_set(out, "tiny", Rng(2), 12, 40, 2, 2, fam_share=0.3, miss_rate=0.02)
    write_set(out, "wide", Rng(3), 60, 21000, 4, 2, odd=False, miss_rate=0.002, dosage=False)
    write_set(out, "tall", Rng(4), 600, 120, 2, 3, fam_share=0.6)
    write_set(out, "flat", Rng(404), 100, 3000, 2, 8, fam_share=0.0, miss_rate=0.0, odd=False, pheno_miss=0.0, plink_only=range(1260, 1300))

if __name__ == "__main__": main()
