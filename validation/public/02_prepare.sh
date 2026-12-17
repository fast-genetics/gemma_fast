#!/bin/bash
# SPDX-License-Identifier: GPL-3.0-or-later
# The sets of the public campaign, from what 01_download.sh left in the work directory.
#
#   02_prepare.sh [work dir]
#
# Needs python3 with numpy and PLINK 2 (PLINK2=/path/to/plink2). Makes <work dir>/data:
#
#   mouse_hs1940.*    GEMMA's example as it is (PLINK fileset, BIMBAM mean genotypes
#                     compressed with gzip, phenotypes, annotation), and
#   mouse.covar.txt   an intercept and the sex of each mouse (column 5 of the .fam file)
#   mouse.ones.txt    a phenotype of 1 for every mouse, with which -gk makes the relationship
#                     matrix of all mice (a trait of the example is missing for 360 to 1,287)
#
#   The people of GEUVADIS who are in the 1000 Genomes 30x panel, with the expression of
#   the first 100 genes of chromosome 22 of the GEUVADIS table as traits 1 to 100 and of
#   two genes of the MHC, HLA-DQA1 and HLA-DQB1, as traits 101 and 102 (columns 6 to 107 of
#   every .fam file, and geuv.pheno.txt), named in geuv.genes.tsv:
#   geuv22, geuv6     chromosome 22, and chromosome 6 with the MHC: every single-nucleotide
#                     variant of frequency 1% or more among these people
#   geuv6.mhc.txt     the names of the SNPs of geuv6 in the MHC (6:28,510,120-33,480,577)
#   geuv_genome       the 22 autosomes, frequency 5% or more
#   geuv_thin         of geuv_genome, variants at least 10,000 base pairs apart
#   geuv_b.*          chromosomes 21 and 22 of geuv_genome, variants at least 1,000 base
#                     pairs apart, as BIMBAM mean genotypes (gzip), with their annotation
#                     and a list of the SNPs of chromosome 22 (geuv_b.snps22.txt)
#   geuv.covar.txt    an intercept, the sex, and one column for each of the populations
#                     FIN, GBR, TSI and YRI (CEU is the one without)
#
# Check every prepared input against the committed hashes before recording success.
set -euo pipefail
W=${1:-${GEMMA_FAST_PUBLIC:-$HOME/.cache/gemma_fast/public}}
HERE=$(cd "$(dirname "$0")" && pwd)
PLINK2=${PLINK2:-plink2}
D=$W/data; T=$W/tmp
mkdir -p "$D" "$T"

for f in bed bim fam geno.txt.gz pheno.txt anno.txt; do cp "$W/mouse/mouse_hs1940.$f" "$D/"; done
awk '{ print 1, $5 - 1 }' "$D/mouse_hs1940.fam" > "$D/mouse.covar.txt"
awk '{ print 1 }' "$D/mouse_hs1940.fam" > "$D/mouse.ones.txt"

# the traits, the .fam file with them, the covariates
python3 - "$W" <<'PY'
import gzip, sys
w = sys.argv[1]
people = [l.split()[1] for l in open(w + "/kg/kg22.fam")]
pop, sex = {}, {}
for l in open(w + "/kg/20130606_g1k_3202_samples_ped_population.txt"):
    f = l.split()
    pop[f[1]], sex[f[1]] = f[5], f[4]
rows, mhc = [], {}
with gzip.open(w + "/geuv/GD462.GeneQuantRPKM.50FN.samplename.resk10.txt.gz", "rt") as f:
    head = f.readline().split()
    col = [head.index(p) for p in people]
    for l in f:
        v = l.rstrip("\n").split("\t")
        if v[2] == "22" and len(rows) < 100: rows.append((v[0], v[3], [v[c] for c in col]))
        if v[0].split(".")[0] in ("ENSG00000196735", "ENSG00000179344"): mhc[v[0].split(".")[0]] = (v[0], v[3], [v[c] for c in col])
rows += [mhc["ENSG00000196735"], mhc["ENSG00000179344"]]
with open(w + "/data/geuv.genes.tsv", "w") as o:
    o.write("trait\tgene\tposition\n")
    for i, r in enumerate(rows): o.write("%d\t%s\t%s\n" % (i + 1, r[0], r[1]))
with open(w + "/data/geuv.pheno.txt", "w") as o, open(w + "/tmp/geuv.fam", "w") as fam, open(w + "/data/geuv.covar.txt", "w") as cv:
    for j, p in enumerate(people):
        y = " ".join(r[2][j] for r in rows)
        o.write(y + "\n")
        fam.write("%s %s 0 0 %s %s\n" % (p, p, sex[p], y))
        cv.write("1 %d %s\n" % (int(sex[p]) - 1, " ".join("1" if pop[p] == q else "0" for q in ("FIN", "GBR", "TSI", "YRI"))))
print(len(people), "people,", len(rows), "traits; populations:", {q: sum(pop[p] == q for p in people) for q in sorted(set(pop[p] for p in people))})
PY

for c in 22 6; do
  cp "$W/kg/kg$c.bed" "$D/geuv$c.bed"; cp "$W/kg/kg$c.bim" "$D/geuv$c.bim"; cp "$T/geuv.fam" "$D/geuv$c.fam"
done
# the SNPs of the MHC (GRCh38 6:28,510,120-33,480,577)
awk '$4 >= 28510120 && $4 <= 33480577 { print $2 }' "$D/geuv6.bim" > "$D/geuv6.mhc.txt"
for c in $(seq 1 22); do
  "$PLINK2" --memory 3000 --threads 2 --bfile "$W/kg/kg$c" --maf 0.05 --make-bed --out "$T/c$c" > /dev/null
done

# the autosomes one after the other in one fileset (the .bed files have the same people);
# the thinned set; the BIMBAM files
python3 - "$W" <<'PY'
import gzip, sys
import numpy as np
w = sys.argv[1]; d, t = w + "/data/", w + "/tmp/"
n = sum(1 for _ in open(t + "geuv.fam")); nb = (n + 3) // 4
fam = open(t + "geuv.fam").read()
g_bed, g_bim = open(d + "geuv_genome.bed", "wb"), open(d + "geuv_genome.bim", "w")
t_bed, t_bim = open(d + "geuv_thin.bed", "wb"), open(d + "geuv_thin.bim", "w")
g_bed.write(b"\x6c\x1b\x01"); t_bed.write(b"\x6c\x1b\x01")
counts = [0, 0, 0]
geno = gzip.GzipFile(d + "geuv_b.geno.txt.gz", "wb", compresslevel=6, mtime=0)
anno, snps22 = open(d + "geuv_b.anno.txt", "w"), open(d + "geuv_b.snps22.txt", "w")
# the four genotypes of a byte of a .bed file as counts of the first allele; missing does not occur
table = np.array([2, -1, 1, 0], dtype=np.int8)
for c in range(1, 23):
    bim = open(t + "c%d.bim" % c).read().splitlines()
    bed = np.fromfile(t + "c%d.bed" % c, dtype=np.uint8)[3:].reshape(len(bim), nb)
    g_bed.write(bed.tobytes()); g_bim.write("\n".join(bim) + "\n"); counts[0] += len(bim)
    pos = np.array([int(l.split()[3]) for l in bim])
    for space, kind in ((10000, 1), (1000, 2)):
        if kind == 2 and c < 21: continue
        keep, last = [], -10**9
        for i, p in enumerate(pos):
            if p - last >= space: keep.append(i); last = p
        counts[kind] += len(keep)
        if kind == 1:
            t_bed.write(bed[keep].tobytes()); t_bim.write("".join(bim[i] + "\n" for i in keep))
        else:
            for i in keep:
                f = bim[i].split()
                b = bed[i]
                two = np.stack([b & 3, (b >> 2) & 3, (b >> 4) & 3, (b >> 6) & 3], axis=1).reshape(-1)[:n]
                x = table[two]
                assert (x >= 0).all()
                geno.write((f[1] + ", " + f[4] + ", " + f[5] + ", " + ", ".join(map(str, x)) + "\n").encode())
                anno.write("%s, %s, %s\n" % (f[1], f[3], f[0]))
                if c == 22: snps22.write(f[1] + "\n")
for o in (g_bed, g_bim, t_bed, t_bim, geno, anno, snps22): o.close()
open(d + "geuv_genome.fam", "w").write(fam); open(d + "geuv_thin.fam", "w").write(fam)
print("geuv_genome %d variants, geuv_thin %d, geuv_b %d" % tuple(counts))
PY
rm -rf "$T"
(cd "$D" && sha256sum --check --strict "$HERE/prepared.sha256")
cp "$HERE/prepared.sha256" "$W/prepared.sha256"
wc -l "$D"/*.bim
echo "prepared: $(wc -l < "$W/prepared.sha256") files in $D, hashes in $W/prepared.sha256"
