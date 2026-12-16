#!/usr/bin/env python3
"""Held-out set for the review of gemma_fast against GEMMA 0.98.5: the inputs and the list of calls.

  python3 -I make_set.py DL_DIR OUT_DIR

DL_DIR holds the public downloads (kg/chr21.vcf.gz and kg/panel.txt of the 1000 Genomes phase 3
release 20130502). OUT_DIR gets in/ (every input file) and calls.json (the calls). Everything is
drawn from the seed below; numpy's version is written to in/README.txt.
Simulated cohorts come from simulate.py of the port-tool skill (copied beside this script)."""
import gzip, json, os, subprocess, sys, hashlib
import numpy as np

SEED = 20261215
DL, OUT = sys.argv[1], sys.argv[2]
IN = os.path.join(OUT, "in")
os.makedirs(IN, exist_ok=True)
HERE = os.path.dirname(os.path.abspath(__file__))
rng = np.random.default_rng(SEED)

def P(name): return os.path.join(IN, name)

# ------------------------------------------------------------------ writers
def write_bed(prefix, G, chrs, rs, pos, a1, a2, fam_rows):
    """G: individuals x snps, values 0,1,2 = copies of a1, -1 = missing."""
    n, m = G.shape
    code = np.zeros_like(G, dtype=np.uint8)
    code[G == 2] = 0; code[G == 1] = 2; code[G == 0] = 3; code[G < 0] = 1
    width = (n + 3) // 4
    pad = np.ones((width * 4, m), dtype=np.uint8) * 0
    pad[:n] = code
    pad = pad.T.reshape(m, width, 4)
    packed = (pad[:, :, 0] | (pad[:, :, 1] << 2) | (pad[:, :, 2] << 4) | (pad[:, :, 3] << 6)).astype(np.uint8)
    with open(prefix + ".bed", "wb") as f:
        f.write(bytes([0x6c, 0x1b, 0x01])); f.write(packed.tobytes())
    with open(prefix + ".bim", "w") as f:
        for j in range(m):
            f.write(f"{chrs[j]}\t{rs[j]}\t0\t{pos[j]}\t{a1[j]}\t{a2[j]}\n")
    with open(prefix + ".fam", "w") as f:
        for r in fam_rows: f.write(" ".join(r) + "\n")

def fmt(v, nd=6):
    return "NA" if v is None or (isinstance(v, float) and np.isnan(v)) else f"{v:.{nd}g}"

def write_bimbam(path, X, rs, a1, a2, sep=", ", nd=None, crlf=False, last_newline=True, gz=False):
    """X: individuals x snps of dosages (float, nan = missing)."""
    eol = "\r\n" if crlf else "\n"
    lines = []
    for j in range(X.shape[1]):
        vals = []
        for v in X[:, j]:
            if np.isnan(v): vals.append("NA")
            elif nd is None: vals.append(str(int(v)))
            else: vals.append(f"{v:.{nd}f}")
        lines.append(sep.join([rs[j], a1[j], a2[j]] + vals))
    text = eol.join(lines) + (eol if last_newline else "")
    if gz:
        with open(path, "wb") as f:
            f.write(gzip.compress(text.encode(), compresslevel=6, mtime=0))
    else:
        with open(path, "w", newline="") as f: f.write(text)

def write_table(path, rows, sep="\t", crlf=False):
    eol = "\r\n" if crlf else "\n"
    with open(path, "w", newline="") as f:
        for r in rows: f.write(sep.join(r) + eol)

def write_anno(path, rs, pos, chrs):
    with open(path, "w") as f:
        for r, p, c in zip(rs, pos, chrs): f.write(f"{r}, {p}, {c}\n")

def kinship_centered(Xd):
    X = Xd - Xd.mean(axis=0)
    return X @ X.T / X.shape[1]

def write_matrix(path, K, f="%.10g", gz=False):
    text = "\n".join("\t".join(f % v for v in row) for row in K) + "\n"
    if gz:
        with open(path, "wb") as fh: fh.write(gzip.compress(text.encode(), compresslevel=6, mtime=0))
    else:
        with open(path, "w") as fh: fh.write(text)

def simulate_traits(r, Xd, n_traits, causal, h2, rho=0.0):
    """Quantitative traits from standardised dosages; trait t>0 shares effects with trait 0 by rho."""
    n, m = Xd.shape
    Z = (Xd - Xd.mean(0)) / np.where(Xd.std(0) > 0, Xd.std(0), 1)
    idx = r.choice(m, causal, replace=False)
    base = r.standard_normal(causal)
    Y = np.zeros((n, n_traits))
    for t in range(n_traits):
        eff = rho * base + np.sqrt(1 - rho * rho) * r.standard_normal(causal) if t else base
        g = Z[:, idx] @ eff
        g = g / g.std() * np.sqrt(h2)
        Y[:, t] = g + r.standard_normal(n) * np.sqrt(1 - h2)
    return Y

# ------------------------------------------------------------------ public data: 1000 Genomes chr21
def read_kg():
    panel = [l.rstrip("\n").split("\t") for l in open(os.path.join(DL, "kg/panel.txt")) if not l.startswith("sample")]
    meta = {p[0]: (p[1], p[2], p[3]) for p in panel}
    vcf = os.path.join(DL, "kg/chr21.vcf.gz")
    # pass 1: candidate SNPs by the frequencies in INFO
    afr, sas = [], []
    with gzip.open(vcf, "rt") as f:
        for i, line in enumerate(f):
            if line[0] == "#":
                if line.startswith("#CHROM"): samples = line.rstrip("\n").split("\t")[9:]
                continue
            fs = line.split("\t", 8)
            if len(fs[3]) != 1 or len(fs[4]) != 1: continue
            info = dict(kv.split("=", 1) for kv in fs[7].split(";") if "=" in kv)
            if info.get("VT") != "SNP": continue
            a, s = float(info["AFR_AF"]), float(info["SAS_AF"])
            afr.append((i, a)); sas.append((i, s))
    r = np.random.default_rng([SEED, 1])
    poly = [i for i, a in afr if 0.003 <= a <= 0.997]
    mono = [i for i, a in afr if a == 0.0]
    pick_afr = set(r.choice(poly, 24960, replace=False).tolist()) | set(r.choice(mono, 40, replace=False).tolist())
    poly_s = [i for i, s in sas if 0.01 <= s <= 0.99 and i not in pick_afr]
    pick_sas = set(r.choice(poly_s, 8000, replace=False).tolist())
    rest = [i for i, a in afr if 0.01 <= a <= 0.99 and i not in pick_afr and i not in pick_sas]
    pick_big = set(r.choice(rest, 60000, replace=False).tolist())
    pick_all = set(r.choice(sorted(pick_big), 30000, replace=False).tolist())
    afr_cols = [k for k, s in enumerate(samples) if meta[s][1] == "AFR"]
    sas_cols = [k for k, s in enumerate(samples) if meta[s][1] == "SAS"]
    res = {"afr": [], "sas": [], "big": [], "all": []}
    with gzip.open(vcf, "rt") as f:
        for i, line in enumerate(f):
            if line[0] == "#": continue
            if i not in pick_afr and i not in pick_sas and i not in pick_big: continue
            fs = line.rstrip("\n").split("\t")
            gt = fs[9:]
            key = "afr" if i in pick_afr else ("sas" if i in pick_sas else "big")
            cols = sas_cols if key == "sas" else afr_cols
            d = np.array([(gt[k][0] == "1") + (gt[k][2] == "1") for k in cols], dtype=np.int8)
            rsid = fs[2] if fs[2] != "." else f"21:{fs[1]}"
            res[key].append((rsid, int(fs[1]), fs[3], fs[4], d))
            if i in pick_all:
                res["all"].append((rsid, int(fs[1]), fs[3], fs[4], np.array([(g[0] == "1") + (g[2] == "1") for g in gt], dtype=np.int8)))
    return samples, meta, afr_cols, sas_cols, res

samples, meta, afr_cols, sas_cols, kg = read_kg()

# KG-AFR as a PLINK fileset: 661 people, 25,000 SNPs of chr21
recs = kg["afr"]
G = np.stack([r_[4] for r_ in recs], axis=1).astype(np.int16)        # copies of ALT
n_afr, m_afr = G.shape
r = np.random.default_rng([SEED, 2])
flip = r.random(m_afr) < 0.3                                         # REF as A1 for 30 %
Gb = np.where(flip[None, :], 2 - G, G)
a1 = [rec[2] if fl else rec[3] for rec, fl in zip(recs, flip)]
a2 = [rec[3] if fl else rec[2] for rec, fl in zip(recs, flip)]
rs = [rec[0] for rec in recs]; pos = [rec[1] for rec in recs]
# missing genotypes in 2,500 SNPs (1 to 9 %), so that -miss acts
miss_snps = r.choice(m_afr, 2500, replace=False)
for j in miss_snps:
    rate = r.uniform(0.01, 0.09)
    Gb[r.random(n_afr) < rate, j] = -1
Xd = np.where(Gb < 0, np.nan, Gb).astype(float)
Xf = np.where(np.isnan(Xd), np.nanmean(Xd, axis=0)[None, :], Xd)
Y = simulate_traits(r, Xf[:, :m_afr], 3, 60, 0.5, rho=0.6)
# trait 3 binary; trait 4 with 15 % missing; trait 5: one SNP explains nearly all (p-value underflow)
strong = int(np.flatnonzero((np.nanmean(Xd, 0) > 0.6) & (np.nanmean(Xd, 0) < 1.4) & ~np.isin(np.arange(m_afr), miss_snps))[7])
t3 = (Y[:, 2] > np.median(Y[:, 2])).astype(float)
t4 = Y[:, 0] * 0.5 + r.standard_normal(n_afr) * 0.8
t4[r.random(n_afr) < 0.15] = np.nan
t5 = Xf[:, strong] * 3.0 + r.standard_normal(n_afr) * 0.01
iid = [samples[k] for k in afr_cols]
sex = [meta[s][2] for s in iid]
fam = []
for i, s in enumerate(iid):
    vals = [Y[i, 0], Y[i, 1], t3[i], t4[i], t5[i]]
    fam.append([meta[s][0], s, "0", "0", "1" if sex[i] == "male" else "2"] + ["-9" if np.isnan(v) else f"{v:.8g}" for v in vals])
write_bed(P("kg"), Gb, ["21"] * m_afr, rs, pos, a1, a2, fam)
# covariates: intercept, sex, a random continuous covariate with two missing values
cv = r.standard_normal(n_afr)
cov = [["1", "1" if sex[i] == "male" else "0", "NA" if i in (5, 400) else f"{cv[i]:.6f}"] for i in range(n_afr)]
write_table(P("kg.covar.txt"), cov)
# a covariate equal to the dosage of a SNP, to trigger -r2
twin = int(np.flatnonzero(~np.isin(np.arange(m_afr), miss_snps) & (np.nanmean(Xd, 0) > 0.3))[3])
write_table(P("kg.covar_snp.txt"), [["1", str(int(Gb[i, twin]))] for i in range(n_afr)])
# a covariate file with fewer rows than people (GEMMA reads outside its arrays)
write_table(P("kg.covar_short.txt"), cov[:500])
# -snps lists
write_table(P("kg.snps_2000.txt"), [[rs[j]] for j in sorted(r.choice(m_afr, 2000, replace=False))])
write_table(P("kg.snps_mixed.txt"), [[rs[j]] for j in r.choice(m_afr, 300, replace=False)] + [["rs_not_there_1"], ["rs_not_there_2"], [rs[10]], [rs[10]]])
# a kinship made independently of GEMMA, as n x n and as id id value
K_indep = kinship_centered(Xf)
write_matrix(P("kg.indep.K.txt"), K_indep)
write_matrix(P("kg.indep.K.txt.gz"), K_indep, gz=True)
with open(P("kg.indep.K3.txt"), "w") as f:
    for i in range(n_afr):
        for j in range(i, n_afr):
            if i == j or abs(K_indep[i, j]) > 0.02:
                f.write(f"{iid[i]}\t{iid[j]}\t{K_indep[i, j]:.8g}\n")
# its eigendecomposition, from numpy
ev, U = np.linalg.eigh(K_indep)
write_matrix(P("kg.indep.eigenD.txt"), ev[:, None], f="%.17g")
write_matrix(P("kg.indep.eigenU.txt"), U, f="%.17g")
# a kinship of the wrong size
write_matrix(P("kg.K_small.txt"), K_indep[:600, :600])
# the same fileset with the people in another order (bed, fam) and a phenotype that is constant
perm = r.permutation(n_afr)
write_bed(P("kg_perm"), Gb[perm], ["21"] * m_afr, rs, pos, a1, a2, [fam[i] for i in perm])
famc = [row[:5] + ["2.5"] for row in fam]
write_bed(P("kg_const"), Gb[:, :3000], ["21"] * 3000, rs[:3000], pos[:3000], a1[:3000], a2[:3000], famc)
fam_allmiss = [row[:5] + ["-9"] for row in fam]
write_bed(P("kg_allmiss"), Gb[:, :2000], ["21"] * 2000, rs[:2000], pos[:2000], a1[:2000], a2[:2000], fam_allmiss)
# extreme phenotype values (scale 1e150) and a fam with NA as missing
famx = [row[:5] + [f"{Y[i, 0] * 1e150:.8g}", "NA" if i % 7 == 0 else f"{Y[i, 1]:.8g}"] for i, row in enumerate(fam)]
write_bed(P("kg_extreme"), Gb[:, :5000], ["21"] * 5000, rs[:5000], pos[:5000], a1[:5000], a2[:5000], famx)
# duplicated SNP names
rs_dup = list(rs[:6000]);
for j in range(100, 6000, 500): rs_dup[j] = rs_dup[j - 1]
write_bed(P("kg_dupnames"), Gb[:, :6000], ["21"] * 6000, rs_dup, pos[:6000], a1[:6000], a2[:6000], fam)
# damaged .bed files: cut short, and a wrong magic number
raw = open(P("kg") + ".bed", "rb").read()
open(P("kg_cut.bed"), "wb").write(raw[: len(raw) - 5000])
for ext in ("bim", "fam"):
    open(P("kg_cut." + ext), "w").write(open(P("kg." + ext)).read())
open(P("kg_magic.bed"), "wb").write(bytes([0x6c, 0x1b, 0x00]) + raw[3:])
for ext in ("bim", "fam"):
    open(P("kg_magic." + ext), "w").write(open(P("kg." + ext)).read())

# KG-SAS as BIMBAM: 489 people, 8,000 SNPs (integer dosages; plain, gzip, CRLF, no last newline)
recs = kg["sas"]
Gs = np.stack([r_[4] for r_ in recs], axis=1).astype(float)
n_sas, m_sas = Gs.shape
rs_s = [rec[0] for rec in recs]; pos_s = [rec[1] for rec in recs]
a1s = [rec[3] for rec in recs]; a2s = [rec[2] for rec in recs]
Gs_m = Gs.copy()
for j in r.choice(m_sas, 400, replace=False):
    Gs_m[r.random(n_sas) < r.uniform(0.01, 0.12), j] = np.nan
write_bimbam(P("sas.geno.txt"), Gs_m, rs_s, a1s, a2s)
write_bimbam(P("sas.geno.txt.gz"), Gs_m, rs_s, a1s, a2s, gz=True)
write_bimbam(P("sas.geno_crlf.txt"), Gs_m[:, :3000], rs_s[:3000], a1s[:3000], a2s[:3000], crlf=True)
write_bimbam(P("sas.geno_nolast.txt"), Gs_m[:, :3000], rs_s[:3000], a1s[:3000], a2s[:3000], last_newline=False)
# alleles the other way round: 2 - dosage, alleles swapped
write_bimbam(P("sas.geno_swapped.txt"), 2 - Gs_m, rs_s, a2s, a1s)
write_anno(P("sas.anno.txt"), rs_s, pos_s, ["21"] * m_sas)
Gsf = np.where(np.isnan(Gs_m), np.nanmean(Gs_m, 0)[None, :], Gs_m)
Ys = simulate_traits(r, Gsf, 3, 40, 0.4, rho=0.5)
ph = []
for i in range(n_sas):
    row = [f"{Ys[i, t]:.7g}" for t in range(3)]
    if i % 11 == 3: row[1] = "NA"
    if i % 17 == 5: row[2] = "NA"
    ph.append(row)
write_table(P("sas.pheno.txt"), ph, sep=" ")
write_table(P("sas.pheno_crlf.txt"), ph, sep=" ", crlf=True)
cvs = r.standard_normal((n_sas, 2))
write_table(P("sas.covar.txt"), [["1", f"{cvs[i, 0]:.5f}", f"{cvs[i, 1]:.5f}"] for i in range(n_sas)], sep=" ")

# KG-BIG: the same 661 people with 60,000 other SNPs of chr21 (blocks of 20,000: three, the last full)
recs = kg["big"]
Gg = np.stack([r_[4] for r_ in recs], axis=1).astype(np.int16)
rg = np.random.default_rng([SEED, 5])
for j in rg.choice(Gg.shape[1], 3000, replace=False):
    Gg[rg.random(n_afr) < rg.uniform(0.005, 0.04), j] = -1
Xg = np.where(Gg < 0, np.nan, Gg).astype(float)
Xgf = np.where(np.isnan(Xg), np.nanmean(Xg, 0)[None, :], Xg)
Yg = simulate_traits(rg, Xgf, 3, 200, 0.7, rho=0.3)
famg = [row[:5] + [f"{Yg[i, t]:.8g}" if not (t == 2 and i % 13 == 0) else "-9" for t in range(3)] for i, row in enumerate(fam)]
write_bed(P("kgbig"), Gg, ["21"] * Gg.shape[1], [rec[0] for rec in recs], [rec[1] for rec in recs], [rec[3] for rec in recs], [rec[2] for rec in recs], famg)
write_table(P("kgbig.snps_3000.txt"), [[recs[j][0]] for j in sorted(rg.choice(len(recs), 3000, replace=False))])

# KG-ALL: every one of the 2,504 people of the release (five continental groups), 30,000 of those SNPs
recs = kg["all"]
Ga = np.stack([r_[4] for r_ in recs], axis=1).astype(np.int16)
ra = np.random.default_rng([SEED, 6])
Xa = Ga.astype(float)
Ya = simulate_traits(ra, Xa, 2, 100, 0.5, rho=0.4)
supers = sorted(set(meta[s_][1] for s_ in samples))
Ya[:, 1] += np.array([supers.index(meta[s_][1]) for s_ in samples]) * 0.5     # a trait that follows ancestry
fama = [[meta[s_][0], s_, "0", "0", "1" if meta[s_][2] == "male" else "2"] + [f"{Ya[i, t]:.8g}" for t in range(2)] for i, s_ in enumerate(samples)]
write_bed(P("kgall"), Ga, ["21"] * Ga.shape[1], [rec[0] for rec in recs], [rec[1] for rec in recs], [rec[2] for rec in recs], [rec[3] for rec in recs], fama)
write_table(P("kgall.covar.txt"), [["1", "1" if meta[s_][2] == "male" else "0"] for s_ in samples])
write_table(P("kgall.snps_1500.txt"), [[recs[j][0]] for j in sorted(ra.choice(len(recs), 1500, replace=False))])

# ------------------------------------------------------------------ simulated cohorts
def sim(name, *args):
    subprocess.run([sys.executable, "-I", os.path.join(HERE, "simulate.py"), "--out", P(name)] + list(args), check=True, stdout=subprocess.DEVNULL)

def read_bed(prefix, n, m):
    width = (n + 3) // 4
    raw = np.fromfile(prefix + ".bed", dtype=np.uint8, offset=3).reshape(m, width)
    code = np.stack([(raw >> s) & 3 for s in (0, 2, 4, 6)], axis=2).reshape(m, 4 * width)[:, :n].T
    return np.array([2.0, np.nan, 1.0, 0.0])[code]

BASES = [("A", "G"), ("C", "T"), ("G", "T"), ("A", "C"), ("T", "C"), ("G", "A")]
def dress(name, n, m, nchr, traits, extra_cols=()):
    """Spread the loci of a simulated fileset over nchr chromosomes, give them names and alleles,
    and put the traits in the .fam file. Returns dosages (copies of A1, nan missing)."""
    X = read_bed(P(name), n, m)
    rr = np.random.default_rng([SEED, hash_name(name)])
    chrs = np.repeat(np.arange(1, nchr + 1), int(np.ceil(m / nchr)))[:m]
    pos = np.zeros(m, dtype=int)
    for c in range(1, nchr + 1):
        k = np.flatnonzero(chrs == c)
        pos[k] = np.cumsum(rr.integers(50, 3000, len(k)))
    rsn = [f"{name}_snp{j + 1}" for j in range(m)]
    al = [BASES[rr.integers(len(BASES))] for _ in range(m)]
    fam_old = [l.split() for l in open(P(name) + ".fam")]
    Yt = np.loadtxt(P(name) + ".pheno.tsv", skiprows=1, usecols=range(2, 2 + traits), ndmin=2) if traits else np.zeros((n, 0))
    famr = []
    for i in range(n):
        vals = [f"{v:.8g}" for v in Yt[i]] + [c[i] for c in extra_cols]
        famr.append(fam_old[i][:5] + (vals if vals else ["-9"]))
    Gx = np.where(np.isnan(X), -1, X).astype(np.int16)
    write_bed(P(name), Gx, chrs.tolist(), rsn, pos.tolist(), [a[0] for a in al], [a[1] for a in al], famr)
    return X, chrs, pos, rsn, al, Yt

def hash_name(s): return int(hashlib.sha256(s.encode()).hexdigest()[:8], 16)

# SIM1: 500 people of four subpopulations with families and LD, three chromosomes, 12,000 SNPs
sim("sim1", "--n", "500", "--m", "12000", "--k", "4", "--fst", "0.08", "--admixed", "0.2", "--related", "0.25",
    "--duplicates", "0.004", "--missing", "0.01", "--ld", "0.98", "--founders", "150", "--spacing", "800",
    "--traits", "4", "--causal", "15", "--h2", "0.5", "--seed", "4242")
rr = np.random.default_rng([SEED, 3])
X1 = read_bed(P("sim1"), 500, 12000)
miss4 = ["-9" if rr.random() < 0.1 else f"{rr.standard_normal():.6g}" for _ in range(500)]
X1, chr1, pos1, rs1, al1, Y1 = dress("sim1", 500, 12000, 3, 4, extra_cols=(miss4,))
# BIMBAM copy of SIM1 with imputed-looking dosages, annotation, phenotypes, covariates
X1d = np.where(np.isnan(X1), np.nan, np.clip(X1 * 0.95 + rr.uniform(0, 0.1, X1.shape), 0, 2))
X1d[rr.random(X1.shape) < 0.003] = np.nan
write_bimbam(P("sim1.geno.txt.gz"), X1d, rs1, [a[0] for a in al1], [a[1] for a in al1], nd=3, gz=True)
write_anno(P("sim1.anno.txt"), rs1, pos1.tolist(), chr1.tolist())
write_table(P("sim1.pheno.txt"), [[f"{Y1[i, t]:.8g}" if not (t == 3 and i % 9 == 0) else "NA" for t in range(4)] for i in range(500)], sep="\t")
c1 = rr.standard_normal((500, 3))
write_table(P("sim1.covar.txt"), [["1"] + [f"{c1[i, k]:.6f}" for k in range(3)] for i in range(500)])
# an annotation file that lacks 30 SNPs, and one with an extra chromosome name
write_anno(P("sim1.anno_partial.txt"), rs1[30:], pos1[30:].tolist(), chr1[30:].tolist())

# SIM2: 160 people, 26,000 common SNPs without missing values, BIMBAM, for batches of 20,000
sim("sim2", "--n", "160", "--m", "26000", "--k", "1", "--related", "0", "--duplicates", "0", "--seed", "777",
    "--traits", "2", "--causal", "8", "--h2", "0.3")
X2, chr2, pos2, rs2, al2, Y2 = dress("sim2", 160, 26000, 2, 2)
write_bimbam(P("sim2.geno.txt"), X2, rs2, [a[0] for a in al2], [a[1] for a in al2])
write_anno(P("sim2.anno.txt"), rs2, pos2.tolist(), chr2.tolist())
write_table(P("sim2.pheno.txt"), [[f"{Y2[i, t]:.8g}" for t in range(2)] for i in range(160)])
ok2 = np.flatnonzero((np.nanmean(X2, 0) / 2 > 0.02) & (np.nanmean(X2, 0) / 2 < 0.98))
write_table(P("sim2.snps_20000.txt"), [[rs2[j]] for j in ok2[:20000]])
write_table(P("sim2.snps_20001.txt"), [[rs2[j]] for j in ok2[:20001]])

# SIM3: 300 people, a sequencing spectrum (many rare SNPs), 3 % missing, duplicates
sim("sim3", "--n", "300", "--m", "6000", "--k", "2", "--fst", "0.03", "--spectrum", "sequencing", "--missing", "0.03",
    "--duplicates", "0.02", "--related", "0.1", "--seed", "31337", "--traits", "2", "--causal", "5", "--h2", "0.6")
X3, chr3, pos3, rs3, al3, Y3 = dress("sim3", 300, 6000, 2, 2)
# -notsnp: BIMBAM values that are not genotypes (standardised, negative and above 2)
Z3 = (np.nan_to_num(X3[:, :1500]) - 1.0) * 2.7
write_bimbam(P("sim3.notsnp.txt"), Z3, rs3[:1500], ["X"] * 1500, ["Y"] * 1500, nd=4)
write_table(P("sim3.pheno.txt"), [[f"{Y3[i, 0]:.8g}"] for i in range(300)])

# TINY: 12 people, 40 SNPs
sim("tiny", "--n", "12", "--m", "40", "--k", "1", "--related", "0", "--duplicates", "0", "--seed", "5", "--traits", "2",
    "--causal", "3", "--h2", "0.5", "--force")
dress("tiny", 12, 40, 1, 2)

with open(P("README.txt"), "w") as f:
    f.write(f"made by make_set.py with seed {SEED}; numpy {np.__version__}\n")

# ------------------------------------------------------------------ the calls
calls = []
def call(name, kind, args, deps=(), skip_orig=False, env=None, jobs=None, note=""):
    assert all(c["name"] != name for c in calls), name
    calls.append(dict(name=name, kind=kind, args=args, deps=list(deps), skip_orig=skip_orig, env=env or {}, jobs=jobs, note=note))

# help texts
call("help_none", "help", [])
call("help_h", "help", ["-h"])
for i in range(1, 15): call(f"help_h{i}", "help", ["-h", str(i)])
call("help_license", "help", ["-license"])

KG = ["-bfile", "in/kg"]; SAS = ["-g", "in/sas.geno.txt", "-p", "in/sas.pheno.txt"]
SAS_GZ = ["-g", "in/sas.geno.txt.gz", "-p", "in/sas.pheno.txt", "-a", "in/sas.anno.txt"]
S1 = ["-bfile", "in/sim1"]; S1B = ["-g", "in/sim1.geno.txt.gz", "-p", "in/sim1.pheno.txt", "-a", "in/sim1.anno.txt"]

# relationship matrices
call("gk1_kg", "gk", KG + ["-gk", "1", "-o", "kg"])
call("gk2_kg", "gk", KG + ["-gk", "2", "-o", "kg"])
call("gk1_kg_n4", "gk", KG + ["-gk", "1", "-n", "4", "-o", "kgn4"], note="individuals with a missing trait 4 are left out of the filters")
call("gk1_kg_filters", "gk", KG + ["-gk", "1", "-maf", "0.05", "-miss", "0.02", "-o", "kgf"])
call("gk2_kg_hwe", "gk", KG + ["-gk", "2", "-hwe", "0.001", "-o", "kgh"])
call("gk1_kg_snps", "gk", KG + ["-gk", "1", "-snps", "in/kg.snps_2000.txt", "-o", "kgs"])
call("gk1_kg_covar", "gk", KG + ["-gk", "1", "-c", "in/kg.covar.txt", "-o", "kgc"])
call("gk1_sas", "gk", SAS + ["-gk", "1", "-o", "sas"])
call("gk2_sas_gz", "gk", SAS_GZ + ["-gk", "2", "-o", "sasgz"])
call("gk1_sim1", "gk", S1 + ["-gk", "1", "-o", "sim1"])
call("gk2_sim1_bimbam", "gk", S1B + ["-gk", "2", "-o", "sim1b"])
call("gk1_sim1_loco2", "gk", S1B + ["-gk", "1", "-loco", "2", "-o", "sim1loco2"])
call("gk1_sim1_bfile_loco", "gk", S1 + ["-gk", "1", "-loco", "3", "-a", "in/sim1.anno.txt", "-o", "sim1bl"])
call("gk1_sim2_bimbam", "gk", ["-g", "in/sim2.geno.txt", "-p", "in/sim2.pheno.txt", "-gk", "1", "-o", "sim2"], note="26,000 SNPs: the last block of 20,000 is not full")
call("gk1_sim3", "gk", ["-bfile", "in/sim3", "-gk", "1", "-o", "sim3"])
call("gk2_sim3_maf", "gk", ["-bfile", "in/sim3", "-gk", "2", "-maf", "0.1", "-miss", "0.1", "-o", "sim3m"])
call("gk1_sim3_notsnp", "gk", ["-g", "in/sim3.notsnp.txt", "-p", "in/sim3.pheno.txt", "-gk", "1", "-notsnp", "-o", "sim3ns"])
call("gk1_tiny", "gk", ["-bfile", "in/tiny", "-gk", "1", "-o", "tiny"])
call("gk1_kg_perm", "gk", ["-bfile", "in/kg_perm", "-gk", "1", "-o", "kgperm"])

# eigendecompositions
call("eigen_kg_c", "eigen", KG + ["-k", "dep_gk1_kg/kg.cXX.txt", "-eigen", "-o", "kg"], deps=["gk1_kg"])
call("eigen_kg_s_n4", "eigen", KG + ["-k", "dep_gk2_kg/kg.sXX.txt", "-eigen", "-n", "4", "-o", "kgn4"], deps=["gk2_kg"])
call("eigen_kg_indep_gz", "eigen", KG + ["-k", "in/kg.indep.K.txt.gz", "-eigen", "-o", "kgi"])
call("eigen_kg_km2", "eigen", KG + ["-k", "in/kg.indep.K3.txt", "-km", "2", "-eigen", "-o", "kgk3"])
call("eigen_sas", "eigen", SAS + ["-n", "2", "-k", "dep_gk1_sas/sas.cXX.txt", "-eigen", "-o", "sas"], deps=["gk1_sas"])
call("eigen_sim1", "eigen", S1 + ["-k", "dep_gk1_sim1/sim1.cXX.txt", "-eigen", "-o", "sim1"], deps=["gk1_sim1"])
call("eigen_tiny", "eigen", ["-bfile", "in/tiny", "-k", "dep_gk1_tiny/tiny.cXX.txt", "-eigen", "-o", "tiny"], deps=["gk1_tiny"])

# the mixed model, one trait, fixed calls
for t in (1, 2, 3, 4):
    call(f"lmm{t}_kg", "lmm", KG + ["-k", "dep_gk1_kg/kg.cXX.txt", "-lmm", str(t), "-o", f"kg{t}"], deps=["gk1_kg"])
call("lmm4_kg_covar", "lmm", KG + ["-k", "dep_gk1_kg/kg.cXX.txt", "-c", "in/kg.covar.txt", "-lmm", "4", "-o", "kgc"], deps=["gk1_kg"])
call("lmm4_kg_n3_binary", "lmm", KG + ["-k", "dep_gk2_kg/kg.sXX.txt", "-n", "3", "-lmm", "4", "-o", "kgb"], deps=["gk2_kg"])
call("lmm1_kg_n4_missing", "lmm", KG + ["-k", "dep_gk1_kg/kg.cXX.txt", "-n", "4", "-lmm", "1", "-o", "kgm"], deps=["gk1_kg"])
call("lmm4_kg_n5_strong", "lmm", KG + ["-k", "dep_gk1_kg/kg.cXX.txt", "-n", "5", "-lmm", "4", "-o", "kgstrong"], deps=["gk1_kg"], note="one SNP explains nearly all of the trait: p-values that underflow")
call("lmm4_kg_du", "lmm", KG + ["-d", "dep_eigen_kg_c/kg.eigenD.txt", "-u", "dep_eigen_kg_c/kg.eigenU.txt", "-lmm", "4", "-o", "kgdu"], deps=["eigen_kg_c"])
call("lmm2_kg_du_n4", "lmm", KG + ["-d", "dep_eigen_kg_s_n4/kgn4.eigenD.txt", "-u", "dep_eigen_kg_s_n4/kgn4.eigenU.txt", "-n", "4", "-lmm", "2", "-o", "kgdun4"], deps=["eigen_kg_s_n4"])
call("lmm1_kg_indep_du", "lmm", KG + ["-d", "in/kg.indep.eigenD.txt", "-u", "in/kg.indep.eigenU.txt", "-lmm", "1", "-o", "kgnd"])
call("lmm4_kg_km2", "lmm", KG + ["-k", "in/kg.indep.K3.txt", "-km", "2", "-lmm", "4", "-o", "kgk3"])
call("lmm3_kg_kgz", "lmm", KG + ["-k", "in/kg.indep.K.txt.gz", "-lmm", "3", "-snps", "in/kg.snps_mixed.txt", "-o", "kggz"])
call("lmm1_kg_r2", "lmm", KG + ["-k", "dep_gk1_kg/kg.cXX.txt", "-c", "in/kg.covar_snp.txt", "-lmm", "1", "-o", "kgr2"], deps=["gk1_kg"], note="a covariate equal to a SNP")
call("lmm1_kg_r2_off", "lmm", KG + ["-k", "dep_gk1_kg/kg.cXX.txt", "-c", "in/kg.covar_snp.txt", "-r2", "1", "-lmm", "1", "-o", "kgr2off"], deps=["gk1_kg"])
call("lmm4_kg_lambda", "lmm", KG + ["-k", "dep_gk1_kg/kg.cXX.txt", "-lmin", "0.01", "-lmax", "100", "-region", "25", "-lmm", "4", "-o", "kgl"], deps=["gk1_kg"])
call("lmm4_kg_outdir_silence", "lmm", KG + ["-k", "dep_gk1_kg/kg.cXX.txt", "-lmm", "4", "-outdir", "res_dir", "-silence", "-o", "kgo"], deps=["gk1_kg"])
call("lmm1_kg_pace", "lmm", KG + ["-k", "dep_gk1_kg/kg.cXX.txt", "-lmm", "1", "-pace", "500", "-snps", "in/kg.snps_2000.txt", "-o", "kgp"], deps=["gk1_kg"])
call("lmm4_sas", "lmm", SAS + ["-k", "dep_gk1_sas/sas.cXX.txt", "-lmm", "4", "-o", "sas"], deps=["gk1_sas"], note="BIMBAM without -a: chr and ps are -9")
call("lmm4_sas_gz_covar_n2", "lmm", SAS_GZ + ["-k", "dep_gk2_sas_gz/sasgz.sXX.txt", "-c", "in/sas.covar.txt", "-n", "2", "-lmm", "4", "-o", "sasc"], deps=["gk2_sas_gz"])
call("lmm1_sas_du_n2", "lmm", SAS + ["-n", "2", "-d", "dep_eigen_sas/sas.eigenD.txt", "-u", "dep_eigen_sas/sas.eigenU.txt", "-lmm", "1", "-o", "sasdu"], deps=["eigen_sas"])
call("lmm4_sas_swapped", "lmm", ["-g", "in/sas.geno_swapped.txt", "-p", "in/sas.pheno.txt", "-a", "in/sas.anno.txt", "-k", "dep_gk1_sas/sas.cXX.txt", "-lmm", "4", "-o", "sasswap"], deps=["gk1_sas"], note="alleles the other way round")
call("lmm4_sim1_covar", "lmm", S1 + ["-k", "dep_gk1_sim1/sim1.cXX.txt", "-lmm", "4", "-o", "s1"], deps=["gk1_sim1"])
call("lmm4_sim1_bimbam", "lmm", S1B + ["-k", "dep_gk2_sim1_bimbam/sim1b.sXX.txt", "-c", "in/sim1.covar.txt", "-n", "4", "-lmm", "4", "-o", "s1b"], deps=["gk2_sim1_bimbam"])
call("lmm4_sim1_loco2", "chain", S1B + ["-k", "dep_gk1_sim1_loco2/sim1loco2.cXX.txt", "-loco", "2", "-lmm", "4", "-o", "s1loco2"], deps=["gk1_sim1_loco2"])
call("lmm1_sim1_bfile_loco", "lmm", S1 + ["-k", "dep_gk1_sim1/sim1.cXX.txt", "-loco", "1", "-a", "in/sim1.anno.txt", "-lmm", "1", "-o", "s1bl"], deps=["gk1_sim1"], note="-loco with PLINK files does nothing in GEMMA")
call("lmm1_sim1_du", "lmm", S1 + ["-n", "2", "-d", "dep_eigen_sim1/sim1.eigenD.txt", "-u", "dep_eigen_sim1/sim1.eigenU.txt", "-lmm", "1", "-o", "s1du"], deps=["eigen_sim1"])
call("lmm4_sim1_n5_missing", "lmm", S1 + ["-k", "dep_gk1_sim1/sim1.cXX.txt", "-n", "5", "-lmm", "4", "-o", "s1n5"], deps=["gk1_sim1"])
call("lmm4_sim3", "lmm", ["-bfile", "in/sim3", "-k", "dep_gk1_sim3/sim3.cXX.txt", "-lmm", "4", "-o", "s3"], deps=["gk1_sim3"], note="rare SNPs, duplicated people")
call("lmm4_sim3_maf0", "lmm", ["-bfile", "in/sim3", "-k", "dep_gk1_sim3/sim3.cXX.txt", "-maf", "0", "-miss", "1", "-lmm", "4", "-o", "s3maf0"], deps=["gk1_sim3"])
call("lmm4_sim3_notsnp", "lmm", ["-g", "in/sim3.notsnp.txt", "-p", "in/sim3.pheno.txt", "-k", "dep_gk1_sim3/sim3.cXX.txt", "-notsnp", "-lmm", "4", "-o", "s3ns"], deps=["gk1_sim3"])
call("lmm4_tiny", "lmm", ["-bfile", "in/tiny", "-k", "dep_gk1_tiny/tiny.cXX.txt", "-lmm", "4", "-o", "tiny"], deps=["gk1_tiny"], note="12 people, 40 SNPs: very few SNPs")
call("lmm4_kg_perm_k", "lmm", ["-bfile", "in/kg_perm", "-k", "dep_gk1_kg/kg.cXX.txt", "-lmm", "4", "-snps", "in/kg.snps_2000.txt", "-o", "kgpk"], deps=["gk1_kg"], note="people reordered, kinship in the old order")
call("lmm1_sim2_20000", "lmm", ["-g", "in/sim2.geno.txt", "-p", "in/sim2.pheno.txt", "-a", "in/sim2.anno.txt", "-k", "dep_gk1_sim2_bimbam/sim2.cXX.txt", "-snps", "in/sim2.snps_20000.txt", "-lmm", "1", "-o", "s2a"], deps=["gk1_sim2_bimbam"], note="exactly 20,000 SNPs tested from BIMBAM")
call("lmm1_sim2_20001", "lmm", ["-g", "in/sim2.geno.txt", "-p", "in/sim2.pheno.txt", "-a", "in/sim2.anno.txt", "-k", "dep_gk1_sim2_bimbam/sim2.cXX.txt", "-snps", "in/sim2.snps_20001.txt", "-lmm", "1", "-o", "s2b"], deps=["gk1_sim2_bimbam"])
call("lmm4_sim2_all", "lmm", ["-g", "in/sim2.geno.txt", "-p", "in/sim2.pheno.txt", "-a", "in/sim2.anno.txt", "-k", "dep_gk1_sim2_bimbam/sim2.cXX.txt", "-n", "2", "-lmm", "4", "-o", "s2all"], deps=["gk1_sim2_bimbam"])
call("lmm1_sas_crlf", "hard", ["-g", "in/sas.geno_crlf.txt", "-p", "in/sas.pheno_crlf.txt", "-k", "dep_gk1_sas/sas.cXX.txt", "-n", "2", "-lmm", "1", "-o", "crlf"], deps=["gk1_sas"], note="carriage returns")
call("lmm1_sas_nolast", "hard", ["-g", "in/sas.geno_nolast.txt", "-p", "in/sas.pheno.txt", "-k", "dep_gk1_sas/sas.cXX.txt", "-lmm", "1", "-o", "nolast"], deps=["gk1_sas"], note="no newline after the last line")
call("gk1_sas_nolast", "hard", ["-g", "in/sas.geno_nolast.txt", "-p", "in/sas.pheno.txt", "-gk", "1", "-o", "nolast"])
call("lmm4_kg_extreme", "hard", ["-bfile", "in/kg_extreme", "-k", "dep_gk1_kg/kg.cXX.txt", "-lmm", "4", "-o", "ext"], deps=["gk1_kg"], note="phenotype of scale 1e150")
call("lmm4_kg_extreme_n2", "hard", ["-bfile", "in/kg_extreme", "-k", "dep_gk1_kg/kg.cXX.txt", "-n", "2", "-lmm", "4", "-o", "extn2"], deps=["gk1_kg"], note="NA as missing in .fam")
call("lmm4_kg_const", "hard", ["-bfile", "in/kg_const", "-k", "dep_gk1_kg/kg.cXX.txt", "-lmm", "4", "-o", "const"], deps=["gk1_kg"], note="constant phenotype")
call("lmm1_kg_dupnames", "hard", ["-bfile", "in/kg_dupnames", "-k", "dep_gk1_kg/kg.cXX.txt", "-lmm", "1", "-o", "dup"], deps=["gk1_kg"])
call("lmm1_kg_dupnames_snps", "hard", ["-bfile", "in/kg_dupnames", "-k", "dep_gk1_kg/kg.cXX.txt", "-snps", "in/kg.snps_mixed.txt", "-lmm", "1", "-o", "dups"], deps=["gk1_kg"])
call("gk1_kg_dupnames", "hard", ["-bfile", "in/kg_dupnames", "-gk", "1", "-o", "dup"])
call("lmm1_kg_maf_all_out", "hard", KG + ["-k", "dep_gk1_kg/kg.cXX.txt", "-maf", "0.5", "-lmm", "1", "-o", "empty"], deps=["gk1_kg"], note="no SNP passes")
call("gk1_kg_allmiss", "error", ["-bfile", "in/kg_allmiss", "-gk", "1", "-o", "am"], note="every phenotype missing")
call("lmm1_kg_allmiss", "error", ["-bfile", "in/kg_allmiss", "-k", "dep_gk1_kg/kg.cXX.txt", "-lmm", "1", "-o", "am"], deps=["gk1_kg"])
call("gk1_kg_cut", "hard", ["-bfile", "in/kg_cut", "-gk", "1", "-o", "cut"], note="a .bed file cut short")
call("lmm1_kg_cut", "hard", ["-bfile", "in/kg_cut", "-k", "dep_gk1_kg/kg.cXX.txt", "-lmm", "1", "-o", "cut"], deps=["gk1_kg"])
call("lm1_kg_cut", "hard", ["-bfile", "in/kg_cut", "-lm", "1", "-o", "cut"])
call("gk1_kg_magic", "hard", ["-bfile", "in/kg_magic", "-gk", "1", "-o", "magic"], note="a .bed file whose third byte is 0")

# errors GEMMA stops on
call("err_unknown_option", "error", KG + ["-gk", "1", "-xyz", "-o", "e"])
call("err_maf_range", "error", KG + ["-gk", "1", "-maf", "0.7", "-o", "e"])
call("err_miss_range", "error", KG + ["-lm", "1", "-miss", "1.5", "-o", "e"])
call("err_lambda_order", "error", KG + ["-k", "dep_gk1_kg/kg.cXX.txt", "-lmm", "1", "-lmin", "10", "-lmax", "1", "-o", "e"], deps=["gk1_kg"])
call("err_pnr_range", "error", S1 + ["-k", "dep_gk1_sim1/sim1.cXX.txt", "-lmm", "1", "-n", "1", "2", "-pnr", "2", "-o", "e"], deps=["gk1_sim1"])
call("err_no_bfile", "error", ["-bfile", "in/does_not_exist", "-gk", "1", "-o", "e"])
call("err_no_geno", "error", ["-g", "in/does_not_exist.txt", "-p", "in/sas.pheno.txt", "-gk", "1", "-o", "e"])
call("err_no_pheno", "error", ["-g", "in/sas.geno.txt", "-p", "in/does_not_exist.txt", "-gk", "1", "-o", "e"])
call("err_no_kinship", "error", KG + ["-k", "in/does_not_exist.txt", "-lmm", "1", "-o", "e"])
call("err_no_covar", "error", KG + ["-k", "dep_gk1_kg/kg.cXX.txt", "-c", "in/does_not_exist.txt", "-lmm", "1", "-o", "e"], deps=["gk1_kg"])
call("err_no_snps_file", "error", KG + ["-k", "dep_gk1_kg/kg.cXX.txt", "-snps", "in/does_not_exist.txt", "-lmm", "1", "-o", "e"], deps=["gk1_kg"])
call("err_no_anno", "error", S1B[:4] + ["-a", "in/does_not_exist.txt", "-gk", "1", "-o", "e"])
call("err_kinship_size", "error", KG + ["-k", "in/kg.K_small.txt", "-lmm", "1", "-o", "e"])
call("err_eigen_two_traits", "error", KG + ["-k", "dep_gk1_kg/kg.cXX.txt", "-eigen", "-n", "1", "2", "-o", "e"], deps=["gk1_kg"])
call("err_loco_without_a", "error", S1B[:4] + ["-gk", "1", "-loco", "1", "-o", "e"])
call("err_pheno_column", "error", KG + ["-k", "dep_gk1_kg/kg.cXX.txt", "-n", "9", "-lmm", "1", "-o", "e"], deps=["gk1_kg"])
call("err_eigen_other_people", "error", S1 + ["-d", "dep_eigen_kg_c/kg.eigenD.txt", "-u", "dep_eigen_kg_c/kg.eigenU.txt", "-lmm", "1", "-o", "e"], deps=["eigen_kg_c"])
call("err_km2_bimbam", "error", SAS + ["-k", "in/kg.indep.K3.txt", "-km", "2", "-lmm", "1", "-o", "e"])
call("err_no_relatedness", "error", KG + ["-lmm", "1", "-o", "e"])
call("err_gk_value", "error", KG + ["-gk", "3", "-o", "e"])
call("err_lmm_value", "error", KG + ["-k", "dep_gk1_kg/kg.cXX.txt", "-lmm", "7", "-o", "e"], deps=["gk1_kg"])
call("err_lm_value", "error", KG + ["-lm", "6", "-o", "e"])
call("err_mv_singular", "error", KG + ["-k", "dep_gk1_kg/kg.cXX.txt", "-n", "1", "1", "-lmm", "1", "-snps", "in/kg.snps_2000.txt", "-o", "e"], deps=["gk1_kg"], note="the same trait twice")

# the multivariate model
call("mv1_sim1", "mvlmm", S1 + ["-k", "dep_gk1_sim1/sim1.cXX.txt", "-lmm", "1", "-n", "1", "2", "-o", "mv1"], deps=["gk1_sim1"])
call("mv2_sim1", "mvlmm", S1 + ["-k", "dep_gk1_sim1/sim1.cXX.txt", "-lmm", "2", "-n", "2", "3", "-o", "mv2"], deps=["gk1_sim1"])
call("mv3_sim1", "mvlmm", S1 + ["-k", "dep_gk1_sim1/sim1.cXX.txt", "-lmm", "3", "-n", "1", "3", "-o", "mv3"], deps=["gk1_sim1"])
call("mv4_sim1_three", "mvlmm", S1 + ["-k", "dep_gk1_sim1/sim1.cXX.txt", "-lmm", "4", "-n", "1", "2", "3", "-o", "mv4"], deps=["gk1_sim1"])
call("mv4_sim1_crt", "mvlmm", S1 + ["-k", "dep_gk1_sim1/sim1.cXX.txt", "-lmm", "4", "-n", "1", "2", "-crt", "-pnr", "0.01", "-o", "mvcrt"], deps=["gk1_sim1"])
call("mv1_sim1_covar_missing", "mvlmm", S1B + ["-k", "dep_gk2_sim1_bimbam/sim1b.sXX.txt", "-c", "in/sim1.covar.txt", "-lmm", "1", "-n", "1", "4", "-o", "mvc"], deps=["gk2_sim1_bimbam"])
call("mv4_sim1_du", "mvlmm", S1 + ["-d", "dep_eigen_sim1/sim1.eigenD.txt", "-u", "dep_eigen_sim1/sim1.eigenU.txt", "-lmm", "4", "-n", "3", "4", "-emi", "50", "-nri", "20", "-emp", "1e-6", "-nrp", "1e-6", "-o", "mvdu"], deps=["eigen_sim1"])
call("mv2_kg", "mvlmm", KG + ["-k", "dep_gk1_kg/kg.cXX.txt", "-c", "in/kg.covar.txt", "-lmm", "2", "-n", "1", "2", "-snps", "in/kg.snps_2000.txt", "-o", "mvkg"], deps=["gk1_kg"])
call("mv4_kg_n1_4", "mvlmm", KG + ["-k", "dep_gk2_kg/kg.sXX.txt", "-lmm", "4", "-n", "1", "4", "-snps", "in/kg.snps_2000.txt", "-crt", "-o", "mvkg4"], deps=["gk2_kg"])
call("mv1_sas_gz", "mvlmm", SAS_GZ + ["-k", "dep_gk2_sas_gz/sasgz.sXX.txt", "-lmm", "1", "-n", "1", "2", "3", "-o", "mvsas"], deps=["gk2_sas_gz"])
call("mv4_tiny", "mvlmm", ["-bfile", "in/tiny", "-k", "dep_gk1_tiny/tiny.cXX.txt", "-lmm", "4", "-n", "1", "2", "-o", "mvtiny"], deps=["gk1_tiny"])
call("mv1_kg_strong", "mvlmm", KG + ["-k", "dep_gk1_kg/kg.cXX.txt", "-lmm", "1", "-n", "1", "5", "-snps", "in/kg.snps_2000.txt", "-o", "mvstrong"], deps=["gk1_kg"])

# the linear model
for t in (1, 2, 3, 4):
    call(f"lm{t}_kg", "lm", KG + ["-lm", str(t), "-o", f"lm{t}"])
call("lm4_kg_covar_n4", "lm", KG + ["-lm", "4", "-c", "in/kg.covar.txt", "-n", "4", "-o", "lmc"])
call("lm1_kg_n5_strong", "lm", KG + ["-lm", "1", "-n", "5", "-o", "lmstrong"])
call("lm4_sas_gz", "lm", SAS_GZ + ["-lm", "4", "-n", "3", "-o", "lmsas"])
call("lm2_sim1_bimbam", "lm", S1B + ["-lm", "2", "-c", "in/sim1.covar.txt", "-o", "lms1"])
call("lm4_sim3_filters", "lm", ["-bfile", "in/sim3", "-lm", "4", "-maf", "0.002", "-miss", "0.2", "-hwe", "0.01", "-o", "lms3"])
call("lm4_tiny", "lm", ["-bfile", "in/tiny", "-lm", "4", "-o", "lmtiny"])
call("lm1_sas_crlf", "hard", ["-g", "in/sas.geno_crlf.txt", "-p", "in/sas.pheno_crlf.txt", "-lm", "1", "-n", "3", "-o", "lmcrlf"])

# random option sets for the one-trait tests
R = np.random.default_rng([SEED, 99])
datasets = [
    ("kg", KG, ["dep_gk1_kg/kg.cXX.txt", "dep_gk2_kg/kg.sXX.txt"], ["gk1_kg", "gk2_kg"], [1, 2, 3, 4, 5], "in/kg.covar.txt", "in/kg.snps_2000.txt"),
    ("sim1", S1, ["dep_gk1_sim1/sim1.cXX.txt"], ["gk1_sim1"], [1, 2, 3, 4, 5], "in/sim1.covar.txt", None),
    ("sim1b", S1B, ["dep_gk2_sim1_bimbam/sim1b.sXX.txt"], ["gk2_sim1_bimbam"], [1, 2, 3, 4], "in/sim1.covar.txt", None),
    ("sas", SAS_GZ, ["dep_gk1_sas/sas.cXX.txt", "dep_gk2_sas_gz/sasgz.sXX.txt"], ["gk1_sas", "gk2_sas_gz"], [1, 2, 3], "in/sas.covar.txt", None),
    ("sim3", ["-bfile", "in/sim3"], ["dep_gk1_sim3/sim3.cXX.txt"], ["gk1_sim3"], [1, 2], None, None),
]
for i in range(44):
    dname, base, ks, kdeps, cols, covf, snpsf = datasets[R.integers(len(datasets))]
    model = "lm" if R.random() < 0.25 else "lmm"
    a = list(base)
    deps = []
    if model == "lmm":
        kk = R.integers(len(ks)); a += ["-k", ks[kk]]; deps.append(kdeps[kk])
    a += [f"-{model}", str(R.integers(1, 5))]
    a += ["-n", str(cols[R.integers(len(cols))])]
    if covf and R.random() < 0.4: a += ["-c", covf]
    if R.random() < 0.3: a += ["-maf", str(R.choice(["0.001", "0.05", "0.2", "0.45"]))]
    if R.random() < 0.3: a += ["-miss", str(R.choice(["0", "0.02", "0.1", "1"]))]
    if R.random() < 0.25: a += ["-hwe", str(R.choice(["1e-6", "0.001", "0.05"]))]
    if R.random() < 0.15: a += ["-r2", str(R.choice(["0.5", "0.99", "1"]))]
    if model == "lmm" and R.random() < 0.25:
        lo, hi = R.choice([("1e-3", "1e3"), ("1e-6", "1e6"), ("0.5", "2"), ("1e-5", "10")])
        a += ["-lmin", lo, "-lmax", hi]
    if model == "lmm" and R.random() < 0.2: a += ["-region", str(R.choice([1, 3, 50]))]
    if snpsf and R.random() < 0.5: a += ["-snps", snpsf]
    if R.random() < 0.1: a += ["-notsnp"]
    a += ["-o", f"r{i}"]
    call(f"rand{i:02d}_{dname}_{model}", "random", a, deps=deps)

# chained as a user chains them: relationship matrix, decomposition, tests, all from one call's output
call("chain_sas_gk2", "chain", SAS_GZ + ["-n", "3", "-gk", "2", "-o", "c"])
call("chain_sas_eigen", "chain", SAS_GZ + ["-n", "3", "-k", "dep_chain_sas_gk2/c.sXX.txt", "-eigen", "-o", "c"], deps=["chain_sas_gk2"])
call("chain_sas_lmm", "chain", SAS_GZ + ["-n", "3", "-d", "dep_chain_sas_eigen/c.eigenD.txt", "-u", "dep_chain_sas_eigen/c.eigenU.txt", "-c", "in/sas.covar.txt", "-lmm", "4", "-o", "c"], deps=["chain_sas_eigen"])
call("chain_sim3_gk1", "chain", ["-bfile", "in/sim3", "-n", "2", "-gk", "1", "-o", "c"])
call("chain_sim3_eigen", "chain", ["-bfile", "in/sim3", "-n", "2", "-k", "dep_chain_sim3_gk1/c.cXX.txt", "-eigen", "-o", "c"], deps=["chain_sim3_gk1"])
call("chain_sim3_mv", "chain", ["-bfile", "in/sim3", "-d", "dep_chain_sim3_eigen/c.eigenD.txt", "-u", "dep_chain_sim3_eigen/c.eigenU.txt", "-lmm", "4", "-n", "1", "2", "-o", "c"], deps=["chain_sim3_eigen"])

# batch: many traits; the expected files are those of one GEMMA run per job
def batch(name, opts, jobs, extra=(), deps=(), prefix="result", note=""):
    targs = ["batch"] + opts + list(extra) + ["-o", prefix]
    call(name, "batch", targs, deps=deps, jobs=[dict(job_id=j, n=str(c), args=opts + ["-n", str(c), "-o", j]) for j, c in jobs], note=note)
batch("batch_kg_traits", KG + ["-k", "dep_gk1_kg/kg.cXX.txt", "-c", "in/kg.covar.txt", "-lmm", "4"],
      [(f"b1_{c}", c) for c in (1, 2, 3, 4, 5)], extra=["--traits", "1-5"], deps=["gk1_kg"], prefix="b1")
batch("batch_sim1_jobs", S1B + ["-k", "dep_gk2_sim1_bimbam/sim1b.sXX.txt", "-lmm", "1"],
      [("first", 1), ("fourth", 4), ("again", 2), ("third", 3)], extra=["--jobs", "in/sim1.jobs.tsv"], deps=["gk2_sim1_bimbam"], prefix="b2")
write_table(P("sim1.jobs.tsv"), [["job_id", "n"], ["first", "1"], ["fourth", "4"], ["again", "2"], ["third", "3"]])
batch("batch_kg_du_filters", KG + ["-d", "dep_eigen_kg_c/kg.eigenD.txt", "-u", "dep_eigen_kg_c/kg.eigenU.txt", "-lmm", "2", "-maf", "0.05", "-hwe", "0.001", "-outdir", "bres"],
      [(f"b3_{c}", c) for c in (1, 3, 4)], extra=["--traits", "1,3-4"], deps=["eigen_kg_c"], prefix="b3")
batch("batch_sas_missing_column", SAS_GZ + ["-k", "dep_gk1_sas/sas.cXX.txt", "-lmm", "3"],
      [(f"b4_{c}", c) for c in (1, 2, 3, 7)], extra=["--traits", "1-3,7"], deps=["gk1_sas"], prefix="b4", note="column 7 does not exist: that job stops")

# options GEMMA has that the tool documents as not ported: expected a refusal, status 2
call("np_bslmm", "notported", KG + ["-bslmm", "1", "-o", "e"], skip_orig=True)
call("np_vc", "notported", KG + ["-k", "dep_gk1_kg/kg.cXX.txt", "-vc", "1", "-o", "e"], deps=["gk1_kg"], skip_orig=True)
call("np_gxe", "notported", KG + ["-k", "dep_gk1_kg/kg.cXX.txt", "-gxe", "in/kg.covar.txt", "-lmm", "1", "-o", "e"], deps=["gk1_kg"], skip_orig=True)
call("np_predict", "notported", KG + ["-predict", "1", "-o", "e"], skip_orig=True)
call("np_debug", "notported", KG + ["-gk", "1", "-debug", "-o", "e"], skip_orig=True)
# input on which the tool documents that GEMMA has no defined result: expected status 2, gemma_fast: message
call("ud_covar_short", "undefined", KG + ["-k", "dep_gk1_kg/kg.cXX.txt", "-c", "in/kg.covar_short.txt", "-lmm", "1", "-o", "e"], deps=["gk1_kg"], skip_orig=True)
call("ud_loco_last", "undefined", S1B + ["-gk", "1", "-loco"], skip_orig=True)
call("ud_pace0", "undefined", KG + ["-lm", "1", "-pace", "0", "-o", "e"], skip_orig=True)
# options GEMMA has that neither table of the tool names: identical, or refused with status 2
call("ul_lmm9", "unlisted", KG + ["-k", "dep_gk1_kg/kg.cXX.txt", "-lmm", "9", "-snps", "in/kg.snps_2000.txt", "-o", "u9"], deps=["gk1_kg"])
call("ul_lmm5", "unlisted", KG + ["-k", "dep_gk1_kg/kg.cXX.txt", "-lmm", "5", "-o", "u5"], deps=["gk1_kg"])
call("err_ksnps_unrecognized", "error", KG + ["-gk", "1", "-ksnps", "in/kg.snps_2000.txt", "-o", "uk"], note="-ksnps is in GEMMA's help but not on its command line")
call("ul_nofpe", "unlisted", KG + ["-lm", "1", "-no-fpe-check", "-o", "uf"])
call("ul_sim2_lmm_loco", "unlisted", ["-g", "in/sim2.geno.txt", "-p", "in/sim2.pheno.txt", "-a", "in/sim2.anno.txt", "-k", "dep_gk1_sim2_bimbam/sim2.cXX.txt", "-loco", "1", "-lmm", "1", "-o", "s2loco"], deps=["gk1_sim2_bimbam"])

# a larger public fileset: 661 people, 60,000 SNPs
BG = ["-bfile", "in/kgbig"]
call("big_gk1", "gk", BG + ["-gk", "1", "-o", "big"])
call("big_gk2", "gk", BG + ["-gk", "2", "-n", "3", "-o", "big3"])
call("big_eigen", "eigen", BG + ["-k", "dep_big_gk1/big.cXX.txt", "-eigen", "-o", "big"], deps=["big_gk1"])
call("big_lmm4", "lmm", BG + ["-k", "dep_big_gk1/big.cXX.txt", "-c", "in/kg.covar.txt", "-lmm", "4", "-o", "big"], deps=["big_gk1"])
call("big_lmm1_du", "lmm", BG + ["-d", "dep_big_eigen/big.eigenD.txt", "-u", "dep_big_eigen/big.eigenU.txt", "-n", "2", "-lmm", "1", "-o", "bigdu"], deps=["big_eigen"])
call("big_lmm2_n3", "lmm", BG + ["-k", "dep_big_gk2/big3.sXX.txt", "-n", "3", "-lmm", "2", "-maf", "0.05", "-o", "big3"], deps=["big_gk2"])
call("big_lm4", "lm", BG + ["-lm", "4", "-c", "in/kg.covar.txt", "-o", "biglm"])
call("big_mv4", "mvlmm", BG + ["-k", "dep_big_gk1/big.cXX.txt", "-lmm", "4", "-n", "1", "2", "-snps", "in/kgbig.snps_3000.txt", "-o", "bigmv"], deps=["big_gk1"])
batch("batch_big_traits", BG + ["-k", "dep_big_gk1/big.cXX.txt", "-lmm", "1"], [(f"bb_{c}", c) for c in (1, 2, 3)],
      extra=["--traits", "1-3"], deps=["big_gk1"], prefix="bb", note="trait 3 has its own people")

# a second random draw: relationship matrices, decompositions, tests of one trait, several traits, batches
R2 = np.random.default_rng([SEED, 199])
gsets = [("kg", KG, [1, 2, 3, 4, 5]), ("sas", SAS_GZ, [1, 2, 3]), ("sim1", S1, [1, 2, 3, 4, 5]), ("sim1b", S1B, [1, 2, 3, 4]),
         ("sim3", ["-bfile", "in/sim3"], [1, 2]), ("big", BG, [1, 2, 3])]
for i in range(16):
    dname, base, cols = gsets[R2.integers(len(gsets))]
    a = list(base) + ["-gk", str(R2.integers(1, 3)), "-n", str(cols[R2.integers(len(cols))])]
    if R2.random() < 0.4: a += ["-maf", str(R2.choice(["0.002", "0.05", "0.3"]))]
    if R2.random() < 0.3: a += ["-miss", str(R2.choice(["0", "0.03", "1"]))]
    if R2.random() < 0.2: a += ["-hwe", str(R2.choice(["1e-4", "0.01"]))]
    if R2.random() < 0.2 and dname in ("kg", "big"): a += ["-c", "in/kg.covar.txt"]
    a += ["-o", f"g{i}"]
    call(f"rgk{i:02d}_{dname}", "random", a)
    if R2.random() < 0.6:
        n_ix = a.index("-n") + 1
        call(f"rgk{i:02d}_{dname}_eigen", "random", list(base) + ["-n", a[n_ix], "-k", f"dep_rgk{i:02d}_{dname}/g{i}.{'c' if a[a.index('-gk') + 1] == '1' else 's'}XX.txt", "-eigen", "-o", f"g{i}"], deps=[f"rgk{i:02d}_{dname}"])
        call(f"rgk{i:02d}_{dname}_lmm", "random", list(base) + ["-n", a[n_ix], "-d", f"dep_rgk{i:02d}_{dname}_eigen/g{i}.eigenD.txt", "-u", f"dep_rgk{i:02d}_{dname}_eigen/g{i}.eigenU.txt", "-lmm", str(R2.integers(1, 5)), "-o", f"g{i}"], deps=[f"rgk{i:02d}_{dname}_eigen"])

datasets2 = datasets + [("big", BG, ["dep_big_gk1/big.cXX.txt", "dep_big_gk2/big3.sXX.txt"], ["big_gk1", "big_gk2"], [1, 2, 3], "in/kg.covar.txt", "in/kgbig.snps_3000.txt")]
for i in range(70):
    dname, base, ks, kdeps, cols, covf, snpsf = datasets2[R2.integers(len(datasets2))]
    model = "lm" if R2.random() < 0.2 else "lmm"
    a = list(base); deps = []
    if model == "lmm":
        kk = R2.integers(len(ks)); a += ["-k", ks[kk]]; deps.append(kdeps[kk])
    a += [f"-{model}", str(R2.integers(1, 5)), "-n", str(cols[R2.integers(len(cols))])]
    if covf and R2.random() < 0.4: a += ["-c", covf]
    if R2.random() < 0.3: a += ["-maf", str(R2.choice(["0", "0.003", "0.08", "0.3"]))]
    if R2.random() < 0.3: a += ["-miss", str(R2.choice(["0.01", "0.04", "0.5"]))]
    if R2.random() < 0.25: a += ["-hwe", str(R2.choice(["1e-8", "1e-3", "0.2"]))]
    if R2.random() < 0.15: a += ["-r2", str(R2.choice(["0.1", "0.999", "0.999999"]))]
    if model == "lmm" and R2.random() < 0.3:
        lo, hi = R2.choice([("1e-4", "1e4"), ("1e-7", "1e7"), ("0.1", "1"), ("2", "50")])
        a += ["-lmin", lo, "-lmax", hi]
    if model == "lmm" and R2.random() < 0.25: a += ["-region", str(R2.choice([2, 5, 20, 100]))]
    if snpsf and R2.random() < 0.5: a += ["-snps", snpsf]
    if R2.random() < 0.08: a += ["-notsnp"]
    if R2.random() < 0.1: a += ["-silence"]
    a += ["-o", f"s{i}"]
    call(f"rnd{i:02d}_{dname}_{model}", "random", a, deps=deps)

mvsets = [("sim1", S1, ["dep_gk1_sim1/sim1.cXX.txt"], ["gk1_sim1"], [1, 2, 3, 4, 5], None, "in/sim1.covar.txt"),
          ("sim3", ["-bfile", "in/sim3"], ["dep_gk1_sim3/sim3.cXX.txt"], ["gk1_sim3"], [1, 2], None, None),
          ("kg", KG, ["dep_gk1_kg/kg.cXX.txt", "dep_gk2_kg/kg.sXX.txt"], ["gk1_kg", "gk2_kg"], [1, 2, 3, 4], "in/kg.snps_2000.txt", "in/kg.covar.txt"),
          ("big", BG, ["dep_big_gk1/big.cXX.txt"], ["big_gk1"], [1, 2, 3], "in/kgbig.snps_3000.txt", "in/kg.covar.txt"),
          ("sas", SAS_GZ, ["dep_gk1_sas/sas.cXX.txt"], ["gk1_sas"], [1, 2, 3], None, "in/sas.covar.txt")]
for i in range(24):
    dname, base, ks, kdeps, cols, snpsf, covf = mvsets[R2.integers(len(mvsets))]
    kk = R2.integers(len(ks))
    d = 2 if R2.random() < 0.75 or len(cols) < 3 else 3
    ns = sorted(R2.choice(cols, d, replace=False).tolist())
    a = list(base) + ["-k", ks[kk], "-lmm", str(R2.integers(1, 5)), "-n"] + [str(x) for x in ns]
    if snpsf: a += ["-snps", snpsf]
    elif dname in ("sim1", "sas") and R2.random() < 0.5: a += ["-maf", "0.2"]
    if covf and R2.random() < 0.4: a += ["-c", covf]
    if R2.random() < 0.3: a += ["-crt"]
    if R2.random() < 0.3: a += ["-pnr", str(R2.choice(["0.0001", "0.01", "0.05"]))]
    if R2.random() < 0.2: a += ["-emi", str(R2.choice([5, 200])), "-nri", str(R2.choice([3, 50]))]
    if R2.random() < 0.15: a += ["-emp", "0.01", "-nrp", "1e-7"]
    if R2.random() < 0.2: a += ["-miss", "0.01"]
    a += ["-o", f"mv{i}"]
    call(f"rmv{i:02d}_{dname}", "random", a, deps=[kdeps[kk]])

bsets = [("kg", KG, "dep_gk1_kg/kg.cXX.txt", "gk1_kg", [1, 2, 3, 4, 5], "in/kg.covar.txt"),
         ("sim1", S1, "dep_gk1_sim1/sim1.cXX.txt", "gk1_sim1", [1, 2, 3, 4, 5], "in/sim1.covar.txt"),
         ("sim1b", S1B, "dep_gk2_sim1_bimbam/sim1b.sXX.txt", "gk2_sim1_bimbam", [1, 2, 3, 4], "in/sim1.covar.txt"),
         ("sim3", ["-bfile", "in/sim3"], "dep_gk1_sim3/sim3.cXX.txt", "gk1_sim3", [1, 2], None)]
for i in range(5):
    dname, base, kf, kdep, cols, covf = bsets[R2.integers(len(bsets))]
    opts = list(base) + ["-k", kf, "-lmm", str(R2.integers(1, 5))]
    if covf and R2.random() < 0.5: opts += ["-c", covf]
    if R2.random() < 0.4: opts += ["-maf", "0.05"]
    if R2.random() < 0.3: opts += ["-miss", "0.02"]
    chosen = sorted(R2.choice(cols, min(len(cols), int(R2.integers(2, 5))), replace=False).tolist())
    batch(f"rbatch{i}_{dname}", opts, [(f"rb{i}_{c}", c) for c in chosen], extra=["--traits", ",".join(str(c) for c in chosen)], deps=[kdep], prefix=f"rb{i}")

# every person of the public release: 2,504 people
AL = ["-bfile", "in/kgall"]
call("all_gk1", "gk", AL + ["-gk", "1", "-o", "all"])
call("all_gk2", "gk", AL + ["-gk", "2", "-maf", "0.05", "-o", "all"])
call("all_eigen", "eigen", AL + ["-k", "dep_all_gk1/all.cXX.txt", "-eigen", "-o", "all"], deps=["all_gk1"])
call("all_lmm4_covar", "lmm", AL + ["-k", "dep_all_gk1/all.cXX.txt", "-c", "in/kgall.covar.txt", "-lmm", "4", "-o", "all"], deps=["all_gk1"])
call("all_lmm1_du_n2", "lmm", AL + ["-d", "dep_all_eigen/all.eigenD.txt", "-u", "dep_all_eigen/all.eigenU.txt", "-n", "2", "-lmm", "1", "-o", "alldu"], deps=["all_eigen"])
call("all_lmm2_s", "lmm", AL + ["-k", "dep_all_gk2/all.sXX.txt", "-n", "2", "-lmm", "2", "-snps", "in/kgall.snps_1500.txt", "-o", "alls"], deps=["all_gk2"])
call("all_lm4", "lm", AL + ["-lm", "4", "-n", "2", "-c", "in/kgall.covar.txt", "-o", "alllm"])
call("all_mv1", "mvlmm", AL + ["-k", "dep_all_gk1/all.cXX.txt", "-lmm", "1", "-n", "1", "2", "-snps", "in/kgall.snps_1500.txt", "-o", "allmv"], deps=["all_gk1"])
batch("batch_all", AL + ["-d", "dep_all_eigen/all.eigenD.txt", "-u", "dep_all_eigen/all.eigenU.txt", "-lmm", "4", "-snps", "in/kgall.snps_1500.txt"],
      [("ba_1", 1), ("ba_2", 2)], extra=["--traits", "1-2"], deps=["all_eigen"], prefix="ba")

# a third random draw of tests of one trait and of several
R3 = np.random.default_rng([SEED, 299])
for i in range(90):
    dname, base, ks, kdeps, cols, covf, snpsf = datasets2[R3.integers(len(datasets2))]
    model = "lm" if R3.random() < 0.15 else "lmm"
    a = list(base); deps = []
    if model == "lmm":
        kk = R3.integers(len(ks)); a += ["-k", ks[kk]]; deps.append(kdeps[kk])
    a += [f"-{model}", str(R3.integers(1, 5)), "-n", str(cols[R3.integers(len(cols))])]
    if covf and R3.random() < 0.5: a += ["-c", covf]
    if R3.random() < 0.35: a += ["-maf", str(R3.choice(["0.0005", "0.02", "0.1", "0.4"]))]
    if R3.random() < 0.3: a += ["-miss", str(R3.choice(["0", "0.005", "0.08", "0.9"]))]
    if R3.random() < 0.25: a += ["-hwe", str(R3.choice(["1e-10", "1e-5", "0.1"]))]
    if R3.random() < 0.2: a += ["-r2", str(R3.choice(["0.01", "0.9", "0.99999"]))]
    if model == "lmm" and R3.random() < 0.3:
        lo, hi = R3.choice([("1e-3", "1e2"), ("1e-8", "1e8"), ("0.01", "0.5"), ("3", "30"), ("1e-5", "1e-5")])
        a += ["-lmin", lo, "-lmax", hi]
    if model == "lmm" and R3.random() < 0.25: a += ["-region", str(R3.choice([1, 4, 15, 200]))]
    if snpsf and R3.random() < 0.4: a += ["-snps", snpsf]
    if R3.random() < 0.06: a += ["-notsnp"]
    if R3.random() < 0.1: a += ["-pace", str(R3.choice([1, 50, 7000]))]
    a += ["-o", f"t{i}"]
    call(f"rnx{i:02d}_{dname}_{model}", "random", a, deps=deps)
for i in range(16):
    dname, base, ks, kdeps, cols, snpsf, covf = mvsets[R3.integers(len(mvsets))]
    kk = R3.integers(len(ks))
    d = 2 if R3.random() < 0.7 or len(cols) < 3 else 3
    ns = sorted(R3.choice(cols, d, replace=False).tolist())
    a = list(base) + ["-k", ks[kk], "-lmm", str(R3.integers(1, 5)), "-n"] + [str(x) for x in ns]
    if snpsf: a += ["-snps", snpsf]
    elif dname in ("sim1", "sas") and R3.random() < 0.6: a += ["-maf", "0.25"]
    if covf and R3.random() < 0.5: a += ["-c", covf]
    if R3.random() < 0.35: a += ["-crt"]
    if R3.random() < 0.3: a += ["-pnr", str(R3.choice(["0.001", "0.1", "1"]))]
    if R3.random() < 0.2: a += ["-emi", str(R3.choice([1, 30])), "-nri", str(R3.choice([1, 10]))]
    a += ["-o", f"mx{i}"]
    call(f"rmx{i:02d}_{dname}", "random", a, deps=[kdeps[kk]])

# a fourth random draw, to bring the original's time to about an hour; every public and simulated set, the 2,504 people included
datasets4 = datasets2 + [("all", AL, ["dep_all_gk1/all.cXX.txt", "dep_all_gk2/all.sXX.txt"], ["all_gk1", "all_gk2"], [1, 2], "in/kgall.covar.txt", "in/kgall.snps_1500.txt")]
R4 = np.random.default_rng([SEED, 399])
for i in range(70):
    dname, base, ks, kdeps, cols, covf, snpsf = datasets4[R4.integers(len(datasets4))]
    model = "lm" if R4.random() < 0.15 else "lmm"
    a = list(base); deps = []
    if model == "lmm":
        kk = R4.integers(len(ks)); a += ["-k", ks[kk]]; deps.append(kdeps[kk])
    a += [f"-{model}", str(R4.integers(1, 5)), "-n", str(cols[R4.integers(len(cols))])]
    if covf and R4.random() < 0.5: a += ["-c", covf]
    if R4.random() < 0.3: a += ["-maf", str(R4.choice(["0.001", "0.03", "0.15", "0.35"]))]
    if R4.random() < 0.3: a += ["-miss", str(R4.choice(["0", "0.01", "0.06", "0.7"]))]
    if R4.random() < 0.2: a += ["-hwe", str(R4.choice(["1e-12", "1e-4", "0.3"]))]
    if R4.random() < 0.15: a += ["-r2", str(R4.choice(["0.2", "0.95", "0.9999999"]))]
    if model == "lmm" and R4.random() < 0.3:
        lo, hi = R4.choice([("1e-2", "1e3"), ("1e-6", "1e2"), ("0.2", "5"), ("1e-4", "1e6")])
        a += ["-lmin", lo, "-lmax", hi]
    if model == "lmm" and R4.random() < 0.25: a += ["-region", str(R4.choice([2, 8, 30, 120]))]
    if snpsf and R4.random() < (0.8 if dname == "all" else 0.4): a += ["-snps", snpsf]
    if R4.random() < 0.05: a += ["-notsnp"]
    a += ["-o", f"q{i}"]
    call(f"rq{i:02d}_{dname}_{model}", "random", a, deps=deps)
for i in range(12):
    dname, base, ks, kdeps, cols, snpsf, covf = mvsets[R4.integers(len(mvsets))]
    kk = R4.integers(len(ks))
    d = 2 if R4.random() < 0.7 or len(cols) < 3 else 3
    ns = sorted(R4.choice(cols, d, replace=False).tolist())
    a = list(base) + ["-k", ks[kk], "-lmm", str(R4.integers(1, 5)), "-n"] + [str(x) for x in ns]
    if snpsf: a += ["-snps", snpsf]
    elif dname in ("sim1", "sas") and R4.random() < 0.6: a += ["-maf", "0.25"]
    if covf and R4.random() < 0.5: a += ["-c", covf]
    if R4.random() < 0.35: a += ["-crt"]
    if R4.random() < 0.25: a += ["-pnr", str(R4.choice(["0.005", "0.2"]))]
    a += ["-o", f"mq{i}"]
    call(f"rmq{i:02d}_{dname}", "random", a, deps=[kdeps[kk]])

json.dump(calls, open(os.path.join(OUT, "calls.json"), "w"), indent=1)
print(len(calls), "calls")
