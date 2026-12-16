#!/usr/bin/env python3
"""A simulated cohort of any size from a seed: a PLINK fileset with population structure and
families, optionally with linkage disequilibrium, and summary statistics of simulated traits.
The reference script of step 4, tier 3, of the port-tool skill: copy it to
validation/synthetic/simulate.py of the tool and commit it with the list of cohorts it made.

  simulate.py --n 5000 --m 100000 --out PREFIX [--k 10] [--fst 0.1] [--admixed 0.3]
              [--related 0.2] [--duplicates 0.001] [--spectrum common|sequencing]
              [--missing 0.0] [--seed 1] [--chunk 2000]
              [--ld 0.98 [--founders 200]] [--spacing 1000]
              [--traits 2 [--causal 10] [--h2 0.1]]
              [--plan] [--force]

The model (Balding-Nichols subpopulations with admixture): every locus has an ancestral
allele frequency p; each of K subpopulations has its own frequency drawn from
Beta(p (1 - F) / F, (1 - p)(1 - F) / F) with F = --fst; every individual belongs to one
subpopulation (its label), and a fraction --admixed of them draw their ancestry from a
Dirichlet distribution over all K instead; a genotype is two draws of the allele with the
individual's own frequency. A share --related of the individuals come in families of eight
over three generations (four founders A, B, C, D of one subpopulation; X and Y, children of A
and B; Z, child of X and C; W, child of Y and D): parent and child, full siblings, grandparent
and grandchild, uncle or aunt, and first cousins, beside the unrelated. A share --duplicates
are copies of another individual (a sample genotyped twice, or identical twins).
--spectrum common draws p uniformly from 0.05 to 0.5 (a genotyping array); sequencing draws
it with density proportional to 1 / p from 1 / (4 n) to 0.5 (most variants rare, as
sequencing finds them). --missing sets that share of genotypes to missing, independently.

Without --ld the loci are independent: right for anything that sums over loci (kinship, FST,
a relationship matrix), useless for fine-mapping, conditional analysis, LD scores or
clumping. With --ld A (0 < A < 1, for example 0.98) neighbouring loci are correlated: every
subpopulation has --founders haplotypes whose alleles come from a latent value that keeps
the correlation A from one locus to the next (the founders with the lowest values carry the
allele, as many as the subpopulation's frequency says; the values are the same in every
subpopulation, so they share their LD and differ in frequency), and every haplotype of an individual
copies one founder and changes to another with probability (1 - A) / 2 per locus (an admixed
individual takes the subpopulation of each stretch from its own proportions). Children get
one haplotype of each parent, with a crossover every 5,000 loci on average. LD then falls
with distance in loci. Measured at --ld 0.995 with one subpopulation: mean r2 0.37 between
neighbours, 0.25 at 20 loci, 0.07 at 100, none at 500, and 7 % of neighbours above 0.8
(two loci are in strong LD only when their frequencies are close); 0.98 is gone by 100
loci, 0.999 reaches 500. Subpopulations that differ much (--fst 0.1) lower it: for work on
LD take one or a few subpopulations with a small --fst. Frequencies are multiples of
1 / founders, so variants rarer than that are monomorphic in the subpopulation. This is LD
of the right kind and range, not the LD of a real population: no hotspots, no long
haplotypes shared by descent, fewer pairs in near-perfect LD than a real panel has.

--traits T simulates T quantitative traits on the cohort and writes the summary statistics
of each: --causal variants drawn at random, effects from a normal distribution on the
standardised genotype, scaled to explain --h2 of the variance, the rest normal noise. Every
variant is then regressed on the trait alone (no covariates, so population structure
inflates the statistics, as in an unadjusted GWAS: with ten subpopulations at --fst 0.1 the
median chi-square was 1.1 to 5.7, the more LD the more; with three at 0.01 it was 1.4,
with one 1.3). The effect allele is the first allele of the variant file. The table has the columns of the GWAS
Catalog's harmonised format; a p-value below the smallest double is written from its
logarithm (as text such as 3.21e-400), which is how such tables store it. Compress with
bgzip and index with `tabix -s 1 -b 2 -e 2 -S 1` for the tools that read windows.

Writes PREFIX.bed/.bim/.fam, PREFIX.labs.txt (one label per individual), PREFIX.pedigree.tsv
(who is whose child or copy), with --traits PREFIX.pheno.tsv, PREFIX.traitT.sumstats.tsv and
PREFIX.traitT.causal.tsv, and PREFIX.sim.txt (the settings, the numpy version and the
SHA-256 of every data file: the same settings and numpy version give the same files; numpy
does not promise the same stream across versions, so the hash is what a reader checks).

Before anything is written, the memory this process may use, the cores and the free disk
are measured and compared with what the run needs; a run that does not fit stops (--force
runs it all the same). --plan prints the comparison and stops. What the tools under test
need at that size is not known to this script: measure them on a ladder of sizes (step 8).

Needs numpy only. Simulated data support claims about time and memory. Identity with the
original rests on the bundled cases and the public campaign."""
import argparse, hashlib, math, os, shutil, sys, time
import numpy as np

ap = argparse.ArgumentParser()
ap.add_argument("--n", type=int, required=True); ap.add_argument("--m", type=int, required=True); ap.add_argument("--out", required=True)
ap.add_argument("--k", type=int, default=10); ap.add_argument("--fst", type=float, default=0.1); ap.add_argument("--admixed", type=float, default=0.3)
ap.add_argument("--related", type=float, default=0.2); ap.add_argument("--duplicates", type=float, default=0.001)
ap.add_argument("--spectrum", choices=["common", "sequencing"], default="common"); ap.add_argument("--missing", type=float, default=0.0)
ap.add_argument("--seed", type=int, default=1); ap.add_argument("--chunk", type=int, default=2000)
ap.add_argument("--ld", type=float, default=0.0); ap.add_argument("--founders", type=int, default=200); ap.add_argument("--spacing", type=int, default=1)
ap.add_argument("--traits", type=int, default=0); ap.add_argument("--causal", type=int, default=10); ap.add_argument("--h2", type=float, default=0.1)
ap.add_argument("--plan", action="store_true"); ap.add_argument("--force", action="store_true")
a = ap.parse_args()
n, m, K, F, H, T = a.n, a.m, a.k, a.fst, a.founders, a.traits
if not 0 <= a.ld < 1: sys.exit("--ld must be 0 (independent loci) or between 0 and 1")
if T and not (0 < a.h2 < 1 and 1 <= a.causal <= m): sys.exit("--h2 must be between 0 and 1, --causal between 1 and --m")
if a.ld and K * H > 32767: sys.exit("--k times --founders must be below 32768")
if m * a.spacing > 2**31 - 1: sys.exit("the last position (--m times --spacing) is beyond what PLINK reads")

# ---- the machine, and whether the run fits it -------------------------------------------------
def memory_available():
    """Bytes this process may still use: the limit of its control group if it has one, else
    what the machine has free."""
    best = None
    try:
        for line in open("/proc/meminfo"):
            if line.startswith("MemAvailable:"): best = int(line.split()[1]) * 1024
    except OSError:
        pass
    for limit, used in (("/sys/fs/cgroup/memory.max", "/sys/fs/cgroup/memory.current"),
                        ("/sys/fs/cgroup/memory/memory.limit_in_bytes", "/sys/fs/cgroup/memory/memory.usage_in_bytes")):
        try:
            room = int(open(limit).read()) - int(open(used).read())
            if room < (best if best is not None else 1 << 62): best = room
        except (OSError, ValueError):
            pass
    return best

out_dir = os.path.dirname(os.path.abspath(a.out))
os.makedirs(out_dir, exist_ok=True)
cores = len(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else (os.cpu_count() or 1)
have_mem, have_disk = memory_available(), shutil.disk_usage(out_dir).free
bed_bytes = 3 + m * ((n + 3) // 4)
need_disk = bed_bytes + m * 20 + n * 60 + T * (m * 110 + n * 12)
rows = min(a.chunk, m)
need_mem = int(1.5e8 + rows * n * (18 if a.ld else 12)) + (max(3e8, 5.0 * n * 10 * T) if T else 0)   # peak of a chunk, measured, with room
need_s = n * m * ((85 if a.ld else 20) + (20 if T else 0)) * 1e-9                                       # one core; a guide only
gb = lambda b: "unknown" if b is None else f"{b / 1e9:.1f} GB"
plan = (f"this machine: {cores} cores (the simulation uses one), {gb(have_mem)} of memory available, {gb(have_disk)} free where the files go\n"
        f"the simulation: {gb(need_disk)} of files (the genotype file {gb(bed_bytes)}), about {gb(need_mem)} of memory, about {max(1, round(need_s / 60))} min\n")
fits = (have_mem is None or need_mem <= have_mem) and need_disk <= 0.9 * have_disk
if a.plan or not fits:
    sys.stderr.write(plan)
    if a.plan: sys.exit(0 if fits else 1)
    if not a.force: sys.exit("the run does not fit this machine: make it smaller (--n, --m, or --chunk for memory), or give --force")

# ---- the individuals ----------------------------------------------------------------------------
t0 = time.time()
rng = np.random.Generator(np.random.PCG64(a.seed))
# a home subpopulation, and for the admixed ones proportions over all of them
home = np.arange(n) % K
home.sort()
Q = np.zeros((n, K), dtype=np.float32)
Q[np.arange(n), home] = 1.0
mixed = rng.random(n) < a.admixed
if mixed.any():
    Q[mixed] = rng.dirichlet(np.full(K, 0.5), int(mixed.sum())).astype(np.float32)
# families: eight neighbours (so of one subpopulation, mostly) become A, B, C, D, X, Y, Z, W
father = np.full(n, -1); mother = np.full(n, -1); copy_of = np.full(n, -1); family = np.full(n, -1)
n_fam = int(a.related * n) // 8
starts = np.sort(rng.choice(n // 8, n_fam, replace=False)) * 8 if n_fam else np.array([], dtype=int)
for f, s0 in enumerate(starts):
    A, B, C, D, X, Y, Z, W = range(s0, s0 + 8)
    family[s0:s0 + 8] = f
    for child, pa, ma in ((X, A, B), (Y, A, B), (Z, X, C), (W, Y, D)):
        father[child], mother[child] = pa, ma
free = np.flatnonzero(family < 0)
n_dup = min(int(a.duplicates * n), len(free) // 2)
if n_dup:
    pick = rng.choice(free, 2 * n_dup, replace=False)
    copy_of[pick[:n_dup]] = pick[n_dup:]
is_child = father >= 0
gen1 = np.flatnonzero(is_child & ~is_child[np.maximum(father, 0)] & ~is_child[np.maximum(mother, 0)])   # X, Y
gen2 = np.setdiff1d(np.flatnonzero(is_child), gen1)                                                       # Z, W
dups = np.flatnonzero(copy_of >= 0)

# ---- the genotypes ------------------------------------------------------------------------------
def frequencies(L):
    if a.spectrum == "common":
        p = rng.uniform(0.05, 0.5, L)
    else:
        lo = 1.0 / (4 * n)
        p = lo * (0.5 / lo) ** rng.random(L)          # density proportional to 1 / p
    return rng.beta(p[:, None] * (1 - F) / F, (1 - p[:, None]) * (1 - F) / F, (L, K)).astype(np.float32)

def independent(L):
    """L loci without LD: every allele drawn with the individual's own frequency."""
    P = frequencies(L)
    pi = P @ Q.T                                        # L x n: every individual's own frequency
    g = (rng.random((L, n), dtype=np.float32) < pi).astype(np.uint8) + (rng.random((L, n), dtype=np.float32) < pi).astype(np.uint8)
    for kids in (gen1, gen2):                           # a child: one allele of each parent
        if len(kids):
            u = rng.random((2, L, len(kids)), dtype=np.float32)
            g[:, kids] = (u[0] < g[:, father[kids]] * np.float32(0.5)).astype(np.uint8) + (u[1] < g[:, mother[kids]] * np.float32(0.5)).astype(np.uint8)
    return g

def stretches(L, state, rate, draw):
    """For every column a value per locus that stays for a stretch and is drawn anew with
    probability `rate` per locus; `state` (the value before the first locus) is updated."""
    change = rng.random((L, len(state)), dtype=np.float32) < rate
    fresh = np.zeros(change.shape, dtype=state.dtype)
    where = np.nonzero(change)
    fresh[where] = draw(where[1])
    last = np.where(change, np.arange(L, dtype=np.int32)[:, None], np.int32(-1))
    np.maximum.accumulate(last, axis=0, out=last)       # the locus of the last change, or -1
    cols = np.arange(len(state))[None, :]
    val = np.where(last >= 0, fresh[np.maximum(last, 0), cols], state[None, :])
    state[:] = val[-1]
    return val

if a.ld:
    cumQ = np.cumsum(Q, axis=1)
    def founder(cols):                                  # a founder of a subpopulation drawn from the individual's proportions
        pop = np.minimum((rng.random(len(cols), dtype=np.float32)[:, None] > cumQ[cols]).sum(axis=1), K - 1)
        return (pop * H + rng.integers(0, H, len(cols))).astype(np.int16)
    latent = rng.standard_normal(H)                     # the founders' latent value at the locus before
    copied = [founder(np.arange(n)), founder(np.arange(n))]   # the founder each of the two haplotypes copies
    kids_all = np.concatenate([gen1, gen2])
    passed = [rng.integers(0, 2, len(kids_all)).astype(np.int8) for _ in (0, 1)]   # which haplotype father and mother pass on
    coin = lambda cols: rng.integers(0, 2, len(cols)).astype(np.int8)

def linked(L):
    """L loci in LD with each other and with the loci before them."""
    global latent
    P = frequencies(L)
    Z = np.empty((L, H))
    noise = rng.standard_normal((L, H)) * math.sqrt(1 - a.ld * a.ld)
    for l in range(L):
        latent = a.ld * latent + noise[l]
        Z[l] = latent
    rank = Z.argsort(axis=1).argsort(axis=1)            # the same order in every subpopulation: LD they share
    carries = ((rank[:, None, :] + 0.5) / H < P[:, :, None]).reshape(L, K * H).astype(np.uint8)
    lrow = np.arange(L)[:, None]
    hap = [carries[lrow, stretches(L, copied[h], (1 - a.ld) / 2, founder)] for h in (0, 1)]
    if len(kids_all):
        choice = [stretches(L, passed[h], 1 / 5000, coin) for h in (0, 1)]
        at = 0
        for kids in (gen1, gen2):                       # parents before their children
            for h, parent in ((0, father), (1, mother)):
                c = choice[h][:, at:at + len(kids)]
                hap[h][:, kids] = np.where(c == 0, hap[0][:, parent[kids]], hap[1][:, parent[kids]])
            at += len(kids)
    return hap[0] + hap[1]

def sha_of(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 22), b""): h.update(block)
    return h.hexdigest()

pad = (-n) % 4
sha = hashlib.sha256()
with open(a.out + ".bed", "wb") as bed:
    head = bytes([0x6c, 0x1b, 0x01]); bed.write(head); sha.update(head)
    for start in range(0, m, a.chunk):
        L = min(a.chunk, m - start)
        g = linked(L) if a.ld else independent(L)
        if len(dups):
            g[:, dups] = g[:, copy_of[dups]]
        code = np.array([3, 2, 0], dtype=np.uint8)[g]       # dosage 0, 1, 2 of the first allele as the codes of the file
        if a.missing > 0:
            code[rng.random((L, n), dtype=np.float32) < a.missing] = 1
        if pad:
            code = np.concatenate([code, np.zeros((L, pad), dtype=np.uint8)], axis=1)
        packed = (code[:, 0::4] | (code[:, 1::4] << 2) | (code[:, 2::4] << 4) | (code[:, 3::4] << 6)).tobytes()
        bed.write(packed); sha.update(packed)
        del g, code, packed
hashes = [("the genotype file", sha.hexdigest())]
pos = lambda i: i * a.spacing + 1
with open(a.out + ".bim", "w") as f:
    for i in range(m):
        f.write(f"1\ts{i + 1}\t0\t{pos(i)}\tA\tC\n")
name = lambda j: f"id{j + 1}" if j >= 0 else "0"
with open(a.out + ".fam", "w") as f, open(a.out + ".labs.txt", "w") as g:
    for i in range(n):
        f.write(f"pop{home[i] + 1}\tid{i + 1}\t{name(father[i])}\t{name(mother[i])}\t0\t-9\n"); g.write(f"pop{home[i] + 1}\n")
with open(a.out + ".pedigree.tsv", "w") as f:
    f.write("id\tfamily\tfather\tmother\tcopy_of\n")
    for i in np.flatnonzero((family >= 0) | (copy_of >= 0)):
        f.write(f"id{i + 1}\t{family[i] if family[i] >= 0 else '-'}\t{name(father[i])}\t{name(mother[i])}\t{name(copy_of[i])}\n")

# ---- traits and their summary statistics --------------------------------------------------------
def dosages(start, L):
    """Loci start .. start + L of the file just written: dosage of the first allele as doubles
    (0 where missing) and what is observed."""
    width = (n + 3) // 4
    raw = np.fromfile(a.out + ".bed", dtype=np.uint8, count=L * width, offset=3 + start * width).reshape(L, width)
    code = np.stack([(raw >> s) & 3 for s in (0, 2, 4, 6)], axis=2).reshape(L, 4 * width)[:, :n]
    return np.array([2.0, 0.0, 1.0, 0.0])[code], code != 1

def p_text(z):
    """The two-sided p-value of z as text, also below the smallest double."""
    p = math.erfc(abs(z) / math.sqrt(2))
    if p >= 1e-300: return f"{p:.6g}"
    log10p = (-z * z / 2 + math.log(2 / (abs(z) * math.sqrt(2 * math.pi))) + math.log1p(-1 / (z * z))) / math.log(10)
    e = math.floor(log10p)
    return f"{10 ** (log10p - e):.2f}e{e}"

if T:
    rng2 = np.random.Generator(np.random.PCG64([a.seed, 1]))     # its own stream: the genotypes do not depend on --traits
    causal = [np.sort(rng2.choice(m, a.causal, replace=False)) for _ in range(T)]
    effect = [rng2.standard_normal(a.causal) for _ in range(T)]
    step = max(1, min(a.chunk, int(2e7) // n))
    value = np.zeros((n, T))                             # the genetic value: the causal variants, standardised
    wanted = np.unique(np.concatenate(causal))
    for j in wanted:
        x, _ = dosages(int(j), 1)
        sd = x[0].std()
        if sd > 0:
            for t in range(T):
                hit = np.flatnonzero(causal[t] == j)
                if len(hit): value[:, t] += effect[t][hit[0]] * (x[0] - x[0].mean()) / sd
    sdv = value.std(axis=0); sdv[sdv == 0] = 1.0
    scale = math.sqrt(a.h2) / sdv
    Y = value * scale + rng2.standard_normal((n, T)) * math.sqrt(1 - a.h2)
    with open(a.out + ".pheno.tsv", "w") as f:
        f.write("FID\tIID\t" + "\t".join(f"trait{t + 1}" for t in range(T)) + "\n")
        for i in range(n):
            f.write(f"pop{home[i] + 1}\tid{i + 1}\t" + "\t".join(f"{v:.10g}" for v in Y[i]) + "\n")
    hashes.append(("the phenotype file", sha_of(a.out + ".pheno.tsv")))
    for t in range(T):
        with open(f"{a.out}.trait{t + 1}.causal.tsv", "w") as f:
            f.write("rsid\tbase_pair_location\teffect_on_standardised_genotype\n")
            for j, b in zip(causal[t], effect[t] * scale[t]):
                f.write(f"s{j + 1}\t{pos(int(j))}\t{b:.6g}\n")
    tables = [open(f"{a.out}.trait{t + 1}.sumstats.tsv", "w") for t in range(T)]
    for f in tables:
        f.write("chromosome\tbase_pair_location\teffect_allele\tother_allele\tbeta\tstandard_error\teffect_allele_frequency\tp_value\trsid\tn\n")
    Y2 = Y * Y
    for start in range(0, m, step):
        L = min(step, m - start)
        x, seen = dosages(start, L)
        seen = seen.astype(np.float64)
        cnt = seen.sum(axis=1)
        sx, sxx = x.sum(axis=1), (x * x).sum(axis=1)
        sy, syy, sxy = seen @ Y, seen @ Y2, x @ Y
        with np.errstate(divide="ignore", invalid="ignore"):
            cxx = sxx - sx * sx / cnt
            beta = (sxy - sx[:, None] * sy / cnt[:, None]) / cxx[:, None]
            rest = (syy - sy * sy / cnt[:, None]) - beta * beta * cxx[:, None]
            se = np.sqrt(rest / (cnt[:, None] - 2) / cxx[:, None])
            freq = sx / (2 * cnt)
        for t, f in enumerate(tables):
            lines = []
            for l in range(L):
                i = start + l
                if cnt[l] > 2 and cxx[l] > 0 and se[l, t] > 0:
                    lines.append(f"1\t{pos(i)}\tA\tC\t{beta[l, t]:.6g}\t{se[l, t]:.6g}\t{freq[l]:.6g}\t{p_text(beta[l, t] / se[l, t])}\ts{i + 1}\t{int(cnt[l])}\n")
                else:                                    # one genotype only: nothing to estimate
                    lines.append(f"1\t{pos(i)}\tA\tC\tNA\tNA\t{freq[l]:.6g}\tNA\ts{i + 1}\t{int(cnt[l])}\n")
            f.write("".join(lines))
    for t, f in enumerate(tables):
        f.close()
        hashes.append((f"the summary statistics of trait {t + 1}", sha_of(f.name)))

with open(a.out + ".sim.txt", "w") as f:
    f.write(f"simulate.py --n {n} --m {m} --k {K} --fst {F} --admixed {a.admixed} --related {a.related} --duplicates {a.duplicates} --spectrum {a.spectrum} --missing {a.missing} --seed {a.seed} --chunk {a.chunk}"
            + (f" --ld {a.ld} --founders {H}" if a.ld else "") + (f" --spacing {a.spacing}" if a.spacing != 1 else "")
            + (f" --traits {T} --causal {a.causal} --h2 {a.h2}" if T else "") + "\n")
    f.write(f"{n_fam} families of eight, {n_dup} copies\nnumpy {np.__version__}\n")
    for what, h in hashes:
        f.write(f"sha256 of {what}: {h}\n")
sys.stderr.write(f"simulated in {time.time() - t0:.0f} s\n")
print(open(a.out + ".sim.txt").read(), end="")
