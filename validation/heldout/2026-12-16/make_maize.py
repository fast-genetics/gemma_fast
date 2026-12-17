#!/usr/bin/env python3
"""Build plain BIMBAM inputs for the independent GEMMA review.

Source (GAPIT maize diversity panel, Panzea, AGPv1):
https://raw.githubusercontent.com/jiabowang/GAPIT/ddf839ada45b668d821a8e324d477f7fc54a6e71/Documents/
Place the two original text files in data/ next to this script.
"""

import csv
import hashlib
import math
from pathlib import Path
import random

DATA = Path(__file__).resolve().parent / "data"
SEED = 648171
GENO = DATA / "mdp_genotype_test.hmp.txt"
TRAITS = DATA / "mdp_traits.txt"


def main():
    for path, digest in (
        (GENO, "871f756621f97cf0a7d6d98969c9b261785458ca401de7f74bf601444c03476a"),
        (TRAITS, "644ead8d53f237d2576e30cf686c434c04cb3687c3379fb7468074a16d2b8ebd"),
    ):
        if hashlib.sha256(path.read_bytes()).hexdigest() != digest:
            raise ValueError(f"unexpected source file: {path}")

    rng = random.Random(SEED)
    with TRAITS.open(newline="") as fp:
        traits = {row["Taxa"]: row for row in csv.DictReader(fp, delimiter="\t")}
    marker_names, annotations, genotypes, eligible = [], [], [], []
    with GENO.open(newline="") as fp:
        reader = csv.reader(fp, delimiter="\t")
        samples = next(reader)[11:]
        assert len(samples) == len(set(samples)) == 281
        for row in reader:
            name, alleles, chrom, pos = row[:4]
            if chrom not in ("7", "9"):
                continue
            assert name and not any(c.isspace() or c == "," for c in name)
            a, b = alleles.split("/")
            assert len(row[11:]) == len(samples)
            # NN and calls outside the declared allele pair are missing.
            calls = [x if len(x) == 2 and set(x) <= {a, b} else "" for x in row[11:]]
            n = sum(bool(x) for x in calls)
            count = sum(x.count(a) for x in calls)
            if count > n:
                a, b = b, a
                count = 2 * n - count
            dosages = [str(x.count(a)) if x else "NA" for x in calls]
            genotypes.append(",".join([name, a, b, *dosages]))
            annotations.append(",".join([name, pos, chrom]))
            marker_names.append(name)
            # Sample common, well-called variants for the inclusion list.
            if n >= 0.99 * len(samples) and count >= 0.20 * n:
                eligible.append(name)
    assert len(marker_names) == len(set(marker_names)) == 459

    phenotypes, covariates = [], []
    for sample in samples:
        values = []
        for col in ["EarDia", "dpoll", "EarHT"]:
            y = traits.get(sample, {}).get(col, "NaN")
            values.append(y if math.isfinite(float(y)) else "NA")
        values.append(f"{rng.gauss(0, 1):.10f}")
        phenotypes.append("\t".join(values))
        covariates.append(f"1\t{rng.uniform(-2, 2):.10f}")
    rng.shuffle(annotations)
    subset = rng.sample(eligible, 25)

    for suffix, lines in (("g", genotypes), ("p", phenotypes), ("a", annotations),
                          ("c", covariates), ("list", subset)):
        path = DATA / f"maize.{suffix}"
        path.write_text("\n".join(lines) + "\n", encoding="ascii")
        print(path.name, len(lines), path.stat().st_size, hashlib.sha256(path.read_bytes()).hexdigest())


if __name__ == "__main__":
    main()
