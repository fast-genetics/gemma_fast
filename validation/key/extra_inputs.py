#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-or-later
"""Inputs of the key that are made from a result of the original: the relationship matrix of
the small set in the "id id value" form of -km 2 (tests/key/data/small.k2.txt)."""
import os, subprocess, sys
w, gemma = sys.argv[1], sys.argv[2]
env = dict(os.environ, OPENBLAS_CORETYPE="Haswell", OPENBLAS_NUM_THREADS="1")
subprocess.run([gemma, "-bfile", "data/small", "-gk", "1", "-outdir", "output", "-o", "_k2"], cwd=w, env=env, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
ids = [l.split()[1] for l in open(os.path.join(w, "data/small.fam"))]
rows = [l.split() for l in open(os.path.join(w, "output/_k2.cXX.txt"))]
with open(os.path.join(w, "data/small.k2.txt"), "w") as f:
    for i in range(len(ids)):
        for j in range(i + 1):
            f.write("%s\t%s\t%s\n" % (ids[i], ids[j], rows[i][j]))
for x in os.listdir(os.path.join(w, "output")):
    if x.startswith("_k2"): os.remove(os.path.join(w, "output", x))
