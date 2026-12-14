#!/bin/bash
# A runnable example on the synthetic set `small` of the answer key (150 people, 400 SNPs on
# three chromosomes, four traits; a PLINK fileset): the relationship matrix, the mixed model
# for one trait and for two traits together, and the linear model, each with all its tests.
# Compares what is written with examples/expected, which is GEMMA 0.98.5's own output.
#   ./examples/run.sh [path/to/gemma_fast]
set -euo pipefail
cd "$(dirname "$0")/.."
G=${1:-${CARGO_TARGET_DIR:-target}/release/gemma_fast}; [ -x "$G" ] || G=bin/gemma_fast
G=$(cd "$(dirname "$G")" && pwd)/$(basename "$G")
export GEMMA_FAST_EXACT=1   # GEMMA's numbers, to compare with its stored output
O=examples/out; rm -rf "$O"; mkdir -p "$O"
D=tests/key/data
"$G" -bfile $D/small -gk 1 -outdir $O -o gk1_small > /dev/null
"$G" -bfile $D/small -k $O/gk1_small.cXX.txt -lmm 4 -outdir $O -o lmm4_small > /dev/null
"$G" -bfile $D/small -k $O/gk1_small.cXX.txt -lmm 4 -n 1 2 -outdir $O -o mv4_small > /dev/null
"$G" -bfile $D/small -lm 4 -outdir $O -o lm4_small > /dev/null
for f in gk1_small.cXX.txt lmm4_small.assoc.txt mv4_small.assoc.txt lm4_small.assoc.txt; do cmp $O/$f examples/expected/$f; done
echo "example: 4 files, each GEMMA's byte for byte: ok ($(($(wc -l < $O/lmm4_small.assoc.txt) - 1)) SNPs tested, results in $O)"
