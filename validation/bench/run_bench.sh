#!/usr/bin/env bash
# SPDX-License-Identifier: GPL-3.0-or-later
# Times GEMMA 0.98.5 and gemma_fast on one simulated set (validation/synthetic/make_bench_data.py),
# one run at a time, and compares every result file of gemma_fast with GEMMA's.
#
#   GEMMA=/path/to/gemma-0.98.5 GEMMA_FAST=target/release/gemma_fast \
#       bash validation/bench/run_bench.sh DATADIR NAME WORKDIR
#
# Writes WORKDIR/times.tsv: set, analysis, program, wall seconds, CPU seconds, peak MB, status.
# PROGRAMS (default "gemma plain t1 t4 all") chooses what is run: GEMMA on one thread with
# the Haswell kernels (the pinned original), gemma_fast with GEMMA_FAST_PLAIN=1, and with
# GEMMA_FAST_THREADS=1, 4 and unset (all cores). ANALYSES (default "gk lmm mvlmm lm").
# The program "fma" is not in the default list: GEMMA_FAST_FMA names a second binary, built
# with RUSTFLAGS="-C target-feature=+fma" (see docs/BENCHMARKS.md), run on four threads.
set -u
data=$(cd "$1" && pwd); name=$2; work=$3
here=$(cd "$(dirname "$0")" && pwd)
: "${GEMMA:?the pinned GEMMA binary}" "${GEMMA_FAST:?the gemma_fast binary}"
GEMMA_FAST=$(cd "$(dirname "$GEMMA_FAST")" && pwd)/$(basename "$GEMMA_FAST")
programs=${PROGRAMS:-gemma plain t1 t4 all}
analyses=${ANALYSES:-gk lmm mvlmm lm}
mkdir -p "$work" && cd "$work" || exit 1
d=$data/$name

run() {  # analysis program args...
    local analysis=$1 prog=$2; shift 2
    local -a cmd
    case $prog in
        gemma) cmd=(env --default-signal=INT OPENBLAS_CORETYPE=Haswell OPENBLAS_NUM_THREADS=1 "$GEMMA") ;;
        plain) cmd=(env GEMMA_FAST_PLAIN=1 "$GEMMA_FAST") ;;
        t1)    cmd=(env GEMMA_FAST_THREADS=1 "$GEMMA_FAST") ;;
        t4)    cmd=(env GEMMA_FAST_THREADS=4 "$GEMMA_FAST") ;;
        all)   cmd=("$GEMMA_FAST") ;;
        fma)   cmd=(env GEMMA_FAST_THREADS=4 "${GEMMA_FAST_FMA:?a binary built with +fma}") ;;
        *)     echo "unknown program $prog" >&2; exit 2 ;;
    esac
    python3 "$here/timed.py" times.tsv "$name	$analysis	$prog" -- "${cmd[@]}" "$@" -outdir "out_$prog" -o "$analysis"
}

for prog in $programs; do
    mkdir -p "out_$prog"
    for analysis in $analyses; do
        case $analysis in
            gk)    run gk "$prog" -bfile "$d" -gk 1 ;;
            # the tests read GEMMA's matrix, so that every program starts from the same file
            lmm)   run lmm "$prog" -bfile "$d" -k out_gemma/gk.cXX.txt -c "$d.covar.txt" -lmm 4 -n 1 ;;
            mvlmm) run mvlmm "$prog" -bfile "$d" -k out_gemma/gk.cXX.txt -c "$d.covar.txt" -lmm 4 -n 1 2 -snps "$d.snps_mv.txt" ;;
            lm)    run lm "$prog" -bfile "$d" -c "$d.covar.txt" -lm 4 ;;
        esac
    done
    if [ "$prog" != gemma ]; then
        for f in out_gemma/*.cXX.txt out_gemma/*.assoc.txt; do
            g=out_$prog/$(basename "$f")
            [ -e "$g" ] || continue
            if cmp -s "$f" "$g"; then echo "$name $prog $(basename "$f"): GEMMA's bytes"; else echo "$name $prog $(basename "$f"): DIFFERS"; fi
        done | tee -a compare.txt
    fi
done
