#!/bin/bash
# SPDX-License-Identifier: GPL-3.0-or-later
# The scaling runs on simulated cohorts (docs/BENCHMARKS.md, "Scaling"): a ladder of people
# at 20,000 SNPs and a ladder of SNPs at 1,000 people, made by validation/synthetic/make_bench_data.py
# from the seeds of validation/synthetic/scaling_cohorts.tsv. Nothing of the data is committed; the hashes of
# the filesets are in validation/synthetic/scaling_cohorts.sha256 and are checked here (a cohort that is not in the
# list is added to it).
#
#   GEMMA=/path/to/gemma-0.98.5 bash validation/bench/scaling.sh WORK [programs, default gemma,exact,default,default4]
#
# Runs every case of scaling_cases.tsv with validation/public/03_campaign.py (which says how
# a run is timed) in WORK, and compares with validation/public/04_compare.py.
set -euo pipefail
W=${1:?a work directory}; PROGRAMS=${2:-gemma,exact,default,default4}
HERE=$(cd "$(dirname "$0")" && pwd)
SYN=$HERE/../synthetic
mkdir -p "$W/data"
grep -v '^#' "$SYN/scaling_cohorts.tsv" | tail -n +2 | while IFS=$'\t' read -r name people snps seed; do
  [ -s "$W/data/$name.bed" ] || python3 "$SYN/make_bench_data.py" "$W/data" "$name" "$people" "$snps" "$seed"
  for e in bed bim fam; do
    sum=$(sha256sum "$W/data/$name.$e" | cut -d' ' -f1)
    want=$(awk -v n="$name.$e" '$2 == n { print $1 }' "$SYN/scaling_cohorts.sha256" 2> /dev/null || true)
    if [ -z "$want" ]; then echo "$sum  $name.$e" >> "$SYN/scaling_cohorts.sha256"
    elif [ "$want" != "$sum" ]; then echo "HASH DIFFERS: $name.$e"; exit 1; fi
  done
done
python3 "$HERE/../public/03_campaign.py" --work "$W" --cases "$HERE/scaling_cases.tsv" --programs "$PROGRAMS"
python3 "$HERE/../public/04_compare.py" --work "$W" --cases "$HERE/scaling_cases.tsv" ${OUT:+--out "$OUT"}
