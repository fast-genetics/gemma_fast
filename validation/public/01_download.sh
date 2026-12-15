#!/bin/bash
# SPDX-License-Identifier: GPL-3.0-or-later
# Download the public inputs of the campaign (docs/VALIDATION.md, "The public campaign"):
#
#   mouse/   the example of GEMMA's own repository at the tag v0.98.5: 1,940 mice of a
#            heterogeneous stock, 12,226 SNPs, as a PLINK fileset and as BIMBAM files
#   geuv/    GEUVADIS: the expression of 23,722 genes in lymphoblastoid cell lines of 462
#            people of the 1000 Genomes Project (E-GEUV-1, the table of the analysis:
#            RPKM, PEER residuals)
#   kg/      1000 Genomes, 30x high-coverage phased panel on GRCh38 (3,202 people): the
#            sample table, and of every autosome a PLINK fileset kg<chr> of the people who
#            have expression in GEUVADIS, with the biallelic single-nucleotide variants of
#            frequency 1% or more among them
#
# The 22 VCF files are 29.8 GB; each is converted as soon as it is there and then removed,
# so that about 10 GB of free disk are enough at any time with six at once. The SHA-256 of
# every file downloaded is written to <work dir>/downloads.sha256 and compared with the
# list beside this script (downloads.sha256); a file that is not in the list is recorded
# and reported.
#
#   01_download.sh [work dir] [downloads at once, default 6]
#
# Needs curl, python3 and PLINK 2 (PLINK2=/path/to/plink2; default: plink2 on the PATH).
# The next step is 02_prepare.sh.
set -euo pipefail
W=${1:-${GEMMA_FAST_PUBLIC:-$HOME/.cache/gemma_fast/public}}; J=${2:-6}
HERE=$(cd "$(dirname "$0")" && pwd)
export PLINK2=${PLINK2:-plink2} W HERE
mkdir -p "$W/mouse" "$W/geuv" "$W/kg"
touch "$W/downloads.sha256"

GEMMA_RAW=https://raw.githubusercontent.com/genetics-statistics/GEMMA/v0.98.5/example
GEUV=https://ftp.ebi.ac.uk/pub/databases/microarray/data/experiment/GEUV/E-GEUV-1/analysis_results
export KG=https://ftp.1000genomes.ebi.ac.uk/vol1/ftp/data_collections/1000G_2504_high_coverage

# fetch URL FILE: download (resuming), then check or record the hash
fetch () {
  local url=$1 out=$2 name sum want size
  name=$(basename "$out")
  if ! grep -q "  $name\$" "$W/downloads.sha256"; then
    for try in 1 2 3 4 5 6 7 8 9 10 11 12; do
      # a file that already has the size the server reports is complete (a transfer that
      # is continued from its end would be refused)
      size=$(curl -sIL --max-time 60 "$url" | tr -d '\r' | awk 'tolower($1) == "content-length:" { n = $2 } END { print n }')
      [ -n "$size" ] && [ "$size" = "$(stat -c %s "$out" 2> /dev/null)" ] && break
      curl -sSfL -C - -o "$out" "$url" && break
      [ "$try" = 12 ] && { echo "FAILED $url"; return 1; }
      sleep 20
    done
    sum=$(sha256sum "$out" | cut -d' ' -f1)
    want=$(awk -v n="$name" '$2 == n { print $1 }' "$HERE/downloads.sha256")
    if [ -z "$want" ]; then echo "NEW (not in the committed list): $sum  $name"
    elif [ "$want" != "$sum" ]; then echo "HASH DIFFERS: $name is $sum, the list has $want"; return 1; fi
    # one line per file; the lock keeps downloads that end together apart
    ( flock 9; echo "$sum  $name" >> "$W/downloads.sha256" ) 9> "$W/downloads.lock"
  fi
}
export -f fetch

for f in mouse_hs1940.bed mouse_hs1940.bim mouse_hs1940.fam mouse_hs1940.geno.txt.gz \
         mouse_hs1940.pheno.txt mouse_hs1940.anno.txt; do
  fetch "$GEMMA_RAW/$f" "$W/mouse/$f"
done
fetch "$GEUV/GD462.GeneQuantRPKM.50FN.samplename.resk10.txt.gz" "$W/geuv/GD462.GeneQuantRPKM.50FN.samplename.resk10.txt.gz"
fetch "$KG/20130606_g1k_3202_samples_ped_population.txt" "$W/kg/20130606_g1k_3202_samples_ped_population.txt"

# the people of GEUVADIS, as the header of its table names them
python3 - "$W" <<'PY'
import gzip, sys
w = sys.argv[1]
with gzip.open(w + "/geuv/GD462.GeneQuantRPKM.50FN.samplename.resk10.txt.gz", "rt") as f:
    ids = f.readline().split()[4:]
open(w + "/geuv/samples.txt", "w").write("".join(i + "\n" for i in ids))
print(len(ids), "people in the GEUVADIS table")
PY

# one chromosome: the VCF, its hash, the fileset of the GEUVADIS people, and the VCF removed
one_chr () {
  local c=$1 f
  f=1kGP_high_coverage_Illumina.chr$c.filtered.SNV_INDEL_SV_phased_panel.vcf.gz
  if [ -s "$W/kg/kg$c.bed" ] && grep -q "  $f\$" "$W/downloads.sha256"; then return 0; fi
  # a fileset without its line of the hash list is made again from a fresh download
  sed -i "/  $f\$/d" "$W/downloads.sha256"
  fetch "$KG/working/20220422_3202_phased_SNV_INDEL_SV/$f" "$W/kg/$f" || return 1
  gzip -t "$W/kg/$f" || { echo "DAMAGED $f (remove it and its line of downloads.sha256, and run again)"; return 1; }
  "$PLINK2" --memory 3000 --threads 1 --vcf "$W/kg/$f" --keep "$W/geuv/samples.txt" \
      --snps-only just-acgt --max-alleles 2 --maf 0.01 \
      --set-all-var-ids '@:#:$r:$a' --rm-dup exclude-all --make-bed --out "$W/kg/kg$c" > /dev/null \
      || { echo "PLINK 2 failed on chromosome $c, see $W/kg/kg$c.log"; return 1; }
  rm -f "$W/kg/$f" "$W/kg/kg$c.log"
  echo "chromosome $c: $(wc -l < "$W/kg/kg$c.bim") variants, $(wc -l < "$W/kg/kg$c.fam") people"
}
export -f one_chr
# chromosomes 22, 21 and 6 first: the smaller sets of 02_prepare.sh need only these
echo 22 21 6 20 19 18 17 16 15 14 13 12 11 10 9 8 7 5 4 3 2 1 | xargs -P "$J" -n 1 bash -c 'one_chr "$0"'

sort -k2 -o "$W/downloads.sha256" "$W/downloads.sha256"
for c in $(seq 1 22); do [ -s "$W/kg/kg$c.bed" ] || { echo "INCOMPLETE: chromosome $c"; exit 1; }; done
echo "downloads complete: $(wc -l < "$W/downloads.sha256") files hashed in $W/downloads.sha256"
