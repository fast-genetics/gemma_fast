#!/bin/bash
# SPDX-License-Identifier: GPL-3.0-or-later
# The bundled answer key: every case of tests/key/cases.tsv run by the pinned original, the
# released static executable of GEMMA 0.98.5 for Linux x86-64, on one thread with OpenBLAS's
# Haswell kernels. Writes tests/key/expected/<case>/ (the files of the case, its standard
# output and error, its exit status) and tests/key/manifest.tsv (size and SHA-256 of each;
# a file above 200 kB is in the manifest only, FULL=1 keeps it).
#
# A case whose name starts with `refused_` is one on which GEMMA has no defined result (it
# dies of a division by zero, or computes from memory it has not written): gemma_fast must
# refuse it with status 2 and write no file. GEMMA is run on it all the same, and only its
# exit status is kept, as a record: the rest may change from run to run.
#
#   GEMMA=/path/to/gemma-0.98.5-linux-static-AMD64 bash validation/key/make_key.sh
#
# Needs python3. The executable is checked by its SHA-256.
set -euo pipefail
cd "$(dirname "$0")/../.."
GEMMA=$(realpath "${GEMMA:?set GEMMA to the pinned executable}")
echo "ad3f3f43a2f8a1c00e71fae8f43676614170e06c99fc766a947acfe45605969b  $GEMMA" | sha256sum -c - > /dev/null
python3 validation/key/make_data.py tests/key/data
W=$(mktemp -d); trap 'rm -rf "$W"' EXIT
ln -s "$PWD/tests/key/data" "$W/data"; mkdir "$W/output"
python3 validation/key/extra_inputs.py "$W" "$GEMMA"
rm -rf tests/key/expected; mkdir -p tests/key/expected
: > tests/key/manifest.tsv
while IFS=$'\t' read -r name args; do
  case "$name" in ''|'#'*) continue;; esac
  before=$(ls "$W/output")
  set +e
  (cd "$W" && env --default-signal=INT OPENBLAS_CORETYPE=Haswell OPENBLAS_NUM_THREADS=1 "$GEMMA" $args -outdir output -o "$name" > "$W/stdout" 2> "$W/stderr")
  status=$?
  set -e
  E=tests/key/expected/$name; mkdir -p "$E"
  cp "$W/stdout" "$E/stdout"; cp "$W/stderr" "$E/stderr"; echo $status > "$E/status"
  case "$name" in
    refused_*) rm "$E/stdout" "$E/stderr"; for f in $(comm -13 <(echo "$before") <(ls "$W/output")); do rm "$W/output/$f"; done;;
    *) for f in $(comm -13 <(echo "$before") <(ls "$W/output")); do cp "$W/output/$f" "$E/$f"; done;;
  esac
  # the log without its lines on the machine and the clock (validation/key/log_filter.py)
  if [ -f "$E/$name.log.txt" ]; then python3 validation/key/log_filter.py < "$E/$name.log.txt" > "$E/log.tmp" && mv "$E/log.tmp" "$E/$name.log.txt"; fi
  for f in $(ls "$E"); do
    printf '%s\t%s\t%s\t%s\n' "$name" "$f" "$(wc -c < "$E/$f")" "$(sha256sum < "$E/$f" | cut -d' ' -f1)" >> tests/key/manifest.tsv
    # a file above 200 kB is kept as its hash only, unless FULL=1
    if [ -z "${FULL:-}" ] && [ "$(wc -c < "$E/$f")" -gt 200000 ]; then rm "$E/$f"; fi
  done
  echo "$name: status $status, $(ls "$E" | wc -l) files"
done < tests/key/cases.tsv
