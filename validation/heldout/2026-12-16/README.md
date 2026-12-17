# Independent review of gemma_fast 0.1.0, 16 December 2026

This is the set used for [issue 65](https://github.com/fast-genetics/skills/issues/65).
The reviewer fixed the calls, inputs and GEMMA answers before running the
[0.1.0 Linux executable](https://github.com/fast-genetics/gemma_fast/releases/tag/v0.1.0)
at `6e865e5`. The set is now public and spent. Use it for reproduction and regression
checks. The [validation report](../../../docs/VALIDATION.md) records the follow-up.

The frozen [manifest](manifest.json) has SHA-256
`16499d6a1d330f2715847c09ebd4afb3f6870f85ff7903c0a806b7ef855e296c`.
It includes every command, the expected exit and hashes, the inputs and the original
scripts. [protocol.txt](protocol.txt) and [helpers.py](helpers.py) define the comparison.
[results/first.json](results/first.json) preserves the unedited first verdict. Its
SHA-256 is in [SHA256SUMS](SHA256SUMS).

## First run

The 1,202 single calls included 901 random draws, one repeated command and the 31
individual references for seven additional batch calls. The inputs came from the
[GAPIT maize panel](https://github.com/jiabowang/GAPIT/tree/ddf839ada45b668d821a8e324d477f7fc54a6e71/Documents)
(281 individuals and 459 markers on chromosomes 7 and 9) and two simulations.
The [pinned simulator](https://github.com/fast-genetics/skills/blob/2591958169ec48389640c8b228c36de8657770cd/plugins/fast-genetics/skills/port-tool/references/simulate.py)
used seeds 648171 (123 individuals, 489 markers) and 105713 (311 individuals,
3,413 markers). No command in this set matched a command in the bundled key.

| Comparisons with a difference | Single calls | Batches |
|---|---:|---:|
| Exact vs GEMMA | 10 | 0 |
| Default vs exact, recorded | 1,130 | 7 |
| Default vs GEMMA, recorded | 1,137 | 7 |
| Default vs exact, after checking the header and elapsed time | 73 | 2 |
| Default vs GEMMA, after checking the header and elapsed time | 80 | 2 |

The frozen checker expected one space before the equals sign in the default mode
line. The binary writes two. The audit recognized that line in the saved outputs and
excluded the elapsed seconds at the end of the batch progress report. It used the
same files throughout. [results/audit.tsv](results/audit.tsv) lists the 80 affected
single calls and all seven batches. The first difference in each comparison gives
the file or stream followed by one-based `byte:line:column` positions. A dash means
no difference. The final column records the reviewer's assessment.

* Eight exact runs refused a multivariate calculation where GEMMA can read
  uninitialized memory. Two malformed annotations produced different diagnostics
  on stdout. Both programs exited 130 on each of those two calls.
* Of the 73 changes between modes, 58 came with a negative square root notice,
  five with other correction notices, two involved last digits and eight occurred
  on runs that stopped without naming the correction.
* The initial batch check used GEMMA's log counts. In `region`, `-loco 2` selected
  119 rows for four jobs and 118 for one. Both modes reported 466 and 460
  respectively. The replay counts each successful job's actual rows separately.

## Replay on the 0.1.1 candidate

On 16–17 December 2026 the replay used the same manifest, input hashes and GEMMA
answers on Linux x86-64. It checked the saved 0.1.0 outputs against the first
verdict before comparing the candidate. After an interruption it kept five
completed runs, repeated the two unfinished runs from the beginning and
completed all 2,418 runs. The locally built executable had SHA-256
`9c953f3ce0b43efd4407806b9a797db9aeb7ae28644be8906b2a2f814fe3b5ae`.

| Comparisons with a difference | Single calls | Batches |
|---|---:|---:|
| Exact vs GEMMA | 9 | 1 |
| Default vs exact, recorded | 1,129 | 7 |
| Default vs GEMMA, recorded | 1,135 | 7 |
| Default vs exact, after checking the header and elapsed time | 72 | 2 |
| Default vs GEMMA, after checking the header and elapsed time | 78 | 3 |

[The changes since 0.1.0](results/replay.tsv) list every affected call, its exits
and the files or streams that changed. A dash means unchanged. Both modes now
match GEMMA on `gzipall` and `idmiss`. Eight undefined multivariate cases still
give status 2 in exact mode. The ninth difference is a new refusal on damaged
gzip data. Of the 72 differences between modes, 65 had a `sqrt_negative`
notice, five named another correction and two changed only last digits.

The frozen checker uses GEMMA's log to predict `ns_test`, so it flags `region`
in both modes. Only the five job counts differ from those predictions. The
progress report uses the new counts as well. The separate check found 30
successful jobs per mode and all 30 counts matched the actual rows. The 31st
job stopped as expected. All association tables present in both releases were
identical within each mode, 1,072 in exact and 1,073 in default. The one removed
table was the exact result from the truncated gzip file.

The separate [public campaign on 0.1.1](../../../docs/VALIDATION.md#public-campaign-on-011)
has a [case table](results/public.tsv). `reference` follows the campaign's
`cases.tsv`. A dash in a status or output count marks a missing comparison
by design. The output counts compare exact with GEMMA. The row counts and
`unexplained_discrete` compare default with exact at normal output precision.
A dash in `corrections` means no named correction was recorded.

## Reproducing 0.1.0

Start at the repository root on Linux x86-64. The first run used AVX2 and FMA,
Python 3.12.14, NumPy 2.3.5, curl, gzip, sha256sum and a local Docker daemon.
Keep Python assertions enabled. Work in a fresh directory with no spaces in its path.
The public downloads and container build need network access. GEMMA runs offline
with one OpenBLAS thread in the [Docker adaptation](recipe/Dockerfile) of the
[pinned recipe](../../../container/original/gemma_original.def).

```sh
set -eu
work=$(mktemp -d)
binary="$PWD/target/release/gemma_fast"
cp -R validation/heldout/2026-12-16 "$work/original"
cd "$work/original"
sha256sum -c SHA256SUMS
sh fetch.sh
H=16499d6a1d330f2715847c09ebd4afb3f6870f85ff7903c0a806b7ef855e296c
python3 -B replay.py "$H"
python3 -B verdict.py "$H"
python3 -B audit.py
python3 -B confirm.py
```

The original selection used two lanes with a time limit on the random draws.
[replay.py](replay.py) uses the fixed list in the manifest and the longer timeout
used to complete three interrupted reference calls before freezing. It stops for a
changed input or GEMMA answer. The multivariate cases can depend on allocator state.
[verdict.py](verdict.py) runs both modes and writes a fresh `first.json` outside
`results/`. [audit.py](audit.py) records differences in the saved default outputs.
[confirm.py](confirm.py) checks the full normalized 0.1.0 outputs by digest and
regenerates `audit.tsv`, carrying over only the manual assessments. Batch elapsed
times can differ between runs.

## Checking a new build

Build the candidate with `cargo build --release --locked` at the repository root.
In the same shell and working directory as the reproduction, run

```sh
python3 -B check.py . "$binary" "$work/candidate"
```

[check.py](check.py) verifies the original comparison and uses the frozen runner
for both modes. It stores the new executable hash separately in `binary.sha256`.
The candidate directory must be new. Its `comparisons.json` gives the frozen
comparison, the audit and all changes against 0.1.0, including exits and messages.
For each successful batch job it lists the reported test count and the row count.
A changed result against 0.1.0 exits nonzero for inspection, including an intended
fix. For instance, correcting the five `region` job counts creates a difference
from the pre-filter count in GEMMA's log. Use `--compare-only` with the same
arguments to check saved outputs without running the candidate again.

## Small checks on the reviewed version

From the reproduction directory, run the following independently of the candidate.
The file-name example requires a filesystem with a 255-byte component limit.

```sh
set -eu
python3 -B small.py
(
    cd extra-batch
    python3 -B cross.py
    python3 -B repro.py
    python3 -B limited.py
    GEMMA_FAST_PLAIN=1 ../gemma_fast batch -bfile ../data/panel -k ../data/pl1.k \
        -lmm 4 -snps ../data/panel.list --traits 1-2 -outdir plain
    cat plain/result.jobs.tsv
)
git clone --depth 1 --branch v0.1.0 https://github.com/fast-genetics/gemma_fast.git port
test "$(git -C port rev-parse HEAD)" = 6e865e50663dae63677fa8ef8f58ecafd6c69203
python3 -B key_check.py
python3 -B allocator.py
python3 -B allocator.py --no-wrapper
python3 -B probes.py
```

* `small.py` compares valid and damaged gzip members, two distinct non-UTF-8 IDs
  and an invalid annotation with GEMMA.
* In `cross.py`, compare the first row and digest after switching the long job ID
  to trait 2 with those of the short ID and single-trait control. `repro.py` also
  checks a fresh directory. `limited.py` limits file size only in the child process.
* `key_check.py` verifies stored key files, checks overlap and regenerates nine
  small cases with GEMMA. `allocator.py` varies memory initialization on `joint` and
  checks how the original sweep treats an extra warning.
* `probes.py` tests the old public comparison with missing evidence and a changed
  standard error in one job. It inspects the runner's precision setting, counts
  recorded rows and checks the effects of two individual corrections.
