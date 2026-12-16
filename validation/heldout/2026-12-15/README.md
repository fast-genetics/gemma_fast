# The held-out review of 15 December 2026

The set an independent reviewer made to judge gemma_fast against GEMMA 0.98.5, as the
[`review-port` skill](https://github.com/fast-genetics/skills/blob/main/plugins/fast-genetics/skills/review-port/SKILL.md)
asks, and what its two runs gave. The account is in
[docs/VALIDATION.md](../../../docs/VALIDATION.md#the-held-out-review). The set is spent: it was
fixed before the reviewer read the port and before the tool was run on it, and is public
from here on.

| File | Holds |
|---|---|
| `manifest.tsv`, `manifest.tsv.sha256` | the manifest whose hash was posted before the tool was run: the original and how it is called, every script, the downloads, every input, every call, every expected file |
| `make_set.py`, `simulate.py` | the inputs and the list of calls, from the public downloads and fixed seeds |
| `calls.json` | the 551 calls |
| `runner.py` | runs GEMMA (`--mode orig`) or the tool (`exact`, `default`) on every call |
| `common.py` | the rules of the comparison (its docstring) and what is taken out of a log |
| `collect.py`, `compare.py` | the expected files and the manifest from a run of GEMMA; a run of the tool against them |
| `classify_default.py`, `bounds.py` | written after the first run: the differences of the default mode by cause; the tests of one trait with 17 digits against the bounds of `tests/modes.rs` |
| `results/compare_exact.txt`, `compare_default.txt` | the first run (commit `5e753ea`) |
| `results/compare_exact2.txt`, `compare_default2.txt` | the run after the repairs (commit `a4e9378`) |
| `results/classify_default*.tsv`, `d17_bounds.txt`, `walltimes.txt` | the classification of each run, the bounds check, the time of each run |

The inputs (147 MB) and GEMMA's outputs (1 GB) are not here; the manifest holds the hash
of each, and the scripts make them again.

## Running it again

It needs Python 3 with numpy, the pinned GEMMA 0.98.5 (`container/original/`), and two
public files of the 1000 Genomes Project, phase 3, release 20130502: the genotypes of
chromosome 21 as `DL/kg/chr21.vcf.gz` and the sample panel as `DL/kg/panel.txt` (their
hashes are in the manifest).

```bash
python3 -I make_set.py DL set                       # set/in and set/calls.json
python3 -I runner.py --prog /path/to/gemma-0.98.5 --mode orig --calls set/calls.json --in set/in --out runs/orig
python3 -I collect.py runs/orig set expected manifest.tsv   # the expected files and the manifest
python3 -I runner.py --prog /path/to/gemma_fast --mode exact --calls set/calls.json --in set/in --out runs/exact
python3 -I compare.py set expected runs/exact
```

The hash of the manifest made this way must be the one in `manifest.tsv.sha256`. numpy's
generator is not promised across versions: the version used is in the manifest's inputs
(`in/README.txt`).
