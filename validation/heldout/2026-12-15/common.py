"""What of a run is compared, and how logs are made comparable. Fixed before the manifest hash.

Rules (from the wording of gemma_fast's AGENTS.md, sections "The two modes", "The usual run",
"`batch`: many traits", "Exit status, messages, files", read before the set was fixed):

1. Exit status: compared exactly (a death by signal N counts as 128 + N, as a shell reports it).
2. Standard output and standard error: compared byte for byte ("Standard output and standard
   error are GEMMA's, progress bar included"), except in batch, whose own lines are not GEMMA's.
3. Every file the run writes (under output/ or -outdir): the same names, and byte for byte.
4. PREFIX.log.txt: byte for byte after removing, in both, the lines the documents name as not
   GEMMA's: "## Build profile", "## GCC version", "## OpenBlas" and the lines on its kernel and
   threads ("##   arch", "##   threads", "##   parallel type"), the date ("## Date ="), and
   the computation times ("## total computation time", "## computation time break down",
   "##      time on ..."). Every other line is compared, "## Command Line Input" included
   (both programs are called as ../../gemma from the case directory).
5. batch: for each job, <outdir>/<job>.assoc.txt and <outdir>/<job>.log.txt byte for byte as
   in rule 3 and 4, where the first word after "## Command Line Input = " (the program) is
   replaced by PROGRAM in both; a job whose GEMMA run did not end with 0 has neither file. The
   table <outdir>/<prefix>.jobs.tsv: per job, job_id, n, status (ok when its run ended with 0,
   else error), exit (that status) and, for a job that ran, ni_test, n_cvt and ns_test as in
   that run's log. The exit status of batch: 0 when every job's run ended with 0, else 1.
6. notported: status 2 and a line "gemma_fast: the option -NAME of GEMMA is not ported" on
   standard output or standard error. undefined: status 2 and a line starting with
   "gemma_fast:". unlisted: either rules 1 to 4, or status 2 with a line starting with
   "gemma_fast:".
7. Exact mode is run with GEMMA_FAST_EXACT=1 in the environment (so the command line is the
   same as GEMMA's)."""
import re

DROP = re.compile(r"^(## Build profile|## GCC version|## OpenBlas|##   arch|##   threads|##   parallel type|## Date =|## total computation time|## computation time break down|##      time on )")
CMD = re.compile(rb"^(## Command Line Input = )(\S+)", re.M)

def norm_log(data: bytes, program_word=False) -> bytes:
    out = []
    for line in data.split(b"\n"):
        if DROP.match(line.decode("latin-1")):
            continue
        out.append(line)
    d = b"\n".join(out)
    if program_word:
        d = CMD.sub(rb"\1PROGRAM", d)
    return d

def is_log(path: str) -> bool:
    return path.endswith(".log.txt")
