#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-or-later
"""Small checks of the comparison scripts. Run with python3 validation/test_comparisons.py."""
from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path
import runpy
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

HERE = Path(__file__).resolve().parent


class Public(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.work = Path(temp.name)
        self.cases = self.work / "cases.tsv"
        self.cases.write_text("tiny\tsim\tbatch\trun\t-lmm 1 --traits 1-2\n")

    def compare(self, *args, status=0):
        result = subprocess.run([sys.executable, HERE / "public/04_compare.py", "--work", self.work,
                                 "--cases", self.cases, *args], capture_output=True, text=True)
        self.assertEqual(result.returncode, status, result.stdout + result.stderr)
        self.assertNotIn("Traceback", result.stderr)
        return result.stdout + result.stderr

    def lane(self, program):
        d = self.work / "runs" / program
        out = d / "output"
        out.mkdir(parents=True)
        gemma = program == "gemma"
        (d / "times.tsv").write_text(f"tiny\t{program}\t1\t{2 if gemma else 1}\t1\t1\t1\t0\n")
        jobs = "job_id\tn\tstatus\texit\tns_test\n"
        for i in (1, 2):
            job = f"tiny_{i}"
            if gemma: (d / (job + ".status")).write_text("0\n")
            for ext in (".stdout", ".stderr"):
                (d / ((job if gemma else "tiny") + ext)).touch()
            (out / (job + ".assoc.txt")).write_text("rs\tse\ns1\t0.15\n")
            (out / (job + ".log.txt")).write_text("## test\n")
            jobs += f"{job}\t{i}\tok\t0\t1\n"
        if not gemma: (out / "tiny.jobs.tsv").write_text(jobs)
        return out

    def test_required_runs(self):
        self.assertIn("missing run", self.compare(status=1))
        self.assertIn("no cases selected", self.compare("--only", "^other$", status=1))
        self.lane("gemma")
        self.lane("exact")
        self.assertIn("default/tiny", self.compare(status=1))
        self.lane("default")
        self.assertIn("6 identical", self.compare())
        self.cases.write_text(self.cases.read_text() + "other\tsim\tlm\trun\t-lm 1\n")
        self.assertIn("missing run", self.compare(status=1))
        self.compare("--only", "^tiny$")

    def test_explicit_skip_and_missing_output(self):
        self.cases.write_text(self.cases.read_text().replace("run", "skip"))
        exact, default = self.lane("exact"), self.lane("default")
        self.assertIn("not run by GEMMA", self.compare())
        for out in (exact, default): (out / "tiny_1.assoc.txt").unlink()
        self.assertIn("tiny_1.assoc.txt", self.compare(status=1))

    def test_stop_requires_a_correction_notice(self):
        self.cases.write_text("stop\tsim\tmvlmm\trun\t-lmm 1 -n 1 2\n")
        for mode in ("gemma", "exact", "default"):
            d = self.work / "runs" / mode
            d.mkdir(parents=True)
            (d / "times.tsv").write_text(f"stop\t{mode}\t1\t1\t1\t1\t1\t130\n")
            (d / "stop.stderr").touch()
            (d / "stop.stdout").write_text("nan\n" if mode == "default" else "0.5\n")
        self.assertIn("DISCRETE stop", self.compare(status=1))
        (self.work / "runs/default/stop.stderr").write_text("gemma_fast: sqrt_negative: 1 root\n")
        self.assertIn("changed by a correction", self.compare())

    def test_job_count_and_missing_metadata(self):
        self.lane("gemma")
        self.lane("exact")
        jobs = self.lane("default") / "tiny.jobs.tsv"
        jobs.write_text(jobs.read_text().replace("\tok\t0\t1", "\tok\t0\t2"))
        self.assertIn("ns_test", self.compare(status=1))
        jobs.unlink()
        self.assertIn("missing or unexpected jobs", self.compare(status=1))

    def test_job_cannot_use_another_jobs_correction(self):
        self.lane("gemma")
        self.lane("exact")
        out = self.lane("default")
        (out / "tiny_1.log.txt").write_text("## test\n## gemma_fast sqrt_negative = 1 root\n")
        (out / "tiny_1.assoc.txt").write_text("rs\tse\ns1\tnan\n")
        self.assertIn("changed by a correction", self.compare())
        (out / "tiny_2.assoc.txt").write_text("rs\tse\ns1\tnan\n")
        self.assertIn("DISCRETE tiny, tiny_2.assoc.txt", self.compare(status=1))


class OtherChecks(unittest.TestCase):
    def test_sweep_keeps_stderr(self):
        sweep = runpy.run_path(str(HERE / "sweep/odd_values.py"))["main"]
        config = dict(GEMMA="gemma", ANALYSES=[("tiny", "-lm 1")], OPTIONS=["-maf"], VALUES=["1"])
        for before, after, expected in [(b"-nan\n", b"nan\n", 0), (b"", b"extra warning\n", 1),
                                        (b"-nan\n", b"nan\nextra warning\n", 1)]:
            def fake(cmd, **kw):
                return subprocess.CompletedProcess(cmd, 0, b"", before if cmd[0] == "env" else after)
            with TemporaryDirectory() as work, patch.dict(sweep.__globals__, config), \
                    patch.object(sys, "argv", ["sweep", work]), patch.object(subprocess, "run", fake), \
                    redirect_stdout(StringIO()), self.assertRaises(SystemExit) as stopped:
                sweep()
            self.assertEqual(stopped.exception.code, expected)

    def test_refusal_counts(self):
        d = HERE / "heldout/2026-12-15"
        report = subprocess.check_output([sys.executable, d / "summary.py",
                                          d / "results/compare_exact2.txt"], text=True)
        self.assertIn("GEMMA match required\t539\t0", report)
        self.assertIn("GEMMA match or refusal allowed\t4\t0", report)
        self.assertIn("refusal required, no GEMMA run\t8\t0", report)


if __name__ == "__main__": unittest.main()
