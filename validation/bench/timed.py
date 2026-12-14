#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-or-later
"""Run one command and append a line to a table: wall seconds, CPU seconds (user + system)
and peak resident memory of the command (what `/usr/bin/time -v` reports, from the same
system call), and its exit status.

    python3 validation/bench/timed.py TABLE LABEL -- command ...

Standard output and standard error of the command go to LABEL-named files beside the table.
"""
import os, resource, subprocess, sys, time

def main():
    table, label = sys.argv[1], sys.argv[2]
    cmd = sys.argv[sys.argv.index("--") + 1:]
    base = os.path.join(os.path.dirname(os.path.abspath(table)), "log_" + label.replace("\t", "_").replace(" ", "_"))
    with open(base + ".out", "wb") as o, open(base + ".err", "wb") as e:
        t0 = time.time()
        status = subprocess.call(cmd, stdout=o, stderr=e)
        wall = time.time() - t0
    r = resource.getrusage(resource.RUSAGE_CHILDREN)
    line = "%s\t%.2f\t%.2f\t%.0f\t%d\n" % (label, wall, r.ru_utime + r.ru_stime, r.ru_maxrss / 1024.0, status)
    with open(table, "a") as f: f.write(line)
    sys.stderr.write(line)

if __name__ == "__main__": main()
