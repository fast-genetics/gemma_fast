#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-or-later
"""A GEMMA log without the lines that depend on the machine, the build and the clock: the
build profile, OpenBLAS's kernel and threads, the date, and the computation times; and with
"gemma" for the path of the program in the command line. Every other line (the options, the
counts, the estimates) is kept as it is."""
import sys
drop = ("## Build profile", "## GCC version", "## OpenBlas", "##   arch", "##   threads", "##   parallel type", "## Date")
timing = False
for line in sys.stdin:
    if line.startswith("## Computation Time:"): timing = True
    if timing or line.startswith(drop): continue
    head = "## Command Line Input = "
    if line.startswith(head): line = head + "gemma " + line[len(head):].split(" ", 1)[1]
    sys.stdout.write(line)
