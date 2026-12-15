#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-or-later
"""The tables of docs/BENCHMARKS.md from the times.tsv that 04_compare.py --out writes.

    python3 validation/public/05_tables.py docs/results/public/times.tsv [totals|kinds|cases]

totals: the whole campaign per program; kinds: per data set and kind of analysis; cases:
every case. CPU seconds are user plus system; a case counts only if every program ran it and
all ended with the same exit status (a run that gemma_fast refuses is not a timing).
"""
import sys

def main():
    path, what = sys.argv[1], (sys.argv[2] if len(sys.argv) > 2 else "totals")
    rows = [l.rstrip("\n").split("\t") for l in open(path)]
    head, rows = rows[0], [dict(zip(rows[0], r)) for r in rows[1:]]
    progs = [p for p in ("gemma", "exact", "default", "exact4", "default4") if any(r["program"] == p for r in rows)]
    by = {}
    for r in rows: by.setdefault(r["case"], {})[r["program"]] = r
    cases = [c for c in by if all(p in by[c] for p in progs) and len({by[c][p]["status"] for p in progs}) == 1]
    name = {"gemma": "GEMMA 0.98.5, one thread", "exact": "gemma_fast `-exact`, one thread", "default": "gemma_fast, one thread",
            "exact4": "gemma_fast `-exact`, four threads", "default4": "gemma_fast, four threads"}
    def total(sel, p):
        x = [by[c][p] for c in sel]
        return sum(float(r["cpu_s"]) for r in x), sum(float(r["wall_s"]) for r in x), max(float(r["peak_mb"]) for r in x), sum(int(r["runs"]) for r in x)
    def table(sel, title):
        g = total(sel, "gemma")
        print("\n**%s** (%d cases, %d runs of GEMMA)\n" % (title, len(sel), g[3]))
        print("| | CPU seconds | GEMMA's CPU time over it | seconds on the clock | GEMMA's over it | largest peak memory, MB |")
        print("|---|---:|---:|---:|---:|---:|")
        for p in progs:
            t = total(sel, p)
            print("| %s | %s | %s | %s | %s | %s |" % (name[p], f"{t[0]:,.0f}", "" if p == "gemma" else "%.2f" % (g[0] / t[0]), f"{t[1]:,.0f}", "" if p == "gemma" else "%.2f" % (g[1] / t[1]), f"{t[2]:,.0f}"))
    if what == "totals":
        table(cases, "The whole campaign")
        for d in sorted({by[c]["gemma"]["data"] for c in cases}): table([c for c in cases if by[c]["gemma"]["data"] == d], "Data: " + d)
    elif what == "kinds":
        print("| Data | Analysis | Cases | GEMMA: CPU s | `-exact`: CPU s | default: CPU s | GEMMA's CPU over default's | default, four threads: on the clock, s | GEMMA's clock over it | peak MB: GEMMA, default (largest) |")
        print("|---|---|---:|---:|---:|---:|---:|---:|---:|---:|")
        keys = []
        for c in cases:
            k = (by[c]["gemma"]["data"], by[c]["gemma"]["kind"])
            if k not in keys: keys.append(k)
        for k in keys:
            sel = [c for c in cases if (by[c]["gemma"]["data"], by[c]["gemma"]["kind"]) == k]
            g, e, d = total(sel, "gemma"), total(sel, "exact"), total(sel, "default")
            d4 = total(sel, "default4") if "default4" in progs else None
            print("| %s | %s | %d | %s | %s | %s | %.2f | %s | %s | %.0f, %.0f |" % (k[0], k[1], len(sel), f"{g[0]:,.1f}", f"{e[0]:,.1f}", f"{d[0]:,.1f}", g[0] / d[0],
                  f"{d4[1]:,.1f}" if d4 else "", "%.1f" % (g[1] / d4[1]) if d4 else "", g[2], d[2]))
    else:
        print("| Case | GEMMA | `-exact` | default | default, four threads |")
        print("|---|---:|---:|---:|---:|")
        for c in cases:
            f = lambda p: "%.1f / %.1f / %.0f" % (float(by[c][p]["wall_s"]), float(by[c][p]["cpu_s"]), float(by[c][p]["peak_mb"])) if p in by[c] else ""
            print("| `%s` | %s | %s | %s | %s |" % (c, f("gemma"), f("exact"), f("default"), f("default4")))

if __name__ == "__main__": main()
