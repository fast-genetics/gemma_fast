#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-or-later
"""The charts of the README and of docs/BENCHMARKS.md, from the committed result tables.

    python3 validation/bench/plot_bench.py [--png DIR]

Reads docs/results/public/times.tsv (the public campaign) and docs/results/scaling/times.tsv
(the simulated cohorts), both written by validation/public/04_compare.py --out, and writes to
docs/img, each in a light and a dark version (-light.svg, -dark.svg):

    cpu-public       CPU seconds on one thread, public data, the groups of the README's table
    cpu-public-all   the same for every group of "By analysis" in docs/BENCHMARKS.md
    scaling-cpu      simulated cohorts: CPU seconds on one thread against people and SNPs
    scaling-wall4    simulated cohorts: seconds on the clock, gemma_fast on four threads
    scaling-memory   simulated cohorts: peak memory on one thread

It runs no benchmark: every number drawn is a number of those two tables, and every command
in them was run once. A case of the public campaign counts as in 05_tables.py: only if every
program ran it and all ended with the same exit status. --png DIR also writes each chart as a
PNG to DIR, for looking at it; the PNGs are not committed. Needs matplotlib.
"""
import math, os, sys
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import FixedLocator, FuncFormatter, NullLocator

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
IMG = os.path.join(ROOT, "docs", "img")

# Three hues that stay apart for colour-blind readers on both backgrounds, each with a marker
# of its own; text is always in the ink of the theme, never in a series colour.
THEMES = {
    "light": dict(bg="#ffffff", text="#191919", sub="#666666", grid="#e4e4e4", gemma="#f47230", exact="#00b894", fast="#257de0"),
    "dark": dict(bg="#0d1117", text="#efefef", sub="#9c9c9c", grid="#2a3038", gemma="#e76624", exact="#00a888", fast="#338ced"),
}
MARK = dict(gemma="o", exact="^", fast="s")


def read(path):
    rows = [l.rstrip("\n").split("\t") for l in open(path)]
    by = {}
    for r in rows[1:]:
        by.setdefault(r[0], {})[r[3]] = dict(zip(rows[0], r))
    return by


def counted(by, progs):
    return [c for c in by if all(p in by[c] for p in progs) and len({by[c][p]["status"] for p in progs}) == 1]


def setup(theme):
    t = THEMES[theme]
    plt.rcParams.update({
        "font.family": "DejaVu Sans", "font.size": 10, "svg.hashsalt": "gemma_fast", "svg.fonttype": "path",
        "figure.facecolor": t["bg"], "axes.facecolor": t["bg"], "savefig.facecolor": t["bg"],
        "text.color": t["text"], "axes.labelcolor": t["sub"], "axes.edgecolor": t["grid"],
        "xtick.color": t["sub"], "ytick.color": t["sub"], "grid.color": t["grid"],
    })
    return t


def save(fig, name, theme, png):
    os.makedirs(IMG, exist_ok=True)
    fig.savefig(os.path.join(IMG, "%s-%s.svg" % (name, theme)), metadata={"Date": None, "Creator": None})
    if png:
        os.makedirs(png, exist_ok=True)
        fig.savefig(os.path.join(png, "%s-%s.png" % (name, theme)), dpi=110)
    plt.close(fig)


def seconds(s):
    return f"{s:,.0f} s" if s >= 100 else f"{s:.1f} s"


def gain(g, s):
    r = g / s
    return ("%.1f times less" % r) if r >= 1.005 else ("%.2f times more" % (s / g))


# ---- the public campaign: bars ------------------------------------------------------------

GROUPS = [  # title, data, kind (None: every counted case)
    ("The whole public campaign", None, None),
    ("449 people, -lmm with one trait", "geuv", "lmm"),
    ("449 people, 40 and 20 traits in a batch", "geuv", "batch"),
    ("449 people, -lmm with several traits", "geuv", "mvlmm"),
    ("449 people, -gk", "geuv", "gk"),
    ("449 people, -eigen", "geuv", "eigen"),
    ("449 people, -lm", "geuv", "lm"),
    ("1,940 mice, -lmm with one trait", "mouse", "lmm"),
    ("1,940 mice, 6 traits in a batch", "mouse", "batch"),
    ("1,940 mice, -lmm with several traits", "mouse", "mvlmm"),
    ("1,940 mice, -gk", "mouse", "gk"),
    ("1,940 mice, -eigen", "mouse", "eigen"),
    ("1,940 mice, -lm", "mouse", "lm"),
]
README_GROUPS = [0, 1, 2, 3, 4, 6, 7, 9]   # the rows of the README's table, in its order


def bars(by, which, name, theme, png):
    t = setup(theme)
    cases = counted(by, ("gemma", "exact", "default", "default4"))
    rows = []
    for title, data, kind in [GROUPS[i] for i in which]:
        sel = [c for c in cases if data is None or (by[c]["gemma"]["data"], by[c]["gemma"]["kind"]) == (data, kind)]
        cpu = {p: sum(float(by[c][p]["cpu_s"]) for c in sel) for p in ("gemma", "exact", "default")}
        rows.append(("%s (%d cases)" % (title, len(sel)), cpu))
    step, bar = 1.22, 0.2
    fig, ax = plt.subplots(figsize=(7.6, 0.9 + 0.92 * len(rows)))
    for i, (title, cpu) in enumerate(rows):
        y0 = -i * step
        ax.text(0, y0 + 0.17, title, fontsize=10, fontweight="bold", va="bottom")
        for k, (p, col, label) in enumerate((("gemma", "gemma", "GEMMA"), ("exact", "exact", "gemma_fast -exact"), ("default", "fast", "gemma_fast"))):
            w = cpu[p] / cpu["gemma"]
            y = y0 - k * (bar + 0.03)
            ax.barh(y, w, height=bar, color=t[col], linewidth=0)
            text = "%s  %s" % (label, seconds(cpu[p])) + ("" if p == "gemma" else "  (%s)" % gain(cpu["gemma"], cpu[p]))
            ax.text(w + 0.012, y, text, fontsize=8.5, va="center", fontweight="bold" if p == "default" else "normal")
    ax.set_ylim(-(len(rows) - 1) * step - 0.66, 0.6)
    ax.set_xlim(0, 2.05)
    ax.xaxis.set_major_locator(FixedLocator([0, 0.25, 0.5, 0.75, 1, 1.25]))
    ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: "%g" % v))
    ax.set_xlabel("CPU time on one thread as a share of GEMMA's (GEMMA = 1, linear scale); the labels give CPU seconds", loc="left", fontsize=8.5)
    ax.axvline(1, color=t["grid"], linewidth=1, zorder=0)
    ax.yaxis.set_major_locator(NullLocator())
    for s in ("top", "right", "left"):
        ax.spines[s].set_visible(False)
    fig.suptitle("CPU seconds on public data, one thread each, each command run once", x=0.012, y=0.995, ha="left", va="top", fontsize=11.5, fontweight="bold")
    fig.subplots_adjust(left=0.012, right=0.995, top=1 - 0.36 / fig.get_figheight(), bottom=0.52 / fig.get_figheight())
    save(fig, name, theme, png)


# ---- the simulated cohorts: lines ---------------------------------------------------------

KINDS = [("lmm4", "-lmm 4, one trait"), ("gk1", "-gk 1"), ("mv4", "-lmm 4, two traits"), ("lm4", "-lm 4")]
PEOPLE = [("n500", 500), ("n1000", 1000), ("n2000", 2000), ("n4000", 4000), ("n8000", 8000)]
SNPS = [("n1000", 20000), ("m40k", 40000), ("m80k", 80000), ("m160k", 160000)]


def spread(ys, gap):
    """Positions for end labels: the values in log space, pushed apart to at least `gap`."""
    order = sorted(range(len(ys)), key=lambda i: ys[i])
    pos = [math.log10(ys[i]) for i in order]
    for _ in range(50):
        for a in range(len(pos) - 1):
            d = pos[a + 1] - pos[a]
            if d < gap:
                pos[a] -= (gap - d) / 2
                pos[a + 1] += (gap - d) / 2
    out = [0.0] * len(ys)
    for k, i in enumerate(order):
        out[i] = 10 ** pos[k]
    return out


def lines(by, name, series, column, ylabel, title, theme, png):
    """series: (program in the table, colour key, label at the line's end, name in the legend)."""
    t = setup(theme)
    fig, axes = plt.subplots(2, 4, figsize=(12.4, 6.6))
    for r, (ladder, xlabel) in enumerate(((PEOPLE, "simulated people (20,000 SNPs; log scale)"), (SNPS, "simulated SNPs (1,000 people; log scale)"))):
        for c, (kind, ktitle) in enumerate(KINDS):
            ax = axes[r][c]
            xs = [x for _, x in ladder]
            ends = []
            for prog, col, short, _ in series:
                ys = [float(by["%s_%s" % (coh, kind)][prog][column]) for coh, _ in ladder]
                ax.plot(xs, ys, color=t[col], marker=MARK[col], markersize=5.5, linewidth=2, markeredgecolor=t["bg"], markeredgewidth=0.8, clip_on=False)
                ends.append(ys[-1])
            ax.set_xscale("log"); ax.set_yscale("log")
            lo, hi = ax.get_ylim()
            if hi / lo < 10:   # at least one decade, so that a small difference is not drawn large
                m = math.sqrt(lo * hi); lo, hi = m / math.sqrt(10), m * math.sqrt(10)
                ax.set_ylim(lo, hi)
            ax.yaxis.set_major_locator(FixedLocator([k * 10.0 ** e for e in range(-3, 6) for k in (1, 2, 5) if lo <= k * 10.0 ** e <= hi]))
            ax.yaxis.set_minor_locator(NullLocator())
            for (prog, col, short, _), y in zip(series, spread(ends, 0.085 * (math.log10(hi) - math.log10(lo)))):
                ax.text(xs[-1] * 1.12, y, short, fontsize=8, va="center", color=t["text"])
            ax.set_xlim(xs[0] / 1.15, xs[-1] * (2.9 if len(xs) == 5 else 2.4))
            ax.xaxis.set_major_locator(FixedLocator(xs)); ax.xaxis.set_minor_locator(NullLocator())
            ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:,.0f}" if v < 10000 else "%gk" % (v / 1000)))
            ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:,g}"))
            ax.grid(True, which="major", linewidth=0.6); ax.set_axisbelow(True)
            for s in ("top", "right"):
                ax.spines[s].set_visible(False)
            ax.tick_params(labelsize=8, length=0)
            ax.set_title(ktitle, fontsize=10, fontweight="bold", loc="left")
            ax.set_xlabel(xlabel, fontsize=8.5)
            if c == 0:
                ax.set_ylabel(ylabel, fontsize=8.5)
    handles = [plt.Line2D([], [], color=t[col], marker=MARK[col], markersize=6, linewidth=2, label=full) for _, col, _, full in series]
    fig.legend(handles=handles, loc="upper right", ncol=len(series), frameon=False, fontsize=9, bbox_to_anchor=(0.995, 0.962))
    fig.suptitle(title, x=0.008, y=0.99, ha="left", va="top", fontsize=11.5, fontweight="bold")
    fig.tight_layout(rect=(0, 0, 1, 0.94), w_pad=1.2, h_pad=1.6)
    save(fig, name, theme, png)


def main():
    png = sys.argv[sys.argv.index("--png") + 1] if "--png" in sys.argv else None
    pub = read(os.path.join(ROOT, "docs", "results", "public", "times.tsv"))
    sim = read(os.path.join(ROOT, "docs", "results", "scaling", "times.tsv"))
    one = [("gemma", "gemma", "GEMMA", "GEMMA 0.98.5, one thread"), ("exact", "exact", "-exact", "gemma_fast -exact, one thread"), ("default", "fast", "default", "gemma_fast (default mode), one thread")]
    four = [("gemma", "gemma", "GEMMA, 1", "GEMMA 0.98.5, one thread"), ("exact4", "exact", "-exact, 4", "gemma_fast -exact, four threads"), ("default4", "fast", "default, 4", "gemma_fast (default mode), four threads")]
    mem = [("gemma", "gemma", "GEMMA", "GEMMA 0.98.5, one thread"), ("default", "fast", "gemma_fast", "gemma_fast (default mode), one thread")]
    for theme in THEMES:
        bars(pub, README_GROUPS, "cpu-public", theme, png)
        bars(pub, range(len(GROUPS)), "cpu-public-all", theme, png)
        lines(sim, "scaling-cpu", one, "cpu_s", "CPU seconds (log scale)", "Simulated cohorts: CPU seconds on one thread, each command run once", theme, png)
        lines(sim, "scaling-wall4", four, "wall_s", "seconds on the clock (log scale)", "Simulated cohorts: seconds on the clock, gemma_fast on four threads against GEMMA on one, each command run once", theme, png)
        lines(sim, "scaling-memory", mem, "peak_mb", "peak memory, MB (log scale)", "Simulated cohorts: peak memory on one thread, each command run once", theme, png)


if __name__ == "__main__":
    main()
