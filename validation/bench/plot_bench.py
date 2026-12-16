#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-or-later
"""The benchmark charts of a fast-genetics tool, in the organisation's one style.

    python3 plot_bench.py charts.json [--png DIR]     draw every chart the config lists
    python3 plot_bench.py --example DIR               write an example config and its tables to DIR

Copy this file to the tool's `validation/bench/` and leave it as it is: what differs between
tools is in the config and in the tables. It runs no benchmark. Every chart is written as
`<file>-light.svg` and `<file>-dark.svg`; a second run writes the same bytes. Needs matplotlib.
`--png DIR` also writes PNGs for a quick look (drawn with whatever font matplotlib finds, so
judge the SVG in a browser); they are not committed.

The config (JSON; paths are relative to the config file):

    {"tool": "x_fast",                       the tool's name
     "out": "../../docs/img",                where the SVG files go
     "programs": {                           every value of the tables' column `program`
        "orig":    {"name": "X 1.2.3",        "role": "original"},
        "exact":   {"name": "x_fast --exact", "role": "exact"},
        "default": {"name": "x_fast",         "role": "default"}},
     "charts": [
        {"file": "cpu-time", "type": "bars", "table": "bars.tsv",
         "title": "CPU time on public data",
         "subtitle": "CPU seconds, one thread, each command run once; bars as a share of X's"},
        {"file": "scaling-cpu", "type": "lines", "table": "scaling.tsv",
         "title": "CPU time as the cohort grows",
         "subtitle": "Simulated cohorts; one thread, each command run once",
         "ylabel": "CPU seconds", "xlabel": "people"}]}

Roles: `original` (grey), `exact` (the tool with its exact mode, light blue), `default` (the
tool's default mode, the blue of the README's badges, drawn last and labelled in bold) and
`other` (another program, amber). A tool with one mode has no `exact`. Optional keys of a
chart: `unit` ("s" by default; "MB", "GB" or any other word is written after the number),
`humanize` (true: seconds are written as s, min and h), `names` (program -> a name for this
chart only), `columns` (lines: panels per row, 1 by default), `plot_height` (lines: pixels).

The table of a bar chart (tab-separated, with a header; rows in the order to draw):

    group      the heading of a group of bars; a group is one comparison
    program    a key of `programs`; every group has exactly one row of an `original`
    value      the measurement (CPU seconds); a bar's length is its share of the original's
    note       optional: a few words at the right of the group's heading (first row of a group)
    source     optional: `public` or `simulated`; a simulated group says so in its heading
    estimate   optional: 1 if the value is an estimate and not a measurement

The table of a line chart (both axes logarithmic, which the chart states on each axis):

    panel      optional: the heading of a panel; one panel if the column is absent
    program    a key of `programs`
    x          the size of the problem (people, variants, regions)
    value      the measurement, above 0
    xlabel     optional: the x axis of this panel, if panels differ (else the chart's `xlabel`)
    source     optional: `public` or `simulated`; simulated points are open circles
    estimate   optional: 1 for an estimate: lighter, dashed, and named apart in the legend

A chart with simulated data must have the word "simulated" in its title or subtitle, and one
with an estimate gets the word in its legend or labels; the script stops otherwise. Title and
subtitle are the tool's to write, and must say: what is measured and its unit, the threads,
how many times each command was run, and whether the data are public or simulated.
"""
import json, logging, math, os, sys

# ---- the style: defined once, here ----------------------------------------------------------
# Colours by role, for GitHub's light and dark page. Text is in the ink of the theme, never in
# a series colour.
THEMES = {
    "light": dict(bg="#ffffff", text="#1f2328", sub="#59636e", grid="#e7e7e4",
                  original="#898781", estimate="#c4c2bc", exact="#7fb2ee", default="#2a78d6", other="#c98a2b"),
    "dark": dict(bg="#0d1117", text="#f0f6fc", sub="#9198a1", grid="#30363d",
                 original="#898781", estimate="#55534e", exact="#1f4f8f", default="#3987e5", other="#b9802b"),
}
# Text stays text in the SVG and is drawn with the reader's own interface font.
FONT = ["-apple-system", "BlinkMacSystemFont", "Segoe UI", "Noto Sans", "Helvetica", "Arial", "sans-serif"]
W = 760                       # every chart is 760 units wide, the width the README shows it at
TITLE, SUB, HEAD, LABEL = 17, 13, 14, 12      # font sizes: title, subtitle, heading of a group or panel, everything else
BAR, BAR_STEP, BAR_MAX = 18, 24, 470          # height of a bar, distance between bars, longest bar of an original
CHAR = 6.7                    # the width allowed for a character of a 12 px label (no font is measured)
ORDER = {"original": 0, "other": 1, "exact": 2, "default": 3}


def die(msg):
    sys.exit("plot_bench.py: " + msg)


def read_table(path):
    with open(path) as f:
        lines = [l.rstrip("\n") for l in f if l.strip() and not l.startswith("#")]
    head = lines[0].split("\t")
    rows = []
    for l in lines[1:]:
        c = l.split("\t")
        if len(c) != len(head):
            die("%s: a row with %d columns under a header of %d: %s" % (path, len(c), len(head), l))
        rows.append(dict(zip(head, c)))
    return head, rows


def number(v):
    """Three significant digits, with thousands separated: 8,239  82.9  1.34  0.061."""
    if v >= 100 or v == int(v):
        return f"{v:,.0f}"
    if v >= 10:
        return f"{v:.1f}"
    if v >= 1:
        return f"{v:.2f}"
    return "%.2g" % v


def tick(v):
    return f"{v:,.0f}" if v >= 1000 else "%g" % v


def amount(v, ch, short=False):
    unit = ch.get("unit", "s")
    if ch.get("humanize") and unit == "s":
        if short:                      # an axis: 10 s, 1 min, 10 min, 1 h
            return "%g h" % (v / 3600) if v >= 3600 else "%g min" % (v / 60) if v >= 60 else "%g s" % v
        if v >= 3600:
            return "%.1f h" % (v / 3600)
        if v >= 120:
            return "%.0f min" % (v / 60)
        return "%.0f s" % v if v >= 10 else "%s s" % number(v)
    return "%s %s" % (tick(v) if short else number(v), unit)


def ratio(orig, v):
    r = orig / v
    if abs(r - 1) < 0.005:
        return "the same"
    if r > 1:
        return ("%.0f times less" if r >= 9.95 else "%.1f times less") % r
    return ("%.0f times more" if 1 / r >= 9.95 else "%.2f times more") % (1 / r)


class Canvas:
    """A figure of W x H pixels with the origin at the top left, as an SVG is written by hand."""

    def __init__(self, height, theme, title, tool):
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        logging.getLogger("matplotlib.font_manager").setLevel(logging.ERROR)
        plt.rcParams.update({"svg.fonttype": "none", "svg.hashsalt": tool, "font.family": FONT, "font.sans-serif": [],
                             "path.simplify": False, "lines.scale_dashes": False})
        self.plt, self.t, self.h, self.title = plt, THEMES[theme], height, title
        self.fig = plt.figure(figsize=(W / 72, height / 72), dpi=72, facecolor=self.t["bg"])
        self.ax = self.fig.add_axes([0, 0, 1, 1])
        self.ax.set_xlim(0, W)
        self.ax.set_ylim(height, 0)
        self.ax.axis("off")

    def text(self, x, y, s, size=LABEL, color="text", weight=400, anchor="left"):
        # anchored at the baseline, so that no position depends on a font's measures
        self.ax.text(x, y, s, fontsize=size, color=self.t[color], fontweight=weight, ha=anchor, va="baseline")

    def rect(self, x, y, w, h, color, r=3):
        from matplotlib.patches import FancyBboxPatch
        r = min(r, w / 2, h / 2)
        self.ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0,rounding_size=%g" % r, linewidth=0, facecolor=self.t[color]))

    def line(self, xs, ys, color, width=2, dash=False):
        self.ax.plot(xs, ys, color=self.t[color], linewidth=width, linestyle=(0, (5, 4)) if dash else "-",
                     solid_capstyle="butt", solid_joinstyle="round")

    def dot(self, x, y, color, hollow=False):
        self.ax.plot([x], [y], marker="o", linestyle="", markersize=6.4 if hollow else 7,
                     markerfacecolor=self.t["bg" if hollow else color], markeredgecolor=self.t[color], markeredgewidth=1.6 if hollow else 0)

    def save(self, out, name, theme, png):
        os.makedirs(out, exist_ok=True)
        path = os.path.join(out, "%s-%s.svg" % (name, theme))
        self.fig.savefig(path, facecolor=self.t["bg"], metadata={"Date": None, "Creator": None, "Title": self.title})
        with open(path) as f:          # the two keywords for the system's font are not names: unquote them
            svg = f.read().replace("'-apple-system', 'BlinkMacSystemFont'", "-apple-system, BlinkMacSystemFont")
        with open(path, "w") as f:
            f.write(svg)
        if png:
            os.makedirs(png, exist_ok=True)
            self.fig.savefig(os.path.join(png, "%s-%s.png" % (name, theme)), dpi=144, facecolor=self.t["bg"])
        self.plt.close(self.fig)


def head(c, ch):
    c.text(0, 22, ch["title"], TITLE, weight=600)
    c.text(0, 44, ch["subtitle"], SUB, "sub")


def program(cfg, ch, key, table):
    if key not in cfg["programs"]:
        die("%s: the program '%s' is not in the config's \"programs\"" % (table, key))
    p = cfg["programs"][key]
    if p.get("role") not in ORDER:
        die("the role of '%s' must be one of %s" % (key, ", ".join(ORDER)))
    return ch.get("names", {}).get(key, p["name"]), p["role"]


def flag(row, col):
    return row.get(col, "") in ("1", "true", "TRUE", "yes")


def check_words(ch, rows, table):
    said = (ch["title"] + " " + ch["subtitle"]).lower()
    if any(r.get("source") == "simulated" for r in rows) and "simulated" not in said and ch["type"] == "lines":
        die("%s has simulated rows: the title or the subtitle of '%s' must say \"simulated\"" % (table, ch["file"]))
    for r in rows:
        if r.get("source", "") not in ("", "public", "simulated"):
            die("%s: source must be public or simulated, not '%s'" % (table, r["source"]))


# ---- the headline chart: groups of horizontal bars, each a share of the original's ------------

def bars(cfg, ch, base, out, png):
    table = os.path.join(base, ch["table"])
    _, rows = read_table(table)
    check_words(ch, rows, table)
    groups = []
    for r in rows:
        if not groups or groups[-1]["name"] != r["group"]:
            groups.append(dict(name=r["group"], note=r.get("note", ""), simulated=r.get("source") == "simulated", bars=[]))
        name, role = program(cfg, ch, r["program"], table)
        groups[-1]["bars"].append(dict(name=name, role=role, value=float(r["value"]), estimate=flag(r, "estimate")))
    scale = BAR_MAX
    for g in groups:
        orig = [b for b in g["bars"] if b["role"] == "original"]
        if len(orig) != 1:
            die("%s: the group '%s' needs exactly one row of an original" % (table, g["name"]))
        g["bars"].sort(key=lambda b: ORDER[b["role"]])
        if g["simulated"] and "simulated" not in g["name"].lower():
            g["name"] += " (simulated)"
        for b in g["bars"]:
            b["share"] = b["value"] / orig[0]["value"]
            b["label"] = "%s %s" % (b["name"], amount(b["value"], ch)) + (" (estimate)" if b["estimate"] else "")
            if b["role"] != "original":
                b["label"] += " (%s)" % ratio(orig[0]["value"], b["value"])
            # one scale for the whole chart: the longest bar with its label still fits
            scale = min(scale, (W - 12 - CHAR * 1.06 * len(b["label"])) / b["share"])
    top = 64
    height = top + sum(32 + BAR_STEP * len(g["bars"]) for g in groups) - 14
    for theme in THEMES:
        c = Canvas(height, theme, ch["title"], cfg["tool"])
        head(c, ch)
        y = top
        for g in groups:
            c.text(0, y + 12, g["name"], HEAD, weight=600)
            if g["note"]:
                c.text(W, y + 12, g["note"], LABEL, "sub", anchor="right")
            for k, b in enumerate(g["bars"]):
                w = max(3, scale * b["share"])
                yy = y + 20 + k * BAR_STEP
                c.rect(0, yy, w, BAR, "estimate" if b["estimate"] and b["role"] == "original" else b["role"])
                c.text(w + 8, yy + 13, b["label"], LABEL, weight=600 if b["role"] == "default" else 400)
            y += 32 + BAR_STEP * len(g["bars"])
        c.save(out, ch["file"], theme, png)


# ---- scaling: lines on two logarithmic axes, one panel or several ----------------------------

HUMAN = [0.001, 0.01, 0.1, 1, 10, 60, 600, 3600, 36000, 360000, 3600000]      # 1 s, 10 s, 1 min, 10 min, 1 h, 10 h


def y_ticks(lo, hi, human=False):
    if human and hi / lo >= 20:
        a = max([v for v in HUMAN if v <= lo * 1.0000001] or HUMAN[:1])
        b = min([v for v in HUMAN if v >= hi / 1.0000001] or HUMAN[-1:])
        return [v for v in HUMAN if a <= v <= b]
    all_ = [k * 10.0 ** e for e in range(-9, 13) for k in (1, 2, 5)]
    a = max(v for v in all_ if v <= lo * 1.0000001)
    b = min(v for v in all_ if v >= hi / 1.0000001)
    t = [v for v in all_ if a <= v <= b]
    i, j = all_.index(t[0]), all_.index(t[-1])
    while all_[j] / all_[i] < 9.99:    # an axis spans a factor of ten at least, so that a small difference is not drawn large
        if (j - i) % 2 == 0:
            j += 1
        else:
            i -= 1
    return all_[i:j + 1]


def y_axis(lo, hi, human):
    """The ends of the axis and the values with a grid line. The axis ends at the 1, 2 or 5
    below and above the data; over two decades or more only the powers of ten get a line."""
    t = y_ticks(lo, hi, human)
    if (human and hi / lo >= 20) or t[-1] / t[0] < 100:
        return t[0], t[-1], t
    return t[0], t[-1], [v for v in t if abs(math.log10(v) - round(math.log10(v))) < 1e-9]


def spread(ys, gap, lo, hi):
    """Label positions: each at its point, pushed apart to `gap` pixels, kept within lo..hi."""
    order = sorted(range(len(ys)), key=lambda i: (ys[i], i))
    pos = [ys[i] for i in order]
    for _ in range(200):
        for a in range(len(pos) - 1):
            d = pos[a + 1] - pos[a]
            if d < gap:
                pos[a] -= (gap - d) / 2
                pos[a + 1] += (gap - d) / 2
        shift = max(0, lo - pos[0]) - max(0, pos[-1] - hi)
        pos = [p + shift for p in pos]
    out = [0.0] * len(ys)
    for k, i in enumerate(order):
        out[i] = pos[k]
    return out


def lines(cfg, ch, base, out, png):
    table = os.path.join(base, ch["table"])
    _, rows = read_table(table)
    check_words(ch, rows, table)
    panels, legend = [], []            # legend: (name, colour key, dashed), in the order of the roles
    for r in rows:
        title = r.get("panel", "")
        if not panels or panels[-1]["title"] != title:
            if any(p["title"] == title for p in panels):
                die("%s: the rows of the panel '%s' are not together" % (table, title))
            panels.append(dict(title=title, xlabel=r.get("xlabel", "") or ch.get("xlabel", ""), series={}))
        name, role = program(cfg, ch, r["program"], table)
        v = float(r["value"])
        if not v > 0:
            die("%s: a value of %s cannot be drawn on a logarithmic axis" % (table, r["value"]))
        est = flag(r, "estimate")
        panels[-1]["series"].setdefault(r["program"], dict(name=name, role=role, pts=[]))["pts"].append(
            (float(r["x"]), v, r.get("source") == "simulated", est))
        for entry in [(name, role, False, ORDER[role])] + ([(name + ", estimate", "estimate", True, ORDER[role] + 0.5)] if est else []):
            if entry not in legend:
                legend.append(entry)
    legend.sort(key=lambda e: e[3])
    mixed = len({p[2] for pan in panels for s in pan["series"].values() for p in s["pts"]}) == 2
    # the legend: one row, or more when the names are long
    items, x, row = [], 0, 0
    simulated = any(p[2] for pan in panels for s in pan["series"].values() for p in s["pts"])
    extra = [("public data", "filled"), ("simulated", "open")] if mixed else [("simulated", "open")] if simulated else []
    for name, col, dashed, _ in legend:
        w = 34 + 7.3 * len(name)
        if x + w - 16 > W and x > 0:
            x, row = 0, row + 1
        items.append((x, row, name, col, dashed))
        x += w
    marks = []
    for name, kind in extra:
        w = 34 + 7.3 * len(name)
        if x + w - 16 > W and x > 0:
            x, row = 0, row + 1
        marks.append((x, row, name, kind))
        x += w
    top = 84 + 20 * row
    ncol = int(ch.get("columns", 1))
    plot_h = int(ch.get("plot_height", 240 if ncol == 1 else 190))
    ylabel = ch.get("ylabel", "")
    titled = any(p["title"] for p in panels)
    cell_top = (20 if titled else 0) + (18 if ylabel else 0) + 8      # the heading of a panel, then what its y axis is
    cell_w, cell_h = W / ncol, cell_top + plot_h + 56
    nrow = (len(panels) + ncol - 1) // ncol
    height = int(top + nrow * cell_h + (nrow - 1) * 12 - 6)
    for theme in THEMES:
        c = Canvas(height, theme, ch["title"], cfg["tool"])
        head(c, ch)
        for x, row, name, col, dashed in items:
            c.rect(x, 58 + 20 * row, 12, 12, col, r=2)
            c.text(x + 18, 69 + 20 * row, name, SUB)
        for x, row, name, kind in marks:
            c.dot(x + 6, 64 + 20 * row, "sub", hollow=kind == "open")
            c.text(x + 18, 69 + 20 * row, name, SUB)
        for i, pan in enumerate(panels):
            px0, py0 = (i % ncol) * cell_w, top + (i // ncol) * (cell_h + 12)
            ser = sorted(pan["series"].values(), key=lambda s: ORDER[s["role"]])
            for s in ser:
                s["pts"].sort()
            xs = sorted({p[0] for s in ser for p in s["pts"]})
            ys = [p[1] for s in ser for p in s["pts"]]
            ya, yb, ticks = y_axis(min(ys), max(ys), bool(ch.get("humanize")) and ch.get("unit", "s") == "s")
            ends = [amount(s["pts"][-1][1], ch) for s in ser]
            x0 = px0 + 10 + CHAR * max(len(amount(v, ch, short=True)) for v in ticks)
            x1 = px0 + cell_w - 26 - CHAR * max(len(e) for e in ends) - (12 if ncol > 1 else 0)
            y1, y0 = py0 + cell_top, py0 + cell_top + plot_h
            lx = (math.log10(xs[0]), math.log10(xs[-1])) if len(xs) > 1 else (math.log10(xs[0]) - 0.5, math.log10(xs[0]) + 0.5)
            ly = (math.log10(ya), math.log10(yb))
            fx = lambda v: x0 + 6 + (math.log10(v) - lx[0]) / (lx[1] - lx[0]) * (x1 - x0 - 6)
            fy = lambda v: y0 - (math.log10(v) - ly[0]) / (ly[1] - ly[0]) * (y0 - y1)
            if pan["title"]:
                c.text(px0, py0 + 12, pan["title"], HEAD, weight=600)
            if ylabel:
                c.text(px0, py0 + (32 if titled else 12), "%s (log scale)" % ylabel, LABEL, "sub")
            for v in ticks:
                c.line([x0, x1 + 6], [fy(v), fy(v)], "grid", width=1)
                c.text(x0 - 8, fy(v) + 4, amount(v, ch, short=True), LABEL, "sub", anchor="right")
            last = -1e9
            for v in xs:                # a tick label is left out where it would run into the one before
                lab = tick(v)
                if fx(v) - CHAR * len(lab) / 2 > last + 6:
                    c.text(fx(v), y0 + 20, lab, LABEL, "sub", anchor="center")
                    last = fx(v) + CHAR * len(lab) / 2
            c.text((x0 + x1) / 2 + 3, y0 + 42, "%s (log scale)" % pan["xlabel"] if pan["xlabel"] else "log scale", LABEL, "sub", anchor="center")
            for s in ser:
                meas = [p for p in s["pts"] if not p[3]]
                est = [p for p in s["pts"] if p[3]]
                if meas:
                    c.line([fx(p[0]) for p in meas], [fy(p[1]) for p in meas], s["role"])
                if est:
                    e = meas[-1:] + est
                    c.line([fx(p[0]) for p in e], [fy(p[1]) for p in e], "estimate", dash=True)
                for p in s["pts"]:
                    c.dot(fx(p[0]), fy(p[1]), "estimate" if p[3] else s["role"], hollow=p[2])
            # the last value of every line, beside its end, with a square in the line's colour
            at = spread([fy(s["pts"][-1][1]) for s in ser], 14, y1 - 2, y0 + 2)
            for s, e, y in zip(ser, ends, at):
                xe = fx(s["pts"][-1][0])
                c.rect(xe + 10, y - 4, 8, 8, "estimate" if s["pts"][-1][3] else s["role"], r=2)
                c.text(xe + 22, y + 4, e, LABEL, weight=600 if s["role"] == "default" else 400)
        c.save(out, ch["file"], theme, png)


# ---- an example, for a new tool to start from -------------------------------------------------

EXAMPLE = {
    "charts.json": json.dumps({
        "tool": "x_fast", "out": "img",
        "programs": {"orig": {"name": "X in R", "role": "original"}, "exact": {"name": "x_fast --exact", "role": "exact"},
                     "default": {"name": "x_fast", "role": "default"}},
        "charts": [
            {"file": "cpu-time", "type": "bars", "table": "bars.tsv", "title": "CPU time (numbers made up for the example)",
             "subtitle": "CPU seconds, one thread, each command run three times, the median; bars as a share of X's", "humanize": True},
            {"file": "scaling-cpu", "type": "lines", "table": "scaling.tsv", "title": "CPU time as the cohort grows (numbers made up)",
             "subtitle": "One thread, each command run once; 1,000 and 2,000 people public, larger cohorts simulated",
             "ylabel": "CPU seconds", "xlabel": "people", "humanize": True}]}, indent=1) + "\n",
    "bars.tsv": "group\tnote\tprogram\tvalue\tsource\testimate\n"
                "The public campaign (300 runs)\t1000 Genomes\torig\t5340\tpublic\t0\n"
                "The public campaign (300 runs)\t\texact\t1210\tpublic\t0\n"
                "The public campaign (300 runs)\t\tdefault\t82\tpublic\t0\n"
                "One small run\t\torig\t1.9\tpublic\t0\n"
                "One small run\t\texact\t2.3\tpublic\t0\n"
                "One small run\t\tdefault\t2.2\tpublic\t0\n"
                "100,000 people\t100,000 markers\torig\t32040\tsimulated\t1\n"
                "100,000 people\t\texact\t9000\tsimulated\t0\n"
                "100,000 people\t\tdefault\t8280\tsimulated\t0\n",
    "scaling.tsv": "program\tx\tvalue\tsource\testimate\n" + "".join(
        "%s\t%d\t%s\t%s\t%d\n" % (p, n, v, "public" if n <= 2000 else "simulated", e)
        for p, pts in (("orig", ((1000, 14, 0), (2000, 29, 0), (10000, 310, 0), (50000, 5100, 0), (100000, 32040, 1))),
                       ("exact", ((1000, 3.1, 0), (2000, 6.5, 0), (10000, 90, 0), (50000, 2300, 0), (100000, 9000, 0))),
                       ("default", ((1000, 0.4, 0), (2000, 1.3, 0), (10000, 40, 0), (50000, 1900, 0), (100000, 8280, 0))))
        for n, v, e in pts),
}


def main():
    a = sys.argv[1:]
    if len(a) == 2 and a[0] == "--example":
        os.makedirs(a[1], exist_ok=True)
        for name, text in EXAMPLE.items():
            with open(os.path.join(a[1], name), "w") as f:
                f.write(text)
        print("wrote %s; draw it with: python3 %s %s" % (", ".join(EXAMPLE), sys.argv[0], os.path.join(a[1], "charts.json")))
        return
    png = None
    if "--png" in a:
        i = a.index("--png")
        if i + 1 >= len(a):
            die("--png needs a directory")
        png = a[i + 1]
        del a[i:i + 2]
    if len(a) != 1 or a[0].startswith("-"):
        die("usage: plot_bench.py charts.json [--png DIR]   or   plot_bench.py --example DIR")
    with open(a[0]) as f:
        cfg = json.load(f)
    base = os.path.dirname(os.path.abspath(a[0]))
    out = os.path.join(base, cfg.get("out", "."))
    for ch in cfg["charts"]:
        for key in ("file", "type", "table", "title", "subtitle"):
            if key not in ch:
                die("a chart of the config has no \"%s\"" % key)
        {"bars": bars, "lines": lines}.get(ch["type"], lambda *_: die("the type of a chart is bars or lines, not '%s'" % ch["type"]))(cfg, ch, base, out, png)
        print("%s-light.svg, %s-dark.svg" % (ch["file"], ch["file"]))


if __name__ == "__main__":
    main()
