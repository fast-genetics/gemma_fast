"""Check every .assoc.txt of a default-mode run against GEMMA's (expected), column by column,
against the bounds AGENTS.md states (as tests/modes.rs defines them):
logl_H1 1e-8, l_remle/l_mle 1e-7, beta 1e-6 of GEMMA's se, se and p_* 1e-6 relative,
p_lrt: |d| <= (p<=0.5 ? 1.5*ds*p : sqrt(2 ds/pi)) + 1e-12 p, ds = 2|dlogl_H1|.
Other columns must be equal. Reports worst per column, threshold crossings, nan/inf changes.
usage: bounds.py EXPECTED_DIR RUN_DIR NAMES..."""
import sys, os, glob, math
exp, run = sys.argv[1], sys.argv[2]
B = {"logl_H1": 1e-8, "l_remle": 1e-7, "l_mle": 1e-7, "beta": 1e-6, "se": 1e-6}
worst = {}; probs = []
def num(s):
    try: return float(s)
    except ValueError: return None
for n in sys.argv[3:]:
    for f in sorted(glob.glob(f"{exp}/{n}/files/**/*.assoc.txt", recursive=True)):
        g = f.replace(f"{exp}/{n}/files", f"{run}/cases/{n}")
        if not os.path.exists(g): probs.append(f"{n} {os.path.basename(f)}: missing in run"); continue
        A = [l.split("\t") for l in open(f).read().split("\n") if l]
        C = [l.split("\t") for l in open(g).read().split("\n") if l]
        if len(A) != len(C): probs.append(f"{n} {os.path.basename(f)}: rows {len(A)} vs {len(C)}"); continue
        h = A[0]; ix = {c: i for i, c in enumerate(h)}
        for a, b in zip(A[1:], C[1:]):
            for i, c in enumerate(h):
                x, y = a[i], b[i]
                if x == y: continue
                u, v = num(x), num(y)
                if u is None or v is None: probs.append(f"{n} {a[1]} {c}: '{x}' vs '{y}' (text)"); continue
                if math.isnan(u) != math.isnan(v) or math.isinf(u) != math.isinf(v):
                    probs.append(f"{n} {a[1]} {c}: {x} vs {y} (nan/inf)"); continue
                if not math.isfinite(u): continue
                d = abs(u - v)
                if c.startswith("p_"):
                    for t in (5e-8, 0.05):
                        if (u < t) != (v < t): probs.append(f"{n} {a[1]} {c}: {x} vs {y} crosses {t}")
                if c == "beta" and "se" in ix:
                    sc = abs(float(a[ix["se"]]))
                else:
                    sc = max(abs(u), abs(v))
                rel = d / sc if sc > 0 else math.inf
                key = c
                if c == "p_lrt" and "logl_H1" in ix:
                    ds = 2 * abs(float(a[ix["logl_H1"]]) - float(b[ix["logl_H1"]]))
                    p = max(u, v)
                    allow = (1.5 * ds * p if p <= 0.5 else math.sqrt(2 * ds / math.pi)) + 1e-12 * p
                    key = "p_lrt(p<=0.5)" if p <= 0.5 else "p_lrt(p>0.5)"
                    if d > allow: probs.append(f"{n} {a[1]} {c}: {x} vs {y}, d {d:.3e} > allowed {allow:.3e}")
                else:
                    bd = B.get(c, 1e-6 if c.startswith("p_") else 0.0)
                    if rel > bd: probs.append(f"{n} {a[1]} {c}: {x} vs {y}, rel {rel:.3e} > {bd:.0e}")
                w = worst.get(key)
                if w is None or rel > w[0]: worst[key] = (rel, n, a[1], x, y)
for k, w in sorted(worst.items()): print("WORST", k, "%.3e" % w[0], *w[1:])
for p in probs: print("PROBLEM", p)
print("problems", len(probs))
