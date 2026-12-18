"""EXPLORATORY: observations (28a-d). numpy only. Rules fixed Nov 26 in notes/observations.md before the runs.
Definitions as written there: t50 = first step with held-out acc > 50%; defect midpoint = halfway between the test
defect at the first checkpoint with train acc >= 99% and its median after held-out acc >= 99%; onset50 = first step
after memorization with defect below the midpoint; 'leads' when onset50 < t50."""
import os, numpy as np
R = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "runs")
def load(n):
    m = dict(np.load(f"{R}/{n}/metrics.npz")); d = dict(np.load(f"{R}/{n}/defect.npz")); return m, d
def first(s, mask):
    i = np.flatnonzero(mask); return int(s[i[0]]) if len(i) else None
def stats(n):
    m, d = load(n); s = d["step"]; y = d["defect_eq_test"]
    tr = np.interp(s, m["step"], m["train_acc"]); te = np.interp(s, m["step"], m["test_acc"])
    t50 = first(m["step"], m["test_acc"] > 0.5); mx = float(m["test_acc"].max()); end = float(m["test_acc"][-1])
    imem = np.flatnonzero(tr >= 0.99); post = te >= 0.99
    on = None
    if len(imem) and post.any():
        mid = 0.5 * (y[imem[0]] + np.median(y[post])); k = np.arange(len(s)) >= imem[0]
        on = first(s, k & (y < mid))
    lead = (t50 is not None and on is not None and on < t50)
    return dict(t50=t50, on=on, lead=lead, mx=mx, end=end)
out = ["# Observations (28a-d) - EXPLORATORY (explore/check28.py)", ""]
def row(n, st): return f"| {n} | {st['t50']} | {st['on']} | {'yes' if st['lead'] else 'no'} | {st['mx']:.3f} | {st['end']:.3f} |"
hdr = ["| run | t50 | defect onset50 | leads | max test | end test |", "|---|---|---|---|---|---|"]
out += ["## (28a) defect leads in >= 4 of 5"]
for fam in ["zp59_tf", "zp59_mlp", "zp113_mlp", "s5_mlp"]:
    S = {f"{fam}_s{i}": stats(f"{fam}_s{i}") for i in range(5)}; k = sum(v["lead"] for v in S.values())
    out += ["", f"**{fam}: {k}/5 -> {'MET' if k >= 4 else 'not met'}**", ""] + hdr + [row(n, v) for n, v in S.items()]
base = [stats(f"zp59_tf_s{i}")["t50"] for i in range(5)]; med = float(np.median([b if b else np.inf for b in base]))
R1 = {f"zp59_tf_sym1_s{i}": stats(f"zp59_tf_sym1_s{i}") for i in range(3)}
R2 = {f"zp59_tf_symrelabel1_s{i}": stats(f"zp59_tf_symrelabel1_s{i}") for i in range(3)}
a = sum(v["t50"] is not None and v["t50"] < med for v in R1.values()); b = sum(v["t50"] is None or v["t50"] >= med for v in R2.values())
out += ["", f"## (28b) Z59 reward vs median baseline t50 = {med:.0f}", f"**reward below: {a}/3; relabeled not below: {b}/3 -> {'MET' if a == 3 and b == 3 else 'not met'}**", ""] + hdr + [row(n, v) for n, v in {**R1, **R2}.items()]
P = {f"zp113_tf_symnormneg1_s{i}": stats(f"zp113_tf_symnormneg1_s{i}") for i in range(5)}
C = {f"zp113_tf_symnormrelneg1_s{i}": stats(f"zp113_tf_symnormrelneg1_s{i}") for i in range(5)}
a = sum(v["mx"] < 0.5 for v in P.values()); b = sum(v["t50"] is not None for v in C.values())
out += ["", "## (28c) normalized penalty, 5 seeds", f"**penalty max < 50%: {a}/5; control reaches 50%: {b}/5 -> {'MET' if a >= 4 and b >= 4 else 'not met'}**", ""] + hdr + [row(n, v) for n, v in {**P, **C}.items()]
W = {f"zp113_tf_sym1_wd0_s{i}": stats(f"zp113_tf_sym1_wd0_s{i}") for i in range(5)}
a = sum(v["end"] < 0.5 for v in W.values())
out += ["", "## (28d) no-wd reward transformer, 5 seeds", f"**ends < 50%: {a}/5 -> {'MET' if a >= 4 else 'not met'}**", ""] + hdr + [row(n, v) for n, v in W.items()]
open(os.path.join(R, "..", "notes", "check28.md"), "w").write("\n".join(out) + "\n"); print("\n".join(out))
