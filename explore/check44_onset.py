"""EXPLORATORY, observations (44), Dec 3 (rule written first). Can the newer onset replace common.onset? numpy only.
Usage: python explore/check44_onset.py   -> notes/check44-onset.md"""
import os, sys
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.join(HERE, ".."); sys.path[:0] = [os.path.join(ROOT, "src"), HERE]
from common import onset as old_onset
from defect_lib30 import onset as new_onset


def both(run):
    d = np.load(os.path.join(ROOT, "runs", run, "defect.npz")); m = dict(np.load(os.path.join(ROOT, "runs", run, "metrics.npz")))
    s, y = d["step"], d["defect_eq_test"]
    o = old_onset(s, y, .1, m); n = new_onset(s, y, m, frac=0.1)
    tr = np.interp(s, m["step"], m["train_acc"]); i = np.flatnonzero(tr >= 0.99); mem = int(s[i[0]]) if len(i) else None
    return (None if o is None or np.isnan(o) else int(o)), n, mem


fmt = lambda v: "none" if v is None else f"{v}"
out = ["# (44) Can the newer onset replace common.onset? - EXPLORATORY (explore/check44_onset.py)", "",
       "Rule: notes/observations.md (44). 10% onsets of the held-out defect, in steps.", "",
       "| run | old | new | new - old | memorization checkpoint | counts for |", "|---|---|---|---|---|---|"]
agree = n_a = stuck_ok = 0
for fam, role in (("zp113_tf", "a"), ("zp59_tf", "a"), ("s5_mlp", "a"), ("zp113_mlp", "b"), ("zp59_mlp", "descriptive")):
    for i in range(5):
        r = f"{fam}_s{i}"
        if not os.path.exists(os.path.join(ROOT, "runs", r, "defect.npz")): out.append(f"| {r} | missing | | | | {role} |"); continue
        o, n, mem = both(r); diff = "" if None in (o, n) else f"{n - o:+d}"
        if role == "a":
            n_a += 1; agree += (o is not None and n is not None and abs(n - o) <= 1000)
        if role == "b": stuck_ok += (n is not None and mem is not None and n > mem)
        out.append(f"| {r} | {fmt(o)} | {fmt(n)} | {diff} | {fmt(mem)} | {role} |")
a_ok, b_ok = agree >= 12, stuck_ok >= 4
out += ["", f"(44a) agree within 1k: {agree}/{n_a} -> {'met' if a_ok else 'not met'};  (44b) new onset after memorization "
        f"checkpoint: {stuck_ok}/5 -> {'met' if b_ok else 'not met'};  **{'SWITCH' if a_ok and b_ok else 'KEEP OLD + FLAG FLOOR'}**"]
open(os.path.join(ROOT, "notes", "check44-onset.md"), "w").write("\n".join(out) + "\n"); print("\n".join(out))
