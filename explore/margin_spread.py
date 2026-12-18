"""EXPLORATORY, observations (37), Dec 2 (rule written first). Margin spread CV at t50, MLP vs transformer.
Usage: python explore/margin_spread.py     -> notes/margin-spread.md, runs/<name>/margin_spread.npz"""
import os, sys
import numpy as np, torch
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path[:0] = [os.path.join(HERE, "..", "src"), HERE]
from representations import load_run, model_at, all_inputs
from defect import twirl_index
from defect_lib30 import t50

def cv_at(run, s):
    n = run["G"].n; idx = twirl_index(run["G"].table)
    with torch.no_grad(): L = model_at(run, s)(all_inputs(n)).numpy().astype(np.float64)
    L -= L.mean(1, keepdims=True); F = L[np.arange(n * n)[:, None], idx][run["te"]]
    m = F[:, 0] - F[:, 1:].max(1)
    return float(m.std() / max(abs(m.mean()), 1e-12)), float(np.mean(m > 0))

GROUPS = {"Z113": (["zp113_mlp_s%d" % i for i in range(5)], ["zp113_tf_s%d" % i for i in range(5)]),
          "Z59": (["zp59_mlp_s%d" % i for i in range(5)], ["zp59_tf_s%d" % i for i in (0, 1, 2, 4)])}
out = ["# (37) Margin spread at t50 - EXPLORATORY (explore/margin_spread.py)", "",
       "CV = std / |mean| of the correct-answer margin over held-out pairs, at the first checkpoint with held-out acc > 50%.", ""]
ok = []
for g, (mlps, tfs) in GROUPS.items():
    out += [f"## {g}", "", "| run | t50 checkpoint | held-out acc there | CV at t50 | CV at end |", "|---|---|---|---|---|"]
    cv = {}
    for name in mlps + tfs:
        run = load_run(name); T = t50(run["metrics"]); S = np.array(run["steps"])
        s50 = int(S[S >= T][0]); c, acc = cv_at(run, s50)
        curve = [cv_at(run, s)[0] for s in S]; np.savez(os.path.join(run["dir"], "margin_spread.npz"), step=S, cv=np.array(curve))
        cv[name] = c; out.append(f"| {name} | {s50} | {acc:.3f} | {c:.3f} | {curve[-1]:.3f} |"); print(out[-1], flush=True)
    lo_mlp, hi_tf = min(cv[x] for x in mlps), max(cv[x] for x in tfs); ok.append(lo_mlp > hi_tf)
    out += ["", f"**lowest MLP CV {lo_mlp:.3f} vs highest transformer CV {hi_tf:.3f} -> {'no overlap' if ok[-1] else 'overlap'}**", ""]
out.insert(3, f"**(37) {'MET' if all(ok) else 'NOT MET'}** ({sum(ok)}/2 groups without overlap)\n")
open(os.path.join(HERE, "..", "notes", "margin-spread.md"), "w").write("\n".join(out) + "\n"); print("wrote notes/margin-spread.md")
