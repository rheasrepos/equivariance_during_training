"""EXPLORATORY, observations (34), Nov 30 (rule written first). Where does the MLP defect drop?
Usage: python explore/mlp_stage_onset.py     -> notes/mlp-stage-onset.md, runs/<name>/stage_onset.npz"""
import os, sys
import numpy as np, torch
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path[:0] = [os.path.join(HERE, "..", "src"), HERE]
from representations import load_run, model_at, all_inputs
from defect_lib30 import onset, t50, rule_defect

FAMS = ["zp59_mlp", "zp113_mlp", "s5_mlp"]
out = ["# (34) Where does the MLP defect drop? - EXPLORATORY (explore/mlp_stage_onset.py)", "",
       "onset - t50 in steps (negative = leads). Rule: neurons lead in >= 4 of 5 per family.", ""]
verdict = []
for fam in FAMS:
    out += [f"## {fam}", "", "| run | t50 | neurons | logits (rule) | logits (equivariance) |", "|---|---|---|---|---|"]
    lead = 0
    for i in range(5):
        run = load_run(f"{fam}_s{i}"); n = run["G"].n; lab = run["G"].table.ravel(); x = all_inputs(n)
        S, Dn, Dl = [], [], []
        for s in run["steps"]:
            with torch.no_grad(): L, h = model_at(run, s)(x, return_hidden=True)
            Hn = h["neurons"].numpy().astype(np.float64); L = L.numpy().astype(np.float64); L -= L.mean(1, keepdims=True)
            S.append(s); Dn.append(rule_defect(Hn, lab, n, run["tr"], run["te"])); Dl.append(rule_defect(L, lab, n, run["tr"], run["te"]))
        S, Dn, Dl = map(np.array, (S, Dn, Dl))
        d = np.load(os.path.join(run["dir"], "defect.npz")); m = run["metrics"]; T = t50(m)
        np.savez(os.path.join(run["dir"], "stage_onset.npz"), step=S, neurons=Dn, logits=Dl)
        o = [onset(S, Dn, m), onset(S, Dl, m), onset(d["step"], d["defect_eq_test"], m)]
        f = lambda v: "never" if v is None or T is None else f"{v - T:+d}"
        lead += int(o[0] is not None and T is not None and o[0] < T)
        out.append(f"| {fam}_s{i} | {T} | {f(o[0])} | {f(o[1])} | {f(o[2])} |"); print(out[-1], flush=True)
    verdict.append(lead >= 4); out += ["", f"**neurons lead {lead}/5 -> {'met' if lead >= 4 else 'not met'}**", ""]
out.insert(3, f"**(34) {'MET' if all(verdict) else 'NOT MET'}** ({sum(verdict)}/3 families)\n")
open(os.path.join(HERE, "..", "notes", "mlp-stage-onset.md"), "w").write("\n".join(out) + "\n"); print("wrote notes/mlp-stage-onset.md")
