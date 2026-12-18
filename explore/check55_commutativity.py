"""Check 55 (POST HOC, rule in notes/observations.md, Dec 17): Hwang & Park-style commutativity violation vs the defect.

    python explore/check55_commutativity.py

Needs torch (loads every checkpoint; a few minutes per run). Writes notes/check55-commutativity.md and prints the table.
C(t) = mean over held-out pairs of symmetric KL( softmax f(.|a,b) || softmax f(.|b,a) ).
"""
import os, sys
import numpy as np
ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
sys.path.insert(0, os.path.join(ROOT, "src"))
import torch
from common import TF_SEEDS, grok_step, onset_checked
from representations import load_run, model_at, all_inputs

SETTINGS = {"Transformer (30%)": TF_SEEDS, "MLP (40%)": [f"zp113_mlp_s{s}" for s in range(5)],
            "MLP (30%)": [f"zp113_mlp_f03_s{s}" for s in range(5)]}


def comm_violation(model, run):
    n = run["G"].n
    with torch.no_grad(): L = model(all_inputs(n)).double()
    logp = torch.log_softmax(L, 1).numpy()
    te = np.asarray(run["te"]); a, b = np.divmod(te, n); sw = b * n + a
    P, Q = logp[te], logp[sw]
    kl = lambda x, y: np.sum(np.exp(x) * (x - y), 1)
    return float(np.mean(0.5 * (kl(P, Q) + kl(Q, P))))


rows = ["| setting | run | t50 (k) | C 10% onset (k) | defect 10% onset (k) | C 50% onset (k) | defect 50% onset (k) |", "|---|---|---|---|---|---|---|"]
summ = []
for setting, runs in SETTINGS.items():
    first10 = first50 = n10 = n50 = 0; gaps = []
    for name in runs:
        run = load_run(name); m = run["metrics"]; steps = np.array(run["steps"])
        C = np.array([comm_violation(model_at(run, s), run) for s in steps])
        np.savez(os.path.join(ROOT, "runs", name, "commutativity.npz"), step=steps, C=C)
        d = np.load(os.path.join(ROOT, "runs", name, "defect.npz")); t50 = grok_step(m)
        out = []
        for f in (.1, .5):
            c, _ = onset_checked(steps, C, f, m); dd, _ = onset_checked(d["step"], d["defect_eq_test"], f, m)
            out += [(c - t50) / 1000, (dd - t50) / 1000]
        rows.append(f"| {setting} | {name} | {t50/1000:.1f} | {out[0]:+.2f} | {out[1]:+.2f} | {out[2]:+.2f} | {out[3]:+.2f} |")
        if np.isfinite(out[0]) and np.isfinite(out[1]): n10 += 1; first10 += out[0] < out[1]; gaps.append(out[1] - out[0])
        if np.isfinite(out[2]) and np.isfinite(out[3]): n50 += 1; first50 += out[2] < out[3]
    summ.append(f"{setting}: C's 10% onset before the defect's in {first10}/{n10}, 50% onset in {first50}/{n50}; "
                f"median gap (defect minus C) at 10%: {np.median(gaps) if gaps else float('nan'):+.2f}k")
out = ["# Check 55 (post hoc): commutativity violation vs defect", "", "Rule: notes/observations.md (55).", "", *rows, "", *summ]
open(os.path.join(ROOT, "notes", "check55-commutativity.md"), "w").write("\n".join(out) + "\n")
print("\n".join(out))
