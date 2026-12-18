"""EXPLORATORY, Dec 18 (second paperreview.ai review). Post hoc, existing checkpoints, needs torch (run on the Mac).
Per checkpoint, for transformer 30% (TF_SEEDS), MLP 40% and MLP 30% control, held-out pairs H, template Fbar fit on training pairs:
  (6) split of the defect: D = D_within + D_mismatch, where
        D_within   = mean_H ||F - Fbar_H||^2 / mean_H ||F||^2   (spread of held-out pairs around their OWN average)
        D_mismatch = ||Fbar_H - Fbar||^2     / mean_H ||F||^2   (training template vs held-out average)
      (exact identity: mean_H ||F - Fbar||^2 = mean_H ||F - Fbar_H||^2 + ||Fbar_H - Fbar||^2)
  (7) wrong-slot defect: the same defect on slots 1..p-1 only, each pair re-centered over those slots
      (does the shared structure extend beyond the correct-answer spike?)
  (8) robustness lambda*: for each held-out pair, the largest lambda such that Fbar + lambda * delta still ranks slot 0 first
      (lambda* > 1 <=> the answer is right when the template ranks slot 0 first; 0 if the template itself is wrong).
      Reported: median lambda* over held-out pairs (inf capped at 1e3) and the share with lambda* > 2.
Onsets use the report's appendix rule (defect_lib30.onset). Usage: python3 explore/review2_checks.py
  -> runs/<name>/review2_checks.npz, notes/review2-checks.md"""
import os, sys, numpy as np, torch
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path[:0] = [os.path.join(HERE, "..", "src"), HERE]
from representations import load_run, model_at, all_inputs
from defect import twirl_index
from defect_lib30 import onset, t50
from common import TF_SEEDS
FAMS = {"transformer 30%": TF_SEEDS, "MLP 40%": [f"zp113_mlp_s{i}" for i in range(5)], "MLP 30% (control)": [f"zp113_mlp_f03_s{i}" for i in range(5)]}
ROOT = os.path.join(HERE, "..")

def stats(F, tr, te):
    fbar = F[tr].mean(0); Fh = F[te]; den = np.mean(np.sum(Fh ** 2, 1))
    fh = Fh.mean(0); within = np.mean(np.sum((Fh - fh) ** 2, 1)) / den; mism = np.sum((fh - fbar) ** 2) / den
    W = F[:, 1:] - F[:, 1:].mean(1, keepdims=True); wbar = W[tr].mean(0)
    wrong = np.mean(np.sum((W[te] - wbar) ** 2, 1)) / np.mean(np.sum(W[te] ** 2, 1))
    d = Fh - fbar; gap = fbar[0] - fbar[1:]; push = d[:, 1:] - d[:, :1]            # wrong slot s gains push_s per unit lambda
    with np.errstate(divide="ignore", invalid="ignore"):
        lam = np.where(push > 0, gap[None, :] / push, np.inf)
    lam = np.minimum(lam.min(1), 1e3)
    if np.any(gap <= 0): lam = np.zeros(len(d))                                   # the template itself does not rank slot 0 first
    return within, mism, wrong, float(np.median(lam)), float(np.mean(lam > 2))

def curves(name):
    out = os.path.join(ROOT, "runs", name, "review2_checks.npz")
    if os.path.exists(out): return dict(np.load(out))
    run = load_run(name); n = run["G"].n; idx = twirl_index(run["G"].table); x = all_inputs(n); tr, te = run["tr"], run["te"]
    rows = []
    for s in run["steps"]:
        with torch.no_grad(): L = model_at(run, s)(x).numpy().astype(np.float64)
        L -= L.mean(1, keepdims=True); F = L[np.arange(n * n)[:, None], idx]; rows.append(stats(F, tr, te))
    R = np.array(rows); C = dict(step=np.array(run["steps"]), within=R[:, 0], mismatch=R[:, 1], wrong=R[:, 2], lam_med=R[:, 3], lam_gt2=R[:, 4])
    np.savez(out, **C); return C

fmt = lambda v: "n/a" if v is None else f"{v/1000:+.2f}k"
L = ["# Second-review checks (EXPLORATORY, post hoc, Dec 18; explore/review2_checks.py)", "",
     "Onsets are steps minus t50 (report appendix rule, defect_lib30.onset). 'post' = median after grokking (held-out accuracy >= 99%).", "",
     "| family | run | D_within post | D_mismatch post | wrong-slot defect post | wrong-slot 50% onset | full defect 50% onset | median lambda* post | share lambda*>2 post |",
     "|---|---|---|---|---|---|---|---|---|"]
for fam, runs in FAMS.items():
    for r in runs:
        C = curves(r); m = dict(np.load(os.path.join(ROOT, "runs", r, "metrics.npz"))); d = dict(np.load(os.path.join(ROOT, "runs", r, "defect.npz")))
        s = C["step"]; T = t50(m); post = np.interp(s, m["step"], m["test_acc"]) >= 0.99
        rel = lambda v: None if (v is None or T is None) else v - T
        med = lambda k: float(np.median(C[k][post])) if post.any() else float("nan")
        L.append(f"| {fam} | {r} | {med('within'):.3f} | {med('mismatch'):.4f} | {med('wrong'):.3f} | {fmt(rel(onset(s, C['wrong'], m, 0.5)))} | "
                 f"{fmt(rel(onset(d['step'], d['defect_eq_test'], m, 0.5)))} | {med('lam_med'):.2f} | {med('lam_gt2'):.2f} |")
        print(r, "done", flush=True)
open(os.path.join(ROOT, "notes", "review2-checks.md"), "w").write("\n".join(L) + "\n"); print("wrote notes/review2-checks.md")
