"""EXPLORATORY, Dec 18 (paperreview.ai review): torch-free version of reviewer_checks.py, from saved files only.
Per-pair held-out margin/loss: runs/<r>/trajectories.npz (margin = correct score minus best wrong score; columns follow
split.npz idx_test). Defect on held-out pairs: defect.npz defect_eq_test. Swap-disjoint defect: construction_sweep.npz
'equivariance|train|swap-held-out' (transformer, MLP 40% only).
(a) fixed thresholds after memorization (no hindsight); (b) same-run baselines with the report's onset rule;
(c) swap-disjoint pairs vs that subset's own 50%-accuracy step; (d) shared pattern alone in the no-weight-decay reward runs.
Usage: python3 explore/reviewer_checks_np.py -> notes/reviewer-checks-saved-files.md (torch version: notes/reviewer-checks.md)"""
import os, sys, numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path[:0] = [os.path.join(HERE, "..", "src"), HERE]
from defect_lib30 import onset, t50, swap_held_out, first
from common import TF_SEEDS
ROOT = os.path.join(HERE, ".."); R = lambda r, f: dict(np.load(os.path.join(ROOT, "runs", r, f)))
FAMS = {"transformer 30%": TF_SEEDS, "MLP 40%": [f"zp113_mlp_s{i}" for i in range(5)], "MLP 30% (control)": [f"zp113_mlp_f03_s{i}" for i in range(5)]}
fmt = lambda v: "never" if v is None else f"{v:+d}"
rel = lambda v, T: None if (v is None or T is None) else v - T
rows = []
for fam, runs in FAMS.items():
    for r in runs:
        m, d, tj, sp = R(r, "metrics.npz"), R(r, "defect.npz"), R(r, "trajectories.npz"), R(r, "split.npz")
        s = d["step"]; assert np.array_equal(s, tj["step"]); T = t50(m)
        tr_acc = np.interp(s, m["step"], m["train_acc"]); mem = np.flatnonzero(tr_acc >= 0.99); i0 = mem[0] if len(mem) else 0
        after = np.arange(len(s)) >= i0; D = d["defect_eq_test"]
        thr = {th: rel(first(s, after & (D < th)), T) for th in (0.9, 0.75)}
        marg = tj["margin_test"].mean(1); loss = tj["loss_test"].mean(1)
        on = {k: {f: rel(onset(s, y, m, f), T) for f in (0.1, 0.5)} for k, y in [("defect", D), ("loss", loss), ("margin", -marg)]}
        te, tr = sp["idx_test"], sp["idx_train"]; n = int(round(np.sqrt(len(te) + len(tr))))
        sw = swap_held_out(n, tr, te); pos = {int(v): i for i, v in enumerate(te)}; col = np.array([pos[int(v)] for v in sw])
        acc_sw = (tj["margin_test"][:, col] > 0).mean(1); Tsw = first(s, acc_sw > 0.5)
        csp = os.path.join(ROOT, "runs", r, "construction_sweep.npz"); on_sw = None
        if os.path.exists(csp):
            Dsw = R(r, "construction_sweep.npz")["equivariance|train|swap-held-out"]
            msw = {"step": s, "train_acc": tr_acc, "test_acc": acc_sw}
            on_sw = {f: rel(onset(s, Dsw, msw, f), Tsw) for f in (0.1, 0.5)}
        rows.append((fam, r, T, thr, on, len(sw), rel(Tsw, T), on_sw))
L = ["# Reviewer checks (EXPLORATORY, post hoc, Dec 18; explore/reviewer_checks_np.py, saved files only)", "",
     "Times are steps minus t50 (negative = before held-out accuracy passes 50%). Onsets use the report's rule (defect_lib30.onset). Checkpoints every 50 steps early, then spaced out.", "",
     "## (a) Fixed thresholds (no hindsight): first step after memorization with defect < 0.9 / < 0.75", "",
     "| family | run | t50 | < 0.9 | < 0.75 |", "|---|---|---|---|---|"]
L += [f"| {f} | {r} | {T} | {fmt(t[0.9])} | {fmt(t[0.75])} |" for f, r, T, t, *_ in rows]
L += ["", "## (b) Same-run baselines: 10% / 50% onsets (report rule) of defect, mean held-out loss, mean held-out correct-answer margin", "",
      "| family | run | defect | held-out loss | margin |", "|---|---|---|---|---|"]
L += [f"| {f} | {r} | " + " | ".join(f"{fmt(o[k][0.1])} / {fmt(o[k][0.5])}" for k in ("defect", "loss", "margin")) + " |" for f, r, T, t, o, *_ in rows]
L += ["", "## (c) Swap-disjoint held-out pairs (neither order trained): defect onsets vs that subset's own 50%-accuracy step", "",
      "| family | run | pairs | subset t50 minus t50 | defect 10% / 50% (vs subset t50) |", "|---|---|---|---|---|"]
L += [f"| {f} | {r} | {nsw} | {fmt(dT)} | " + ("not saved" if osw is None else f"{fmt(osw[0.1])} / {fmt(osw[0.5])}") + " |" for f, r, T, t, o, nsw, dT, osw in rows]
L += ["", "## (d) Reward without weight decay (transformer, 5 seeds): does the shared pattern alone pick the right answer? (last checkpoint, defect.npz)", "",
      "| run | held-out acc | defect | shared-pattern margin M | certified |", "|---|---|---|---|---|"]
for i in range(5):
    r = f"zp113_tf_sym1_wd0_s{i}"; d = R(r, "defect.npz"); m = R(r, "metrics.npz")
    L.append(f"| {r} | {m['test_acc'][-1]:.3f} | {d['defect_eq_test'][-1]:.3f} | {d['margin_bar'][-1]:.1f} | {d['certified_test'][-1]:.3f} |")
open(os.path.join(ROOT, "notes", "reviewer-checks-saved-files.md"), "w").write("\n".join(L) + "\n"); print("\n".join(L))
