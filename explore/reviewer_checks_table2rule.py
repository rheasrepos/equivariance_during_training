"""EXPLORATORY, Dec 18 (second review): Table 4's onsets recomputed with Table 2's rule (src/common.onset_checked:
baseline = median over steps 500-3000, end = median after grokking, onsets only after step 3000; undefined when t50 <= 3000).
Saved files only. -> notes/reviewer-checks-table2rule.md"""
import os, sys, numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path[:0] = [os.path.join(HERE, "..", "src"), HERE]
from common import onset_checked, grok_step, TF_SEEDS
from defect_lib30 import swap_held_out
ROOT = os.path.join(HERE, ".."); R = lambda r, f: dict(np.load(os.path.join(ROOT, "runs", r, f)))
FAMS = {"transformer 30%": TF_SEEDS, "MLP 40%": [f"zp113_mlp_s{i}" for i in range(5)], "MLP 30% (control)": [f"zp113_mlp_f03_s{i}" for i in range(5)]}
L = ["# Table 4 onsets with Table 2's rule (EXPLORATORY, Dec 18; explore/reviewer_checks_table2rule.py)", "", "k steps minus t50; flags: early = t50 <= 3000 (undefined), floor = at the first checkpoint after 3000", "",
     "| family | run | defect 10/50 | held-out loss 10/50 | -margin 10/50 | swap-disjoint defect 10/50 (vs subset t50) |", "|---|---|---|---|---|---|"]
def f(v, fl, T): return "early" if fl == "early" else ("nan" if not np.isfinite(v) else f"{(v - T)/1000:+.2f}" + ("*" if fl == "floor" else ""))
for fam, runs in FAMS.items():
    for r in runs:
        m, d, tj, sp = R(r, "metrics.npz"), R(r, "defect.npz"), R(r, "trajectories.npz"), R(r, "split.npz"); s = d["step"]; T = grok_step(m)
        cells = []
        for y in (d["defect_eq_test"], tj["loss_test"].mean(1), -tj["margin_test"].mean(1)):
            cells.append(" / ".join(f(*onset_checked(s, y, fr, m), T) for fr in (0.1, 0.5)))
        te, tr = sp["idx_test"], sp["idx_train"]; n = int(round(np.sqrt(len(te) + len(tr))))
        sw = swap_held_out(n, tr, te); pos = {int(v): i for i, v in enumerate(te)}; col = np.array([pos[int(v)] for v in sw])
        acc_sw = (tj["margin_test"][:, col] > 0).mean(1); i = np.flatnonzero(acc_sw > 0.5); Tsw = s[i[0]] if len(i) else np.nan
        Rs = os.path.join(ROOT, "runs", r, "reviewer_checks.npz")
        if os.path.exists(Rs):
            C = R(r, "reviewer_checks.npz"); msw = dict(m); msw["step"] = s; msw["test_acc"] = acc_sw; msw["train_acc"] = np.interp(s, m["step"], m["train_acc"])
            cells.append(" / ".join(f(*onset_checked(s, C["defect_swap"], fr, msw), Tsw) for fr in (0.1, 0.5)))
        else: cells.append("not saved")
        L.append(f"| {fam} | {r} | " + " | ".join(cells) + " |")
open(os.path.join(ROOT, "notes", "reviewer-checks-table2rule.md"), "w").write("\n".join(L) + "\n"); print("\n".join(L))
