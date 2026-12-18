"""Recompute every cell of the report's per-run summary table (Table 2, tab:main) from the saved run files and flag any
cell that does not match what the report prints. Numpy only; changes nothing. (Dec 17)

    python explore/verify_table2.py

Definitions as in the report (src/common.py): t50 = first step with held-out accuracy > 50%; onsets via onset_checked
(memorization level = median over steps 500-3000, level after grokking = median over checkpoints with held-out accuracy
>= 99%, only steps > 3000 count), reported relative to t50; final defect and certified share = medians over checkpoints
with held-out accuracy >= 99%. Cells: median over seeds [min, max]; seeds whose onset is undefined ("early") are dropped
from that cell.
"""
import os, sys
import numpy as np
ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
sys.path.insert(0, os.path.join(ROOT, "src"))
from common import TF_SEEDS, grok_step, onset_checked, after_grokking

SETTINGS = {"Transformer (30%)": TF_SEEDS,
            "Transformer (40%)": [f"zp113_tf40_s{s}" for s in range(5)],
            "MLP (40%)": [f"zp113_mlp_s{s}" for s in range(5)],
            "MLP (30%, control)": [f"zp113_mlp_f03_s{s}" for s in range(5)]}
# What the report prints: (median, min, max); None = not a number in the table
PRINTED = {
 "Transformer (30%)":  {"t50": (20.1, 9.7, 25.2), "on10": (-5.0, -7.1, -3.4), "on50": (-1.2, -2.6, -0.7), "final": (0.27, 0.22, 0.41), "cert": (0.47, 0.09, 0.62)},
 "Transformer (40%)":  {"t50": (6.8, 4.5, 9.5), "on10": (-2.6, -3.4, -2.0), "on50": (-0.8, -1.0, -0.2), "final": (0.20, 0.13, 0.25), "cert": (0.60, 0.08, 0.80)},
 "MLP (40%)":          {"t50": (3.0, 2.9, 3.2), "on10": None, "on50": (1.1, 0.9, 1.6), "final": (0.03, 0.01, 0.03), "cert": (1.00, 1.00, 1.00)},
 "MLP (30%, control)": {"t50": (9.9, 8.4, 10.6), "on10": (-3.1, -3.4, -2.3), "on50": (0.6, 0.2, 1.6), "final": (0.06, 0.05, 0.10), "cert": (1.00, 1.00, 1.00)},
}
TOL = {"t50": 0.05, "on10": 0.05, "on50": 0.05, "final": 0.005, "cert": 0.005}   # half of the printed rounding step


def run_values(name):
    m = np.load(os.path.join(ROOT, "runs", name, "metrics.npz")); d = np.load(os.path.join(ROOT, "runs", name, "defect.npz"))
    t50 = grok_step(m); post = after_grokking(d["step"], m); y = d["defect_eq_test"]
    out = {"t50": t50 / 1000, "final": float(np.median(y[post])), "cert": float(np.median(d["certified_test"][post]))}
    for key, f in [("on10", 0.1), ("on50", 0.5)]:
        v, flag = onset_checked(d["step"], y, f, m)
        out[key] = (v - t50) / 1000 if np.isfinite(v) else np.nan
        out[key + "_flag"] = flag
    return out


def summary(vals):
    v = np.array([x for x in vals if np.isfinite(x)])
    return (float(np.median(v)), float(v.min()), float(v.max()), len(v)) if len(v) else None


bad = 0
for setting, runs in SETTINGS.items():
    rows = {r: run_values(r) for r in runs}
    print(f"\n{setting}")
    for r, v in rows.items():
        print(f"  {r}: t50 {v['t50']:.2f}k, on10 {v['on10']:+.2f} {v['on10_flag']}, on50 {v['on50']:+.2f} {v['on50_flag']}, "
              f"final {v['final']:.3f}, cert {v['cert']:.3f}")
    for key in ["t50", "on10", "on50", "final", "cert"]:
        vals = [rows[r][key] for r in runs]
        if setting == "Transformer (40%)" and key == "on10":   # table footnote: over 4 seeds, the floor seed (s1) left out
            vals = [rows[r][key] for r in runs if rows[r]["on10_flag"] != "floor"]
        s = summary(vals); want = PRINTED[setting][key]
        if want is None:
            print(f"  {key}: printed as text (see footnote); computed {s}"); continue
        ok = s is not None and all(abs(a - b) <= TOL[key] + 1e-9 for a, b in zip(s[:3], want))
        bad += not ok
        print(f"  {key}: computed {s[0]:.3f} [{s[1]:.3f}, {s[2]:.3f}] over {s[3]} seeds; printed {want} -> {'OK' if ok else 'MISMATCH'}")
print(f"\n{bad} mismatched cells")
