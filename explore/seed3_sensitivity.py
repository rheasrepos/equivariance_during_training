"""Do the 30%-data transformer medians in Table 2 depend on seed 3? (Dec 17, descriptive; numpy only)

    python explore/seed3_sensitivity.py

Recomputes the Transformer (30%) column three ways: as reported (seed 3 = 40k retrain), without seed 3, and with the
original 30k run of seed 3. Same definitions as explore/verify_table2.py.
"""
import os, sys
import numpy as np
ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
sys.path.insert(0, os.path.join(ROOT, "src"))
from common import grok_step, onset_checked, after_grokking


def vals(name):
    m = np.load(os.path.join(ROOT, "runs", name, "metrics.npz")); d = np.load(os.path.join(ROOT, "runs", name, "defect.npz"))
    t50 = grok_step(m); post = after_grokking(d["step"], m); y = d["defect_eq_test"]
    o = {"t50 (k)": t50 / 1000, "final defect": np.median(y[post]), "certified": np.median(d["certified_test"][post]),
         "post-grokking checkpoints": int(post.sum())}
    for k, f in [("10% onset (k)", .1), ("50% onset (k)", .5)]:
        v, _ = onset_checked(d["step"], y, f, m); o[k] = (v - t50) / 1000 if np.isfinite(v) else np.nan
    return o


base = ["zp113_tf_s0", "zp113_tf_s1", "zp113_tf_s2", "zp113_tf_s4"]
sets = {"as reported (s3 = 40k retrain)": base + ["zp113_tf_s3_40k"], "without seed 3": base,
        "with the 30k run of seed 3": base + ["zp113_tf_s3"]}
for r in ["zp113_tf_s3_40k", "zp113_tf_s3"]:
    print(r, {k: round(float(v), 3) for k, v in vals(r).items()})
for label, runs in sets.items():
    V = [vals(r) for r in runs]
    cells = []
    for k in ["t50 (k)", "10% onset (k)", "50% onset (k)", "final defect", "certified"]:
        x = np.array([v[k] for v in V]); x = x[np.isfinite(x)]
        cells.append(f"{k} {np.median(x):.2f} [{x.min():.2f}, {x.max():.2f}]")
    print(f"\n{label}:\n  " + "\n  ".join(cells))
