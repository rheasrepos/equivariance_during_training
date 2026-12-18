"""The averaged (Markov) bound over the same window as Table 2 (Dec 17, descriptive; numpy only).

    python explore/markov_window.py

Reads runs/<name>/markov.npz written by explore/check46_markov.py (per checkpoint: B = min(1, 4 D / M^2)) and reports,
per run, B at the last checkpoint and its median over checkpoints with held-out accuracy >= 99% (common.after_grokking).
Note: markov.npz exists for the 30k run of transformer seed 3, not the 40k retrain.
"""
import os, sys
import numpy as np
ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
sys.path.insert(0, os.path.join(ROOT, "src"))
from common import after_grokking

for fam in ("zp113_tf", "zp113_mlp"):
    for i in range(5):
        r = os.path.join(ROOT, "runs", f"{fam}_s{i}")
        H, m = np.load(os.path.join(r, "markov.npz")), np.load(os.path.join(r, "metrics.npz"))
        w = after_grokking(H["step"], m)
        print(f"{fam}_s{i}: last {H['B'][-1]:.3f}, median after grokking {np.median(H['B'][w]):.3f} "
              f"(min {H['B'][w].min():.3f}, {w.sum()} checkpoints); actual error at last {H['err'][-1]:.4f}")
