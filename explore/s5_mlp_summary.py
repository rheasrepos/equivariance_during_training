"""S5 MLP output defect and certified share after grokking (Dec 17, descriptive; numpy only, reads existing files).

    python explore/s5_mlp_summary.py

For runs/s5_mlp_s0..s4: median over checkpoints with held-out accuracy >= 99% (common.after_grokking) of the
bi-equivariance defect on held-out pairs (defect.npz defect_eq_test, twirl from the S5 table) and the certified share.
"""
import os, sys
import numpy as np
ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
sys.path.insert(0, os.path.join(ROOT, "src"))
from common import after_grokking

for s in range(5):
    p = os.path.join(ROOT, "runs", f"s5_mlp_s{s}")
    d, m = np.load(os.path.join(p, "defect.npz")), np.load(os.path.join(p, "metrics.npz"))
    w = after_grokking(d["step"], m)
    print(f"s5_mlp_s{s}: {w.sum()} checkpoints after grokking, defect {np.median(d['defect_eq_test'][w]):.3f}, "
          f"certified {np.median(d['certified_test'][w]):.2f}, final held-out accuracy {float(m['test_acc'][-1]):.3f}")
