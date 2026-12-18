"""Figure for question 3 (weight decay): which setups generalize, and which of those implement the group rule?

Reads only runs/<name>/metrics.npz, defect.npz and swap_split.npz (no torch; run src/swap_split.py first for panel c).
  (a) held-out accuracy over training        (b) equivariance defect over training (held-out pairs; 0 = the group rule exactly)
  (c) end of training: accuracy on held-out pairs whose swap (b, a) was ALSO held out (commutativity lookup cannot answer
      them) against the defect. Top left = generalizes AND implements the rule; top right = generalizes WITHOUT it.
MLP runs solid, transformer runs dashed. One line / point per run.

Usage:  python src/q3_figure.py        Writes figures/q3_weight_decay.png
"""
import os, sys
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import save_figure

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
M80 = "zp113_mlp_frac0.8_{}_s{}"
SETUPS = [  # (label, color, linestyle, marker, runs)
    ("MLP, 80% data, no weight decay",                      "#999999", "-",  "o", [M80.format("wd0", i) for i in range(3)]),
    ("MLP, 80%, no weight decay + commutativity loss",      "#ff8c42", "-",  "o", [M80.format("wd0_comm1", i) for i in range(3)]),
    ("MLP, 80%, weight decay + commutativity loss",         "#3498db", "-",  "o", [M80.format("comm1", i) for i in range(3)]),
    ("MLP, 80%, no weight decay + symmetry reward",         "#4caf3f", "-",  "o", [M80.format("wd0_sym1", i) for i in range(3)]),
    ("MLP, 30% data, no weight decay",                      "#9b59b6", "-",  "D", [f"zp113_mlp_frac0.3_wd0_s{i}" for i in range(3)]),
    ("MLP, 30%, no weight decay + symmetry reward",         "#ff6b6b", "-",  "D", [f"zp113_mlp_frac0.3_wd0_sym1_s{i}" for i in range(3)]),
    ("transformer, 30% data, weight decay (baseline)",      "#333333", "--", "s", [f"zp113_tf_s{i}" for i in range(5)]),
    ("transformer, 30%, no weight decay",                   "#f39c12", "--", "s", ["zp113_tf_wd0_s0"]),
    ("transformer, 30%, no weight decay + symmetry reward", "#4ecdc4", "--", "s", [f"zp113_tf_sym1_wd0_s{i}" for i in range(3)]),
]


def load(run, f):
    p = os.path.join(ROOT, "runs", run, f + ".npz")
    return np.load(p) if os.path.exists(p) else None


def main():
    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False})
    fig, ax = plt.subplots(1, 3, figsize=(17, 5.2), gridspec_kw=dict(width_ratios=[1, 1, 1.1]))
    used, missing = [], []
    for lab, col, ls, mk, runs in SETUPS:
        first = True
        for r in runs:
            m, d, sw = load(r, "metrics"), load(r, "defect"), load(r, "swap_split")
            if m is None or d is None: missing.append(r); continue
            used.append(r); L = lab if first else None; first = False
            k = m["step"] >= 50; kd = d["step"] >= 50
            ax[0].plot(m["step"][k], m["test_acc"][k], c=col, ls=ls, lw=1.6, alpha=0.9, label=L)
            ax[1].plot(d["step"][kd], d["defect_eq_test"][kd], c=col, ls=ls, lw=1.6, alpha=0.9)
            if sw is not None:
                ax[2].scatter(float(np.median(d["defect_eq_test"][-5:])), float(sw["swap_held_out_acc"]), c=col, marker=mk, s=55,
                              edgecolor="white", linewidth=0.6, zorder=3)
            else:
                missing.append(r + " (swap split)")
    for a in ax[:2]:
        a.set_xscale("log"); a.set_xlabel("training step (log scale)"); a.grid(alpha=0.3)
    ax[0].set_ylabel("held-out accuracy"); ax[0].set_ylim(0, 1.03); ax[0].set_title("(a) held-out accuracy", loc="left")
    ax[1].set_ylabel("equivariance defect, held-out pairs\n(0 = exactly the group rule, 1 = none of it)"); ax[1].set_ylim(-0.03, 1.2)
    ax[1].set_title("(b) equivariance defect", loc="left")
    a = ax[2]
    a.axvspan(-0.05, 0.1, color="#4caf3f", alpha=0.08); a.axvspan(0.3, 1.2, ymin=0.9, color="#ff8c42", alpha=0.08)
    a.text(0.0, 1.06, "generalizes AND\nimplements the rule", fontsize=8, color="#2ecc71", va="bottom")
    a.text(0.42, 1.06, "generalizes WITHOUT\nimplementing the rule", fontsize=8, color="#e74c3c", va="bottom")
    a.set_xlim(-0.05, 1.15); a.set_ylim(0, 1.2); a.grid(alpha=0.3)
    a.set_xlabel("equivariance defect at the end of training"); a.set_ylabel("accuracy on held-out pairs whose swap was also held out\n(commutativity lookup cannot answer these)")
    a.set_title("(c) end of training: one point per run", loc="left")
    fig.legend(*ax[0].get_legend_handles_labels(), loc="lower center", ncol=3, fontsize=8.5, frameon=False, bbox_to_anchor=(0.5, -0.02))
    fig.suptitle("Question 3: without weight decay, the commutativity-loss MLP generalizes but keeps a large defect; weight decay or the "
                 "symmetry reward removes it.\nAt the transformer's 30% data, the symmetry reward still makes the MLP generalize without weight "
                 "decay (98.3-98.7%, 3 seeds), but not the transformer (24.6-28%, 3 seeds): the difference is the architecture, not the data.  Addition mod 113.",
                 x=0.01, ha="left", fontsize=10.5)
    fig.tight_layout(rect=(0, 0.1, 1, 0.94))
    out = os.path.join(ROOT, "figures", "q3_weight_decay.png"); save_figure(fig, out, runs=used, dpi=170)
    if missing: print("not plotted (missing data):", ", ".join(missing))
    print("wrote", os.path.relpath(out, ROOT))


if __name__ == "__main__":
    main()
