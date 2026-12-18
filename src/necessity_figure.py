"""Figure for question 1 (is the structure NECESSARY?): blocking few-frequency structure stops generalization.

Reads only runs/<name>/metrics.npz (no torch). Time runs left to right (linear steps).
  (a) held-out accuracy: normal training (5 seeds), the output penalty in the Fourier basis (nu = 1, 5 seeds), the
      neuron penalty (2 seeds), and the CONTROL: the same output penalty in random directions (5 seeds). No Fourier-penalty
      run reaches 50%, so that group's "median seed" is only the middle name (s2).
  (b) what the penalty acts on: share of the output scores' Fourier power in their 5 strongest frequencies
      (logged by train.py for the penalty runs; the normal runs predate this column)
Every run reaches 100% TRAIN accuracy (they all memorize); the difference is only on held-out pairs.

Usage:  python src/necessity_figure.py        Writes figures/necessity.png
"""
import os
import numpy as np
import sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import save_figure, median_seed

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
GROUPS = [  # (label, color, runs)
    ("normal training", "#333333", [f"zp113_tf_s{i}" for i in range(5)]),
    ("control: same output penalty, random directions", "#4ecdc4", [f"zp113_tf_outrandom1_s{i}" for i in range(5)]),
    ("output penalty, Fourier basis (nu = 1)", "#ff6b6b", [f"zp113_tf_outfourier1_s{i}" for i in range(5)]),
    # Dec 3 cut (median-seed rule): nu = 0.01 / 0.1 / 10 and the 90k-step run are left out of the plot; they end at
    # 19-24% held-out accuracy (finding 125) and are named in the title instead.
    ("neuron penalty, Fourier (nu = 1)", "#9b59b6", ["zp113_tf_neufourier1_s0", "zp113_tf_neufourier1_s1"]),
]


def main(compact=False):
    """compact=True (Dec 18): PDF version without the suptitle and subtitles, larger type -> figures/necessity_compact.png"""
    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    plt.rcParams.update({"font.size": 11 if compact else 9, "axes.spines.top": False, "axes.spines.right": False, "axes.edgecolor": "#999999",
                         "xtick.color": "#999999", "ytick.color": "#999999", "axes.labelcolor": "#333333"})
    fig, axs = plt.subplots(1, 2, figsize=(11, 4.2) if compact else (13, 5.0), gridspec_kw=dict(width_ratios=[1.5, 1]), facecolor="white")
    kfmt = matplotlib.ticker.FuncFormatter(lambda v, _: f"{v / 1000:.0f}k")
    for lab, col, runs in GROUPS:
        finals, tr = [], []
        rep = median_seed(runs)
        for r in sorted(runs, key=lambda r: r == rep):                  # representative (median seed) drawn last, bold
            f = os.path.join(ROOT, "runs", r, "metrics.npz")
            if not os.path.exists(f): continue
            m = np.load(f); finals.append(m["test_acc"][-1]); tr.append(m["train_acc"][-1])
            bold = r == rep
            axs[0].plot(m["step"], m["test_acc"], c=col, lw=2.2 if bold else 0.9, alpha=1.0 if bold else 0.35,
                        label=lab if bold else None)
            if "output_topk_share" in m.files:
                axs[1].plot(m["step"], m["output_topk_share"], c=col, lw=2.2 if bold else 0.9, alpha=1.0 if bold else 0.35)
        if finals:
            for line in axs[0].get_lines():
                if line.get_label() == lab:
                    line.set_label(f"{lab}: {len(finals)} runs, final held-out {min(finals):.0%}" +
                                   (f"-{max(finals):.0%}" if round(min(finals), 2) != round(max(finals), 2) else ""))
            print(f"{lab}: final held-out {[round(v, 3) for v in finals]}, train {[round(v, 3) for v in tr]}")
    ax = axs[0]; ax.set_xlim(0, 30000); ax.set_ylim(0, 1.03); ax.xaxis.set_major_formatter(kfmt)
    ax.set_xlabel("training step"); ax.set_ylabel("held-out accuracy (share of pairs correct)")
    ax.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0))
    ax.set_title("(a) Held-out accuracy vs training step", loc="left", fontsize=10, fontweight="bold", pad=18)
    ax.text(0, 1.02, "pairs never seen in training; 1 = all correct", transform=ax.transAxes, fontsize=8, color="0.35")
    fig.legend(*axs[0].get_legend_handles_labels(), loc="lower left", bbox_to_anchor=(0.06, 0.0), ncol=2, frameon=False, fontsize=8.5)
    ax = axs[1]; ax.set_xlim(0, 30000); ax.set_ylim(0, 1.03); ax.xaxis.set_major_formatter(kfmt)
    ax.set_xlabel("training step"); ax.set_ylabel("share of output power\nin the 5 strongest frequencies")
    ax.set_title("(b) Output frequency concentration vs training step", loc="left", fontsize=10, fontweight="bold", pad=18)
    ax.text(0, 1.02, "what the penalty pushes down; about 0.09 = spread evenly over all 56 frequencies", transform=ax.transAxes, fontsize=8, color="0.35")
    if compact:
        for a in axs: a.texts[-1].set_visible(False)
        axs[0].set_title("(a) Held-out accuracy", loc="left", fontsize=11, fontweight="bold", pad=4)
        axs[1].set_title("(b) Output power in the 5 strongest frequencies", loc="left", fontsize=11, fontweight="bold", pad=4)
        fig.legends[-1].remove(); fig.legend(*axs[0].get_legend_handles_labels(), loc="lower left", bbox_to_anchor=(0.06, 0.0), ncol=2, frameon=False, fontsize=9.5)
        fig.subplots_adjust(left=0.08, right=0.98, top=0.93, bottom=0.30, wspace=0.28)
        out = os.path.join(ROOT, "figures", "necessity_compact.png"); save_figure(fig, out, runs=[r for _, _, rs in GROUPS for r in rs], dpi=200)
        print("wrote", os.path.relpath(out, ROOT)); return
    fig.suptitle("Blocking few-frequency output stops generalization; the same penalty in random directions does not\n"
                 "Addition mod 113, 1-layer transformer, 30% training data; every run memorizes its training pairs. Bold = median seed of each group, "
                 "faint = other seeds.\nNot drawn: output penalty at nu = 0.01, 0.1, 10 and a 90k-step run, which also end at 19-24% held-out accuracy.",
                 x=0.01, ha="left", fontsize=10.5)
    fig.subplots_adjust(left=0.07, right=0.97, top=0.76, bottom=0.24, wspace=0.25)
    out = os.path.join(ROOT, "figures", "necessity.png"); save_figure(fig, out, runs=[r for _, _, rs in GROUPS for r in rs], dpi=170)
    print("wrote", os.path.relpath(out, ROOT))


if __name__ == "__main__":
    main(); main(compact=True)
