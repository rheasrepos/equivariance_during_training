"""The race between the rule and memorization, from runs/zp113_tf_s*/ablation.npz (src/ablate_leftover.py), numpy only.
key-only  = MLP neurons replaced by their part at the run's key frequencies (the rule's circuit)
rest-only = MLP neurons replaced by everything else (memorization and non-key structure)
x = training steps from the 50% held-out point (t50). Median seed (src/common.median_seed) bold, other seeds faint.
Usage: python src/race_figure.py   -> figures/race.png"""
import os, sys
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import save_figure, grok_step, median_seed, TF_SEEDS

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
SUB = {"transformer": "the non-key part holds the memorized training answers and fades; the key part takes over",
       "MLP": "the non-key part also answers held-out pairs (peaks 97.5-100%; by 100k steps 61-98%)"}
ARCHS = [("transformer", TF_SEEDS, (-25, 8)), ("MLP", [f"zp113_mlp_s{i}" for i in range(5)], (-3, 6))]
LINES = [("full", "full network", "#333333"), ("key_only", "key part only", "#4ecdc4"),
         ("rest_only", "non-key part only", "#ff6b6b")]


def main(compact=False):
    """compact=True (Dec 18): PDF version, no suptitle or subtitles, larger type -> figures/race_compact.png"""
    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    plt.rcParams.update({"font.size": 11 if compact else 9, "axes.spines.top": False, "axes.spines.right": False})
    fig, axes = plt.subplots(2, 2, figsize=(11, 6.6) if compact else (13, 9)); fig.patch.set_facecolor("white"); used = []; reps = []
    for row, (arch, runs, xlim) in zip(axes, ARCHS):
        for r in runs:
            f = os.path.join(ROOT, "runs", r, "ablation.npz")
            if not os.path.exists(f):
                raise SystemExit(f"missing {os.path.relpath(f, ROOT)}: run  python src/ablate_leftover.py runs/{r}  first")
        rep = median_seed(runs); reps.append(rep)
        for r in sorted(runs, key=lambda r: r == rep):
            A = np.load(os.path.join(ROOT, "runs", r, "ablation.npz")); t50 = grok_step(np.load(os.path.join(ROOT, "runs", r, "metrics.npz")))
            # Dec 9: from step 500 (training pairs memorized by ~450), not the start-up transient
            used.append(r); k = A["step"] >= 500; x = (A["step"][k] - t50) / 1000; b = r == rep
            for ax, split in zip(row, ("test", "train")):
                for key, lab, col in LINES:
                    ax.plot(x, A[f"{key}_{split}_acc"][k], c=col, lw=2.2 if b else 0.9, alpha=1 if b else 0.35, label=lab if b else None)
        for ax, split, t in ((row[0], "held-out", "Held-out accuracy"), (row[1], "training", "Training accuracy")):
            ax.axvline(0, c="0.5", lw=0.8); ax.set_xlim(*xlim); ax.set_ylim(-0.02, 1.04); ax.grid(alpha=0.3)
            ax.set_xlabel("training steps from the 50% held-out point (thousands; 0 = t50)")
            ax.set_ylabel(f"{split} accuracy (share of pairs correct)")
            if compact:
                ax.set_title(f"{'MLP' if arch == 'MLP' else arch.capitalize()}: {t.lower()}", loc="left", fontweight="bold", pad=4)
                ax.set_ylabel(f"{split} accuracy"); ax.set_xlabel("steps from $t_{50}$ (thousands)")
                continue
            ax.set_title(f"{arch}: {t} vs steps from t50", loc="left", fontweight="bold", pad=16)
            ax.text(0, 1.015, SUB[arch], transform=ax.transAxes, fontsize=7.5, color="0.35")
        row[0].legend(fontsize=8, loc="center left", frameon=False)
    if compact:
        fig.tight_layout(h_pad=1.2, w_pad=1.5); out = os.path.join(ROOT, "figures", "race_compact.png")
        save_figure(fig, out, runs=used, dpi=200); print("wrote", os.path.relpath(out, ROOT)); return
    fig.suptitle("Which part of the MLP neurons carries the answers: in the transformer the key-frequency part takes over from "
                 "memorization before t50; in the MLP both parts carry the rule\n"
                 f"Addition mod 113, 5 seeds per architecture; bold = median seed ({', '.join(reps)}), faint = other seeds. "
                 "Accuracy with the MLP neurons replaced by only their key part or only their non-key part (src/ablate_leftover.py).",
                 x=0.01, ha="left", fontsize=10)
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    out = os.path.join(ROOT, "figures", "race.png"); save_figure(fig, out, runs=used, dpi=160); print("wrote", os.path.relpath(out, ROOT))

if __name__ == "__main__":
    main(); main(compact=True)
