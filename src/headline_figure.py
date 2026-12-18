"""Report figure (Dec 3): transformer vs MLP around the step where held-out accuracy first passes 50%.
Numpy only; reads files earlier scripts wrote:
  metrics.npz (train.py), defect.npz (src/defect.py), cleanup_timing.npz (explore/cleanup_timing.py, check 36),
  layer_defect.npz (src/layer_defect.py; transformers) and stage_onset.npz (explore/mlp_stage_onset.py; MLPs).
Runs: zp113_tf_s0-4 (30% data) and zp113_mlp_s0-4 (40% data), weight decay 1.0. Each panel: x = training step minus that
run's own t50 (thousands of steps), so 0 is where each run's held-out accuracy passes 50%. The median-t50 seed is drawn
bold (src/common.py median_seed), the other four faint.
Usage: python src/headline_figure.py    -> figures/headline_tf_vs_mlp.png"""
import os, sys, textwrap
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import save_figure, grok_step, median_seed, TF_SEEDS

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
FAM = {"transformer": TF_SEEDS, "MLP": [f"zp113_mlp_s{i}" for i in range(5)]}
WIN = {"transformer": (-12, 6), "MLP": (-3, 9)}           # thousands of steps around t50


def load(r):
    d = os.path.join(ROOT, "runs", r); L = lambda f: dict(np.load(os.path.join(d, f))) if os.path.exists(os.path.join(d, f)) else None
    m, D, C = L("metrics.npz"), L("defect.npz"), L("cleanup_timing.npz")
    S = L("layer_defect.npz") or L("stage_onset.npz")
    return m, D, C, S


ROWS = [  # (title, subtitle, y label, function(m, D, C, S) -> list of (x, y, color, legend))
    ("Held-out accuracy and equivariance defect vs steps from the 50% point",
     "accuracy = share of held-out pairs answered correctly; defect = how far the scores are from one shared rule (0 = exact, 1 = none)",
     "fraction (0 to 1)",
     lambda m, D, C, S: [(m["step"], m["test_acc"], "#4caf3f", "held-out accuracy"), (D["step"], D["defect_eq_test"], "#3498db", "equivariance defect")]),
    ("Memorizing neurons vs steps from the 50% point",
     "share of the 512 neurons that push the correct answer up much more on training pairs than on held-out pairs",
     "share of neurons",
     lambda m, D, C, S: [(C["step"], C["mem_neurons"] / 512, "#9b59b6", "memorizing neurons")]),
    ("Frequencies in use vs steps from the 50% point",
     "number of frequencies with at least one neuron that has half or more of its activity at that frequency",
     "number of frequencies",
     lambda m, D, C, S: [(C["step"], C["active_freqs"], "#4ecdc4", "frequencies in use")]),
    ("Dependence on more than a + b, by stage, vs steps from the 50% point",
     "share of each stage's variation on held-out pairs NOT explained by the answer a + b (0 = the stage depends only on the answer)",
     "share not explained by a + b",
     lambda m, D, C, S: [(S["step"], S["neurons"], "#9b59b6", "MLP neurons")] + ([(S["step"], S["mlp_out"], "#ff6b6b", "MLP output")] if "mlp_out" in S else [])
                        + [(S["step"], S["logits"], "#333333", "logits")]),
]


def main(top=False):
    """top=True (Dec 18): first row only, for the figure under the title -> figures/headline_top.png"""
    rows = ROWS[:1] if top else ROWS
    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False})
    fig, ax = plt.subplots(len(rows), 2, figsize=(13, 3.1 * len(rows) + (0.9 if top else 1.2)), squeeze=False); used = []
    for c, (arch, runs) in enumerate(FAM.items()):
        rep = median_seed(runs); lo, hi = WIN[arch]
        for i, (title, sub, ylab, fn) in enumerate(rows):
            a = ax[i, c]
            for r in sorted(runs, key=lambda r: r == rep):            # representative drawn last, on top
                m, D, C, S = load(r)
                if m is None or D is None or C is None or S is None: continue
                t50 = grok_step(m); used.append(r)
                for x, y, col, lab in fn(m, D, C, S):
                    xs = (np.asarray(x) - t50) / 1000; k = (xs >= lo - 1) & (xs <= hi + 1) & (np.asarray(x) >= 200)   # skip the first few checkpoints (step 0-150)
                    a.plot(xs[k], np.asarray(y)[k], c=col, lw=2.2 if r == rep else 0.9, alpha=1.0 if r == rep else 0.35,
                           label=lab if r == rep else None)
            a.axvline(0, c="0.35", lw=0.9, ls="--"); a.set_xlim(lo, hi); a.grid(alpha=0.3)
            a.set_title(f"{arch}: {title}", loc="left", fontsize=9.5, fontweight="bold", pad=30)
            a.text(0, 1.03, "\n".join(textwrap.wrap(sub, 105)), transform=a.transAxes, fontsize=7.6, color="0.35", va="bottom")
            a.set_ylabel(ylab); a.set_xlabel("training steps from the run's own 50% point (thousands; dashed line = 0)")
            if c == 0 or i == 0: a.legend(fontsize=7.5, loc="best", frameon=False)
    if top:
        for a, lab in zip(ax[0], ["Transformer (30% data, 5 seeds)", "MLP (40% data, 5 seeds)"]):
            a.texts[-1].set_visible(False); a.set_title(lab, loc="left", fontsize=11, fontweight="bold", pad=6)
        fig.tight_layout(h_pad=2.2); out = os.path.join(ROOT, "figures", "headline_top.png")
        save_figure(fig, out, runs=sorted(set(used)), dpi=200); print("wrote", os.path.relpath(out, ROOT)); return
    fig.suptitle("Transformer vs MLP: most of the defect's fall comes BEFORE held-out accuracy rises in the transformer, AFTER it in the MLP\n"
                 "Addition mod 113, weight decay 1.0; 5 seeds each (transformer 30% data, MLP 40% data). Bold line = the seed with the median "
                 "50% point; faint lines = the other four.", x=0.01, ha="left", fontsize=10.5)
    fig.tight_layout(rect=(0, 0, 1, 0.95), h_pad=2.2)
    out = os.path.join(ROOT, "figures", "headline_tf_vs_mlp.png"); save_figure(fig, out, runs=sorted(set(used)), dpi=160)
    print("wrote", os.path.relpath(out, ROOT), "| representative:", {a: median_seed(r) for a, r in FAM.items()})


if __name__ == "__main__":
    main(); main(top=True)
