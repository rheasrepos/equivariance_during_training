"""Methods figure (Dec 16, Rhea): what the equivariance defect measures, at four moments of one run.

    python src/shared_pattern_figure.py runs/zp113_tf_s0

For each moment (start, memorized, held-out accuracy 50%, end): every held-out pair's 113 centered scores, shifted so
slot 0 is the correct answer and slot s the answer s steps above it (mod 113), drawn as a band (10-90% of held-out pairs)
and 3 example pairs; the shared pattern (mean over TRAINING pairs) as a dark line. Defect = share of the held-out
scores the shared pattern does not explain. Slots are drawn from -56 to +56 so the correct answer sits in the middle.
Writes figures/shared_pattern.png.
"""
import os, sys
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import save_figure, DEFECT
from representations import load_run, model_at, lined_up, key_checkpoints

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")


def main():
    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    d = [a for a in sys.argv[1:] if not a.startswith("--")]
    name = os.path.basename(os.path.normpath(d[0] if d else "runs/zp113_tf_s0"))
    run = load_run(name); n = run["G"].n; te = run["te"]
    moments = key_checkpoints(run)
    fig, axes = plt.subplots(1, len(moments), figsize=(4.2 * len(moments), 3.6))
    off = (np.arange(n) + n // 2 + 1) % n          # reorder slots to -56 .. 56
    xs = np.arange(n) - n // 2
    rng = np.random.default_rng(0); ex = rng.choice(len(te), 3, replace=False)
    m = run["metrics"]
    for a, (lab, s) in zip(axes, moments):
        Fm = lined_up(model_at(run, s), run); fbar = Fm[run["tr"]].mean(0); X = Fm[te]
        D = np.sum((X - fbar) ** 2) / np.sum(X ** 2)
        acc = float(np.interp(s, m["step"], m["test_acc"]))
        lo, hi = np.percentile(X, [10, 90], 0)
        a.fill_between(xs, lo[off], hi[off], color=DEFECT, alpha=0.18, lw=0, label="held-out pairs (10-90%)")
        for j, i in enumerate(ex):
            a.plot(xs, X[i][off], c=DEFECT, lw=0.6, alpha=0.6, label="3 example held-out pairs" if j == 0 else None)
        a.plot(xs, fbar[off], c="#333333", lw=1.6, label="shared pattern (mean over training pairs)")
        a.axvline(0, c="#999999", lw=0.8, ls=":")
        a.set_title(f"{lab}: step {s:,}\nheld-out accuracy {acc:.0%}, defect {D:.2f}", fontsize=10)
        a.set_xlabel("slot: distance from the correct answer"); a.set_xlim(xs[0], xs[-1])
    axes[0].set_ylabel("centered score (logit)")
    axes[0].legend(fontsize=7, loc="lower left")
    fig.suptitle("Shared pattern vs individual held-out pairs, one transformer run (y-scales differ by panel)", fontsize=11)
    fig.tight_layout()
    save_figure(fig, os.path.join(ROOT, "figures", "shared_pattern.png"), runs=[name])
    print("wrote figures/shared_pattern.png")


if __name__ == "__main__":
    main()
