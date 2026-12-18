"""Which version of the symmetry loss does what? (findings 88-90, 136-141)

Three versions of mu * defect(train pairs) added to the cross-entropy, each as a reward (mu = 1) and a penalty (mu = -1):
  plain       the equivariance defect (counts every deviation of the score pattern, including harmless ones)
  normalized  each pair's wrong-answer margins with the pair's own offset and scale removed (src/robust_defect.py)
  decisive    only the correct-vs-runner-up margin, its spread across pairs relative to the scores' size (decisive_abs)
Reads only metrics.npz and defect.npz (no torch).
  (a) rewards: held-out accuracy        (b) penalties: held-out accuracy
  (c) penalties: the plain group defect on held-out pairs (runs/<name>/defect.npz, the same measure for every run)

Usage:  python src/loss_variants_figure.py        Writes figures/loss_variants.png
"""
import os, sys
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import save_figure, grok_step, median_seed

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
T = "zp113_tf_{}_s{}"
REWARDS = [("no symmetry loss (baseline)", "#333333", [f"zp113_tf_s{i}" for i in range(3)]),
           ("plain, mu = 1", "#4caf3f", [T.format("sym1", i) for i in range(3)]),
           ("normalized, mu = 1", "#3498db", [T.format("symnorm1", i) for i in range(3)]),
           ("decisive, mu = 1", "#ff8c42", [T.format("symdecabs1", i) for i in range(2)])]
PENALTIES = [("no symmetry loss (baseline)", "#333333", [f"zp113_tf_s{i}" for i in range(3)]),
             ("plain, mu = -1", "#ff6b6b", [T.format("symneg1", i) for i in range(3)]),
             ("normalized, mu = -1", "#3498db", [T.format("symnormneg1", i) for i in range(3)]),
             ("decisive, mu = -1 [not interpretable]", "#999999", [T.format("symdecabsneg1", 0)])]


def load(r):
    p = os.path.join(ROOT, "runs", r, "metrics.npz")
    return np.load(p) if os.path.exists(p) else None


def main():
    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False})
    fig, ax = plt.subplots(1, 3, figsize=(17, 6.0)); used = []
    for a_acc, a_def, groups in ((ax[0], None, REWARDS), (ax[1], ax[2], PENALTIES)):
        for lab, col, runs in groups:
            ms = [(r, load(r)) for r in runs]; ms = [(r, m) for r, m in ms if m is not None]
            if not ms: continue
            t50 = [grok_step(m) for _, m in ms]
            t = ", ".join("never" if np.isnan(x) else f"{x / 1000:.1f}k" for x in t50)
            mx = max(float(m["test_acc"].max()) for _, m in ms)
            rep = median_seed([r for r, _ in ms])
            for r, m in sorted(ms, key=lambda x: x[0] == rep):            # median seed drawn last, bold; others faint
                used.append(r); k = m["step"] >= 50; b = r == rep
                lw, al = (2.2, 1.0) if b else (0.9, 0.35)
                a_acc.plot(m["step"][k], m["test_acc"][k], c=col, lw=lw, alpha=al, ls=":" if "NOT INTERP" in lab else "-",
                           label=f"{lab}  (n = {len(ms)}; 50% at {t}; best held-out {mx:.0%})" if b else None)
                D = os.path.join(ROOT, "runs", r, "defect.npz")
                if a_def is not None and os.path.exists(D):
                    D = np.load(D); kd = D["step"] >= 50
                    a_def.plot(D["step"][kd], D["defect_eq_test"][kd], c=col, lw=lw, alpha=al, ls=":" if "NOT INTERP" in lab else "-")
    for a in ax:
        a.set_xscale("log"); a.set_xlabel("training step (log scale)"); a.grid(alpha=0.3)
    for a, t, s in ((ax[0], "(a) Rewards: held-out accuracy vs training step", "loss term pushes the network TOWARD the symmetry (mu = +1)"),
                    (ax[1], "(b) Penalties: held-out accuracy vs training step", "loss term pushes the network AWAY from the symmetry (mu = -1)")):
        a.set_ylim(0, 1.03); a.set_ylabel("held-out accuracy (share of pairs correct)")
        a.set_title(t, loc="left", fontweight="bold", pad=18); a.text(0, 1.02, s, transform=a.transAxes, fontsize=8, color="0.35"); a.legend(fontsize=7.5, loc="upper left", bbox_to_anchor=(0, -0.16), frameon=False)
    ax[2].set_ylim(-0.03, 1.15); ax[2].set_ylabel("plain equivariance defect on held-out pairs\n(0 = exact rule pattern; 1 = deviation as large as the scores)")
    ax[2].set_title("(c) Penalties: equivariance defect vs training step", loc="left", fontweight="bold", pad=18)
    ax[2].text(0, 1.02, "did the penalty actually break the symmetry it targets?", transform=ax[2].transAxes, fontsize=8, color="0.35")
    fig.suptitle("Which symmetry loss does what: the plain penalty is gamed (still groks); the normalized penalty blocks generalization; "
                 "the decisive-margin reward does not produce the rule.\nAddition mod 113, 1-layer transformer, 30% training data. "
                 "Bold = median seed of each group (by step at 50% held-out accuracy), faint = other seeds.",
                 x=0.01, ha="left", fontsize=10.5)
    fig.tight_layout(rect=(0, 0, 1, 0.92))
    out = os.path.join(ROOT, "figures", "loss_variants.png"); save_figure(fig, out, runs=used, dpi=160)
    print("wrote", os.path.relpath(out, ROOT))


if __name__ == "__main__":
    main()
