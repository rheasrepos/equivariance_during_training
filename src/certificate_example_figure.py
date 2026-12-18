"""Worked example of the per-pair certificate (Lemma 1), with made-up scores (Dec 18, Rhea asked for a picture of the margin).

Writes figures/certificate_example.png. Matplotlib only; no runs are read.
Shared pattern: correct answer 10, best wrong answer 7, so the margin M = 3.
(b) a pair whose deviation favors a wrong answer by 2.5 < M: certified (correct 9 > that wrong answer 8.5).
(c) a pair whose deviation favors a weaker wrong answer by 4 > M: still answered correctly (10 > 8), but not certified,
    which shows the certificate is one-sided.
"""
import os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
slots = ["-2", "-1", "0\n(correct)", "+1", "+2"]
pattern = [5, 7, 10, 6, 4]
GRAY, DARK, BLUE, ORANGE = "#c9cad0", "#333333", "#3498db", "#f39c12"
pairs = {
    "b": [5.2, 8.5, 9.0, 6.1, 4.1],   # wrong slot -1 gains 1.5, correct loses 1: favors it by 2.5
    "c": [5.0, 7.0, 10.0, 6.0, 8.0],  # wrong slot +2 gains 4: favors it by 4
}
fig, axes = plt.subplots(1, 3, figsize=(11, 3.4), sharey=True)
titles = ["(a) shared pattern: margin M = 3",
          "(b) certified: wrong answer gains 2.5 < M",
          "(c) right, not certified: gains 4 > M"]
for k, ax in enumerate(axes):
    cols = [GRAY] * 5; cols[2] = DARK
    ax.bar(range(5), pattern, color=cols, width=0.7, alpha=0.55 if k else 1.0)
    ax.set_xticks(range(5)); ax.set_xticklabels(slots, fontsize=9)
    ax.set_title(titles[k], fontsize=10, loc="left")
    for s in ("top", "right"): ax.spines[s].set_visible(False)
    if k == 0:
        ax.annotate("", xy=(2.55, 10), xytext=(2.55, 7), arrowprops=dict(arrowstyle="<->", color=ORANGE, lw=2))
        ax.text(2.7, 8.5, "M = 3", color=ORANGE, fontsize=11, va="center", fontweight="bold")
        ax.axhline(7, color=ORANGE, lw=0.8, ls=":")
        ax.text(0, 11.2, "best wrong answer: 7", fontsize=8.5, color="#555")
    else:
        p = pairs["b" if k == 1 else "c"]
        ax.scatter(range(5), p, color=BLUE, marker="_", s=900, lw=3, zorder=3)
        for i in range(5):
            if abs(p[i] - pattern[i]) > 0.3:
                ax.plot([i, i], [pattern[i], p[i]], color=BLUE, ls=":", lw=1.5)
        if k == 1:
            ax.text(-0.3, 11.2, "correct 9 > 8.5: right, and vouched for", fontsize=8.5, color="#555")
        else:
            ax.text(-0.3, 11.2, "correct 10 > 8: right, but the pattern can't vouch", fontsize=8.5, color="#555")
axes[0].set_ylabel("score (made up)")
axes[0].set_ylim(0, 12.5)
fig.tight_layout()
out = os.path.join(ROOT, "figures", "certificate_example.png")
fig.savefig(out, dpi=200)
print("wrote", out)
