"""Report figure (Dec 18): how the defect and certificate compare with the closest published work.
Cells checked against the papers (Dec 18; venues: ICML 2026 poster page for Hwang and Park, TMLR 2025 per mlanthology for Shen et al.): Nanda et al. 2023 (arXiv 2301.05217, Sec. 4.1, 5.1), Wu et al. 2025
(arXiv 2410.07476, Sec. 3.2, 5, 5.1), Shen et al. (arXiv 2512.02303, Sec. 2, 3), Hwang and Park (arXiv 2603.01968, Sec. 5, 6).
Usage: python src/related_work_figure.py -> figures/related_work.png"""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import save_figure
ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
COLS = ["Nanda et al.\n(2023)", "Wu et al.\n(2025)", "Shen et al.\n(2025)", "Hwang & Park\n(2026)", "This report"]
# (row label, [(text, kind)]) kind: y = has it, n = does not, p = partly, - = not applicable
# (row label, [(text, kind)]) kind: y = has it, n = does not, p = partly, - = description / does not apply.
# Dec 18 (Rhea): neutral styling (no red), and rows where other work does more than this report, so it is a map, not a scorecard.
ROWS = [
    ("Explains the mechanism\n(the circuit)", [("yes", "y"), ("yes", "y"), ("no", "n"), ("no", "n"), ("no", "n")]),
    ("Guarantee over all inputs", [("no", "n"), ("yes: accuracy\nlower bound", "y"), ("no", "n"), ("no", "n"), ("no: held-out\npairs only", "n")]),
    ("Tasks beyond\ngroup tables", [("no", "n"), ("no", "n"), ("yes: 3D\nmolecular models", "y"), ("yes: graph and\ncomparison tasks", "y"), ("no", "n")]),
    ("Works without the\ncircuit or key frequencies", [("no: uses the\nkey frequencies", "n"), ("no: needs the\ninterpretation", "n"), ("yes", "y"), ("yes", "y"), ("yes: needs only\nthe group table", "y")]),
    ("What it compares", [("logits in the\nFourier basis", "-"), ("model vs idealized\nmodel from the circuit", "-"), ("outputs vs their\nrotation average", "-"), ("outputs on swapped /\nregrouped inputs", "-"), ("outputs under the\nfull group shift", "-")]),
    ("Tracked through training", [("yes", "y"), ("no: trained\nmodel only", "n"), ("yes", "y"), ("yes", "y"), ("yes", "y")]),
    ("Check for each answer", [("no", "n"), ("per-input margins,\nreported as one\naccuracy bound", "p"), ("no", "n"), ("no", "n"), ("yes: the\ncertificate", "y")]),
    ("Timing vs accuracy compared\nacross architectures", [("no", "n"), ("no: one-layer\nMLPs only", "n"), ("no: 3 models,\nno timing vs accuracy", "n"), ("no: mainly a one-\nlayer transformer", "n"), ("yes: transformer\nvs MLP", "y")]),
]
FILL = {"y": "#dbe9f7", "n": "#ffffff", "p": "#eef4fb", "-": "#f3f3f3"}
EDGE = {"y": "none", "n": "#d0d0d0", "p": "none", "-": "none"}

def main():
    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    from matplotlib.patches import FancyBboxPatch
    nr, nc = len(ROWS), len(COLS); W0, W, H, H0 = 2.6, 2.0, 0.78, 0.75
    fig = plt.figure(figsize=(W0 + W * nc + 0.1, H0 + H * nr + 0.1)); ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, W0 + W * nc + 0.1); ax.set_ylim(0, H0 + H * nr + 0.1); ax.invert_yaxis(); ax.axis("off")
    for j, c in enumerate(COLS):
        x = W0 + W * j + W / 2; ours = j == nc - 1
        ax.text(x, H0 / 2 + 0.05, c, ha="center", va="center", fontsize=10.5, fontweight="bold", color="#1a5fb4" if ours else "#222")
    ax.add_patch(FancyBboxPatch((W0 + W * (nc - 1) + 0.04, 0.06), W - 0.08, H0 + H * nr - 0.06, boxstyle="round,pad=0.0,rounding_size=0.08",
                                fill=False, ec="#1a5fb4", lw=2.2, zorder=5))
    for i, (lab, cells) in enumerate(ROWS):
        y = H0 + H * i
        ax.text(0.08, y + H / 2, lab, ha="left", va="center", fontsize=9.5, fontweight="bold", color="#333")
        for j, (txt, k) in enumerate(cells):
            x = W0 + W * j
            ax.add_patch(FancyBboxPatch((x + 0.07, y + 0.06), W - 0.14, H - 0.12, boxstyle="round,pad=0.0,rounding_size=0.06", fc=FILL[k], ec=EDGE[k], lw=0.8))
            ax.text(x + W / 2, y + H / 2, txt, ha="center", va="center", fontsize=8.6, color="#222", linespacing=1.15)
    out = os.path.join(ROOT, "figures", "related_work.png"); save_figure(fig, out, dpi=220); print("wrote", os.path.relpath(out, ROOT))

if __name__ == "__main__":
    main()
