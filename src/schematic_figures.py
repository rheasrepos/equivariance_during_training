"""Report schematics (Dec 17): illustrative figures with MADE-UP values, not from any run.

    python src/schematic_figures.py            # writes the three matplotlib schematics into figures/
    python src/schematic_figures.py --defect   # also renders figures/defect_schematic.png from tools/defect_schematic.html
                                               # (needs playwright + chromium)

figures/rotation_schematic.png      Introduction: the rotation explanation (k = 1, a = 20, b = 30).
figures/defect_schematic.png        Introduction: line up, average, compare against the margin M (hand-drawn SVG).
figures/defect_ratio_schematic.png  Measuring the rule: what D means (follows the pattern vs lookup).
figures/time_markers_schematic.png  Measuring the rule: memorization level, 10%/50% onsets, t50, after-grokking window.

Colors follow the project palette: defect / held-out pairs #3498db, held-out accuracy #4caf3f, shared pattern grey;
the rotation figure uses raddotcom colors no measure uses (coral, yellow, #333333); M and "certified" in the
defect schematic use the certified-share color #f39c12.
"""
import os, sys
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Arc

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
FIG = os.path.join(ROOT, "figures")
DEFECT, ACC = "#3498db", "#4caf3f"


def rotation(path):
    p, k, a, b = 113, 1, 20, 30
    ang = lambda n: 2 * np.pi * k * n / p
    CA, CB, CS, C0 = "#ff6b6b", "#feca57", "#333333", "#999999"   # raddotcom coral, yellow, secondary; grey for 0
    CB_TEXT = "#b8860b"   # darker yellow for b's text labels only, so they read on white
    fig, axs = plt.subplots(1, 2, figsize=(9, 4.2), dpi=200)
    t = np.linspace(0, 2 * np.pi, 400)
    ax = axs[0]; ax.plot(np.cos(t), np.sin(t), color="#cccccc", lw=1)
    for n, c, l, w in [(0, C0, "0", 1.5), (a, CA, "a", 2), (b, CB, "b", 2), (a + b, CS, "a+b", 2.6)]:
        th = ang(n); ax.plot([0, np.cos(th)], [0, np.sin(th)], color=c, lw=w); ax.plot(np.cos(th), np.sin(th), "o", color=c, ms=6)
        ax.text(1.17 * np.cos(th), 1.17 * np.sin(th), l, ha="center", va="center", fontsize=12, color=CB_TEXT if c == CB else c)
    ax.set_title("Each number is an angle on a circle", fontsize=11)
    ax.text(0, -1.35, r"angle of $n$ = $2\pi k n/113$, stored as $(\cos,\sin)$", ha="center", fontsize=9, color="#666666")
    ax = axs[1]; ax.plot(np.cos(t), np.sin(t), color="#cccccc", lw=1)
    th_a, th_ab = ang(a), ang(a + b)
    ax.plot([0, 1], [0, 0], color=C0, lw=1.5)
    ax.add_patch(Arc((0, 0), 0.8, 0.8, theta1=0, theta2=np.degrees(th_a), color=CA, lw=3))
    ax.add_patch(Arc((0, 0), 1.2, 1.2, theta1=np.degrees(th_a), theta2=np.degrees(th_ab), color=CB, lw=3))
    ax.plot([0, np.cos(th_ab)], [0, np.sin(th_ab)], color=CS, lw=2.6); ax.plot(np.cos(th_ab), np.sin(th_ab), "o", color=CS, ms=6)
    ax.text(0.55 * np.cos(th_a / 2), 0.55 * np.sin(th_a / 2) - 0.02, "turn by a", color=CA, fontsize=10)
    m = (th_a + th_ab) / 2; ax.text(0.75 * np.cos(m) + 0.05, 0.75 * np.sin(m) + 0.05, "then by b", color=CB_TEXT, fontsize=10)
    ax.text(1.17 * np.cos(th_ab), 1.17 * np.sin(th_ab), "a+b", color=CS, fontsize=12, ha="center")
    ax.set_title(r"Adding = composing rotations: $R(a)R(b)=R(a+b)$", fontsize=11)
    ax.text(0, -1.35, "a full turn returns to 0, so the sum wraps around mod 113", ha="center", fontsize=9, color="#666666")
    for ax in axs: ax.set_aspect("equal"); ax.axis("off"); ax.set_xlim(-1.4, 1.4); ax.set_ylim(-1.4, 1.4)
    plt.tight_layout(); plt.savefig(path, facecolor="white"); plt.close(fig)


def defect_ratio(path):
    """Left: held-out pairs = shared pattern + small noise. Right: lookup, every pair its own random pattern; the shared
    pattern is the mean over 400 'training' pairs (nearly flat). D computed exactly as in src/defect.py (ratio of means)."""
    rng = np.random.default_rng(3)
    s = np.arange(-4, 5)
    pat = np.array([.2, .6, .3, .9, 3.0, .9, .3, .6, .2]); pat = pat - pat.mean()
    D = lambda P, F: np.mean(np.sum((P - F) ** 2, 1)) / np.mean(np.sum(P ** 2, 1))
    P = pat + 0.18 * rng.normal(size=(6, 9)); P -= P.mean(1, keepdims=True)
    T = rng.normal(size=(400, 9)) * 1.2; T -= T.mean(1, keepdims=True); F2 = T.mean(0)
    Q = rng.normal(size=(6, 9)) * 1.2; Q -= Q.mean(1, keepdims=True)
    Dl, Dr = D(P, pat), np.mean(np.sum((T[:200] - F2) ** 2, 1)) / np.mean(np.sum(T[:200] ** 2, 1))
    fig, axs = plt.subplots(1, 2, figsize=(9, 3.6), dpi=200, sharey=True)
    for ax, PP, FF, title, lab in [(axs[0], P, pat, "Pairs follow one shared pattern", f"small leftover: D ≈ {Dl:.2f}"),
                                   (axs[1], Q, F2, "Each pair has its own pattern (lookup)", f"leftover as big as the scores: D ≈ {Dr:.2f}")]:
        ax.bar(s, FF, color="#999999", alpha=.45, width=.8, label="shared pattern (training mean)")
        for i, r in enumerate(PP): ax.plot(s, r, "-o", color=DEFECT, alpha=.55, lw=1.2, ms=3, label="held-out pairs" if i == 0 else None)
        ax.axhline(0, color="#666666", lw=.6); ax.set_xticks(s); ax.set_xticklabels(["−4", "", "", "", "slot 0", "", "", "", "+4"])
        ax.set_title(title, fontsize=11, loc="left")
        ax.text(0.5, -0.25, lab, transform=ax.transAxes, ha="center", fontsize=10, color=DEFECT)
        for sp in ["top", "right"]: ax.spines[sp].set_visible(False)
    axs[0].legend(frameon=False, fontsize=8, loc="upper left"); axs[0].set_ylabel("centered score")
    fig.text(0.5, 0.015, r"$D$ = (leftover after subtracting the shared pattern) / (total size of the scores), averaged over held-out pairs; like $1-R^2$",
             ha="center", fontsize=9.5, color="#666666")
    plt.tight_layout(rect=(0, 0.07, 1, 1)); plt.savefig(path, facecolor="white"); plt.close(fig)


def time_markers(path):
    x = np.linspace(0, 30, 600)
    acc = 0.27 + 0.73 / (1 + np.exp(-(x - 20) / 0.9))
    d = 1.0 - 0.76 / (1 + np.exp(-(x - 17.5) / 1.6))
    fig, ax = plt.subplots(figsize=(8, 3.8), dpi=200)
    ax.axvspan(0.5, 3, color="#999999", alpha=0.15, lw=0)
    ax.text(1.75, 1.06, "memorization\nlevel window\n(steps 0.5–3k)", ha="center", va="bottom", fontsize=8, color="#666666")
    ax.plot(x, d, color=DEFECT, lw=2.2, label="defect"); ax.plot(x, acc, color=ACC, lw=2.2, label="held-out accuracy")
    hi, lo = 1.0, 0.24
    ax.axhline(hi, color=DEFECT, ls=":", lw=1); ax.axhline(lo, color=DEFECT, ls=":", lw=1)
    ax.text(30.3, hi, "memorization\nlevel", va="center", fontsize=8, color=DEFECT); ax.text(30.3, lo, "level after\ngrokking", va="center", fontsize=8, color=DEFECT)
    for f, lab in [(0.1, "10% onset"), (0.5, "50% onset")]:
        lvl = hi - f * (hi - lo); xi = x[np.argmax(d <= lvl)]
        ax.plot([xi], [lvl], "o", color=DEFECT, ms=6); ax.axvline(xi, color=DEFECT, lw=1, alpha=.6)
        ax.text(xi - 0.3, 0.03 if f == 0.1 else 0.13, lab, ha="right", fontsize=9, color=DEFECT)
    t50 = x[np.argmax(acc >= 0.5)]
    ax.axvline(t50, color=ACC, lw=1.4); ax.plot([t50], [0.5], "o", color=ACC, ms=6)
    ax.text(t50 + 0.3, 0.03, r"$t_{50}$: held-out accuracy passes 50%", fontsize=9, color=ACC)
    ax.axvspan(22.5, 30, color=ACC, alpha=0.08, lw=0)
    ax.text(26.2, 0.62, "after grokking\n(held-out ≥ 99%):\nfinal defect and\ncertified share\nare medians here", ha="center", fontsize=8, color=ACC)
    ax.set_xlim(0, 30); ax.set_ylim(0, 1.25); ax.set_xlabel("training step (thousands), illustrative")
    for sp in ["top", "right"]: ax.spines[sp].set_visible(False)
    ax.legend(loc="center left", frameon=False, fontsize=9, bbox_to_anchor=(0.0, 0.55))
    ax.set_title("Time markers (made-up curves)", fontsize=11, loc="left")
    plt.tight_layout(); plt.savefig(path, facecolor="white"); plt.close(fig)


def defect_schematic(path):
    from playwright.sync_api import sync_playwright
    src = os.path.join(ROOT, "tools", "defect_schematic.html")
    with sync_playwright() as pw:
        b = pw.chromium.launch(); pg = b.new_page(device_scale_factor=2, viewport={"width": 1480, "height": 520})
        pg.goto("file://" + os.path.abspath(src)); pg.query_selector("svg").screenshot(path=path); b.close()



def architecture(path):
    """Dec 17 (Rhea): the two architectures side by side, with where each experiment measures or changes something."""
    from matplotlib.patches import FancyBboxPatch
    MEAS, CHG, INK, MUTE = "#3498db", "#e74c3c", "#333333", "#666666"
    fig, ax = plt.subplots(figsize=(11.6, 6.2)); ax.set_xlim(0, 11.6); ax.set_ylim(0, 6.6); ax.axis("off")
    def box(x, y, w, h, text, fc="#f4f4f4"):
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.02,rounding_size=0.08", fc=fc, ec=INK, lw=1))
        ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=9.5, color=INK)
    def arrow(x, y0, y1):
        ax.annotate("", (x, y1), (x, y0), arrowprops=dict(arrowstyle="-|>", color=MUTE, lw=1))
    # rows: y positions of levels (bottom to top)
    ys = {"in": 0.35, "emb": 1.45, "mid": 2.55, "neu": 3.65, "out": 4.75}
    H = 0.62
    # transformer column
    xt, wt = 0.4, 2.6
    ax.text(xt + wt / 2, 5.95, "One-layer transformer", ha="center", fontsize=11, fontweight="bold", color=INK)
    box(xt, ys["in"], wt, H, "inputs  a,  b,  =")
    box(xt, ys["emb"], wt, H, "one shared token embedding\n(width 128)")
    box(xt, ys["mid"], wt, H, "attention (4 heads)")
    box(xt, ys["neu"], wt, H, "MLP: 512 neurons")
    box(xt, ys["out"], wt, H, "113 output scores (logits)\nread at  =")
    # MLP column
    xm, wm = 3.6, 2.6
    ax.text(xm + wm / 2, 5.95, "One-hidden-layer MLP", ha="center", fontsize=11, fontweight="bold", color=INK)
    box(xm, ys["in"], wm, H, "inputs  a,  b")
    box(xm, ys["emb"], wm, H, "separate a and b embeddings\n(width 128 each)")
    ax.text(xm + wm / 2 + 0.12, ys["mid"] + H / 2, "(no attention)", ha="left", va="center", fontsize=9, color=MUTE, style="italic")
    box(xm, ys["neu"], wm, H, "hidden layer: 512 neurons")
    box(xm, ys["out"], wm, H, "113 output scores (logits)")
    for x in (xt + wt / 2, xm + wm / 2):
        for a, b in (("in", "emb"), ("emb", "mid"), ("mid", "neu"), ("neu", "out")):
            if x == xm + wm / 2 and a == "emb": arrow(x, ys[a] + H, ys["neu"]); continue
            if x == xm + wm / 2 and a == "mid": continue
            arrow(x, ys[a] + H, ys[b])
    # what acts at each level
    notes = {
        "out": [("measured", "defect, certificate, Hwang & Park's commutativity violation (Sec. 3, 5.2, App. G)"),
                ("changed", "symmetry reward vs scrambled control; few-frequency output\npenalty vs random-direction control (Sec. 5.3)")],
        "neu": [("measured", "key vs non-key part of each neuron (Sec. 5.4)"),
],  # Dec 18: the neuron Fourier penalty is no longer reported, so it is not drawn
        "emb": [("measured", "key frequencies: the 5 with the most power, picked at the last\ncheckpoint (hindsight); a + 2b test on the MLP's separate tables")],
    }
    xn = 6.55
    for lvl, items in notes.items():
        y = ys[lvl] + H - 0.02
        ax.plot([xm + wm + 0.05, xn - 0.08], [ys[lvl] + H / 2] * 2, color="#cccccc", lw=1, ls=":")
        for kind, txt in items:
            c = MEAS if kind == "measured" else CHG
            ax.text(xn, y, kind, fontsize=8.5, color=c, fontweight="bold", va="top")
            ax.text(xn + 0.95, y, txt, fontsize=8.5, color=INK, va="top")
            y -= 0.34 * (txt.count("\n") + 1) + 0.04
    ax.text(xn, 0.55, "measured", fontsize=8.5, color=MEAS, fontweight="bold")
    ax.text(xn + 0.95, 0.55, "= read off the trained network, nothing changed", fontsize=8.5, color=MUTE)
    ax.text(xn, 0.25, "changed", fontsize=8.5, color=CHG, fontweight="bold")
    ax.text(xn + 0.95, 0.25, "= one extra loss term, in its own separate runs (never combined)", fontsize=8.5, color=MUTE)
    ax.set_title("Where each experiment looks or intervenes, for addition mod p\n(separate experiments shown together; each red change is its own set of runs)", fontsize=12, color=INK, loc="left")
    fig.savefig(path, dpi=200, bbox_inches="tight", facecolor="white"); plt.close(fig)

if __name__ == "__main__":
    rotation(os.path.join(FIG, "rotation_schematic.png"))
    defect_ratio(os.path.join(FIG, "defect_ratio_schematic.png"))
    time_markers(os.path.join(FIG, "time_markers_schematic.png"))
    architecture(os.path.join(FIG, "architecture_schematic.png"))
    if "--defect" in sys.argv:
        defect_schematic(os.path.join(FIG, "defect_schematic.png"))
    print("wrote schematics to figures/")
