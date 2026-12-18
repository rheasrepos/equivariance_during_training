"""Un-grokking (findings 142, 144, 166, 174): start from a grokked network and block its few-frequency output for a while.

Runs start from runs/zp113_tf_s0 at step 30,000 (fresh optimizer), apply the output Fourier penalty (nu) for the first
10k steps, then train normally. Control: the same penalty in a random basis. For comparison, the same penalty applied
from the start of training (runs zp113_tf_outfourier*_s0, finding 125). Reads only metrics.npz (no torch).
  (a) held-out accuracy   (b) share of the output's power in its 5 strongest frequencies (5/56 = 0.09 is a flat spectrum)

Usage:  python src/ungrok_figure.py        Writes figures/ungrok.png
"""
import glob, json, os, sys
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import save_figure

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
COLS = ["#ff8c42", "#ff6b6b", "#f39c12", "#9b59b6"]


def load(r):
    d = os.path.join(ROOT, "runs", r)
    if not os.path.exists(os.path.join(d, "metrics.npz")): return None, None
    return np.load(os.path.join(d, "metrics.npz")), json.load(open(os.path.join(d, "config.json")))


def main():
    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False})
    fig, axes = plt.subplots(2, 2, figsize=(14, 9.0)); used = []
    runs = sorted(os.path.basename(p) for p in glob.glob(os.path.join(ROOT, "runs", "zp113_tf_ungrok*")) if os.path.isdir(p))
    rows = {}
    for r in runs:
        m, c = load(r)
        if m is not None: rows.setdefault(int(c.get("output_fourier_until") or 0), []).append((r, m, c))
    for ax, until in zip(axes, sorted(rows)[:2]):
        group = sorted(rows[until], key=lambda x: ("rand" in x[0], "opt" in x[0], x[0])); xmax = max(int(m["step"][-1]) for _, m, _ in group)
        # Dec 3 median rule, adapted: these runs start grokked, so the step at 50% does not apply. Representative of the
        # plain Fourier runs = the one with the median lowest held-out accuracy while the penalty is on; others faint.
        low = sorted((float(m["test_acc"][m["step"] < until].min()), r) for r, m, c in group
                     if "rand" not in r and c.get("init_opt_from") is None)
        rep = low[(len(low) - 1) // 2][1] if low else None
        for j, (r, m, c) in enumerate(group):
            used.append(r); pen = m["step"] < until; lo = float(m["test_acc"][pen].min())
            opt = c.get("init_opt_from") is not None
            col = "#3498db" if "rand" in r else ("#333333" if opt else COLS[j % len(COLS)])
            lab = (f"{'CONTROL, random basis' if 'rand' in r else 'Fourier basis'}, nu = {c['output_fourier_penalty']:g}, seed {c['seed']}"
                   f"{', SAME optimizer kept' if opt else ''}  (lowest held-out acc while on: {lo:.1%})")
            for a, key in ((ax[0], "test_acc"), (ax[1], "output_topk_share")):
                faint = not (opt or "rand" in r or r == rep)
                a.plot(m["step"], m[key], c=col, lw=0.9 if faint else 2.2, alpha=0.4 if faint else 1.0,
                       label=lab if a is ax[0] else None, ls="--" if "rand" in r else "-")
        if until == min(rows):
            for r in ("zp113_tf_outfourier1_s0", "zp113_tf_outfourier10_s0"):        # same penalty from the start of training
                m, c = load(r)
                if m is None: continue
                used.append(r); k = m["step"] <= xmax
                lab = f"same penalty from the START of training, nu = {c['output_fourier_penalty']:g}"
                for a, key in ((ax[0], "test_acc"), (ax[1], "output_topk_share")):
                    a.plot(m["step"][k], m[key][k], c="0.6", lw=1.2, ls=":" if "10" in r else "-.", label=lab if a is ax[0] else None)
        for a in ax:
            a.axvspan(0, until, color="#ff8c42", alpha=0.06); a.axvline(until, c="0.5", lw=0.8); a.set_xlim(0, xmax); a.grid(alpha=0.3)
            a.set_xlabel(f"training step after restarting from the grokked network (shaded: penalty on, first {until // 1000}k steps)")
        ax[0].set_ylim(0, 1.03); ax[0].set_ylabel("held-out accuracy (share of pairs correct)")
        ax[0].set_title(f"({'ac'[sorted(rows).index(until)]}) Held-out accuracy vs training step, penalty for {until // 1000}k steps", loc="left", fontweight="bold", pad=18)
        ax[0].text(0, 1.02, "does the grokked network lose the held-out pairs when few-frequency output is blocked?", transform=ax[0].transAxes, fontsize=8, color="0.35")
        ax[0].legend(fontsize=7.2, loc="lower right")
        ax[1].axhline(5 / 56, c="0.5", lw=0.8, ls=":"); ax[1].text(xmax * 0.99, 5 / 56 + 0.02, "flat spectrum (5/56)", ha="right", fontsize=8, color="0.4")
        ax[1].set_ylim(0, 1.03); ax[1].set_ylabel("share of output power\nin the 5 strongest frequencies")
        ax[1].set_title(f"({'bd'[sorted(rows).index(until)]}) Output frequency concentration vs training step", loc="left", fontweight="bold", pad=18)
        ax[1].text(0, 1.02, "what the penalty pushes down", transform=ax[1].transAxes, fontsize=8, color="0.35")
    fig.suptitle("Blocking few-frequency output after grokking does not un-grok the network: it keeps most held-out pairs with a flat output "
                 "spectrum and recovers once the penalty stops.\nThe same penalty from the start blocks learning. Addition mod 113, 1-layer "
                 "transformer; 1-3 seeds per setting; fresh optimizer unless marked (black line: optimizer state kept).\n"
                 "Bold = median Fourier seed (by lowest held-out accuracy while penalized), faint = other seeds.",
                 x=0.01, ha="left", fontsize=10)
    fig.tight_layout(rect=(0, 0, 1, 0.92))
    out = os.path.join(ROOT, "figures", "ungrok.png"); save_figure(fig, out, runs=used, dpi=160)
    print("wrote", os.path.relpath(out, ROOT))


if __name__ == "__main__":
    main()
