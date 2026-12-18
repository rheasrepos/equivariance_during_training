"""Transition windows (Dec 9, observations check 51; form borrowed from the SDL project's checkin Fig5, no SDL data).
For each run and measure: bar from the start (10%) to the finish (90%) of the measure's change, tick at halfway (50%).
progress = (value - start) / (end - start); start = value at the first checkpoint >= 200 steps; end = median over the
last 10% of checkpoints; threshold step = first checkpoint with progress >= level (no smoothing). Time = step / t50.
Runs zp113_tf_s0-4 (30% data) and zp113_mlp_s0-4 (40% data), weight decay 1.0. Median-t50 seed drawn thick.
DESCRIPTIVE, not blind: the ordering was already seen in headline_tf_vs_mlp.png.
Numpy only. Usage: python src/transition_windows.py   -> figures/transition_windows.png"""
import os, sys
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import save_figure, grok_step, median_seed, TF_SEEDS

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
# seed 3: the 40k retrain (check 49); the 30k run ends 1.6k steps after t50, so its "end" is not a plateau
FAM = {"transformer": TF_SEEDS, "MLP": [f"zp113_mlp_s{i}" for i in range(5)]}
XMAX = 3.0
HAVE_S3 = os.path.exists(os.path.join(ROOT, "runs", "zp113_tf_s3_40k", "cleanup_timing.npz"))
MEASURES = [  # (label, color, function(run files) -> (steps, values))
    ("held-out accuracy", "#4caf3f", lambda F: (F["m"]["step"], F["m"]["test_acc"])),
    ("equivariance defect", "#3498db", lambda F: (F["D"]["step"], F["D"]["defect_eq_test"])),
    ("certified share", "#f39c12", lambda F: (F["D"]["step"], F["D"]["certified_test"])),
    ("memorizing neurons", "#9b59b6", lambda F: (F["C"]["step"], F["C"]["mem_neurons"])),
    ("frequencies in use", "#4ecdc4", lambda F: (F["C"]["step"], F["C"]["active_freqs"])),
]


def files(r):
    d = os.path.join(ROOT, "runs", r)
    return {k: dict(np.load(os.path.join(d, f))) for k, f in (("m", "metrics.npz"), ("D", "defect.npz"), ("C", "cleanup_timing.npz"))
            if os.path.exists(os.path.join(d, f))}


def window(s, y):
    s, y = np.asarray(s, float), np.asarray(y, float); k = s >= 200; s, y = s[k], y[k]
    a = y[0]; b = np.median(y[int(len(y) * 0.9):]); prog = (y - a) / (b - a) if b != a else np.zeros_like(y)
    out = []
    for lev in (0.1, 0.5, 0.9):
        i = np.flatnonzero(prog >= lev); out.append(s[i[0]] if len(i) else np.nan)
    return out


def main(compact=False):
    # Dec 18 (Rhea): compact=True writes the PDF version (no title block, larger fonts); the full one stays on the web
    S = 1.45 if compact else 1.0
    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    plt.rcParams.update({"font.size": 9 * S, "axes.spines.top": False, "axes.spines.right": False})
    fig, ax = plt.subplots(1, 2, figsize=(13.5, 5.2 if compact else 6.2), sharey=True); used = []; table = []
    for c, (arch, runs) in enumerate(FAM.items()):
        a = ax[c]; rep = median_seed(runs); y0 = 0
        for mi, (lab, col, fn) in enumerate(MEASURES):
            starts, halves, ends = [], [], []
            for j, r in enumerate(runs):
                F = files(r); t50 = grok_step(F["m"]); used.append(r)
                try: st, hf, fi = [v / t50 for v in window(*fn(F))]
                except KeyError: print(f"  {r}: no cleanup_timing.npz, skipping {lab} (4 seeds in that row)"); continue
                y = y0 - j * 0.16; thick = 3.2 if r == rep else 1.6
                if np.isnan(st): continue
                end = fi if np.isfinite(fi) else XMAX
                a.plot([st, min(end, XMAX)], [y, y], color=col, lw=thick, solid_capstyle="butt", alpha=1 if r == rep else 0.7)
                if not np.isfinite(fi) or fi > XMAX: a.annotate("", (XMAX + 0.04, y), (XMAX - 0.02, y), arrowprops=dict(arrowstyle="-|>", color=col, lw=1))
                if np.isfinite(hf) and hf <= XMAX: a.plot([hf, hf], [y - 0.06, y + 0.06], color="#111", lw=1.4)
                starts.append(st); halves.append(hf); ends.append(fi)
                table.append((arch, lab, r, st, hf, fi))
            med = lambda v: f"{np.nanmedian(v):.2f}" if np.isfinite(v).any() else "never"
            a.text(1.02, y0 - 0.32, f"{med(np.array(starts))} / {med(np.array(halves))} / {med(np.array(ends))}", fontsize=8 * S, va="center", color="#333", transform=a.get_yaxis_transform())
            if c == 0: a.text(-0.03, y0 - 0.32, lab, ha="right", va="center", fontsize=9 * S, color=col, fontweight="bold", transform=a.get_yaxis_transform())
            y0 -= 1.15
        a.axvline(1.0, color="#333", ls="--", lw=1); a.set_xlim(0, XMAX + 0.1); a.set_yticks([])
        a.text(1.02, 0.35, "median start / half / finish", fontsize=8 * S, color="0.45", transform=a.get_yaxis_transform())
        a.set_title(arch if compact else f"{arch}: when each measure changes vs training time", loc="left", fontweight="bold", fontsize=11 * S, pad=10 if not compact else 22)
        a.set_xlabel("step / t50 (dashed line = 1)" if compact else "training step / t50 (that run's 50% held-out step; dashed line = 1)")
    if not compact: fig.suptitle("Transition windows: in the transformer the defect moves before held-out accuracy; in the MLP it finishes after\n"
                 "Addition mod 113, weight decay 1.0, 5 seeds per architecture (transformer 30% data, MLP 40% data).\n"
                 f"Bar = 10% to 90% of each measure's change, tick = 50%; one bar per seed, thick = median-t50 seed; arrow = not finished by {XMAX:g} x t50.\n"
                 "Transformer seed 3 is the 40k-step retrain: the 30k run ends 1.6k steps after its t50, too soon to define an end value."
                 + ("" if HAVE_S3 else "\nThat run has no neuron data, so the transformer's memorizing-neuron and frequency rows show 4 seeds (s0, s1, s2, s4)."),
                 x=0.01, ha="left", fontsize=11, y=1.11)
    fig.tight_layout(w_pad=12 if not compact else 9, rect=(0, 0, 1, 0.93 if not compact else 1))
    out = os.path.join(ROOT, "figures", "transition_windows_compact.png" if compact else "transition_windows.png"); save_figure(fig, out, runs=used)
    if compact: print("wrote", os.path.relpath(out, ROOT)); return
    with open(os.path.join(ROOT, "notes", "transition-windows.md"), "w") as f:
        f.write("# Transition windows (check 51), step / t50; nan = never reached\n\n| arch | measure | run | start 10% | half 50% | finish 90% |\n|---|---|---|---|---|---|\n")
        for t in table: f.write(f"| {t[0]} | {t[1]} | {t[2]} | {t[3]:.2f} | {t[4]:.2f} | {t[5]:.2f} |\n")
    print("wrote", os.path.relpath(out, ROOT), "and notes/transition-windows.md")


if __name__ == "__main__":
    main(); main(compact=True)
