"""EXPLORATORY (Nov 20): the path of every neuron through training.

For every MLP neuron (all of them) at ~60 checkpoints: the share of its activity (as a function of the pair (a, b),
over all p^2 pairs) explained by each frequency k - the same waves as src/train.py neuron_tuning: (k,0), (0,k), (k,k).
  still (PNG)
    (a) purity: the share of its BEST frequency at each checkpoint, one line per neuron, colored by the frequency it
        ends tuned to (key frequencies in color, other frequencies grey, never tuned light grey). Snapping vs sharpening.
    (b) loyalty: the share of its FINAL frequency at each checkpoint - when does each neuron start heading there?
    (c) training / test accuracy for reference
  --stops (Dec 17): slows down through grokking (every checkpoint from 6k steps before t50 to 3k after) with a captioned
    2.5 s pause at each marked moment; writes figures/neuron_paths_<run>_stops.gif.
  animation (GIF): every neuron as a dot in "frequency space". Stations around a circle: one per key frequency plus one
    for all other frequencies pooled; a neuron sits at  sum_j share_j * station_j, so a mixed neuron sits near the
    center and a fully tuned neuron at its station's edge. Short trails show where it came from.
Usage:  python explore/neuron_paths.py [run ...]   default: zp113_tf_s0 zp113_mlp_s0 zp113_mlp_frac0.8_wd0_comm1_s0
Writes figures/neuron_paths_<run>.png and figures/neuron_paths_<run>.gif
"""
import os, sys
import numpy as np
import torch
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))
from representations import load_run, model_at, all_inputs
from common import save_figure, register_file, grok_step, onset

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
DEFAULT = ["zp113_tf_s0", "zp113_mlp_s0", "zp113_mlp_frac0.8_wd0_comm1_s0"]


@torch.no_grad()
def freq_shares(model, x, p):
    """(F, neurons): share of each neuron's (centered) activity explained by each frequency 1..F."""
    _, h = model(x, return_hidden=True)
    H = h["neurons"].double(); H = H - H.mean(0, keepdim=True); m = H.shape[1]
    a = torch.arange(p, dtype=torch.float64); F_ = (p - 1) // 2; k = torch.arange(1, F_ + 1, dtype=torch.float64)[:, None]
    cos_b = torch.cos(2 * np.pi * k * a / p) / (p / 2) ** 0.5; sin_b = torch.sin(2 * np.pi * k * a / p) / (p / 2) ** 0.5
    ones = torch.ones(1, p, dtype=torch.float64) / p ** 0.5
    Ca, Sa = torch.cat([ones, cos_b]), torch.cat([0 * ones, sin_b])
    X = H.reshape(p, p, m)
    XR = torch.einsum("ia,abm->ibm", Ca, X); XI = torch.einsum("ia,abm->ibm", Sa, X)
    P = (torch.einsum("jb,ibm->ijm", Ca, XR) ** 2 + torch.einsum("jb,ibm->ijm", Sa, XR) ** 2
         + torch.einsum("jb,ibm->ijm", Ca, XI) ** 2 + torch.einsum("jb,ibm->ijm", Sa, XI) ** 2)
    kk = torch.arange(1, F_ + 1)
    per = P[kk, 0] + P[0, kk] + P[kk, kk]
    total = P.sum((0, 1)) - P[0, 0] + 1e-12
    return (per / total).numpy()


def one(name, nframes=60, slow=False):
    run = load_run(name); p = run["G"].n; x = all_inputs(p); M = run["metrics"]
    keys = [int(k) for k in np.load(os.path.join(run["dir"], "defect.npz"))["key_freqs"]]
    steps = sorted({run["steps"][int(i)] for i in np.geomspace(1, len(run["steps"]), nframes).astype(int) - 1})
    stops = {}; t50 = np.nan
    if slow:   # Dec 17 (Rhea): slow down through grokking, with a captioned pause at each marked moment (as in neuron_scatter_gif.py --stops)
        Sa = np.array(run["steps"]); near = lambda v: int(Sa[np.argmin(abs(Sa - v))])
        D = np.load(os.path.join(run["dir"], "defect.npz")); t50 = grok_step(M)
        cand = [("training pairs memorized", M["step"][np.argmax(M["train_acc"] >= 0.99)] if (M["train_acc"] >= 0.99).any() else np.nan),
                ("defect starts falling (10% of its drop)", onset(D["step"], D["defect_eq_test"], .1, M)),
                ("defect halfway down (50% of its drop)", onset(D["step"], D["defect_eq_test"], .5, M)),
                ("held-out accuracy passes 50%", t50), ("held-out accuracy reaches 99%", grok_step(M, 0.99)), ("end of training", Sa[-1])]
        for lab, v in cand:
            if np.isfinite(v): stops.setdefault(near(v), []).append(f"{lab}: step {int(v):,}")
        if np.isfinite(t50): steps = sorted(set(steps) | {int(v) for v in Sa[(Sa >= t50 - 6000) & (Sa <= t50 + 3000)]})
        steps = sorted(set(steps) | set(stops))
    S = np.stack([freq_shares(model_at(run, s), x, p) for s in steps])          # (T, F, neurons)
    print(f"{name}: shares at {len(steps)} checkpoints", flush=True)
    best = S.argmax(1) + 1; purity = S.max(1)                                    # (T, neurons)
    fin = best[-1]; tuned = purity[-1] >= 0.5
    loyal = S[:, fin - 1, np.arange(S.shape[2])]                                 # share of the final frequency over time
    kcol = {k: f"C{i}" for i, k in enumerate(keys)}
    color = [kcol.get(int(f), "0.55") if t else "0.85" for f, t in zip(fin, tuned)]

    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False})
    fig, ax = plt.subplots(1, 3, figsize=(18, 4.8)); xs = np.maximum(steps, 1)
    order = np.argsort([c != "0.85" for c in color])                           # untuned first, so colored lines are on top
    for j in order:
        ax[0].plot(xs, purity[:, j], c=color[j], lw=0.6, alpha=0.6)
        ax[1].plot(xs, loyal[:, j], c=color[j], lw=0.6, alpha=0.6)
    for a, t in ((ax[0], "(a) purity: share of its best frequency"), (ax[1], "(b) loyalty: share of the frequency it ENDS on")):
        a.set_xscale("log"); a.set_ylim(0, 1); a.set_xlabel("training step"); a.set_title(t, loc="left"); a.axhline(0.5, c="k", lw=0.6, ls=":")
    for k, c in kcol.items(): ax[0].plot([], [], c=c, lw=2, label=f"ends tuned to key k = {k} ({int(((fin == k) & tuned).sum())} neurons)")
    ax[0].plot([], [], c="0.55", lw=2, label=f"ends tuned to another frequency ({int((tuned & ~np.isin(fin, keys)).sum())})")
    ax[0].plot([], [], c="0.85", lw=2, label=f"never tuned (< 0.5 at the end) ({int((~tuned).sum())})"); ax[0].legend(fontsize=7)
    ax[2].plot(np.maximum(M["step"], 1), M["train_acc"], c="#2a78d6", label="training"); ax[2].plot(np.maximum(M["step"], 1), M["test_acc"], c="#eb6834", label="held-out")
    ax[2].set_xscale("log"); ax[2].set_title("(c) accuracy", loc="left"); ax[2].legend(fontsize=8); ax[2].set_xlabel("training step")
    fig.suptitle(f"The path of every MLP neuron ({S.shape[2]}) through training, {name}. Dotted line = the 'tuned' cut (0.5).",
                 x=0.01, ha="left", fontsize=10.5)
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    save_figure(fig, os.path.join(ROOT, "figures", f"neuron_paths_{name}.png"), runs=[name], dpi=150); plt.close(fig)

    # animation in frequency space
    from matplotlib.animation import FuncAnimation, PillowWriter
    st = len(keys) + 1; ang = 2 * np.pi * np.arange(st) / st; U = np.stack([np.cos(ang), np.sin(ang)], 1)
    W = np.zeros((S.shape[1], st)); W[:, -1] = 1
    for i, k in enumerate(keys): W[k - 1] = 0; W[k - 1, i] = 1
    pos = np.einsum("tfn,fs,sd->tnd", S, W, U)                                    # (T, neurons, 2)
    fig, ax = plt.subplots(figsize=(7, 7.6)); fig.patch.set_facecolor("black")
    cap = fig.text(0.5, 0.02, "", color="#f39c12", ha="center", fontsize=10)

    def draw(t):
        ax.clear(); ax.set_facecolor("black"); ax.set_xlim(-1.25, 1.25); ax.set_ylim(-1.25, 1.25); ax.set_aspect("equal"); ax.axis("off")
        for i in range(st):
            lab = f"k = {keys[i]}" if i < len(keys) else "all other\nfrequencies"
            ax.text(*(U[i] * 1.12), lab, color=kcol.get(keys[i], "0.8") if i < len(keys) else "0.8", ha="center", va="center", fontsize=9)
        ax.add_patch(plt.Circle((0, 0), 1, fill=False, color="0.3", lw=0.8)); ax.add_patch(plt.Circle((0, 0), 0.5, fill=False, color="0.25", lw=0.6, ls=":"))
        for j in order:
            tr = pos[max(0, t - 4): t + 1, j]
            ax.plot(tr[:, 0], tr[:, 1], c=color[j], lw=0.5, alpha=0.5)
        ax.scatter(pos[t, order, 0], pos[t, order, 1], c=[color[j] for j in order], s=6)
        i = np.searchsorted(M["step"], steps[t]); i = min(i, len(M["step"]) - 1)
        ax.set_title(f"{name}   step {steps[t]:,}   train {M['train_acc'][i]:.0%}  held-out {M['test_acc'][i]:.0%}", color="0.9", fontsize=10)
        early = np.isfinite(t50) and steps[t] < t50 - 6000   # Dec 17 (Rhea): speed up the frames long before grokking
        cap.set_text("   |   ".join(stops.get(steps[t], [])) or ("fast-forward: long before grokking" if early else ""))
        return []

    if slow:
        import io; from PIL import Image
        imgs, durs = [], []
        for t in range(len(steps)):
            draw(t); buf = io.BytesIO(); fig.savefig(buf, format="png", dpi=80, facecolor="black"); buf.seek(0)
            imgs.append(Image.open(buf).convert("P", palette=Image.ADAPTIVE)); durs.append(2500 if steps[t] in stops else (70 if np.isfinite(t50) and steps[t] < t50 - 6000 else 200))
        out = os.path.join(ROOT, "figures", f"neuron_paths_{name}_stops.gif")
        imgs[0].save(out, save_all=True, append_images=imgs[1:], duration=durs, loop=0); register_file(out, runs=[name]); plt.close(fig)
        print(f"{len(steps)} frames, pauses at {sorted(stops)}")
    else:
        anim = FuncAnimation(fig, draw, frames=len(steps), blit=False)
        out = os.path.join(ROOT, "figures", f"neuron_paths_{name}.gif"); anim.save(out, writer=PillowWriter(fps=5), dpi=80); register_file(out, runs=[name]); plt.close(fig)
    print("wrote", os.path.relpath(out, ROOT), "and the PNG")


if __name__ == "__main__":
    names = [a for a in sys.argv[1:] if not a.startswith("--")] or DEFAULT
    for r in names: one(r, slow="--stops" in sys.argv)
