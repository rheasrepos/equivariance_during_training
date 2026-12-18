"""EXPLORATORY (Nov 20): the Welch Labs neuron-pair scatter grid, for our network, as an animation over training.

7 MLP neurons, chosen at the END of training: for the 3 key frequencies with the most tuned neurons, the two tuned
neurons that are closest to 90 degrees apart (smallest correlation: a "cosine" and a "sine"), plus one neuron of a
4th key frequency. Each neuron's 1-D wave = its activation averaged over b, as a function of the first number a
(centered). Every frame (one checkpoint):
  left       the 7 waves, colored by a (purple = 0 ... yellow = 112)
  grid       neuron i's wave against neuron j's, over all 113 values of a:
               same frequency, 90 degrees apart -> a CIRCLE;  same wave -> a diagonal LINE;  different frequencies -> noise
  3-D coil   the first pair plotted as (a, wave 1, wave 2): a helix ("coil"). Looking down its axis gives the circle in
             the grid; looking from the side gives the two waves. Adding to a = moving along the coil = rotating.
  bottom     training and test accuracy with a marker at the current step
Usage:  python explore/neuron_scatter_gif.py [run_name] [--frames 40]        default zp113_tf_s0
        python explore/neuron_scatter_gif.py zp113_tf_s0 --stops     (Dec 16, Rhea) slower through grokking: every checkpoint
            from 6k steps before t50 to 3k after, and a 2.5 s pause with a caption at each marked moment (training pairs
            memorized; defect starts falling = 10% onset; defect halfway = 50% onset; held-out accuracy passes 50%;
            held-out accuracy reaches 99%; end). Writes figures/neuron_scatter_<run>_stops.gif.
Writes figures/neuron_scatter_<run>.gif and figures/neuron_scatter_<run>_end.png (last frame)
"""
import os, sys
import numpy as np
import torch
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))
from representations import load_run, model_at, all_inputs
from train import neuron_tuning
from common import save_figure, register_file, onset, grok_step

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")


@torch.no_grad()
def waves(model, x, n, idx):
    _, h = model(x, return_hidden=True)
    A = h["neurons"].numpy().astype(np.float64)[:, idx].reshape(n, n, len(idx)).mean(1)     # average over b -> (a, neuron)
    return A - A.mean(0, keepdims=True)


def choose(run, x, n):
    model = model_at(run, run["steps"][-1])
    best, share = neuron_tuning(model, x, n); best, share = best.numpy(), share.numpy()
    keys = [int(k) for k in np.load(os.path.join(run["dir"], "defect.npz"))["key_freqs"]]
    W = waves(model, x, n, np.arange(len(best)))
    tuned = {k: [i for i in np.where((best == k) & (share >= 0.5))[0]] for k in keys}
    order = sorted(keys, key=lambda k: -len(tuned[k]))
    pick, labels = [], []
    for k in order[:3]:
        c = tuned[k]
        if len(c) < 2: continue
        C = np.corrcoef(W[:, c].T); np.fill_diagonal(C, 1)
        i, j = np.unravel_index(np.argmin(np.abs(C)), C.shape)
        pick += [c[i], c[j]]; labels += [f"k={k}", f"k={k}"]
    for k in order[3:]:
        if tuned[k] and len(pick) < 7: pick.append(tuned[k][0]); labels.append(f"k={k}")
    return pick[:7], labels[:7], keys


def main():
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    name = args[0] if args else "zp113_tf_s0"
    nf = int(sys.argv[sys.argv.index("--frames") + 1]) if "--frames" in sys.argv else 40
    run = load_run(name); n = run["G"].n; x = all_inputs(n); M = run["metrics"]
    pick, labels, keys = choose(run, x, n)
    if len(pick) < 2: sys.exit("not enough tuned neurons to draw pairs")
    steps = run["steps"]; frames = sorted({steps[int(i)] for i in np.linspace(0, len(steps) - 1, nf)})
    stops = {}; t50 = np.nan
    if "--stops" in sys.argv:
        S = np.array(steps); near = lambda v: int(S[np.argmin(abs(S - v))])
        D = np.load(os.path.join(run["dir"], "defect.npz")); t50 = grok_step(M)
        cand = [("training pairs memorized", M["step"][np.argmax(M["train_acc"] >= 0.99)] if (M["train_acc"] >= 0.99).any() else np.nan),
                ("defect starts falling (10% of its drop)", onset(D["step"], D["defect_eq_test"], .1, M)),
                ("defect halfway down (50% of its drop)", onset(D["step"], D["defect_eq_test"], .5, M)),
                ("held-out accuracy passes 50%", t50),
                ("held-out accuracy reaches 99%", grok_step(M, 0.99)),
                ("end of training", S[-1])]
        for lab, v in cand:
            if np.isfinite(v): stops.setdefault(near(v), []).append(f"{lab}: step {int(v):,}")
        if np.isfinite(t50): frames = sorted(set(frames) | {int(x) for x in S[(S >= t50 - 6000) & (S <= t50 + 3000)]})
        frames = sorted(set(frames) | set(stops))
    print(f"neurons {pick} ({labels}); {len(frames)} frames")
    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    from matplotlib.animation import FuncAnimation, PillowWriter
    k = len(pick); col = plt.cm.viridis(np.linspace(0, 1, n)); a = np.arange(n)
    fig = plt.figure(figsize=(17, 9.5), facecolor="black")
    gs = fig.add_gridspec(k + 1, k + 4, width_ratios=[2.2, 0.3] + [1] * k + [0.2, 3.2][:2], height_ratios=[1] * k + [1.3])
    wave_ax = [fig.add_subplot(gs[r, 0]) for r in range(k)]
    grid_ax = [[fig.add_subplot(gs[r, 2 + c]) for c in range(k)] for r in range(k)]
    coil_ax = fig.add_subplot(gs[1:k - 1, k + 3], projection="3d")
    acc_ax = fig.add_subplot(gs[k, :])
    ms = M["step"]
    cap = fig.text(0.5, 0.985, "", ha="center", va="top", color="#ffd54f", fontsize=15, fontweight="bold")

    def style(ax):
        ax.set_facecolor("black"); ax.set_xticks([]); ax.set_yticks([])
        for sp in ax.spines.values(): sp.set_color("0.4")

    def draw(s):
        W = waves(model_at(run, s), x, n, np.array(pick)); W = W / (np.abs(W).max(0, keepdims=True) + 1e-12)
        for r in range(k):
            ax = wave_ax[r]; ax.clear(); style(ax); ax.axhline(0, c="0.4", lw=0.6)
            ax.scatter(a, W[:, r], c=col, s=4); ax.set_ylim(-1.1, 1.1)
            ax.text(-0.02, 0.5, labels[r], transform=ax.transAxes, ha="right", va="center", color="0.85", fontsize=8)
            for c in range(k):
                g = grid_ax[r][c]; g.clear(); style(g)
                g.scatter(W[:, c], W[:, r], c=col, s=2.5); g.set_xlim(-1.1, 1.1); g.set_ylim(-1.1, 1.1)
        coil_ax.clear(); coil_ax.set_facecolor("black")
        coil_ax.scatter(a, W[:, 0], W[:, 1], c=col, s=6); coil_ax.plot(a, W[:, 0], W[:, 1], c="0.5", lw=0.5)
        coil_ax.set_xlabel("a", color="0.8"); coil_ax.set_ylabel(f"neuron {pick[0]}", color="0.8"); coil_ax.set_zlabel(f"neuron {pick[1]}", color="0.8")
        coil_ax.set_title(f"3-D coil: (a, {labels[0]} wave 1, wave 2)", color="0.85", fontsize=9)
        coil_ax.tick_params(colors="0.6", labelsize=6); coil_ax.view_init(elev=18, azim=-60)
        acc_ax.clear(); acc_ax.set_facecolor("black")
        acc_ax.plot(ms, M["train_acc"], c="#4fc3f7", lw=1.5, label="training"); acc_ax.plot(ms, M["test_acc"], c="#ffd54f", lw=1.5, label="held-out")
        acc_ax.axvline(s, c="white", lw=1); acc_ax.set_xscale("symlog", linthresh=1000); acc_ax.set_xlim(0, float(ms[-1])); acc_ax.set_ylim(-0.02, 1.05)
        acc_ax.tick_params(colors="0.7"); acc_ax.set_ylabel("accuracy", color="0.8"); acc_ax.legend(loc="lower right", fontsize=8)
        early = np.isfinite(t50) and s < t50 - 6000   # Dec 17 (Rhea): speed up the frames long before grokking
        cap.set_text("   |   ".join(stops.get(s, [])) or ("fast-forward: long before grokking" if early else ""))
        acc_ax.set_title(f"{name}   step {s:,}   (neurons {', '.join(map(str, pick))}; key frequencies {keys})", color="0.9", fontsize=9, loc="left")
        return []

    draw(frames[-1]); fig.subplots_adjust(left=0.05, right=0.98, top=0.95, bottom=0.06, wspace=0.08, hspace=0.12)
    end = os.path.join(ROOT, "figures", f"neuron_scatter_{name}_end.png"); save_figure(fig, end, runs=[name], dpi=110)
    if "--stops" in sys.argv:
        import io
        from PIL import Image
        imgs, durs = [], []
        for s in frames:
            draw(s); buf = io.BytesIO(); fig.savefig(buf, format="png", dpi=70, facecolor="black"); buf.seek(0)
            imgs.append(Image.open(buf).convert("P", palette=Image.ADAPTIVE)); durs.append(2500 if s in stops else (70 if np.isfinite(t50) and s < t50 - 6000 else 200))
        out = os.path.join(ROOT, "figures", f"neuron_scatter_{name}_stops.gif")
        imgs[0].save(out, save_all=True, append_images=imgs[1:], duration=durs, loop=0); register_file(out, runs=[name])
        print(f"{len(frames)} frames, pauses at {sorted(stops)}")
    else:
        anim = FuncAnimation(fig, lambda i: draw(frames[i]), frames=len(frames), blit=False)
        out = os.path.join(ROOT, "figures", f"neuron_scatter_{name}.gif"); anim.save(out, writer=PillowWriter(fps=4), dpi=70); register_file(out, runs=[name])
    print("wrote", os.path.relpath(end, ROOT), "and", os.path.relpath(out, ROOT), "(the GIF has no source footer; its source is this script)")


if __name__ == "__main__":
    main()
