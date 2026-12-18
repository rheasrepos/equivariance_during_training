"""What do the weights and neurons look like over training, and which parts run the learned algorithm?

Everything is read in the Fourier basis of Z_p (exact: any function of a number 0..p-1 is a sum of these waves, so
the shares below are an exact decomposition, not a fit). For one run, at ~40 checkpoints:

  (a) embedding           power of the number embeddings at each frequency k = 1..(p-1)/2   (rows: frequency)
  (b) neurons             share of ALL neuron variance (over every input pair) at each frequency
  (c) unembedding         power of the readout's rows (one per answer c) at each frequency
  (d) end of training     every neuron, sorted by its main frequency: how much of that neuron's variance its main
                          frequency explains (1 = a pure "clock" neuron). Colored by whether that frequency is one of
                          the run's key frequencies (the ones the rotation explanation uses)
  (e) end of training     the template is an average: how far each individual held-out pair is from it (per-pair defect),
                          and whether outlier pairs move the template (mean vs median vs trimmed template)
  (f) over training       how many neurons are: tuned to a key frequency (doing the algorithm) / tuned to some other
                          single frequency / not tuned to any one frequency (mixed: memorization or noise)

A neuron's variance "at frequency k" = the power of its activation, as a function of the pair (a, b), in all the 2-D
waves that use only frequency k in a and/or b (e.g. cos(w_k a), cos(w_k b), cos(w_k (a+b)), cos(w_k (a-b))).
"Tuned" = one frequency explains at least --tuned (default 0.5) of the neuron's variance.

Usage:  python src/weights_figure.py zp113_tf_s0       (Z_p runs only; transformer or MLP)
Writes figures/weights_<run>.png and notes/weights-<run>.md
"""
import argparse, os, sys
import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import save_figure
from representations import load_run, model_at, all_inputs
from defect import twirl_index

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")


def spectrum_1d(W):
    """W: (p, d), rows indexed by a number. Power per frequency k = 1..(p-1)/2, summed over columns."""
    P = np.abs(np.fft.fft(W - W.mean(0), axis=0)) ** 2; p = W.shape[0]
    return np.array([P[k] + P[p - k] for k in range(1, (p - 1) // 2 + 1)]).sum(1)


def freq_masks(p):
    """mask[k-1] over the (p, p) 2-D FFT grid: components whose nonzero indices are all +-k (and not the constant)."""
    idx = np.arange(p); ok = lambda i, k: (i == 0) | (i == k) | (i == p - k)
    return np.array([(ok(idx[:, None], k) & ok(idx[None, :], k)) & ~((idx[:, None] == 0) & (idx[None, :] == 0))
                     for k in range(1, (p - 1) // 2 + 1)])


def neuron_freq_power(neurons, p, masks):
    """neurons: (p*p, m) activations, row a*p+b. Returns (F, m) power per frequency and (m,) total non-constant power."""
    A = neurons.reshape(p, p, -1); A = A - A.mean((0, 1), keepdims=True)
    P = np.abs(np.fft.fft2(A, axes=(0, 1))) ** 2
    per = np.einsum("fij,ijm->fm", masks.astype(np.float64), P)
    return per, P.sum((0, 1))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("run"); ap.add_argument("--n_ckpts", type=int, default=40); ap.add_argument("--tuned", type=float, default=0.5)
    a = ap.parse_args()
    run = load_run(a.run); p = run["G"].n
    if run["cfg"].get("group", "zp") != "zp": sys.exit("Z_p runs only (the Fourier basis is for cyclic groups)")
    S = run["steps"]; pick = sorted(set(np.unique(np.linspace(0, len(S) - 1, a.n_ckpts).round().astype(int)).tolist()))
    steps = [S[i] for i in pick]; masks = freq_masks(p); x = all_inputs(p); F = (p - 1) // 2
    D = np.load(os.path.join(run["dir"], "defect.npz")) if os.path.exists(os.path.join(run["dir"], "defect.npz")) else None
    key = set(int(k) for k in D["key_freqs"]) if D is not None else set()
    emb, unemb, neur, counts = [], [], [], []
    for s in steps:
        m = model_at(run, s)
        E = (m.embed.weight if hasattr(m, "embed") else m.embed_a.weight).detach().numpy()[:p].astype(np.float64)
        U = m.unembed.weight.detach().numpy().astype(np.float64)              # (p, d): one row per answer
        with torch.no_grad(): _, h = m(x, return_hidden=True)
        per, tot = neuron_freq_power(h["neurons"].numpy().astype(np.float64), p, masks)
        e, u = spectrum_1d(E), spectrum_1d(U)
        emb.append(e / e.sum()); unemb.append(u / u.sum()); neur.append(per.sum(1) / max(tot.sum(), 1e-12))
        alive = tot > 1e-9 * max(tot.max(), 1e-30); share = np.where(alive, per.max(0) / np.maximum(tot, 1e-30), 0)
        best = per.argmax(0) + 1; tuned = alive & (share >= a.tuned)
        counts.append([np.sum(tuned & np.isin(best, list(key))), np.sum(tuned & ~np.isin(best, list(key))), np.sum(alive & ~tuned), np.sum(~alive)])
        print(f"  step {s:6d}: neurons tuned to a key frequency {counts[-1][0]}, other frequency {counts[-1][1]}, mixed {counts[-1][2]}, silent {counts[-1][3]}", flush=True)
    emb, unemb, neur, counts = map(np.array, (emb, unemb, neur, counts))

    # end of training: per-neuron tuning, per-pair deviations, template robustness
    m = model_at(run, S[-1])
    with torch.no_grad(): L, h = m(x, return_hidden=True)
    per, tot = neuron_freq_power(h["neurons"].numpy().astype(np.float64), p, masks)
    alive = tot > 1e-9 * tot.max(); share = np.where(alive, per.max(0) / np.maximum(tot, 1e-30), 0); best = per.argmax(0) + 1
    L = L.numpy().astype(np.float64); L = L - L.mean(1, keepdims=True); Fm = L[np.arange(p * p)[:, None], twirl_index(run["G"].table)]
    tr, te = run["tr"], run["te"]; X = Fm[te]
    templates = {"mean (used everywhere)": Fm[tr].mean(0), "median": np.median(Fm[tr], 0)}
    lo, hi = np.percentile(Fm[tr], [10, 90], 0); T = np.clip(Fm[tr], lo, hi); templates["10%-trimmed mean"] = T.mean(0)
    dfc = {k: float(np.sum((X - t) ** 2) / np.sum(X ** 2)) for k, t in templates.items()}
    corr = {k: float(np.corrcoef(t, templates["mean (used everywhere)"])[0, 1]) for k, t in templates.items()}
    pair = np.sum((X - templates["mean (used everywhere)"]) ** 2, 1) / np.mean(np.sum(X ** 2, 1))

    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    acc = run["metrics"]["test_acc"]; ms = run["metrics"]["step"]; a50 = ms[np.argmax(acc >= 0.5)] if (acc >= 0.5).any() else None
    xs = np.array(steps, float); xs[xs == 0] = 10; ks = np.arange(1, F + 1)
    fig, ax = plt.subplots(2, 3, figsize=(20, 11))
    for a_, M, t in [(ax[0, 0], emb, "(a) embedding: share of power at each frequency"),
                     (ax[0, 1], neur, "(b) neurons: share of all neuron variance at each frequency"),
                     (ax[0, 2], unemb, "(c) unembedding (readout): share of power at each frequency")]:
        im = a_.pcolormesh(xs, ks, M.T, cmap="magma", shading="nearest", vmin=0, vmax=max(M.max(), 1e-9))
        a_.set_xscale("log"); a_.set_xlabel("training step"); a_.set_ylabel("frequency k"); a_.set_title(t, fontsize=10)
        fig.colorbar(im, ax=a_, fraction=0.046)
        for k in key: a_.annotate(f"k={k}", xy=(xs[-1], k), xytext=(xs[-1] * 1.15, k), fontsize=7, color="C2", va="center",
                                  annotation_clip=False, arrowprops=dict(arrowstyle="-", color="C2", lw=0.6))
        if a50: a_.axvline(a50, c="w", ls="--", lw=1); a_.text(a50, F + 0.8, " held-out acc 50%", fontsize=8, va="bottom")
    a_ = ax[1, 0]; order = np.lexsort((-share, best)); col = np.where(np.isin(best[order], list(key)), "C2", "0.6")
    col[~alive[order]] = "w"; a_.bar(np.arange(len(order)), share[order], color=col, width=1.0)
    a_.axhline(a.tuned, c="k", ls=":", lw=0.8); a_.set_ylim(0, 1.02); a_.set_xlabel("neuron (sorted by its main frequency)")
    a_.set_ylabel("share of the neuron's variance\nexplained by its main frequency")
    a_.set_title(f"(d) end: green = main frequency is a key frequency ({sorted(key)}); grey = other", fontsize=9)
    a_ = ax[1, 1]; a_.hist(pair, bins=60, color="C0"); a_.set_yscale("log")
    a_.axvline(pair.mean(), c="k", ls="--", lw=1); a_.set_xlabel("per-pair defect (that pair's deviation from the shared pattern)")
    a_.set_ylabel("number of held-out pairs (log)")
    a_.set_title("(e) end: the shared pattern is an average; spread of individual pairs\n"
                 + "defect with mean / median / trimmed shared pattern: " + " / ".join(f"{v:.3f}" for v in dfc.values())
                 + "\nshared patterns agree (correlation with the mean): " + " / ".join(f"{v:.3f}" for v in corr.values()), fontsize=8)
    a_ = ax[1, 2]
    for j, (lab, c) in enumerate([("tuned to a key frequency (runs the rotation algorithm)", "C2"), ("tuned to another single frequency", "C1"),
                                  ("mixed: no single frequency (memorization / noise)", "C3"), ("silent at that step (zero on every input)", "0.6")]):
        a_.plot(xs, counts[:, j], c=c, lw=1.8, label=lab)
    a_.set_xscale("log"); a_.set_xlabel("training step"); a_.set_ylabel("number of neurons"); a_.legend(fontsize=7)
    a_.set_title(f"(f) which neurons do what, over training (tuned = main frequency explains >= {a.tuned:.0%})", fontsize=9)
    if a50: a_.axvline(a50, c="k", ls="--", lw=1)
    fig.suptitle(f"{run['name']}: weights and neurons in the Fourier basis of Z_{p}", fontsize=12); fig.tight_layout()
    out = os.path.join(ROOT, "figures", f"weights_{run['name']}.png"); save_figure(fig, out, runs=[run['name']], dpi=140)

    c = counts[-1]; lines = [f"# Weights and neurons: {run['name']} (src/weights_figure.py)", "",
        f"Key frequencies (from defect.py): {sorted(key)}", "",
        "## Which neurons do what, end of training", "",
        "| tuned to a key frequency | tuned to another frequency | mixed | silent | total |", "|---|---|---|---|---|",
        f"| {c[0]} | {c[1]} | {c[2]} | {c[3]} | {c.sum()} |", "",
        f"Share of all neuron variance in key frequencies: {neur[-1][[k - 1 for k in key]].sum():.2f}; "
        f"embedding power in key frequencies: {emb[-1][[k - 1 for k in key]].sum():.2f}; "
        f"unembedding: {unemb[-1][[k - 1 for k in key]].sum():.2f}", "",
        "## Is the template robust to outlier pairs? (end of training)", "",
        "| template | defect on held-out pairs | correlation with the mean template |", "|---|---|---|"]
    lines += [f"| {k} | {dfc[k]:.3f} | {corr[k]:.3f} |" for k in templates]
    lines += ["", f"Per-pair defect: median {np.median(pair):.3f}, 90th percentile {np.percentile(pair, 90):.3f}, "
              f"max {pair.max():.3f}; share of pairs above 2x the median: {np.mean(pair > 2 * np.median(pair)):.2f}"]
    open(os.path.join(ROOT, "notes", f"weights-{run['name']}.md"), "w").write("\n".join(lines) + "\n")
    print("\n".join(lines)); print("wrote", os.path.relpath(out, ROOT))


if __name__ == "__main__":
    main()
