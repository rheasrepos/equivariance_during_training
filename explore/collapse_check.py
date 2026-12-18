"""EXPLORATORY, POST HOC (Nov 25): is there a dimensionality collapse in the MLP output before grokking, and what does
it encode? Prompted by the layer explorer (zp113_tf_s0, step 15,880: top-3 PCA share jumps 0.14 -> 0.69 while the
clock axes hold 9%). Not a pre-registered analysis; the seeds and measures below were chosen after seeing that frame.

For zp113_tf_s0 .. s4, at EVERY saved checkpoint, on the MLP output at '=' for all 113^2 pairs:
  pca3    share of variance in the top 3 principal directions
  eff_dim participation ratio (sum lambda)^2 / sum lambda^2 of the covariance spectrum
  clock   share of variance in the 3 clock axes fitted on the final checkpoint (as in explore/export_viz.py)
At the checkpoint where pca3 peaks (before test accuracy reaches 50%), each of the top 3 principal directions is asked
what it encodes: the share of its variance explained by its mean over pairs with the same a, the same b, the same a+b,
the same a-b (mod 113) -- "eta squared" for each variable.
Usage:  python explore/collapse_check.py         Writes notes/collapse-check.md and figures/collapse_check.png
"""
import os, sys
import numpy as np
import torch
import torch.nn.functional as F
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))
from common import ROOT, save_figure
from representations import all_inputs, load_run, model_at

P, SEEDS = 113, [f"zp113_tf_s{i}" for i in range(5)] + ["zp113_tf_s0_shuf"]      # last = control (shuffled labels)


@torch.no_grad()
def mlp_out(model, x):
    h = F.embedding(x, model.restrict.embed(model.embed.weight, model.n_vocab)) + model.pos[: x.shape[1]]
    mask = torch.triu(torch.ones(x.shape[1], x.shape[1], dtype=torch.bool), 1)
    a, _ = model.attn(h, h, h, attn_mask=mask, need_weights=False); h = h + a
    return model.mlp_out(F.relu(model.mlp_in(h)))[:, -1].numpy().astype(np.float64)


def spectrum(X):
    Xc = X - X.mean(0); ev = np.linalg.svd(Xc, compute_uv=False) ** 2
    return Xc, ev


def eta2(v, groups):
    """share of the variance of v explained by its group means"""
    v = v - v.mean(); m = np.bincount(groups, v, minlength=P) / np.maximum(np.bincount(groups, minlength=P), 1)
    return float((m[groups] ** 2).sum() / max((v ** 2).sum(), 1e-12))


def main():
    x = all_inputs(P); a, b = np.divmod(np.arange(P * P), P)
    var = {"a": a, "b": b, "a+b": (a + b) % P, "a-b": (a - b) % P}
    res = []
    for name in SEEDS:
        run = load_run(name); m = run["metrics"]
        t50 = int(m["step"][np.argmax(m["test_acc"] >= 0.5)]) if (m["test_acc"] >= 0.5).any() else None
        Xf = mlp_out(model_at(run, run["steps"][-1]), x)
        s = (a + b) % P
        with torch.no_grad(): L = model_at(run, run["steps"][-1])(x).numpy()
        Pw = (np.abs(np.fft.rfft(L[run["te"]] - L[run["te"]].mean(1, keepdims=True), axis=1)) ** 2)[:, 1:].sum(0)
        k1, k2 = [int(k) + 1 for k in np.argsort(Pw)[::-1][:2]]
        T = np.stack([np.cos(2 * np.pi * k1 * s / P), np.sin(2 * np.pi * k1 * s / P), np.cos(2 * np.pi * k2 * s / P)], 1)
        Q, _ = np.linalg.qr((Xf - Xf.mean(0)).T @ T)
        rows = []
        for st in run["steps"]:
            Xc, ev = spectrum(mlp_out(model_at(run, st), x)); tot = ev.sum()
            rows.append((st, ev[:3].sum() / tot, tot ** 2 / (ev ** 2).sum(), float(((Xc @ Q) ** 2).sum() / tot)))
        rows = np.array(rows)
        pre = rows[:, 0] < (t50 if t50 else np.inf)
        ip = int(np.argmax(np.where(pre, rows[:, 1], -1)))
        Xc, _ = spectrum(mlp_out(model_at(run, int(rows[ip, 0])), x))
        _, _, Vt = np.linalg.svd(Xc, full_matrices=False)
        enc = [{k: eta2(Xc @ Vt[j], g) for k, g in var.items()} for j in range(3)]
        base = rows[(rows[:, 0] > 500) & (rows[:, 0] < 5000), 1]
        res.append(dict(name=name, t50=t50, rows=rows, peak_step=int(rows[ip, 0]), peak=float(rows[ip, 1]),
                        base=float(np.median(base)) if len(base) else np.nan, enc=enc, k=(k1, k2)))
        print(f"{name}: peak pca3 {rows[ip, 1]:.2f} at step {int(rows[ip, 0])}, test 50% at {t50}")

    L = ["# Dimensionality collapse before grokking? (explore/collapse_check.py) - EXPLORATORY, POST HOC", "",
         "MLP output at '=', all 113^2 pairs, every saved checkpoint. Prompted by one frame of the layer explorer; seeds and",
         "measures chosen after seeing it.", "",
         "| run | test 50% step | top-3 share, memorization (0.5k-5k, median) | peak top-3 share before test 50% (step) | lead (steps) | clock share at the peak |",
         "|---|---|---|---|---|---|"]
    for r in res:
        cl = r["rows"][r["rows"][:, 0] == r["peak_step"], 3][0]
        L.append(f"| {r['name']} | {r['t50']} | {r['base']:.2f} | {r['peak']:.2f} ({r['peak_step']}) | "
                 f"{(r['t50'] - r['peak_step']) if r['t50'] else '—'} | {cl:.2f} |")
    L += ["", "## What the top 3 directions at the peak encode", "",
          "Share of each direction's variance explained by its mean over pairs with the same a, b, a+b or a-b (mod 113).", "",
          "| run | direction | a | b | a+b | a-b |", "|---|---|---|---|---|---|"]
    for r in res:
        for j, e in enumerate(r["enc"]):
            L.append(f"| {r['name']} | PC{j + 1} | {e['a']:.2f} | {e['b']:.2f} | {e['a+b']:.2f} | {e['a-b']:.2f} |")
    # the rule fixed in notes/observations.md before s1-s4 were looked at
    ok = {r["name"]: (r["peak"] - r["base"] >= 0.30) for r in res}
    k = sum(ok[f"zp113_tf_s{i}"] for i in range(1, 5))
    L += ["", "## Rule from notes/observations.md (fixed before looking at s1-s4)", "",
          "Peak top-3 share before test 50% exceeds the memorization-phase median by >= 0.30.", "",
          f"- discovery seed zp113_tf_s0 (not counted): {'met' if ok['zp113_tf_s0'] else 'not met'}",
          f"- replication: **{k} / 4** other seeds (s1-s4)",
          f"- control zp113_tf_s0_shuf: {'MET (so the collapse is not specific to learning the rule)' if ok['zp113_tf_s0_shuf'] else 'not met'}"]
    open(os.path.join(ROOT, "notes", "collapse-check.md"), "w").write("\n".join(L) + "\n")
    print(f"rule: {k} / 4 other seeds; control {'met' if ok['zp113_tf_s0_shuf'] else 'not met'}")

    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    fig, ax = plt.subplots(1, len(res), figsize=(3.6 * len(res), 3.2), sharey=True)
    for A, r in zip(np.atleast_1d(ax), res):
        R = r["rows"]
        A.plot(R[:, 0], R[:, 1], color="#2c55c9", lw=1.4, label="top-3 PCA share")
        A.plot(R[:, 0], R[:, 3], color="#c8502a", lw=1.4, label="clock-axes share")
        if r["t50"]: A.axvline(r["t50"], color="0.4", ls="--", lw=1); A.text(r["t50"], 0.95, " test 50%", fontsize=7, color="0.3")
        A.set_xscale("log"); A.set_title(r["name"], fontsize=9); A.set_xlabel("step (log)"); A.set_ylim(0, 1)
    np.atleast_1d(ax)[0].set_ylabel("share of MLP-output variance"); np.atleast_1d(ax)[0].legend(fontsize=7, frameon=False)
    fig.suptitle("MLP output before grokking, EXPLORATORY: does it collapse into a few non-clock directions first?", fontsize=10)
    fig.tight_layout(rect=(0, 0, 1, 0.92))
    save_figure(fig, os.path.join(ROOT, "figures", "collapse_check.png"), runs=SEEDS); plt.close(fig)
    print("wrote notes/collapse-check.md and figures/collapse_check.png")


if __name__ == "__main__":
    main()
