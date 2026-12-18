"""Nanda et al. (2023) progress measures on the same checkpoints as defect.py, for the head-to-head (Result 1).

For key frequencies k (taken from runs/<name>/defect.npz so both scripts use the same ones), with w_k = 2πk/p,
the generalizing circuit writes logits of the form cos(w_k(a+b-c)). We project the full logit tensor
L[a, b, c] (p x p x p) onto the span of the four product terms per key frequency
    cos(w(a+b))cos(wc), sin(w(a+b))sin(wc), sin(w(a+b))cos(wc), cos(w(a+b))sin(wc)
(which contains cos(w(a+b-c)) and sin(w(a+b-c))), giving L_key.

  restricted_loss  = CE on TEST pairs using only L_key            (falls when the Fourier circuit can do the task)
  excluded_loss    = CE on TRAIN pairs using L - L_key            (rises when the net stops relying on memorization)
  key_logit_frac   = ||L_key||^2 / ||L - mean_c L||^2 on all pairs (share of logit energy in the circuit)

Writes runs/<name>/progress.npz and figures/<name>_compare.png (defect vs Nanda measures vs accuracy).
Usage: python src/progress_measures.py runs/<name>     (run defect.py first)
"""
import json, os, sys
import numpy as np
import torch

sys.path.insert(0, os.path.dirname(__file__))
from common import save_figure
from common import checkpoints, ckpt_step
from model import make_model
from defect import all_pair_logits


def ce(logits, y):
    z = logits - logits.max(1, keepdims=True)
    return float(np.mean(np.log(np.exp(z).sum(1)) - z[np.arange(len(y)), y]))


def key_basis(p, keys):
    """Orthonormal basis of the key subspace of functions on (a,b,c): (p*p*p, 4K) is too big, so return the
    separable factors: for each term, an (a,b)-vector of length p*p and a c-vector of length p."""
    a, b = np.divmod(np.arange(p * p), p); c = np.arange(p); terms = []
    for k in keys:
        w = 2 * np.pi * k / p
        ab_c, ab_s = np.cos(w * (a + b)), np.sin(w * (a + b))
        c_c, c_s = np.cos(w * c), np.sin(w * c)
        for u, v in [(ab_c, c_c), (ab_s, c_s), (ab_s, c_c), (ab_c, c_s)]:
            terms.append((u / np.linalg.norm(u), v / np.linalg.norm(v)))
    return terms   # separable, mutually orthogonal across distinct (k, term) since k ranges over distinct freqs


def project_key(L, terms):
    """L: (p*p, p). Projection onto span of outer(u, v) for (u, v) in terms."""
    P = np.zeros_like(L)
    for u, v in terms:
        P += np.outer(u, v) * (u @ L @ v)
    return P


def main(run_dir):
    cfg = json.load(open(os.path.join(run_dir, "config.json"))); p = cfg["p"]
    keys = np.load(os.path.join(run_dir, "defect.npz"))["key_freqs"].tolist()
    sp = np.load(os.path.join(run_dir, "split.npz")); tr, te = sp["idx_train"], sp["idx_test"]
    a, b = np.divmod(np.arange(p * p), p); y = (a + b) % p
    terms = key_basis(p, keys)
    ck = checkpoints(run_dir)
    model = make_model(cfg["model"], p, cfg).eval()
    out = {k: [] for k in ["step", "restricted_loss", "excluded_loss", "key_logit_frac"]}
    for f in ck:
        model.load_state_dict(torch.load(f, map_location="cpu"))
        L = all_pair_logits(model, p); L = L - L.mean(1, keepdims=True)
        K = project_key(L, terms)
        step = ckpt_step(f)
        vals = [step, ce(K[te], y[te]), ce((L - K)[tr], y[tr]), float(np.sum(K ** 2) / np.sum(L ** 2))]
        for n, v in zip(out, vals): out[n].append(v)
    np.savez(os.path.join(run_dir, "progress.npz"), **{k: np.array(v) for k, v in out.items()})

    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    m = np.load(os.path.join(run_dir, "metrics.npz")); d = np.load(os.path.join(run_dir, "defect.npz"))
    fig, axs = plt.subplots(3, 1, figsize=(8, 8.5), sharex=True)
    axs[0].plot(m["step"], m["train_acc"], c="0.6", label="train acc"); axs[0].plot(m["step"], m["test_acc"], c="k", lw=2, label="held-out acc")
    axs[0].set_ylabel("accuracy"); axs[0].legend(loc="center left"); axs[0].set_title(os.path.basename(run_dir) + ": defect vs Nanda et al. progress measures")
    axs[1].plot(d["step"], d["defect_eq_test"], c="C3", lw=2, label="equivariance defect (ours)")
    axs[1].plot(out["step"], 1 - np.array(out["key_logit_frac"]), c="C0", label="1 − key-frequency logit fraction")
    axs[1].set_ylabel("fraction"); axs[1].legend(loc="lower left")
    axs[2].plot(out["step"], out["restricted_loss"], c="C2", label="restricted loss (test)")
    axs[2].plot(out["step"], out["excluded_loss"], c="C4", label="excluded loss (train)")
    axs[2].plot(m["step"], m["test_loss"], c="#e74c3c", ls=":", label="held-out loss")
    axs[2].set_yscale("log"); axs[2].set_ylabel("cross-entropy"); axs[2].set_xlabel("step"); axs[2].legend(loc="lower left")
    for ax in axs: ax.set_xscale("log"); ax.grid(alpha=0.3)
    figd = os.path.join(os.path.dirname(__file__), "..", "figures")
    fig.tight_layout(); save_figure(fig, os.path.join(figd, os.path.basename(os.path.normpath(run_dir)) + "_compare.png"), runs=[os.path.basename(os.path.normpath(run_dir))], dpi=150)


if __name__ == "__main__":
    main(sys.argv[1])
