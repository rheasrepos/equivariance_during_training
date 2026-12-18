"""Item 2: is the non-equivariant leftover USED by the network, or is it noise?

The equivariance defect says ~25% of logit energy on held-out pairs is not explained by the rule after grokking.
This script asks whether that leftover matters, two ways, at every checkpoint.

A. Logit-level (fast; not causal inside the network).
   Write each pair's centered, shifted logits as  F = fbar + dev   (fbar = twirled/ideal, fit on TRAIN pairs).
     full       : F       the network as is
     leftover   : dev     the non-equivariant leftover alone — can it answer by itself?
   Not reported, and why (both are uninformative by construction):
     fbar alone            — fit on train labels, so it peaks at the right answer even for a pure memorizer.
     fbar + resampled dev  — in shifted coordinates a pair's correctness depends only on its dev row, so
                             permuting dev rows within a set leaves accuracy and mean loss exactly unchanged.

B. Neuron-level causal ablation (the real test). The MLP neurons at the '=' position are functions of (a, b).
   Take their 2-D Fourier transform over (a, b) and split it into
     key part   : frequencies (0,0), (±k,0), (0,±k), (±k,±k) for the key frequencies k  (Nanda et al. 2023's circuit)
     rest       : everything else
   Then re-run the rest of the network (mlp_out → residual → unembed) with
     key_only   : neurons replaced by their key part        ("remove the leftover inside the network")
     rest_only  : neurons replaced by the rest
   and report loss + accuracy on train and held-out pairs. The attention/embedding path into the residual stream is
   left unchanged (reported separately as 'no_mlp' = MLP output zeroed).
   Reading: key_only ≈ full on test  → the rotation explanation is faithful for generalization;
            key_only much worse      → the network depends on something the explanation leaves out.

Writes runs/<name>/ablation.npz and figures/<name>_ablation.png.
Usage: python src/ablate_leftover.py runs/<name> [--every 2]      (run defect.py first: uses its key freqs)
"""
import argparse, json, os, sys
import numpy as np
import torch
import torch.nn.functional as Fnn

sys.path.insert(0, os.path.dirname(__file__))
from common import save_figure
from model import make_model
from common import checkpoints, ckpt_step


def ce_acc(logits, y):
    z = logits - logits.max(1, keepdims=True)
    loss = np.log(np.exp(z).sum(1)) - z[np.arange(len(y)), y]
    return float(loss.mean()), float((logits.argmax(1) == y).mean())


@torch.no_grad()
def internals(model, p):
    """Returns resid_mid (p*p, d) at '=' before the MLP (None for the MLP model), neurons (p*p, d_mlp), logits."""
    g, h = np.meshgrid(np.arange(p), np.arange(p), indexing="ij")
    if hasattr(model, "attn"):
        x = torch.tensor(np.stack([g.ravel(), h.ravel(), np.full(p * p, p)], 1))
        r = model.embed(x) + model.pos[: x.shape[1]]
        mask = torch.triu(torch.ones(3, 3, dtype=torch.bool), 1)
        a, _ = model.attn(r, r, r, attn_mask=mask, need_weights=False)
        r = (r + a)[:, -1]
        n = Fnn.relu(model.mlp_in(r))
        return r, n, model.unembed(r + model.mlp_out(n))
    x = torch.tensor(np.stack([g.ravel(), h.ravel()], 1))
    n = Fnn.relu(model.hidden(torch.cat([model.embed_a(x[:, 0]), model.embed_b(x[:, 1])], -1)))
    return None, n, model.unembed(n)


@torch.no_grad()
def readout(model, resid, neurons):
    if resid is None:
        return model.unembed(neurons).numpy()
    return model.unembed(resid + model.mlp_out(neurons)).numpy()


def key_mask(p, keys):
    m = np.zeros((p, p), dtype=bool); m[0, 0] = True
    for k in keys:
        for s in (k, p - k):
            m[s, 0] = m[0, s] = True
            for t in (k, p - k):
                m[s, t] = True
    return m


def split_neurons(N, p, mask):
    """N: (p*p, d) torch -> (key part, rest) via 2-D FFT over (a, b)."""
    A = N.numpy().reshape(p, p, -1)
    Fh = np.fft.fft2(A, axes=(0, 1))
    key = np.real(np.fft.ifft2(Fh * mask[:, :, None], axes=(0, 1))).reshape(p * p, -1)
    return torch.tensor(key, dtype=N.dtype), torch.tensor(A.reshape(p * p, -1) - key, dtype=N.dtype)


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("run_dir"); ap.add_argument("--every", type=int, default=1)
    args = ap.parse_args(); run_dir = args.run_dir
    cfg = json.load(open(os.path.join(run_dir, "config.json"))); p = cfg["p"]
    assert cfg["group"] == "zp", "neuron Fourier ablation is Z_p-only (S5 needs irreps)"
    keys = np.load(os.path.join(run_dir, "defect.npz"))["key_freqs"].tolist()
    sp = np.load(os.path.join(run_dir, "split.npz")); tr, te = sp["idx_train"], sp["idx_test"]
    a, b = np.divmod(np.arange(p * p), p); y = (a + b) % p
    shift = (np.arange(p)[None, :] + (a + b)[:, None]) % p
    unshift = (np.arange(p)[None, :] - (a + b)[:, None]) % p
    mask = key_mask(p, keys)
    ck = checkpoints(run_dir)[:: args.every]
    if cfg.get("n_layers", 1) > 1:
        sys.exit(f"{os.path.basename(__file__)} reads the internals of 1-layer models only; this run has {cfg['n_layers']} layers")
    model = make_model(cfg["model"], p, cfg).eval()

    names = ["full", "leftover", "key_only", "rest_only", "no_mlp"]
    out = {"step": [], "neuron_key_frac": []}
    for nm in names:
        for part in ("train", "test"):
            out[f"{nm}_{part}_loss"] = []; out[f"{nm}_{part}_acc"] = []

    for f in ck:
        model.load_state_dict(torch.load(f, map_location="cpu"))
        resid, N, L = internals(model, p); L = L.numpy(); L = L - L.mean(1, keepdims=True)
        # A. logit-level
        Fs = L[np.arange(p * p)[:, None], shift]; fbar = Fs[tr].mean(0); dev = Fs - fbar
        def back(G):  # shifted (col 0 = correct) -> original class order
            return G[np.arange(p * p)[:, None], unshift]
        res = {"full": L, "leftover": back(dev)}
        # B. neuron-level
        key, rest = split_neurons(N, p, mask)
        res["key_only"] = readout(model, resid, key)
        res["rest_only"] = readout(model, resid, rest)
        res["no_mlp"] = readout(model, resid, torch.zeros_like(N)) if resid is not None else np.zeros_like(L)
        out["step"].append(ckpt_step(f))
        # share of the neurons' variation (mean activation removed: it is the (0,0) term, and ReLU makes it large) in the key part
        mean = N.numpy().mean(0)
        out["neuron_key_frac"].append(float(((key.numpy() - mean) ** 2).sum() / max(((N.numpy() - mean) ** 2).sum(), 1e-12)))
        for nm in names:
            for part, idx in (("train", tr), ("test", te)):
                l_, a_ = ce_acc(res[nm][idx], y[idx]); out[f"{nm}_{part}_loss"].append(l_); out[f"{nm}_{part}_acc"].append(a_)
        s = out["step"][-1]
        print(f"step {s:6d} held-out acc  full {out['full_test_acc'][-1]:.3f}  leftover {out['leftover_test_acc'][-1]:.3f}"
              f"  key_only {out['key_only_test_acc'][-1]:.3f}  rest_only {out['rest_only_test_acc'][-1]:.3f}"
              f"  | held-out loss full {out['full_test_loss'][-1]:.3g} key_only {out['key_only_test_loss'][-1]:.3g}"
              f"  | neuron key frac {out['neuron_key_frac'][-1]:.3f}")

    np.savez(os.path.join(run_dir, "ablation.npz"), keys=np.array(keys), **{k: np.array(v) for k, v in out.items()})

    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    NICE = {"full": "full network", "leftover": "leftover only (rotation part removed)", "key_only": "rotation part only",
            "rest_only": "everything except the key frequencies", "no_mlp": "MLP removed"}
    st = out["step"]; sty = {"full": ("k", "-"), "leftover": ("C3", "--"), "key_only": ("C0", "-"),
                             "rest_only": ("C1", ":"), "no_mlp": ("0.6", "-.")}
    fig, axs = plt.subplots(2, 2, figsize=(11, 7), sharex=True)
    for j, part in enumerate(("train", "test")):
        for nm, (c, ls) in sty.items():
            axs[0, j].plot(st, out[f"{nm}_{part}_acc"], c=c, ls=ls, lw=2 if nm in ("full", "key_only") else 1.2, label=NICE[nm])
            axs[1, j].plot(st, np.maximum(out[f"{nm}_{part}_loss"], 1e-6), c=c, ls=ls, lw=2 if nm in ("full", "key_only") else 1.2, label=nm)
        axs[0, j].set_title(f"{part} pairs"); axs[0, j].set_ylabel("accuracy"); axs[1, j].set_ylabel("cross-entropy")
        axs[1, j].set_yscale("log"); axs[1, j].set_xlabel("step")
    for ax in axs.ravel(): ax.set_xscale("log"); ax.grid(alpha=0.3)
    axs[0, 0].legend(fontsize=8, loc="center left")
    fig.suptitle(os.path.basename(run_dir) + ": does the network use what the rotation explanation leaves out?")
    figd = os.path.join(os.path.dirname(__file__), "..", "figures")
    fig.tight_layout(); save_figure(fig, os.path.join(figd, os.path.basename(os.path.normpath(run_dir)) + "_ablation.png"), runs=[os.path.basename(os.path.normpath(run_dir))], dpi=150)


if __name__ == "__main__":
    main()
