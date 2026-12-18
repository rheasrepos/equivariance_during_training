"""Item 1: WHERE in the network does the rule appear, and when?

For Z_p, the rule says the answer depends only on a+b. So at every stage of the network we ask:
does the activation at the '=' position depend only on a+b yet?

  sum-defect(stage) = E || h(a,b) - hbar(a+b) ||^2  /  E || h(a,b) - mean h ||^2          (on TEST pairs)

where hbar(s) is the average activation over TRAIN pairs with a+b = s. In words: the share of the activation's
variation that is NOT explained by knowing the sum. 0 = the stage has collapsed (a, b) to a+b; ~1 = it hasn't.
(On random features it is ≈ 1; fitting hbar on train pairs and scoring on test keeps memorization from counting.)

Stages (transformer, all at the '=' position):
  attn_out     attention output             (mixes the a and b tokens)
  resid_mid    embedding + attention output (input to the MLP)
  mlp_pre      MLP pre-activations          (linear in resid_mid)
  neurons      MLP neurons after ReLU       (Nanda: where cos(wa)cos(wb) products become cos(w(a+b)))
  mlp_out      MLP output written to the residual stream
  resid_final  final residual stream
  logits       logits (centered per pair)
plus logits_equiv = the equivariance defect from defect.py, which also needs the READOUT over classes to be right:
logits can depend only on a+b (sum-defect 0) and still be non-equivariant (wrong shape over the 113 classes).
For the MLP model: neurons, logits.

Writes runs/<name>/layer_defect.npz and figures/<name>_layers.png
Usage: python src/layer_defect.py runs/<name>     (run defect.py first)
"""
import json, os, sys
import numpy as np
import torch
import torch.nn.functional as Fnn

sys.path.insert(0, os.path.dirname(__file__))
from common import save_figure, checkpoints, ckpt_step
from model import make_model


@torch.no_grad()
def stages(model, p):
    g, h = np.meshgrid(np.arange(p), np.arange(p), indexing="ij")
    out = {}
    if hasattr(model, "attn"):
        x = torch.tensor(np.stack([g.ravel(), h.ravel(), np.full(p * p, p)], 1))
        r = model.embed(x) + model.pos[:3]
        mask = torch.triu(torch.ones(3, 3, dtype=torch.bool), 1)
        a, _ = model.attn(r, r, r, attn_mask=mask, need_weights=False)
        out["attn_out"] = a[:, -1]
        rm = (r + a)[:, -1]; out["resid_mid"] = rm
        pre = model.mlp_in(rm); out["mlp_pre"] = pre
        n = Fnn.relu(pre); out["neurons"] = n
        mo = model.mlp_out(n); out["mlp_out"] = mo
        rf = rm + mo; out["resid_final"] = rf
        L = model.unembed(rf)
    else:
        x = torch.tensor(np.stack([g.ravel(), h.ravel()], 1))
        n = Fnn.relu(model.hidden(torch.cat([model.embed_a(x[:, 0]), model.embed_b(x[:, 1])], -1))); out["neurons"] = n
        L = model.unembed(n)
    out["logits"] = L - L.mean(1, keepdim=True)
    return {k: v.numpy() for k, v in out.items()}


def sum_defect(H, p, tr, te):
    a, b = np.divmod(np.arange(p * p), p); s = (a + b) % p
    cnt = np.bincount(s[tr], minlength=p).astype(float)
    hbar = np.zeros((p, H.shape[1]))
    np.add.at(hbar, s[tr], H[tr]); hbar /= np.maximum(cnt, 1)[:, None]
    mu = H[tr].mean(0)
    return float(np.sum((H[te] - hbar[s[te]]) ** 2) / max(np.sum((H[te] - mu) ** 2), 1e-12))


def main(run_dir):
    cfg = json.load(open(os.path.join(run_dir, "config.json"))); p = cfg["p"]
    assert cfg["group"] == "zp"
    sp = np.load(os.path.join(run_dir, "split.npz")); tr, te = sp["idx_train"], sp["idx_test"]
    ck = checkpoints(run_dir)
    if cfg.get("n_layers", 1) > 1:
        sys.exit(f"{os.path.basename(__file__)} reads the internals of 1-layer models only; this run has {cfg['n_layers']} layers")
    model = make_model(cfg["model"], p, cfg).eval()
    res = {"step": []}
    for f in ck:
        model.load_state_dict(torch.load(f, map_location="cpu"))
        st = stages(model, p)
        res["step"].append(ckpt_step(f))
        for k, H in st.items():
            res.setdefault(k, []).append(sum_defect(H, p, tr, te))
        print(f"step {res['step'][-1]:6d}  " + "  ".join(f"{k} {res[k][-1]:.3f}" for k in st))
    d = np.load(os.path.join(run_dir, "defect.npz"))
    res["logits_equiv"] = np.interp(res["step"], d["step"], d["defect_eq_test"])
    np.savez(os.path.join(run_dir, "layer_defect.npz"), **{k: np.array(v) for k, v in res.items()})

    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    names = [k for k in res if k != "step"]; stp = np.array(res["step"]); m = np.load(os.path.join(run_dir, "metrics.npz"))
    fig, (ax0, ax1, ax2) = plt.subplots(3, 1, figsize=(9, 9.5), sharex=True, gridspec_kw={"height_ratios": [1, 2, 1.6]})
    ax0.plot(m["step"], m["train_acc"], c="0.6", label="train acc"); ax0.plot(m["step"], m["test_acc"], c="k", lw=2, label="held-out acc")
    ax0.set_ylabel("accuracy"); ax0.legend(loc="center left", fontsize=8)
    ax0.set_title(os.path.basename(run_dir) + ": does each stage depend only on a+b yet?")
    cmap = plt.get_cmap("viridis")
    for i, k in enumerate(names):
        ax1.plot(stp, res[k], lw=2 if k in ("neurons", "logits_equiv") else 1.3,
                 ls="--" if k == "logits_equiv" else "-", c="C3" if k == "logits_equiv" else cmap(i / max(len(names) - 2, 1)),
                 label=k + (" (equivariance)" if k == "logits_equiv" else ""))
    ax1.set_ylabel("share of variation NOT explained by a+b"); ax1.legend(fontsize=8, loc="lower left"); ax1.set_ylim(-0.02, 1.2)
    Z = np.array([res[k] for k in names])
    xe = np.concatenate([[stp[0]], np.sqrt(stp[1:] * stp[:-1]) if stp[0] > 0 else (stp[1:] + stp[:-1]) / 2, [stp[-1]]])
    xe[0] = max(xe[0], 1)
    im = ax2.pcolormesh(xe, np.arange(len(names) + 1), Z, cmap="magma_r", vmin=0, vmax=1, shading="flat")
    ax2.set_yticks(np.arange(len(names)) + 0.5); ax2.set_yticklabels(names, fontsize=8); ax2.invert_yaxis()
    fig.colorbar(im, ax=ax2, pad=0.01, label="defect")
    for ax in (ax0, ax1, ax2): ax.set_xscale("log"); ax.set_xlim(40, stp[-1])
    for ax in (ax0, ax1): ax.grid(alpha=0.3)
    ax2.set_xlabel("step")
    figd = os.path.join(os.path.dirname(__file__), "..", "figures")
    fig.tight_layout(); save_figure(fig, os.path.join(figd, os.path.basename(os.path.normpath(run_dir)) + "_layers.png"), runs=[os.path.basename(os.path.normpath(run_dir))], dpi=150)


if __name__ == "__main__":
    main(sys.argv[1])
