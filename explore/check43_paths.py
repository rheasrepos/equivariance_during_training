"""EXPLORATORY, observations (43), Dec 3 (rule written first). Where does the transformer's leftover defect come from?
Splits the logits at '=' into W_U(embedding of '=' + position), W_U(attention output), W_U(MLP output) (no LayerNorm,
so exact) and measures each path's share of the equivariance defect on held-out pairs.
Usage (needs torch): python explore/check43_paths.py   -> notes/check43-paths.md, runs/<name>/defect_paths.npz"""
import json, os, sys
import numpy as np, torch, torch.nn.functional as F_
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.join(HERE, ".."); sys.path[:0] = [os.path.join(ROOT, "src")]
from common import checkpoints, ckpt_step
from model import make_model
from defect import twirl_index

PATHS = ["eq", "attn", "mlp"]


@torch.no_grad()
def path_logits(model, p):
    g, h = np.meshgrid(np.arange(p), np.arange(p), indexing="ij")
    x = torch.tensor(np.stack([g.ravel(), h.ravel(), np.full(p * p, p)], 1))
    assert len(model.more_blocks) == 0, "1-layer models only"
    E = F_.embedding(x, model.restrict.embed(model.embed.weight, model.n_vocab)) + model.pos[: x.shape[1]]
    mask = torch.triu(torch.ones(3, 3, dtype=torch.bool), 1)
    a, _ = model.attn(E, E, E, attn_mask=mask, need_weights=False)
    hm = E + a; mo = model.mlp_out(model.restrict.neurons(F_.relu(model.mlp_in(hm))))
    W = model.restrict.unembed(model.unembed.weight)
    parts = {"eq": E[:, -1], "attn": a[:, -1], "mlp": mo[:, -1]}
    out = {k: F_.linear(v, W).numpy().astype(np.float64) for k, v in parts.items()}
    full = model(x).numpy().astype(np.float64)
    assert np.allclose(sum(out.values()), full, atol=1e-3 * np.abs(full).max()), "paths do not add up to the logits"
    return out


def shares(Ls, idx, tr, te):
    """Each path's share of the held-out defect numerator; plus total defect and MLP-alone defect."""
    dev = {}
    for k, L in Ls.items():
        L = L - L.mean(1, keepdims=True); Fk = L[np.arange(L.shape[0])[:, None], idx]
        dev[k] = Fk - Fk[tr].mean(0)
        if k == "mlp": d_mlp = np.mean(np.sum(dev[k][te] ** 2, 1)) / np.mean(np.sum(Fk[te] ** 2, 1))
    D = sum(dev.values()); Ftot = sum((Ls[k] - Ls[k].mean(1, keepdims=True))[np.arange(D.shape[0])[:, None], idx] for k in Ls)
    tot = np.sum(D[te] ** 2)
    return {k: float(np.sum(dev[k][te] * D[te]) / tot) for k in dev}, float(np.mean(np.sum(D[te] ** 2, 1)) / np.mean(np.sum(Ftot[te] ** 2, 1))), float(d_mlp)


out = ["# (43) Where does the transformer's leftover defect come from? - EXPLORATORY (explore/check43_paths.py)", "",
       "Rule: notes/observations.md (43). Last checkpoint, held-out pairs. Shares add to 1.", "",
       "| run | defect (total) | share '=' path | share attention | share MLP | '=' + attention | defect of MLP path alone | met |",
       "|---|---|---|---|---|---|---|---|"]
k_met = 0
for i in range(5):
    r = os.path.join(ROOT, "runs", f"zp113_tf_s{i}"); cfg = json.load(open(os.path.join(r, "config.json"))); p = cfg["p"]
    sp = np.load(os.path.join(r, "split.npz")); tr, te = sp["idx_train"], sp["idx_test"]
    a_ = np.arange(p); idx = twirl_index((a_[:, None] + a_[None, :]) % p)
    model = make_model(cfg["model"], p, cfg).eval(); hist = {k: [] for k in ["step", "defect", "mlp_alone"] + PATHS}
    for f in checkpoints(r):
        model.load_state_dict(torch.load(f, map_location="cpu")); sh, d, dm = shares(path_logits(model, p), idx, tr, te)
        hist["step"].append(ckpt_step(f)); hist["defect"].append(d); hist["mlp_alone"].append(dm)
        for k in PATHS: hist[k].append(sh[k])
    np.savez(os.path.join(r, "defect_paths.npz"), **{k: np.array(v) for k, v in hist.items()})
    direct = hist["eq"][-1] + hist["attn"][-1]; ok = direct >= 0.5; k_met += ok
    out.append(f"| zp113_tf_s{i} | {hist['defect'][-1]:.3f} | {hist['eq'][-1]:.3f} | {hist['attn'][-1]:.3f} | {hist['mlp'][-1]:.3f} | "
               f"{direct:.3f} | {hist['mlp_alone'][-1]:.3f} | {'yes' if ok else 'no'} |"); print(out[-1], flush=True)
out += ["", f"**'=' + attention carry >= 50% in {k_met}/5 -> {'MET' if k_met >= 4 else 'NOT MET'}**"]
open(os.path.join(ROOT, "notes", "check43-paths.md"), "w").write("\n".join(out) + "\n"); print("wrote notes/check43-paths.md")
