"""EXPLORATORY, observations (46), Dec 5 (rule written first). The proposal's Result 2 numerically (notes/bound.md):
test_err <= Pr[||delta||_2 >= M/2] <= B = 4 D / M^2, capped at 1.
Usage (needs torch): python explore/check46_markov.py   -> notes/check46-markov.md, runs/<name>/markov.npz"""
import json, os, sys
import numpy as np, torch
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.join(HERE, ".."); sys.path[:0] = [os.path.join(ROOT, "src")]
from common import checkpoints, ckpt_step
from model import make_model
from defect import twirl_index, all_pair_logits


def terms(L, idx, tr, te):
    L = L - L.mean(1, keepdims=True); F = L[np.arange(L.shape[0])[:, None], idx]
    fbar = F[tr].mean(0); M = float(fbar[0] - fbar[1:].max()); dev = F[te] - fbar
    n2 = np.sum(dev ** 2, 1); D = float(n2.mean())
    if M <= 0: return M, D, 1.0, 1.0, 0.0
    cert = float(np.mean(np.max(dev[:, 1:], 1) - dev[:, 0] < M))
    return M, D, min(1.0, 4 * D / M ** 2), float(np.mean(np.sqrt(n2) >= M / 2)), cert


out = ["# (46) Is the Markov bound non-vacuous? - EXPLORATORY (explore/check46_markov.py)", "",
       "Rule: notes/observations.md (46). Last checkpoint, held-out pairs. All values are error rates (lower = tighter).", "",
       "| run | actual error | 1 - certified (lemma) | Pr[norm >= M/2] | Markov bound B | actual / B | margin M | B < 1 |",
       "|---|---|---|---|---|---|---|---|"]
verdict = {}
for fam in ("zp113_tf", "zp113_mlp"):
    k = 0
    for i in range(5):
        r = os.path.join(ROOT, "runs", f"{fam}_s{i}"); cfg = json.load(open(os.path.join(r, "config.json"))); p = cfg["p"]
        sp = np.load(os.path.join(r, "split.npz")); tr, te = sp["idx_train"], sp["idx_test"]
        a = np.arange(p); idx = twirl_index((a[:, None] + a[None, :]) % p); y = ((te // p) + (te % p)) % p
        model = make_model(cfg["model"], p, cfg).eval(); H = {k_: [] for k_ in ["step", "err", "M", "D", "B", "mid", "cert"]}
        for f in checkpoints(r):
            model.load_state_dict(torch.load(f, map_location="cpu")); L = all_pair_logits(model, p).astype(np.float64)
            M, D, B, mid, cert = terms(L, idx, tr, te); err = float(np.mean(L[te].argmax(1) != y))
            for k_, v in zip(H, [ckpt_step(f), err, M, D, B, mid, cert]): H[k_].append(v)
        np.savez(os.path.join(r, "markov.npz"), **{k_: np.array(v) for k_, v in H.items()})
        e, B = H["err"][-1], H["B"][-1]; ok = B < 1; k += ok
        out.append(f"| {fam}_s{i} | {e:.4f} | {1 - H['cert'][-1]:.3f} | {H['mid'][-1]:.3f} | {B:.3f} | "
                   f"{'' if B == 0 else f'{e / B:.3f}'} | {H['M'][-1]:.2f} | {'yes' if ok else 'no'} |"); print(out[-1], flush=True)
    verdict[fam] = k
out += ["", "; ".join(f"{f}: B < 1 in {k}/5 -> {'MET' if k >= 4 else 'NOT MET'}" for f, k in verdict.items())]
open(os.path.join(ROOT, "notes", "check46-markov.md"), "w").write("\n".join(out) + "\n"); print(out[-1])
