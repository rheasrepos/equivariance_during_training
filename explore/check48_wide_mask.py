"""EXPLORATORY, observations (48), Dec 7 (rule written first; descriptive). Widened neuron ablation mask:
key frequencies plus harmonics 2k, 3k and all mixed a/b terms among them. Last checkpoint only.
Usage (needs torch): python explore/check48_wide_mask.py   -> notes/check48-wide-mask.md"""
import json, os, sys
import numpy as np, torch
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.join(HERE, ".."); sys.path[:0] = [os.path.join(ROOT, "src")]
from common import checkpoints
from model import make_model
from ablate_leftover import internals, readout, split_neurons, key_mask


def wide_mask(p, keys):
    fold = lambda k: int(min(k % p, p - k % p))
    W = sorted({fold(m * k) for k in keys for m in (1, 2, 3)} - {0})
    S = [0] + [s for w in W for s in (w, p - w)]
    m = np.zeros((p, p), dtype=bool)
    for s in S:
        for t in S: m[s, t] = True
    return m, W


def acc(L, idx, y): return float(np.mean(L[idx].argmax(1) == y[idx]))


def var_share(part, N):
    mean = N.mean(0); return float(((part - mean) ** 2).sum() / max(((N - mean) ** 2).sum(), 1e-12))


out = ["# (48) Widened ablation mask - EXPLORATORY, descriptive (explore/check48_wide_mask.py)", "",
       "Rule: notes/observations.md (48). Last checkpoint, held-out accuracy (chance 0.9%).", "",
       "| run | full | key-only | rest (narrow) | wide-only | rest (wide) | var share key | var share wide | wide freqs |",
       "|---|---|---|---|---|---|---|---|---|"]
for fam in ("zp113_mlp", "zp113_tf"):
    for i in range(5):
        r = os.path.join(ROOT, "runs", f"{fam}_s{i}"); cfg = json.load(open(os.path.join(r, "config.json"))); p = cfg["p"]
        keys = np.load(os.path.join(r, "defect.npz"))["key_freqs"].tolist(); te = np.load(os.path.join(r, "split.npz"))["idx_test"]
        a, b = np.divmod(np.arange(p * p), p); y = (a + b) % p
        model = make_model(cfg["model"], p, cfg).eval(); model.load_state_dict(torch.load(checkpoints(r)[-1], map_location="cpu"))
        with torch.no_grad():
            resid, N, L = internals(model, p)
            kn, rn = split_neurons(N, p, key_mask(p, keys)); wm, W = wide_mask(p, keys); kw, rw = split_neurons(N, p, wm)
            R = {k: readout(model, resid, v) for k, v in (("key", kn), ("rest", rn), ("wide", kw), ("wrest", rw))}
        Nn = N.numpy()
        out.append(f"| {fam}_s{i} | {acc(L.numpy(), te, y):.3f} | {acc(R['key'], te, y):.3f} | {acc(R['rest'], te, y):.3f} | "
                   f"{acc(R['wide'], te, y):.3f} | {acc(R['wrest'], te, y):.3f} | {var_share(kn.numpy(), Nn):.3f} | "
                   f"{var_share(kw.numpy(), Nn):.3f} | {W} |"); print(out[-1], flush=True)
open(os.path.join(ROOT, "notes", "check48-wide-mask.md"), "w").write("\n".join(out) + "\n"); print("wrote notes/check48-wide-mask.md")
