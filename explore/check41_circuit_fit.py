"""EXPLORATORY, observations (41), Dec 3 (rule written first). How exactly does the network follow the addition circuit?
Fits centered logits to sum_k alpha_k cos(w_k (a+b-c)) + beta_k sin(w_k (a+b-c)) over the 5 key frequencies.
Usage (needs torch): python explore/check41_circuit_fit.py   -> notes/check41-circuit-fit.md"""
import json, os, sys
import numpy as np, torch
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.join(HERE, ".."); sys.path[:0] = [os.path.join(ROOT, "src")]
from common import checkpoints
from model import make_model
from defect import all_pair_logits


def fit(L, pairs, keys, p):
    a, b = np.divmod(pairs, p); c = np.arange(p)
    D = (a + b)[:, None] - c[None, :]                                   # (n, p): a + b - c
    X = np.concatenate([f(2 * np.pi * k * D / p)[..., None] for k in keys for f in (np.cos, np.sin)], -1)   # (n, p, 2K)
    y = L[pairs] - L[pairs].mean(1, keepdims=True)
    coef, *_ = np.linalg.lstsq(X.reshape(-1, X.shape[-1]), y.ravel(), rcond=None)
    r2 = 1 - np.sum((y.ravel() - X.reshape(-1, X.shape[-1]) @ coef) ** 2) / np.sum(y ** 2)
    return float(r2), coef[0::2], coef[1::2]


out = ["# (41) How exactly does the network follow the addition circuit? - EXPLORATORY (explore/check41_circuit_fit.py)", "",
       "Rule: notes/observations.md (41). Last checkpoint; held-out pairs; logits centered per pair.", "",
       "| run | R^2 held-out | R^2 train | key freqs | alpha_k | beta_k | max abs(beta)/alpha | all alpha > 0 | met |", "|---|---|---|---|---|---|---|---|---|"]
k_met = 0
for i in range(5):
    r = os.path.join(ROOT, "runs", f"zp113_tf_s{i}"); cfg = json.load(open(os.path.join(r, "config.json"))); p = cfg["p"]
    keys = np.load(os.path.join(r, "defect.npz"))["key_freqs"].tolist(); sp = np.load(os.path.join(r, "split.npz"))
    model = make_model(cfg["model"], p, cfg).eval(); model.load_state_dict(torch.load(checkpoints(r)[-1], map_location="cpu"))
    L = all_pair_logits(model, p).astype(np.float64)
    r2, al, be = fit(L, sp["idx_test"], keys, p); r2tr, _, _ = fit(L, sp["idx_train"], keys, p)
    ratio = float(np.max(np.abs(be) / np.maximum(np.abs(al), 1e-12))); pos = bool(np.all(al > 0))
    ok = r2 >= 0.6 and pos and ratio <= 0.1; k_met += ok
    out.append(f"| zp113_tf_s{i} | {r2:.3f} | {r2tr:.3f} | {keys} | {np.round(al, 2).tolist()} | {np.round(be, 2).tolist()} | "
               f"{ratio:.3f} | {'yes' if pos else 'no'} | {'yes' if ok else 'no'} |"); print(out[-1], flush=True)
out += ["", f"**{k_met}/5 -> {'MET' if k_met >= 4 else 'NOT MET'}**"]
open(os.path.join(ROOT, "notes", "check41-circuit-fit.md"), "w").write("\n".join(out) + "\n"); print("wrote notes/check41-circuit-fit.md")
