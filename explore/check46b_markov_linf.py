"""DESCRIPTIVE follow-up to check (46), Dec 15 (POST HOC: no rule was written before this ran).
1. Re-verifies check 46: recomputes the last checkpoint with an independent twirl (F(s) = f(a+b+s) by direct indexing,
   not defect.twirl_index) and compares with runs/<name>/markov.npz; checks err <= 1 - certified <= Pr[l2 >= M/2] <= B
   at every saved checkpoint.
2. Adds the l-infinity form of the bound (notes/bound.md, first inequality + Markov on ||delta||_inf^2):
       err <= Pr[||delta||_inf >= M/2] <= 4 E||delta||_inf^2 / M^2,
   to see whether the vacuous B of check 46 is lost at the l2 step (check 46's reading).
Usage (needs torch): python explore/check46b_markov_linf.py   -> notes/check46b-markov-linf.md"""
import json, os, sys
import numpy as np, torch
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.join(HERE, ".."); sys.path[:0] = [os.path.join(ROOT, "src")]
from common import checkpoints, ckpt_step
from model import make_model
from defect import all_pair_logits

out = ["# (46b) Markov bound: re-check of (46) and the l-infinity form - DESCRIPTIVE, POST HOC (explore/check46b_markov_linf.py)", "",
       "Held-out pairs, last checkpoint. Template fbar fit on training pairs; delta = F - fbar; M = margin of fbar.",
       "Chain columns: check 46's saved values must satisfy err <= 1 - cert <= Pr[l2 >= M/2] <= B at every checkpoint.", "",
       "| run | step | err | 1 - certified | Pr[linf >= M/2] | Markov, linf: 4E[linf^2]/M^2 | Pr[l2 >= M/2] | Markov, l2 (check 46 B, uncapped) | matches markov.npz | chain violations (all ckpts) |",
       "|---|---|---|---|---|---|---|---|---|---|"]
for fam in ("zp113_tf", "zp113_mlp"):
    for i in range(5):
        r = os.path.join(ROOT, "runs", f"{fam}_s{i}"); cfg = json.load(open(os.path.join(r, "config.json"))); p = cfg["p"]
        sp = np.load(os.path.join(r, "split.npz")); tr, te = sp["idx_train"], sp["idx_test"]
        f = checkpoints(r)[-1]; model = make_model(cfg["model"], p, cfg).eval()
        model.load_state_dict(torch.load(f, map_location="cpu"))
        L = all_pair_logits(model, p).astype(np.float64); L -= L.mean(1, keepdims=True)
        a, b = np.divmod(np.arange(p * p), p); c = (a + b) % p
        F = L[np.arange(p * p)[:, None], (c[:, None] + np.arange(p)[None, :]) % p]
        fbar = F[tr].mean(0); M = fbar[0] - fbar[1:].max(); d = F[te] - fbar
        err = np.mean(L[te].argmax(1) != c[te]); cert = np.mean(d[:, 1:].max(1) - d[:, 0] < M)
        l2, linf = np.sqrt((d ** 2).sum(1)), np.abs(d).max(1)
        z = np.load(os.path.join(r, "markov.npz")); pos = z["M"] > 0; e = 1e-9
        match = all(np.isclose(x, y, atol=1e-6) for x, y in [(err, z["err"][-1]), (cert, z["cert"][-1]), (M, z["M"][-1]),
                                                              (np.mean(l2 >= M / 2), z["mid"][-1])])
        viol = int(np.sum(pos & (z["err"] > 1 - z["cert"] + e)) + np.sum(pos & (1 - z["cert"] > z["mid"] + e)) + np.sum(pos & (z["mid"] > z["B"] + e)))
        out.append(f"| {fam}_s{i} | {ckpt_step(f)} | {err:.4f} | {1 - cert:.3f} | {np.mean(linf >= M / 2):.3f} | {4 * np.mean(linf ** 2) / M ** 2:.2f} | "
                   f"{np.mean(l2 >= M / 2):.3f} | {4 * np.mean(l2 ** 2) / M ** 2:.2f} | {'yes' if match else 'NO'} | {viol} of {len(pos)} |")
        print(out[-1], flush=True)
out += ["", "Reading: see notes/observations.md (46b)."]
open(os.path.join(ROOT, "notes", "check46b-markov-linf.md"), "w").write("\n".join(out) + "\n")
