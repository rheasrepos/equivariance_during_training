"""EXPLORATORY (Nov 28): observations (30). The basis-free linear-action defect (src/irreps.py) of the S5 MLP's SECOND
embedding embed_b, next to embed_a (finding 145 measured only embed_a). m = principal directions holding 99% of the
final embedding's variance, as in src/irrep_defect.py. left: A(g) v_h ~ v_{gh}; right: A(g) v_h ~ v_{hg}.
Usage:  python explore/irrep_embed_b.py        Writes notes/irrep-embed-b.md
"""
import os, sys
import numpy as np
import torch
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))
from common import ROOT
from representations import load_run, model_at
from irreps import principal_coordinates, linear_action_defect


def emb(m, which, n):
    W = getattr(m, which).weight
    if hasattr(m, "restrict"): W = m.restrict.embed(W, m.n_vocab)
    return W.detach().numpy()[:n].astype(np.float64)


def eff_rank(E):
    Ec = E - E.mean(0, keepdims=True); var = np.linalg.svd(Ec, compute_uv=False) ** 2
    return int(np.searchsorted(np.cumsum(var) / var.sum(), 0.99) + 1)


L = ["# S5 MLP: embed_a vs embed_b (explore/irrep_embed_b.py) - EXPLORATORY", "", "Descriptive (observations (30), Nov 28).", "",
     "| run | step | which | m | left: defect / residual | right: defect / residual |", "|---|---|---|---|---|---|"]
for i in range(3):
    run = load_run(f"s5_mlp_s{i}"); G = run["G"]; n = G.n
    with torch.no_grad(): end = model_at(run, run["steps"][-1])
    for which in ("embed_a", "embed_b"):
        m = min(eff_rank(emb(end, which, n)), n // 3)
        for st in (run["steps"][0], run["steps"][-1]):
            with torch.no_grad(): E = emb(model_at(run, st), which, n)
            V = principal_coordinates(E, m)
            l, r = linear_action_defect(V, G.table, "left"), linear_action_defect(V, G.table, "right")
            L.append(f"| s5_mlp_s{i} | {st} | {which} | {m} | {l[0]:.3f} / {l[1]:.3f} | {r[0]:.3f} / {r[1]:.3f} |")
            print(L[-1], flush=True)
open(os.path.join(ROOT, "notes", "irrep-embed-b.md"), "w").write("\n".join(L) + "\n"); print("wrote notes/irrep-embed-b.md")
