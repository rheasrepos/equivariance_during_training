"""EXPLORATORY (Nov 26): parts 26-27, rules fixed first in notes/observations.md.
Usage:  python explore/mlp_where_sym.py      Writes notes/mlp-where-sym.md
"""
import os, sys, copy
import numpy as np
import torch
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "src"))
from common import ROOT
from representations import load_run, model_at, all_inputs

P = 113
COMM = [f"zp113_mlp_frac0.8_wd0_comm1_s{i}" for i in range(3)]
NOCOMM = [f"zp113_mlp_frac0.8_wd0_s{i}" for i in range(3)]
PARTS = {"embeddings": ["embed_a.weight", "embed_b.weight"], "hidden layer": ["hidden.weight", "hidden.bias"],
         "readout": ["unembed.weight"]}


def clean_idx(run):
    tr = set(np.asarray(run["tr"]).tolist()); te = np.asarray(run["te"])
    return te[[((q % P) * P + q // P) not in tr for q in te]]


@torch.no_grad()
def acc(m, x, idx):
    y = (idx // P + idx % P) % P
    return float((m(x[idx]).argmax(1).numpy() == y).mean())


@torch.no_grad()
def sym(m):
    Ea = m.restrict.embed(m.embed_a.weight, m.n_vocab)[:P]; Eb = m.restrict.embed(m.embed_b.weight, m.n_vocab)[:P]
    d = Ea.shape[1]; W = m.hidden.weight
    ua = (Ea @ W[:, :d].T).double().numpy(); ub = (Eb @ W[:, d:].T).double().numpy()
    ua -= ua.mean(1, keepdims=True); ub -= ub.mean(1, keepdims=True)
    r = (ua * ub).sum(1) / np.sqrt((ua ** 2).sum(1) * (ub ** 2).sum(1))
    return float(np.median(r))


@torch.no_grad()
def out_agree(m, x):
    pred = m(x).argmax(1).numpy().reshape(P, P)
    return float((pred == pred.T).mean())


def one(name):
    run = load_run(name); x = all_inputs(P)[:, :2]; ci = clean_idx(run); st = run["steps"]
    m0, mT = model_at(run, st[0]), model_at(run, st[-1])
    s0, sT = m0.state_dict(), mT.state_dict()
    base = acc(mT, x, ci); res = {}
    for part, keys in PARTS.items():
        m = copy.deepcopy(mT); sd = m.state_dict()
        for k in keys: sd[k] = s0[k].clone()
        m.load_state_dict(sd); res[part] = acc(m, x, ci)
    change = {part: float(np.sqrt(sum(((sT[k] - s0[k]).double() ** 2).sum() for k in keys)) /
                          np.sqrt(sum((s0[k].double() ** 2).sum() for k in keys))) for part, keys in PARTS.items()}
    pick = sorted({st[int(i)] for i in np.unique(np.geomspace(1, len(st), 15).astype(int) - 1)})
    traj = [(s, sym(model_at(run, s))) for s in pick]
    return dict(name=name, n_clean=len(ci), base=base, reset=res, change=change, sym=sym(mT),
                agree=out_agree(mT, x), agree0=out_agree(m0, x), traj=traj)


if __name__ == "__main__":
    R = {n: one(n) for n in COMM + NOCOMM}
    L = ["# Where the computation lives, and a/b symmetry (explore/mlp_where_sym.py) - EXPLORATORY", "",
         "Rules fixed first in notes/observations.md (Nov 26, bars chosen by Rhea).", "",
         "## (26) Reset one part to its step-0 weights (final checkpoint, clean held-out pairs)", "",
         "| run | clean pairs | clean acc | embeddings reset | hidden reset | readout reset | relative change: embeddings / hidden / readout |",
         "|---|---|---|---|---|---|---|"]
    for n, r in R.items():
        c = r["change"]
        L.append(f"| {n} | {r['n_clean']} | {r['base']:.3f} | {r['reset']['embeddings']:.3f} | {r['reset']['hidden layer']:.3f} | "
                 f"{r['reset']['readout']:.3f} | {c['embeddings']:.2f} / {c['hidden layer']:.2f} / {c['readout']:.2f} |")
    k26 = sum(R[n]["base"] - R[n]["reset"]["embeddings"] <= 0.05 for n in COMM)
    L += ["", f"Rule 26 (embeddings reset costs <= 5 points in >= 2 of 3 comm seeds): **{k26} / 3 -> {'met' if k26 >= 2 else 'not met'}**.", "",
          "## (27) a/b symmetry inside the network", "",
          "| run | median corr(a-input, b-input), end | over training (step: median) | output agreement argmax f(a,b) = f(b,a): step 0 -> end |",
          "|---|---|---|---|"]
    for n, r in R.items():
        tr = ", ".join(f"{s}: {v:.2f}" for s, v in r["traj"])
        L.append(f"| {n} | {r['sym']:.3f} | {tr} | {r['agree0']:.3f} -> {r['agree']:.3f} |")
    a = sum(R[n]["sym"] >= 0.9 for n in COMM); b = sum(R[n]["sym"] < 0.5 for n in NOCOMM)
    L += ["", f"Rule 27 (>= 0.9 in >= 2/3 comm AND < 0.5 in >= 2/3 no-comm): comm {a} / 3, no-comm {b} / 3 -> "
          f"**{'met' if a >= 2 and b >= 2 else 'not met'}**.", ""]
    open(os.path.join(ROOT, "notes", "mlp-where-sym.md"), "w").write("\n".join(L) + "\n")
    print("\n".join(l for l in L if l.startswith("Rule"))); print("wrote notes/mlp-where-sym.md")
