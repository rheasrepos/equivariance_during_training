"""EXPLORATORY, observations (39), Dec 3 (rule written first). Does the defect fall when the embedding becomes Fourier?
Rule and pass bar: notes/observations.md (39). MLP seeds are the test; transformer seeds are reported but exploratory.
Usage (needs torch, reads checkpoints): python explore/check39_embed_fourier.py
Writes runs/<name>/embed_fourier.npz and notes/check39-embed-fourier.md"""
import os, sys
import numpy as np, torch
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.join(HERE, ".."); sys.path[:0] = [os.path.join(ROOT, "src"), HERE]
from common import checkpoints, ckpt_step
from defect_lib30 import onset

P = 113; F = np.exp(-2j * np.pi * np.outer(np.arange(P), np.arange(P)) / P)


def key_share(E, keys):
    E = E[:P] - E[:P].mean(0); pw = np.sum(np.abs(F @ E) ** 2, 1)[1: P // 2 + 1]
    return float(pw[np.array(keys) - 1].sum() / pw.sum())


def smooth(y, k=5):
    return np.convolve(np.pad(y, k // 2, mode="edge"), np.ones(k) / k, mode="valid")


def analyze(name):
    d_ = os.path.join(ROOT, "runs", name); d = np.load(os.path.join(d_, "defect.npz")); keys = d["key_freqs"].tolist()
    m = dict(np.load(os.path.join(d_, "metrics.npz")))
    S, Ea, Eb = [], [], []
    for f in checkpoints(d_):
        sd = torch.load(f, map_location="cpu")
        a = sd["embed.weight"] if "embed.weight" in sd else sd["embed_a.weight"]
        S.append(ckpt_step(f)); Ea.append(key_share(a.float().numpy(), keys))
        Eb.append(key_share(sd["embed_b.weight"].float().numpy(), keys) if "embed_b.weight" in sd else np.nan)
    S, Ea, Eb = map(np.array, (S, Ea, Eb))
    np.savez(os.path.join(d_, "embed_fourier.npz"), step=S, key_share=Ea, key_share_b=Eb, keys=np.array(keys))
    s, D = d["step"], d["defect_eq_test"]; E = np.interp(s, S, Ea)
    oE, oD = onset(s, -E, m, frac=0.1), onset(s, D, m, frac=0.1)
    tr = np.interp(s, m["step"], m["train_acc"]); te = np.interp(s, m["step"], m["test_acc"])
    i0 = np.flatnonzero(tr >= 0.99); i1 = np.flatnonzero(te >= 0.99)
    r, n = np.nan, 0
    if len(i0) and len(i1):
        w = slice(i0[0], i1[0] + 1); n = w.stop - w.start
        if n >= 10:
            vE = np.gradient(smooth(E[w]), s[w]); vD = np.gradient(smooth(D[w]), s[w]); r = float(np.corrcoef(vE, vD)[0, 1])
    a_ok = oE is not None and oD is not None and oE <= oD
    b_ok = n >= 10 and r <= -0.7
    return dict(run=name, oE=oE, oD=oD, r=r, n=n, a=a_ok, b=b_ok, ok=a_ok and b_ok,
                Eb_end=float(Eb[-1]) if not np.isnan(Eb[-1]) else None, E_end=float(Ea[-1]))


fmt = lambda v: "never" if v is None else f"{v}"
out = ["# (39) Does the defect fall when the embedding becomes Fourier? - EXPLORATORY (explore/check39_embed_fourier.py)", "",
       "Rule: notes/observations.md (39). E = key-frequency share of the embedding; D = equivariance defect (held-out).", ""]
for fam, label in (("zp113_mlp", "MLP (the test)"), ("zp113_tf", "Transformer (exploratory: order already seen)")):
    out += [f"## {label}", "", "| run | E onset (10%) | D onset (10%) | E - D | (39a) | r(speed) | points | (39b) | both | E end | E_b end |",
            "|---|---|---|---|---|---|---|---|---|---|---|"]
    k = 0
    for i in range(5):
        o = analyze(f"{fam}_s{i}"); k += o["ok"]
        diff = "" if o["oE"] is None or o["oD"] is None else f"{o['oE'] - o['oD']:+d}"
        out.append(f"| {o['run']} | {fmt(o['oE'])} | {fmt(o['oD'])} | {diff} | {'yes' if o['a'] else 'no'} | {o['r']:.2f} | {o['n']} | "
                   f"{'yes' if o['b'] else 'no'} | {'yes' if o['ok'] else 'no'} | {o['E_end']:.2f} | {'' if o['Eb_end'] is None else round(o['Eb_end'], 2)} |")
        print(out[-1], flush=True)
    out += ["", f"**both parts hold in {k}/5 -> {'MET' if k >= 4 else 'NOT MET'}**" + ("" if fam == "zp113_mlp" else " (exploratory)"), ""]
open(os.path.join(ROOT, "notes", "check39-embed-fourier.md"), "w").write("\n".join(out) + "\n"); print("wrote notes/check39-embed-fourier.md")
