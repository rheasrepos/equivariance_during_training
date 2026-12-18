"""EXPLORATORY, observations (38), Dec 3 (rule written first). Equal strength, unrelated phases for a and b per MLP neuron?
Usage: python explore/phase_check.py     -> notes/phase-check.md"""
import os, sys
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path[:0] = [os.path.join(HERE, "..", "src"), HERE]
from representations import load_run, model_at
from export_viz import ab_inputs

P = 113; n = np.arange(P); K = np.arange(1, P // 2 + 1)
E = np.exp(-2j * np.pi * np.outer(K, n) / P)                       # (56, 113)
out = ["# (38) Phase check: a and b per MLP neuron - EXPLORATORY (explore/phase_check.py)", "",
       "| run | tuned neurons | median strength ratio |c_b|/|c_a| | phase-difference concentration | mean phase difference | median share of B's power at the same k | pass |",
       "|---|---|---|---|---|---|---|"]
ok = 0
for i in range(5):
    run = load_run(f"zp113_mlp_s{i}"); A, B = ab_inputs(model_at(run, run["steps"][-1]))
    A = A - A.mean(0); B = B - B.mean(0)
    Ca, Cb = E @ A, E @ B                                            # (56, 512) complex
    pa, pb = np.abs(Ca) ** 2, np.abs(Cb) ** 2
    k = pa.argmax(0); share = pa.max(0) / np.maximum(pa.sum(0), 1e-30); tuned = share >= 0.5
    j = np.flatnonzero(tuned); ca, cb = Ca[k[j], j], Cb[k[j], j]
    ratio = np.abs(cb) / np.maximum(np.abs(ca), 1e-30); dphi = np.angle(ca) - np.angle(cb)
    z = np.mean(np.exp(1j * dphi)); conc = float(abs(z)); mean_deg = float(np.degrees(np.angle(z)))
    bshare = pb[k[j], j] / np.maximum(pb[:, j].sum(0), 1e-30)
    med = float(np.median(ratio)); p_ = 0.9 <= med <= 1.1 and conc < 0.2; ok += int(p_)
    out.append(f"| zp113_mlp_s{i} | {len(j)} | {med:.3f} | {conc:.3f} | {mean_deg:+.0f} deg | {float(np.median(bshare)):.2f} | {'yes' if p_ else 'no'} |")
    h, _ = np.histogram(np.mod(np.degrees(dphi), 360), bins=12, range=(0, 360))
    out.append(f"|  phase differences, 30-degree bins from 0: {' '.join(str(v) for v in h)} | | | | | | |"); print(out[-2], flush=True)
out.insert(2, f"**(38) {'MET' if ok >= 4 else 'NOT MET'}** ({ok}/5 seeds)\n")
open(os.path.join(HERE, "..", "notes", "phase-check.md"), "w").write("\n".join(out) + "\n"); print("wrote notes/phase-check.md")
