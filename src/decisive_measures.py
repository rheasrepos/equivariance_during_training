"""Four ways to measure the decisive margin's spread (decided with Rhea, Nov 17), at the last checkpoint.

Scores lined up so offset 0 is the correct answer, centered per pair (as in src/defect.py). On TEST pairs:
    m_ab = F_ab(0) - max_{s != 0} F_ab(s)                     the decisive margin (> 0 = answered correctly)
  1. raw spread         var(m)                                in squared logit units
  2. vs score size      var(m) / mean_{ab,s} F_ab(s)^2        the decisive_abs training loss's normalization
  3. vs margin size     var(m) / mean(m)^2                    coefficient of variation squared (finding 127 used var/mean(m^2))
  4. per-pair scale-free  z_ab = m_ab / std_s F_ab(s);  var(z) / mean(z)^2
Also the mean margin and held-out accuracy.

Usage:  python src/decisive_measures.py runs/zp113_tf_s0 ... runs/zp113_tf_symdecabs1_s0 runs/zp113_tf_symdecabs1_s1 runs/zp113_tf_symdecabsneg1_s0
Writes notes/decisive-measures.md
"""
import os, sys
import numpy as np
import torch
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from representations import load_run, model_at, all_inputs
from defect import twirl_index

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")


def measures(F):
    m = F[:, 0] - F[:, 1:].max(1); sd = F.std(1) + 1e-12; z = m / sd
    return dict(acc=float((m > 0).mean()), mean_m=float(m.mean()), raw=float(m.var()), vs_scores=float(m.var() / (F ** 2).mean()),
                cv2=float(m.var() / m.mean() ** 2) if m.mean() != 0 else np.nan, pair_scale_free=float(z.var() / z.mean() ** 2) if z.mean() != 0 else np.nan)


def main():
    dirs = [a for a in sys.argv[1:] if not a.startswith("--")]
    if not dirs: sys.exit(__doc__)
    L = ["# Decisive-margin spread, four normalizations (src/decisive_measures.py; last checkpoint, held-out pairs)", "",
         "| run | held-out acc | mean margin | 1. raw var(m) | 2. var(m) / mean score^2 | 3. var(m) / mean(m)^2 | 4. per-pair scale-free |", "|---|---|---|---|---|---|---|"]
    for d in dirs:
        run = load_run(os.path.basename(os.path.normpath(d))); n = run["G"].n
        with torch.no_grad(): Lg = model_at(run, run["steps"][-1])(all_inputs(n)).numpy().astype(np.float64)
        Lg = Lg - Lg.mean(1, keepdims=True); F = Lg[np.arange(n * n)[:, None], twirl_index(run["G"].table)][run["te"]]
        r = measures(F)
        L.append(f"| {run['name']} | {r['acc']:.3f} | {r['mean_m']:.2f} | {r['raw']:.3g} | {r['vs_scores']:.4f} | {r['cv2']:.4f} | {r['pair_scale_free']:.4f} |")
        print(L[-1])
    open(os.path.join(ROOT, "notes", "decisive-measures.md"), "w").write("\n".join(L) + "\n")
    print("wrote notes/decisive-measures.md")


if __name__ == "__main__":
    main()
