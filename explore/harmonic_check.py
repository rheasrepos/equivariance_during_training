"""EXPLORATORY, POST HOC (Nov 25): are the embedding's two strongest frequencies a frequency and its 2nd or 3rd
harmonic more often than chance? Prompted by the 'mitotic' embedding of zp113_restr_tfwd_fdrop05_key_s2 (51 = 3 x 17).
Rule fixed in notes/observations.md before this script was run.
For every run (stage 1 and 2 restriction runs and the baselines), the FINAL number embedding as the forward pass uses
it; power per frequency k = 1..56 = |FFT over a|^2 summed over embedding dimensions.
Usage:  python explore/harmonic_check.py        Writes notes/harmonic-check.md
"""
import glob, os, sys
import numpy as np
import torch
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))
from common import ROOT
from representations import load_run, model_at

P, FOUND = 113, "zp113_restr_tfwd_fdrop05_key_s2"
fold = lambda k: min(k % P, (-k) % P)


@torch.no_grad()
def spectrum(name):
    run = load_run(name); m = model_at(run, run["steps"][-1])
    W = m.embed.weight if hasattr(m, "embed") else m.embed_a.weight
    E = m.restrict.embed(W, m.n_vocab)[:P].detach().numpy().astype(np.float64)
    F = np.abs(np.fft.rfft(E - E.mean(0), axis=0)) ** 2
    pw = F[1:].sum(1); return pw / pw.sum()                      # frequencies 1..56


def main():
    names = sorted({os.path.basename(p) for p in glob.glob(os.path.join(ROOT, "runs", "zp113_restr*_*")) if os.path.isdir(p)}
                   | {f"zp113_tf_s{i}" for i in range(5)} | {f"zp113_mlp_s{i}" for i in range(3)})
    rows, hits, n = [], 0, 0
    for name in names:
        if not os.path.exists(os.path.join(ROOT, "runs", name, "metrics.npz")): continue
        try: pw = spectrum(name)
        except Exception as e: print("skip", name, e); continue
        top = [int(k) + 1 for k in np.argsort(pw)[::-1][:5]]; k1, k2 = top[0], top[1]
        harm = [mm for mm in (2, 3) if fold(mm * k1) == k2 or fold(mm * k2) == k1]
        rows.append((name, top, pw, harm))
        if name != FOUND: n += 1; hits += bool(harm)
    f = next(r for r in rows if r[0] == FOUND)
    pw = f[2]; mult = {m: fold(17 * m) for m in range(1, 7)}
    ok1 = 17 in f[1] and 51 in f[1]; rate = hits / max(n, 1)
    L = ["# Harmonic check (explore/harmonic_check.py) - EXPLORATORY, POST HOC", "",
         f"## Discovery run {FOUND}", "",
         "Share of final embedding power at multiples of 17 (mod 113, folded to 1..56):", "",
         "| multiple | frequency | share of power |", "|---|---|---|"]
    L += [f"| {m} x 17 | {k} | {pw[k - 1]:.3f} |" for m, k in mult.items()]
    L += ["", f"Top 5 frequencies: {f[1]} (shares {', '.join(f'{pw[k - 1]:.2f}' for k in f[1])}).",
          f"Rule part (1), 17 and 51 both in the top 5: **{'met' if ok1 else 'not met'}**.", "",
          "## All other runs", "",
          f"Top-2 frequencies a 2nd or 3rd harmonic pair: **{hits} / {n} = {100 * rate:.1f}%** (chance 3.6%, bar 10.9%) -> "
          f"rule part (2) **{'met' if rate > 0.109 else 'not met'}**.", "",
          "| run | top 5 frequencies | harmonic pair |", "|---|---|---|"]
    L += [f"| {r[0]} | {r[1]} | {', '.join(f'x{m}' for m in r[3]) or '—'} |" for r in rows if r[3]]
    open(os.path.join(ROOT, "notes", "harmonic-check.md"), "w").write("\n".join(L) + "\n")
    print(f"part 1 {'met' if ok1 else 'not met'}; part 2: {hits}/{n} = {100 * rate:.1f}% (bar 10.9%); wrote notes/harmonic-check.md")


if __name__ == "__main__":
    main()
