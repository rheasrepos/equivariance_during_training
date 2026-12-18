"""Is the 'generalization' just commutativity lookup? Split held-out pairs by whether their swap was trained.

Addition mod p is commutative, so a held-out pair (a, b) whose swap (b, a) is in the training set can be answered by
copying the swap's memorized answer. Only held-out pairs whose swap is ALSO held out show real generalization.
At 80% training data about 80% of held-out pairs have their swap trained; at 30% about 30%.

For the last checkpoint of each run, on three groups of held-out pairs:
    swap trained       (b, a) in the training set
    swap held out      (b, a) also a held-out pair, a != b        <- the real test of generalization
    diagonal           a = b (its own swap)
reports: number of pairs, accuracy, normalized defect (src/robust_defect.py; template from training pairs),
and the decisive defect (src/q5_decisive_defect.py).

Usage:  python src/swap_split.py runs/zp113_mlp_frac0.8_*_s[012] runs/zp113_tf_s0 runs/zp113_tf_s1 runs/zp113_tf_s2 runs/zp113_tf_s3 runs/zp113_tf_s4
Writes notes/swap-split.md and runs/<name>/swap_split.npz (read by src/q3_figure.py)
"""
import os, sys
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")


def swap_groups(n, tr, te):
    """tr, te: index arrays into the n*n pairs (row x*n + y). Returns dict name -> index array (subset of te)."""
    is_tr = np.zeros(n * n, bool); is_tr[tr] = True
    te = np.asarray(te); x, y = np.divmod(te, n); swap = y * n + x
    return {"swap trained": te[(x != y) & is_tr[swap]],
            "swap held out": te[(x != y) & ~is_tr[swap]],
            "diagonal": te[x == y]}


def stats(F, tr, idx):
    from robust_defect import normalized_defect
    from q5_decisive_defect import decisive_stats
    if len(idx) == 0: return dict(n=0, acc=np.nan, norm=np.nan, dec=np.nan)
    return dict(n=len(idx), acc=float(np.mean(np.argmax(F[idx], 1) == 0)),
                norm=normalized_defect(F, tr, idx), dec=decisive_stats(F, tr, idx)["defect_decisive"])


def main():
    import torch
    from representations import load_run, model_at, all_inputs
    from defect import twirl_index
    dirs = [a for a in sys.argv[1:] if not a.startswith("--")]
    if not dirs: sys.exit(__doc__)
    names = ["swap trained", "swap held out", "diagonal"]
    lines = ["# Test accuracy split by whether the swapped pair was trained (src/swap_split.py)", "",
             "Last checkpoint. 'swap held out' = neither (a, b) nor (b, a) was trained: the only pairs commutativity "
             "lookup cannot answer. Each cell: number of pairs / accuracy / normalized defect / decisive defect.", "",
             "| run | train frac | " + " | ".join(names) + " |", "|---|---|---|---|---|"]
    for d in dirs:
        run = load_run(os.path.basename(os.path.normpath(d))); n = run["G"].n
        s = run["steps"][-1]
        with torch.no_grad(): L = model_at(run, s)(all_inputs(n)).numpy().astype(np.float64)
        L = L - L.mean(1, keepdims=True); F = L[np.arange(n * n)[:, None], twirl_index(run["G"].table)]
        groups = swap_groups(n, run["tr"], run["te"])
        cells, save = [], {}
        for g in names:
            r = stats(F, run["tr"], groups[g])
            for k2, v in r.items(): save[g.replace(" ", "_") + "_" + k2] = v
            cells.append("—" if r["n"] == 0 else f"{r['n']} / {r['acc']:.1%} / {r['norm']:.2f} / {r['dec']:.3f}")
        np.savez(os.path.join(run["dir"], "swap_split.npz"), step=s, **save)
        lines.append(f"| {run['name']} | {run['cfg'].get('train_frac', '?')} | " + " | ".join(cells) + " |")
        print(lines[-1])
    open(os.path.join(ROOT, "notes", "swap-split.md"), "w").write("\n".join(lines) + "\n")
    print("wrote notes/swap-split.md")


if __name__ == "__main__":
    main()
