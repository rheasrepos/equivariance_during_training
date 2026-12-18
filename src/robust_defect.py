"""An equivariance defect that only counts deviations the prediction could depend on, plus a threshold-sensitivity check.

Why: the symmetry-penalty runs with mu = -1 kept the ordinary defect at ~1 while still reaching 99% held-out accuracy.
They did it by changing the CORRECT answer's score by a different amount for each pair - that changes the score
pattern (so the defect counts it) but cannot change which answer wins. The same thing makes the certified bound
loosen after grokking. This version removes exactly those harmless changes.

Definition (for each pair (a, b); scores lined up so offset 0 is the correct answer, as in src/defect.py):
    margins           M_ab(s) = F_ab(0) - F_ab(s)          s = every wrong answer          (what decides the winner)
    remove offset     subtract the mean over s             -> a change in the correct answer's score cancels out
    remove scale      divide by the std over s             -> multiplying a pair's scores by a constant cancels out
    = z_ab(s): the pair's wrong-answer pattern, standardized. Template zbar = mean of z over TRAINING pairs.
    normalized defect = sum_test ||z_ab - zbar||^2 / sum_test ||z_ab||^2     (0 = one shared pattern, 1 = none)
Which answer wins is reported separately (accuracy); this measures whether the pattern of the rest is the rule's.

Threshold check: the "defect starts falling" step uses 10% of the way from the memorization level (steps 500-3000) to
the post-grokking level (src/common.py, the same rule as every other table). Here the lead over "held-out accuracy passes 50%" is recomputed at 5%, 10%, 20% and 50%, for both defects.

Usage:
    python src/robust_defect.py runs/zp113_tf_s0 runs/zp113_tf_s1 runs/zp113_tf_s2 runs/zp113_tf_s3 runs/zp113_tf_s4 \\
                                runs/zp113_tf_symneg1_s0 runs/zp113_tf_symneg1_s1
Add --reuse to replot from saved runs/<name>/robust_defect.npz without recomputing.
Writes runs/<name>/robust_defect.npz, notes/robust-defect.md and figures/robust_defect.png
"""
import os, sys
import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import save_figure
from representations import load_run, model_at, all_inputs
from defect import twirl_index
from common import onset_checked

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
FRACS = (0.05, 0.10, 0.20, 0.50)


def standardized_wrong_pattern(F):
    """F: (pairs, n) lined-up scores, column 0 = correct. Returns z: (pairs, n-1)."""
    M = F[:, :1] - F[:, 1:]
    M = M - M.mean(1, keepdims=True)
    return M / (M.std(1, keepdims=True) + 1e-12)


def normalized_defect(F, tr, te):
    z = standardized_wrong_pattern(F); zbar = z[tr].mean(0)
    return float(np.sum((z[te] - zbar) ** 2) / max(np.sum(z[te] ** 2), 1e-12))


def measure(run, every=1):
    n = run["G"].n; idx = twirl_index(run["G"].table); x = all_inputs(n)
    out = {"step": [], "defect_norm": [], "test_acc": []}
    for s in run["steps"][::every] + ([run["steps"][-1]] if (len(run["steps"]) - 1) % every else []):
        with torch.no_grad(): L = model_at(run, s)(x).numpy().astype(np.float64)
        L = L - L.mean(1, keepdims=True); F = L[np.arange(n * n)[:, None], idx]
        out["step"].append(s); out["defect_norm"].append(normalized_defect(F, run["tr"], run["te"]))
        out["test_acc"].append(float(np.mean(np.argmax(F[run["te"]], 1) == 0)))
    return {k: np.array(v) for k, v in out.items()}


def main():
    dirs = [a for a in sys.argv[1:] if os.path.isdir(a)]  # skips .log files the glob also matches, and the --every value
    every = int(sys.argv[sys.argv.index("--every") + 1]) if "--every" in sys.argv else 1
    if not dirs: sys.exit(__doc__)
    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    rows, curves = [], []
    for d in dirs:
        run = load_run(os.path.basename(os.path.normpath(d))); name = run["name"]
        assert os.path.samefile(d, run["dir"]), f"{d}: only runs inside runs/ are supported"
        cache = os.path.join(run["dir"], "robust_defect.npz")
        if "--reuse" in sys.argv and os.path.exists(cache): R = dict(np.load(cache))   # replot only, no torch pass
        else: R = measure(run, every); np.savez(cache, **R)
        D = np.load(os.path.join(run["dir"], "defect.npz")) if os.path.exists(os.path.join(run["dir"], "defect.npz")) else None
        s = R["step"]; acc = R["test_acc"]; a50 = int(s[np.argmax(acc >= 0.5)]) if (acc >= 0.5).any() else None
        orig = np.interp(s, D["step"], D["defect_eq_test"]) if D is not None else np.full(len(s), np.nan)
        M = run["metrics"]
        def lead(v, f):   # (lead in k steps, flag); see common.onset_checked
            o, flag = onset_checked(s, v, f, M)
            if flag == "early": return (None, "early")
            return (None, "") if a50 is None or np.isnan(o) else ((a50 - o) / 1000, flag)
        rows.append(dict(run=name, a50=a50, end_orig=float(orig[-1]), end_norm=float(R["defect_norm"][-1]),
                         lead_orig=[lead(orig, f) for f in FRACS], lead_norm=[lead(R["defect_norm"], f) for f in FRACS]))
        curves.append((name, s, acc, orig, R["defect_norm"]))
        print(f"{name}: end defect {orig[-1]:.2f} -> normalized {R['defect_norm'][-1]:.2f}")

    def fmt(v):
        val, flag = v
        if flag == "early": return "n/a"
        if val is None: return "—"
        return f">={val:+.1f}k (floor)" if flag == "floor" else f"{val:+.1f}k"
    lines = ["# Normalized defect and threshold sensitivity (src/robust_defect.py)", "",
             "Normalized defect: each pair's wrong-answer margins with the pair's own offset and scale removed (see docstring).",
             "Lead = steps by which the defect reaches the given fraction of its drop BEFORE held-out accuracy passes 50% "
             "(positive = defect first). n/a = held-out accuracy passes 50% by step 3000, before the memorization window "
             "(steps 500-3000) ends, so the onset is undefined; '>=X (floor)' = the onset is the first checkpoint after 3000, "
             "so the true lead is at least X (src/common.py onset_checked).", "",
             "| run | held-out acc 50% | defect at end: original / normalized | lead, original defect: " + " / ".join(f"{int(f*100)}%" for f in FRACS)
             + " | lead, normalized defect: " + " / ".join(f"{int(f*100)}%" for f in FRACS) + " |", "|---|---|---|---|---|"]
    for r in rows:
        lines.append(f"| {r['run']} | {r['a50'] if r['a50'] else 'never'} | {r['end_orig']:.2f} / {r['end_norm']:.2f} | "
                     + " / ".join(fmt(v) for v in r["lead_orig"]) + " | " + " / ".join(fmt(v) for v in r["lead_norm"]) + " |")
    os.makedirs(os.path.join(ROOT, "notes"), exist_ok=True)
    open(os.path.join(ROOT, "notes", "robust-defect.md"), "w").write("\n".join(lines) + "\n"); print("\n".join(lines))

    k = len(curves); cols = min(k, 4); rws = int(np.ceil(k / cols))
    fig, ax = plt.subplots(rws, cols, figsize=(4.6 * cols, 3.4 * rws), squeeze=False, sharey=True)
    for a, (name, s, acc, orig, norm) in zip(ax.ravel(), curves):
        a.plot(s, acc, c="#4caf3f", lw=1.8, label="held-out accuracy"); a.plot(s, orig, c="#3498db", lw=1.4, label="defect (original)")
        a.plot(s, norm, c="#3498db", lw=1.6, ls="--", label="defect (normalized)"); a.set_title(name, fontsize=9); a.grid(alpha=0.3)
        a.set_xlabel("training step")
    for a in ax.ravel()[k:]: a.axis("off")
    ax[0, 0].set_ylim(-0.03, 1.25)
    fig.legend(*ax[0, 0].get_legend_handles_labels(), loc="upper center", ncol=3, fontsize=9, frameon=False, bbox_to_anchor=(0.5, 0.988))
    fig.suptitle("Original vs normalized equivariance defect (normalized ignores changes that cannot affect the prediction)", fontsize=10, y=0.999)
    fig.tight_layout(rect=(0, 0, 1, 0.975)); out = os.path.join(ROOT, "figures", "robust_defect.png"); save_figure(fig, out, dpi=150)
    print("wrote", os.path.relpath(out, ROOT), "and notes/robust-defect.md")


if __name__ == "__main__":
    main()
