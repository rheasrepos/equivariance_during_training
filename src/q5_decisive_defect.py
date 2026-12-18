"""Question 5: does the defect that grows back after grokking touch the scores that decide the answer?

Finding 101: after grokking, the ordinary defect rises again (lowest -> end, e.g. s1 0.14 -> 0.34) while held-out accuracy
stays at 100%. The ordinary defect counts every wrong answer's score. This script restricts it to the two scores that
decide the prediction: the correct answer and the runner-up.

For each pair (a, b), with scores lined up so offset 0 is the correct answer (same as src/defect.py):
    decisive margin    m_ab = F_ab(0) - max_{s != 0} F_ab(s)          (> 0 means the pair is answered correctly)
    template           mbar = mean of m over TRAINING pairs
    decisive defect    sum_test (m_ab - mbar)^2 / sum_test m_ab^2     (0 = every pair has the same margin, as the rule implies)
    runner-up agreement  share of held-out pairs whose runner-up offset is the template's runner-up
                         (template = argmax over s != 0 of the mean lined-up scores on training pairs)
    worst margin       min_test m_ab / mean_test m_ab                 (> 0 = all correct; 1 = all equal)
Reading: if the ordinary defect regrows but the decisive defect stays low and the worst margin stays well above 0,
the regrowth sits in wrong-answer scores that cannot change the prediction.

Usage:   python src/q5_decisive_defect.py runs/zp113_tf_s0 runs/zp113_tf_s1 runs/zp113_tf_s2 runs/zp113_tf_s3 runs/zp113_tf_s4
Writes runs/<name>/decisive_defect.npz, notes/q5-decisive-defect.md and figures/q5_decisive_defect.png
"""
import os, sys
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import save_figure
ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")


def decisive_stats(F, tr, te):
    """F: (pairs, n) lined-up scores, column 0 = correct answer. Returns a dict of the four numbers."""
    wrong = F[:, 1:]
    m = F[:, 0] - wrong.max(1)
    mbar = m[tr].mean()
    dec = float(np.sum((m[te] - mbar) ** 2) / max(np.sum(m[te] ** 2), 1e-12))
    r_template = int(np.argmax(wrong[tr].mean(0)))
    agree = float(np.mean(np.argmax(wrong[te], 1) == r_template))
    worst = float(m[te].min() / m[te].mean()) if m[te].mean() > 0 else float("nan")
    return dict(defect_decisive=dec, runnerup_agree=agree, worst_margin=worst,
                test_acc=float(np.mean(m[te] > 0)), mean_margin=float(m[te].mean()))


def measure(run):
    import torch
    from representations import model_at, all_inputs
    from defect import twirl_index
    n = run["G"].n; idx = twirl_index(run["G"].table); x = all_inputs(n)
    out = {}
    for s in run["steps"]:
        with torch.no_grad(): L = model_at(run, s)(x).numpy().astype(np.float64)
        L = L - L.mean(1, keepdims=True); F = L[np.arange(n * n)[:, None], idx]
        d = decisive_stats(F, run["tr"], run["te"]); d["step"] = s
        for k, v in d.items(): out.setdefault(k, []).append(v)
    return {k: np.array(v) for k, v in out.items()}


def low_end(step, y, post):
    """Lowest value after grokking, the step it happens, and the end value."""
    if not post.any(): return (np.nan, np.nan, float(y[-1]))
    i = np.where(post)[0][np.argmin(y[post])]
    return (float(y[i]), int(step[i]), float(y[-1]))


def main():
    from representations import load_run
    from common import after_grokking
    dirs = [a for a in sys.argv[1:] if not a.startswith("--")]
    if not dirs: sys.exit(__doc__)
    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    rows, curves = [], []
    for d in dirs:
        run = load_run(os.path.basename(os.path.normpath(d))); name = run["name"]
        R = measure(run); np.savez(os.path.join(run["dir"], "decisive_defect.npz"), **R)
        s = R["step"]; post = after_grokking(s, run["metrics"])
        Dp = os.path.join(run["dir"], "defect.npz")
        full = np.interp(s, np.load(Dp)["step"], np.load(Dp)["defect_eq_test"]) if os.path.exists(Dp) else np.full(len(s), np.nan)
        rows.append(dict(run=name, full=low_end(s, full, post), dec=low_end(s, R["defect_decisive"], post),
                         agree=(float(R["runnerup_agree"][post].min()) if post.any() else np.nan, float(R["runnerup_agree"][-1])),
                         worst=(float(R["worst_margin"][post].min()) if post.any() else np.nan, float(R["worst_margin"][-1])),
                         acc=float(R["test_acc"][-1])))
        curves.append((name, s, R, full, post))
        print(f"{name}: full defect low {rows[-1]['full'][0]:.2f} -> end {rows[-1]['full'][2]:.2f};"
              f" decisive low {rows[-1]['dec'][0]:.3f} -> end {rows[-1]['dec'][2]:.3f}; worst margin end {rows[-1]['worst'][1]:.2f}")

    f2 = lambda v: "—" if v is None or (isinstance(v, float) and np.isnan(v)) else f"{v:.2f}"
    f3 = lambda v: "—" if np.isnan(v) else f"{v:.3f}"
    lines = ["# Q5: defect restricted to the deciding scores (src/q5_decisive_defect.py)", "",
             "Decisive margin = correct score minus runner-up score. Decisive defect = spread of that margin across held-out pairs, "
             "relative to its size (0 = same margin everywhere). All windows are after grokking (held-out acc >= 99%).", "",
             "| run | ordinary defect: lowest -> end | decisive defect: lowest -> end | runner-up matches shared pattern: min / end | worst margin / mean: min / end | held-out acc end |",
             "|---|---|---|---|---|---|"]
    for r in rows:
        lines.append(f"| {r['run']} | {f2(r['full'][0])} -> {f2(r['full'][2])} | {f3(r['dec'][0])} -> {f3(r['dec'][2])} | "
                     f"{f2(r['agree'][0])} / {f2(r['agree'][1])} | {f2(r['worst'][0])} / {f2(r['worst'][1])} | {r['acc']:.3f} |")
    open(os.path.join(ROOT, "notes", "q5-decisive-defect.md"), "w").write("\n".join(lines) + "\n"); print("\n".join(lines))

    k = len(curves); cols = min(k, 5)
    fig, ax = plt.subplots(1, cols, figsize=(4.2 * cols, 3.6), squeeze=False, sharey=True)
    for a, (name, s, R, full, post) in zip(ax.ravel(), curves):
        a.plot(s, R["test_acc"], c="#4caf3f", lw=1.6, label="held-out accuracy")
        a.plot(s, full, c="C3", lw=1.4, label="ordinary defect (all scores)")
        # the decisive quantities are only meaningful once pairs are answered correctly (margins near 0 blow them up)
        a.plot(s[post], R["defect_decisive"][post], c="C0", lw=1.8, label="decisive defect (correct vs runner-up)")
        a.plot(s[post], R["worst_margin"][post], c="#666666", lw=1.2, ls="--", label="worst margin / mean margin")
        a.axhline(0, c="0.5", lw=0.6)
        if post.any(): a.axvspan(s[post][0], s[-1], color="0.92", zorder=0)
        a.set_title(name, fontsize=9); a.set_xlabel("training step"); a.grid(alpha=0.3)
    ax[0, 0].set_ylim(-0.7, 1.15); ax[0, 0].set_ylabel("accuracy / defect / margin ratio")
    fig.legend(*ax[0, 0].get_legend_handles_labels(), loc="upper center", ncol=4, fontsize=8, frameon=False, bbox_to_anchor=(0.5, 0.94))
    fig.suptitle("Q5: after grokking (grey; held-out acc >= 99%), does the regrowing defect touch the scores that decide the answer?", fontsize=10)
    fig.tight_layout(rect=(0, 0, 1, 0.88)); out = os.path.join(ROOT, "figures", "q5_decisive_defect.png"); save_figure(fig, out, dpi=150)
    print("wrote", os.path.relpath(out, ROOT), "and notes/q5-decisive-defect.md")


if __name__ == "__main__":
    main()
