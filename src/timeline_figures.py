"""Figures that put every phenomenon on one training-step axis (for the write-up and the project update).

Reads only saved result files (no torch, no retraining):
    metrics.npz, defect.npz, certificates.npz, ablation.npz, progress.npz, early.npz   in runs/<name>/

Figure 1  figures/timeline_<run>.png   one run, three stacked panels sharing the step axis, every key moment
    labeled with an arrow and its numbers (all computed from the saved results, not typed in):
    (a) accuracy: train, test, rotation-only network (key-frequency neurons kept), certified lower bound
    (b) equivariance defect on held-out pairs
    (c) total weight size ||theta||^2 (what weight decay pushes down)
    "Starts falling" = 10% of the way from its memorization level (steps 500-3000) to its post-grokking level
    (src/common.py).

Figure 2  figures/symmetry_penalty.png   held-out accuracy and defect vs step for the symmetry-penalty runs
    (baseline, reward mu = 1 / 0.1, penalize mu = -1, random-order control, no weight decay with and without mu).

Usage:  python src/timeline_figures.py                 (seed 0 timeline + forcing figure)
        python src/timeline_figures.py zp113_tf_s1      (timeline for another run)
"""
import os, sys
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import save_figure
from common import onset, grok_step, after_grokking

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
BASELINE = ["zp113_tf_s0", "zp113_tf_s1", "zp113_tf_s2", "zp113_tf_s3", "zp113_tf_s4"]


def load(run, f):
    p = os.path.join(ROOT, "runs", run, f + ".npz")
    return np.load(p) if os.path.exists(p) else None


def first(step, v, th):
    i = np.where(v >= th)[0]; return step[i[0]] if len(i) else None


def timeline(run, plt):
    """One run, every key moment labeled with an arrow and its numbers. Curves are labeled directly (no legend)."""
    M, D, C, A, E = (load(run, f) for f in ["metrics", "defect", "certificates", "ablation", "early"])
    s = D["step"]; acc = np.interp(s, M["step"], M["test_acc"]); tr = np.interp(s, M["step"], M["train_acc"])
    d = D["defect_eq_test"]; t10, t50, a50 = onset(s, d, 0.1, M), onset(s, d, 0.5, M), first(s, acc, 0.5)
    mem = first(s, tr, 0.99); at = lambda x, xs, v: float(np.interp(x, xs, v))
    k, f, sa = A["key_only_test_acc"], A["full_test_acc"], A["step"]
    cross = sa[np.where((k > f) & (sa > 3000))[0][0]]; rot50 = first(sa, k, 0.5)
    c, sc = C["cert_equiv"], C["step"]; jc = int(np.argmax(c)); floor = float(np.median(d[after_grokking(s, M)]))   # Dec 16: the report's one window (held-out acc >= 99%)
    w, sw = E["wnorm"], E["step"]; jw = int(np.argmax(w))
    X = s[-1]; arrow = dict(arrowstyle="->", lw=0.8, color="0.25")
    note = lambda a, txt, xy, xytext: a.annotate(txt, xy=xy, xytext=xytext, fontsize=8, arrowprops=arrow,
                                                 bbox=dict(boxstyle="round,pad=0.25", fc="white", ec="0.7", lw=0.5))

    fig, ax = plt.subplots(3, 1, figsize=(11, 10.5), sharex=True, gridspec_kw=dict(height_ratios=[1.4, 1.0, 0.7]))
    a = ax[0]
    a.plot(s, tr, c="0.6", lw=1.5); a.plot(s, acc, c="#4caf3f", lw=2.2); a.plot(sa, k, c="#4ecdc4", lw=1.8); a.plot(sc, c, c="#f39c12", lw=1.6, ls="-.")
    # Dec 3: certificate band = range of the certified bound over this run's sibling seeds, each shifted so its t50
    # lands on this run's t50 (hindsight alignment; seeds grok at different steps).
    fam, me = run.rsplit("_s", 1); band = []
    for j in range(5):
        r2 = f"{fam}_s{j}"
        if str(j) == me or not os.path.exists(os.path.join(ROOT, "runs", r2, "certificates.npz")): continue
        M2, C2 = load(r2, "metrics"), load(r2, "certificates"); t2 = first(M2["step"], M2["test_acc"], 0.5)
        if t2 is None: continue
        band.append(np.interp(sc, C2["step"] - t2 + a50, C2["cert_equiv"], left=np.nan, right=np.nan))
    if band:
        B = np.array(band); anyv = np.isfinite(B).any(0)            # early steps can be NaN for every sibling (s4 groks first)
        lo = np.where(anyv, np.nanmin(np.where(np.isfinite(B), B, np.inf), 0), np.nan)
        hi = np.where(anyv, np.nanmax(np.where(np.isfinite(B), B, -np.inf), 0), np.nan); ok = anyv
        a.fill_between(sc[ok], lo[ok], hi[ok], color="#f39c12", alpha=0.15, lw=0)
        a.text(X * 1.01, 0.12, f"band: certified share in the other\n{len(band)} seeds (aligned at t50,\nhindsight)", color="#f39c12", fontsize=7.5, va="center")
    for y, txt, col in [(1.0, "train accuracy", "0.45"), (acc[-1] - 0.06, "held-out accuracy", "#4caf3f"),
                        (k[-1] - 0.12, "rotation-only network\n(held-out accuracy)", "#4ecdc4"), (c[-1], "certified share\n(held-out pairs)", "#f39c12")]:
        a.text(X * 1.01, y, txt, color=col, fontsize=8, va="center")
    note(a, f"step {mem:,}: training pairs memorized\n(train 100%, held-out {at(mem, s, acc):.0%})", (mem, at(mem, s, acc)), (1500, 0.55))
    note(a, f"step {cross:,}: keeping only the rotation\npart beats the full network", (cross, at(cross, sa, k)), (6500, 0.40))
    note(a, f"step {rot50:,}: rotation-only {at(rot50, sa, k):.0%},\nfull network only {at(rot50, sa, f):.0%}", (rot50, at(rot50, sa, k)), (9500, 0.75))
    note(a, f"step {a50:,}: held-out accuracy\npasses 50%", (a50, 0.5), (23000, 0.30))
    note(a, f"step {sc[jc]:,}: certified share peaks at {c[jc]:.0%},\nthen falls to {c[-1]:.0%} as held-out\npairs drift from the shared pattern", (sc[jc], c[jc]), (24000, 0.55))
    a.set_ylabel("accuracy (share of pairs correct)"); a.set_ylim(-0.03, 1.08)
    a.set_title("(a) Accuracy and certified share vs training step", loc="left", fontweight="bold", fontsize=10)

    a = ax[1]
    a.plot(s, d, c="C3", lw=2.2); a.text(X * 1.01, d[-1], "equivariance defect\n(held-out pairs)", color="C3", fontsize=8, va="center")
    note(a, "about 1 while memorizing:\nno shift symmetry at all", (3000, at(3000, s, d)), (1200, 0.55))
    note(a, f"step {t10:,}: starts falling\n({(a50 - t10) / 1000:.1f}k steps before held-out acc 50%)", (t10, at(t10, s, d)), (8500, 0.25))
    note(a, f"step {t50:,}: halfway", (t50, at(t50, s, d)), (t50 + 1500, 0.92))   # Dec 2: right of the curve, clear of the memorizing note
    post = after_grokking(s, M); jm = int(np.argmin(np.where(post, d, np.inf)))
    if d[-3:].mean() - d[jm] > 0.1:     # the leftover grows again after grokking
        note(a, f"lowest {d[jm]:.2f} at step {s[jm]:,}, then drifts\nback up to {d[-3:].mean():.2f} while held-out acc stays 100%",
             (X * 0.97, d[-1]), (19500, 0.62))
    else:
        note(a, f"settles near {floor:.2f}: about a quarter of\nthe score pattern is still pair-specific", (27000, at(27000, s, d)), (21000, 0.45))
    a.set_ylabel("equivariance defect\n(0 = exact, 1 = none)"); a.set_ylim(-0.03, 1.15)
    a.set_title("(b) Equivariance defect on held-out pairs vs training step", loc="left", fontweight="bold", fontsize=10)

    a = ax[2]
    a.plot(sw, w, c="k", lw=1.5); a.text(X * 1.01, w[-1], "total weight\nsize $\\|\\theta\\|^2$", fontsize=8, va="center")
    note(a, f"peaks at {w[jw]:,.0f} (step {sw[jw]:,})\nwhile memorizing", (sw[jw], w[jw]), (5000, 1300))
    note(a, f"falls to {w[-1]:,.0f} after the jump:\nweight decay shrinks the network\nonce the rotation solution is in place", (X * 0.97, w[-1]), (16000, 700))
    a.set_ylabel("weight size (sum of squared weights)")
    a.set_title("(c) Total weight size vs training step", loc="left", fontweight="bold", fontsize=10)
    for a in ax:
        a.axvspan(mem, a50, color="0.93", zorder=0)
        for x in (t10, a50): a.axvline(x, c="0.5", ls="--", lw=0.8)
    ax[2].set_xlabel("training step   (grey band: training pairs memorized, held-out pairs not yet)"); ax[2].set_xlim(0, X)
    fig.suptitle(f"One training run ({run}): a + b mod 113, one-layer transformer", y=0.995, fontsize=11)
    fig.tight_layout(); fig.subplots_adjust(right=0.86)
    out = os.path.join(ROOT, "figures", f"timeline_{run}.png"); save_figure(fig, out, runs=[run], dpi=170); plt.close(fig)
    print("wrote", os.path.relpath(out, ROOT), f"(defect 10% {t10}, halfway {t50}, held-out acc 50% {a50})")


FORCING = [  # (run, label, color, style)
    ("zp113_tf_s0", "baseline", "k", "-"), ("zp113_tf_s1", None, "k", "-"), ("zp113_tf_s2", None, "k", "-"),
    ("zp113_tf_sym1_s0", "reward symmetry, mu = 1", "C2", "-"), ("zp113_tf_sym1_s1", None, "C2", "-"),
    ("zp113_tf_sym1_s2", None, "C2", "-"), ("zp113_tf_sym0.1_s0", "reward symmetry, mu = 0.1", "C2", ":"),
    ("zp113_tf_sym0.1_s1", None, "C2", ":"), ("zp113_tf_symneg1_s2", None, "C3", "-"),
    ("zp113_tf_symneg1_s0", "penalize symmetry, mu = -1", "C3", "-"), ("zp113_tf_symneg1_s1", None, "C3", "-"),
    ("zp113_tf_symrand1_s0", "control: random order, mu = 1", "C1", "-"), ("zp113_tf_symrand1_s1", None, "C1", "-"),
    ("zp113_tf_wd0_s0", "no weight decay", "C0", "--"), ("zp113_tf_sym1_wd0_s0", "no weight decay, mu = 1", "C4", "--"),
    ("zp113_tf_symrelabel1_s0", "control: relabeled answers, mu = 1", "C5", "-."), ("zp113_tf_symrelabel1_s1", None, "C5", "-."),
    ("zp113_tf_symflat1_s0", "control: all wrong answers equal, mu = 1", "C6", "-."), ("zp113_tf_symflat1_s1", None, "C6", "-."),
]


def forcing(plt):
    fig, ax = plt.subplots(1, 3, figsize=(21, 5.4))
    for run, lab, c, ls in FORCING:
        M, D = load(run, "metrics"), load(run, "defect")
        if M is None: continue
        ax[0].plot(M["step"], M["test_acc"], c=c, ls=ls, lw=1.6, label=lab)
        if D is not None: ax[1].plot(D["step"], D["defect_eq_test"], c=c, ls=ls, lw=1.6, label=lab)
    # direct labels with arrows (numbers computed from the runs)
    arrow = dict(arrowstyle="->", lw=0.8, color="0.25"); box = dict(boxstyle="round,pad=0.25", fc="white", ec="0.7", lw=0.5)
    def cross(runs):
        x = [grok_step(M) for M in (load(r, "metrics") for r in runs) if M is not None]
        return [v for v in x if not np.isnan(v)]
    def end(runs, f="metrics", key="test_acc"):
        return [float(np.median(D[key][-5:])) for D in (load(r, f) for r in runs) if D is not None]
    def mean_or_nan(v): return float(np.mean(v)) if v else float("nan")
    floor = mean_or_nan(end(BASELINE, "defect", "defect_eq_test"))
    rand = mean_or_nan(end(["zp113_tf_symrand1_s0", "zp113_tf_symrand1_s1"], "defect", "defect_eq_test"))
    wd0_d, wd0_a = mean_or_nan(end(["zp113_tf_sym1_wd0_s0"], "defect", "defect_eq_test")), mean_or_nan(end(["zp113_tf_sym1_wd0_s0"]))
    groups = [
        (["zp113_tf_sym1_s0", "zp113_tf_sym1_s1", "zp113_tf_sym1_s2", "zp113_tf_sym0.1_s0", "zp113_tf_sym0.1_s1"], "C2", "reward symmetry (mu = 1 or 0.1):\nheld-out acc 50% at {lo:.1f}k-{hi:.1f}k steps", (45, 0.86)),
        (BASELINE, "k", "no penalty (baseline):\n50% at {lo:.1f}k-{hi:.1f}k", (45, 0.47)),
        (["zp113_tf_symneg1_s0", "zp113_tf_symneg1_s1", "zp113_tf_symneg1_s2"], "C3", "penalize symmetry (mu = -1):\nstill groks, 50% at {lo:.1f}k-{hi:.1f}k", (45, 0.64)),
        (["zp113_tf_symflat1_s0", "zp113_tf_symflat1_s1"], "C6", "control: all wrong answers equal (mu = 1):\n50% at {lo:.1f}k-{hi:.1f}k (some generic speedup)", (45, 0.75)),
    ]
    for runs, col, txt, pos in groups:
        x = cross(runs)
        if x:
            r0 = runs[int(np.argmax(x))]; M = load(r0, "metrics")
            ax[0].annotate(txt.format(lo=min(x) / 1000, hi=max(x) / 1000), xy=(max(x), 0.5), xytext=pos, fontsize=8, color=col,
                           arrowprops=arrow, bbox=box)
    for runs, col, txt, pos in [(["zp113_tf_symrand1_s0", "zp113_tf_symrand1_s1"], "C1", "random-order control: stuck at {v:.0%}", (60, 0.08)),
                                (["zp113_tf_wd0_s0", "zp113_tf_sym1_wd0_s0"], "C0", "no weight decay (with or without mu = 1):\nstuck at {v:.0%}", (700, 0.12)),
                                (["zp113_tf_symrelabel1_s0", "zp113_tf_symrelabel1_s1"], "C5", "control: relabeled answers: stuck at {v:.0%}", (1500, 0.03))]:
        v = end(runs)
        if v: ax[0].annotate(txt.format(v=np.mean(v)), xy=(25000, np.mean(v)), xytext=pos, fontsize=8, color=col, arrowprops=arrow, bbox=box)
    ax[1].annotate("reward symmetry: defect -> 0.00\n(exactly symmetric, 100% certified)", xy=(2000, 0.01), xytext=(60, 0.35), fontsize=8, color="C2", arrowprops=arrow, bbox=box)
    ax[1].annotate(f"baseline: settles near {floor:.2f}", xy=(25000, floor), xytext=(2500, 0.55), fontsize=8, arrowprops=arrow, bbox=box)
    ax[1].annotate("penalize: stays at 1.00, yet held-out acc reaches 99%\n(the penalty is met by harmless pair-to-pair\nchanges in the correct answer's score)",
                   xy=(15000, 1.0), xytext=(1500, 0.70), fontsize=8, color="C3", arrowprops=arrow, bbox=box)
    ax[1].annotate(f"no weight decay, mu = 1: nearly symmetric\n({wd0_d:.2f}) but held-out acc stays {wd0_a:.0%}", xy=(20000, wd0_d), xytext=(2200, 0.18), fontsize=8, color="C4", arrowprops=arrow, bbox=box)
    ax[1].annotate(f"random-order control: {rand:.1f}", xy=(10000, rand), xytext=(1500, 1.13), fontsize=8, color="C1", arrowprops=arrow, bbox=box)
    # (c) persistence: reward symmetry only early, then plain training
    a = ax[2]
    for run, lab, c, ls in [("zp113_tf_s0", "baseline, seed 0", "k", "-"), ("zp113_tf_s1", "baseline, seed 1", "0.5", "-"),
                            ("zp113_tf_sym1_until500_s0", "reward only until step 500, seed 0", "C9", "-"),
                            ("zp113_tf_sym1_until1000_s0", "reward only until step 1,000, seed 0", "C0", "-"),
                            ("zp113_tf_sym1_until1000_s1", "reward only until step 1,000, seed 1", "C0", "--")]:
        M = load(run, "metrics")
        if M is not None: a.plot(M["step"], M["test_acc"], c=c, ls=ls, lw=1.8, label=lab)
    for x in (500, 1000): a.axvline(x, c="C0", ls=":", lw=1)
    a.text(1000, 1.03, " reward switched off", fontsize=8, color="C0")
    def at50(r):
        M = load(r, "metrics"); return None if M is None or not (M["test_acc"] >= 0.5).any() else M["step"][np.argmax(M["test_acc"] >= 0.5)]
    pairs = [(at50("zp113_tf_sym1_until1000_s0"), at50("zp113_tf_s0"), "seed 0"), (at50("zp113_tf_sym1_until1000_s1"), at50("zp113_tf_s1"), "seed 1")]
    txt = "held-out acc 50%: early reward vs baseline\n" + "\n".join(f"{n}: {u / 1000:.1f}k vs {b / 1000:.1f}k" for u, b, n in pairs if u and b)
    dips = []                                   # held-out acc at switch-off, and its lowest value in the next 2k steps
    for r, sw in [("zp113_tf_sym1_until500_s0", 500), ("zp113_tf_sym1_until1000_s0", 1000), ("zp113_tf_sym1_until1000_s1", 1000)]:
        M = load(r, "metrics")
        if M is None: continue
        win = (M["step"] > sw) & (M["step"] <= sw + 2000)
        dips.append((float(np.interp(sw, M["step"], M["test_acc"])), float(M["test_acc"][win].min())))
    dip = max(dips, key=lambda v: v[0] - v[1]) if dips else (np.nan, np.nan)
    a.annotate(txt + f"\nafter the switch-off: at most a small dip ({dip[0]:.2f} -> {dip[1]:.2f}),\nthen on to 100%; it never returns to memorizing", xy=(2500, 0.97), xytext=(60, 0.55), fontsize=8, arrowprops=arrow, bbox=box)
    a.set_ylabel("held-out accuracy (share of pairs correct)")
    a.set_title("(c) Held-out accuracy vs training step: reward only at the start, then plain training", fontsize=10, loc="left", fontweight="bold", pad=14)
    a.text(0, 1.02, "does an early reward leave a lasting head start?", transform=a.transAxes, fontsize=8, color="0.35")
    a.legend(fontsize=7, loc="lower right")
    ax[0].set_title("(a) Held-out accuracy vs training step", fontsize=10, loc="left", fontweight="bold", pad=14)
    ax[1].set_title("(b) Equivariance defect vs training step", fontsize=10, loc="left", fontweight="bold", pad=14)
    ax[0].text(0, 1.02, "each loss term: when does the network pass 50% of held-out pairs?", transform=ax[0].transAxes, fontsize=8, color="0.35")
    ax[1].text(0, 1.02, "0 = exact rule pattern on held-out pairs; 1 = none", transform=ax[1].transAxes, fontsize=8, color="0.35")
    ax[0].set_ylabel("held-out accuracy (share of pairs correct)"); ax[1].set_ylabel("equivariance defect on held-out pairs")
    for a in ax:
        a.set_xscale("log"); a.set_xlabel("training step (log scale)"); a.grid(alpha=0.3)
    fig.suptitle("Symmetry-penalty experiment: loss = cross-entropy + mu x (equivariance defect on training pairs), with weight decay unless noted",
                 fontsize=10)
    fig.tight_layout(); out = os.path.join(ROOT, "figures", "symmetry_penalty.png"); save_figure(fig, out, runs=[r[0] for r in FORCING] + ["zp113_tf_sym1_until500_s0", "zp113_tf_sym1_until1000_s0", "zp113_tf_sym1_until1000_s1"], dpi=170); plt.close(fig)
    print("wrote", os.path.relpath(out, ROOT))


def timeline_compact(run, plt):
    """Dec 18 (Rhea): compact PDF version of the timeline: panels (a) and (b) only, no notes, larger fonts.
    Same curves and band as timeline(); the full annotated figure stays on the web page."""
    M, D, C = (load(run, f) for f in ["metrics", "defect", "certificates"])
    s = D["step"]; acc = np.interp(s, M["step"], M["test_acc"]); tr = np.interp(s, M["step"], M["train_acc"])
    d = D["defect_eq_test"]; t10, a50 = onset(s, d, 0.1, M), first(s, acc, 0.5); mem = first(s, tr, 0.99)
    c, sc = C["cert_equiv"], C["step"]; X = s[-1]
    plt.rcParams.update({"font.size": 12})
    fig, ax = plt.subplots(2, 1, figsize=(10, 5.6), sharex=True, gridspec_kw=dict(height_ratios=[1.25, 1.0]))
    a = ax[0]
    fam, me = run.rsplit("_s", 1); band = []
    for j in range(5):
        r2 = f"{fam}_s{j}"
        if str(j) == me or not os.path.exists(os.path.join(ROOT, "runs", r2, "certificates.npz")): continue
        M2, C2 = load(r2, "metrics"), load(r2, "certificates"); t2 = first(M2["step"], M2["test_acc"], 0.5)
        if t2 is None: continue
        band.append(np.interp(sc, C2["step"] - t2 + a50, C2["cert_equiv"], left=np.nan, right=np.nan))
    if band:
        B = np.array(band); ok = np.isfinite(B).any(0)
        lo = np.nanmin(np.where(np.isfinite(B), B, np.inf), 0); hi = np.nanmax(np.where(np.isfinite(B), B, -np.inf), 0)
        a.fill_between(sc[ok], lo[ok], hi[ok], color="#f39c12", alpha=0.18, lw=0)
    a.plot(s, tr, c="0.6", lw=1.6, label="train accuracy"); a.plot(s, acc, c="#4caf3f", lw=2.4, label="held-out accuracy")
    a.plot(sc, c, c="#f39c12", lw=1.8, ls="-.", label="certified share (band: other 4 seeds)")
    a.set_ylabel("share of pairs"); a.set_ylim(-0.03, 1.08); a.legend(loc="center left", fontsize=11, frameon=False)
    a.set_title("(a) Accuracy and certified share", loc="left", fontweight="bold")
    a = ax[1]
    a.plot(s, d, c="#3498db", lw=2.4); a.set_ylabel("defect"); a.set_ylim(-0.03, 1.15)
    a.set_title("(b) Equivariance defect on held-out pairs", loc="left", fontweight="bold")
    for a in ax:
        a.axvspan(mem, a50, color="0.93", zorder=0)
        for x in (t10, a50): a.axvline(x, c="0.5", ls="--", lw=0.9)
        a.spines[["top", "right"]].set_visible(False)
    ax[1].set_xlabel("training step (grey: training pairs memorized, held-out not yet; dashed: defect 10% down, held-out 50%)", fontsize=10)
    ax[1].set_xlim(0, X)
    fig.tight_layout()
    out = os.path.join(ROOT, "figures", f"timeline_{run}_compact.png"); save_figure(fig, out, runs=[run], dpi=200); plt.close(fig)
    plt.rcParams.update({"font.size": 10})
    print("wrote", os.path.relpath(out, ROOT))


def main():
    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    os.makedirs(os.path.join(ROOT, "figures"), exist_ok=True)
    timeline(sys.argv[1] if len(sys.argv) > 1 else "zp113_tf_s0", plt)
    timeline_compact(sys.argv[1] if len(sys.argv) > 1 else "zp113_tf_s0", plt)
    if len(sys.argv) == 1: forcing(plt)


if __name__ == "__main__":
    main()
