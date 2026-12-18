"""Per-example trajectories (README TODO: "per-example trajectory analysis (Toneva / data maps) from trajectories.npz").

train.py saves every pair's margin (correct score - best wrong score) at every checkpoint. A pair is "right" when its
margin is > 0. Numpy only. For each run:
  learned for good   the first checkpoint from which the pair stays right until the end of training
  forgetting event   a pair that was right at one checkpoint and wrong at the next (Toneva et al. 2019)
Test pairs are split as in src/swap_split.py: swap trained ((b, a) is a training pair, so commutativity can answer it),
swap held out (the real test of generalization), diagonal (a = b).
Questions:
  1. How spread out in time is generalization, pair by pair? (10% / 50% / 90% of swap-held-out pairs learned for good)
  2. Are the pairs learned last the ones that end with the smallest margins (the near-flipping pairs of question 5)?
  3. Does a pair's difficulty depend on how much training data touches it (training pairs sharing its a, its b, its answer)?
  4. Is difficulty a property of the pair, or of the run? (rank correlation of learned-for-good step between seeds, on
     pairs that are swap-held-out held-out pairs in both)
  5. After grokking (held-out accuracy >= 99%), how many held-out pairs are ever wrong again, and how often?

Usage:  python src/trajectory_analysis.py runs/zp113_tf_s0 runs/zp113_tf_s1 runs/zp113_tf_s2 runs/zp113_tf_s3 runs/zp113_tf_s4
Writes notes/trajectories.md and figures/trajectories.png
"""
import json, os, sys
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import save_figure, grok_step, after_grokking
from groups import make_group
from swap_split import swap_groups

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")


def ranks(x):
    """Average ranks (ties share a rank)."""
    x = np.asarray(x, float); order = np.argsort(x, kind="stable"); r = np.empty(len(x)); r[order] = np.arange(len(x))
    _, inv, cnt = np.unique(x, return_inverse=True, return_counts=True)
    return (np.bincount(inv, r) / cnt)[inv]


def spearman(x, y):
    ok = ~(np.isnan(x) | np.isnan(y))
    if ok.sum() < 10 or np.ptp(x[ok]) == 0 or np.ptp(y[ok]) == 0: return np.nan
    return float(np.corrcoef(ranks(x[ok]), ranks(y[ok]))[0, 1])


def learned_for_good(step, right):
    """right (T, N) bool. Step of the first checkpoint from which each pair stays right; nan if wrong at the end."""
    T = right.shape[0]
    last_wrong = np.where((~right).any(0), T - 1 - np.argmax(~right[::-1], 0), -1)     # index of the last wrong checkpoint
    out = np.full(right.shape[1], np.nan); ok = last_wrong < T - 1
    out[ok] = step[last_wrong[ok] + 1]
    return out


def analyze(d):
    name = os.path.basename(os.path.normpath(d)); cfg = json.load(open(os.path.join(d, "config.json")))
    G = make_group(cfg.get("group", "zp"), cfg.get("p", 113)); n = G.n
    T = np.load(os.path.join(d, "trajectories.npz")); M = np.load(os.path.join(d, "metrics.npz")); S = np.load(os.path.join(d, "split.npz"))
    step, tr, te = T["step"], S["idx_train"], S["idx_test"]
    right = T["margin_test"] > 0; right_tr = T["margin_train"] > 0
    pos = {int(p): i for i, p in enumerate(te)}
    grp = {k: np.array([pos[int(p)] for p in v], int) for k, v in swap_groups(n, tr, te).items()}
    lfg = learned_for_good(step, right); t50 = grok_step(M)
    forget = right[:-1] & ~right[1:]                                   # (T-1, N): right at t, wrong at t+1
    post = after_grokking(step, M)
    held = grp["swap held out"]
    q = lambda v, f: float(np.nanquantile(v, f)) if np.isfinite(v).any() else np.nan
    a, b = np.divmod(te, n); atr, btr = np.divmod(tr, n)
    support = np.bincount(atr, minlength=n)[a] + np.bincount(btr, minlength=n)[b]      # training pairs sharing a or b
    same_answer = np.bincount(G.table.ravel()[tr], minlength=n)[G.table.ravel()[te]]   # training pairs with the same answer
    final = T["margin_test"][-1]
    low = held[final[held] <= np.quantile(final[held], 0.01)]                          # 1% smallest final margins
    pct = ranks(np.where(np.isnan(lfg[held]), np.inf, lfg[held])) / max(len(held) - 1, 1)
    wrong_post = (~right[post]).any(0) if post.any() else np.zeros(right.shape[1], bool)
    return dict(name=name, step=step, t50=t50, lfg=lfg, te=te, grp=grp, right=right, forget=forget, final=final,
                q_held=[q(lfg[held], f) for f in (0.1, 0.5, 0.9)], q_swap=[q(lfg[grp["swap trained"]], f) for f in (0.1, 0.5, 0.9)],
                never=int(np.isnan(lfg[held]).sum()), n_held=len(held),
                rho_margin=spearman(lfg[held], final[held]), rho_support=spearman(lfg[held], support[held].astype(float)),
                rho_answer=spearman(lfg[held], same_answer[held].astype(float)),
                low_pct=float(np.median(pct[np.isin(held, low)])),
                post_pairs=int(wrong_post.sum()), post_events=int(forget[post[1:]].sum()) if post.any() else 0,
                forget_events=int(forget.sum()), forget_pairs=int(forget.any(0).sum()),
                train_forget_events=int((right_tr[:-1] & ~right_tr[1:]).sum()), train_forget_pairs=int((right_tr[:-1] & ~right_tr[1:]).any(0).sum()),
                n_train=right_tr.shape[1], n_test=right.shape[1])


def main():
    dirs = [a for a in sys.argv[1:] if not a.startswith("--")]
    if not dirs: sys.exit(__doc__)
    R = [analyze(d) for d in dirs]
    k = lambda v: "never" if np.isnan(v) else f"{v / 1000:.1f}k"
    f2 = lambda v: "—" if np.isnan(v) else f"{v:+.2f}"
    L = ["# Per-example trajectories (src/trajectory_analysis.py)", "",
         "A pair is right when its margin (correct score - best wrong score) is > 0. Learned for good = first checkpoint "
         "from which it stays right. Swap held out = held-out pairs whose swap (b, a) is also a held-out pair.", "",
         "## 1. When each kind of held-out pair is learned for good (10% / 50% / 90% of pairs)", "",
         "| run | held-out acc 50% | swap trained | swap held out | spread of swap held out (90% - 10%) | swap-held-out pairs wrong at the end |", "|---|---|---|---|---|---|"]
    for r in R:
        L.append(f"| {r['name']} | {k(r['t50'])} | " + " / ".join(k(v) for v in r["q_swap"]) + " | " + " / ".join(k(v) for v in r["q_held"])
                 + f" | {k(r['q_held'][2] - r['q_held'][0])} | {r['never']} of {r['n_held']} |")
    L += ["", "## 2-3. What predicts a late-learned pair (swap-held-out pairs; Spearman rank correlation with the learned-for-good step)", "",
          "| run | final margin | training pairs sharing its a or b | training pairs with the same answer | where the 1% smallest final margins sit in the learning order (0 = first, 1 = last; median) |", "|---|---|---|---|---|"]
    for r in R:
        L.append(f"| {r['name']} | {f2(r['rho_margin'])} | {f2(r['rho_support'])} | {f2(r['rho_answer'])} | {r['low_pct']:.2f} |")
    L += ["", "## 4. Is difficulty a property of the pair? (rank correlation of learned-for-good step between two runs, on pairs that are swap-held-out held-out pairs in both)", ""]
    cross = []
    for i in range(len(R)):
        for j in range(i + 1, len(R)):
            hi, hj = R[i]["te"][R[i]["grp"]["swap held out"]], R[j]["te"][R[j]["grp"]["swap held out"]]
            both = np.intersect1d(hi, hj)
            pi = {int(p): v for p, v in zip(R[i]["te"], R[i]["lfg"])}; pj = {int(p): v for p, v in zip(R[j]["te"], R[j]["lfg"])}
            rho = spearman(np.array([pi[int(p)] for p in both]), np.array([pj[int(p)] for p in both]))
            cross.append(rho); L.append(f"- {R[i]['name']} vs {R[j]['name']}: {f2(rho)} ({len(both)} shared pairs)")
    if cross: L.append(f"- mean over {len(cross)} pairs of runs: {f2(float(np.nanmean(cross)))}")
    L += ["", "## 5. Forgetting events", "",
          "| run | held-out pairs ever forgotten (events) | held-out pairs wrong at some checkpoint after grokking (forgetting events after grokking) | training pairs ever forgotten (events) |", "|---|---|---|---|"]
    for r in R:
        L.append(f"| {r['name']} | {r['forget_pairs']} of {r['n_test']} ({r['forget_events']}) | {r['post_pairs']} ({r['post_events']}) | "
                 f"{r['train_forget_pairs']} of {r['n_train']} ({r['train_forget_events']}) |")
    open(os.path.join(ROOT, "notes", "trajectories.md"), "w").write("\n".join(L) + "\n"); print("\n".join(L))

    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False})
    fig, ax = plt.subplots(1, 3, figsize=(17, 4.8))
    for j, r in enumerate(R):
        c = f"C{j}"; lab = r["name"]; x = (r["step"] - r["t50"]) / 1000
        for g, ls in (("swap held out", "-"), ("swap trained", ":")):
            v = r["lfg"][r["grp"][g]]
            ax[0].plot(x, [(v <= s).mean() for s in r["step"]], c=c, ls=ls, lw=1.6, label=lab if ls == "-" else None)
        held = r["grp"]["swap held out"]; v = r["lfg"][held]; okk = ~np.isnan(v)
        fin = r["final"][held] / np.median(r["final"][held])          # one point per checkpoint with at least 30 pairs
        pts = [((s - r["t50"]) / 1000, np.median(fin[okk & (v == s)])) for s in np.unique(v[okk]) if (v == s).sum() >= 30]
        ax[1].plot(*zip(*pts), c=c, lw=1.6, marker="o", ms=3)
        ax[2].plot(x[1:], np.maximum(r["forget"].sum(1), 0.5), c=c, lw=1.2)
    ax[0].plot([], [], c="k", ls=":", label="dotted: swap trained"); ax[0].axvline(0, c="0.5", lw=0.8)
    ax[0].set_xlim(-22, 6); ax[0].set_xlabel("steps relative to held-out acc = 50% (thousands)"); ax[0].set_ylabel("share of held-out pairs learned for good")
    ax[0].set_title("(a) when pairs are learned for good", loc="left"); ax[0].legend(fontsize=7.5); ax[0].grid(alpha=0.3)
    ax[1].axvline(0, c="0.5", lw=0.8); ax[1].set_xlabel("when the pair was learned for good, relative to held-out acc = 50% (thousands of steps)")
    ax[1].set_ylabel("median final margin / overall median\n(swap-held-out pairs; checkpoints with >= 30 pairs)")
    ax[1].set_title("(b) do late-learned pairs end with smaller margins?", loc="left"); ax[1].grid(alpha=0.3)
    ax[2].axvline(0, c="0.5", lw=0.8); ax[2].set_yscale("log"); ax[2].set_xlim(-22, 12)
    ax[2].set_xlabel("steps relative to held-out acc = 50% (thousands)"); ax[2].set_ylabel("held-out pairs forgotten at this checkpoint (0 drawn as 0.5)")
    ax[2].set_title("(c) forgetting events over time", loc="left"); ax[2].grid(alpha=0.3)
    fig.suptitle("Per-example trajectories: addition mod 113, 1-layer transformer, 30% of pairs for training. One color per run.", x=0.01, ha="left", fontsize=10.5)
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    out = os.path.join(ROOT, "figures", "trajectories.png"); save_figure(fig, out, dpi=160)
    print("wrote", os.path.relpath(out, ROOT), "and notes/trajectories.md")


if __name__ == "__main__":
    main()
