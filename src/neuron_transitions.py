"""Neuron-by-neuron bucket changes over training: which neuron moved from which bucket to which, and when.

Every neuron at every checkpoint gets one label (same rule as src/weights_figure.py):
    silent        at that checkpoint, outputs exactly zero on every input pair (a "dead" ReLU). This is per
                  checkpoint: a neuron can go silent and come back later, because the layers feeding it keep changing
    mixed         no single frequency explains >= --tuned (default 50%) of its activity. This is NOT "initialized the
                  same": random initial weights give activity spread over all frequencies, so almost every neuron starts
                  mixed; memorization and neurons combining two frequencies are also mixed.
    k = 5, 18 ... the one frequency that explains >= 50% of its activity  (a "clock" neuron for that frequency)

Outputs
  figures/neuron_transitions_<run>.png
    (a) every neuron (rows) x training step (columns), colored by its bucket; rows grouped by final bucket and
        ordered by when the neuron first became tuned. Reading a row left to right = that neuron's history.
    (b) bucket sizes over training (stacked), one band per frequency, plus mixed and silent
    (c) from -> to table between two moments (default: memorized -> end; also printed for held-out acc 50% -> end)
  notes/neuron-transitions-<run>.md
    * every kind of move, counted over all consecutive checkpoints, most common first
      (e.g. "mixed -> k=18: 97 moves, first at step 17,9xx, last at 21,2xx")
    * per frequency: when it gained its first 5 neurons, its peak size and when, its final size (frequencies that
      grew and then died out show up here)
    * from -> to tables between the key moments (start, memorized, held-out acc 50%, end)
  runs/<run>/neuron_labels.npz      step, label (checkpoints x neurons; -1 silent, 0 mixed, k frequency), share

Usage:  python src/neuron_transitions.py zp113_tf_s0          (--n_ckpts 80 for finer time resolution)
"""
import argparse, os, sys
from collections import Counter, defaultdict
import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import save_figure
from representations import load_run, model_at, all_inputs, key_checkpoints
from weights_figure import freq_masks, neuron_freq_power

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")


def name(l):
    return "silent" if l == -1 else "mixed" if l == 0 else f"k={l}"


def labels_at(run, step, masks, x, tuned):
    m = model_at(run, step)
    with torch.no_grad(): _, h = m(x, return_hidden=True)
    per, tot = neuron_freq_power(h["neurons"].numpy().astype(np.float64), run["G"].n, masks)
    alive = tot > 1e-9 * max(tot.max(), 1e-30); share = np.where(alive, per.max(0) / np.maximum(tot, 1e-30), 0)
    lab = np.where(~alive, -1, np.where(share >= tuned, per.argmax(0) + 1, 0))
    # memorization test (direct logit attribution): how much does each neuron push the CORRECT answer's score up, on
    # training pairs vs held-out pairs? A rule-following neuron helps both alike; a memorizing neuron helps training pairs
    # only. (Activation size alone cannot tell: every number appears in both sets, so a neuron cannot simply fire more
    # on training pairs - memorization lives in which answers it pushes.)
    Hn = h["neurons"].numpy().astype(np.float64)                                   # (pairs, m)
    W_U = m.unembed.weight.detach().numpy().astype(np.float64)                     # (answers, d)
    if hasattr(m, "mlp_out"):
        W_out = (m.more_blocks[-1].mlp_out if len(getattr(m, "more_blocks", [])) else m.mlp_out).weight.detach().numpy().astype(np.float64)
        Wn = W_U @ W_out                                                           # (answers, m): neuron -> answer scores
    else:
        Wn = W_U                                                                   # MLP: neurons feed the readout directly
    Wn = Wn - Wn.mean(0, keepdims=True)                                            # only relative scores matter
    labels = run["G"].table.ravel()
    contrib = Hn * Wn[labels].astype(np.float64)                                   # (pairs, m): push on the correct answer
    tr = run["tr"]; te = run["te"]
    gap = contrib[tr].mean(0) - contrib[te].mean(0)
    rng = np.random.default_rng(0); null = []
    for _ in range(50):
        perm = rng.permutation(len(labels)); null.append(contrib[perm[:len(tr)]].mean(0) - contrib[perm[len(tr):]].mean(0))
    null = np.array(null); z = (gap - null.mean(0)) / np.maximum(null.std(0), 1e-12)
    share_tr = contrib[tr].mean(0) / np.maximum(np.abs(contrib).mean(0), 1e-30)     # >0 = helps on training pairs
    return lab, share, share_tr, np.where(alive, z, 0.0)


def table(a, b, la, lb):
    """from -> to counts between label vectors a and b."""
    C = Counter(zip(a.tolist(), b.tolist())); rows = sorted(set(a.tolist())); cols = sorted(set(b.tolist()))
    out = [f"| from ↓ / to → ({lb}) | " + " | ".join(name(c) for c in cols) + " | total |", "|---" * (len(cols) + 2) + "|"]
    for r in rows:
        out.append(f"| **{name(r)}** ({la}) | " + " | ".join(str(C.get((r, c), "")) for c in cols) + f" | {sum(C.get((r, c), 0) for c in cols)} |")
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("run"); ap.add_argument("--n_ckpts", type=int, default=60); ap.add_argument("--tuned", type=float, default=0.5)
    a = ap.parse_args()
    run = load_run(a.run); p = run["G"].n
    if run["cfg"].get("group", "zp") != "zp": sys.exit("Z_p runs only")
    S = run["steps"]; keys = key_checkpoints(run)
    pick = sorted(set([S[i] for i in np.unique(np.linspace(0, len(S) - 1, a.n_ckpts).round().astype(int))] + [s for _, s in keys]))
    masks = freq_masks(p); x = all_inputs(p); L, SH, TR, Z = [], [], [], []
    for s in pick:
        lab, sh, trs, z = labels_at(run, s, masks, x, a.tuned); L.append(lab); SH.append(sh); TR.append(trs); Z.append(z)
        c = Counter(lab.tolist()); print(f"  step {s:6d}: mixed {c.get(0, 0)}, silent {c.get(-1, 0)}, tuned {sum(v for k, v in c.items() if k > 0)} "
                                         f"in {sum(1 for k in c if k > 0)} frequencies", flush=True)
    L, SH, TR, Z, steps = np.array(L), np.array(SH), np.array(TR), np.array(Z), np.array(pick)
    np.savez(os.path.join(run["dir"], "neuron_labels.npz"), step=steps, label=L, share=SH, train_share=TR, train_z=Z)
    MEM = Z > 3            # helps training pairs much more than held-out pairs = memorizing-like
    D = os.path.join(run["dir"], "defect.npz"); key = set(int(k) for k in np.load(D)["key_freqs"]) if os.path.exists(D) else set()

    # --- calibration: what share does the best frequency get with no learned structure (step 0 = random weights)?
    s0 = SH[0][L[0] != -1]
    lines_cal = ["## Calibration of the 'tuned' threshold", "",
                 f"At initialization (step {steps[0]}), the best single frequency explains: median {np.median(s0):.3f}, "
                 f"99th percentile {np.percentile(s0, 99):.3f}, max {s0.max():.3f} of a neuron's activity "
                 f"(the threshold is {a.tuned:.2f}). At the end: median {np.median(SH[-1][L[-1] != -1]):.3f}.", "",
                 "Neurons tuned at different thresholds (sensitivity check):", "",
                 "| moment | step | >= 0.3 | >= 0.5 | >= 0.7 | >= 0.9 |", "|---|---|---|---|---|---|"]
    for lab_, s_ in keys:
        t = int(np.where(steps == s_)[0][0]); v = SH[t][L[t] != -1]
        lines_cal.append(f"| {lab_} | {s_:,} | " + " | ".join(str(int(np.sum(v >= th))) for th in (0.3, 0.5, 0.7, 0.9)) + " |")

    # --- memorization test, per bucket, at the key moments
    lines_cal += ["", "## Are mixed neurons memorizing? (direct logit attribution test)", "",
                  "For each neuron: how much it raises the CORRECT answer's score, through its direct path to the readout, on "
                  "training pairs minus on held-out pairs. A rule-following neuron helps both alike (gap ~ 0); a memorizing neuron "
                  "helps training pairs only. Train-selective = gap above 50 random splits by more than 3 standard deviations (z > 3). "
                  "'Help on training pairs' = mean push on the correct answer over training pairs / mean absolute push (> 0 = helps).", "",
                  "| moment | step | mixed: train-selective / total | mixed: median help on training pairs | tuned: train-selective / total | tuned: median help |",
                  "|---|---|---|---|---|---|"]
    for lab_, s_ in keys:
        t = int(np.where(steps == s_)[0][0]); mx, tu = L[t] == 0, L[t] > 0
        med = lambda m_: f"{np.median(TR[t][m_]):.2f}" if m_.any() else "—"
        lines_cal.append(f"| {lab_} | {s_:,} | {int(np.sum(MEM[t] & mx))} / {int(mx.sum())} | {med(mx)} | "
                         f"{int(np.sum(MEM[t] & tu))} / {int(tu.sum())} | {med(tu)} |")

    # --- how many frequency buckets are "alive" (>= 5 neurons) at each checkpoint, and how many of them are key
    nk = np.array([sum(1 for k in set(r.tolist()) if k > 0 and np.sum(r == k) >= 5) for r in L])
    nkey = np.array([sum(1 for k in key if np.sum(r == k) >= 5) for r in L])

    # --- every move between consecutive checkpoints
    moves = defaultdict(list)
    for t in range(1, len(steps)):
        for i in np.where(L[t] != L[t - 1])[0]:
            moves[(L[t - 1, i], L[t, i])].append(steps[t])
    lines = [f"# Neuron bucket changes: {run['name']} (src/neuron_transitions.py)", "",
             f"{L.shape[1]} neurons, {len(steps)} checkpoints. Tuned = one frequency explains >= {a.tuned:.0%} of the neuron's activity. "
             f"Key frequencies (defect.py): {sorted(key)}. A neuron can move several times; each move is counted.", "",
             *lines_cal, "",
             "## Every kind of move (between consecutive checkpoints), most common first", "",
             "| move | count | first at step | last at step |", "|---|---|---|---|"]
    for (f, t), st in sorted(moves.items(), key=lambda kv: -len(kv[1])):
        lines.append(f"| {name(f)} -> {name(t)} | {len(st)} | {min(st):,} | {max(st):,} |")

    # --- silent spells: stretches of consecutive checkpoints where a neuron is silent, and what it was before / after
    spells = []
    for n in range(L.shape[1]):
        t = 0
        while t < len(steps):
            if L[t, n] == -1:
                u = t
                while u + 1 < len(steps) and L[u + 1, n] == -1: u += 1
                spells.append(dict(neuron=n, start=steps[t], end=steps[u], n_ckpt=u - t + 1, f_start=nk[t], key_start=nkey[t],
                                   f_end=nk[u + 1] if u + 1 < len(steps) else None,
                                   before=L[t - 1, n] if t > 0 else None, after=L[u + 1, n] if u + 1 < len(steps) else None))
                t = u + 1
            else:
                t += 1
    lines += ["", "## Silent spells (a neuron outputs zero on every input for one or more consecutive checkpoints)", ""]
    mid = [sp for sp in spells if sp["before"] is not None]          # spells after training started
    if not mid:
        lines.append("No neuron went silent after the first checkpoint.")
    else:
        kind = Counter()
        for sp in mid:
            b, a_ = sp["before"], sp["after"]
            kind["came back in the SAME bucket" if a_ == b else "came back in a DIFFERENT bucket" if a_ is not None else "stayed silent to the end"] += 1
        one = sum(sp["n_ckpt"] == 1 for sp in mid)
        lines += [f"{len(mid)} silent spells in {len(set(sp['neuron'] for sp in mid))} neurons (not counting neurons silent from the start). "
                  f"{one} lasted a single checkpoint (could be a brief dip rather than a real death). "
                  f"Median length {np.median([sp['n_ckpt'] for sp in mid]):.0f} checkpoints.", "",
                  "| what happened after the spell | spells |", "|---|---|"] + [f"| {k} | {v} |" for k, v in kind.most_common()]
        pairs = Counter((name(sp["before"]), name(sp["after"]) if sp["after"] is not None else "end") for sp in mid)
        lines += ["", "Frequencies alive (buckets with >= 5 neurons) when spells started: median "
                  f"{np.median([sp['f_start'] for sp in mid]):.0f} (of which key: {np.median([sp['key_start'] for sp in mid]):.0f}); "
                  "when they ended (neuron came back): median "
                  f"{np.median([sp['f_end'] for sp in mid if sp['f_end'] is not None]) if any(sp['f_end'] is not None for sp in mid) else float('nan'):.0f}."]
        # neurons that died at some point after the start: where did they end up?
        ever = sorted(set(sp["neuron"] for sp in mid)); fin = Counter("key frequency" if L[-1, n] in key else "other frequency" if L[-1, n] > 0
                                                                     else "mixed" if L[-1, n] == 0 else "silent" for n in ever)
        lines += ["", "Neurons that went silent at some point after the start, by where they are at the END:", "",
                  "| final bucket | neurons |", "|---|---|"] + [f"| {k} | {v} |" for k, v in fin.most_common()]
        lines += ["", "| bucket before -> silent -> bucket after | spells |", "|---|---|"] + \
                 [f"| {b} -> silent -> {a_} | {v} |" for (b, a_), v in pairs.most_common(25)]

    lines += ["", "## How many frequency buckets are alive (>= 5 neurons) over training", "",
              "| step | frequencies alive | of which key | mixed neurons | silent neurons |", "|---|---|---|---|---|"]
    for t in np.unique(np.linspace(0, len(steps) - 1, 15).round().astype(int)):
        lines.append(f"| {steps[t]:,} | {nk[t]} | {nkey[t]} | {np.sum(L[t] == 0)} | {np.sum(L[t] == -1)} |")

    # --- per frequency: birth, peak, end
    freqs = sorted(set(int(v) for v in L.ravel() if v > 0))
    lines += ["", "## Each frequency bucket over training", "",
              "| bucket | key? | first reaches 5 neurons | peak size (step) | final size | fate |", "|---|---|---|---|---|---|"]
    for k in freqs:
        n = (L == k).sum(1); born = steps[np.argmax(n >= 5)] if (n >= 5).any() else None; j = int(n.argmax())
        fate = "grew and stayed" if n[-1] >= 0.5 * n[j] else ("died out" if n[-1] == 0 else "shrank")
        lines.append(f"| k={k} | {'yes' if k in key else ''} | {f'{born:,}' if born is not None else '—'} | {n[j]} ({steps[j]:,}) | {n[-1]} | {fate} |")
    for lab_, v in [("mixed", 0), ("silent", -1)]:
        n = (L == v).sum(1); j = int(n.argmax()); lines.append(f"| {lab_} | | | {n[j]} ({steps[j]:,}) | {n[-1]} | |")

    # --- from -> to between key moments
    idx = {lab: int(np.where(steps == s)[0][0]) for lab, s in keys}
    order = [lab for lab, _ in keys]
    for i in range(len(order)):
        for j in range(i + 1, len(order)):
            if j != i + 1 and not (order[j] == "end" and i in (0, 1)): continue
            lines += ["", f"## {order[i]} (step {steps[idx[order[i]]]:,}) -> {order[j]} (step {steps[idx[order[j]]]:,})", ""]
            lines += table(L[idx[order[i]]], L[idx[order[j]]], order[i], order[j])
    os.makedirs(os.path.join(ROOT, "notes"), exist_ok=True)
    open(os.path.join(ROOT, "notes", f"neuron-transitions-{run['name']}.md"), "w").write("\n".join(lines) + "\n")
    print("\n".join(lines[:40])); print("... (full tables in notes/neuron-transitions-%s.md)" % run["name"])

    # --- figure
    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    from matplotlib.colors import ListedColormap
    allk = sorted(set(freqs)); cmap20 = plt.get_cmap("tab20")
    color = {-1: (0.85, 0.85, 0.85), 0: (0.85, 0.2, 0.2)}
    nonkey = [k for k in allk if k not in key]
    for i, k in enumerate(sorted(key & set(allk))): color[k] = plt.get_cmap("Greens")(0.45 + 0.5 * i / max(len(key), 1))
    for i, k in enumerate(nonkey): color[k] = cmap20((2 * i + 1) % 20)
    codes = [-1, 0] + allk; code_of = {v: i for i, v in enumerate(codes)}
    C = np.vectorize(code_of.get)(L)
    first_tuned = np.array([steps[np.argmax(L[:, n] > 0)] if (L[:, n] > 0).any() else np.inf for n in range(L.shape[1])])
    order_n = np.lexsort((first_tuned, np.vectorize(code_of.get)(L[-1])))
    fig, ax = plt.subplots(1, 4, figsize=(28, 8), gridspec_kw=dict(width_ratios=[1.3, 1.1, 1, 1]))
    xs = np.array(steps, float); xs[xs == 0] = 10
    ax[0].pcolormesh(xs, np.arange(L.shape[1]), C[:, order_n].T, cmap=ListedColormap([color[c] for c in codes]),
                     vmin=-0.5, vmax=len(codes) - 0.5, shading="nearest")
    ax[0].set_xscale("log"); ax[0].set_xlabel("training step"); ax[0].set_ylabel("neuron (grouped by final bucket)")
    ax[0].set_title("(a) each row = one neuron's history; color = its bucket\nred = mixed, grey = silent, greens = key frequencies, other colors = other frequencies", fontsize=9)
    cum = np.zeros(len(steps))
    for c in codes:
        n = (L == c).sum(1)
        ax[1].fill_between(xs, cum, cum + n, color=color[c], lw=0, label=name(c) + (" (key)" if c in key else "") if n.max() >= 5 else None)
        cum += n
    ax[1].set_xscale("log"); ax[1].set_xlabel("training step"); ax[1].set_ylabel("neurons"); ax[1].set_ylim(0, L.shape[1])
    ax[1].legend(fontsize=6, ncol=2, loc="lower left"); ax[1].set_title("(b) bucket sizes over training (stacked);\nblack: how many frequencies are alive (>= 5 neurons), dashed: how many of those are key", fontsize=9)
    tw = ax[1].twinx(); tw.plot(xs, nk, c="k", lw=1.6); tw.plot(xs, nkey, c="k", ls="--", lw=1.2); tw.set_ylabel("frequencies alive")
    tw.set_ylim(0, max(nk.max(), 1) * 1.15)
    a_lab, b_lab = ("memorized" if "memorized" in idx else order[0]), "end"
    A, B = L[idx[a_lab]], L[idx[b_lab]]; rows, cols = sorted(set(A.tolist())), sorted(set(B.tolist()))
    M = np.array([[np.sum((A == r) & (B == c)) for c in cols] for r in rows])
    ax[2].imshow(M, cmap="Blues"); ax[2].set_xticks(range(len(cols))); ax[2].set_xticklabels([name(c) for c in cols], rotation=60, fontsize=7)
    ax[2].set_yticks(range(len(rows))); ax[2].set_yticklabels([name(r) for r in rows], fontsize=7)
    for i in range(len(rows)):
        for j in range(len(cols)):
            if M[i, j]: ax[2].text(j, i, M[i, j], ha="center", va="center", fontsize=7, color="k" if M[i, j] < M.max() / 2 else "w")
    ax[2].set_xlabel(f"bucket at {b_lab} (step {steps[idx[b_lab]]:,})"); ax[2].set_ylabel(f"bucket at {a_lab} (step {steps[idx[a_lab]]:,})")
    ax[2].set_title(f"(c) where each neuron went: {a_lab} -> {b_lab}", fontsize=9)
    for lab_, m_, c_ in [("mixed AND train-selective (memorizing-like)", (L == 0) & MEM, "C3"), ("mixed, not train-selective", (L == 0) & ~MEM, "salmon"),
                         ("tuned AND train-selective", (L > 0) & MEM, "C0"), ("tuned, not train-selective", (L > 0) & ~MEM, "C2")]:
        ax[3].plot(xs, m_.sum(1), c=c_, lw=1.8, label=lab_)
    ax[3].set_xscale("log"); ax[3].set_xlabel("training step"); ax[3].set_ylabel("neurons"); ax[3].legend(fontsize=7)
    ax[3].set_title("(d) memorization test: neurons that push the correct answer up on TRAINING pairs\nmuch more than on held-out pairs (z > 3 vs random splits)", fontsize=9)
    fig.suptitle(f"{run['name']}: neurons moving between buckets during training", fontsize=12); fig.tight_layout()
    out = os.path.join(ROOT, "figures", f"neuron_transitions_{run['name']}.png"); save_figure(fig, out, runs=[run['name']], dpi=140)
    print("wrote", os.path.relpath(out, ROOT), "and notes/neuron-transitions-%s.md" % run["name"])


if __name__ == "__main__":
    main()
