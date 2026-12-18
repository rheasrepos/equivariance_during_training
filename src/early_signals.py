"""What happens BEFORE the defect starts falling? Three cheap measurements from files training already saved.

  1. Weight size      squared weights of attention + MLP + unembedding per checkpoint (the token embedding is left
                      out: its large random initialization just decays and swamps everything else). Weight decay
                      shrinks weights; memorized answers need big ones.
  2. Pair-by-pair     for held-out pairs the memory cannot answer ("no-swap": the flipped pair (b, a) is not in
     progress          training), where does the correct answer sit in the network's ranking of the 113 answers?
                      Rank 1 = right. Reported as the median rank, and as the median normalized margin
                      (correct score − best wrong score) / std of that pair's scores. Both can improve long before
                      a pair turns "right". (Raw margins from trajectories.npz swing with the overall logit scale,
                      so they are not used here.)
  3. Clock choice     Fourier power of the token embedding at every frequency. When do the network's final key
                      frequencies (from defect.npz) first become its top frequencies, and how much of the
                      embedding's power do they carry?

For every measure: onset10 = first step (after 3k) where it has moved 10% of the way from its memorization
plateau (steps 500–3000) to its post-grokking level; same rule everywhere (src/common.py).

Usage (run defect.py first; needs torch for 1 and 3):
    python src/early_signals.py runs/zp113_tf_s0 runs/zp113_tf_s1 ...
Writes runs/<name>/early.npz, notes/early-signals.md, figures/early_signals.png
"""
import json, os, sys
import numpy as np
import torch

sys.path.insert(0, os.path.dirname(__file__))
from common import save_figure
from common import onset, grok_step, checkpoints, ckpt_step


def analyze(run_dir):
    cfg = json.load(open(os.path.join(run_dir, "config.json"))); p = cfg["p"]
    keys = np.load(os.path.join(run_dir, "defect.npz"))["key_freqs"].tolist()
    sp = np.load(os.path.join(run_dir, "split.npz")); tr, te = sp["idx_train"], sp["idx_test"]
    ck = checkpoints(run_dir)
    from model import make_model
    from defect import all_pair_logits
    model = make_model(cfg["model"], p, cfg).eval()
    a, b = np.divmod(te, p); noswap = te[~np.isin(b * p + a, tr)]; y_ns = ((noswap // p) + (noswap % p)) % p
    out = {k: [] for k in ["step", "wnorm", "wnorm_embed", "wnorm_attn", "wnorm_mlp", "wnorm_unembed",
                           "key_power_frac", "key_rank_match", "rank_noswap_median", "nmargin_noswap_median",
                           "acc_noswap"]}
    a_ = np.arange(p); F = np.exp(-2j * np.pi * np.outer(np.arange(p), a_) / p)       # DFT over elements
    for f in ck:
        sd = torch.load(f, map_location="cpu")
        out["step"].append(ckpt_step(f))
        groups = {"embed": 0.0, "attn": 0.0, "mlp": 0.0, "unembed": 0.0}
        for name, w in sd.items():
            g = ("embed" if ("embed" in name and "unembed" not in name) or name == "pos" else
                 "unembed" if "unembed" in name else "attn" if "attn" in name else "mlp")
            groups[g] += float((w.float() ** 2).sum())
        out["wnorm"].append(groups["attn"] + groups["mlp"] + groups["unembed"])
        for g, v in groups.items(): out["wnorm_" + g].append(v)
        E = (sd["embed.weight"] if "embed.weight" in sd else sd["embed_a.weight"]).numpy()[:p]
        E = E - E.mean(0)
        P = np.sum(np.abs(F @ E) ** 2, 1)[1: p // 2 + 1]                                 # power at freq 1..p//2
        out["key_power_frac"].append(float(P[np.array(keys) - 1].sum() / P.sum()))
        top = set((np.argsort(P)[::-1][: len(keys)] + 1).tolist())
        out["key_rank_match"].append(len(top & set(keys)) / len(keys))
        model.load_state_dict(sd); L = all_pair_logits(model, p)[noswap]
        corr = L[np.arange(len(noswap)), y_ns]
        rank = 1 + (L > corr[:, None]).sum(1)
        other = L.copy(); other[np.arange(len(noswap)), y_ns] = -np.inf
        nm = (corr - other.max(1)) / (L.std(1) + 1e-9)
        out["rank_noswap_median"].append(float(np.median(rank)))
        out["nmargin_noswap_median"].append(float(np.median(nm)))
        out["acc_noswap"].append(float(np.mean(rank == 1)))
    out = {k: np.array(v) for k, v in out.items()}
    np.savez(os.path.join(run_dir, "early.npz"), **out)
    return out


def main(runs):
    root = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
    rows, R = [], []
    for r in runs:
        o = analyze(r); m = np.load(os.path.join(r, "metrics.npz")); d = np.load(os.path.join(r, "defect.npz"))
        t50 = grok_step(m); s = o["step"]
        if np.isnan(t50): print(f"note: {r} never reaches 50% held-out accuracy")
        lock = s[np.argmax(o["key_rank_match"] == 1.0)] if (o["key_rank_match"] == 1.0).any() else np.nan
        # first step from which the top-k frequencies stay equal to the final key set
        stable = np.where(np.minimum.accumulate(o["key_rank_match"][::-1] == 1.0)[::-1])[0]
        lock_stable = int(s[stable[0]]) if len(stable) else np.nan
        row = dict(run=os.path.basename(r.rstrip("/")), t50=t50,
                   defect=onset(d["step"], d["defect_eq_test"], .1, m),
                   wpeak=int(s[np.argmax(o["wnorm"])]), wdrop=onset(s, o["wnorm"], .1, m),
                   rank=onset(s, o["rank_noswap_median"], .1, m), nmargin=onset(s, o["nmargin_noswap_median"], .1, m),
                   acc_ns=onset(s, o["acc_noswap"], .1, m),
                   keypow=onset(s, o["key_power_frac"], .1, m), lock=lock, lock_stable=lock_stable,
                   four_of_five=int(s[np.where(np.minimum.accumulate((o["key_rank_match"] >= 0.8)[::-1])[::-1])[0][0]])
                   if (o["key_rank_match"][-1] >= 0.8) else np.nan)
        rows.append(row); R.append((row, o, m, d))
        print(row)
    k = lambda v: "—" if v is None or (isinstance(v, float) and np.isnan(v)) else f"{v/1000:.1f}k"
    md = ["# Early signals — what moves before the defect\n", "Generated by `src/early_signals.py`. All values are steps.\n",
          "| | " + " | ".join(x["run"].replace("zp113_tf_", "") for x in rows) + " |", "|---|" + "---|" * len(rows),
          "| held-out accuracy passes 50% | " + " | ".join(k(x["t50"]) for x in rows) + " |",
          "| equivariance defect starts falling (10%) | " + " | ".join(k(x["defect"]) for x in rows) + " |",
          "| weight size peaks | " + " | ".join(k(x["wpeak"]) for x in rows) + " |",
          "| weight size starts falling (10%) | " + " | ".join(k(x["wdrop"]) for x in rows) + " |",
          "| key frequencies first = top 5 of embedding | " + " | ".join(k(x["lock"]) for x in rows) + " |",
          "| … and stay top 5 from then on | " + " | ".join(k(x["lock_stable"]) for x in rows) + " |",
          "| key-frequency share of embedding rises (10%) | " + " | ".join(k(x["keypow"]) for x in rows) + " |",
          "| ≥ 4 of the 5 key frequencies in the top 5, and stay | " + " | ".join(k(x["four_of_five"]) for x in rows) + " |",
          "| no-swap held-out pairs: median rank of right answer improves (10%) | " + " | ".join(k(x["rank"]) for x in rows) + " |",
          "| no-swap held-out pairs: median normalized margin rises (10%) | " + " | ".join(k(x["nmargin"]) for x in rows) + " |",
          "| no-swap held-out pairs: accuracy rises (10%) | " + " | ".join(k(x["acc_ns"]) for x in rows) + " |"]
    open(os.path.join(root, "notes", "early-signals.md"), "w").write("\n".join(md) + "\n"); print("\n".join(md))

    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    fig, axs = plt.subplots(1, 4, figsize=(17, 4)); cm = plt.get_cmap("tab10")
    for j, (row, o, m, d) in enumerate(R):
        c = cm(j); x = (o["step"] - row["t50"]) / 1000; lab = "seed " + row["run"].split("_s")[-1]
        k = o["step"] >= 200; kd = d["step"] >= 200          # skip the initialization transient (it draws a vertical line)
        axs[0].plot(x[k], (o["wnorm"] / o["wnorm"].max())[k], c=c, label=lab)
        axs[1].plot(x[k], o["key_power_frac"][k], c=c, label=lab)
        axs[2].plot(x[k], o["rank_noswap_median"][k], c=c, label=lab)
        axs[3].plot(((d["step"] - row["t50"]) / 1000)[kd], d["defect_eq_test"][kd], c=c, label=lab)
    for ax, t in zip(axs, ["attention + MLP + unembedding weight size\n(÷ its peak)", "key frequencies' share of embedding power",
                           "median rank of right answer (1 = top),\nheld-out pairs memory can't answer", "equivariance defect (for reference)"]):
        ax.set_title(t, fontsize=10); ax.axvline(0, c="0.5", lw=0.8); ax.set_xlim(-25, 8); ax.grid(alpha=0.3)
        ax.set_xlabel("steps relative to held-out acc = 50% (thousands)")
    axs[2].set_yscale("log"); axs[2].invert_yaxis(); axs[0].legend(fontsize=7)
    fig.tight_layout(); save_figure(fig, os.path.join(root, "figures", "early_signals.png"), dpi=150)


if __name__ == "__main__":
    main(sys.argv[1:])
