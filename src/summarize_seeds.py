"""Combine seeds into one table + figure (no torch needed; reads the .npz files the other scripts wrote).

Usage:  python src/summarize_seeds.py runs/zp113_tf_s0 runs/zp113_tf_s1 ... [--control runs/zp113_tf_s0_shuf]
Writes  notes/seeds-summary.md  and  figures/seeds_summary.png

Definitions (same as results-log.md)
  onset10 / onset50 : first step (after 3k) where a measure has moved 10% / 50% of the way from its memorization
                      plateau (median over steps 500–3000) to its post-grokking level (median over checkpoints with
                      held-out accuracy ≥ 99%); see src/common.py. Restricted loss is taken on a log scale.
  t50 / t95         : first step with held-out accuracy > 50% / > 95%.
  lead              : t50 − defect onset10.
  post-grokking     : checkpoints with held-out accuracy ≥ 99%. 'floor' and 'certified' are medians over those.
  mid-transition    : the last checkpoint before t50 where the full network's held-out accuracy is ≥ 0.3;
                      compares key-only vs full held-out accuracy there.
"""
import argparse, os, sys
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import save_figure
from common import onset, grok_step, after_grokking


def summarize(r):
    m, d, g = (np.load(os.path.join(r, f + ".npz")) for f in ("metrics", "defect", "progress"))
    A, Ld = np.load(os.path.join(r, "ablation.npz")), np.load(os.path.join(r, "layer_defect.npz"))
    t = m["step"]; ds = d["step"]
    o = {"run": os.path.basename(r.rstrip("/"))}
    o["t50"], o["t95"] = grok_step(m), grok_step(m, 0.95)
    o["eq_on10"], o["eq_on50"] = onset(ds, d["defect_eq_test"], .1, m), onset(ds, d["defect_eq_test"], .5, m)
    kf = 1 - g["key_logit_frac"]
    o["kf_on10"], o["kf_on50"] = onset(g["step"], kf, .1, m), onset(g["step"], kf, .5, m)
    rl = np.log(g["restricted_loss"] + 1e-12)
    o["rl_on10"], o["rl_on50"] = onset(g["step"], rl, .1, m), onset(g["step"], rl, .5, m)
    o["lead"] = o["t50"] - o["eq_on10"]
    o["max_gap_keyfrac"] = float(np.max(np.abs(d["defect_eq"] - kf)))
    post = after_grokking(ds, m)
    o["n_post"] = int(post.sum())
    o["floor"] = float(np.median(d["defect_eq_test"][post])) if post.any() else np.nan
    o["certified"] = float(np.median(d["certified_test"][post])) if post.any() else np.nan
    st = A["step"]; mid = np.where((A["full_test_acc"] >= 0.3) & (st < o["t50"]))[0]
    if len(mid):
        i = mid[-1]; o["mid_step"] = int(st[i]); o["mid_full"] = float(A["full_test_acc"][i]); o["mid_key"] = float(A["key_only_test_acc"][i])
    else:
        o["mid_step"] = o["mid_full"] = o["mid_key"] = np.nan
    o["mem_step"] = grok_step({"step": t, "test_acc": m["train_acc"]}, 0.99)      # training set first memorized
    i4 = np.argmin(abs(st - o["mem_step"])); o["mem_rest_train"] = float(A["rest_only_train_acc"][i4]); o["mem_key_train"] = float(A["key_only_train_acc"][i4])
    o["final_key_test"] = float(A["key_only_test_acc"][-1]); o["final_rest_test"] = float(A["rest_only_test_acc"][-1])
    o["final_loss_full"], o["final_loss_key"] = float(A["full_test_loss"][-1]), float(A["key_only_test_loss"][-1])
    for k in ("attn_out", "neurons", "mlp_out", "logits", "logits_equiv"):
        o["L_" + k] = float(Ld[k][-1])
    return o, (m, d, A, Ld)


def fmt(v, p=2):
    if isinstance(v, str): return v
    if v is None or (isinstance(v, float) and np.isnan(v)): return "—"
    if isinstance(v, (int, np.integer)) or (isinstance(v, float) and v.is_integer() and abs(v) > 50): return f"{v/1000:.1f}k"
    return f"{v:.{p}f}"


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("runs", nargs="+"); ap.add_argument("--control", default=None)
    a = ap.parse_args()
    S, raw = zip(*[summarize(r) for r in a.runs])
    root = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")

    rows = [("grokking: held-out acc > 50% / > 95%", lambda o: f"{fmt(o['t50'])} / {fmt(o['t95'])}"),
            ("defect starts falling (10%) / halfway", lambda o: f"{fmt(o['eq_on10'])} / {fmt(o['eq_on50'])}"),
            ("Nanda key-frequency share 10% / 50%", lambda o: f"{fmt(o['kf_on10'])} / {fmt(o['kf_on50'])}"),
            ("Nanda restricted loss 10% / 50%", lambda o: f"{fmt(o['rl_on10'])} / {fmt(o['rl_on50'])}"),
            ("**lead: defect start → held-out acc 50%**", lambda o: f"**{fmt(o['lead'])}**"),
            ("max gap, defect vs key-frequency share", lambda o: fmt(o["max_gap_keyfrac"], 3)),
            ("memorized (train acc first ≥ 99%): train acc leftover-only / rotation-only", lambda o: f"{fmt(o['mem_rest_train'])} / {fmt(o['mem_key_train'])} ({fmt(o['mem_step'])})"),
            ("mid-transition: held-out acc rotation-only vs full", lambda o: f"{fmt(o['mid_key'])} vs {fmt(o['mid_full'])} ({fmt(o['mid_step'])})"),
            ("end: held-out acc rotation-only / leftover-only", lambda o: f"{fmt(o['final_key_test'])} / {fmt(o['final_rest_test'])}"),
            ("end: held-out loss full → rotation-only", lambda o: f"{o['final_loss_full']:.1e} → {o['final_loss_key']:.1e}"),
            ("post-grokking defect floor (median)", lambda o: fmt(o["floor"])),
            ("post-grokking certified held-out acc (median)", lambda o: fmt(o["certified"])),
            ("checkpoints after grokking (≥99% held-out acc)", lambda o: str(o["n_post"])),
            ("end, not explained by a+b: attention out", lambda o: fmt(o["L_attn_out"])),
            ("… neurons", lambda o: fmt(o["L_neurons"])),
            ("… MLP output", lambda o: fmt(o["L_mlp_out"])),
            ("… logits", lambda o: fmt(o["L_logits"])),
            ("… equivariance defect", lambda o: fmt(o["L_logits_equiv"]))]

    def ms(key):
        v = np.array([o[key] for o in S], float); v = v[~np.isnan(v)]
        return f"{v.mean():.2f} ± {v.std(ddof=1):.2f}" if len(v) > 1 else "—"
    summary_keys = {"**lead: defect start → held-out acc 50%**": None, "max gap, defect vs key-frequency share": "max_gap_keyfrac",
                    "post-grokking defect floor (median)": "floor", "post-grokking certified held-out acc (median)": "certified",
                    "… neurons": "L_neurons", "… MLP output": "L_mlp_out", "… logits": "L_logits", "… equivariance defect": "L_logits_equiv"}
    lead = np.array([o["lead"] for o in S], float)

    md = ["# All seeds of one setting\n", "Generated by `src/summarize_seeds.py`. Definitions in its docstring.\n",
          "| | " + " | ".join(o["run"].replace("zp113_tf_", "") for o in S) + " | mean ± sd |",
          "|---|" + "---|" * (len(S) + 1)]
    for name, f in rows:
        k = summary_keys.get(name, "x")
        tail = (f"{np.nanmean(lead)/1000:.1f}k ± {np.nanstd(lead, ddof=1)/1000:.1f}k" if k is None else ms(k) if k != "x" else "")
        md.append(f"| {name} | " + " | ".join(f(o) for o in S) + f" | {tail} |")
    if a.control:
        dc = np.load(os.path.join(a.control, "defect.npz")); mc = np.load(os.path.join(a.control, "metrics.npz"))
        md.append(f"\nControl ({os.path.basename(a.control)}): defect min {dc['defect_eq_test'].min():.3f} / max {dc['defect_eq_test'].max():.3f}; "
                  f"certified max {dc['certified_test'].max():.3f}; final held-out acc {mc['test_acc'][-1]:.3f}.")
    os.makedirs(os.path.join(root, "notes"), exist_ok=True)
    open(os.path.join(root, "notes", "seeds-summary.md"), "w").write("\n".join(md) + "\n")
    print("\n".join(md))

    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    fig, axs = plt.subplots(1, 3, figsize=(15, 4.3), gridspec_kw={"width_ratios": [1.2, 1.2, 1]})
    # Dec 9 (Rhea's median-seed rule): the seed with the median t50 is drawn bold, the others faint; one color per quantity
    from common import median_seed
    rep = median_seed([o["run"] for o in S]); CA, CD = "#4caf3f", "#3498db"
    order = sorted(range(len(S)), key=lambda j: S[j]["run"] == rep)      # representative drawn last, on top
    for j in order:
        o = S[j]; m, d, A, Ld = raw[j]; top = o["run"] == rep
        kw = dict(lw=2.4, alpha=1.0) if top else dict(lw=1.0, alpha=0.35)
        x = lambda s: (np.asarray(s) - o["t50"]) / 1000
        k = lambda D: np.asarray(D["step"]) >= 200          # skip the initialization transient (it draws a vertical line)
        axs[0].plot(x(m["step"])[k(m)], m["test_acc"][k(m)], c=CA, **kw)
        axs[0].plot(x(A["step"])[k(A)], A["key_only_test_acc"][k(A)], c=CA, ls="--", lw=kw["lw"] * 0.6, alpha=kw["alpha"])
        axs[1].plot(x(d["step"])[k(d)], d["defect_eq_test"][k(d)], c=CD, **kw)
    seedlab = "seed " + rep.split("_s")[-1]
    axs[0].plot([], [], c=CA, lw=2.4, label=f"full network (bold: {seedlab}, median t50)"); axs[0].plot([], [], c=CA, lw=1.4, ls="--", label="rotation-only (ablation)")
    axs[0].plot([], [], c=CA, lw=1, alpha=0.35, label="other four seeds")
    axs[1].plot([], [], c=CD, lw=2.4, label=f"{seedlab} (median t50)"); axs[1].plot([], [], c=CD, lw=1, alpha=0.35, label="other four seeds")
    for ax in axs[:2]:
        ax.axvline(0, c="0.5", lw=0.8); ax.set_xlim(-15, 8); ax.grid(alpha=0.3)
        ax.set_xlabel("steps from t50, the 50% held-out point (thousands)")
    axs[0].set_ylabel("held-out accuracy (share of pairs correct)")
    axs[0].set_title("(a) Held-out accuracy vs steps from t50", loc="left", fontweight="bold", pad=26)
    axs[0].text(0, 1.02, "solid: full network; dashed: rotation-only ablation,\nwhich is ready before the full network shows it",
                transform=axs[0].transAxes, fontsize=7, color="0.35")
    axs[0].legend(fontsize=7, loc="upper left")
    axs[1].set_ylabel("equivariance defect on held-out pairs\n(0 = exact rule pattern)")
    axs[1].set_title("(b) Equivariance defect vs steps from t50", loc="left", fontweight="bold", pad=26)
    axs[1].text(0, 1.02, "the defect falls before held-out accuracy rises;\nlead per seed in notes/seeds-summary.md", transform=axs[1].transAxes, fontsize=7, color="0.35")
    if a.control:
        axs[1].axhline(np.median(dc["defect_eq_test"]), c="0.5", ls=":", lw=1.5, label="shuffled-label control")
    axs[1].legend(fontsize=7, loc="lower left")
    stages = ["attn_out", "neurons", "mlp_out", "logits", "logits_equiv"]
    V = np.array([[o["L_" + k] for k in stages] for o in S])
    axs[2].bar(range(len(stages)), V.mean(0), yerr=V.std(0, ddof=1) if len(S) > 1 else None, color=["0.6", "#9b59b6", "0.6", "0.6", "#3498db"], capsize=4)
    for j in range(len(S)):
        axs[2].scatter(np.arange(len(stages)) + (j - len(S) / 2) * 0.06, V[j], s=22 if S[j]["run"] == rep else 10, c="k" if S[j]["run"] == rep else "0.35", zorder=3)
    axs[2].set_xticks(range(len(stages))); axs[2].set_xticklabels(["attention\nout", "neurons", "MLP\nout", "logits\n(sum)", "logits\n(equiv.\ndefect)"], fontsize=7.5)
    axs[2].set_ylabel("share of variance NOT explained by a+b\n(end of training)")
    axs[2].set_title("(c) Dependence beyond a+b vs layer", loc="left", fontweight="bold", pad=26)
    axs[2].text(0, 1.02, "where the answer becomes a function of a+b alone;\nbar = mean, dots = seeds (large = median-t50 seed)", transform=axs[2].transAxes, fontsize=7, color="0.35")
    axs[2].grid(alpha=0.3, axis="y")
    fig.patch.set_facecolor("white"); fig.tight_layout(w_pad=3); save_figure(fig, os.path.join(root, "figures", "seeds_summary.png"), dpi=150)


if __name__ == "__main__":
    main()
