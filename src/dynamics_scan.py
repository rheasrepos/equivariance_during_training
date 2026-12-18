"""EXPLORATORY, POST HOC (Nov 24): training dynamics of the frequency-restriction runs (stage 1 + stage 2).
Thresholds were chosen by Claude AFTER a first look at the logs, so nothing here is a pre-registered verdict.

For every zp113_restr_* / zp113_restr2_* run (and the four baselines' seeds for reference) it reads metrics.npz and
trajectories.npz (numpy only) and reports
  late drop   : peak clean accuracy minus final clean accuracy > DROP (rules R4/R5 count a run as reaching a level if it
                EVER does, so these runs pass the pre-registered verdicts while ending lower)
  loss spikes : after train accuracy first reaches 99%, a checkpoint whose train loss is > SPIKE x the previous one's
  dip         : the lowest train accuracy after first reaching 99%
Caveat: only the 190 saved checkpoints are seen; spikes between checkpoints are missed, so counts are lower bounds.
Usage:  python src/dynamics_scan.py        Writes notes/dynamics-scan.md and figures/dynamics_scan.png
"""
import glob, json, os, sys
from collections import defaultdict
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import ROOT, save_figure
from swap_split import swap_groups

DROP, SPIKE = 0.05, 10.0
EXAMPLES = [("zp113_tf_s0", "baseline tfwd s0 (memorize, then grok)"),
            ("zp113_restr2_tfnowd_hardro_top1_s1", "tfnowd hardro, 1 freq: spikes, recovers"),
            ("zp113_restr2_mlp30_soft1_top2_s0", "mlp30 soft1, 2 freqs: reaches 100%, ends 61%"),
            ("zp113_restr2_tfwd_hardro_bot2_s1", "tfwd hardro, 2 freqs: never fits train")]


def scan(name):
    d = os.path.join(ROOT, "runs", name)
    def read(f, keys):                     # read eagerly and close: hundreds of open .npz handles stall this disk
        with np.load(os.path.join(d, f)) as z: return {k: z[k] for k in keys}
    try:
        T = read("trajectories.npz", ["step", "margin_test"]); M = read("metrics.npz", ["step", "train_acc", "train_loss"])
        S = read("split.npz", ["idx_train", "idx_test"])
    except FileNotFoundError: return None
    n = json.load(open(os.path.join(d, "config.json"))).get("p", 113)
    te = S["idx_test"]; pos = {int(p): i for i, p in enumerate(te)}
    cl = np.array([pos[int(p)] for p in swap_groups(n, S["idx_train"], te)["swap held out"]])
    clean = (T["margin_test"][:, cl] > 0).mean(1); tr, tl = M["train_acc"], M["train_loss"]
    i99 = int(np.argmax(tr >= 0.99)) if (tr >= 0.99).any() else None
    spikes = 0 if i99 is None else int(sum(tl[i] > SPIKE * tl[i - 1] and tl[i] > 0.01 for i in range(max(i99, 1), len(tl))))
    return dict(name=name, step=T["step"], clean=clean, train_acc=tr, train_loss=tl, mstep=M["step"],
                peak=float(clean.max()), peak_step=int(T["step"][clean.argmax()]), final=float(clean[-1]),
                fit=i99 is not None, spikes=spikes, dip=float(tr[i99:].min()) if i99 is not None else np.nan)


def group(name):          # zp113_restr[2]_<setup>_<type>_<arm>_s<i>  ->  (stage, setup, type)
    p = name.split("_"); return ("stage 2" if p[1] == "restr2" else "stage 1", p[2], p[3])


def main():
    names = sorted(os.path.basename(p) for p in glob.glob(os.path.join(ROOT, "runs", "zp113_restr*_*")) if os.path.isdir(p))
    R = [r for r in (scan(n) for n in names) if r is not None]
    G = defaultdict(list)
    for r in R: G[group(r["name"])].append(r)
    L = ["# Training dynamics of the restriction runs (src/dynamics_scan.py) - EXPLORATORY, POST HOC", "",
         f"{len(R)} runs. Thresholds chosen after a first look at the logs: late drop = peak clean acc - final > {DROP}; "
         f"spike = train loss > {SPIKE:g}x the previous checkpoint after train acc first reaches 99%. Only the 190 saved "
         "checkpoints are seen, so spike counts are lower bounds.", "",
         "| stage | setup | type | runs | never fit train (99%) | late drop | runs with spikes | median dip in train acc |",
         "|---|---|---|---|---|---|---|---|"]
    for k in sorted(G):
        g = G[k]; dips = [r["dip"] for r in g if r["fit"]]
        L.append(f"| {k[0]} | {k[1]} | {k[2]} | {len(g)} | {sum(not r['fit'] for r in g)} | "
                 f"{sum(r['peak'] - r['final'] > DROP for r in g)} | {sum(r['spikes'] > 0 for r in g)} | "
                 f"{np.median(dips):.2f} |" if dips else "— |")
    L += ["", "## Runs with a late drop", "", "| run | peak clean (step) | final clean | spikes | min train acc after fitting |",
          "|---|---|---|---|---|"]
    for r in sorted(R, key=lambda r: r["final"] - r["peak"]):
        if r["peak"] - r["final"] > DROP:
            L.append(f"| {r['name']} | {r['peak']:.3f} ({r['peak_step'] / 1000:.1f}k) | {r['final']:.3f} | {r['spikes']} | "
                     + (f"{r['dip']:.3f} |" if r["fit"] else "never fit |"))
    open(os.path.join(ROOT, "notes", "dynamics-scan.md"), "w").write("\n".join(L) + "\n")

    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    fig, ax = plt.subplots(2, len(EXAMPLES), figsize=(4.2 * len(EXAMPLES), 6), sharex=True)
    for j, (n, title) in enumerate(EXAMPLES):
        r = scan(n)
        if r is None: continue
        a = ax[0, j]; a.plot(r["mstep"], r["train_acc"], color="#333333", lw=1.2, label="train acc")
        a.plot(r["step"], r["clean"], color="#c2410c", lw=1.4, label="clean held-out acc"); a.set_ylim(-0.02, 1.02)
        a.set_title(title, fontsize=9); a.set_xscale("log")
        b = ax[1, j]; b.plot(r["mstep"], np.maximum(r["train_loss"], 1e-8), color="#333333", lw=1.0)
        b.set_yscale("log"); b.set_xlabel("step (log)")
        if j == 0: a.set_ylabel("accuracy"); b.set_ylabel("train loss (log)"); a.legend(fontsize=8, frameon=False)
    fig.suptitle("Training dynamics, EXPLORATORY: hard restriction fits train and test together; the soft penalty still memorizes first; some runs are unstable", fontsize=11)
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    save_figure(fig, os.path.join(ROOT, "figures", "dynamics_scan.png"), runs=[n for n, _ in EXAMPLES]); plt.close(fig)
    print(f"{len(R)} runs scanned; wrote notes/dynamics-scan.md and figures/dynamics_scan.png")


if __name__ == "__main__":
    main()
