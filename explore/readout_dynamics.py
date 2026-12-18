"""EXPLORATORY (Nov 26): part 29, rule fixed first in notes/observations.md.
Does the readout set its direction early and then only grow (logistic regression on fixed features; Soudry et al. 2018)?
Usage:  python explore/readout_dynamics.py      Writes notes/readout-dynamics.md and figures/readout_dynamics.png
"""
import os, sys
import numpy as np
import torch
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "src"))
from common import ROOT, save_figure
from representations import load_run, model_at

P = 113
RULED = {wd: [f"zp113_modl_mod5_f30_wd{wd}_s{i}" for i in range(3)] for wd in (0, 1)}
EXTRA = ["zp113_restr2_tfnowd_hardro_top1_s1", "zp113_tf_s0"]


@torch.no_grad()
def readout(m):
    W = m.unembed.weight
    if hasattr(m, "restrict"): W = m.restrict.unembed(W)
    W = W.detach().double().numpy()
    return W if W.shape[0] == P else W.T


def curves(name):
    run = load_run(name); st = np.array(run["steps"]); M = run["metrics"]
    Ws = [readout(model_at(run, int(s))) for s in st]; WT = Ws[-1]
    cos = np.array([np.median((W * WT).sum(1) / (np.linalg.norm(W, axis=1) * np.linalg.norm(WT, axis=1) + 1e-12)) for W in Ws])
    norm = np.array([np.linalg.norm(W) for W in Ws])
    acc = np.interp(st, M["step"], M["test_acc"])
    i99 = np.flatnonzero(acc >= 0.99); t99 = int(st[i99[0]]) if len(i99) else None
    return dict(name=name, st=st, cos=cos, norm=norm, acc=acc, t99=t99)


def logfit(c):
    k = (c["st"] >= c["t99"]) & (c["st"] > 0); x, y = np.log(c["st"][k]), c["norm"][k]
    if len(x) < 3: return np.nan, np.nan
    b, a = np.polyfit(x, y, 1); r2 = 1 - ((y - (a + b * x)) ** 2).sum() / max(((y - y.mean()) ** 2).sum(), 1e-12)
    return b, r2


if __name__ == "__main__":
    C = {n: curves(n) for n in RULED[0] + RULED[1] + EXTRA}
    L = ["# Readout dynamics (explore/readout_dynamics.py) - EXPLORATORY", "", "Rule fixed first in notes/observations.md (part 29, Nov 26).", "",
         "| run | t99 | median cos(row, final row) at t99 | at 10% / 50% of t99 | log-fit after t99: slope, R^2 | norm change, last half |",
         "|---|---|---|---|---|---|"]
    ok_a = {0: 0, 1: 0}; ok_b = {0: 0, 1: 0}
    for n, c in C.items():
        if c["t99"] is None: L.append(f"| {n} | never | | | | |"); continue
        at = lambda t: float(np.interp(t, c["st"], c["cos"]))
        b, r2 = logfit(c)
        h = c["st"] >= c["st"][-1] / 2; ch = (c["norm"][-1] - c["norm"][h][0]) / c["norm"][h][0]
        L.append(f"| {n} | {c['t99']} | {at(c['t99']):.3f} | {at(0.1 * c['t99']):.3f} / {at(0.5 * c['t99']):.3f} | {b:.3f}, {r2:.3f} | {ch:+.1%} |")
        for wd in (0, 1):
            if n in RULED[wd]:
                ok_a[wd] += at(c["t99"]) >= 0.8
                ok_b[wd] += (r2 >= 0.9 and b > 0) if wd == 0 else (abs(ch) < 0.05)
    A = ok_a[0] >= 2 and ok_a[1] >= 2; B = ok_b[0] >= 2 and ok_b[1] >= 2
    L += ["", f"Rule 29a (cos >= 0.8 at t99, >= 2/3 for each wd): wd0 {ok_a[0]}/3, wd1 {ok_a[1]}/3 -> **{'met' if A else 'not met'}**.",
          f"Rule 29b (wd0 log-fit R^2 >= 0.9 and slope > 0; wd1 change < 5% over the last half; >= 2/3 each): wd0 {ok_b[0]}/3, wd1 {ok_b[1]}/3 -> "
          f"**{'met' if B else 'not met'}**.", ""]
    open(os.path.join(ROOT, "notes", "readout-dynamics.md"), "w").write("\n".join(L) + "\n")

    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False})
    fig, ax = plt.subplots(1, 3, figsize=(15, 4.2))
    col = {**{n: "#2a78d6" for n in RULED[0]}, **{n: "#eb6834" for n in RULED[1]}, EXTRA[0]: "#1f8a83", EXTRA[1]: "0.3"}
    lab = {RULED[0][0]: "mod5, wd 0 (3 seeds)", RULED[1][0]: "mod5, wd 1 (3 seeds)", EXTRA[0]: "one-frequency transformer (hardro)", EXTRA[1]: "baseline transformer"}
    for n, c in C.items():
        x = np.maximum(c["st"], 1)
        ax[0].plot(x, c["cos"], c=col[n], lw=1.2, label=lab.get(n)); ax[1].plot(x, c["norm"] / c["norm"][-1], c=col[n], lw=1.2)
        ax[2].plot(x, c["acc"], c=col[n], lw=1.2)
        if c["t99"]: ax[0].axvline(c["t99"], c=col[n], lw=0.5, ls=":")
    for a, t in zip(ax, ["(a) direction: median cos(readout row, its final value)", "(b) size: readout norm / final norm", "(c) held-out accuracy"]):
        a.set_xscale("log"); a.set_title(t, loc="left"); a.set_xlabel("training step (log)")
    ax[0].axhline(0.8, c="k", lw=0.6, ls=":"); ax[0].legend(fontsize=7)
    fig.suptitle("EXPLORATORY (rule 29): does the readout set its direction early and then only grow? Dotted verticals: t99.", x=0.01, ha="left", fontsize=10.5)
    fig.tight_layout(rect=(0, 0, 1, 0.92))
    save_figure(fig, os.path.join(ROOT, "figures", "readout_dynamics.png"), runs=list(C), dpi=150)
    print("\n".join(l for l in L if l.startswith("Rule"))); print("wrote notes/readout-dynamics.md, figures/readout_dynamics.png")
