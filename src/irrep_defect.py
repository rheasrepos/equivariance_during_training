"""Does the embedding carry a matrix representation of the group, at every checkpoint? Works on Z_p and on S5.

This is the proposal's defect ("R(g)R(h) = R(gh) for the network's own R(g)") with two generalizations (README
variants "allow any 2x2 matrix for R(g)" and "matrix representations for S5"); definitions in src/irreps.py.

For each checkpoint, from the token embedding E (transformer: the shared embedding; MLP: the embedding of a):
  power share      share of E's power in each subspace (Z_p: frequency k; S5: irreducible representation rho)
  key subspaces    the (at most --keys) subspaces with the largest share at the END of training
  basis-free       linear-action defect and residual in E's own top-m principal coordinates, m = total dimension of the
                   key subspaces (capped at n // 3). Uses no group knowledge to choose directions. THE HEADLINE.
  per subspace     the same in the directions that carry each key subspace. Biased low (the directions are chosen from
                   the subspace's content): a random embedding scores ~0.05-0.4, not 1 (tests/test_irreps.py).
                   Compare with the same run's step-0 value, never with 1.
left = A(g) v_h ~ v_{gh}, right = v_{hg}. On Z_p they are the same.

Usage:  python src/irrep_defect.py runs/s5_mlp_s0 runs/s5_mlp_s1 runs/s5_mlp_s2 runs/s5_tf_frac0.6_s0 runs/zp113_tf_s0 [--every 2] [--keys 3]
Writes runs/<name>/irrep_defect.npz, notes/irrep-defect.md, figures/irrep_defect.png
"""
import os, sys
import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from representations import load_run, model_at, embedding
from irreps import subspaces, power_shares, subspace_coordinates, principal_coordinates, linear_action_defect
from common import save_figure, grok_step

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")


def measure(run, every, n_keys):
    G = run["G"]; n = G.n; subs = subspaces(G)
    steps = run["steps"][::every] + ([run["steps"][-1]] if (len(run["steps"]) - 1) % every else [])
    with torch.no_grad(): E_end = embedding(model_at(run, steps[-1]), n)
    sh = power_shares(E_end, subs)
    keys = sorted(sh, key=sh.get, reverse=True)[:n_keys]
    # m: no more principal directions than the embedding really has. Directions with ~no variance make the least-squares
    # maps A(g) ill-determined and inflate the defect even when the residual is ~0 (seen in the S5 MLP, Nov 16).
    Ec = E_end - E_end.mean(0, keepdims=True); var = np.linalg.svd(Ec, compute_uv=False) ** 2
    eff = int(np.searchsorted(np.cumsum(var) / var.sum(), 0.99) + 1)            # directions holding 99% of the variance
    m = min(sum(subs[k].shape[1] for k in keys), n // 3, eff)
    sens = {}                                                  # Nov 17 (Rhea): report the cutoff's effect at the end
    for cut in (0.95, 0.99, 0.999):
        mc = min(sum(subs[k].shape[1] for k in keys), n // 3, int(np.searchsorted(np.cumsum(var) / var.sum(), cut) + 1))
        Vc = principal_coordinates(E_end, mc)
        sens[cut] = (mc, linear_action_defect(Vc, G.table, "left"), linear_action_defect(Vc, G.table, "right"))
    out = {"step": [], "pca_left": [], "pca_left_res": [], "pca_right": [], "pca_right_res": []}
    for k in keys:
        for f in ("share", "left", "left_res", "right", "right_res"): out[f"{f}|{k}"] = []
    for s in steps:
        with torch.no_grad(): E = embedding(model_at(run, s), n)
        shs = power_shares(E, subs); Vp = principal_coordinates(E, m)
        for side in ("left", "right"):
            d, r = linear_action_defect(Vp, G.table, side); out[f"pca_{side}"].append(d); out[f"pca_{side}_res"].append(r)
        for k in keys:
            V = subspace_coordinates(E, subs[k]); out[f"share|{k}"].append(shs[k])
            for side in ("left", "right"):
                d, r = linear_action_defect(V, G.table, side); out[f"{side}|{k}"].append(d); out[f"{side}_res|{k}"].append(r)
        out["step"].append(s)
        print(f"  step {s:6d}  basis-free (m = {m}) defect / residual: left {out['pca_left'][-1]:.3f} / {out['pca_left_res'][-1]:.3f}"
              f"  right {out['pca_right'][-1]:.3f} / {out['pca_right_res'][-1]:.3f}  | " +
              "  ".join(f"{k}: share {out[f'share|{k}'][-1]:.2f}" for k in keys), flush=True)
    return {k: np.array(v) for k, v in out.items()}, keys, m, sens


def main():
    dirs = [a for a in sys.argv[1:] if not a.startswith("--") and os.path.isdir(a)]
    opt = lambda f, d: int(sys.argv[sys.argv.index(f) + 1]) if f in sys.argv else d
    every, n_keys = opt("--every", 2), opt("--keys", 3)
    if not dirs: sys.exit(__doc__)
    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    lines = ["# Does the embedding carry a matrix representation? (src/irrep_defect.py, definitions in src/irreps.py)", "",
             "Each cell: value at step 0 (random weights) -> when held-out accuracy passes 50% -> end of training. "
             "Defect 0 = the fitted matrices multiply like the group; residual 0 = the embedding moves linearly under the group. "
             "Basis-free = the embedding's own top-m principal coordinates (headline). Per-subspace numbers are biased low: "
             "compare each with its own step-0 value.", "",
             "| run | held-out acc 50% | key subspaces (share of embedding power at end) | m | basis-free defect, left | basis-free residual, left | basis-free defect, right | top subspace: defect, left | top subspace: defect, right |",
             "|---|---|---|---|---|---|---|---|---|"]
    curves, SENS = [], []
    for d in dirs:
        run = load_run(os.path.basename(os.path.normpath(d))); print(run["name"])
        R, keys, m, sens = measure(run, every, n_keys); SENS.append((run["name"], sens))
        np.savez(os.path.join(run["dir"], "irrep_defect.npz"), keys=np.array(keys), m=m, **R)
        t50 = grok_step(run["metrics"]); s = R["step"]
        i50 = None if np.isnan(t50) else int(np.argmin(np.abs(s - t50)))
        tri = lambda y: f"{y[0]:.2f} -> " + ("never" if i50 is None else f"{y[i50]:.2f}") + f" -> {y[-1]:.2f}"
        k0 = keys[0]
        lines.append(f"| {run['name']} | {'never' if i50 is None else int(t50)} | " + ", ".join(f"{k} ({R[f'share|{k}'][-1]:.2f})" for k in keys)
                     + f" | {m} | {tri(R['pca_left'])} | {tri(R['pca_left_res'])} | {tri(R['pca_right'])} | {tri(R[f'left|{k0}'])} | {tri(R[f'right|{k0}'])} |")
        curves.append((run, R, keys, m, t50))
    lines += ["", "## Sensitivity to the variance cutoff that sets m (end of training; basis-free defect / residual)", "",
              "| run | 95%: m, left, right | 99%: m, left, right | 99.9%: m, left, right |", "|---|---|---|---|"]
    for name, sens in SENS:
        cell = lambda c: f"m = {sens[c][0]}: left {sens[c][1][0]:.2f} / {sens[c][1][1]:.2f}, right {sens[c][2][0]:.2f} / {sens[c][2][1]:.2f}"
        lines.append(f"| {name} | {cell(0.95)} | {cell(0.99)} | {cell(0.999)} |")
    open(os.path.join(ROOT, "notes", "irrep-defect.md"), "w").write("\n".join(lines) + "\n"); print("\n".join(lines))

    k = len(curves); cols = min(k, 3); rows = int(np.ceil(k / cols))
    fig, ax = plt.subplots(rows, cols, figsize=(5.6 * cols, 3.9 * rows), squeeze=False, sharey=True)
    for a, (run, R, keys, m, t50) in zip(ax.ravel(), curves):
        M = run["metrics"]; s = np.maximum(R["step"], 1)
        a.plot(np.maximum(M["step"], 1), M["test_acc"], c="#4caf3f", lw=1.6, label="held-out accuracy")
        a.plot(s, R["pca_left"], c="C3", lw=1.8, label="basis-free defect (left)")
        a.plot(s, R["pca_right"], c="C3", lw=1.2, ls="--", label="basis-free defect (right)")
        a.plot(s, R["pca_left_res"], c="#4ecdc4", lw=1.2, label="basis-free residual (left)")
        a.plot(s, R[f"share|{keys[0]}"], c="#ff8c42", lw=1.2, ls=":", label="top subspace: share of embedding power")
        if not np.isnan(t50): a.axvline(t50, c="0.5", lw=0.8)
        a.set_xscale("log"); a.set_xlabel("training step (log scale)"); a.grid(alpha=0.3)
        a.set_title(f"{run['name']}\nkey: {', '.join(keys)}; m = {m}", fontsize=8.5)
    for a in ax.ravel()[k:]: a.axis("off")
    ax[0, 0].set_ylim(-0.03, 1.1)
    fig.legend(*ax[0, 0].get_legend_handles_labels(), loc="upper center", ncol=5, fontsize=8, frameon=False, bbox_to_anchor=(0.5, 0.995))
    fig.suptitle("Does the embedding carry a matrix representation of the group? 0 = yes. Grey line: held-out accuracy passes 50%.", fontsize=10, y=1.04)
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    out = os.path.join(ROOT, "figures", "irrep_defect.png"); save_figure(fig, out, dpi=150)
    print("wrote", os.path.relpath(out, ROOT), "and notes/irrep-defect.md")


if __name__ == "__main__":
    main()
