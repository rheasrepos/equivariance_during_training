"""Defect v2 (Z_p; README "Measurement"): does the network implement R(g)R(h) = R(g+h), measured per checkpoint.

Three quantities (see README "Measurement"):

  defect_eq    — equivariance defect (HEADLINE; function-level, needs no representation extraction, so it is
                 well defined at every checkpoint). Logits are centered per pair first (softmax-invariant; without
                 this a large common offset dominates the normalization and the defect reads ~0.02 while the net is
                 still memorizing — seen in the first p=113 run). Wu et al. 2025 show group-operation nets are approximately
                 bi-equivariant; for Z_p that means the logit vector depends only on c - a - b. Let
                     fbar(s) = mean over TRAINING pairs (a,b) of f(s + a + b | a, b)   (the "twirled" logits;
                               Dec 15: all reported numbers fit fbar on training pairs, see fit_pairs below)
                     defect_eq = mean_{a,b} || f(. | a,b) - fbar(. - a - b) ||^2 / mean_{a,b} || f(. | a,b) ||^2
                 This is Shen et al. 2025's equivariance error and Wu et al.'s equiv(theta) specialised to Z_p.
                 0 iff the network's function is exactly equivariant. Reported on all pairs and on held-out pairs.
                 Also reported: margin of fbar (M_bar) and the certified-accuracy lower bound, see bound.md:
                     cert = fraction of pairs with  max_{s!=0} dev(s) - dev(0) < M_bar   (one-sided; see bound.md)
                 and cv_correct = std/mean of the correct-class logit over pairs (Wu et al. 2025's equiv(theta)).

  defect_rep   — representation defect. From the token embedding E in R^{p x d}, for each key
                 frequency k, read each element's coordinates in the freq-k plane, V_k in R^{p x 2},
                 take its angle theta_k(g) relative to the identity element (theta_k(0) := 0), and let R_k(g) = rotation by
                 theta_k(g) (an actual SO(2) element). Range: 0 (exact) .. 8; random angles give ≈ 4.
                     defect_rep_k = mean_{g,h} || R_k(g) R_k(h) - R_k(g+h) ||_F^2
                 This only checks that the *embedding* is a homomorphism. Also reported: 'circularity'
                 (relative variance of |V_k[g]|) as the well-definedness diagnostic.

  defect_comp  — composition defect (mechanistic companion). Run the network on every pair (g,h), project
                 the logits onto the freq-k output Fourier basis to get the network's computed 2-vector
                 u_k(g,h). If the network implements the rule with its own representations, then
                 u_k(g,h) ∝ A R_k(g) R_k(h) e_1 for some fixed A in R^{2x2} (A absorbs scale/reflection/phase).
                     defect_comp_k = min_A  mean ||u_k(g,h) - A R_k(g)R_k(h) e_1||^2 / mean ||u_k(g,h)||^2
                 computed over ALL pairs, and separately over TEST pairs (what the bound is about).

  unexplained  — fraction of ||E||^2 outside all key-frequency Fourier subspaces (Nanda-style).

Key frequencies are chosen from the FINAL checkpoint and held fixed so curves are comparable across steps
(Nanda et al. show the key freqs are stable once they emerge).

Usage:  python src/defect.py runs/<name>          -> runs/<name>/defect.npz, figures/<name>_defect.png
defect_eq / certificate work for ANY finite group from its multiplication table (main_general; e.g. S5).
For S5 the representation-level companion (basis-free linear-action defect) is in src/irreps.py and src/irrep_defect.py.
TODO: read u from the residual stream before the unembed as well, to localize where the rule is (or isn't) computed.
"""
import json, os, sys
import numpy as np
import torch

sys.path.insert(0, os.path.dirname(__file__))
from common import save_figure, checkpoints, ckpt_step
from model import make_model


def fourier_basis(p):
    """basis[k-1] in R^{p x 2}: orthonormal (cos, sin) columns at frequency k."""
    a = np.arange(p); out = []
    for k in range(1, p // 2 + 1):
        c, s = np.cos(2 * np.pi * k * a / p), np.sin(2 * np.pi * k * a / p)
        out.append(np.stack([c / np.linalg.norm(c), s / np.linalg.norm(s)], 1))
    return out


def key_frequencies(E, basis, K):
    power = np.array([np.sum((B.T @ E) ** 2) for B in basis])
    return (np.argsort(power)[::-1][:K] + 1).tolist()


def plane_coordinates(E, B):
    """Network's own 2-D coordinates of each element in the freq-k plane.
    Project E onto the Fourier subspace along the element axis to find the two weight-space DIRECTIONS
    carrying freq k, then read the actual embedding in those directions (so non-rotational content survives)."""
    Pk = B @ (B.T @ E)                                   # (p, d)
    _, _, Vt = np.linalg.svd(Pk, full_matrices=False)
    return E @ Vt[:2].T, np.sum(Pk ** 2)                  # (p, 2), explained power


def rotations_from(V):
    theta = np.arctan2(V[:, 1], V[:, 0])
    theta = theta - theta[0]      # R(identity) must be I: the plane's basis is only defined up to a global rotation
    R = np.stack([np.stack([np.cos(theta), -np.sin(theta)], -1),
                  np.stack([np.sin(theta),  np.cos(theta)], -1)], -2)   # (p, 2, 2)
    r = np.linalg.norm(V, axis=1)
    circularity = np.var(r) / max(np.mean(r) ** 2, 1e-12)
    return R, theta, circularity


def defect_rep(R, p):
    idx = np.arange(p)
    RR = np.einsum("gij,hjk->ghik", R, R)
    return np.mean(np.sum((RR - R[(idx[:, None] + idx[None, :]) % p]) ** 2, axis=(2, 3)))


def defect_comp(U, R, pairs):
    """U: (p*p, 2) network outputs in the freq-k plane, row index = g*p + h. R: (p,2,2). pairs: index subset."""
    p = R.shape[0]
    g, h = np.divmod(pairs, p)
    pred = np.einsum("nij,njk->nik", R[g], R[h])[:, :, 0]   # R(g)R(h) e_1, (n, 2)
    u = U[pairs]
    A, *_ = np.linalg.lstsq(pred, u, rcond=None)           # u ≈ pred @ A
    return np.mean(np.sum((u - pred @ A) ** 2, 1)) / max(np.mean(np.sum(u ** 2, 1)), 1e-12)


def twirl_index(table):
    """For a group with multiplication table T (n x n, identity = index 0), return idx (n*n, n) with
    idx[x*n + y, s] = x s y.  Bi-equivariance (Wu et al. 2025) says f(z | x, y) depends only on x^{-1} z y^{-1};
    substituting z = x s y, F[(x,y), s] = f(x s y | x, y) should not depend on (x, y). Column s = 0 (identity)
    is the correct class z = xy. For Z_p this is z = s + x + y."""
    n = table.shape[0]
    x, y = np.divmod(np.arange(n * n), n)
    return table[table[x[:, None], np.arange(n)[None, :]], y[:, None]]


def equivariance_defect(L, p, pairs, fit_pairs=None, table=None, output_shift=False):
    """L: (n*n, n) logits, row x*n+y. Returns (defect_eq on `pairs`, margin of fbar, certified fraction, cv_correct).
    `table` = group multiplication table (default: Z_p addition with n = p).
    fbar (the twirled/ideal logits) is averaged over `fit_pairs` (default: all pairs). For a sound certificate on
    held-out pairs, pass fit_pairs = train pairs so the held-out pairs do not help define their own ideal."""
    if table is None:
        a_ = np.arange(p); table = (a_[:, None] + a_[None, :]) % p
    n = table.shape[0]
    L = L - L.mean(1, keepdims=True)   # center per pair: softmax-invariant, and a large common offset otherwise dominates ||F||^2
    idx = (table.reshape(-1, 1) + np.arange(n)[None, :]) % n if output_shift else twirl_index(table)   # (40b): shift the answer
    F = L[np.arange(n * n)[:, None], idx]                                                # (n*n, n), col 0 = correct class
    fbar = F.mean(0) if fit_pairs is None else F[fit_pairs].mean(0)                     # twirled logits
    dev = F - fbar[None, :]
    d = np.mean(np.sum(dev[pairs] ** 2, 1)) / max(np.mean(np.sum(F[pairs] ** 2, 1)), 1e-12)
    M = fbar[0] - np.max(fbar[1:])                                                       # margin of the ideal (twirled) net
    # one-sided certificate (notes/bound.md): correct if  max_{s!=0} dev(s) - dev(0) < M
    cert = np.mean(np.max(dev[pairs][:, 1:], 1) - dev[pairs][:, 0] < M) if M > 0 else 0.0
    cv = np.std(F[pairs][:, 0]) / max(abs(np.mean(F[pairs][:, 0])), 1e-12)             # Wu et al. equiv(theta)-style
    return d, M, cert, cv


def embedding_matrix(model, p):
    E = model.embed.weight if hasattr(model, "embed") else model.embed_a.weight
    return E.detach().cpu().numpy()[:p]


@torch.no_grad()
def all_pair_logits(model, p):
    g, h = np.meshgrid(np.arange(p), np.arange(p), indexing="ij")
    x = torch.tensor(np.stack([g.ravel(), h.ravel(), np.full(p * p, p)], 1))
    return model(x).numpy()                                # (p*p, p), row g*p+h


def main_general(run_dir, cfg):
    """Any finite group (e.g. S5): only the table-based quantities (defect_eq, certificate, cv). The Fourier
    companions (rep / comp defect, unexplained) need irreps — TODO via Chughtai et al. extraction."""
    from groups import make_group
    G = make_group(cfg["group"], cfg.get("p", 113)); n = G.n
    split = np.load(os.path.join(run_dir, "split.npz")); te, tr = split["idx_test"], split["idx_train"]
    ck = checkpoints(run_dir)
    model = make_model(cfg["model"], n, cfg).eval()
    out = {k: [] for k in ["step", "defect_eq", "defect_eq_test", "margin_bar", "certified_test", "cv_correct_test"]}
    for f in ck:
        model.load_state_dict(torch.load(f, map_location="cpu")); L = all_pair_logits(model, n)
        step = ckpt_step(f)
        osh = getattr(G, "output_shift", False)
        eq_all, _, _, _ = equivariance_defect(L, n, np.arange(n * n), table=G.table, output_shift=osh)
        eq_te, M, cert, cv = equivariance_defect(L, n, te, fit_pairs=tr, table=G.table, output_shift=osh)
        for k_, v in zip(out, [step, eq_all, eq_te, M, cert, cv]): out[k_].append(v)
        print(f"step {step:6d}  eq {eq_all:.4f} eq_test {eq_te:.4f} cert {cert:.3f} cv {cv:.3f}")
    np.savez(os.path.join(run_dir, "defect.npz"), **{k: np.array(v) for k, v in out.items()})


def main(run_dir, K=5):
    cfg = json.load(open(os.path.join(run_dir, "config.json")))
    if cfg["group"] != "zp":
        return main_general(run_dir, cfg)
    p = cfg["p"]; basis = fourier_basis(p)
    split = np.load(os.path.join(run_dir, "split.npz"))
    test_pairs, train_pairs, all_pairs = split["idx_test"], split["idx_train"], np.arange(p * p)
    ck = checkpoints(run_dir)
    model = make_model(cfg["model"], p, cfg).eval()
    model.load_state_dict(torch.load(ck[-1], map_location="cpu"))
    key = key_frequencies(embedding_matrix(model, p), basis, K)
    print("key frequencies (from final ckpt):", key)

    out = {k: [] for k in ["step", "defect_eq", "defect_eq_test", "margin_bar", "certified_test", "cv_correct_test",
                           "defect_rep", "defect_comp", "defect_comp_test", "circularity", "unexplained"]}
    for f in ck:
        model.load_state_dict(torch.load(f, map_location="cpu"))
        E, L = embedding_matrix(model, p), all_pair_logits(model, p)
        rep, comp, comp_te, circ, explained = [], [], [], [], 0.0
        for k in key:
            B = basis[k - 1]
            V, ex = plane_coordinates(E, B); explained += ex
            R, _, c = rotations_from(V)
            U = L @ B                                      # (p*p, 2) output in freq-k plane
            rep.append(defect_rep(R, p)); circ.append(c)
            comp.append(defect_comp(U, R, all_pairs)); comp_te.append(defect_comp(U, R, test_pairs))
        step = ckpt_step(f)
        eq_all, _, _, _ = equivariance_defect(L, p, all_pairs)
        eq_te, M, cert, cv = equivariance_defect(L, p, test_pairs, fit_pairs=train_pairs)   # ideal fit on train only
        for name, val in zip(out, [step, eq_all, eq_te, M, cert, cv, np.mean(rep), np.mean(comp), np.mean(comp_te),
                                   np.mean(circ), 1 - explained / np.sum(E ** 2)]):
            out[name].append(val)
        print(f"step {step:6d}  eq {eq_all:.4f} eq_test {eq_te:.4f} cert {cert:.3f} | comp_test {np.mean(comp_te):.4f}"
              f"  rep {np.mean(rep):.4f}  circ {np.mean(circ):.3f}  unexplained {out['unexplained'][-1]:.3f}")

    np.savez(os.path.join(run_dir, "defect.npz"), key_freqs=np.array(key), **{k: np.array(v) for k, v in out.items()})

    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    m = np.load(os.path.join(run_dir, "metrics.npz")); s = out["step"]
    fig, (ax, bx) = plt.subplots(2, 1, figsize=(8, 7), sharex=True)
    ax.plot(m["step"], m["train_acc"], c="0.6", label="train acc"); ax.plot(m["step"], m["test_acc"], c="k", lw=2, label="held-out acc")
    ax.plot(s, out["certified_test"], c="k", ls="-.", label="certified held-out acc (bound)")
    ax.set_ylabel("accuracy"); ax.legend(loc="center left"); ax.set_title(os.path.basename(run_dir))
    bx.plot(s, out["defect_eq_test"], c="C3", lw=2, label="equivariance defect (held-out pairs)")
    bx.plot(s, out["defect_comp_test"], c="C0", label="composition defect (held-out pairs)")
    bx.plot(s, out["unexplained"], c="C2", ls=":", label="unexplained Fourier power (embed)")
    bx.plot(s, np.minimum(out["cv_correct_test"], 1.5), c="C1", ls="--", label="CV of correct logit (Wu), clipped")
    bx.set_xscale("log"); bx.set_xlabel("step"); bx.set_ylabel("defect"); bx.legend(loc="lower left"); bx.set_ylim(-0.02, 1.55)
    for a_ in (ax, bx): a_.grid(alpha=0.3)
    figd = os.path.join(os.path.dirname(__file__), "..", "figures"); os.makedirs(figd, exist_ok=True)
    fig.tight_layout(); save_figure(fig, os.path.join(figd, os.path.basename(os.path.normpath(run_dir)) + "_defect.png"), runs=[os.path.basename(os.path.normpath(run_dir))], dpi=150)


if __name__ == "__main__":
    main(sys.argv[1])
