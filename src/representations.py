"""What do the network's internal representations look like, and what IS the template?

The equivariance defect only looks at output scores. This script looks inside, at four things, for the
checkpoints that matter (start, end of memorization, the jump in held-out accuracy, end of training):

  1. PCA of the number embeddings (Lecture 7). For a+b mod p after grokking, the top components trace circles.
  2. Representational similarity matrix (RSM): cosine similarity between the embedding rows of every two elements
     g, h. If the network has learned the rule, similarity should depend only on g^-1 h (for Z_p: on h - g),
     so the matrix becomes constant along its (wrapped) diagonals. "rule-shaped" = share of the matrix's variance
     explained by averaging over those diagonals (1 = exactly rule-shaped).
  3. Gradient similarity: cosine similarity between the training-loss gradients of every two embedding rows.
     Shows which elements the training signal is moving together.
  4. The template itself, and whether one template is enough:
       - every held-out pair's scores, centered and lined up so the correct answer is at offset 0 (delta_ab), drawn
         as a band (10-90% of pairs) around the template fbar (their mean over training pairs). No clustering is
         involved: fbar is an exact, deterministic average - the single profile closest (least squares) to all pairs.
       - k-means on the lined-up profiles, k = 1..6: share of energy left unexplained with k templates instead
         of one. k = 1 uses the held-out pairs' own mean, so it can sit a little below the defect (whose template comes
         from the training pairs). If extra templates explain a lot more, the
         network uses several score shapes (e.g. one per sum) rather than one rule.

  5. Covariance matrices (Lecture 7):
       - embedding covariance between elements, K = Ec Ec^T / d  (p x p, Ec = centered embeddings). Its
         eigenvectors are the PCA directions; for a rule-following Z_p network K is circulant, its eigenvectors are
         Fourier modes and its eigenvalues are the power at each frequency.
       - residual covariance over pairs of what the template does NOT explain, Sigma = cov(delta_ab - fbar) over
         held-out pairs (offset x offset). trace(Sigma) is the defect's numerator. Its eigen-spectrum says what the
         leftover is made of: a few large eigenvalues = a structured, systematic error (e.g. specific frequencies);
         a flat spectrum = noise-like error spread over many directions. Summarized by the participation ratio
         PR = (sum lambda)^2 / sum lambda^2  (= effective number of directions; out of p).

Across runs (all runs given with --runs, final checkpoints):
  - linear CKA between embedding matrices (rotation-invariant; works across different widths)
  - RSA: correlation between the runs' RSMs (embeddings), and between their gradient-similarity matrices.
    Raw gradient or embedding values cannot be compared across runs (each run's coordinate axes are arbitrary);
    similarity matrices and CKA do not depend on those axes, so they can.
  - the leftover's eigen-spectrum (cumulative share of residual variance vs number of directions) per run
  - the runs' final templates fbar on one plot
  - CKA of every checkpoint with that run's own final embedding, over training ("when does it settle")

Usage:
    python src/representations.py --runs zp113_tf_s0
    python src/representations.py --runs zp113_tf_s0 zp113_tf_s1 zp113_tf_s2 zp113_mlp_s0 zp113_tf_d256_s1 s5_mlp_s0
Writes figures/representations_<run>.png per run, figures/representations_across_runs.png when given 2+ runs,
and notes/representations.md (the numbers).
"""
import argparse, json, os, sys
import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import save_figure
from common import checkpoints, ckpt_step
from model import make_model
from groups import make_group
from defect import twirl_index

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")


# ---------- loading ----------
def load_run(name):
    d = os.path.join(ROOT, "runs", name)
    cfg = json.load(open(os.path.join(d, "config.json")))
    G = make_group(cfg.get("group", "zp"), cfg.get("p", 113))
    split = np.load(os.path.join(d, "split.npz"))
    ck = checkpoints(d)
    steps = [ckpt_step(f) for f in ck]
    m = np.load(os.path.join(d, "metrics.npz"))
    return dict(name=name, dir=d, cfg=cfg, G=G, tr=split["idx_train"], te=split["idx_test"], ckpts=dict(zip(steps, ck)),
                steps=steps, metrics={k: m[k] for k in m.files})


def model_at(run, step):
    model = make_model(run["cfg"]["model"], run["G"].n, run["cfg"])
    model.load_state_dict(torch.load(run["ckpts"][step], map_location="cpu")); return model.eval()


def embedding(model, n):
    E = model.embed.weight if hasattr(model, "embed") else model.embed_a.weight
    return E.detach().numpy()[:n].astype(np.float64)


def all_inputs(n):
    g, h = np.divmod(np.arange(n * n), n)
    return torch.tensor(np.stack([g, h, np.full(n * n, n)], 1))


def train_labels(run):
    c = run["G"].table.ravel()[run["tr"]]
    if run["cfg"].get("shuffle_labels"):          # reproduce train.py: first torch RNG call after manual_seed
        torch.manual_seed(run["cfg"]["seed"]); c = c[torch.randperm(len(c)).numpy()]
    return torch.tensor(c)


def key_checkpoints(run):
    """start, end of memorization (train acc >= 0.99), test-accuracy jump (held-out acc >= 0.5), end."""
    m, S = run["metrics"], np.array(run["steps"])
    nearest = lambda s: int(S[np.argmin(abs(S - s))])
    out = [("start", S[0])]
    mem = np.where(m["train_acc"] >= 0.99)[0]
    if len(mem): out.append(("memorized", nearest(m["step"][mem[0]])))
    grok = np.where(m["test_acc"] >= 0.5)[0]
    if len(grok): out.append(("held-out acc 50%", nearest(m["step"][grok[0]])))
    out.append(("end", S[-1]))
    seen, uniq = set(), []
    for lab, s in out:
        if s not in seen: uniq.append((lab, int(s))); seen.add(s)
    return uniq


# ---------- measures ----------
def cos_sim(X):
    X = X / (np.linalg.norm(X, axis=1, keepdims=True) + 1e-12); return X @ X.T


def rule_shaped(Rm, G):
    """Share of the RSM's (off-diagonal) variance explained by a function of g^-1 h alone."""
    n = G.n; inv = np.argmax(G.table == 0, 1)                      # inv[g]: table[g, inv[g]] = identity
    key = G.table[inv[:, None], np.arange(n)[None, :]]             # key[g, h] = g^-1 h
    off = key != 0
    v, k = Rm[off], key[off]
    means = np.bincount(k, v, minlength=n) / np.maximum(np.bincount(k, minlength=n), 1)
    tot = np.sum((v - v.mean()) ** 2)
    return 1 - np.sum((v - means[k]) ** 2) / max(tot, 1e-12)


def grad_similarity(model, run, n):
    x = all_inputs(n)[run["tr"]]; y = train_labels(run)
    model.zero_grad(); F.cross_entropy(model(x), y).backward()
    E = model.embed if hasattr(model, "embed") else model.embed_a
    return cos_sim(E.weight.grad.detach().numpy()[:n].astype(np.float64))


def lined_up(model, run):
    n = run["G"].n
    with torch.no_grad(): L = model(all_inputs(n)).numpy().astype(np.float64)
    L = L - L.mean(1, keepdims=True)
    return L[np.arange(n * n)[:, None], twirl_index(run["G"].table)]   # (n*n, n), column 0 = correct answer


def kmeans_unexplained(X, kmax=6, iters=30, seed=0):
    """Share of energy unexplained with k templates (k-means, k-means++ init), k = 1..kmax."""
    rng = np.random.default_rng(seed); tot = np.sum(X ** 2); out = []
    for k in range(1, kmax + 1):
        C = X[[rng.integers(len(X))]]
        while len(C) < k:                                           # k-means++
            d = np.min(((X[:, None] - C[None]) ** 2).sum(-1), 1)
            C = np.vstack([C, X[rng.choice(len(X), p=d / d.sum())]])
        for _ in range(iters):
            lab = np.argmin(((X[:, None] - C[None]) ** 2).sum(-1), 1)
            C = np.array([X[lab == j].mean(0) if np.any(lab == j) else C[j] for j in range(k)])
        lab = np.argmin(((X[:, None] - C[None]) ** 2).sum(-1), 1)
        out.append(np.sum((X - C[lab]) ** 2) / max(tot, 1e-12))
    return np.array(out)


def participation_ratio(lam):
    lam = np.clip(lam, 0, None); return float(lam.sum() ** 2 / max(np.sum(lam ** 2), 1e-24))


def residual_cov(X, fbar):
    R = X - fbar; R = R - R.mean(0); return R.T @ R / len(R)


def linear_cka(X, Y):
    X = X - X.mean(0); Y = Y - Y.mean(0)
    return np.linalg.norm(Y.T @ X) ** 2 / (np.linalg.norm(X.T @ X) * np.linalg.norm(Y.T @ Y) + 1e-12)


def rsa(R1, R2):
    iu = np.triu_indices_from(R1, 1); return np.corrcoef(R1[iu], R2[iu])[0, 1]


# ---------- figures ----------
def per_run(run, plt, max_pairs=3000):
    n = run["G"].n; ks = key_checkpoints(run); rows = []
    fig, ax = plt.subplots(len(ks), 7, figsize=(29, 4.0 * len(ks)), squeeze=False)
    rng = np.random.default_rng(0)
    te = run["te"] if len(run["te"]) <= max_pairs else rng.choice(run["te"], max_pairs, replace=False)
    m = run["metrics"]; S = m["step"]
    for i, (lab, s) in enumerate(ks):
        model = model_at(run, s); E = embedding(model, n)
        acc = m["test_acc"][np.argmin(abs(S - s))]
        # 1. PCA
        Ec = E - E.mean(0); U, sv, Vt = np.linalg.svd(Ec, full_matrices=False); P = Ec @ Vt[:4].T
        var = sv ** 2 / np.sum(sv ** 2)
        a = ax[i, 0]; a.scatter(P[:, 0], P[:, 1], c=np.arange(n), cmap="hsv", s=12)
        a.set_title(f"{lab} (step {s}, held-out acc {acc:.2f})\nPCA of embeddings: PC1-2 = {100*var[:2].sum():.0f}% of variance", fontsize=9)
        a.set_xlabel("PC1"); a.set_ylabel("PC2"); a.set_aspect("equal", "datalim")
        a = ax[i, 1]; a.scatter(P[:, 2], P[:, 3], c=np.arange(n), cmap="hsv", s=12)
        a.set_title(f"PC3-4 = {100*var[2:4].sum():.0f}% (color = element index)", fontsize=9); a.set_aspect("equal", "datalim")
        # 2. RSM
        Rm = cos_sim(E); rs = rule_shaped(Rm, run["G"])
        a = ax[i, 2]; im = a.imshow(Rm, cmap="RdBu_r", vmin=-1, vmax=1)
        a.set_title(f"representational similarity (cosine)\nrule-shaped = {rs:.2f}", fontsize=9); fig.colorbar(im, ax=a, fraction=0.046)
        # 3. gradient similarity
        Gm = grad_similarity(model, run, n); gs = rule_shaped(Gm, run["G"])
        a = ax[i, 3]; im = a.imshow(Gm, cmap="RdBu_r", vmin=-1, vmax=1)
        a.set_title(f"gradient similarity (training loss)\nrule-shaped = {gs:.2f}", fontsize=9); fig.colorbar(im, ax=a, fraction=0.046)
        # 4. template + band, and k-means
        Fm = lined_up(model, run); fbar = Fm[run["tr"]].mean(0); X = Fm[te]
        lo, hi = np.percentile(X, [10, 90], 0); off = np.arange(n)
        if n % 2 == 1 and run["cfg"].get("group", "zp") == "zp":   # Z_p: show offsets -p/2..p/2, answer in the middle
            off = (np.arange(n) + n // 2) % n; xs = np.arange(n) - n // 2
        else:
            xs = np.arange(n)
        a = ax[i, 4]; a.fill_between(xs, lo[off], hi[off], color="C0", alpha=0.3, label="10-90% of held-out pairs")
        a.plot(xs, fbar[off], c="k", lw=1.5, label="shared pattern fbar (mean of train pairs)")
        dfec = np.sum((X - fbar) ** 2) / np.sum(X ** 2); km = kmeans_unexplained(X - 0.0)
        a.set_title(f"lined-up scores (offset 0 = correct); defect {dfec:.2f}\nunexplained with k=1..6 shared patterns: "
                    + " ".join(f"{v:.2f}" for v in km), fontsize=8)
        a.set_xlabel("offset from correct answer" if run["cfg"].get("group", "zp") == "zp" else "offset (group element s)")
        if i == 0: a.legend(fontsize=7)
        # 5. covariances
        K = Ec @ Ec.T / Ec.shape[1]; lamK = np.sort(np.linalg.eigvalsh(K))[::-1]
        a = ax[i, 5]; v = np.abs(K).max(); im = a.imshow(K, cmap="RdBu_r", vmin=-v, vmax=v); fig.colorbar(im, ax=a, fraction=0.046)
        a.set_title(f"embedding covariance (element x element)\ntop 4 eigenvalues = {100*lamK[:4].sum()/lamK.sum():.0f}%;  "
                    f"rule-shaped = {rule_shaped(K, run['G']):.2f}", fontsize=8)
        Sig = residual_cov(X, fbar); lamS = np.sort(np.linalg.eigvalsh(Sig))[::-1]; pr = participation_ratio(lamS)
        a = ax[i, 6]; v = np.abs(Sig).max() + 1e-12
        im = a.imshow(Sig[np.ix_(off, off)], cmap="RdBu_r", vmin=-v, vmax=v, extent=[xs[0], xs[-1], xs[-1], xs[0]])
        fig.colorbar(im, ax=a, fraction=0.046)
        a.set_title(f"covariance of the leftover (offset x offset)\ntop 4 directions = {100*lamS[:4].sum()/max(lamS.sum(),1e-24):.0f}%;  "
                    f"effective directions = {pr:.0f} / {n}", fontsize=8)
        rows.append(dict(run=run["name"], when=lab, step=s, test_acc=float(acc), pca12=float(var[:2].sum()),
                         rsm_rule=float(rs), grad_rule=float(gs), defect=float(dfec), kmeans=km.tolist(),
                         res_top4=float(lamS[:4].sum() / max(lamS.sum(), 1e-24)), res_pr=pr))
    fig.suptitle(run["name"], fontsize=12); fig.tight_layout()
    path = os.path.join(ROOT, "figures", f"representations_{run['name']}.png"); save_figure(fig, path, runs=[run["name"]], dpi=110); plt.close(fig)
    print("wrote", os.path.relpath(path, ROOT)); return rows


def across(runs, plt, tag=""):
    names = [r["name"] for r in runs]; k = len(runs)
    finals = [model_at(r, r["steps"][-1]) for r in runs]
    Es = [embedding(m, r["G"].n) for m, r in zip(finals, runs)]
    Gs = [grad_similarity(m, r, r["G"].n) for m, r in zip(finals, runs)]
    C = np.full((k, k), np.nan); A = np.full((k, k), np.nan); B = np.full((k, k), np.nan)
    for i in range(k):
        for j in range(k):
            if runs[i]["G"].n == runs[j]["G"].n:
                C[i, j] = linear_cka(Es[i], Es[j]); A[i, j] = rsa(cos_sim(Es[i]), cos_sim(Es[j])); B[i, j] = rsa(Gs[i], Gs[j])
    fig, ax = plt.subplots(2, 3, figsize=(22, 13)); ax = ax.ravel()
    for a, M, t in [(ax[0], C, "linear CKA of final embeddings"), (ax[1], A, "RSA: correlation of embedding similarity matrices"),
                    (ax[4], B, "RSA: correlation of gradient similarity matrices")]:
        im = a.imshow(M, vmin=0, vmax=1, cmap="viridis"); fig.colorbar(im, ax=a, fraction=0.046)
        a.set_xticks(range(k)); a.set_xticklabels(names, rotation=60, ha="right", fontsize=7)
        a.set_yticks(range(k)); a.set_yticklabels(names, fontsize=7); a.set_title(t + "\n(blank = different groups)", fontsize=9)
        for i in range(k):
            for j in range(k):
                if not np.isnan(M[i, j]): a.text(j, i, f"{M[i, j]:.2f}", ha="center", va="center", fontsize=6, color="w")
    for r, m in zip(runs, finals):                                      # final templates
        Fm = lined_up(m, r); fbar = Fm[r["tr"]].mean(0); n = r["G"].n
        if r["cfg"].get("group", "zp") == "zp" and n % 2:
            off = (np.arange(n) + n // 2) % n; ax[2].plot(np.arange(n) - n // 2, fbar[off] / np.abs(fbar).max(), lw=1, label=r["name"])
    ax[2].set_title("final shared patterns fbar (Z_p runs, scaled to max 1)", fontsize=9); ax[2].set_xlabel("offset from correct answer"); ax[2].legend(fontsize=6)
    for r, Ef in zip(runs, Es):                                         # settling over training
        S = r["steps"][::3] + [r["steps"][-1]]
        ax[3].plot(S, [linear_cka(embedding(model_at(r, s), r["G"].n), Ef) for s in S], label=r["name"], lw=1)
    ax[3].set_xscale("log"); ax[3].set_xlabel("step"); ax[3].set_ylabel("CKA with own final embedding")
    ax[3].set_title("when does each run's representation settle?", fontsize=9); ax[3].legend(fontsize=6); ax[3].grid(alpha=0.3)
    for r, m in zip(runs, finals):                                      # what the leftover is made of
        Fm = lined_up(m, r); fbar = Fm[r["tr"]].mean(0); lam = np.sort(np.linalg.eigvalsh(residual_cov(Fm[r["te"]], fbar)))[::-1]
        ax[5].plot(np.arange(1, len(lam) + 1), np.cumsum(lam) / lam.sum(), lw=1,
                   label=f"{r['name']} (effective directions {participation_ratio(lam):.0f})")
    ax[5].plot([1, max(r["G"].n for r in runs)], [0, 1], c="0.6", ls=":", label="perfectly flat (noise-like)")
    ax[5].set_xscale("log"); ax[5].set_xlabel("number of directions"); ax[5].set_ylabel("cumulative share of leftover variance")
    ax[5].set_title("what is the leftover made of? (final checkpoints)\nfast rise = few systematic directions; near the dotted line = noise-like", fontsize=9)
    ax[5].legend(fontsize=6); ax[5].grid(alpha=0.3)
    fig.tight_layout(); path = os.path.join(ROOT, "figures", f"representations_across_runs{'_' + tag if tag else ''}.png"); save_figure(fig, path, runs=names, dpi=110); plt.close(fig)
    print("wrote", os.path.relpath(path, ROOT)); return names, C, A, B


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--runs", nargs="+", required=True)
    ap.add_argument("--tag", default="", help="suffix for the across-runs figure and notes file, e.g. penalty or widths")
    a = ap.parse_args()
    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    os.makedirs(os.path.join(ROOT, "figures"), exist_ok=True); os.makedirs(os.path.join(ROOT, "notes"), exist_ok=True)
    runs = [load_run(n) for n in a.runs]; rows = []
    for r in runs: rows += per_run(r, plt)
    lines = ["# Representations (src/representations.py)", "",
             "rule-shaped = share of a similarity matrix's variance explained by g^-1 h alone (1 = exactly rule-shaped).",
             "k-means: share of energy unexplained with k = 1..6 templates (k = 1 is about the equivariance defect).", "",
             "leftover: covariance of what the template does not explain; top-4 share and effective number of directions (participation ratio).", "",
             "| run | checkpoint | step | held-out acc | PCA 1-2 | embedding rule-shaped | gradient rule-shaped | defect | unexplained, k=1..6 | leftover top-4 | leftover eff. directions |",
             "|---|---|---|---|---|---|---|---|---|---|---|"]
    for w in rows:
        lines.append(f"| {w['run']} | {w['when']} | {w['step']} | {w['test_acc']:.2f} | {w['pca12']:.2f} | {w['rsm_rule']:.2f} | "
                     f"{w['grad_rule']:.2f} | {w['defect']:.2f} | {' '.join(f'{v:.2f}' for v in w['kmeans'])} | {w['res_top4']:.2f} | {w['res_pr']:.0f} |")
    if len(runs) > 1:
        names, C, A, B = across(runs, plt, a.tag)
        lines += ["", "## Across runs (final checkpoints): linear CKA / RSA of embeddings / RSA of gradients", "", "| | " + " | ".join(names) + " |",
                  "|---" * (len(names) + 1) + "|"]
        for i, nm in enumerate(names):
            lines.append(f"| {nm} | " + " | ".join("—" if np.isnan(C[i, j]) else f"{C[i, j]:.2f} / {A[i, j]:.2f} / {B[i, j]:.2f}" for j in range(len(names))) + " |")
    open(os.path.join(ROOT, "notes", f"representations{'-' + a.tag if a.tag else ''}.md"), "w").write("\n".join(lines) + "\n")
    print("\n".join(lines)); print(f"wrote notes/representations{'-' + a.tag if a.tag else ''}.md")


if __name__ == "__main__":
    main()
