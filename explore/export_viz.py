"""EXPLORATORY (Nov 24, designed with Rhea via pop-ups): export compact training-dynamics data for the interactive
3-D layer explorer (an HTML page built from these files; not a report figure).

For each run: ~32 log-spaced checkpoints; four layers drawn in 3-D:
  transformer: embedding rows (113 numbers), pre-ReLU MLP neurons at '=' (pairs), MLP output at '=' (pairs),
               readout rows W_U (113 answers)
  mlp:         embedding of a (113 numbers), pre-ReLU hidden (pairs), post-ReLU hidden (pairs), readout rows (113)
Axes ("fixed camera"): for each layer, the 3-D subspace that best carries [cos k1, sin k1, cos k2] of the layer's own
index (number a / answer c for number layers; cos(w a)+cos(w b), ... for pre-ReLU neurons; a+b for the output layers),
fitted ONCE on the final checkpoint and reused at every step (refitting per step would draw circles even from noise).
k1, k2 = the two frequencies carrying the most power in the final model's logits over test pairs. "share" = fraction of the layer's variance in that space.
Course links (Rhea, Nov 24: only quantities that are part of the real models and training runs, no hypothetical
classifiers or ablations), per step:
  margin      the model's own logit margin per pair, correct logit minus the best wrong logit (the multiclass SVM margin
              of the readout; >0 means correct). Sampled pairs as int8, plus quantiles over all test pairs.
  logistic    the readout + softmax + cross-entropy IS multinomial logistic regression on the last layer (train loss = its
              negative log-likelihood); train / test loss from metrics.npz.
  weight size squared L2 norm of all parameters and of the number embeddings (weight decay, AdamW's decoupled form:
              related to, but not the same as, a ridge / L2 penalty).
  PCA         share of each layer's variance in its top-3 principal directions (a description of the real activations),
              next to the fixed camera's share.
  additive    the real logits split exactly into Fourier frequencies over the answer c: share of test-pair logit power
              per frequency (the "weighted vote" of the clocks, like the weighted sum in boosting).
Fairness additions (Nov 25, Rhea's choice after asking whether the layers show the same space -- they do not):
  pca     each layer's own top-3 principal directions AT EACH STEP (sign-aligned with the previous step; the order of
          directions can still swap), an unbiased view that is not aimed at a clock
  shared  the layers that live in the SAME vector space drawn in ONE common basis (same directions), so their overlap in
          direction is literal; each layer keeps its own scale in the file (`scales`) so small layers are not lost to
          rounding, and the page can draw them at their own size or at true relative size: transformer -> embedding rows, MLP output, readout rows (the 128-d residual stream); MLP -> post-ReLU
          hidden and readout rows (the 512-d hidden space). Basis = top-3 directions of the pooled final-checkpoint points
          (each layer centered and scaled to equal total variance for the fit only); points are projected uncentered.
  true scale: each layer's per-step scale is kept, so the page can show size on one scale across steps.
Nov 26 additions (Rhea, pop-ups):
  defect panel  per step, the twirled logit profiles F[(a,b), s] = centered logit of answer a+b+s (s = offset from the
                correct answer) of 40 fixed held-out pairs (20 whose swap (b,a) was trained on, 20 clean), and their mean
                over TRAIN pairs (the ideal, as in src/defect.py with fit_pairs = train). defect = mean ||F - mean||^2 /
                mean ||F||^2 over held-out pairs; recomputed here (defect_chk) and compared with defect.npz.
  swap split    per step, held-out accuracy on swap-seen vs clean pairs; per sampled pair, whether its swap was trained on.
  ladder        runs at 80% / 40% / 30% / 10% data, to see generalization slow down and then fail.
Coordinates are stored as int8 with one scale per layer and step (about 1% resolution), base64-encoded.
Dec 2 (Rhea): MLP runs also export "ab": a's and b's contributions to the hidden pre-activations, A[n] = W_a E_a[n] and
  B[n] = W_b E_b[n], in one basis fitted once on the final checkpoint (both live in the 512-d neuron-input space), plus
  the mean cosine between A[n] and B[n] over numbers n and the size ratio |B| / |A|.
Usage:  python explore/export_viz.py            (needs torch; about a minute per run)
Writes explore/viz_data/<run>.json
"""
import base64, json, os, sys
import numpy as np
import torch
import torch.nn.functional as F
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))
from common import ROOT
from representations import all_inputs, load_run, model_at

RUNS = [("zp113_tf_s0", "Baseline transformer: memorizes, then groks"),
        ("zp113_mlp_frac0.8_wd0_comm1_s0", "No-weight-decay MLP: 100% correct, never cleans up"),
        ("zp113_restr2_tfnowd_hardro_top1_s1", "Restricted to ONE frequency (hard + readout), no weight decay: clean"),
        ("zp113_restr_tfwd_fdrop05_key_s2", "Fourier dropout: correct but not clean, then drifts"),
        ("zp113_restr2_mlp30_soft1_top2_s0", "MLP, soft penalty, 2 frequencies: reaches 100%, loses it"),
        ("zp113_tf_symnormneg1_s0", "Scale-free symmetry PENALTY: generalization blocked"),
        ("zp113_tf_ungrok30k_s0", "Un-grok: output penalty on a grokked net for 30k steps, then off"),
        ("zp113_mlp_frac0.8_wd0_s0", "MLP, 80% data, no weight decay, no commutativity loss"),
        ("zp113_mlp_s0", "MLP, 40% data, weight decay 1: groks"),
        ("zp113_modl_plain_f30_wd1_s0", "MLP (modular-learner plain arm), 30% data, weight decay 1: groks late"),
        ("zp113_modl_plain_f10_wd1_s0", "MLP (modular-learner plain arm), 10% data, weight decay 1: never generalizes in 30k steps")]
N_PROF = 20
N_FRAMES, N_PAIRS, P = 32, 600, 113


def frames(steps):
    s = np.array(steps); want = np.unique(np.r_[0, np.geomspace(max(s[1], 1), s[-1], N_FRAMES - 1)])
    return sorted({int(s[np.argmin(abs(s - w))]) for w in want})


def basis(X, T):
    Xc = X - X.mean(0, keepdims=True); Q, _ = np.linalg.qr(Xc.T @ T); return Q


def proj(X, Q):
    Xc = X - X.mean(0, keepdims=True); Y = Xc @ Q
    return Y, float((Y ** 2).sum() / max((Xc ** 2).sum(), 1e-12))


def enc(Y):
    s = float(np.abs(Y).max()) or 1.0
    return dict(scale=s, b64=base64.b64encode(np.round(Y / s * 127).astype(np.int8).tobytes()).decode())


def enc_s(Y, s):
    return base64.b64encode(np.round(np.clip(Y / s, -1, 1) * 127).astype(np.int8).tobytes()).decode()


def pca_dirs(X, prev):
    Xc = X - X.mean(0, keepdims=True); _, _, Vt = np.linalg.svd(Xc, full_matrices=False); V = Vt[:3]
    if prev is not None:
        for j in range(3):
            if V[j] @ prev[j] < 0: V[j] = -V[j]
    return Xc @ V.T, V


def pca3(X):
    Xc = X - X.mean(0, keepdims=True); sv = np.linalg.svd(Xc, compute_uv=False)
    return float((sv[:3] ** 2).sum() / max((sv ** 2).sum(), 1e-12))


@torch.no_grad()
def logit_stats(model, x, table, te, pairs):
    L = model(x).numpy().astype(np.float64); y = table.ravel()
    corr = L[np.arange(len(y)), y]; Lw = L.copy(); Lw[np.arange(len(y)), y] = -np.inf; marg = corr - Lw.max(1)
    Lt = L[te] - L[te].mean(1, keepdims=True); Pw = np.abs(np.fft.rfft(Lt, axis=1)) ** 2      # over answers c
    Pw = Pw[:, 1:].sum(0); Pw = Pw / max(Pw.sum(), 1e-12)                                       # frequencies 1..56
    q = np.quantile(marg[te], [0.05, 0.25, 0.5, 0.75, 0.95])
    return marg[pairs], q.tolist(), float((marg[te] > 0).mean()), Pw.tolist()


@torch.no_grad()
def defect_view(model, x, table, tr, te, prof, swap_te):
    """Twirled profiles (as src/defect.py): F[(a,b), s] = centered logit of answer table[a,b]+s; mean over train pairs."""
    from defect import twirl_index
    L = model(x).numpy().astype(np.float64); L = L - L.mean(1, keepdims=True)
    Fm = L[np.arange(L.shape[0])[:, None], twirl_index(table)]
    fbar = Fm[tr].mean(0); d = float(np.mean(((Fm[te] - fbar) ** 2).sum(1)) / max(np.mean((Fm[te] ** 2).sum(1)), 1e-12))
    ok = L[te].argmax(1) == table.ravel()[te]
    return dict(prof=enc(Fm[prof]), fbar=fbar.round(4).tolist(), defect_chk=d,
                acc_swap=float(ok[swap_te].mean()), acc_clean=float(ok[~swap_te].mean()))


@torch.no_grad()
def layers(model, kind, x, pairs):
    if kind == "transformer":
        h = F.embedding(x, model.restrict.embed(model.embed.weight, model.n_vocab)) + model.pos[: x.shape[1]]
        mask = torch.triu(torch.ones(x.shape[1], x.shape[1], dtype=torch.bool), 1)
        a, _ = model.attn(h, h, h, attn_mask=mask, need_weights=False); h = h + a
        pre = model.mlp_in(h)[:, -1]; out = model.mlp_out(F.relu(pre))
        E = model.restrict.embed(model.embed.weight, model.n_vocab)[:P]; U = model.restrict.unembed(model.unembed.weight)
        # Nov 27 (Rhea): 5th layer = the residual stream at '=' after attention (input to the MLP); drawn between 0 and 1
        return [t.detach() for t in (E, pre[pairs], out[pairs], U, h[:, -1][pairs])]      # unembed can be the Parameter itself
    E = model.restrict.embed(model.embed_a.weight, model.n_vocab)[:P]
    eb = model.restrict.embed(model.embed_b.weight, model.n_vocab)
    pre = model.hidden(torch.cat([E[x[:, 0]], eb[x[:, 1]]], -1))
    return [t.detach() for t in (E, pre[pairs], F.relu(pre)[pairs], model.restrict.unembed(model.unembed.weight))]


@torch.no_grad()
def attn_mean(model, x):
    """Attention from '=' to (a, b, '='), averaged over heads and over all pairs (transformer only)."""
    h = F.embedding(x, model.restrict.embed(model.embed.weight, model.n_vocab)) + model.pos[: x.shape[1]]
    mask = torch.triu(torch.ones(x.shape[1], x.shape[1], dtype=torch.bool), 1)
    _, w = model.attn(h, h, h, attn_mask=mask, need_weights=True, average_attn_weights=True)
    return w[:, -1].mean(0).tolist()


GROUPS = {"transformer": [("embedding", ("embed.", "pos")), ("attention", ("attn.",)), ("MLP", ("mlp_in.", "mlp_out.")), ("readout", ("unembed.",))],
          "mlp": [("embedding", ("embed_a.", "embed_b.")), ("MLP", ("hidden.",)), ("readout", ("unembed.",))]}


def part_norms(model, kind):
    """Nov 27: the weights of each part of the network, flattened (for 'how much did this part change')."""
    sd = model.state_dict(); out = {}
    for g, pre in GROUPS.get(kind, []):
        ks = [k for k in sd if k.startswith(pre) and sd[k].is_floating_point()]
        if ks: out[g] = torch.cat([sd[k].detach().double().flatten() for k in ks]).numpy()
    return out


@torch.no_grad()
def ab_inputs(model):
    """Dec 2 (Rhea: "where is b?"): MLP only. The hidden pre-activation is W_h [E_a[a]; E_b[b]] + bias = A[a] + B[b] + bias,
    with A = E_a W_a^T and B = E_b W_b^T (W_a, W_b = the two halves of W_h). A[n] and B[n] are 512-d vectors in the SAME
    space (the neurons' input), so a's and b's tables can be drawn on top of each other there."""
    d = model.embed_a.weight.shape[1]; W = model.hidden.weight
    Ea = model.restrict.embed(model.embed_a.weight, model.n_vocab)[:P]; Eb = model.restrict.embed(model.embed_b.weight, model.n_vocab)[:P]
    return (Ea @ W[:, :d].T).double().numpy(), (Eb @ W[:, d:].T).double().numpy()


def export(name, title):
    run = load_run(name); kind = run["cfg"]["model"]; x = all_inputs(P)
    if kind == "mlp": x = x[:, :2]
    rng = np.random.default_rng(0); pairs = np.sort(rng.choice(P * P, N_PAIRS, replace=False))
    a, b = np.divmod(pairs, P); s = (a + b) % P; num = np.arange(P)
    D = np.load(os.path.join(run["dir"], "defect.npz"))
    # camera frequencies: the two that carry the most power in the FINAL model's real logits over test pairs (defect.npz's
    # key_freqs come from the embedding, which for Fourier dropout still holds frequencies the answer does not use)
    fp = np.array(logit_stats(model_at(run, run["steps"][-1]), x, run["G"].table, run["te"], np.arange(1))[3])
    kf = [int(k) + 1 for k in np.argsort(fp)[::-1][:2]]
    w1, w2 = (2 * np.pi * k / P for k in kf)
    T_num = np.stack([np.cos(w1 * num), np.sin(w1 * num), np.cos(w2 * num)], 1)
    T_pre = np.stack([np.cos(w1 * a) + np.cos(w1 * b), np.sin(w1 * a) + np.sin(w1 * b), np.cos(w2 * a) + np.cos(w2 * b)], 1)
    T_sum = np.stack([np.cos(w1 * s), np.sin(w1 * s), np.cos(w2 * s)], 1)
    targets = [T_num, T_pre, T_sum, T_num] + ([T_pre] if kind == "transformer" else [])
    fin = [L.numpy().astype(np.float64) for L in layers(model_at(run, run["steps"][-1]), kind, x, pairs)]
    Qs = [basis(X, T) for X, T in zip(fin, targets)]
    grp = [0, 4, 2, 3] if kind == "transformer" else [2, 3]
    pool = [(fin[k] - fin[k].mean(0)) / np.sqrt(((fin[k] - fin[k].mean(0)) ** 2).sum()) for k in grp]
    _, _, Vt = np.linalg.svd(np.concatenate(pool), full_matrices=False); B = Vt[:3].T            # (d, 3) shared basis
    prevV = [None] * len(fin); prevL = None; prevW = None
    if kind == "mlp":                       # one basis for a's and b's contributions, fitted once on the final checkpoint
        Af, Bf = ab_inputs(model_at(run, run["steps"][-1]))
        Qab = basis(np.concatenate([Af - Af.mean(0), Bf - Bf.mean(0)]), np.concatenate([T_num, T_num]))
    is_tr = np.isin(pairs, run["tr"]); m = run["metrics"]
    trs = set(np.asarray(run["tr"]).tolist()); te = np.asarray(run["te"])
    swap_of = lambda q: (q % P) * P + q // P
    swap_seen = np.array([swap_of(q) in trs for q in pairs]); swap_te = np.array([swap_of(q) in trs for q in te])
    r2 = np.random.default_rng(1)
    prof = np.r_[np.sort(r2.choice(te[swap_te], N_PROF, replace=False)), np.sort(r2.choice(te[~swap_te], N_PROF, replace=False))]
    out = dict(name=name, title=title, kind=kind, key_freqs=kf, weight_decay=run["cfg"].get("wd", 1.0), pairs=dict(a=a.tolist(), b=b.tolist(), train=is_tr.tolist(), swap_seen=swap_seen.tolist()),
               profiles=dict(a=(prof // P).tolist(), b=(prof % P).tolist(), swap_seen=[True] * N_PROF + [False] * N_PROF),
               layer_names=(["embedding (numbers a)", "MLP neurons, pre-ReLU", "MLP output at '='", "readout rows (answers c)",
                             "after attention, at '='"]
                            if kind == "transformer" else
                            ["embedding of a (numbers)", "hidden neurons, pre-ReLU", "hidden neurons, post-ReLU", "readout rows (answers c)"]),
               shared_layers=grp, frames=[])
    for st in frames(run["steps"]):
        mdl = model_at(run, st)
        Ls = [L.numpy().astype(np.float64) for L in layers(mdl, kind, x, pairs)]
        W = part_norms(mdl, kind)
        rel = lambda A, B: float(np.linalg.norm(A - B) / max(np.linalg.norm(B), 1e-12))
        change = [rel(L, P0) for L, P0 in zip(Ls, prevL)] if prevL is not None else None       # each drawn layer, full size
        pchange = {g: rel(W[g], prevW[g]) for g in W} if prevW is not None else None           # each part's weights
        prevL, prevW = Ls, W
        i = int(np.argmin(abs(m["step"] - st))); j = int(np.argmin(abs(D["step"] - st)))
        marg, q, pos, freq_power = logit_stats(mdl, x, run["G"].table, run["te"], pairs)
        fr = dict(step=st, train_acc=float(m["train_acc"][i]), test_acc=float(m["test_acc"][i]),
                  train_loss=float(m["train_loss"][i]), test_loss=float(m["test_loss"][i]),
                  defect=float(D["defect_eq_test"][j]), margin=enc(marg[:, None]), margin_q=q, margin_pos=pos,
                  freq_power=freq_power, param_sqnorm=float(sum((p.double() ** 2).sum() for p in mdl.parameters())),
                  embed_sqnorm=float((Ls[0] ** 2).sum()), layers=[], change=change, pchange=pchange,
                  **({"attn": attn_mean(mdl, x)} if kind == "transformer" else {}),
                  **defect_view(mdl, x, run["G"].table, np.asarray(run["tr"]), te, prof, swap_te))
        if abs(fr["defect_chk"] - fr["defect"]) > 0.02:
            print(f"  note: {name} step {st}: recomputed defect {fr['defect_chk']:.3f} vs defect.npz {fr['defect']:.3f}")
        for k, (X, Q) in enumerate(zip(Ls, Qs)):
            Y, share = proj(X, Q); Yp, prevV[k] = pca_dirs(X, prevV[k])
            fr["layers"].append(dict(share=share, pca3=pca3(X), pca=enc(Yp), **enc(Y)))
        S = [Ls[k] @ B for k in grp]; scs = [float(np.abs(Y).max()) or 1.0 for Y in S]   # one scale PER LAYER (Nov 25):
        fr["shared"] = dict(scale=max(scs), scales=scs, b64=[enc_s(Y, sc) for Y, sc in zip(S, scs)],   # a shared scale left small layers at 1-2 int8 levels
                            share=[float(((X - X.mean(0)) @ B).__pow__(2).sum() / max(((X - X.mean(0)) ** 2).sum(), 1e-12)) for X in (Ls[k] for k in grp)])
        if kind == "mlp":
            A_, B_ = ab_inputs(mdl); Ya, sa = proj(A_, Qab); Yb, sb = proj(B_, Qab); sc = float(max(np.abs(Ya).max(), np.abs(Yb).max())) or 1.0
            Ac, Bc = A_ - A_.mean(0), B_ - B_.mean(0)
            cosn = float(np.mean(np.sum(Ac * Bc, 1) / np.maximum(np.linalg.norm(Ac, axis=1) * np.linalg.norm(Bc, axis=1), 1e-12)))
            fr["ab"] = dict(scale=sc, a=enc_s(Ya, sc), b=enc_s(Yb, sc), share_a=sa, share_b=sb, cos=cosn,
                            size_ratio=float(np.linalg.norm(Bc) / max(np.linalg.norm(Ac), 1e-12)))
        out["frames"].append(fr)
    path = os.path.join(ROOT, "explore", "viz_data", f"{name}.json"); json.dump(out, open(path, "w"))
    print(f"{name}: {len(out['frames'])} frames, {os.path.getsize(path) / 1e3:.0f} kB")


if __name__ == "__main__":
    for n, t in RUNS:
        if len(sys.argv) == 1 or n in sys.argv[1:]: export(n, t)
