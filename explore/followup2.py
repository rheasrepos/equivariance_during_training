"""EXPLORATORY (Nov 26): follow-ups (22b) and (15b), rules fixed first in notes/observations.md.
Usage:  python explore/followup2.py          Writes notes/followup2.md
"""
import glob, os, sys
import numpy as np
import torch
import torch.nn.functional as F
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "src")); sys.path.insert(0, HERE)
from common import ROOT
from model import frequency_projector
from representations import load_run, model_at
from restrict_summary import load as rs_load
from loose_ends import X, S, P, logits, clean_idx, logit_freqs, probe_r2


@torch.no_grad()
def attn_mid(model, const=None):
    """Residual stream at '=' after attention, recomputed from the weights; const: per-head weights (H, 3) to use instead."""
    at = model.attn; d = model.embed.weight.shape[1]; H = at.num_heads; dh = d // H
    h0 = F.embedding(X, model.restrict.embed(model.embed.weight, model.n_vocab)) + model.pos[:3]       # (N, 3, d)
    Wq, Wk, Wv = at.in_proj_weight.split(d, 0)
    q = (h0[:, -1] @ Wq.T).view(-1, H, dh); k = (h0 @ Wk.T).view(-1, 3, H, dh); v = (h0 @ Wv.T).view(-1, 3, H, dh)
    w = torch.softmax(torch.einsum("nhd,njhd->nhj", q, k) / dh ** 0.5, -1)                              # (N, H, 3)
    if const is not None: w = torch.as_tensor(const, dtype=w.dtype)[None].expand_as(w)
    out = torch.einsum("nhj,njhd->nhd", w, v).reshape(-1, d) @ at.out_proj.weight.T
    if at.out_proj.bias is not None: out = out + at.out_proj.bias
    return (h0[:, -1] + out).numpy().astype(np.float64), w.mean(0).numpy()


@torch.no_grad()
def check_attn():
    L = ["## (22b) Attention with constant weights (zp113_tf_s0-s4)", "",
         "| seed (k) | max held-out R^2 after attention: real weights / constant weights | std of the '=' -> a weight over pairs (end) |",
         "|---|---|---|"]
    k_ok = 0
    for i in range(5):
        run = load_run(f"zp113_tf_s{i}"); tr, te = run["tr"], run["te"]
        k1 = logit_freqs(logits(model_at(run, run["steps"][-1])), te, 1)[0]; w = 2 * np.pi * k1 / P
        y = np.stack([np.cos(w * S), np.sin(w * S)], 1)
        st = np.array(run["steps"]); pick = sorted({int(st[np.argmin(abs(st - t))]) for t in np.geomspace(100, st[-1], 30)})
        best_r = best_c = -np.inf
        for s in pick:
            m = model_at(run, s)
            real, wbar = attn_mid(m)
            h0 = F.embedding(X, m.restrict.embed(m.embed.weight, m.n_vocab)) + m.pos[:3]
            mask = torch.triu(torch.ones(3, 3, dtype=torch.bool), 1)
            ref = (h0 + m.attn(h0, h0, h0, attn_mask=mask, need_weights=False)[0])[:, -1].numpy()
            if np.abs(real - ref).max() > 1e-3: sys.exit(f"sanity check failed for {run['name']} step {s}: recomputed attention != model")
            const, _ = attn_mid(m, wbar)
            best_r = max(best_r, probe_r2(real, y, tr, te)); best_c = max(best_c, probe_r2(const, y, tr, te))
        m = model_at(run, run["steps"][-1])
        at = m.attn; d = m.embed.weight.shape[1]; Hh = at.num_heads; dh = d // Hh
        h0 = F.embedding(X, m.restrict.embed(m.embed.weight, m.n_vocab)) + m.pos[:3]
        Wq, Wk, _ = at.in_proj_weight.split(d, 0)
        q = (h0[:, -1] @ Wq.T).view(-1, Hh, dh); k = (h0 @ Wk.T).view(-1, 3, Hh, dh)
        wa = torch.softmax(torch.einsum("nhd,njhd->nhj", q, k) / dh ** 0.5, -1)[:, :, 0].std(0).mean().item()
        k_ok += best_c < 0.2
        L.append(f"| s{i} ({k1}) | {best_r:.3f} / {best_c:.3f} | {wa:.3f} |")
    return L + ["", f"Recomputed attention matches the model at every checkpoint (sanity). Rule (constant weights < 0.2 in 5 of 5): "
                f"**{k_ok} / 5 -> {'met' if k_ok == 5 else 'not met'}**.", ""]


@torch.no_grad()
def check_dropout():
    rows = []
    for p in sorted(glob.glob(os.path.join(ROOT, "runs", "zp113_restr*_fdrop05_*"))):
        n = os.path.basename(p)
        if not os.path.isdir(p) or not os.path.exists(os.path.join(p, "certificates.npz")): continue
        r = rs_load(n)
        if r is None or r["clean"][-1] < 0.99: continue
        run = load_run(n); m = model_at(run, run["steps"][-1]); ci = clean_idx(run)
        allowed = [int(k) for k in str(run["cfg"]["embed_freqs"]).split(",")]
        Pm = frequency_projector(P, allowed).double()
        names = ["embed"] if hasattr(m, "embed") else ["embed_a", "embed_b"]
        orig = {nm: getattr(m, nm).weight.detach().clone() for nm in names}
        acc = lambda: float((logits(m)[ci].argmax(1) == S[ci]).mean())
        base = acc(); res = {}
        for mode in ("allowed", "outside"):
            for nm in names:
                W = orig[nm].double(); E = W[:P]; mu = E.mean(0, keepdim=True); PE = Pm @ E
                newE = PE if mode == "allowed" else E - PE + mu
                getattr(m, nm).weight[:P] = newE.float()
            res[mode] = acc()
            for nm in names: getattr(m, nm).weight.copy_(orig[nm])
        rows.append((n, base, res["allowed"], res["outside"]))
    n = len(rows); a = sum(abs(x[2] - x[1]) < 0.01 for x in rows); b = sum(x[3] < 0.10 for x in rows)
    ok = n and a >= 2 * n / 3 and b >= 2 * n / 3
    L = ["## (15b) Does Fourier dropout use the power outside its allowed frequencies?", "",
         f"{n} fdrop05 runs ending >= 99% clean. Keeping ONLY the allowed frequencies changes clean accuracy by < 1 point in "
         f"**{a} / {n}**; keeping ONLY the non-allowed ones drops it below 10% in **{b} / {n}** -> rule **{'met' if ok else 'not met'}**.", "",
         "| run | clean acc | only allowed | only non-allowed |", "|---|---|---|---|"]
    L += [f"| {x[0]} | {x[1]:.3f} | {x[2]:.3f} | {x[3]:.3f} |" for x in rows]
    return L + [""]


if __name__ == "__main__":
    out = ["# Follow-ups to informative misses (explore/followup2.py) - EXPLORATORY", "",
           "Rules fixed first in notes/observations.md (Nov 26).", ""] + check_attn() + check_dropout()
    open(os.path.join(ROOT, "notes", "followup2.md"), "w").write("\n".join(out) + "\n")
    print("\n".join(l for l in out if "Rule" in l or "rule **" in l)); print("wrote notes/followup2.md")
