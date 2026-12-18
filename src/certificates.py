"""Certificates (direction E): how much of the network's held-out accuracy is explained by a symmetry, at every checkpoint.

Two explanations, from weaker to stronger. Both are fit on TRAIN pairs only and then used to certify TEST pairs.

  1. "product-only"   The output depends only on the product z = x*y (for Z_p: only on the sum a+b).
                      Ideal: G[z, c] = average logits over train pairs whose product is z.
  2. "equivariant"    The output is one shared template slid so the right answer lines up (what defect.py measures).
                      Ideal: fbar[s] = average over train pairs of the logits re-indexed by s = x^-1 z y^-1.
                      Explanation 2 implies explanation 1 (the template, slid, depends only on the product).

Certificate (same rule for both; proof in notes/bound.md). For a held-out pair with correct answer z, write the
network's centered logits as  f = ideal + delta. If
        margin of the ideal at that pair  >  max_{c != z} delta(c) - delta(z)
then the network is provably right on that pair. Certified accuracy = fraction of held-out pairs that pass.
It is sound: certified <= actual accuracy at every checkpoint (checked and reported below).
The gap between the two certificates measures what the stronger explanation misses.

Note: this evaluates the network on every held-out pair, so it is a faithfulness measure (how much accuracy the
explanation accounts for), not a compact proof of accuracy like Wu et al. (2025).

Usage:  python src/certificates.py runs/<name> [runs/<name2> ...]
Writes: runs/<name>/certificates.npz   and prints a soundness check per run.
Works for any group in src/groups.py and both models.
"""
import json, os, sys
import numpy as np
import torch

sys.path.insert(0, os.path.dirname(__file__))
from common import checkpoints, ckpt_step
from model import make_model
from groups import make_group
from defect import all_pair_logits, twirl_index


def certify(F, ideal, correct_col, pairs):
    """F, ideal: (n_pairs, n) logits in the same column order; correct_col: (n_pairs,) column of the right answer.
    Returns (certified fraction on `pairs`, relative leftover energy on `pairs`)."""
    r = np.arange(len(F))
    delta = F - ideal
    ideal_right = ideal[r, correct_col]
    ideal_other = ideal.copy(); ideal_other[r, correct_col] = -np.inf
    margin = ideal_right - ideal_other.max(1)
    d_right = delta[r, correct_col]
    d_other = delta.copy(); d_other[r, correct_col] = -np.inf
    ok = (margin > 0) & (d_other.max(1) - d_right < margin)
    energy = np.sum(delta[pairs] ** 2) / max(np.sum(F[pairs] ** 2), 1e-12)
    return float(ok[pairs].mean()), float(energy)


def run_one(run_dir):
    cfg = json.load(open(os.path.join(run_dir, "config.json")))
    G = make_group(cfg["group"], cfg.get("p", 113)); n = G.n; T = G.table
    sp = np.load(os.path.join(run_dir, "split.npz")); tr, te = sp["idx_train"], sp["idx_test"]
    x, y = np.divmod(np.arange(n * n), n); z = T[x, y]                     # correct answer per pair
    tw = twirl_index(T)                                                    # tw[pair, s] = x s y
    ck = checkpoints(run_dir)
    model = make_model(cfg["model"], n, cfg).eval()
    out = {k: [] for k in ["step", "acc_test", "cert_product", "leftover_product", "cert_equiv", "leftover_equiv"]}
    for f in ck:
        model.load_state_dict(torch.load(f, map_location="cpu"))
        L = all_pair_logits(model, n); L = L - L.mean(1, keepdims=True)
        out["step"].append(ckpt_step(f))
        out["acc_test"].append(float(np.mean(L[te].argmax(1) == z[te])))
        # 1. product-only: one average score vector per product value, from train pairs
        Gz = np.zeros((n, n)); cnt = np.bincount(z[tr], minlength=n)
        np.add.at(Gz, z[tr], L[tr]); Gz /= np.maximum(cnt, 1)[:, None]
        c, e = certify(L, Gz[z], z, te); out["cert_product"].append(c); out["leftover_product"].append(e)
        # 2. equivariant: re-index so column s means answer x s y; correct answer is s = identity (column 0)
        Fs = L[np.arange(n * n)[:, None], tw]; fbar = Fs[tr].mean(0)
        c, e = certify(Fs, np.broadcast_to(fbar, Fs.shape).copy(), np.zeros(n * n, int), te)
        out["cert_equiv"].append(c); out["leftover_equiv"].append(e)
    out = {k: np.array(v) for k, v in out.items()}
    np.savez(os.path.join(run_dir, "certificates.npz"), **out)
    bad_p = int(np.sum(out["cert_product"] > out["acc_test"] + 1e-9)); bad_e = int(np.sum(out["cert_equiv"] > out["acc_test"] + 1e-9))
    post = out["acc_test"] >= 0.99
    med = lambda k: f"{np.median(out[k][post]):.2f}" if post.any() else "—"
    print(f"{os.path.basename(run_dir.rstrip('/'))}: soundness violations (certified > actual): product-only {bad_p}, "
          f"equivariant {bad_e} of {len(out['step'])} checkpoints | after grokking (median): certified product-only "
          f"{med('cert_product')}, equivariant {med('cert_equiv')}; leftover product-only {med('leftover_product')}, "
          f"equivariant {med('leftover_equiv')}")


if __name__ == "__main__":
    for r in sys.argv[1:]:
        run_one(r)
