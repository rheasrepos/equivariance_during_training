"""Character-by-character model: does reading and writing numbers one digit at a time change how the rule is learned?

Task: a + b mod 100 (the cyclic group Z_100; any power of ten works via --modulus). Two ways to tokenize it:
    --tokens whole    every number is one token:   [37] [85] [=]            -> [22]          (like the toy networks)
    --tokens digits   one token per digit:         3 7 + 8 5 =              -> 2, then 2     (character by character)
With digits the answer is written one digit at a time, each digit seeing the ones already written.
--answer_order tens_first (how we write) or ones_first (how we add by hand; known to be easier for transformers).

Both versions are measured the same way at every checkpoint, on the same train/test split:
    accuracy        the most likely full answer is right
    defect          equivariance defect on held-out pairs (same definition as src/defect.py). For the digit model each
                    full answer's score is its total log-probability, e.g. score("22") = log P(2) + log P(2 | 2).
    certified       certified held-out accuracy (same rule as src/certificates.py, equivariant explanation)
So the two tokenizations can be compared directly: when each generalizes, and how exactly each follows the rule.

Usage:
    python src/digit_model.py --tokens whole  --name mod100_whole_s0
    python src/digit_model.py --tokens digits --name mod100_digits_s0
    python src/digit_model.py --tokens digits --answer_order ones_first --name mod100_digits_ones_first_s0
Writes runs/<name>/config.json, metrics.npz and figures/<name>.png
"""
import argparse, json, os, sys, time
import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from model import Transformer
from train import checkpoint_steps
from defect import equivariance_defect

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
PLUS, EQ = 10, 11          # digit model tokens: 0-9 digits, 10 '+', 11 '='


def digits_of(v, D):
    """(n,) integers -> (n, D) digits, most significant first."""
    return np.stack([(v // 10 ** k) % 10 for k in range(D - 1, -1, -1)], 1)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--name", required=True)
    ap.add_argument("--tokens", default="digits", choices=["digits", "whole"])
    ap.add_argument("--modulus", type=int, default=100, help="10, 100 or 1000")
    ap.add_argument("--answer_order", default="tens_first", choices=["tens_first", "ones_first"])
    ap.add_argument("--train_frac", type=float, default=0.3)
    ap.add_argument("--steps", type=int, default=30000)
    ap.add_argument("--lr", type=float, default=1e-3); ap.add_argument("--wd", type=float, default=1.0)
    ap.add_argument("--d_model", type=int, default=128); ap.add_argument("--n_layers", type=int, default=1)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    P = a.modulus; D = len(str(P)) - 1
    assert P == 10 ** D and D >= 1, "--modulus must be 10, 100 or 1000"
    torch.manual_seed(a.seed); rng = np.random.default_rng(a.seed)
    dev = "mps" if torch.backends.mps.is_available() else ("cuda" if torch.cuda.is_available() else "cpu")
    out = os.path.join(ROOT, "runs", a.name); os.makedirs(out, exist_ok=True)
    json.dump(vars(a), open(os.path.join(out, "config.json"), "w"), indent=2)

    N = P * P; x, y = np.divmod(np.arange(N), P); c = (x + y) % P
    perm = rng.permutation(N); tr, te = perm[: int(a.train_frac * N)], perm[int(a.train_frac * N):]
    np.savez(os.path.join(out, "split.npz"), idx_train=tr, idx_test=te)
    T = lambda z: torch.tensor(z, device=dev)

    if a.tokens == "whole":
        model = Transformer(P, d_model=a.d_model, d_mlp=4 * a.d_model, n_layers=a.n_layers, n_ctx=3).to(dev)
        X = T(np.stack([x, y, np.full(N, P)], 1)); Y = T(c)

        def loss_fn():
            return F.cross_entropy(model(X[tr]), Y[tr])

        @torch.no_grad()
        def score_table():                       # (N, P): one score per possible answer
            return model(X).cpu().numpy()
    else:
        model = Transformer(12, d_model=a.d_model, d_mlp=4 * a.d_model, n_layers=a.n_layers, n_ctx=2 * D + 2 + D).to(dev)
        question = np.concatenate([digits_of(x, D), np.full((N, 1), PLUS), digits_of(y, D), np.full((N, 1), EQ)], 1)
        ans = digits_of(c, D)                    # most significant first
        if a.answer_order == "ones_first": ans = ans[:, ::-1].copy()
        full = T(np.concatenate([question, ans], 1)); Q = question.shape[1]

        def loss_fn():                           # predict each answer digit from everything before it
            return sum(F.cross_entropy(model(full[tr, : Q + k]), full[tr, Q + k]) for k in range(D))

        # every possible answer, as the sequence of digits the model would write
        cand = digits_of(np.arange(P), D)
        if a.answer_order == "ones_first": cand = cand[:, ::-1].copy()

        @torch.no_grad()
        def score_table():
            """(N, P): score of answer v = sum of log-probabilities of its digits, written in order."""
            table = np.zeros((N, P), dtype=np.float32); qT = T(question)
            for k in range(D):
                for pre in sorted(set(tuple(r[:k]) for r in cand)):
                    seq = qT if k == 0 else torch.cat([qT, T(np.tile(np.array(pre), (N, 1)))], 1)
                    lp = torch.log_softmax(model(seq).float(), -1)[:, :10].cpu().numpy()       # (N, 10) next digit
                    rows = np.where((cand[:, :k] == np.array(pre)).all(1))[0] if k else np.arange(P)
                    table[:, rows] += lp[:, cand[rows, k]]
            return table

    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=a.wd, betas=(0.9, 0.98))
    log = {k: [] for k in ["step", "train_acc", "test_acc", "defect", "certified"]}
    ck = set(checkpoint_steps(a.steps)); t0 = time.time()
    for step in range(a.steps + 1):
        if step in ck:
            model.eval(); L = score_table(); pred = L.argmax(1)
            d, _, cert, _ = equivariance_defect(L, P, te, fit_pairs=tr)
            for k, v in zip(log, [step, (pred[tr] == c[tr]).mean(), (pred[te] == c[te]).mean(), d, cert]): log[k].append(float(v))
            print(f"step {step:6d}  train acc {log['train_acc'][-1]:.3f}  held-out acc {log['test_acc'][-1]:.3f}  "
                  f"defect {d:.3f}  certified {cert:.2f}  ({time.time() - t0:.0f}s)", flush=True)
            model.train()
        if step == a.steps: break
        loss = loss_fn(); opt.zero_grad(); loss.backward(); opt.step()
    np.savez(os.path.join(out, "metrics.npz"), **{k: np.array(v) for k, v in log.items()})
    torch.save(model.state_dict(), os.path.join(out, "final.pt"))

    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(8, 4.2)); s = log["step"]
    ax.plot(s, log["train_acc"], c="0.6", label="train accuracy"); ax.plot(s, log["test_acc"], c="k", lw=2, label="held-out accuracy")
    ax.plot(s, log["certified"], c="k", ls="-.", label="certified held-out accuracy"); ax.plot(s, log["defect"], c="C3", lw=2, label="equivariance defect (test)")
    ax.set_xscale("log"); ax.set_xlabel("step"); ax.grid(alpha=0.3); ax.legend(fontsize=8)
    ax.set_title(f"{a.name}: a + b mod {P}, tokens = {a.tokens}" + (f", {a.answer_order}" if a.tokens == "digits" else ""))
    fig.tight_layout(); os.makedirs(os.path.join(ROOT, "figures"), exist_ok=True)
    fig.savefig(os.path.join(ROOT, "figures", a.name + ".png"), dpi=150); print("wrote figures/" + a.name + ".png")


if __name__ == "__main__":
    main()
