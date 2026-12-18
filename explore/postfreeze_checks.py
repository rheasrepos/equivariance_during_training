"""EXPLORATORY (Nov 26, post-freeze): parts 23-25, rules fixed first in notes/observations.md.
Usage:  python explore/postfreeze_checks.py      (after the zp113_plus_s1/s2 and zp113_plusminus_s1/s2 runs)
Writes notes/postfreeze-checks.md. Part 23 needs no new runs; 24-25 use whichever plusminus seeds exist.
"""
import os, sys
import numpy as np
import torch
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "src")); sys.path.insert(0, HERE)
from common import ROOT
from representations import load_run, model_at, all_inputs
from neuron_paths import freq_shares

P = 113
A, B = np.divmod(np.arange(P * P), P)


def first_step(M, key, level):
    i = np.flatnonzero(M[key] >= level); return int(M["step"][i[0]]) if len(i) else None


@torch.no_grad()
def part23():
    L = ["## (23) Late re-tuning in the MLP (zp113_mlp_s0-s2)", "",
         "| run | first checkpoint with test >= 99% | tuned there | re-tune late (tuned there, tuned to another frequency at the end) | share | lose tuning after it (best share < 0.2 at some later checkpoint) |",
         "|---|---|---|---|---|---|"]
    counted = []
    for i in range(3):
        n = f"zp113_mlp_s{i}"; run = load_run(n); x = all_inputs(P); st = np.array(run["steps"])
        t99 = first_step(run["metrics"], "test_acc", 0.99)
        s0 = int(st[st >= t99][0])
        S0 = freq_shares(model_at(run, s0), x, P); S1 = freq_shares(model_at(run, int(st[-1])), x, P)
        b0, p0 = S0.argmax(0) + 1, S0.max(0); b1, p1 = S1.argmax(0) + 1, S1.max(0)
        tuned0 = p0 >= 0.5; late = tuned0 & (p1 >= 0.5) & (b1 != b0)
        later = st[st > s0]; pick = sorted({int(later[j]) for j in np.linspace(0, len(later) - 1, 20).astype(int)})
        low = np.zeros(S0.shape[1], bool)
        for s in pick: low |= freq_shares(model_at(run, s), x, P).max(0) < 0.2
        share = late.sum() / S0.shape[1]
        if i > 0: counted.append(share >= 0.05)
        L.append(f"| {n}{' (seen here; not counted)' if i == 0 else ''} | {s0} | {int(tuned0.sum())} | {int(late.sum())} | "
                 f"{share:.1%} | {int((low & tuned0).sum())} |")
    ok = all(counted)
    return L + ["", f"Rule (>= 5% re-tune late in BOTH s1 and s2): **{sum(counted)} / 2 -> {'met' if ok else 'not met'}**.", ""]


@torch.no_grad()
def neuron_info(m, op):
    x = torch.tensor(np.stack([A, np.full(P * P, P + 1 + op), B, np.full(P * P, P)], 1))
    Lg, h = m(x, return_hidden=True); Lg = Lg.numpy().astype(np.float64); y = (A + B) % P if op == 0 else (A - B) % P
    acc = float((Lg.argmax(1) == y).mean())
    Lt = Lg - Lg.mean(1, keepdims=True); pw = (np.abs(np.fft.rfft(Lt, axis=1)) ** 2)[:, 1:].sum(0)
    top = [int(j) + 1 for j in np.argsort(pw)[::-1][:5]]
    N = h["neurons"].numpy().astype(np.float64).reshape(P, P, -1); N = N - N.mean((0, 1))      # same as loose_ends part 20
    P2 = np.abs(np.fft.fft2(N, axes=(0, 1))) ** 2; idx = np.arange(P); per = []
    for k in range(1, P // 2 + 1):
        ok = (idx == 0) | (idx == k) | (idx == P - k); mask = ok[:, None] & ok[None, :]; mask[0, 0] = False
        per.append(P2[mask].sum(0))
    per = np.array(per) / np.maximum(P2.sum((0, 1)) - P2[0, 0], 1e-12)
    return dict(acc=acc, top=top, best=per.argmax(0) + 1, pur=per.max(0), N=N)


@torch.no_grad()
def parts24_25():
    L = ["## (24) '-' as a sign flip of b, (25) replication of 163", "",
         "| run | acc '+' / '-' | top-5 '+' | top-5 '-' | same set? | tuned under both | median r('a - b', 'a + (-b)') | token norms '+' / '-', cosine |",
         "|---|---|---|---|---|---|---|---|"]
    flip, same, n_runs = 0, 0, 0
    for i in range(3):
        n = f"zp113_plusminus_s{i}"
        if not os.path.exists(os.path.join(ROOT, "runs", n, "metrics.npz")): L.append(f"| {n} | (not trained yet) | | | | | | |"); continue
        run = load_run(n); m = model_at(run, run["steps"][-1]); n_runs += 1
        ip, im = neuron_info(m, 0), neuron_info(m, 1)
        both = (ip["pur"] > 0.5) & (im["pur"] > 0.5)
        negb = (-np.arange(P)) % P
        Np_flip = ip["N"][:, negb]                       # activation on 'a + (-b)' at position (a, b)
        r = [np.corrcoef(im["N"][:, :, j].ravel(), Np_flip[:, :, j].ravel())[0, 1] for j in np.flatnonzero(both)]
        med = float(np.median(r)) if r else float("nan")
        E = m.embed.weight.detach().numpy().astype(np.float64); u, v = E[P + 1], E[P + 2]
        ss = set(ip["top"]) == set(im["top"]); same += ss; flip += med >= 0.9
        L.append(f"| {n} | {ip['acc']:.3f} / {im['acc']:.3f} | {ip['top']} | {im['top']} | {'yes' if ss else 'no'} | "
                 f"{int(both.sum())} | {med:.3f} | {np.linalg.norm(u):.2f} / {np.linalg.norm(v):.2f}, {u @ v / np.linalg.norm(u) / np.linalg.norm(v):.2f} |")
    L += ["", f"Rule 24 (median r >= 0.9 in >= 2 of 3 seeds): **{flip} / {n_runs} trained -> "
          f"{'met' if flip >= 2 else ('not met' if n_runs == 3 else 'pending')}**.",
          f"Rule 25 (same top-5 set in >= 2 of 3 seeds): **{same} / {n_runs} trained -> "
          f"{'met' if same >= 2 else ('not met' if n_runs == 3 else 'pending')}**.", "",
          "### Grok times (replication of 152; descriptive)", "", "| run | test 50% | test 99% |", "|---|---|---|"]
    for t in ("plus", "plusminus"):
        for i in range(3):
            n = f"zp113_{t}_s{i}"; f = os.path.join(ROOT, "runs", n, "metrics.npz")
            if not os.path.exists(f): L.append(f"| {n} | (not trained yet) | |"); continue
            M = np.load(f); L.append(f"| {n} | {first_step(M, 'test_acc', 0.5)} | {first_step(M, 'test_acc', 0.99)} |")
    return L + [""]


if __name__ == "__main__":
    out = ["# Post-freeze checks 23-25 (explore/postfreeze_checks.py) - EXPLORATORY", "",
           "Rules fixed first in notes/observations.md (Nov 26, decisions by Rhea).", ""] + part23() + parts24_25()
    open(os.path.join(ROOT, "notes", "postfreeze-checks.md"), "w").write("\n".join(out) + "\n")
    print("\n".join(l for l in out if l.startswith("Rule"))); print("wrote notes/postfreeze-checks.md")
