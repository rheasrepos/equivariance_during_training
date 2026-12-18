"""EXPLORATORY (Nov 25): the follow-up checks whose rules were fixed first in notes/observations.md ("batch of
follow-up checks"). Final checkpoints unless stated. Needs torch.
Usage:  python explore/loose_ends.py            all parts
        python explore/loose_ends.py 14 17      only some parts (14 15 16 17 18 20 21 22)
Writes notes/loose-ends.md (parts not run this time keep their previous text).
"""
import glob, json, os, re, sys
import numpy as np
import torch
import torch.nn.functional as F
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "src")); sys.path.insert(0, HERE)
from common import ROOT
from representations import all_inputs, load_run, model_at
from restrict_summary import load as rs_load
from swap_split import swap_groups
from defect import twirl_index, equivariance_defect
from export_viz import layers, basis, proj

P = 113
X = all_inputs(P); A, B = np.divmod(np.arange(P * P), P); S = (A + B) % P; D = (A - B) % P
OUT = os.path.join(ROOT, "notes", "loose-ends.md")


@torch.no_grad()
def logits(model, x=X):
    return model(x).detach().numpy().astype(np.float64)


def eta2(v, g, n=P):
    v = v - v.mean(); m = np.bincount(g, v, minlength=n) / np.maximum(np.bincount(g, minlength=n), 1)
    return float((m[g] ** 2).sum() / max((v ** 2).sum(), 1e-12))


def clean_idx(run):
    return np.array(swap_groups(P, run["tr"], run["te"])["swap held out"])


def logit_freqs(L, te, k=5):
    Lt = L[te] - L[te].mean(1, keepdims=True)
    pw = (np.abs(np.fft.rfft(Lt, axis=1)) ** 2)[:, 1:].sum(0)
    return [int(j) + 1 for j in np.argsort(pw)[::-1][:k]]


def spearman(x, y):
    rx, ry = np.argsort(np.argsort(x)), np.argsort(np.argsort(y))
    return float(np.corrcoef(rx, ry)[0, 1])


def restricted(stage2_only=False, kind=None):
    out = []
    for p in sorted(glob.glob(os.path.join(ROOT, "runs", "zp113_restr2_*" if stage2_only else "zp113_restr*_*"))):
        n = os.path.basename(p)
        if not os.path.isdir(p) or "_rsub_" in n or not os.path.exists(os.path.join(p, "certificates.npz")): continue
        if kind and json.load(open(os.path.join(p, "config.json")))["model"] != kind: continue
        out.append(n)
    return out


# ---------------------------------------------------------------- 14 clock vs pizza
def part14():
    rows = []
    for n in restricted():
        r = rs_load(n)
        if r is None or r["clean"][-1] < 0.99: continue
        grp = "clean" if r["defect"] < 0.10 else ("correct-not-clean" if r["defect"] >= 0.20 else None)
        if grp is None: continue
        run = load_run(n); L = logits(model_at(run, run["steps"][-1])); L = L - L.mean(1, keepdims=True)
        te = clean_idx(run); v = L[te, S[te]]
        md = np.bincount(D[te], v, minlength=P) / np.maximum(np.bincount(D[te], minlength=P), 1); md = md[np.bincount(D[te], minlength=P) > 0]
        rows.append((n, grp, r["defect"], float(md.std() / max(abs(md.mean()), 1e-12))))
    med = {g: float(np.median([x[3] for x in rows if x[1] == g])) if any(x[1] == g for x in rows) else np.nan
           for g in ("clean", "correct-not-clean")}
    ok = med["correct-not-clean"] > 0.10 and med["correct-not-clean"] > 2 * med["clean"]
    L = ["## (14) Clock vs pizza", "",
         f"Restricted runs ending >= 99% clean: {sum(x[1] == 'clean' for x in rows)} CLEAN (defect < 0.10), "
         f"{sum(x[1] == 'correct-not-clean' for x in rows)} CORRECT-NOT-CLEAN (defect >= 0.20).",
         f"Median a-b dependence of the correct logit: CLEAN {med['clean']:.3f}, CORRECT-NOT-CLEAN {med['correct-not-clean']:.3f}.",
         f"Rule (> 0.10 and > 2x CLEAN): **{'met' if ok else 'not met'}**.", "",
         "| run | group | defect | a-b dependence |", "|---|---|---|---|"]
    L += [f"| {x[0]} | {x[1]} | {x[2]:.2f} | {x[3]:.3f} |" for x in sorted(rows, key=lambda x: -x[3])[:25]]
    return L + ["", "(top 25 by a-b dependence shown)", ""]


# ---------------------------------------------------------------- 15 dropout leakage
def part15():
    rows = []
    for n in restricted():
        if "_fdrop05_" not in n: continue
        r = rs_load(n)
        if r is None: continue
        run = load_run(n); m = model_at(run, run["steps"][-1])
        W = m.embed.weight if hasattr(m, "embed") else m.embed_a.weight
        E = W.detach().numpy()[:P].astype(np.float64); E = E - E.mean(0)
        pw = (np.abs(np.fft.rfft(E, axis=0)) ** 2)[1:].sum(1)
        allowed = [int(k) for k in str(run["cfg"]["embed_freqs"]).split(",")]
        out = 1 - pw[[k - 1 for k in allowed]].sum() / pw.sum()
        rows.append((n, out, float(r["clean"][-1])))
    rho = spearman(np.array([x[1] for x in rows]), np.array([x[2] for x in rows]))
    L = ["## (15) Fourier-dropout leakage", "",
         f"{len(rows)} Fourier-dropout runs. Spearman correlation between the share of final embedding power OUTSIDE the "
         f"allowed frequencies and final clean accuracy: **{rho:.2f}** -> rule (< -0.3) **{'met' if rho < -0.3 else 'not met'}**.",
         f"Outside share: median {np.median([x[1] for x in rows]):.2f}, range {min(x[1] for x in rows):.2f}-{max(x[1] for x in rows):.2f}.", "",
         "| run | outside share | final clean |", "|---|---|---|"]
    L += [f"| {x[0]} | {x[1]:.2f} | {x[2]:.3f} |" for x in sorted(rows, key=lambda x: -x[1])[:15]]
    return L + ["", "(15 highest outside shares shown)", ""]


# ---------------------------------------------------------------- 16 collapse PC1
@torch.no_grad()
def mlp_parts(model):
    h0 = F.embedding(X, model.restrict.embed(model.embed.weight, model.n_vocab)) + model.pos[:3]
    mask = torch.triu(torch.ones(3, 3, dtype=torch.bool), 1)
    a, _ = model.attn(h0, h0, h0, attn_mask=mask, need_weights=False); mid = h0 + a
    out = model.mlp_out(F.relu(model.mlp_in(mid)))
    return mid[:, -1].numpy().astype(np.float64), out[:, -1].numpy().astype(np.float64)


def part16():
    L = ["## (16) Collapse mechanism", "", "| seed | peak step | PC1 power at the 5 final key frequencies (over a / over b / both) |", "|---|---|---|"]
    k_ok = 0
    for i in range(4):
        n = f"zp113_tf_s{i}"; run = load_run(n); m = run["metrics"]
        t50 = int(m["step"][np.argmax(m["test_acc"] >= 0.5)])
        kf = logit_freqs(logits(model_at(run, run["steps"][-1])), run["te"])
        best = (-1, None, None)
        for st in run["steps"]:
            if st >= t50: break
            _, Y = mlp_parts(model_at(run, st)); Yc = Y - Y.mean(0); ev = np.linalg.svd(Yc, compute_uv=False) ** 2
            sh = ev[:3].sum() / ev.sum()
            if sh > best[0]: best = (sh, st, Yc)
        _, _, Vt = np.linalg.svd(best[2], full_matrices=False); v = (best[2] @ Vt[0]).reshape(P, P)
        sa = np.abs(np.fft.rfft(v.mean(1))) ** 2; sb = np.abs(np.fft.rfft(v.mean(0))) ** 2
        share = lambda s: float(s[kf].sum() / max(s[1:].sum(), 1e-12))
        both = float((sa[kf].sum() + sb[kf].sum()) / max(sa[1:].sum() + sb[1:].sum(), 1e-12))
        k_ok += both >= 0.5
        L.append(f"| s{i} | {best[1]} | {share(sa):.2f} / {share(sb):.2f} / {both:.2f} |")
    return L + ["", f"Rule (>= 0.5 in >= 3 of 4): **{k_ok} / 4 -> {'met' if k_ok >= 3 else 'not met'}**.", ""]


# ---------------------------------------------------------------- 17 margins
def norm_margin(L, idx):
    y = S[idx]; Ls = L[idx]; corr = Ls[np.arange(len(idx)), y]; w = Ls.copy(); w[np.arange(len(idx)), y] = -np.inf
    return float(np.median((corr - w.max(1)) / np.maximum(Ls.std(1), 1e-12)))


def part17():
    med = {}
    for n in restricted(stage2_only=True):
        run = load_run(n); med[n] = norm_margin(logits(model_at(run, run["steps"][-1])), clean_idx(run))
    pairs = [(n, n.replace("1_s", "2_s")) for n in med if re.search(r"_(top|bot)1_s\d$", n) and n.replace("1_s", "2_s") in med]
    k = sum(med[a] < med[b] for a, b in pairs)
    L = ["## (17) Margins: 1 vs 2 frequencies (stage 2)", "",
         f"Matched pairs: {len(pairs)}. The 1-frequency run has the lower median normalized margin in **{k} / {len(pairs)}** -> "
         f"rule (>= 2/3) **{'met' if k >= 2 * len(pairs) / 3 else 'not met'}**.", "",
         "| 1-frequency run | median margin | 2-frequency median margin |", "|---|---|---|"]
    L += [f"| {a} | {med[a]:.3f} | {med[b]:.3f} |" for a, b in pairs]
    return L + [""]


# ---------------------------------------------------------------- 18 which layer is broken
def part18():
    rng = np.random.default_rng(0); pairs = np.sort(rng.choice(P * P, 600, replace=False)); a, b = np.divmod(pairs, P); s = (a + b) % P
    num = np.arange(P); low, high = [], []
    for n in restricted(kind="transformer"):
        r = rs_load(n)
        if r is None: continue
        fin = r["clean"][-1]
        if not (fin < 0.90 or fin >= 0.99): continue
        run = load_run(n); mdl = model_at(run, run["steps"][-1])
        k1, k2 = logit_freqs(logits(mdl), run["te"], 2); w1, w2 = 2 * np.pi * k1 / P, 2 * np.pi * k2 / P
        T = [np.stack([np.cos(w1 * num), np.sin(w1 * num), np.cos(w2 * num)], 1),
             np.stack([np.cos(w1 * a) + np.cos(w1 * b), np.sin(w1 * a) + np.sin(w1 * b), np.cos(w2 * a) + np.cos(w2 * b)], 1),
             np.stack([np.cos(w1 * s), np.sin(w1 * s), np.cos(w2 * s)], 1)]
        T.append(T[0])
        Ls = [t.numpy().astype(np.float64) for t in layers(mdl, "transformer", X, pairs)]
        sh = [proj(Xl, basis(Xl, Tl))[1] for Xl, Tl in zip(Ls, T)]
        (low if fin < 0.90 else high).append((n, fin, sh))
    isl = lambda sh: int(np.argmin(sh)) == 2
    k = sum(isl(x[2]) for x in low)
    names = ["embedding", "pre-ReLU", "MLP output", "readout"]
    L = ["## (18) Which layer is broken", "",
         f"Runs ending below 90% clean: {len(low)}; MLP output has the lowest clock share in **{k} / {len(low)}** -> rule (>= 2/3) "
         f"**{'met' if low and k >= 2 * len(low) / 3 else 'not met'}**.",
         f"Comparison (not part of the rule): runs ending >= 99%: MLP output lowest in {sum(isl(x[2]) for x in high)} / {len(high)}.", "",
         "| run (< 90%) | final clean | " + " | ".join(names) + " |", "|---|---|---|---|---|---|"]
    L += [f"| {x[0]} | {x[1]:.2f} | " + " | ".join(f"{v:.2f}" for v in x[2]) + " |" for x in low]
    return L + [""]


# ---------------------------------------------------------------- 20 '+' / '-' tokens
@torch.no_grad()
def part20():
    L = ["## (20) '+' and '-' tokens (1 seed each, descriptive)", ""]
    for n in ("zp113_plus_s0", "zp113_plusminus_s0"):
        run = load_run(n); m = model_at(run, run["steps"][-1]); ops = [0] if "plusminus" not in n else [0, 1]
        E = m.embed.weight.detach().numpy().astype(np.float64)
        info = []
        for op in ops:
            x = torch.tensor(np.stack([A, np.full(P * P, P + 1 + op), B, np.full(P * P, P)], 1))
            Lg, h = m(x, return_hidden=True); Lg = Lg.numpy().astype(np.float64); y = (A + B) % P if op == 0 else (A - B) % P
            acc = float((Lg.argmax(1) == y).mean())
            Lt = Lg - Lg.mean(1, keepdims=True); pw = (np.abs(np.fft.rfft(Lt, axis=1)) ** 2)[:, 1:].sum(0)
            top = [int(j) + 1 for j in np.argsort(pw)[::-1][:5]]
            N = h["neurons"].numpy().astype(np.float64).reshape(P, P, -1); N = N - N.mean((0, 1))
            P2 = np.abs(np.fft.fft2(N, axes=(0, 1))) ** 2; idx = np.arange(P); per = []
            for k in range(1, P // 2 + 1):
                ok = (idx == 0) | (idx == k) | (idx == P - k); mask = (ok[:, None] & ok[None, :]); mask[0, 0] = False
                per.append(P2[mask].sum(0))
            per = np.array(per) / np.maximum(P2.sum((0, 1)) - P2[0, 0], 1e-12)
            info.append(dict(op="+" if op == 0 else "-", acc=acc, top=top, best=per.argmax(0) + 1, pur=per.max(0)))
        L.append(f"**{n}**: accuracy on all pairs " + ", ".join(f"'{i['op']}' {100 * i['acc']:.1f}%" for i in info)
                 + "; top-5 logit frequencies " + "; ".join(f"'{i['op']}' {i['top']}" for i in info) + ".")
        if len(info) == 2:
            u, v = E[P + 1], E[P + 2]
            both = (info[0]["pur"] > 0.5) & (info[1]["pur"] > 0.5); same = both & (info[0]["best"] == info[1]["best"])
            L.append(f"  '+' and '-' token embeddings: norms {np.linalg.norm(u):.2f} / {np.linalg.norm(v):.2f}, cosine "
                     f"{u @ v / np.linalg.norm(u) / np.linalg.norm(v):.2f}. Shared top-5 logit frequencies: "
                     f"{sorted(set(info[0]['top']) & set(info[1]['top']))}. Neurons tuned (>50% one frequency) under both "
                     f"operations: {int(both.sum())} / 512, of which tuned to the SAME frequency: {int(same.sum())}.")
    return L + [""]


# ---------------------------------------------------------------- 21 defect variants
def part21():
    L = ["## (21) Defect variants (zp113_tf_s0-s4)", "",
         "| seed | memorization -> test-50% -> end: worst-10% defect | commutativity defect | loss-unit defect (actual - ideal test loss) | first frequency below 0.5 per-frequency defect (step) | among final top 2? |",
         "|---|---|---|---|---|---|"]
    k_ok = 0; idx_tw = twirl_index((np.arange(P)[:, None] + np.arange(P)[None, :]) % P)
    for i in range(5):
        n = f"zp113_tf_s{i}"; run = load_run(n); tr, te = run["tr"], run["te"]; m = run["metrics"]
        t50 = int(m["step"][np.argmax(m["test_acc"] >= 0.5)])
        st_all = np.array(run["steps"]); pick = sorted({int(st_all[np.argmin(abs(st_all - t))]) for t in np.geomspace(100, st_all[-1], 40)})
        kf = logit_freqs(logits(model_at(run, run["steps"][-1])), te); first = {}
        rows = {}
        for st in pick:
            Lg = logits(model_at(run, st)); Lc = Lg - Lg.mean(1, keepdims=True)
            Fm = Lc[np.arange(P * P)[:, None], idx_tw]; fbar = Fm[tr].mean(0); dev = Fm - fbar
            per = np.sum(dev[te] ** 2, 1) / max(np.mean(np.sum(Fm[te] ** 2, 1)), 1e-12)
            worst = float(np.mean(np.sort(per)[-max(1, len(per) // 10):]))
            sw = B * P + A; comm = float(np.mean(np.sum((Lc[te] - Lc[sw[te]]) ** 2, 1)) / max(2 * np.mean(np.sum(Lc[te] ** 2, 1)), 1e-12))
            ce = lambda Z, y: float(np.mean(np.log(np.exp(Z - Z.max(1, keepdims=True)).sum(1)) + Z.max(1) - Z[np.arange(len(y)), y]))
            loss_gap = ce(Lc[te], S[te]) - ce(fbar[None, :], np.zeros(1, int))
            rows[st] = (worst, comm, loss_gap)
            for k in kf:
                if k in first: continue
                R = np.fft.rfft(Lc, axis=1); Rk = np.zeros_like(R); Rk[:, k] = R[:, k]; Lk = np.fft.irfft(Rk, n=P, axis=1)
                if equivariance_defect(Lk, P, te, fit_pairs=tr)[0] < 0.5: first[k] = st
        mem = [s for s in pick if 500 <= s <= 5000]; at = lambda s: rows[min(pick, key=lambda q: abs(q - s))]
        fmt = lambda j: " -> ".join(f"{v[j]:.2f}" for v in (at(np.median(mem)), at(t50), rows[pick[-1]]))
        kfirst = min(first, key=first.get) if first else None; ok = kfirst in kf[:2]; k_ok += ok
        L.append(f"| s{i} | {fmt(0)} | {fmt(1)} | {fmt(2)} | {kfirst} ({first.get(kfirst)}) | {'yes' if ok else 'no'} |")
    return L + ["", f"Rule (first frequency among the final top 2 in >= 3 of 5): **{k_ok} / 5 -> {'met' if k_ok >= 3 else 'not met'}**.", ""]


# ---------------------------------------------------------------- 22 residual-stream probe
def probe_r2(Z, y, tr, te):
    Zb = np.c_[Z, np.ones(len(Z))]; W, *_ = np.linalg.lstsq(Zb[tr], y[tr], rcond=None); res = y[te] - Zb[te] @ W
    return float(1 - (res ** 2).sum() / max(((y[te] - y[te].mean(0)) ** 2).sum(), 1e-12))


def part22():
    L = ["## (22) Rotation in the residual stream (zp113_tf_s0-s4)", "",
         "| seed | max held-out R^2 after attention (any step) | held-out R^2 before unembedding at end |", "|---|---|---|"]
    k_ok = 0
    for i in range(5):
        n = f"zp113_tf_s{i}"; run = load_run(n); tr, te = run["tr"], run["te"]
        k1 = logit_freqs(logits(model_at(run, run["steps"][-1])), te, 1)[0]; w = 2 * np.pi * k1 / P
        y = np.stack([np.cos(w * S), np.sin(w * S)], 1)
        st_all = np.array(run["steps"]); pick = sorted({int(st_all[np.argmin(abs(st_all - t))]) for t in np.geomspace(100, st_all[-1], 30)})
        mx = -np.inf; end = None
        for st in pick:
            mid, out = mlp_parts(model_at(run, st)); mx = max(mx, probe_r2(mid, y, tr, te))
            if st == pick[-1]: end = probe_r2(mid + out, y, tr, te)
        ok = mx < 0.2 and end > 0.8; k_ok += ok
        L.append(f"| s{i} (k={k1}) | {mx:.3f} | {end:.3f} |")
    return L + ["", f"Rule (after attention < 0.2 always, before unembedding > 0.8 at end, 5 of 5): **{k_ok} / 5 -> {'met' if k_ok == 5 else 'not met'}**.", ""]


PARTS = {"14": part14, "15": part15, "16": part16, "17": part17, "18": part18, "20": part20, "21": part21, "22": part22}

if __name__ == "__main__":
    want = sys.argv[1:] or list(PARTS)
    old = open(OUT).read() if os.path.exists(OUT) else ""
    sec = {m.group(1): m.group(0) for m in re.finditer(r"## \((\d+)\).*?(?=\n## \(|\Z)", old, re.S)}
    for k in want:
        print(f"part {k} ...", flush=True); sec[k] = "\n".join(PARTS[k]()); print(sec[k].split("\n")[2] if len(sec[k].split("\n")) > 2 else "")
    head = ["# Follow-up checks (explore/loose_ends.py) - EXPLORATORY", "",
            "Rules fixed first in notes/observations.md (\"batch of follow-up checks\", Nov 25). Part 19 not run (does not apply).", ""]
    open(OUT, "w").write("\n".join(head) + "\n" + "\n".join(sec[k] for k in sorted(sec, key=int)) + "\n")
    print("wrote notes/loose-ends.md")
