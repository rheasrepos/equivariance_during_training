"""EXPLORATORY, Dec 18 (paperreview.ai review): post hoc checks on existing runs, no new training.
For transformer 30% (report seeds), MLP 40% and MLP 30% control, at every saved checkpoint:
  - held-out accuracy on swap-disjoint pairs (held-out pairs whose swap (b,a) is also held out)
  - plain defect scored on those pairs (template = training pairs)
  - mean correct-answer margin on held-out pairs (correct score minus best wrong score, centered logits)
Then timings relative to t50: (a) fixed threshold (defect first < 0.9 / < 0.75 after memorization; no hindsight),
(b) same-run baselines with the report's onset rule (held-out loss, -margin) vs the defect,
(c) swap-disjoint: defect on swap-disjoint pairs vs that subset's own 50% accuracy step.
Usage: python explore/reviewer_checks.py  -> runs/<name>/reviewer_checks.npz, notes/reviewer-checks.md"""
import os, sys, numpy as np, torch
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path[:0] = [os.path.join(HERE, "..", "src"), HERE]
from representations import load_run, model_at, all_inputs
from defect import twirl_index
from defect_lib30 import onset, t50, eq_defect, swap_held_out, first
from common import TF_SEEDS
FAMS = {"transformer 30%": TF_SEEDS, "MLP 40%": [f"zp113_mlp_s{i}" for i in range(5)], "MLP 30% (control)": [f"zp113_mlp_f03_s{i}" for i in range(5)]}
ROOT = os.path.join(HERE, "..")

def curves(name):
    out = os.path.join(ROOT, "runs", name, "reviewer_checks.npz")
    if os.path.exists(out): return dict(np.load(out))
    run = load_run(name); n = run["G"].n; idx = twirl_index(run["G"].table); x = all_inputs(n)
    tr, te = run["tr"], run["te"]; sw = swap_held_out(n, tr, te); lab = run["G"].table.reshape(-1)
    acc_sw, d_sw, d_te, marg = [], [], [], []
    for s in run["steps"]:
        with torch.no_grad(): L = model_at(run, s)(x).numpy().astype(np.float64)
        L -= L.mean(1, keepdims=True); F = L[np.arange(n * n)[:, None], idx]
        acc_sw.append(float(np.mean(L[sw].argmax(1) == lab[sw])))
        d_sw.append(eq_defect(F, tr, sw)); d_te.append(eq_defect(F, tr, te))
        marg.append(float(np.mean(F[te, 0] - F[te, 1:].max(1))))
    C = dict(step=np.array(run["steps"]), acc_swap=np.array(acc_sw), defect_swap=np.array(d_sw), defect_test=np.array(d_te), margin_test=np.array(marg), n_swap=len(sw))
    np.savez(out, **C); return C

def fmt(v): return "never" if v is None else f"{v/1000:+.2f}k"

rows = []
for fam, runs in FAMS.items():
    for r in runs:
        C = curves(r); m = dict(np.load(os.path.join(ROOT, "runs", r, "metrics.npz"))); T = t50(m); s = C["step"]
        tr = np.interp(s, m["step"], m["train_acc"]); mem = np.flatnonzero(tr >= 0.99); i0 = mem[0] if len(mem) else 0
        after = np.arange(len(s)) >= i0
        thr = {th: first(s, after & (C["defect_test"] < th)) for th in (0.9, 0.75)}
        loss = np.interp(s, m["step"], m["test_loss"])
        on = {k: {f: onset(s, y, m, f) for f in (0.1, 0.5)} for k, y in [("defect", C["defect_test"]), ("held-out loss", loss), ("-margin", -C["margin_test"])]}
        Tsw = first(s, C["acc_swap"] > 0.5)
        msw = dict(m); msw["step"] = s; msw["test_acc"] = C["acc_swap"]; msw["train_acc"] = tr
        on_sw = {f: onset(s, C["defect_swap"], msw, f) for f in (0.1, 0.5)}
        rel = lambda v, T0: None if (v is None or T0 is None) else v - T0
        rows.append((fam, r, T, Tsw, int(C["n_swap"]), {k: rel(v, T) for k, v in thr.items()},
                     {k: {f: rel(v, T) for f, v in d.items()} for k, d in on.items()}, {f: rel(v, Tsw) for f, v in on_sw.items()}))
        print(r, "done", flush=True)

L = ["# Reviewer checks (EXPLORATORY, post hoc, Dec 18; explore/reviewer_checks.py)", "",
     "All times are step minus t50 (negative = before held-out accuracy passes 50%). Onsets use the report's rule (explore/defect_lib30.onset).", "",
     "## (a) Fixed threshold, no hindsight: first step after memorization where the defect < 0.9 / < 0.75", "",
     "| family | run | t50 | defect < 0.9 | defect < 0.75 |", "|---|---|---|---|---|"]
for fam, r, T, Tsw, nsw, thr, on, onsw in rows: L.append(f"| {fam} | {r} | {T} | {fmt(thr[0.9])} | {fmt(thr[0.75])} |")
L += ["", "## (b) Same-run baselines: 10% / 50% onsets of the defect, held-out loss and the (negated) correct-answer margin", "",
      "| family | run | defect 10% / 50% | held-out loss 10% / 50% | -margin 10% / 50% |", "|---|---|---|---|---|"]
for fam, r, T, Tsw, nsw, thr, on, onsw in rows:
    L.append(f"| {fam} | {r} | " + " | ".join(f"{fmt(on[k][0.1])} / {fmt(on[k][0.5])}" for k in ("defect", "held-out loss", "-margin")) + " |")
L += ["", "## (c) Swap-disjoint pairs: defect on pairs whose swap is also held out, vs that subset's own 50% accuracy step", "",
      "| family | run | swap-disjoint pairs | t50 (swap-disjoint) | defect 10% / 50% |", "|---|---|---|---|---|"]
for fam, r, T, Tsw, nsw, thr, on, onsw in rows: L.append(f"| {fam} | {r} | {nsw} | {Tsw} | {fmt(onsw[0.1])} / {fmt(onsw[0.5])} |")
open(os.path.join(ROOT, "notes", "reviewer-checks.md"), "w").write("\n".join(L) + "\n"); print("wrote notes/reviewer-checks.md")
