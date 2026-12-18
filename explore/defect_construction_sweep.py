"""EXPLORATORY, observations (35), Nov 30 (rule written first; descriptive grid, no bar).
Is the MLP lag (28a) an artifact of how the defect is built? Varies threshold x formula x template x scored pairs.
Usage: python explore/defect_construction_sweep.py   -> notes/defect-construction-sweep.md, runs/<name>/construction_sweep.npz"""
import os, sys
import numpy as np, torch
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path[:0] = [os.path.join(HERE, "..", "src"), HERE]
from representations import load_run, model_at, all_inputs
from defect import twirl_index
from defect_lib30 import onset, t50, eq_defect, norm_defect, decabs_defect, swap_held_out

FAMS = ["zp59_mlp", "zp113_mlp", "s5_mlp", "zp113_tf", "zp59_tf"]
FORMS = {"equivariance": eq_defect, "normalized": norm_defect, "decisive-abs": decabs_defect}
FRACS = (0.10, 0.25, 0.50, 0.75)

def curves(run):
    n = run["G"].n; idx = twirl_index(run["G"].table); x = all_inputs(n); tr, te = run["tr"], run["te"]
    half = np.random.default_rng(0).permutation(tr)[: len(tr) // 2]
    tpls = {"train": tr, "all": np.arange(n * n), "half-train": half}
    scs = {"test": te}
    if run["cfg"].get("group", "zp") == "zp": scs["swap-held-out"] = swap_held_out(n, tr, te)
    C = {}
    for s in run["steps"]:
        with torch.no_grad(): L = model_at(run, s)(x).numpy().astype(np.float64)
        L -= L.mean(1, keepdims=True); F = L[np.arange(n * n)[:, None], idx]
        for fn, f in FORMS.items():
            for tn, tp in tpls.items():
                for sn, sc in scs.items():
                    C.setdefault(f"{fn}|{tn}|{sn}", []).append(f(F, tp, sc))
    C = {k: np.array(v) for k, v in C.items()}; C["step"] = np.array(run["steps"])
    return C

rows = {}   # (family, variant, frac) -> list of onset - t50 (None = never)
for fam in FAMS:
    for i in range(5):
        run = load_run(f"{fam}_s{i}"); m = run["metrics"]; T = t50(m)
        C = curves(run); np.savez(os.path.join(run["dir"], "construction_sweep.npz"), **C)
        d = np.load(os.path.join(run["dir"], "defect.npz"))
        extra = {k: (d["step"], d[k]) for k in ("defect_comp_test", "unexplained") if k in d.files}
        series = {k: (C["step"], v) for k, v in C.items() if k != "step"}
        series.update({f"{k.replace('defect_', '').replace('_test', '')}|-|test": v for k, v in extra.items()})
        for var, (s, y) in series.items():
            for fr in FRACS:
                o = onset(s, y, m, fr)
                rows.setdefault((fam, var, fr), []).append(None if (o is None or T is None) else o - T)
        print(f"{fam}_s{i} done", flush=True)

out = ["# (35) Construction sweep for the defect's onset - EXPLORATORY (explore/defect_construction_sweep.py)", "",
       "Descriptive grid (no bar). Each cell: leads out of 5 / median(onset - t50) in steps over seeds where both exist.",
       "Variant = formula | template | scored pairs. 50% column = the (28a) definition for 'equivariance|train|test'.", ""]
for fam in FAMS:
    out += [f"## {fam}", "", "| variant | " + " | ".join(f"{int(f*100)}%" for f in FRACS) + " |", "|---|" + "---|" * len(FRACS)]
    for var in sorted({v for (f_, v, _) in rows if f_ == fam}):
        cells = []
        for fr in FRACS:
            L = rows[(fam, var, fr)]; ok = [v for v in L if v is not None]
            cells.append(f"{sum(v < 0 for v in ok)}/5 / {int(np.median(ok)):+d}" if ok else "0/5 / never")
        out.append(f"| {var} | " + " | ".join(cells) + " |")
    out.append("")
open(os.path.join(HERE, "..", "notes", "defect-construction-sweep.md"), "w").write("\n".join(out) + "\n"); print("wrote notes/defect-construction-sweep.md")
