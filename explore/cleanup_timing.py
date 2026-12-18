"""EXPLORATORY, observations (36), Dec 1 (rule written first). Does the MLP defect fall with the cleanup?
Usage: python explore/cleanup_timing.py      -> notes/cleanup-timing.md, runs/<name>/cleanup_timing.npz
       python explore/cleanup_timing.py <run> [<run> ...]   (Dec 9) only writes runs/<run>/cleanup_timing.npz for those
       runs, same computation; check 36's table and verdict are not touched. Used for zp113_tf_s3_40k (check 51)."""
import os, sys
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path[:0] = [os.path.join(HERE, "..", "src"), HERE]
from representations import load_run, all_inputs
from weights_figure import freq_masks
from neuron_transitions import labels_at
from defect_lib30 import onset, t50

def cleanup(s, y):
    i = int(np.argmax(y)); pk, fin = y[i], y[-1]
    if not pk > fin: return None
    lvl = pk - 0.5 * (pk - fin); j = np.flatnonzero((np.arange(len(y)) > i) & (y <= lvl))
    return int(s[j[0]]) if len(j) else None

def series(run):
    n = run["G"].n; x = all_inputs(n); masks = freq_masks(n); S, NF, NM = [], [], []
    for s in run["steps"]:
        lab, sh, trs, z = labels_at(run, s, masks, x, 0.5)
        S.append(s); NF.append(len(set(lab[lab > 0].tolist()))); NM.append(int(((z > 3) & (lab != -1)).sum()))
    return map(np.array, (S, NF, NM))

if len(sys.argv) > 1:
    for name in sys.argv[1:]:
        run = load_run(os.path.basename(name.rstrip("/"))); S, NF, NM = series(run)
        np.savez(os.path.join(run["dir"], "cleanup_timing.npz"), step=S, active_freqs=NF, mem_neurons=NM)
        print(f"wrote runs/{run['name']}/cleanup_timing.npz ({len(S)} checkpoints)")
    sys.exit()

FAMS = [("zp59_mlp", "a"), ("zp113_mlp", "a"), ("zp113_tf", "b")]
out = ["# (36) Cleanup timing - EXPLORATORY (explore/cleanup_timing.py)", "",
       "Steps relative to t50 (negative = before). freq cleanup / memorizing-neuron cleanup = halfway fall from peak to end.", ""]
verdict = {}
for fam, part in FAMS:
    out += [f"## {fam} ({'36' + part})", "", "| run | t50 | defect onset | freq cleanup | mem-neuron cleanup | peak / end freqs | peak / end mem neurons | pass |",
            "|---|---|---|---|---|---|---|---|"]
    ok = 0
    for i in range(5):
        run = load_run(f"{fam}_s{i}"); m = run["metrics"]; S, NF, NM = series(run)
        np.savez(os.path.join(run["dir"], "cleanup_timing.npz"), step=S, active_freqs=NF, mem_neurons=NM)
        d = np.load(os.path.join(run["dir"], "defect.npz")); T = t50(m); D = onset(d["step"], d["defect_eq_test"], m)
        cf, cm = cleanup(S, NF), cleanup(S, NM)
        if part == "a":
            p_ = None not in (T, D, cf, cm) and abs(D - cf) < abs(D - T) and abs(D - cm) < abs(D - T)
        else:
            p_ = None not in (T, cm) and cm <= T
        ok += int(p_)
        r = lambda v: "never" if v is None or T is None else f"{v - T:+d}"
        out.append(f"| {fam}_s{i} | {T} | {r(D)} | {r(cf)} | {r(cm)} | {NF.max()} / {NF[-1]} | {NM.max()} / {NM[-1]} | {'yes' if p_ else 'no'} |")
        print(out[-1], flush=True)
    verdict[fam] = ok >= 4; out += ["", f"**{ok}/5 -> {'met' if ok >= 4 else 'not met'}**", ""]
a = verdict["zp59_mlp"] and verdict["zp113_mlp"]
out.insert(3, f"**(36a) {'MET' if a else 'NOT MET'}; (36b) {'MET' if verdict['zp113_tf'] else 'NOT MET'}**\n")
open(os.path.join(HERE, "..", "notes", "cleanup-timing.md"), "w").write("\n".join(out) + "\n"); print("wrote notes/cleanup-timing.md")
