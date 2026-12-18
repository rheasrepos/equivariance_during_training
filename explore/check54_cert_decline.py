"""Check 54 (POST HOC, rule in notes/observations.md, Dec 17): is the transformer's post-grokking certified-share decline
driven by a shrinking margin M of the shared pattern or by growing per-pair deviations?

    python explore/check54_cert_decline.py

Needs torch (loads checkpoints). Writes notes/check54-cert-decline.md and prints the table.
"""
import os, sys
import numpy as np
ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
sys.path.insert(0, os.path.join(ROOT, "src"))
from common import TF_SEEDS, after_grokking
from representations import load_run, model_at, lined_up


def per_checkpoint(run, step):
    F = lined_up(model_at(run, step), run)              # (n*n, n), column 0 = correct answer
    fbar = F[run["tr"]].mean(0)
    M = fbar[0] - fbar[1:].max()
    dev = F[run["te"]] - fbar
    g = dev[:, 1:].max(1) - dev[:, 0]
    return M, float(np.median(g)), float(np.mean(g < M)) if M > 0 else 0.0


def main():
    rows = ["| seed | peak step | certified at peak | end step | certified at end | M peak -> end | median g peak -> end | dlogM | dlogG | category |",
            "|---|---|---|---|---|---|---|---|---|---|"]
    cats = []
    for name in TF_SEEDS:
        run = load_run(name); m = run["metrics"]
        steps = [s for s in run["steps"] if after_grokking(s, m)]
        res = {s: per_checkpoint(run, s) for s in steps}
        peak = max(steps, key=lambda s: res[s][2]); end = steps[-1]
        (Mp, Gp, cp), (Me, Ge, ce) = res[peak], res[end]
        if min(Mp, Me, Gp, Ge) <= 0:
            cat, dM, dG = "undefined (non-positive M or G)", np.nan, np.nan
        else:
            dM, dG = np.log(Me / Mp), np.log(Ge / Gp); rise = dG - dM
            cat = ("no rise" if rise <= 0 else "margin-driven" if -dM >= 2 / 3 * rise
                   else "deviation-driven" if dG >= 2 / 3 * rise else "both")
        cats.append(cat)
        rows.append(f"| {name} | {peak:,} | {cp:.2f} | {end:,} | {ce:.2f} | {Mp:.2f} -> {Me:.2f} | {Gp:.2f} -> {Ge:.2f} | {dM:+.2f} | {dG:+.2f} | {cat} |")
    counts = {c: cats.count(c) for c in sorted(set(cats))}
    out = ["# Check 54 (post hoc): certified-share decline after grokking, margin vs deviation", "",
           "Rule: notes/observations.md (54). Window = held-out accuracy >= 99%. g = max_{s!=0} delta(s) - delta(0) per held-out pair; certified iff g < M.", "",
           *rows, "", f"Counts: {counts}"]
    open(os.path.join(ROOT, "notes", "check54-cert-decline.md"), "w").write("\n".join(out) + "\n")
    print("\n".join(out))


if __name__ == "__main__":
    main()
