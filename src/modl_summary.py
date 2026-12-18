"""Modular-learner experiment: the tables fixed by notes/rules-modular-learner.md (M1-M8). Numpy only.
Written Nov 25, after the 180 runs finished and BEFORE any of their results were looked at.
Usage:  python src/modl_summary.py            Writes notes/modl-summary.md
"""
import glob, os, subprocess, sys
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from restrict_summary import ROOT, load

ARMS = ["plain", "sine", "rot1", "rot5", "mod1", "mod5"]
FRACS = [("30", 0.30), ("10", 0.10), ("3", 0.03), ("1", 0.01), ("05", 0.005)]
REF = "ad5ab95"
PIPELINE = ["src/train.py", "src/model.py", "src/data.py", "src/groups.py", "src/defect.py", "src/certificates.py",
            "scripts/run_experiments.py"]


def guard(runs):        # M7, as amended Nov 25: training pipeline identical to ad5ab95, nothing dirty
    bad = [r["name"] for r in runs if r["cfg"].get("git_dirty")]
    commits = sorted({r["cfg"].get("git_commit") for r in runs}, key=str)
    for c in commits:
        d = subprocess.run(["git", "diff", "--stat", REF, c, "--", *PIPELINE], cwd=ROOT, capture_output=True, text=True)
        if c is None or d.returncode or d.stdout.strip(): bad.append(f"commit {str(c)[:7]} changes the training pipeline")
    if bad: sys.exit("M7 version guard: " + "; ".join(bad[:5]) + ". No table written.")
    return [c[:7] for c in commits]


def main():
    R = {}
    for p in sorted(glob.glob(os.path.join(ROOT, "runs", "zp113_modl_*"))):
        n = os.path.basename(p)
        if os.path.isdir(p) and os.path.exists(os.path.join(p, "certificates.npz")):
            r = load(n)
            if r is not None: R[n] = r
    commits = guard(list(R.values()))
    get = lambda arm, ft, wd, s: R.get(f"zp113_modl_{arm}_f{ft}_wd{wd}_s{s}")
    ever = lambda r: bool((r["clean"] >= 0.99).any())
    final = lambda r: bool(r["clean"][-1] >= 0.99)
    first99 = lambda r: (int(r["step"][np.argmax(r["clean"] >= 0.99)]) if ever(r) else None)
    L = ["# Modular-learner experiment (src/modl_summary.py)", "",
         f"{len(R)} of 180 runs read; commits {', '.join(commits)}, all with the training pipeline of {REF}, none dirty (M7).",
         "Clean = held-out pairs whose swap is also held out (M3). Verdicts: (a) EVER reaches 99% clean; (b) FINAL clean >= 99%.", ""]
    thr = {}
    for wd in (1, 0):
        L += [f"## Weight decay {wd}", "",
              "| arm | " + " | ".join(f"{f:.1%} train" for _, f in FRACS) + " | data threshold (b) |",
              "|---|" + "---|" * (len(FRACS) + 1)]
        for arm in ARMS:
            cells, ok = [], []
            for ft, f in FRACS:
                rs = [get(arm, ft, wd, s) for s in range(3)]; rs = [r for r in rs if r is not None]
                ka, kb = sum(ever(r) for r in rs), sum(final(r) for r in rs)
                fin = " / ".join(f"{100 * r['clean'][-1]:.0f}" for r in rs)
                cells.append(f"ever {ka}/{len(rs)}, final {kb}/{len(rs)} ({fin}%)")
                ok.append((f, kb == 3 and len(rs) == 3))
            # threshold: smallest fraction at which (b) holds 3/3 (M5)
            held = [f for f, o in ok if o]; thr[(arm, wd)] = min(held) if held else None
            L.append(f"| {arm} | " + " | ".join(cells) + f" | {('%.1f%%' % (100 * thr[(arm, wd)])) if held else 'none'} |")
        L.append("")
    L += ["Cells: number of seeds meeting (a) and (b), then each seed's final clean accuracy.", "",
          "## Steps to 99% clean (first time), seeds 0 / 1 / 2", "",
          "| arm | wd | " + " | ".join(f"{f:.1%}" for _, f in FRACS) + " |", "|---|---|" + "---|" * len(FRACS)]
    fs = lambda s: "never" if s is None else (f"{s / 1000:.1f}k" if s >= 1000 else str(s))
    for arm in ARMS:
        for wd in (1, 0):
            L.append(f"| {arm} | {wd} | " + " | ".join(" / ".join(fs(first99(r)) for r in [get(arm, ft, wd, s) for s in range(3)] if r is not None)
                                                for ft, _ in FRACS) + " |")
    # predictions (M6)
    t = lambda a, w: thr[(a, w)]
    P1 = [(wd, [ft for ft in ("3", "1", "05") if sum(final(get("plain", ft, wd, s)) for s in range(3)) == 3]) for wd in (1, 0)]
    P2 = [(arm, wd, t(arm, wd)) for arm in ("mod1", "mod5") for wd in (1, 0)]
    order = lambda v: 1.0 if v is None else v
    P3 = [(arm, wd, t(arm, wd), t("plain", wd), min(order(t("mod1", wd)), order(t("mod5", wd)))) for arm in ("sine", "rot1", "rot5") for wd in (1, 0)]
    worse = better = 0
    for arm in ("rot1", "mod1"):
        for ft, _ in FRACS:
            for s in range(3):
                a1, a0 = get(arm, ft, 1, s), get(arm, ft, 0, s)
                if a1 is None or a0 is None: continue
                d = a1["clean"][-1] - a0["clean"][-1]
                worse += d < -1e-9; better += d > 1e-9
    L += ["", "## Predictions fixed before the runs (M6)", "",
          "- **P1** plain MLP does not succeed (final, 3/3) at <= 3%: " + "; ".join(
              f"wd {wd}: {'HOLDS' if not fl else 'does not hold (succeeds at ' + ', '.join(x if x != '05' else '0.5' for x in fl) + '%)'}" for wd, fl in P1),
          "- **P2** mod1 / mod5 succeed down to 1%: " + "; ".join(
              f"{a} wd {w}: threshold {('%.1f%%' % (100 * v)) if v else 'none'} -> {'HOLDS' if v is not None and v <= 0.01 else 'does not hold'}" for a, w, v in P2),
          "- **P3** sine and rot thresholds between plain and mod: " + "; ".join(
              f"{a} wd {w}: {('%.1f%%' % (100 * v)) if v else 'none'} (plain {('%.1f%%' % (100 * tp)) if tp else 'none'}, best mod {('%.1f%%' % (100 * tm)) if tm < 1 else 'none'}) -> "
              f"{'HOLDS' if v is not None and tm <= v <= order(tp) else 'does not hold'}" for a, w, v, tp, tm in P3),
          f"- **P4** 1-frequency arms (rot1, mod1): cells where final clean accuracy is lower with weight decay 1 than 0: {worse}; higher: {better}"
          f" -> {'HOLDS' if worse > better else 'does not hold'} (ties left out).", ""]
    open(os.path.join(ROOT, "notes", "modl-summary.md"), "w").write("\n".join(L) + "\n")
    print(f"{len(R)} runs read; wrote notes/modl-summary.md")


if __name__ == "__main__":
    main()
