"""Stage 2 of the frequency restriction (notes/rules-freq-restriction.md, "Deviation recorded Nov 21"): the 1 / 2 / 3
key-frequency sweep, strongest-first (top) and weakest-first (bot), for tfwd / tfnowd / mlp30 x hardro / fdrop05 / soft1,
3 seeds. Same rules R1-R10 as stage 1; same baselines (R3). Numpy only. Written Nov 23, after the tfnowd and mlp30
runs had finished and before the tfwd runs had.

Verdicts per cell: R4a / R4b (tfwd only: the baseline generalizes), R5 75% / 99% clean (tfnowd, mlp30). For reference
each table also shows the stage-1 'key' cell (all 5 key frequencies) of the same setup and type.
"How few suffice" (fixed Nov 21): the smallest n at which R5-99% (tfnowd, mlp30) or R4a (tfwd) HOLDS 3/3, separately
for top and bot.
R9 here: every run's commit must have the SAME training pipeline as d99b9ca (git diff of the files a queued run
executes is empty), and no run may be dirty. Two documentation / analysis commits landed mid-queue (see the rules file).
Usage:  python src/restrict2_summary.py          Writes notes/restrict2-summary.md
"""
import glob, os, subprocess, sys
from collections import defaultdict
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from restrict_summary import BASE, ROOT, faster_a, faster_b, first, load, verdict

REF = "d99b9ca"
PIPELINE = ["src/train.py", "src/model.py", "src/data.py", "src/groups.py", "src/defect.py", "src/certificates.py",
            "scripts/run_experiments.py"]
SETUPS, TYPES = ("tfwd", "tfnowd", "mlp30"), ("hardro", "fdrop05", "soft1")
STAGE1_KEY = {"tfwd": "key", "tfnowd": "key", "mlp30": "keytwin"}


def guard(runs):
    bad = [r["name"] for r in runs if r["cfg"].get("git_dirty")]
    commits = {r["cfg"].get("git_commit") for r in runs}
    for c in commits:
        if c is None: bad.append("(a run with no commit recorded)"); continue
        diff = subprocess.run(["git", "diff", "--stat", REF, c, "--", *PIPELINE], cwd=ROOT, capture_output=True, text=True)
        if diff.returncode or diff.stdout.strip(): bad.append(f"commit {c[:7]} changes the training pipeline")
    if bad: sys.exit("R9 version guard: " + "; ".join(bad[:5]) + ". No table written.")
    return sorted(c[:7] for c in commits)


def cell_counts(lst, setup):
    ka = kb = k75 = k99 = n = 0
    for seed, r in lst:
        b = load(BASE[setup].format(seed))
        if b is None: continue
        n += 1; ka += faster_a(r, b); kb += faster_b(r, b)
        k75 += first(r, 0.75)[0] is not None; k99 += first(r, 0.99)[0] is not None
    return ka, kb, k75, k99, n


def main():
    names = sorted(os.path.basename(p) for p in glob.glob(os.path.join(ROOT, "runs", "zp113_restr2_*")) if os.path.isdir(p))
    runs = [r for r in (load(n) for n in names) if r is not None and os.path.exists(os.path.join(ROOT, "runs", r["name"], "certificates.npz"))]
    commits = guard(runs)
    cells = defaultdict(list)
    for r in runs:
        _, _, setup, typ, arm, seed = r["name"].split("_")        # zp113 restr2 <setup> <type> <top|bot><n> s<i>
        cells[(setup, typ, arm[:3], int(arm[3:]))].append((int(seed[1:]), r))
    s1 = defaultdict(list)
    for setup in SETUPS:
        for typ in TYPES:
            for i in range(3):
                r = load(f"zp113_restr_{setup}_{typ}_{STAGE1_KEY[setup]}_s{i}")
                if r is not None: s1[(setup, typ)].append((i, r))
    fs = lambda s: "never" if s is None else f"{s / 1000:.1f}k"
    L = ["# Frequency restriction, stage 2 (src/restrict2_summary.py)", "",
         f"{len(runs)} finished runs read (of 162 planned); commits {', '.join(commits)}, all with the training pipeline of "
         f"{REF} and none dirty (R9). Clean = held-out pairs whose swap is also held out (R2). Stage 2 is a PART of R11 chosen "
         "after stage 1 (rules file, Nov 21).", ""]
    few = []
    for setup in SETUPS:
        rescue = setup in ("tfnowd", "mlp30")
        L += [f"## {setup} ({'rescue: R5' if rescue else 'speed-up: R4'})", "",
              "| type | arm | freqs kept (seed 0) | n | " + ("R5 75% clean | R5 99% clean" if rescue else "R4a faster | R4b faster")
              + " | clean 99% step (s0 / s1 / s2) | final clean acc | final defect |",
              "|---|---|---|---|---|---|---|---|"]
        for typ in TYPES:
            rows = [((o, k), cells.get((setup, typ, o, k), [])) for o in ("top", "bot") for k in (1, 2, 3)] + [(("all", 5), s1[(setup, typ)])]
            for (o, k), lst in rows:
                if not lst: L.append(f"| {typ} | {o}{k} | | 0 | — | — | | | |"); continue
                ka, kb, k75, k99, n = cell_counts(sorted(lst, key=lambda t: t[0]), setup)
                v1, v2 = ((k75, k99) if rescue else (ka, kb))
                lst = sorted(lst, key=lambda t: t[0])
                fr = lst[0][1]["cfg"].get("embed_freqs", "")
                steps = " / ".join(fs(first(r, 0.99)[0]) for _, r in lst)
                acc = " / ".join(f"{r['clean'][-1]:.3f}" for _, r in lst)
                dfc = " / ".join(f"{r['defect']:.2f}" for _, r in lst)
                arm = f"{o}{k}" if o != "all" else "stage 1, all 5"
                L.append(f"| {typ} | {arm} | {fr} | {n} | {v1}/{n} {verdict(v1, n)} | {v2}/{n} {verdict(v2, n)} | {steps} | {acc} | {dfc} |")
                if o != "all": few.append((setup, typ, o, k, (k99 if rescue else ka) == 3 and n == 3, n))
        L.append("")
    L += ["## How few suffice (fixed Nov 21)", "",
          "Smallest number of key frequencies at which R5-99% (tfnowd, mlp30) or R4a (tfwd) HOLDS 3/3.", "",
          "| setup | type | strongest-first (top) | weakest-first (bot) |", "|---|---|---|---|"]
    for setup in SETUPS:
        for typ in TYPES:
            out = []
            for o in ("top", "bot"):
                ks = [(k, ok, n) for (s_, t_, o_, k, ok, n) in few if (s_, t_, o_) == (setup, typ, o)]
                if any(n < 3 for _, _, n in ks) or len(ks) < 3: out.append("incomplete")
                else: out.append(next((str(k) for k, ok, _ in sorted(ks) if ok), "none of 1-3 (stage 1: 5)"))
            L.append(f"| {setup} | {typ} | {out[0]} | {out[1]} |")
    open(os.path.join(ROOT, "notes", "restrict2-summary.md"), "w").write("\n".join(L) + "\n")
    print(f"{len(runs)} runs read; commits {commits}; wrote notes/restrict2-summary.md")


if __name__ == "__main__":
    main()
