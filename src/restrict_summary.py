"""Frequency-restriction experiment: the tables fixed by notes/rules-freq-restriction.md (R1-R10). Numpy only.
Written Nov 18 BEFORE any restriction run existed.

Reads, for every run zp113_restr_<setup>_<type>_<set>_s<i> and its baseline (R3): metrics.npz, trajectories.npz,
split.npz, config.json, defect.npz, robust_defect.npz (if present: python src/robust_defect.py runs/zp113_restr_*).
Usage:  python src/restrict_summary.py            Writes notes/restrict-summary.md
"""
import glob, json, os, sys
from collections import defaultdict
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from swap_split import swap_groups

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
BASE = {"tfwd": "zp113_tf_s{}", "tfnowd": "zp113_tf_wd0_s{}", "mlp80c": "zp113_mlp_frac0.8_wd0_comm1_s{}", "mlp30": "zp113_mlp_frac0.3_wd0_s{}"}


def load(name):
    d = os.path.join(ROOT, "runs", name); f = lambda x: os.path.join(d, x)
    if not os.path.exists(f("trajectories.npz")): return None
    cfg = json.load(open(f("config.json"))); n = cfg.get("p", 113)
    T, M, S = np.load(f("trajectories.npz")), np.load(f("metrics.npz")), np.load(f("split.npz"))
    te = S["idx_test"]; pos = {int(p): i for i, p in enumerate(te)}
    clean = np.array([pos[int(p)] for p in swap_groups(n, S["idx_train"], te)["swap held out"]])
    acc = (T["margin_test"][:, clean] > 0).mean(1)
    D = np.load(f("defect.npz")) if os.path.exists(f("defect.npz")) else None
    R = np.load(f("robust_defect.npz")) if os.path.exists(f("robust_defect.npz")) else None
    return dict(name=name, cfg=cfg, step=T["step"], clean=acc, all=M["test_acc"], msteps=M["step"],
                en=M["embed_sqnorm"] if "embed_sqnorm" in M.files else None,
                defect=float(D["defect_eq_test"][-1]) if D is not None else np.nan,
                ndefect=float(R["defect_norm"][-1]) if R is not None else np.nan)


def first(r, level):
    """(step, checkpoint index) where clean accuracy first reaches level, or (None, None)."""
    ok = np.where(r["clean"] >= level)[0]
    return (int(r["step"][ok[0]]), int(ok[0])) if len(ok) else (None, None)


def faster_a(r, b):        # R4a: 99% more than 2 saved checkpoints before the baseline
    s, i = first(r, 0.99); sb, ib = first(b, 0.99)
    if s is None: return False
    if sb is None: return True
    return int(np.searchsorted(b["step"], s)) < ib - 2       # index on the baseline's checkpoint grid


def faster_b(r, b):        # R4b: both 50% and 99% earlier
    out = []
    for lv in (0.5, 0.99):
        s, _ = first(r, lv); sb, _ = first(b, lv)
        out.append(s is not None and (sb is None or s < sb))
    return all(out)


def verdict(k, n):
    return "HOLDS" if k == 3 and n == 3 else ("inconclusive" if k == 2 and n == 3 else ("does not hold" if n == 3 else f"{k}/{n} (incomplete)"))


def guard(runs):           # R9
    commits = {r["cfg"].get("git_commit") for r in runs}
    dirty = [r["name"] for r in runs if r["cfg"].get("git_dirty")]
    if len(commits) > 1 or dirty or None in commits:
        sys.exit(f"R9 version guard: runs come from commits {commits}; trained with uncommitted changes: {dirty[:5]}"
                 f"{' ...' if len(dirty) > 5 else ''}. No table written.")


def main():
    names = sorted(os.path.basename(p) for p in glob.glob(os.path.join(ROOT, "runs", "zp113_restr_*")) if os.path.isdir(p))
    runs = [r for r in (load(n) for n in names) if r is not None]
    if not runs: sys.exit("no finished zp113_restr_* runs yet")
    guard(runs)
    cells = defaultdict(list)
    for r in runs:
        parts = r["name"].split("_"); setup, typ, aset, seed = parts[2], parts[3], "_".join(parts[4:-1]), int(parts[-1][1:])
        cells[(setup, typ, aset)].append((seed, r))
    fs = lambda s: "never" if s is None else f"{s / 1000:.1f}k"
    L = ["# Frequency-restriction experiment, stage 1 (src/restrict_summary.py; rules: notes/rules-freq-restriction.md)", "",
         f"{len(runs)} runs read; all from git commit {runs[0]['cfg'].get('git_commit')} (R9). Clean = held-out pairs whose swap is also held out (R2).", "",
         "## R4 / R5 / R6 verdicts per cell (counts over seeds 0-2)", "",
         "| setup | type | allowed | n | R4a faster (99% by >2 ckpts) | R4b faster (50% & 99%) | R5 rescue: 75% clean | R5 rescue: 99% clean |",
         "|---|---|---|---|---|---|---|---|"]
    detail = ["", "## Per run (R2, R7, R10)", "",
              "| run | clean 50% / 75% / 99% | baseline clean 50% / 75% / 99% | final clean / all-pairs acc | defect (baseline) | normalized defect (baseline) | embed sq-norm step 0 / at 99% / end, ratio to baseline at step 0 |",
              "|---|---|---|---|---|---|---|"]
    for (setup, typ, aset), lst in sorted(cells.items()):
        ka = kb = k75 = k99 = 0; n = 0
        for seed, r in sorted(lst):
            b = load(BASE[setup].format(seed))
            if b is None: continue
            n += 1; ka += faster_a(r, b); kb += faster_b(r, b)
            k75 += first(r, 0.75)[0] is not None; k99 += first(r, 0.99)[0] is not None
            lv = lambda x: " / ".join(fs(first(x, v)[0]) for v in (0.5, 0.75, 0.99))
            en = r["en"]; i99 = first(r, 0.99)[1]
            ens = "—" if en is None else (f"{en[0]:.0f} / {('—' if i99 is None else f'{en[min(i99, len(en) - 1)]:.0f}')} / {en[-1]:.0f}"
                                          + (f", x{en[0] / b['en'][0]:.2f}" if b["en"] is not None else ""))
            detail.append(f"| {r['name']} | {lv(r)} | {lv(b)} | {r['clean'][-1]:.3f} / {r['all'][-1]:.3f} | {r['defect']:.3f} ({b['defect']:.3f}) | "
                          f"{r['ndefect']:.3f} ({b['ndefect']:.3f}) | {ens} |")
        rescue = setup in ("tfnowd", "mlp30")
        # R4 is reported only where the baseline generalizes (tfwd, mlp80c); for the rescue setups the baseline never
        # reaches the level, so R4a/R4b would just repeat R5-99% (review, Nov 23).
        L.append(f"| {setup} | {typ} | {aset} | {n} | "
                 + ("— | — | " if rescue else f"{ka}/{n} {verdict(ka, n)} | {kb}/{n} {verdict(kb, n)} | ")
                 + (f"{k75}/{n} {verdict(k75, n)} | {k99}/{n} {verdict(k99, n)} |" if rescue else "— | — |"))
    L += detail
    L += ["", "R10: baselines (zp113_tf_s<i> etc.) trained before Nov 18 have no embed_sqnorm column; their ratio is shown as —."]
    open(os.path.join(ROOT, "notes", "restrict-summary.md"), "w").write("\n".join(L) + "\n")
    print("\n".join(L[:12])); print(f"... wrote notes/restrict-summary.md ({len(runs)} runs)")


if __name__ == "__main__":
    main()
