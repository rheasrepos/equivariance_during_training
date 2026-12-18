"""Regenerate every report figure (and its notes table) from saved runs. Each figure gets a source footer, and
notes/figure-sources.md records the exact command and runs behind it (src/common.py save_figure).

Usage (from the project folder):
    python src/make_figures.py              all figures, in order (slow ones last)
    python src/make_figures.py --list       show the steps without running them
    python src/make_figures.py q3 q5        only steps whose name contains one of these words
Steps whose runs are missing are skipped with a note; a failing step does not stop the others.
"""
import glob, os, subprocess, sys, time

ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
PY = sys.executable
SEEDS = [f"runs/zp113_tf_s{i}" for i in range(5)]            # swap split only (feeds q3): 30k seed 3
sys.path.insert(0, os.path.join(ROOT, "src")); from common import TF_SEEDS
SEEDS40 = [f"runs/{r}" for r in TF_SEEDS]                   # Dec 16 (Rhea): seed 3 = 40k retrain in seeds summary, robust defect, q5, early signals, trajectories
MLP80 = sorted(glob.glob(os.path.join(ROOT, "runs", "zp113_mlp_frac0.8_*_s[012]")))
MLP80 = [os.path.relpath(p, ROOT) for p in MLP80 if os.path.isdir(p)]
MLP30 = [f"runs/zp113_mlp_frac0.3_wd0{t}_s{i}" for t in ("", "_sym1") for i in range(3)]
ROBUST = SEEDS40 + [f"runs/zp113_tf_{n}" for n in
                  ["symneg1_s0", "symneg1_s1", "symflat1_s0", "symflat1_s1", "symrelabel1_s0", "symrelabel1_s1", "outrandom1_s0",
                   "outrandom1_s1", "outfourier0.01_s0", "outfourier10_s0", "outfourier1_long_s0", "neufourier1_s0", "neufourier1_s1", "d1024_s1"]] + MLP80

STEPS = [  # (name, command args)   order: fast numpy-only figures first
    ("headline: transformer vs MLP at t50", ["src/headline_figure.py"]),
    ("transition windows (check 51)", ["src/transition_windows.py"]),
    ("necessity (Q1)",              ["src/necessity_figure.py"]),
    ("symmetry reward (Q2, Q4) + timeline s0", ["src/timeline_figures.py"]),
    ("timeline s1",                 ["src/timeline_figures.py", "zp113_tf_s1"]),
    ("timeline s4",                 ["src/timeline_figures.py", "zp113_tf_s4"]),
    ("seeds summary",               ["src/summarize_seeds.py", *SEEDS40, "--control", "runs/zp113_tf_s0_shuf"]),
    ("swap split (Q3 data)",        ["src/swap_split.py", *MLP80, *MLP30, *SEEDS, "runs/zp113_tf_wd0_s0", *[f"runs/zp113_tf_sym1_wd0_s{i}" for i in range(3)]]),
    ("q3 weight decay",             ["src/q3_figure.py"]),
    ("ungrok (Q1, preliminary)",    ["src/ungrok_figure.py"]),
    ("loss variants (normalized / decisive)", ["src/loss_variants_figure.py"]),
    ("q5 decisive defect",          ["src/q5_decisive_defect.py", *SEEDS40]),
    ("robust defect (appendix)",    ["src/robust_defect.py", *ROBUST]),
    ("compare runs",                ["src/compare_runs.py", *sorted(os.path.relpath(p, ROOT) + "/" for p in glob.glob(os.path.join(ROOT, "runs", "*")) if os.path.isdir(p))]),
    ("early signals",               ["src/early_signals.py", *SEEDS40]),
    ("trajectories (per-example)",  ["src/trajectory_analysis.py", *SEEDS40]),
    ("irrep defect (S5 + Z_p matrix representations)", ["src/irrep_defect.py", "runs/s5_mlp_s0", "runs/s5_mlp_s1", "runs/s5_mlp_s2",
                                     "runs/s5_tf_frac0.6_s0", "runs/zp113_tf_s0", "runs/zp113_mlp_s0"]),
] + [(f"nanda compare s{i}", ["src/progress_measures.py", f"runs/zp113_tf_s{i}"]) for i in range(5)] \
  + [(f"ablation tf s{i}", ["src/ablate_leftover.py", f"runs/zp113_tf_s{i}"]) for i in range(5)] \
  + [(f"ablation mlp s{i}", ["src/ablate_leftover.py", f"runs/zp113_mlp_s{i}"]) for i in range(5)] \
  + [("race: rule vs memorization (needs the ablation steps above)", ["src/race_figure.py"])] \
  + [(f"weights {r}", ["src/weights_figure.py", r]) for r in ["zp113_tf_s0", "zp113_mlp_s0", "zp113_tf_d1024_s0", "zp113_tf_fourier10_s0", "zp113_tf_sym1_s0"]] \
  + [(f"neuron transitions {r}", ["src/neuron_transitions.py", r]) for r in ["zp113_tf_s0", "zp113_mlp_s0", "zp113_tf_fourier10_s0", "zp113_tf_s0_shuf"]] \
  + [("representations (main)", ["src/representations.py", "--runs", "zp113_tf_s0", "zp113_tf_s1", "zp113_tf_s2", "zp113_mlp_s0", "s5_mlp_s0",
                                 "s5_tf_s0", "zp113_tf_L2_s0", "zp113_tf_s0_shuf"]),
     ("representations penalty", ["src/representations.py", "--tag", "penalty", "--runs", "zp113_tf_s0", "zp113_tf_sym1_s0", "zp113_tf_sym1_wd0_s0",
                                  "zp113_tf_symneg1_s0", "zp113_tf_symrand1_s0", "zp113_tf_wd0_s0"]),
     ("representations widths",  ["src/representations.py", "--tag", "widths", "--runs", "zp113_tf_s0", "zp113_mlp_s0", "zp113_tf_d256_s0",
                                  "zp113_tf_d512_s0", "zp113_tf_d1024_s0"])]


def missing_runs(args):
    out = []
    for a in args:
        if a.startswith("-") or a.startswith("src/"): continue
        p = os.path.join(ROOT, a if a.startswith("runs/") else os.path.join("runs", a))
        if (a.startswith("runs/") or "_s" in a) and not os.path.isdir(p): out.append(a)
    return out


def main():
    words = [w for w in sys.argv[1:] if not w.startswith("--")]
    steps = [s for s in STEPS if not words or any(w in s[0] for w in words)]
    if "--list" in sys.argv:
        for n, c in steps: print(f"{n:40s} python {' '.join(c[:4])}{' ...' if len(c) > 4 else ''}")
        return
    os.chdir(ROOT); failed, skipped = [], []
    for n, c in steps:
        miss = missing_runs(c[1:])
        if miss and n not in ("swap split (Q3 data)",):
            skipped.append(f"{n} (missing {', '.join(miss)})"); continue
        if miss: c = [x for x in c if x not in miss]
        t = time.time(); print(f"== {n}", flush=True)
        r = subprocess.run([PY, *c], stdout=subprocess.DEVNULL, stderr=subprocess.PIPE, text=True)
        if r.returncode: failed.append(n); print("   FAILED:", r.stderr.strip().splitlines()[-1] if r.stderr.strip() else r.returncode)
        else: print(f"   ok ({time.time() - t:.0f}s)")
    print("\nfailed:", failed or "none"); print("skipped:", skipped or "none")
    print("figure list with sources: notes/figure-sources.md")


if __name__ == "__main__":
    main()
