"""Small helpers shared by the analysis scripts, so every table uses the SAME definitions.

  checkpoints(run_dir)          checkpoint files of a run, sorted by step
  ckpt_step(path)               the step number in a checkpoint file name
  first_step(step, cond)        first step where cond is true (nan if never)
  grok_step(m, level=0.5)       first step with held-out accuracy > level, from metrics.npz (nan if never)
  median_seed(runs)             the representative run of a group: median step at 50% held-out accuracy (Dec 3)
  after_grokking(step, m)       which of `step` are after grokking (held-out accuracy >= 99%)
  onset(step, y, frac, m)       first step (after 3k) where y has moved `frac` of the way from its memorization level
                                (median over steps 500-3000) to its post-grokking level (median over checkpoints with
                                held-out accuracy >= 99%; the last 20 checkpoints if the run never got there).
                                nan if y never really moves (e.g. the shuffled-label control).
  onset_checked(step, y, frac, m)  onset() with a flag: "early" (groks by step 3000: undefined) or "floor" (true onset <= value)
  changed_loss(cfg)             True if the run is not plain: an extra loss term or a structural intervention (restriction, frozen embedding, op token, restart)
"""
import glob, os, re
import numpy as np



# ---- Dec 9 (Rhea): figures use the raddotcom palette (src/lib/theme.js in raddotcom). Matplotlib's "C0".."C9" are
# remapped to it, so scripts that use "C3" etc. pick it up; scripts with explicit hex colors use these names.
PAL = dict(primary="#ff8c42", secondary="#333333", accent="#4ecdc4", research="#3498db", programming="#45b7d1",
           music="#4caf3f", comedy="#feca57", art="#9b59b6", success="#2ecc71", error="#e74c3c", warning="#f39c12",
           coral="#ff6b6b", muted="#666666")
# Dec 9 (Rhea): defect = blue, accuracy = green. C3 (the "defect" color in older scripts) is blue; C0 light blue.
CYCLE = ["#45b7d1", "#ff8c42", "#4caf3f", "#3498db", "#9b59b6", "#feca57", "#ff6b6b", "#666666", "#f39c12", "#4ecdc4"]
DEFECT, ACC, CERT, TRAIN = "#3498db", "#4caf3f", "#f39c12", "#999999"   # training-split curves are grey
LOSS, SHARE, NEURON = "#e74c3c", "#ff8c42", "#9b59b6"                     # Dec 9 (Rhea): loss red, shares orange, neurons purple
try:
    import matplotlib as _mpl
    from cycler import cycler as _cycler
    _mpl.rcParams.update({"axes.prop_cycle": _cycler(color=CYCLE), "text.color": "#333333", "axes.labelcolor": "#333333",
                          "axes.edgecolor": "#333333", "xtick.color": "#333333", "ytick.color": "#333333",
                          "figure.facecolor": "white", "axes.facecolor": "white", "savefig.facecolor": "white"})
except ImportError:
    pass

def ckpt_step(path):
    return int(re.findall(r"ckpt_(\d+)", path)[0])


def checkpoints(run_dir):
    return sorted(glob.glob(os.path.join(run_dir, "ckpt_*.pt")), key=ckpt_step)


def first_step(step, cond):
    return int(step[np.argmax(cond)]) if np.any(cond) else np.nan


def grok_step(m, level=0.5):
    return first_step(m["step"], m["test_acc"] > level)


def median_seed(runs, root=None):
    """Dec 3 (Rhea): the representative run of a group = the run whose step at 50% held-out accuracy is the median of the
    group (fixed rule, not the best-looking run). Runs that never reach 50% count as latest. With an even count, the
    earlier of the two middle runs. Returns the run name."""
    root = root or os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
    t = []
    for r in runs:
        p = os.path.join(root, "runs", r, "metrics.npz")
        if not os.path.exists(p): continue
        g = grok_step(np.load(p)); t.append((np.inf if np.isnan(g) else g, r))
    t.sort(); return t[(len(t) - 1) // 2][1] if t else None


def after_grokking(step, m):
    return np.interp(step, m["step"], m["test_acc"]) >= 0.99


def onset_floor(step):
    """Dec 3, check 44: onset() only counts steps > 3000, so an onset equal to the first checkpoint after 3000 is a floor
    ("at or before this"), not a measurement. Runs that grok near 3k (Z113 MLPs) hit it."""
    s = np.asarray(step); s = s[s > 3000]
    return int(s[0]) if len(s) else None


# The report's 5 Z113 transformer seeds (Dec 16, Rhea): seed 3 is the 40k-step retrain (check 49); the 30k run ends
# 1.6k steps after its t50, so its post-grokking values are not a plateau. Used by every report figure that shows seeds.
TF_SEEDS = ["zp113_tf_s0", "zp113_tf_s1", "zp113_tf_s2", "zp113_tf_s3_40k", "zp113_tf_s4"]


def onset_checked(step, y, frac, m):
    """onset() plus why it may not be a measurement (Dec 15, pattern review Dec 3 / check 44). Returns (value, flag):
      flag "early": held-out accuracy passes 50% at or before step 3000, so the memorization window (steps 500-3000) is
                    not before grokking and onset() is undefined; value is nan.
      flag "floor": value equals the first checkpoint after 3000, so the true onset is at or before it.
      flag "":      an ordinary measurement (value may be nan if y never really moves)."""
    t50 = grok_step(m)
    if np.isfinite(t50) and t50 <= 3000: return np.nan, "early"
    v = onset(step, y, frac, m)
    return v, ("floor" if np.isfinite(v) and v == onset_floor(step) else "")


def onset(step, y, frac, m):
    step = np.asarray(step); y = np.asarray(y, float)
    mem = (step > 500) & (step < 3000)
    if not mem.any(): return np.nan
    post = after_grokking(step, m)
    if post.sum() < 2: post = np.arange(len(step)) >= len(step) - 20
    base, end = np.median(y[mem]), np.median(y[post])
    if abs(end - base) < 0.05 * max(abs(base), 1e-9): return np.nan       # never really moves
    thr = base + frac * (end - base)
    return first_step(step, ((y > thr) if end > base else (y < thr)) & (step > 3000))


PENALTIES = ["sym_penalty", "fourier_penalty", "output_fourier_penalty", "neuron_fourier_penalty", "comm_penalty"]


# Interventions that are not loss terms but still make a run non-plain (review Nov 23: without these, the 201 + 162
# frequency-restriction runs, frozen-embedding, op-token and restarted runs entered the "plain loss" tables of
# compare_runs.py and its weight-decay fit).
INTERVENTIONS = ["embed_freqs", "embed_subspace_dim", "restrict", "fixed_embed_freqs", "op_token", "init_from", "module_freqs"]


def changed_loss(cfg):
    """True if the run is not a plain run: an extra loss term (PENALTIES) or a structural intervention."""
    return any(cfg.get(k) for k in PENALTIES + INTERVENTIONS) or cfg.get("activation") not in (None, "relu")


# ---------------------------------------------------------------------------------------------------------------
# Figure provenance (Nov 13 cleanup): every report figure carries a source footer, and notes/figure-sources.md lists
# the exact command and every run each figure was made from.
ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))


def _runs_from_argv():
    out = []
    for a in __import__("sys").argv[1:]:
        if a.startswith("-"): continue
        d = a if os.path.isabs(a) else os.path.join(os.getcwd(), a)
        if not os.path.isdir(d): d = os.path.join(ROOT, "runs", a)
        if os.path.isdir(d) and os.path.exists(os.path.join(d, "config.json")): out.append(os.path.basename(os.path.normpath(d)))
    return out


def _atomic_json(obj, path):
    """Write JSON via a temporary file and an atomic rename, so a reader never sees a half-written or empty file
    (Nov 25: make_figures steps failed with an empty notes/figure-sources.json)."""
    import json, tempfile
    fd, tmp = tempfile.mkstemp(dir=os.path.dirname(path), suffix=".tmp")
    with os.fdopen(fd, "w") as f: json.dump(obj, f, indent=1, sort_keys=True)
    os.replace(tmp, path)


def register_file(out, runs=None):
    """Record a figure that was not saved through save_figure (e.g. a GIF from matplotlib.animation) in
    notes/figure-sources.json / .md with the same command / script / runs / date fields."""
    import sys, json, datetime
    script = os.path.relpath(os.path.abspath(sys.argv[0]), ROOT)
    args = [os.path.relpath(os.path.abspath(a), ROOT) if os.path.exists(a) else a for a in sys.argv[1:]]
    runs = sorted(set(runs if runs is not None else _runs_from_argv()))
    rel = os.path.relpath(os.path.abspath(out), ROOT)
    reg_path = os.path.join(ROOT, "notes", "figure-sources.json")
    try: reg = json.load(open(reg_path))
    except FileNotFoundError: reg = {}
    # any other read error (empty or half-synced file) must NOT be treated as "no figures": that would overwrite the
    # whole registry with one entry. Fail loudly instead.
    reg[rel] = dict(command=" ".join(["python", script] + args), script=script, runs=runs, date=datetime.date.today().isoformat())
    _atomic_json(reg, reg_path)
    _write_sources_md(reg)


def save_figure(fig, out, runs=None, dpi=150, **kw):
    """Add a 'Source:' footer (script, runs, date) to fig, save it, and record it in notes/figure-sources.md.
    runs: run names the figure reads; default = run folders given on the command line."""
    import sys, json, datetime
    script = os.path.relpath(os.path.abspath(sys.argv[0]), ROOT)
    args = [os.path.relpath(os.path.abspath(a), ROOT) if os.path.exists(a) else a for a in sys.argv[1:]]
    cmd = " ".join(["python", script] + args)
    runs = sorted(set(runs if runs is not None else _runs_from_argv()))
    listed = ", ".join(runs)
    if len(listed) > 140: listed = f"{len(runs)} runs ({runs[0]} ... {runs[-1]})"
    date = datetime.date.today().isoformat()
    rel = os.path.relpath(os.path.abspath(out), ROOT)
    footer = f"Source: {script}" + (f"  |  data: runs/ {listed}" if runs else "") + f"  |  made {date}  |  exact command and full run list: notes/figure-sources.md"
    fig.text(0.005, -0.005, footer, fontsize=6.5, color="0.45", ha="left", va="top", transform=fig.transFigure)
    kw.setdefault("facecolor", fig.get_facecolor())
    fig.savefig(out, dpi=dpi, bbox_inches="tight", pad_inches=0.12, **kw)
    reg_path = os.path.join(ROOT, "notes", "figure-sources.json")
    try: reg = json.load(open(reg_path))
    except FileNotFoundError: reg = {}
    # any other read error (empty or half-synced file) must NOT be treated as "no figures": that would overwrite the
    # whole registry with one entry. Fail loudly instead.
    reg[rel] = dict(command=cmd, script=script, runs=runs, date=date)
    _atomic_json(reg, reg_path)
    _write_sources_md(reg)
    return out


def _write_sources_md(reg):
    lines = ["# Figure sources (written automatically by src/common.py save_figure)", "",
             "Every figure in figures/ (outside figures/archive) with the command that made it and the runs it reads.", ""]
    for k in sorted(reg):
        r = reg[k]
        lines += [f"## {k}", f"- made {r['date']} by `{r['command']}`",
                  f"- runs ({len(r['runs'])}): " + (", ".join(r["runs"]) if r["runs"] else "(none listed)"), ""]
    open(os.path.join(ROOT, "notes", "figure-sources.md"), "w").write("\n".join(lines))
