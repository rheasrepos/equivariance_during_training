"""Run the next batch of experiments, in priority order.

    python scripts/run_experiments.py          # run everything not done yet
    python scripts/run_experiments.py --list   # show status: done / certs (trained, certificates missing) / todo

Each experiment below is one training run. For each, this script
  1. trains it               (src/train.py)
  2. measures the defect     (src/defect.py)
  3. computes certificates   (src/certificates.py)
and skips any run that is already finished, so it is safe to stop (Ctrl-C) and start again.
At the end it builds the comparison table: notes/compare-runs.md and figures/compare_runs.png.

To change what runs: edit the EXPERIMENTS list. Delete or comment out a line to skip it, copy a line to add one.
Every setting is an argument of src/train.py (see `python src/train.py --help`).
"""
import os, subprocess, sys

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
PY = sys.executable

# (run name, what it tests, training settings)
EXPERIMENTS = [
    # --- Weight decay: does stronger weight decay make S5 grok sooner, roughly in proportion?
    #     (The "weight-decay clock" paper predicts grokking time ∝ 1 / (learning rate × weight decay).)
    #     Weight decay 1.0 already exists: s5_mlp_s0, s5_mlp_s1, s5_mlp_s2.  ~7 min each.
    ("s5_mlp_wd0.3_s0", "weight decay 0.3", "--group s5 --model mlp --train_frac 0.4 --steps 100000 --wd 0.3 --seed 0"),
    ("s5_mlp_wd0.3_s1", "weight decay 0.3", "--group s5 --model mlp --train_frac 0.4 --steps 100000 --wd 0.3 --seed 1"),
    ("s5_mlp_wd3.0_s0", "weight decay 3.0", "--group s5 --model mlp --train_frac 0.4 --steps 100000 --wd 3.0 --seed 0"),
    ("s5_mlp_wd3.0_s1", "weight decay 3.0", "--group s5 --model mlp --train_frac 0.4 --steps 100000 --wd 3.0 --seed 1"),

    # --- Architecture vs group: why is the MLP almost exactly symmetric but the transformer isn't?
    # Same transformer as before, but trained on 40% of pairs like the MLP (rules out training fraction).  ~25 min.
    ("zp113_tf40_s0", "transformer, 40% training data", "--group zp --p 113 --model transformer --train_frac 0.4 --steps 30000 --seed 0"),
    # Same transformer trained 100k steps instead of 30k: does its 0.25 floor shrink with more time?  ~50 min.
    ("zp113_tf_long_s0", "transformer, trained longer", "--group zp --p 113 --model transformer --train_frac 0.3 --steps 100000 --seed 0"),
    # Transformer on S5: completes the 2x2 (MLP / transformer  x  Z113 / S5).  ~50-60 min.
    ("s5_tf_s0", "transformer on S5", "--group s5 --model transformer --train_frac 0.4 --steps 100000 --seed 0"),
    # More seeds of the MLP on Z113, so that cell isn't a single run.  ~7 min each.
    ("zp113_mlp_s1", "MLP on Z113, seed 1", "--group zp --p 113 --model mlp --train_frac 0.4 --steps 100000 --seed 1"),
    ("zp113_mlp_s2", "MLP on Z113, seed 2", "--group zp --p 113 --model mlp --train_frac 0.4 --steps 100000 --seed 2"),
]

# --- Model size: is the transformer's ~0.25 readout floor a small-model effect?
#     Same task and settings as the 5 original transformer seeds (Z113, 30% data, 30k steps); only the size changes.
#     Default size is width 128, 1 layer. MLP width is 4 x width. Wider/deeper runs are slower (~30–60 min each).
EXPERIMENTS += [
    ("zp113_tf_d256_s0", "transformer width 256", "--group zp --p 113 --model transformer --d_model 256 --train_frac 0.3 --steps 30000 --seed 0"),
    ("zp113_tf_d512_s0", "transformer width 512", "--group zp --p 113 --model transformer --d_model 512 --train_frac 0.3 --steps 30000 --seed 0"),
    ("zp113_tf_L2_s0",   "transformer 2 layers",  "--group zp --p 113 --model transformer --n_layers 2 --train_frac 0.3 --steps 30000 --seed 0"),
    ("zp113_tf_d256_s1", "transformer width 256, seed 1", "--group zp --p 113 --model transformer --d_model 256 --train_frac 0.3 --steps 30000 --seed 1"),
    ("zp113_tf_L2_s1",   "transformer 2 layers, seed 1",  "--group zp --p 113 --model transformer --n_layers 2 --train_frac 0.3 --steps 30000 --seed 1"),
    # Width 1024 (~13M parameters, ~60x the default). Last because it is the slowest (likely a few hours).
    # If it hasn't grokked by 30k steps, rerun it with more steps rather than reading its floor.
    ("zp113_tf_d1024_s0", "transformer width 1024", "--group zp --p 113 --model transformer --d_model 1024 --train_frac 0.3 --steps 30000 --seed 0"),
]

# --- Symmetry penalty: does symmetry CAUSE grokking? Add  mu * (equivariance defect on training pairs)  to the loss.
#     Same setup as the 5 original transformer seeds (Z113, 30% data, 30k steps, ~15 min each).
#     Prediction if symmetry drives grokking: mu > 0 groks earlier, mu < 0 later or never, and the random-order
#     control (same penalty, no group structure) does NOT speed it up.
TF = "--group zp --p 113 --model transformer --train_frac 0.3 --steps 30000"
EXPERIMENTS += [
    ("zp113_tf_sym1_s0",     "reward symmetry, mu = 1",            f"{TF} --sym_penalty 1 --seed 0"),
    ("zp113_tf_sym1_s1",     "reward symmetry, mu = 1, seed 1",    f"{TF} --sym_penalty 1 --seed 1"),
    ("zp113_tf_sym1_s2",     "reward symmetry, mu = 1, seed 2",    f"{TF} --sym_penalty 1 --seed 2"),
    ("zp113_tf_sym0.1_s0",   "reward symmetry, mu = 0.1",          f"{TF} --sym_penalty 0.1 --seed 0"),
    ("zp113_tf_symrand1_s0", "CONTROL: random order, mu = 1",      f"{TF} --sym_penalty 1 --sym_target random --seed 0"),
    ("zp113_tf_symrand1_s1", "CONTROL: random order, mu = 1, s1",  f"{TF} --sym_penalty 1 --sym_target random --seed 1"),
    ("zp113_tf_symneg1_s0",  "penalize symmetry, mu = -1",         f"{TF} --sym_penalty -1 --seed 0"),
    ("zp113_tf_symneg1_s1",  "penalize symmetry, mu = -1, seed 1", f"{TF} --sym_penalty -1 --seed 1"),
    ("zp113_tf_wd0_s0",      "no weight decay (baseline for next)", f"{TF} --wd 0 --seed 0"),
    ("zp113_tf_sym1_wd0_s0", "can the penalty replace weight decay?", f"{TF} --wd 0 --sym_penalty 1 --seed 0"),
]

# --- Necessity and persistence (follow-ups to the symmetry penalty). Z113 transformer, ~15-20 min each.
#     Fourier penalty: push DOWN the share of the embeddings' power in their top 5 frequencies (the rotation
#     mechanism) instead of the output symmetry. Still groks -> few-frequency rotations are not necessary.
#     sym_until: reward symmetry (mu = 1) only for the first T steps, then plain training. Keeps generalizing ->
#     the symmetric solution persists on its own; slides back to memorizing -> the penalty was holding it up.
EXPERIMENTS += [
    ("zp113_tf_fourier1_s0",        "block rotation mechanism, nu = 1",         f"{TF} --fourier_penalty 1 --seed 0"),
    ("zp113_tf_fourier1_s1",        "block rotation mechanism, nu = 1, seed 1", f"{TF} --fourier_penalty 1 --seed 1"),
    ("zp113_tf_fourier10_s0",       "block rotation mechanism, nu = 10",        f"{TF} --fourier_penalty 10 --seed 0"),
    # nu = 10 was mid-jump at step 30k (test 0.28 -> 0.66 over the last 2k steps) and nu = 1 stuck at 0.11-0.16:
    # train longer to see where each ends up.
    # (lower priority now: the embedding penalty is routed around)  ("zp113_tf_fourier10_60k_s0",   "block rotation mechanism, nu = 10, 60k",   f"{TF} --fourier_penalty 10 --steps 60000 --seed 0"),
    # (lower priority now: the embedding penalty is routed around)  ("zp113_tf_fourier1_60k_s0",    "block rotation mechanism, nu = 1, 60k",    f"{TF} --fourier_penalty 1 --steps 60000 --seed 0"),
    ("zp113_tf_sym1_until1000_s0",  "reward symmetry only until step 1000",     f"{TF} --sym_penalty 1 --sym_until 1000 --seed 0"),
    ("zp113_tf_sym1_until1000_s1",  "reward symmetry only until step 1000, s1", f"{TF} --sym_penalty 1 --sym_until 1000 --seed 1"),
    ("zp113_tf_sym1_until500_s0",   "reward symmetry only until step 500",      f"{TF} --sym_penalty 1 --sym_until 500 --seed 0"),
    ("zp113_tf_sym0.1_s1",          "reward symmetry, mu = 0.1, seed 1",        f"{TF} --sym_penalty 0.1 --seed 1"),
    ("zp113_tf_symneg1_s2",         "penalize symmetry, mu = -1, seed 2",       f"{TF} --sym_penalty -1 --seed 2"),
]

# --- Necessity, done properly: the embedding penalty was routed around (later layers still read single frequencies
#     cheaply). These push the same "few frequencies" pressure onto the hidden neurons, and onto the OUTPUT scores,
#     which cannot be routed around. Computed on all input pairs (inputs only, no labels). ~2x slower than plain runs.
#     Check train accuracy too: if a run cannot even memorize, the penalty is just too strong and the run says nothing.
EXPERIMENTS += [
    ("zp113_tf_outfourier1_s0",  "few-frequency OUTPUT blocked, nu = 1",          f"{TF} --output_fourier_penalty 1 --seed 0"),
    ("zp113_tf_outfourier1_s1",  "few-frequency OUTPUT blocked, nu = 1, seed 1",  f"{TF} --output_fourier_penalty 1 --seed 1"),
    ("zp113_tf_outfourier0.1_s0", "few-frequency OUTPUT blocked, nu = 0.1",       f"{TF} --output_fourier_penalty 0.1 --seed 0"),
    ("zp113_tf_neufourier1_s0",  "few-frequency NEURONS blocked, nu = 1",         f"{TF} --neuron_fourier_penalty 1 --seed 0"),
    ("zp113_tf_neufourier1_s1",  "few-frequency NEURONS blocked, nu = 1, seed 1", f"{TF} --neuron_fourier_penalty 1 --seed 1"),
    # controls for the necessity and symmetry results
    ("zp113_tf_outrandom1_s0",   "CONTROL: same output penalty in a RANDOM basis, nu = 1",   f"{TF} --output_fourier_penalty 1 --output_penalty_basis random --seed 0"),
    ("zp113_tf_outrandom1_s1",   "CONTROL: same output penalty in a RANDOM basis, seed 1",   f"{TF} --output_fourier_penalty 1 --output_penalty_basis random --seed 1"),
    ("zp113_tf_symrelabel1_s0",  "CONTROL: reward a valid cyclic symmetry on RELABELED answers", f"{TF} --sym_penalty 1 --sym_target relabeled --seed 0"),
    ("zp113_tf_symrelabel1_s1",  "CONTROL: relabeled symmetry, seed 1",                      f"{TF} --sym_penalty 1 --sym_target relabeled --seed 1"),
    ("zp113_tf_symflat1_s0",     "CONTROL: reward all WRONG answers scoring the same",       f"{TF} --sym_penalty 1 --sym_target flat_wrong --seed 0"),
    ("zp113_tf_symflat1_s1",     "CONTROL: all wrong answers the same, seed 1",              f"{TF} --sym_penalty 1 --sym_target flat_wrong --seed 1"),
    ("zp113_tf_outfourier0.01_s0", "few-frequency OUTPUT blocked, nu = 0.01 (dose)",         f"{TF} --output_fourier_penalty 0.01 --seed 0"),
    ("zp113_tf_outfourier10_s0", "few-frequency OUTPUT blocked, nu = 10 (dose)",             f"{TF} --output_fourier_penalty 10 --seed 0"),
    ("zp113_tf_outfourier1_long_s0", "few-frequency OUTPUT blocked, nu = 1, 90k steps",      "--group zp --p 113 --model transformer --train_frac 0.3 --steps 90000 --output_fourier_penalty 1 --seed 0"),
    # Hwang & Park 2026 setting: MLP, 80% data, commutativity loss, with / without weight decay
    ("zp113_mlp_frac0.8_wd0_s0",      "MLP 80% data, no weight decay (baseline)",            "--group zp --p 113 --model mlp --train_frac 0.8 --wd 0 --seed 0"),
    ("zp113_mlp_frac0.8_wd0_comm1_s0", "MLP 80% data, no weight decay, commutativity loss",  "--group zp --p 113 --model mlp --train_frac 0.8 --wd 0 --comm_penalty 1 --seed 0"),
    ("zp113_mlp_frac0.8_comm1_s0",     "MLP 80% data, weight decay, commutativity loss",     "--group zp --p 113 --model mlp --train_frac 0.8 --comm_penalty 1 --seed 0"),
    ("zp113_mlp_frac0.8_wd0_sym1_s0",  "MLP 80% data, no weight decay, OUR symmetry reward", "--group zp --p 113 --model mlp --train_frac 0.8 --wd 0 --sym_penalty 1 --seed 0"),
    # Nov 13: seeds 1 and 2 for the four MLP 80% runs (does 'generalizes without the rule' replicate?)
    ("zp113_mlp_frac0.8_wd0_s1", "MLP 80% data, no weight decay (baseline), seed 1", "--group zp --p 113 --model mlp --train_frac 0.8 --wd 0 --seed 1"),
    ("zp113_mlp_frac0.8_wd0_comm1_s1", "MLP 80% data, no weight decay, commutativity loss, seed 1", "--group zp --p 113 --model mlp --train_frac 0.8 --wd 0 --comm_penalty 1 --seed 1"),
    ("zp113_mlp_frac0.8_comm1_s1", "MLP 80% data, weight decay, commutativity loss, seed 1", "--group zp --p 113 --model mlp --train_frac 0.8 --comm_penalty 1 --seed 1"),
    ("zp113_mlp_frac0.8_wd0_sym1_s1", "MLP 80% data, no weight decay, OUR symmetry reward, seed 1", "--group zp --p 113 --model mlp --train_frac 0.8 --wd 0 --sym_penalty 1 --seed 1"),
    ("zp113_mlp_frac0.8_wd0_s2", "MLP 80% data, no weight decay (baseline), seed 2", "--group zp --p 113 --model mlp --train_frac 0.8 --wd 0 --seed 2"),
    ("zp113_mlp_frac0.8_wd0_comm1_s2", "MLP 80% data, no weight decay, commutativity loss, seed 2", "--group zp --p 113 --model mlp --train_frac 0.8 --wd 0 --comm_penalty 1 --seed 2"),
    ("zp113_mlp_frac0.8_comm1_s2", "MLP 80% data, weight decay, commutativity loss, seed 2", "--group zp --p 113 --model mlp --train_frac 0.8 --comm_penalty 1 --seed 2"),
    ("zp113_mlp_frac0.8_wd0_sym1_s2", "MLP 80% data, no weight decay, OUR symmetry reward, seed 2", "--group zp --p 113 --model mlp --train_frac 0.8 --wd 0 --sym_penalty 1 --seed 2"),
    # Nov 13: data-fraction confound check - MLP at the transformer's 30% data, no weight decay
    ("zp113_mlp_frac0.3_wd0_s0",      "MLP 30% data, no weight decay",                       "--group zp --p 113 --model mlp --train_frac 0.3 --wd 0 --seed 0"),
    ("zp113_mlp_frac0.3_wd0_sym1_s0", "MLP 30% data, no weight decay, OUR symmetry reward",  "--group zp --p 113 --model mlp --train_frac 0.3 --wd 0 --sym_penalty 1 --seed 0"),
    # Nov 16 (a): more seeds for finding 129 (architecture, not data fraction). MLP runs ~5 min, transformer ~40 min.
    ("zp113_mlp_frac0.3_wd0_s1",      "MLP 30% data, no weight decay, seed 1",               "--group zp --p 113 --model mlp --train_frac 0.3 --wd 0 --seed 1"),
    ("zp113_mlp_frac0.3_wd0_s2",      "MLP 30% data, no weight decay, seed 2",               "--group zp --p 113 --model mlp --train_frac 0.3 --wd 0 --seed 2"),
    ("zp113_mlp_frac0.3_wd0_sym1_s1", "MLP 30% data, no weight decay, symmetry reward, seed 1", "--group zp --p 113 --model mlp --train_frac 0.3 --wd 0 --sym_penalty 1 --seed 1"),
    ("zp113_mlp_frac0.3_wd0_sym1_s2", "MLP 30% data, no weight decay, symmetry reward, seed 2", "--group zp --p 113 --model mlp --train_frac 0.3 --wd 0 --sym_penalty 1 --seed 2"),
    ("zp113_tf_sym1_wd0_s1",          "transformer, no weight decay, symmetry reward, seed 1", f"{TF} --wd 0 --sym_penalty 1 --seed 1"),
    ("zp113_tf_sym1_wd0_s2",          "transformer, no weight decay, symmetry reward, seed 2", f"{TF} --wd 0 --sym_penalty 1 --seed 2"),
    # Nov 16 (b): the two fixes named in finding 90, used as training losses. Reward: does it still speed grokking?
    #             Penalize (mu = -1): can the network still game it and grok anyway?
    ("zp113_tf_symnorm1_s0",     "reward NORMALIZED symmetry (scale-free), mu = 1",       f"{TF} --sym_penalty 1 --sym_target normalized --seed 0"),
    ("zp113_tf_symnorm1_s1",     "reward normalized symmetry, seed 1",                    f"{TF} --sym_penalty 1 --sym_target normalized --seed 1"),
    ("zp113_tf_symnormneg1_s0",  "penalize NORMALIZED symmetry, mu = -1 (can it be gamed?)", f"{TF} --sym_penalty -1 --sym_target normalized --seed 0"),
    ("zp113_tf_symnormneg1_s1",  "penalize normalized symmetry, seed 1",                  f"{TF} --sym_penalty -1 --sym_target normalized --seed 1"),
    ("zp113_tf_symdec1_s0",      "reward equal DECISIVE margins (correct vs runner-up), mu = 1", f"{TF} --sym_penalty 1 --sym_target decisive --seed 0"),
    # Nov 16 (b2): symdec1_s0 got stuck at 0.1% TRAIN accuracy - that loss has a barrier at margin 0 (see train.py
    #              decisive_abs_defect). Fixed version, plus a third seed for the normalized reward / penalty.
    ("zp113_tf_symdecabs1_s0",    "reward equal decisive margins, FIXED loss, mu = 1",    f"{TF} --sym_penalty 1 --sym_target decisive_abs --seed 0"),
    ("zp113_tf_symdecabs1_s1",    "reward equal decisive margins, fixed loss, seed 1",    f"{TF} --sym_penalty 1 --sym_target decisive_abs --seed 1"),
    ("zp113_tf_symdecabsneg1_s0", "penalize equal decisive margins, fixed loss, mu = -1", f"{TF} --sym_penalty -1 --sym_target decisive_abs --seed 0"),
    ("zp113_tf_symnorm1_s2",      "reward normalized symmetry, seed 2",                   f"{TF} --sym_penalty 1 --sym_target normalized --seed 2"),
    ("zp113_tf_symnormneg1_s2",   "penalize normalized symmetry, seed 2",                 f"{TF} --sym_penalty -1 --sym_target normalized --seed 2"),
    # Nov 16 (c), PRELIMINARY: un-grokking. Start from the grokked seed-0 network (step 30000), block its few-frequency
    #             output for 10k steps, then 10k steps of plain training. Control: the same penalty in a random basis.
    ("zp113_tf_ungrok_s0",       "PRELIM: grokked net + output penalty for 10k steps, then plain", "--group zp --p 113 --model transformer --train_frac 0.3 --steps 20000 --seed 0 --init_from runs/zp113_tf_s0/ckpt_30000.pt --output_fourier_penalty 1 --output_fourier_until 10000"),
    ("zp113_tf_ungrok_rand_s0",  "PRELIM control: same, penalty in a RANDOM basis",       "--group zp --p 113 --model transformer --train_frac 0.3 --steps 20000 --seed 0 --init_from runs/zp113_tf_s0/ckpt_30000.pt --output_fourier_penalty 1 --output_penalty_basis random --output_fourier_until 10000"),
    # Nov 17: optional experiments before the Nov 22 freeze.
    #   Un-grokking: second seed (+ its control) and a 10x stronger penalty. Control for findings 137/140: penalize the
    #   normalized defect measured against a RELABELED arrangement - if that also blocks, the block is not about the group.
    ("zp113_tf_ungrok_s1",       "PRELIM: un-grok seed 1 (from zp113_tf_s1 step 30k)",      "--group zp --p 113 --model transformer --train_frac 0.3 --steps 20000 --seed 1 --init_from runs/zp113_tf_s1/ckpt_30000.pt --output_fourier_penalty 1 --output_fourier_until 10000"),
    ("zp113_tf_ungrok_rand_s1",  "PRELIM control: un-grok seed 1, RANDOM basis",            "--group zp --p 113 --model transformer --train_frac 0.3 --steps 20000 --seed 1 --init_from runs/zp113_tf_s1/ckpt_30000.pt --output_fourier_penalty 1 --output_penalty_basis random --output_fourier_until 10000"),
    ("zp113_tf_ungrok_nu10_s0",  "PRELIM: un-grok seed 0 with nu = 10",                     "--group zp --p 113 --model transformer --train_frac 0.3 --steps 20000 --seed 0 --init_from runs/zp113_tf_s0/ckpt_30000.pt --output_fourier_penalty 10 --output_fourier_until 10000"),
    ("zp113_tf_symnormrelneg1_s0", "CONTROL: penalize normalized defect vs a RELABELED arrangement", f"{TF} --sym_penalty -1 --sym_target normalized_relabeled --seed 0"),
    ("zp113_tf_symnormrelneg1_s1", "CONTROL: same, seed 1",                                  f"{TF} --sym_penalty -1 --sym_target normalized_relabeled --seed 1"),
]

# ======================================================================================================================
# Nov 17: frequency-restriction experiment, STAGE 1. Design decided with Rhea on Nov 17 (notes/design-freq-restriction.md).
#   Allowed set: the 5 key frequencies the source run found (strongest first), 5 OTHER frequencies (seeded random choice,
#   avoiding the sources' keys: rng(100 + seed)), or a random 11-dim subspace (constant + 10 random directions).
#   Types: hard (embeddings), hard + readout, soft nu = 1, Fourier dropout p = 0.5, online frequency-gated neuron
#   dropout p = 0.5 (cutoffs 0.35 / 0.50 / 0.65 for key; 0.50 for other).
#   Setups: tfwd = transformer, 30 pct data, wd 1; tfnowd = transformer, 30 pct, wd 0; mlp80c = MLP, 80 pct, no wd +
#   commutativity loss; mlp30 = MLP, 30 pct, no wd (keys from its symmetry-reward twin AND from zp113_mlp_s<i>).
#   Order: closers first (relabel seed 2, restart controls, 30k un-grokking, tf wd0 baselines), then seed 0's whole
#   grid, then seed 1, then seed 2 - stop any time and you have complete seeds.
RESTRICT_KEY = {'tf': [[5, 18, 27, 48, 11], [11, 20, 16, 35, 22], [41, 54, 7, 40, 51]], 'mlp80c': [[42, 11, 31, 21, 20], [3, 6, 31, 32, 11], [17, 53, 40, 47, 39]], 'twin': [[21, 30, 6, 42, 4], [1, 38, 6, 55, 3], [17, 40, 43, 51, 8]], 'wdmlp': [[20, 5, 39, 24, 7], [11, 3, 1, 31, 38], [24, 40, 53, 45, 17]]}
RESTRICT_OTHER = {('tfwd', 0): [6, 8, 34, 41, 45], ('tfwd', 1): [7, 17, 21, 40, 51], ('tfwd', 2): [9, 14, 22, 28, 31], ('tfnowd', 0): [6, 8, 34, 41, 45], ('tfnowd', 1): [7, 17, 21, 40, 51], ('tfnowd', 2): [9, 14, 22, 28, 31], ('mlp80c', 0): [5, 7, 34, 41, 46], ('mlp80c', 1): [9, 18, 21, 40, 51], ('mlp80c', 2): [8, 13, 22, 28, 31], ('mlp30', 0): [8, 10, 35, 43, 46], ('mlp30', 1): [10, 18, 22, 39, 50], ('mlp30', 2): [9, 13, 22, 28, 31]}
_SETUP_ARGS = {"tfwd": TF, "tfnowd": f"{TF} --wd 0",
               "mlp80c": "--group zp --p 113 --model mlp --train_frac 0.8 --wd 0 --comm_penalty 1",
               "mlp30": "--group zp --p 113 --model mlp --train_frac 0.3 --wd 0"}
_SOURCES = {"tfwd": ["tf"], "tfnowd": ["tf"], "mlp80c": ["mlp80c"], "mlp30": ["twin", "wdmlp"]}
_TYPES = [("hard", "--restrict hard", True), ("hardro", "--restrict hard --restrict_readout", True),
          ("soft1", "--restrict soft --restrict_strength 1", True), ("fdrop05", "--restrict fdrop --restrict_strength 0.5", False)]
_CLOSERS = [
    ("zp113_tf_symnormrelneg1_s2", "CONTROL: normalized penalty vs relabeled arrangement, seed 2", f"{TF} --sym_penalty -1 --sym_target normalized_relabeled --seed 2"),
] + [(f"zp113_tf_restart_s{i}", f"CONTROL: restart from seed {i} step 30k, fresh optimizer, NO penalty, 60k steps",
      f"--group zp --p 113 --model transformer --train_frac 0.3 --steps 60000 --seed {i} --init_from runs/zp113_tf_s{i}/ckpt_30000.pt")
     for i in range(3)] + \
    [(f"zp113_tf_ungrok30k_s{i}", f"un-grok seed {i}: output penalty 30k steps on, then 30k off",
      f"--group zp --p 113 --model transformer --train_frac 0.3 --steps 60000 --seed {i} --init_from runs/zp113_tf_s{i}/ckpt_30000.pt --output_fourier_penalty 1 --output_fourier_until 30000")
     for i in range(3)] + \
    [("zp113_tf_wd0_s1", "transformer, no weight decay, seed 1 (baseline for tfnowd)", f"{TF} --wd 0 --seed 1"),
     ("zp113_tf_wd0_s2", "transformer, no weight decay, seed 2 (baseline for tfnowd)", f"{TF} --wd 0 --seed 2")]


def _restrict_grid(i):
    out = []
    for setup, base in _SETUP_ARGS.items():
        sets = [(f"key{src}" if len(_SOURCES[setup]) > 1 else "key", RESTRICT_KEY[src][i], "key") for src in _SOURCES[setup]]
        sets += [("other", RESTRICT_OTHER[(setup, i)], "other"), ("rsub", None, "rsub")]
        for sname, fr, kind in sets:
            allowed = f"--embed_freqs {','.join(map(str, fr))}" if fr else "--embed_subspace_dim 11"
            for tname, targs, any_set in _TYPES:
                if kind == "rsub" and not any_set: continue
                out.append((f"zp113_restr_{setup}_{tname}_{sname}_s{i}", f"{setup}: {tname}, allowed = {sname} {fr or '(random 11-dim)'}",
                            f"{base} {allowed} {targs} --seed {i}"))
            if kind == "rsub": continue
            for c in ((0.35, 0.5, 0.65) if kind == "key" else (0.5,)):
                out.append((f"zp113_restr_{setup}_gate05c{int(c * 100):02d}_{sname}_s{i}", f"{setup}: neuron gate p 0.5 cutoff {c}, allowed = {sname} {fr}",
                            f"{base} {allowed} --restrict gate --restrict_strength 0.5 --gate_cutoff {c} --seed {i}"))
    return out


EXPERIMENTS += _CLOSERS + _restrict_grid(0) + _restrict_grid(1) + _restrict_grid(2)

# Nov 21 (decided by Rhea, pop-ups): STAGE 2 of the frequency restriction, under rules R1-R10. R11 asked for every type and
#   every arm; Rhea chose a PART (recorded as a deviation in notes/rules-freq-restriction.md): setups tfwd, tfnowd, mlp30;
#   types hardro, fdrop05, soft1; the 1 / 2 / 3-frequency sweep, strongest-first (topN) and weakest-first (botN); 3 seeds.
#   Key frequencies are each seed's stage-1 'key' list (defect.npz order, strongest first); mlp30 uses its twin's list.
#   Not run: hard, gates, mlp80c, the strength arms (soft nu 0.1 / 10, dropout p 0.25 / 0.75), the early-only arm.
_S2_SETUPS = {"tfwd": "tf", "tfnowd": "tf", "mlp30": "twin"}
_S2_TYPES = [t for t in _TYPES if t[0] in ("hardro", "fdrop05", "soft1")]


def _restrict_stage2(i):
    out = []
    for setup, src in _S2_SETUPS.items():
        base, key = _SETUP_ARGS[setup], RESTRICT_KEY[src][i]
        for n in (1, 2, 3):
            for order, fr in (("top", key[:n]), ("bot", key[-n:][::-1])):
                for tname, targs, _ in _S2_TYPES:
                    out.append((f"zp113_restr2_{setup}_{tname}_{order}{n}_s{i}",
                                f"stage 2, {setup}: {tname}, {n} key freq(s) {'strongest' if order == 'top' else 'weakest'}-first {fr}",
                                f"{base} --embed_freqs {','.join(map(str, fr))} {targs} --seed {i}"))
    return out


EXPERIMENTS += _restrict_stage2(0) + _restrict_stage2(1) + _restrict_stage2(2)

# Nov 24 (decided by Rhea, pop-ups): POST-FREEZE modular-learner experiment, rules in notes/rules-modular-learner.md
#   (fixed before any run). 6 arms x 5 training fractions x weight decay {1, 0} x 3 seeds = 180 runs.
_ML_FRACS = [(0.30, "30"), (0.10, "10"), (0.03, "3"), (0.01, "1"), (0.005, "05")]


def _modular_learner(i):
    k = RESTRICT_KEY["tf"][i]; one, five = str(k[0]), ",".join(map(str, k))
    arms = [("plain", "--model mlp"), ("sine", "--model mlp --activation sin"),
            ("rot1", f"--model mlp --fixed_embed_freqs {one}"), ("rot5", f"--model mlp --fixed_embed_freqs {five}"),
            ("mod1", f"--model module --module_freqs {one}"), ("mod5", f"--model module --module_freqs {five}")]
    out = []
    for arm, a in arms:
        for f, ftag in _ML_FRACS:
            for wd in (1, 0):
                out.append((f"zp113_modl_{arm}_f{ftag}_wd{wd}_s{i}", f"modular learner: {arm}, train {f:.1%}, wd {wd}",
                            f"--group zp --p 113 --steps 30000 --train_frac {f} --wd {wd} {a} --seed {i}"))
    return out


EXPERIMENTS += _modular_learner(0) + _modular_learner(1) + _modular_learner(2)

# Nov 20 (decided by Rhea, pop-ups): run in parallel with the stage-1 analysis; EXPLORATORY (outside rules R1-R11).
#   '+' token: inputs 'a op b ='; 30% of each operation's pairs; 60k steps; 1 seed first.
#   Fixed embeddings: number embeddings set to exact cos / sin of 5 frequencies, mixed into 128 dims by a fixed random
#   rotation, frozen. Each seed's own key frequencies, and the same 'other' sets as stage 1 (tfwd); 3 seeds.
_OP = "--group zp --p 113 --model transformer --train_frac 0.3 --steps 60000"
EXPERIMENTS += [
    ("zp113_plus_s0",      "'a + b =' with a constant '+' token (control), 60k steps", f"{_OP} --op_token plus --seed 0"),
    ("zp113_plusminus_s0", "'a op b =' with op in {+, -}, 60k steps",                  f"{_OP} --op_token mixed --seed 0"),
] + [(f"zp113_{t}_s{i}", f"Nov 26 post-freeze replication of zp113_{t}_s0 (notes/observations.md parts 24-25)",
      f"{_OP} --op_token {'plus' if t == 'plus' else 'mixed'} --seed {i}") for t in ("plus", "plusminus") for i in (1, 2)]
EXPERIMENTS += [(f"zp113_tf_fixedemb_key_s{i}", f"frozen cos/sin embeddings, own key freqs {RESTRICT_KEY['tf'][i]}",
      f"{TF} --fixed_embed_freqs {','.join(map(str, RESTRICT_KEY['tf'][i]))} --seed {i}") for i in range(3)] \
  + [(f"zp113_tf_fixedemb_other_s{i}", f"frozen cos/sin embeddings, other freqs {RESTRICT_OTHER[('tfwd', i)]}",
      f"{TF} --fixed_embed_freqs {','.join(map(str, RESTRICT_OTHER[('tfwd', i)]))} --seed {i}") for i in range(3)]

# --- S5 transformer (didn't grok in 100k steps at 40% data: test loss stayed ~28 the whole time, so simply
#     training longer is the least promising fix). Slow: ~2 h per 100k steps.
EXPERIMENTS += [
    ("s5_tf_frac0.6_s0", "transformer on S5, 60% data",          "--group s5 --model transformer --train_frac 0.6 --steps 100000 --seed 0"),
    ("s5_tf_sym1_s0",    "transformer on S5, symmetry penalty",  "--group s5 --model transformer --train_frac 0.4 --steps 100000 --sym_penalty 1 --seed 0"),
    # Uncomment to train 3x longer at 40% data (~6 h):
    # ("s5_tf_300k_s0",  "transformer on S5, 300k steps",        "--group s5 --model transformer --train_frac 0.4 --steps 300000 --seed 0"),
]

# --- Does the floor shrink smoothly with width? (512 and 1024 were single seeds; 512 broke the trend.)
#     Floor x width roughly constant would mean averaging of many small neuron errors (energy ~ 1/width).
EXPERIMENTS += [
    ("zp113_tf_d64_s0",   "transformer width 64",           "--group zp --p 113 --model transformer --d_model 64 --train_frac 0.3 --steps 30000 --seed 0"),
    ("zp113_tf_d512_s1",  "transformer width 512, seed 1",  "--group zp --p 113 --model transformer --d_model 512 --train_frac 0.3 --steps 30000 --seed 1"),
    ("zp113_tf_d1024_s1", "transformer width 1024, seed 1", "--group zp --p 113 --model transformer --d_model 1024 --train_frac 0.3 --steps 30000 --seed 1"),
]

# Nov 26 (POST-FREEZE, decided by Rhea, pop-ups): items from the proposal that were never run -- Z_59, and more seeds
# toward "at least five seeds per setup". Rules (28a-d) fixed first in notes/observations.md.
TF59 = "--group zp --p 59 --model transformer --train_frac 0.3 --steps 60000"
EXPERIMENTS += [(f"zp59_tf_s{i}", "POST-FREEZE: Z_59 transformer baseline", f"{TF59} --seed {i}") for i in range(5)] \
  + [(f"zp59_mlp_s{i}", "POST-FREEZE: Z_59 MLP baseline", f"--group zp --p 59 --model mlp --train_frac 0.4 --steps 100000 --seed {i}") for i in range(5)] \
  + [(f"zp59_tf_sym1_s{i}", "POST-FREEZE: Z_59 symmetry reward", f"{TF59} --sym_penalty 1 --seed {i}") for i in range(3)] \
  + [(f"zp59_tf_symrelabel1_s{i}", "POST-FREEZE: Z_59 relabeled control", f"{TF59} --sym_penalty 1 --sym_target relabeled --seed {i}") for i in range(3)] \
  + [(f"zp113_mlp_s{i}", "POST-FREEZE: MLP on Z113, more seeds", f"--group zp --p 113 --model mlp --train_frac 0.4 --steps 100000 --seed {i}") for i in (3, 4)] \
  + [(f"s5_mlp_s{i}", "POST-FREEZE: MLP on S5, more seeds", f"--group s5 --model mlp --train_frac 0.4 --steps 100000 --seed {i}") for i in (3, 4)] \
  + [(f"zp113_tf_symnormneg1_s{i}", "POST-FREEZE: normalized penalty, more seeds", f"{TF} --sym_penalty -1 --sym_target normalized --seed {i}") for i in (3, 4)] \
  + [(f"zp113_tf_symnormrelneg1_s{i}", "POST-FREEZE: normalized penalty relabeled control, more seeds", f"{TF} --sym_penalty -1 --sym_target normalized_relabeled --seed {i}") for i in (3, 4)] \
  + [(f"zp113_tf_sym1_wd0_s{i}", "POST-FREEZE: no-wd reward transformer, more seeds", f"{TF} --wd 0 --sym_penalty 1 --seed {i}") for i in (3, 4)]

# Nov 30 (POST-FREEZE, decided by Rhea, pop-ups; rules (31a), (31b), (32) in notes/observations.md, fixed Nov 28)
EXPERIMENTS += [(f"zp113_tf_d64_s{i}", "POST-FREEZE (31a): transformer width 64, more seeds",
                 f"--group zp --p 113 --model transformer --d_model 64 --train_frac 0.3 --steps 30000 --seed {i}") for i in (1, 2)] \
  + [(f"s5_tf_frac0.6_s{i}", "POST-FREEZE (31b): transformer on S5, 60% data, more seeds",
      f"--group s5 --model transformer --train_frac 0.6 --steps 100000 --seed {i}") for i in (1, 2)] \
  + [("zp113_tf_optsave_s0", "POST-FREEZE (32): zp113_tf_s0 settings again, saving AdamW state at 30k",
      f"{TF} --seed 0 --save_opt_at 30000"),
     ("zp113_tf_ungrok30k_opt_s0", "POST-FREEZE (32): un-grok 30k on / 30k off, SAME optimizer continued",
      "--group zp --p 113 --model transformer --train_frac 0.3 --steps 60000 --seed 0 "
      "--init_from runs/zp113_tf_optsave_s0/ckpt_30000.pt --init_opt_from runs/zp113_tf_optsave_s0/opt_30000.pt "
      "--output_fourier_penalty 1 --output_fourier_until 30000")]

# Dec 16 (POST-FREEZE, decided by Rhea, pop-up; rule (53) in notes/observations.md, fixed first): transformer at the
# MLP's 40% data, more seeds (s0 = zp113_tf40_s0 above). ~9 min each.
EXPERIMENTS += [(f"zp113_tf40_s{i}", "POST-FREEZE (53): transformer, 40% training data, more seeds",
                 f"--group zp --p 113 --model transformer --train_frac 0.4 --steps 30000 --seed {i}") for i in (1, 2, 3, 4)]

# Older runs that only need certificates (no retraining).
EXISTING_RUNS = ["zp113_tf_s0", "zp113_tf_s1", "zp113_tf_s2", "zp113_tf_s3", "zp113_tf_s4", "zp113_tf_s0_shuf",
                 "zp113_mlp_s0", "s5_mlp_s0", "s5_mlp_s1", "s5_mlp_s2"]

# Analyses on an existing run that don't need training (Z_p only).
EXTRA_ANALYSES = [("src/ablate_leftover.py", "zp113_mlp_s0"), ("src/layer_defect.py", "zp113_mlp_s0")]


def path(*p):
    return os.path.join(ROOT, *p)


def is_done(name, needs="certificates.npz"):
    out, metrics = path("runs", name, needs), path("runs", name, "metrics.npz")
    return os.path.exists(out) and os.path.exists(metrics) and os.path.getmtime(out) >= os.path.getmtime(metrics)


def run(cmd, log=None):
    """Run a command from the project folder; print and save its output."""
    if cmd[0] == PY:
        cmd = [PY, "-u", *cmd[1:]]          # -u: print output immediately, so the log file fills in as it runs
    print("   $", " ".join(cmd))
    with subprocess.Popen(cmd, cwd=ROOT, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True) as p:
        f = open(path(log), "w") if log else None
        last = ""
        for line in p.stdout:
            last = line.rstrip()
            if f: f.write(line)
            if not log or "step" not in line:      # training prints a line every checkpoint; keep the screen quiet
                print("     ", last)
        if f: f.close()
    if log: print("      last line:", last)
    if p.returncode != 0:
        sys.exit(f"stopped: {' '.join(cmd)} failed (exit code {p.returncode})")


def main():
    if "--list" in sys.argv:
        only = [a for a in sys.argv[1:] if not a.startswith("--")]
        for name, what, _ in EXPERIMENTS:
            if only and not any(w in name for w in only): continue
            state = "done" if is_done(name) else "certs" if is_done(name, "defect.npz") else "todo"
            print(f"{state:5s} {name:22s} {what}")
        for name in EXISTING_RUNS:
            print(f"{'done' if is_done(name) else 'todo'}  {name:22s} certificates only")
        return

    for script, name in EXTRA_ANALYSES:
        print(f"\n== {script} on {name}")
        run([PY, script, f"runs/{name}"], log=f"runs/{name}_{os.path.basename(script)[:-3]}.log")

    only = [a for a in sys.argv[1:] if not a.startswith("--")]      # optional words: run only experiments whose name contains one
    for name, what, args in EXPERIMENTS:
        if only and not any(w in name for w in only):
            continue
        if is_done(name):
            print(f"\n== {name}: already done, skipping"); continue
        print(f"\n== {name}  ({what})")
        if is_done(name, "defect.npz"):          # trained and measured earlier (e.g. by hand): don't retrain
            print("   already trained, only adding certificates")
        else:
            run([PY, "src/train.py", *args.split(), "--name", name], log=f"runs/{name}.log")
            if "--op_token" in args:                  # defect.py / certificates.py assume 'a b =' inputs: train only
                open(path("runs", name, "certificates.npz"), "wb").close(); continue
            run([PY, "src/defect.py", f"runs/{name}"], log=f"runs/{name}_defect.log")
        run([PY, "src/certificates.py", f"runs/{name}"])

    for name in EXISTING_RUNS:
        if os.path.exists(path("runs", name)) and not is_done(name):
            print(f"\n== certificates for {name}")
            run([PY, "src/certificates.py", f"runs/{name}"])

    print("\n== comparison table")
    runs = sorted(f"runs/{d}" for d in os.listdir(path("runs")) if os.path.isdir(path("runs", d)))
    run([PY, "src/compare_runs.py", *runs])
    print("\nAll done. See notes/compare-runs.md and figures/compare_runs.png")


if __name__ == "__main__":
    main()
