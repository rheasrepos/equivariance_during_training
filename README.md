# Learned Equivariance During Training

Measuring and certifying rule-following in group-operation networks without knowing the circuit. Report: [report/main.pdf](report/main.pdf). Training checkpoints (`runs/`, about 107 GB) are not included; the commands below regenerate them.

Honors ML (CSCI-GA 3033, Kamath) course project — Rhea Madhogarhia. Proposal approved Oct 19 (5/5).

## Measure the defect on your own model

You need your model's logits on every pair `(x, y)` of a finite group, and the group's multiplication table
(identity = index 0). Nothing else: no circuit, no Fourier basis.

    pip install -r requirements.txt        # defect.py imports torch at the top; the function itself is numpy only
    cd src

```python
import numpy as np
from defect import equivariance_defect
from groups import make_group

table = make_group("s5").table             # or any (n, n) table; make_group("zp", p=113) for addition mod 113
n = table.shape[0]
L = ...                                    # (n*n, n) logits, row x*n + y = your model's outputs on pair (x, y)
train, held_out = ...                      # integer row indices of the training and held-out pairs

defect, margin, certified_share, _ = equivariance_defect(L, n, held_out, fit_pairs=train, table=table)
```

- `defect`: 0 means every held-out pair follows the shared pattern exactly; about 1 means no shared pattern (lookup).
- `certified_share`: fraction of held-out pairs whose answer must be correct because it stays close enough to the
  shared pattern. A certified answer is always correct; a correct answer need not be certified.
- Always pass `fit_pairs=train`, so held-out pairs do not help build the pattern they are checked against.
- Check: `python tests/test_defect.py` (an exactly equivariant network gives 0, random logits give about 1).

## Reproduce the report

Four settings, five seeds each, on addition mod 113. Training needs torch; each run writes to `runs/<name>/`.

    # Transformer, 30% data (Table 3, column 1; Figures 1-3)
    for s in 0 1 2 3 4; do python src/train.py --group zp --p 113 --model transformer --train_frac 0.3 --steps 30000 --seed $s --name zp113_tf_s$s; done
    # Transformer, 40% data (Table 3, column 2)
    for s in 0 1 2 3 4; do python src/train.py --group zp --p 113 --model transformer --train_frac 0.4 --steps 30000 --seed $s --name zp113_tf40_s$s; done
    # MLP, 40% data (Table 3, column 3)
    for s in 0 1 2 3 4; do python src/train.py --group zp --p 113 --model mlp --train_frac 0.4 --steps 100000 --seed $s --name zp113_mlp_s$s; done
    # MLP, 30% data (Table 3, column 4)
    for s in 0 1 2 3 4; do python src/train.py --group zp --p 113 --model mlp --train_frac 0.3 --steps 30000 --seed $s --name zp113_mlp_f03_s$s; done

    # Defect and certificates for each run
    for r in runs/zp113_tf_s? runs/zp113_tf40_s? runs/zp113_mlp_s? runs/zp113_mlp_f03_s?; do python src/defect.py $r; python src/certificates.py $r; done

    # Per-setting medians with the report's definitions (onsets, after-grokking window), one setting at a time
    python src/summarize_seeds.py runs/zp113_tf_s?
    # All report figures (`--list` shows each step and the runs it needs)
    python src/make_figures.py

Table 3 itself was computed on Dec 15 from these runs with the definitions in `src/common.py`; there is not yet one
script that prints the whole table. `scripts/run_experiments.py --list` shows every other run in the project.
Runs are seeded, but GPU and CPU results differ slightly, so expect similar, not identical, step counts.

## Files by experiment

Each row: the runs (folders in `runs/`), the scripts, and where the result appears in the report (`report/main.tex`).
The exact command and run list behind every figure are in `notes/figure-sources.md`; the numbers behind each check are
in `notes/observations.md` and `notes/results-log.md`.

| Experiment | Runs | Scripts | In the report |
|---|---|---|---|
| Main comparison: transformer vs MLP on addition mod 113, matched data | `zp113_tf_s0-4` (30%; seed 3 as `zp113_tf_s3_40k`), `zp113_tf40_s1-4` (40%), `zp113_mlp_s0-4` (40%), `zp113_mlp_f03_s0-4` (30%) | `src/train.py`, `src/defect.py`, `src/certificates.py`, `src/summarize_seeds.py`, `src/transition_windows.py`, `src/timeline_figures.py`, `src/shared_pattern_figure.py`; checks `explore/verify_table2.py`, `explore/seed3_sensitivity.py`, `explore/markov_window.py` | Table 3, shared-pattern figure, Figures 5-6, Sections 5.1-5.2 |
| Shuffled-label control | `zp113_tf_s0_shuf` | `src/defect.py` | Section 5.2 |
| Addition mod 59 (confirmation runs) | `zp59_tf_s0-4`, `zp59_mlp_s0-4` | `src/defect.py`, `src/summarize_seeds.py` | Section 5.2 |
| Few-frequency output penalty and its controls | `zp113_tf_outfourier1_s0-4`, `zp113_tf_outrandom1_s0-4`, `zp113_tf_outfourier{0.01,10,1_long}_s0`, `zp113_tf_neufourier1_s0-1` | `src/train.py`, `src/necessity_figure.py`, `src/swap_split.py` (`notes/swap-split-outfourier.md`) | Figure 7, Section 5.3 |
| Output penalty after grokking | `zp113_tf_ungrok_s0-1`, `zp113_tf_ungrok_nu10_s0`, `zp113_tf_ungrok_rand_s0-1`, `zp113_tf_ungrok30k_s0-2`, `zp113_tf_ungrok30k_opt_s0` | `src/ungrok_figure.py` | Section 5.3, appendix |
| Symmetry reward and its controls | `zp113_tf_sym1_s0-2`, `zp113_tf_sym0.1_s0-1`, `zp113_tf_symrand1_s0-1`, `zp113_tf_symrelabel1_s0-1`, `zp113_tf_symflat1_s0-1`, `zp113_tf_symneg1_s0-1`, `zp113_tf_sym1_wd0_s0-4` | `src/timeline_figures.py` (`symmetry_penalty.png`) | Section 5.3, appendix |
| Normalized defect and the gamed plain defect | `zp113_tf_symnormneg1_s0-4`, `zp113_tf_symnormrelneg1_s0-4` | `src/robust_defect.py`, `src/swap_split.py` | Method, appendix |
| Where the rule lives (key vs non-key part) | the main-comparison runs | `src/ablate_leftover.py`, `src/race_figure.py` | Figure 8, Section 5.4 |
| The $a+2b$ prediction | `zp113_lin2_mlp30k_s0-9`, `zp113_lin2_tf_s0-4` | `explore/check45_lin2_mlp.py`, `explore/explainers/circle.html` | Section 5.4 |
| $S_5$ | `s5_mlp_s0-4`, `s5_tf_frac0.6_s0-2` | `explore/s5_mlp_summary.py`, `src/irreps.py`, `src/irrep_defect.py` | Section 5.5, Appendix C |
| Post hoc and exploratory checks | the main-comparison runs | `explore/check55_commutativity.py`, `explore/check54_cert_decline.py`, `src/q5_decisive_defect.py`, `src/early_signals.py`, `explore/margin_spread.py`, `explore/cleanup_timing.py`, `explore/mlp_stage_onset.py`, `explore/defect_construction_sweep.py` | Appendix (post hoc checks, additional figures) |

## Which files matter

- **Report**: `report/main.tex` (source of truth; `latexmk -pdf main.tex`), `report/refs.bib`. The web version of the report is
  built from it by `tools/build_report_page.py` (pandoc). Analysis checks behind its numbers: `explore/verify_table2.py`,
  `explore/seed3_sensitivity.py`, `explore/markov_window.py`, `explore/s5_mlp_summary.py`, `explore/check54_cert_decline.py`,
  `explore/check55_commutativity.py`; schematics: `src/schematic_figures.py`. The retired walkthrough doc is archived in
  `notes/archive/walkthrough-doc-archive-dec16.md`.

- **Core** (what the method needs): `src/defect.py` (`equivariance_defect`, `twirl_index`), `src/groups.py` (group
  tables), `src/certificates.py`, `src/common.py` (shared definitions: onsets, after-grokking window), `tests/test_defect.py`.
- **Training**: `src/train.py`, `src/model.py`, `src/data.py`.
- **Report-specific** (figures and one-off analyses for this report): everything else in `src/`, plus `scripts/`.
- **Exploratory** (no report figure depends on them): `explore/`. Old material: `*/archive/`.
- Everything below this point is the project's working notes, kept for the record.

## Layout
- `src/` - training (`train.py`, `model.py`, `data.py`, `groups.py`), measurement (`defect.py`, `certificates.py`,
  `robust_defect.py`, `q5_decisive_defect.py`, `decisive_measures.py`, `swap_split.py`, `layer_defect.py`,
  `ablate_leftover.py`, `progress_measures.py`, `early_signals.py`, `trajectory_analysis.py`, `representations.py`,
  `weights_figure.py`, `neuron_transitions.py`, `irreps.py` + `irrep_defect.py` (S5 matrix representations),
  `restrict_summary.py` (frequency-restriction tables, rules R1-R10)) and report figures (`necessity_figure.py`,
  `ungrok_figure.py`, `loss_variants_figure.py`, `timeline_figures.py`, `q3_figure.py`, `summarize_seeds.py`,
  `compare_runs.py`). `common.py` holds the shared definitions (checkpoint list, grokking step, onset = 10% of the way
  from the memorization level to the post-grokking level, `save_figure`).
- **`python src/make_figures.py`** regenerates every report figure; `--list` shows the steps.
- Every figure carries a "Source:" footer; `notes/figure-sources.md` lists the exact command and every run behind each
  (GIFs from `explore/` are registered there too, via `common.register_file`).
- `explore/` - EXPLORATORY scripts (softmax topography, per-position outputs, neuron scatter / paths GIFs, sparse
  probes, weight matrices over training). Outside the analysis rules written before each check; no report figure depends on them; kept outside `src/`
  so edits there do not trip the R9 version guard.
- `scripts/run_experiments.py` trains anything in its list that is not finished yet (`--list`; a word filters).
- `tests/` - `python tests/test_defect.py` (ideal network -> 0, random -> 1, training penalty == measured defect),
  `python -m pytest tests/test_irreps.py`, `python tests/test_restrict.py` (smoke-trains 120 steps per restriction mode).
- `runs_llm/pythia_results.csv` - the archived Pythia measurements (`src/archive/llm_defect.py`).
- `src/archive/`, `figures/archive/`, `notes/archive/`, `tests/archive/` hold exploratory and superseded material
  (nothing deleted): `llm_defect.py` (Pythia), `notation_transfer.py`, `digit_model.py`, `proposal_defect_report.py`,
  `defect_sweep.py`, `training_map.py`, and the one-off picture scripts.
- `runs/` (gitignored) - one folder per run: `config.json` (records `git_commit` / `git_dirty`), `split.npz`,
  `metrics.npz`, `trajectories.npz`, 190 checkpoints, `defect.npz`, `certificates.npz`, `robust_defect.npz`.
  Caveat: `--op_token` runs (`zp113_plus_s0`, `zp113_plusminus_s0`) have a 4-token input and store placeholder
  `idx_test` values in `split.npz` (the real pair indices are `pair_*`), so the standard analyses are skipped for them
  (empty `certificates.npz`); any script that reads `split.npz` must not be pointed at them.

## One run, start to finish
    pip install -r requirements.txt
    python tests/test_defect.py
    python src/train.py --group zp --p 113 --model transformer --seed 0 --steps 30000 --name zp113_tf_s0
    python src/train.py --group zp --p 113 --model transformer --seed 0 --steps 30000 --shuffle_labels --name zp113_tf_s0_shuf
    python src/defect.py runs/zp113_tf_s0

## Reproduce one figure from scratch (example: figures/race.png)
runs/ is not in git, so a fresh clone must train first (5 runs x 30k steps; CPU is fine, MPS/CUDA faster):
    for s in 0 1 2 3 4; do python src/train.py --group zp --p 113 --model transformer --seed $s --steps 30000 --name zp113_tf_s$s; done
    for s in 0 1 2 3 4; do python src/defect.py runs/zp113_tf_s$s; python src/ablate_leftover.py runs/zp113_tf_s$s; done
    python src/race_figure.py
Seeds fix the data split and initialization; numbers can still differ slightly across hardware (CPU vs MPS vs CUDA),
so expect the same picture and similar but not identical t50s. `python src/make_figures.py` rebuilds every figure in
dependency order once the runs exist.

## Report and blog (Dec 15)
`report/main.tex` is the submission (Kamath: at most 8 pages excluding references, emailed). Build:
`cd report && latexmk -pdf main.tex`. In the source, `% [RHEA]` marks your own words (proposal, Nov 13 email),
`% [FACT]` numbers filled from the repo, `% [CLAUDE]` definitions written from the code; `\todo{}` is still to write.
`report/refs.bib` holds only entries checked against the paper's own page (Dec 15). Table 3 numbers: medians over
checkpoints at or after t50 + 2k, onsets from src/common.py `onset` (notes/observations.md, Dec 15 entry).
`blog/` is the companion post in the SDL project's layout (ICLR Blog Track), with the interactive pages embedded.

## Interactive explainers (Dec 8; eight pages since Dec 9)
Self-contained pages in `explore/explainers/` (Dec 9 added cloud, paths, answers and neurons; answers and neurons
need `python explore/export_widgets.py` first) (open the .html files directly; no server, no torch): `twirl.html` (the
defect as 40 held-out pairs' score patterns collapsing onto one template, plus the certificate), `landscape.html` (the real
2-D loss landscape with the training path, train vs held-out), `circle.html` (numbers on a circle, the real embedding
forming it, a + 2b at double frequency), `race.html` (key-frequency part vs the rest of the neurons, 5 seeds x 2
architectures). Rebuild after re-exporting data: `python3 explore/explainers/build.py` (reads explore/viz_data and
runs/*/ablation.npz). Hindsight views are labeled on the pages.
Added Dec 9 (widget forms borrowed from the SDL project, our data only): `cloud.html` (embeddings in 3-D over training),
`paths.html` (each run through training loss, defect, held-out accuracy; 5 seeds x 2 architectures), and, after
`python explore/export_widgets.py` (torch), `answers.html` (every pair right/wrong and certified/not) and `neurons.html`
(two neurons' activation surfaces over all (a, b)).

## Relation to the Science of Deep Learning project (disclosure)
Rhea's other Fall 2026 course project (Science of Deep Learning, folder `project-grokking-scaling`) also trains
small transformers on `a + b mod 113`. The two share the task and the Nanda-style model, and this project borrowed
four PRACTICES from the other one on Nov 18 (pre-registered analysis rules, counts over seeds as verdicts, a git
version guard on every run, clean swap-held-out held-out pairs). They share no code, no runs and no results: this
project's question is whether a during-training measurement (the equivariance defect) confirms the group-rule
account and what happens when that structure is rewarded, penalized or built in; the other project's question is
[RHEA: one line on the SDL project's question]. Nothing in this report was produced for the other course.


## Working notes

The project's working notes (framing, planned results, timeline, status log, to-dos and defect variants), kept for the record, moved on Dec 18 to `notes/archive/readme-working-notes-dec18.md`.
