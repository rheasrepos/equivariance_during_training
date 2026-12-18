# Reviewer checks (EXPLORATORY, post hoc, Dec 18; explore/reviewer_checks.py)

All times are step minus t50 (negative = before held-out accuracy passes 50%). Onsets use the report's rule (explore/defect_lib30.onset).

## (a) Fixed threshold, no hindsight: first step after memorization where the defect < 0.9 / < 0.75

| family | run | t50 | defect < 0.9 | defect < 0.75 |
|---|---|---|---|---|
| transformer 30% | zp113_tf_s0 | 20112 | -3.04k | -1.07k |
| transformer 30% | zp113_tf_s1 | 13241 | -5.13k | -3.52k |
| transformer 30% | zp113_tf_s2 | 20857 | -5.26k | -2.49k |
| transformer 30% | zp113_tf_s3_40k | 25190 | -2.86k | -1.95k |
| transformer 30% | zp113_tf_s4 | 9721 | -2.71k | -1.61k |
| MLP 40% | zp113_mlp_s0 | 3125 | +0.08k | +0.73k |
| MLP 40% | zp113_mlp_s1 | 2888 | -0.07k | +0.58k |
| MLP 40% | zp113_mlp_s2 | 2965 | +0.08k | +0.69k |
| MLP 40% | zp113_mlp_s3 | 3044 | -0.16k | +0.43k |
| MLP 40% | zp113_mlp_s4 | 3208 | -0.16k | +0.26k |
| MLP 30% (control) | zp113_mlp_f03_s0 | 9899 | -1.18k | -0.18k |
| MLP 30% (control) | zp113_mlp_f03_s1 | 8717 | -1.04k | -0.31k |
| MLP 30% (control) | zp113_mlp_f03_s2 | 10646 | -0.93k | +0.20k |
| MLP 30% (control) | zp113_mlp_f03_s3 | 8406 | -0.87k | -0.15k |
| MLP 30% (control) | zp113_mlp_f03_s4 | 10081 | -1.04k | +0.56k |

## (b) Same-run baselines: 10% / 50% onsets of the defect, held-out loss and the (negated) correct-answer margin

| family | run | defect 10% / 50% | held-out loss 10% / 50% | -margin 10% / 50% |
|---|---|---|---|---|
| transformer 30% | zp113_tf_s0 | -3.94k / -0.72k | -3.04k / -1.75k | -2.72k / +0.00k |
| transformer 30% | zp113_tf_s1 | -5.97k / -2.60k | -3.87k / -0.93k | -3.87k / -0.24k |
| transformer 30% | zp113_tf_s2 | -6.87k / -0.74k | -3.47k / -1.46k | -3.15k / +0.00k |
| transformer 30% | zp113_tf_s3_40k | -4.59k / -1.48k | -3.31k / -0.99k | -2.86k / -0.50k |
| transformer 30% | zp113_tf_s4 | -3.44k / -1.16k | -2.32k / -0.68k | -2.32k / -0.17k |
| MLP 40% | zp113_mlp_s0 | -0.46k / +1.63k | -1.27k / -0.66k | -0.90k / +0.83k |
| MLP 40% | zp113_mlp_s1 | -0.55k / +1.39k | -1.29k / -0.67k | -0.94k / +0.77k |
| MLP 40% | zp113_mlp_s2 | -0.36k / +1.32k | -1.17k / -0.56k | -0.86k / +0.69k |
| MLP 40% | zp113_mlp_s3 | -0.64k / +1.13k | -1.29k / -0.64k | -0.94k / +0.71k |
| MLP 40% | zp113_mlp_s4 | -0.54k / +0.85k | -1.21k / -0.61k | -0.87k / +0.65k |
| MLP 30% (control) | zp113_mlp_f03_s0 | -2.22k / +0.75k | -3.50k / -1.49k | -2.50k / +0.94k |
| MLP 30% (control) | zp113_mlp_f03_s1 | -1.71k / +0.49k | -2.77k / -1.32k | -2.08k / +0.83k |
| MLP 30% (control) | zp113_mlp_f03_s2 | -1.93k / +1.44k | -3.64k / -1.61k | -2.69k / +1.01k |
| MLP 30% (control) | zp113_mlp_f03_s3 | -1.65k / +0.97k | -2.87k / -1.40k | -2.12k / +0.97k |
| MLP 30% (control) | zp113_mlp_f03_s4 | -2.12k / +2.01k | -3.80k / -1.83k | -2.81k / +1.16k |

## (c) Swap-disjoint pairs: defect on pairs whose swap is also held out, vs that subset's own 50% accuracy step

| family | run | swap-disjoint pairs | t50 (swap-disjoint) | defect 10% / 50% |
|---|---|---|---|---|
| transformer 30% | zp113_tf_s0 | 6174 | 20481 | -4.01k / -1.09k |
| transformer 30% | zp113_tf_s1 | 6202 | 13731 | -6.19k / -2.89k |
| transformer 30% | zp113_tf_s2 | 6256 | 21239 | -6.74k / -0.76k |
| transformer 30% | zp113_tf_s3_40k | 6252 | 25190 | -4.17k / -1.48k |
| transformer 30% | zp113_tf_s4 | 6220 | 9899 | -3.26k / -1.18k |
| MLP 40% | zp113_mlp_s0 | 4508 | 3125 | -0.39k / +1.63k |
| MLP 40% | zp113_mlp_s1 | 4554 | 2888 | -0.55k / +1.39k |
| MLP 40% | zp113_mlp_s2 | 4556 | 2965 | -0.36k / +1.32k |
| MLP 40% | zp113_mlp_s3 | 4622 | 3044 | -0.64k / +1.13k |
| MLP 40% | zp113_mlp_s4 | 4550 | 3208 | -0.54k / +0.85k |
| MLP 30% (control) | zp113_mlp_f03_s0 | 6174 | 9899 | -2.22k / +0.75k |
| MLP 30% (control) | zp113_mlp_f03_s1 | 6202 | 8717 | -1.71k / +0.49k |
| MLP 30% (control) | zp113_mlp_f03_s2 | 6256 | 10646 | -1.93k / +1.44k |
| MLP 30% (control) | zp113_mlp_f03_s3 | 6252 | 8406 | -1.65k / +0.97k |
| MLP 30% (control) | zp113_mlp_f03_s4 | 6220 | 9899 | -1.94k / +2.19k |

## Normalized (scale-free) defect timing (Dec 18, construction_sweep.npz 'normalized|train|test', defect_lib30.onset, 50%)

Note (Dec 18 code review): this section was added by hand, not by reviewer_checks.py, which rewrites this file; rerunning that script deletes it. The normalized defect equals the wrong-answers-only defect (notes/review2-checks.md) with each pair rescaled, since centering the margins cancels the correct answer's score; the 50% onsets below match that table exactly.

| run | onset - t50 (k) |
|---|---|
| zp113_tf_s0 | -0.36 |
| zp113_tf_s1 | -2.60 |
| zp113_tf_s2 | -0.38 |
| zp113_tf_s3_40k | not saved |
| zp113_tf_s4 | -1.16 |
| zp113_mlp_s0 | +2.30 |
| zp113_mlp_s1 | +2.00 |
| zp113_mlp_s2 | +1.67 |
| zp113_mlp_s3 | +1.59 |
| zp113_mlp_s4 | +1.19 |
| zp113_mlp_f03_s* | not saved |
