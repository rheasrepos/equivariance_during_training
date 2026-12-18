# Table 4 onsets with Table 2's rule (EXPLORATORY, Dec 18; explore/reviewer_checks_table2rule.py)

k steps minus t50; flags: early = t50 <= 3000 (undefined), floor = at the first checkpoint after 3000

| family | run | defect 10/50 | held-out loss 10/50 | -margin 10/50 | swap-disjoint defect 10/50 (vs subset t50) |
|---|---|---|---|---|---|
| transformer 30% | zp113_tf_s0 | -4.23 / -0.72 | -13.47 / -2.08 | -9.66 / -0.36 | -4.31 / -1.09 |
| transformer 30% | zp113_tf_s1 | -6.10 / -2.60 | -8.54 / -2.60 | -7.61 / -0.70 | -6.33 / -3.08 |
| transformer 30% | zp113_tf_s2 | -7.13 / -0.74 | -14.57 / -2.15 | -11.31 / -1.46 | -7.26 / -1.13 |
| transformer 30% | zp113_tf_s3_40k | -5.00 / -1.48 | -17.50 / -1.95 | -13.22 / -0.99 | -4.59 / -1.48 |
| transformer 30% | zp113_tf_s4 | -3.44 / -1.16 | -3.98 / -1.16 | -3.66 / -0.35 | -3.38 / -1.34 |
| MLP 40% | zp113_mlp_s0 | -0.08* / +1.63 | -0.08* / -0.08* | -0.08* / +0.63 | -0.08* / +1.63 |
| MLP 40% | zp113_mlp_s1 | early / early | early / early | early / early | early / early |
| MLP 40% | zp113_mlp_s2 | early / early | early / early | early / early | early / early |
| MLP 40% | zp113_mlp_s3 | +0.00* / +1.13 | +0.00* / +0.00* | +0.00* / +0.61 | +0.00* / +1.13 |
| MLP 40% | zp113_mlp_s4 | -0.16* / +0.85 | -0.16* / -0.16* | -0.16* / +0.45 | -0.16* / +0.85 |
| MLP 30% (control) | zp113_mlp_f03_s0 | -3.38 / +0.37 | -6.69 / -2.89 | -5.84 / -0.35 | -3.38 / +0.37 |
| MLP 30% (control) | zp113_mlp_f03_s1 | -2.43 / +0.16 | -5.39 / -2.32 | -4.58 / -0.31 | -2.43 / +0.16 |
| MLP 30% (control) | zp113_mlp_f03_s2 | -3.11 / +1.01 | -7.13 / -3.11 | -6.20 / -0.38 | -3.11 / +1.01 |
| MLP 30% (control) | zp113_mlp_f03_s3 | -2.35 / +0.63 | -5.31 / -2.35 | -4.63 / -0.15 | -2.35 / +0.63 |
| MLP 30% (control) | zp113_mlp_f03_s4 | -3.32 / +1.58 | -6.93 / -3.20 | -6.09 / -0.36 | -3.14 / +1.76 |
