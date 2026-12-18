# Reviewer checks (EXPLORATORY, post hoc, Dec 18; explore/reviewer_checks_np.py, saved files only)

Times are steps minus t50 (negative = before held-out accuracy passes 50%). Onsets use the report's rule (defect_lib30.onset). Checkpoints every 50 steps early, then spaced out.

## (a) Fixed thresholds (no hindsight): first step after memorization with defect < 0.9 / < 0.75

| family | run | t50 | < 0.9 | < 0.75 |
|---|---|---|---|---|
| transformer 30% | zp113_tf_s0 | 20112 | -3035 | -1067 |
| transformer 30% | zp113_tf_s1 | 13241 | -5135 | -3520 |
| transformer 30% | zp113_tf_s2 | 20857 | -5263 | -2492 |
| transformer 30% | zp113_tf_s3_40k | 25190 | -2863 | -1947 |
| transformer 30% | zp113_tf_s4 | 9721 | -2712 | -1615 |
| MLP 40% | zp113_mlp_s0 | 3125 | +83 | +730 |
| MLP 40% | zp113_mlp_s1 | 2888 | -75 | +583 |
| MLP 40% | zp113_mlp_s2 | 2965 | +79 | +693 |
| MLP 40% | zp113_mlp_s3 | 3044 | -156 | +427 |
| MLP 40% | zp113_mlp_s4 | 3208 | -164 | +263 |
| MLP 30% (control) | zp113_mlp_f03_s0 | 9899 | -1182 | -178 |
| MLP 30% (control) | zp113_mlp_f03_s1 | 8717 | -1042 | -311 |
| MLP 30% (control) | zp113_mlp_f03_s2 | 10646 | -925 | +195 |
| MLP 30% (control) | zp113_mlp_f03_s3 | 8406 | -869 | -152 |
| MLP 30% (control) | zp113_mlp_f03_s4 | 10081 | -1042 | +565 |

## (b) Same-run baselines: 10% / 50% onsets (report rule) of defect, mean held-out loss, mean held-out correct-answer margin

| family | run | defect | held-out loss | margin |
|---|---|---|---|---|
| transformer 30% | zp113_tf_s0 | -3941 / -718 | -3035 / -1747 | -2722 / +0 |
| transformer 30% | zp113_tf_s1 | -5973 / -2595 | -3867 / -929 | -3867 / -239 |
| transformer 30% | zp113_tf_s2 | -6874 / -745 | -3467 / -1463 | -3148 / +0 |
| transformer 30% | zp113_tf_s3_40k | -4588 / -1475 | -3307 / -993 | -2863 / -502 |
| transformer 30% | zp113_tf_s4 | -3437 / -1161 | -2320 / -682 | -2320 / -175 |
| MLP 40% | zp113_mlp_s0 | -456 / +1631 | -1275 / -658 | -904 / +833 |
| MLP 40% | zp113_mlp_s1 | -547 / +1394 | -1288 / -667 | -938 / +770 |
| MLP 40% | zp113_mlp_s2 | -365 / +1317 | -1165 / -562 | -858 / +693 |
| MLP 40% | zp113_mlp_s3 | -641 / +1127 | -1294 / -641 | -937 / +711 |
| MLP 40% | zp113_mlp_s4 | -539 / +855 | -1208 / -608 | -867 / +647 |
| MLP 30% (control) | zp113_mlp_f03_s0 | -2224 / +747 | -3499 / -1493 | -2498 / +942 |
| MLP 30% (control) | zp113_mlp_f03_s1 | -1708 / +488 | -2766 / -1316 | -2080 / +829 |
| MLP 30% (control) | zp113_mlp_f03_s2 | -1929 / +1444 | -3637 / -1607 | -2686 / +1013 |
| MLP 30% (control) | zp113_mlp_f03_s3 | -1648 / +968 | -2872 / -1397 | -2122 / +968 |
| MLP 30% (control) | zp113_mlp_f03_s4 | -2121 / +2009 | -3797 / -1827 | -2813 / +1162 |

## (c) Swap-disjoint held-out pairs (neither order trained): defect onsets vs that subset's own 50%-accuracy step

| family | run | pairs | subset t50 minus t50 | defect 10% / 50% (vs subset t50) |
|---|---|---|---|---|
| transformer 30% | zp113_tf_s0 | 6174 | +369 | -4013 / -1087 |
| transformer 30% | zp113_tf_s1 | 6202 | +490 | -6194 / -2890 |
| transformer 30% | zp113_tf_s2 | 6256 | +382 | -6739 / -758 |
| transformer 30% | zp113_tf_s3_40k | 6252 | +0 | not saved |
| transformer 30% | zp113_tf_s4 | 6220 | +178 | -3262 / -1182 |
| MLP 40% | zp113_mlp_s0 | 4508 | +0 | -385 / +1631 |
| MLP 40% | zp113_mlp_s1 | 4554 | +0 | -547 / +1394 |
| MLP 40% | zp113_mlp_s2 | 4556 | +0 | -365 / +1317 |
| MLP 40% | zp113_mlp_s3 | 4622 | +0 | -641 / +1127 |
| MLP 40% | zp113_mlp_s4 | 4550 | +0 | -539 / +855 |
| MLP 30% (control) | zp113_mlp_f03_s0 | 6174 | +0 | not saved |
| MLP 30% (control) | zp113_mlp_f03_s1 | 6202 | +0 | not saved |
| MLP 30% (control) | zp113_mlp_f03_s2 | 6256 | +0 | not saved |
| MLP 30% (control) | zp113_mlp_f03_s3 | 6252 | +0 | not saved |
| MLP 30% (control) | zp113_mlp_f03_s4 | 6220 | -182 | not saved |

## (d) Reward without weight decay (transformer, 5 seeds): does the shared pattern alone pick the right answer? (last checkpoint, defect.npz)

| run | held-out acc | defect | shared-pattern margin M | certified |
|---|---|---|---|---|
| zp113_tf_sym1_wd0_s0 | 0.282 | 0.120 | 16.7 | 0.040 |
| zp113_tf_sym1_wd0_s1 | 0.274 | 0.099 | 17.5 | 0.040 |
| zp113_tf_sym1_wd0_s2 | 0.246 | 0.134 | 18.6 | 0.031 |
| zp113_tf_sym1_wd0_s3 | 0.291 | 0.107 | 16.4 | 0.048 |
| zp113_tf_sym1_wd0_s4 | 0.290 | 0.092 | 18.1 | 0.036 |
