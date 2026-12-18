# Transition windows (check 51), step / t50; nan = never reached

| arch | measure | run | start 10% | half 50% | finish 90% |
|---|---|---|---|---|---|
| transformer | held-out accuracy | zp113_tf_s0 | 0.96 | 1.02 | 1.04 |
| transformer | held-out accuracy | zp113_tf_s1 | 0.91 | 1.04 | 1.08 |
| transformer | held-out accuracy | zp113_tf_s2 | 0.96 | 1.02 | 1.04 |
| transformer | held-out accuracy | zp113_tf_s3_40k | 0.96 | 1.00 | 1.02 |
| transformer | held-out accuracy | zp113_tf_s4 | 0.91 | 1.02 | 1.06 |
| transformer | equivariance defect | zp113_tf_s0 | 0.80 | 0.96 | 1.06 |
| transformer | equivariance defect | zp113_tf_s1 | 0.54 | 0.78 | 0.95 |
| transformer | equivariance defect | zp113_tf_s2 | 0.67 | 0.96 | 1.06 |
| transformer | equivariance defect | zp113_tf_s3_40k | 0.82 | 0.94 | 0.98 |
| transformer | equivariance defect | zp113_tf_s4 | 0.65 | 0.86 | 1.00 |
| transformer | certified share | zp113_tf_s0 | 1.02 | 1.04 | 1.08 |
| transformer | certified share | zp113_tf_s1 | 0.28 | 0.68 | 1.86 |
| transformer | certified share | zp113_tf_s2 | 1.04 | 1.06 | 1.06 |
| transformer | certified share | zp113_tf_s3_40k | 0.46 | 0.80 | 1.17 |
| transformer | certified share | zp113_tf_s4 | 1.02 | 1.04 | 1.04 |
| transformer | memorizing neurons | zp113_tf_s0 | 0.24 | 0.86 | 1.02 |
| transformer | memorizing neurons | zp113_tf_s1 | 0.45 | 0.95 | 1.08 |
| transformer | memorizing neurons | zp113_tf_s2 | 0.55 | 0.98 | 1.04 |
| transformer | memorizing neurons | zp113_tf_s3_40k | 0.28 | 0.94 | 1.02 |
| transformer | memorizing neurons | zp113_tf_s4 | 0.58 | 0.98 | 1.04 |
| transformer | frequencies in use | zp113_tf_s0 | 0.67 | 0.90 | 0.95 |
| transformer | frequencies in use | zp113_tf_s1 | 0.43 | 0.65 | 0.96 |
| transformer | frequencies in use | zp113_tf_s2 | 0.50 | 0.86 | 0.98 |
| transformer | frequencies in use | zp113_tf_s3_40k | 0.66 | 0.87 | 1.02 |
| transformer | frequencies in use | zp113_tf_s4 | 0.50 | 0.82 | 0.98 |
| MLP | held-out accuracy | zp113_mlp_s0 | 0.77 | 1.00 | 1.27 |
| MLP | held-out accuracy | zp113_mlp_s1 | 0.73 | 1.00 | 1.27 |
| MLP | held-out accuracy | zp113_mlp_s2 | 0.77 | 1.00 | 1.23 |
| MLP | held-out accuracy | zp113_mlp_s3 | 0.75 | 1.00 | 1.23 |
| MLP | held-out accuracy | zp113_mlp_s4 | 0.79 | 1.00 | 1.20 |
| MLP | equivariance defect | zp113_mlp_s0 | 0.83 | 1.52 | 2.78 |
| MLP | equivariance defect | zp113_mlp_s1 | 0.77 | 1.48 | 2.78 |
| MLP | equivariance defect | zp113_mlp_s2 | 0.83 | 1.41 | 2.64 |
| MLP | equivariance defect | zp113_mlp_s3 | 0.75 | 1.37 | 2.71 |
| MLP | equivariance defect | zp113_mlp_s4 | 0.79 | 1.27 | 2.78 |
| MLP | certified share | zp113_mlp_s0 | 0.90 | 1.14 | 1.44 |
| MLP | certified share | zp113_mlp_s1 | 0.88 | 1.17 | 1.44 |
| MLP | certified share | zp113_mlp_s2 | 0.85 | 1.11 | 1.37 |
| MLP | certified share | zp113_mlp_s3 | 0.85 | 1.14 | 1.41 |
| MLP | certified share | zp113_mlp_s4 | 0.95 | 1.17 | 1.41 |
| MLP | memorizing neurons | zp113_mlp_s0 | 1.03 | 2.86 | 7.36 |
| MLP | memorizing neurons | zp113_mlp_s1 | 1.11 | 3.35 | 7.55 |
| MLP | memorizing neurons | zp113_mlp_s2 | 1.20 | 3.09 | 7.36 |
| MLP | memorizing neurons | zp113_mlp_s3 | 1.20 | 3.26 | 7.75 |
| MLP | memorizing neurons | zp113_mlp_s4 | 1.11 | 3.26 | 7.75 |
| MLP | frequencies in use | zp113_mlp_s0 | 0.13 | 0.26 | 0.32 |
| MLP | frequencies in use | zp113_mlp_s1 | 0.16 | 0.21 | 0.26 |
| MLP | frequencies in use | zp113_mlp_s2 | 0.19 | 0.25 | 0.34 |
| MLP | frequencies in use | zp113_mlp_s3 | 0.10 | 0.23 | 0.30 |
| MLP | frequencies in use | zp113_mlp_s4 | 0.14 | 0.22 | 0.28 |
