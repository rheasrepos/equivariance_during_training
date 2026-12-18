# Does the embedding carry a matrix representation? (src/irrep_defect.py, definitions in src/irreps.py)

Each cell: value at step 0 (random weights) -> when held-out accuracy passes 50% -> end of training. Defect 0 = the fitted matrices multiply like the group; residual 0 = the embedding moves linearly under the group. Basis-free = the embedding's own top-m principal coordinates (headline). Per-subspace numbers are biased low: compare each with its own step-0 value.

| run | held-out acc 50% | key subspaces (share of embedding power at end) | m | basis-free defect, left | basis-free residual, left | basis-free defect, right | top subspace: defect, left | top subspace: defect, right |
|---|---|---|---|---|---|---|---|---|
| s5_mlp_s0 | 17678 | standard (0.67), 5-dim (0.25), sign (0.07) | 21 | 0.80 -> 0.20 -> 0.06 | 0.81 -> 0.37 -> 0.00 | 0.79 -> 0.50 -> 0.71 | 0.34 -> 0.10 -> 0.09 | 0.34 -> 0.12 -> 0.17 |
| s5_mlp_s1 | 14710 | standard (0.59), standard x sign (0.35), sign (0.05) | 9 | 0.89 -> 0.09 -> 0.00 | 0.91 -> 0.18 -> 0.00 | 0.89 -> 0.49 -> 0.50 | 0.34 -> 0.08 -> 0.27 | 0.34 -> 0.10 -> 0.43 |
| s5_mlp_s2 | 18631 | standard (0.41), 5-dim x sign (0.37), standard x sign (0.17) | 14 | 0.86 -> 0.21 -> 0.00 | 0.87 -> 0.39 -> 0.00 | 0.86 -> 0.53 -> 0.57 | 0.35 -> 0.11 -> 0.17 | 0.35 -> 0.18 -> 0.23 |
| s5_tf_frac0.6_s0 | 63996 | standard (0.87), sign (0.12), 6-dim (0.00) | 16 | 0.84 -> 0.07 -> 0.23 | 0.85 -> 0.18 -> 0.12 | 0.84 -> 0.05 -> 0.23 | 0.34 -> 0.03 -> 0.23 | 0.34 -> 0.03 -> 0.23 |
| zp113_tf_s0 | 20112 | freq 5 (0.22), freq 18 (0.22), freq 27 (0.18) | 6 | 0.93 -> 0.18 -> 0.14 | 0.94 -> 0.54 -> 0.20 | 0.93 -> 0.18 -> 0.14 | 0.24 -> 0.00 -> 0.00 | 0.24 -> 0.00 -> 0.00 |
| zp113_mlp_s0 | 3125 | freq 20 (0.12), freq 5 (0.12), freq 39 (0.12) | 6 | 0.93 -> 0.23 -> 0.00 | 0.94 -> 0.52 -> 0.03 | 0.93 -> 0.23 -> 0.00 | 0.22 -> 0.05 -> 0.00 | 0.22 -> 0.05 -> 0.00 |

## Sensitivity to the variance cutoff that sets m (end of training; basis-free defect / residual)

| run | 95%: m, left, right | 99%: m, left, right | 99.9%: m, left, right |
|---|---|---|---|
| s5_mlp_s0 | m = 14: left 0.00 / 0.00, right 0.47 / 0.54 | m = 21: left 0.06 / 0.00, right 0.71 / 0.53 | m = 40: left 0.17 / 0.00, right 0.64 / 0.46 |
| s5_mlp_s1 | m = 9: left 0.00 / 0.00, right 0.50 / 0.71 | m = 9: left 0.00 / 0.00, right 0.50 / 0.71 | m = 33: left 0.11 / 0.00, right 0.88 / 0.69 |
| s5_mlp_s2 | m = 13: left 0.05 / 0.03, right 0.57 / 0.74 | m = 14: left 0.00 / 0.00, right 0.57 / 0.73 | m = 40: left 0.18 / 0.00, right 0.61 / 0.57 |
| s5_tf_frac0.6_s0 | m = 13: left 0.09 / 0.12, right 0.09 / 0.12 | m = 16: left 0.23 / 0.12, right 0.23 / 0.12 | m = 40: left 0.46 / 0.10, right 0.47 / 0.10 |
| zp113_tf_s0 | m = 6: left 0.14 / 0.20, right 0.14 / 0.20 | m = 6: left 0.14 / 0.20, right 0.14 / 0.20 | m = 6: left 0.14 / 0.20, right 0.14 / 0.20 |
| zp113_mlp_s0 | m = 6: left 0.00 / 0.03, right 0.00 / 0.03 | m = 6: left 0.00 / 0.03, right 0.00 / 0.03 | m = 6: left 0.00 / 0.03, right 0.00 / 0.03 |
