# Check 55 (post hoc): commutativity violation vs defect

Rule: notes/observations.md (55).

| setting | run | t50 (k) | C 10% onset (k) | defect 10% onset (k) | C 50% onset (k) | defect 50% onset (k) |
|---|---|---|---|---|---|---|
| Transformer (30%) | zp113_tf_s0 | 20.1 | -1.75 | -4.23 | -0.36 | -0.72 |
| Transformer (30%) | zp113_tf_s1 | 13.2 | -2.98 | -6.10 | -0.24 | -2.60 |
| Transformer (30%) | zp113_tf_s2 | 20.9 | -1.46 | -7.13 | +0.00 | -0.74 |
| Transformer (30%) | zp113_tf_s3_40k | 25.2 | -0.50 | -5.00 | -0.50 | -1.48 |
| Transformer (30%) | zp113_tf_s4 | 9.7 | -1.31 | -3.44 | -0.17 | -1.16 |
| MLP (40%) | zp113_mlp_s0 | 3.1 | -0.08 | -0.08 | +0.00 | +1.63 |
| MLP (40%) | zp113_mlp_s1 | 2.9 | +nan | +nan | +nan | +nan |
| MLP (40%) | zp113_mlp_s2 | 3.0 | +nan | +nan | +nan | +nan |
| MLP (40%) | zp113_mlp_s3 | 3.0 | +0.00 | +0.00 | +0.00 | +1.13 |
| MLP (40%) | zp113_mlp_s4 | 3.2 | -0.16 | -0.16 | -0.08 | +0.85 |
| MLP (30%) | zp113_mlp_f03_s0 | 9.9 | -5.61 | -3.38 | -0.69 | +0.37 |
| MLP (30%) | zp113_mlp_f03_s1 | 8.7 | -4.50 | -2.43 | -0.61 | +0.16 |
| MLP (30%) | zp113_mlp_f03_s2 | 10.6 | -5.86 | -3.11 | -0.56 | +1.01 |
| MLP (30%) | zp113_mlp_f03_s3 | 8.4 | -4.49 | -2.35 | -0.59 | +0.63 |
| MLP (30%) | zp113_mlp_f03_s4 | 10.1 | -6.02 | -3.32 | -0.88 | +1.58 |

Transformer (30%): C's 10% onset before the defect's in 0/5, 50% onset in 0/5; median gap (defect minus C) at 10%: -3.13k
MLP (40%): C's 10% onset before the defect's in 0/3, 50% onset in 3/3; median gap (defect minus C) at 10%: +0.00k
MLP (30%): C's 10% onset before the defect's in 5/5, 50% onset in 5/5; median gap (defect minus C) at 10%: +2.23k
