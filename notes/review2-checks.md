# Second-review checks (EXPLORATORY, post hoc, Dec 18; explore/review2_checks.py)

Onsets are steps minus t50 (report appendix rule, defect_lib30.onset). 'post' = median after grokking (held-out accuracy >= 99%).

| family | run | D_within post | D_mismatch post | wrong-slot defect post | wrong-slot 50% onset | full defect 50% onset | median lambda* post | share lambda*>2 post |
|---|---|---|---|---|---|---|---|---|
| transformer 30% | zp113_tf_s0 | 0.224 | 0.0002 | 0.238 | -0.72k | -0.72k | 2.66 | 0.88 |
| transformer 30% | zp113_tf_s1 | 0.238 | 0.0002 | 0.249 | -2.60k | -2.60k | 2.44 | 0.79 |
| transformer 30% | zp113_tf_s2 | 0.294 | 0.0002 | 0.310 | -0.38k | -0.74k | 2.47 | 0.74 |
| transformer 30% | zp113_tf_s3_40k | 0.406 | 0.0002 | 0.422 | -1.48k | -1.48k | 1.87 | 0.40 |
| transformer 30% | zp113_tf_s4 | 0.266 | 0.0001 | 0.282 | -1.16k | -1.16k | 2.65 | 0.91 |
| MLP 40% | zp113_mlp_s0 | 0.029 | 0.0005 | 0.035 | +2.30k | +1.63k | 6.74 | 1.00 |
| MLP 40% | zp113_mlp_s1 | 0.014 | 0.0002 | 0.015 | +2.00k | +1.39k | 8.65 | 1.00 |
| MLP 40% | zp113_mlp_s2 | 0.030 | 0.0005 | 0.036 | +1.67k | +1.32k | 6.62 | 1.00 |
| MLP 40% | zp113_mlp_s3 | 0.031 | 0.0005 | 0.037 | +1.59k | +1.13k | 6.44 | 1.00 |
| MLP 40% | zp113_mlp_s4 | 0.019 | 0.0004 | 0.022 | +1.19k | +0.85k | 7.31 | 1.00 |
| MLP 30% (control) | zp113_mlp_f03_s0 | 0.098 | 0.0018 | 0.114 | +0.94k | +0.75k | 3.46 | 0.98 |
| MLP 30% (control) | zp113_mlp_f03_s1 | 0.066 | 0.0014 | 0.077 | +0.66k | +0.49k | 4.00 | 1.00 |
| MLP 30% (control) | zp113_mlp_f03_s2 | 0.058 | 0.0017 | 0.068 | +1.89k | +1.44k | 4.24 | 1.00 |
| MLP 30% (control) | zp113_mlp_f03_s3 | 0.063 | 0.0016 | 0.074 | +1.31k | +0.97k | 4.24 | 1.00 |
| MLP 30% (control) | zp113_mlp_f03_s4 | 0.051 | 0.0013 | 0.060 | +2.92k | +2.01k | 4.37 | 1.00 |
