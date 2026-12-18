# Q5: defect restricted to the deciding scores (src/q5_decisive_defect.py)

Decisive margin = correct score minus runner-up score. Decisive defect = spread of that margin across held-out pairs, relative to its size (0 = same margin everywhere). All windows are after grokking (held-out acc >= 99%).

| run | ordinary defect: lowest -> end | decisive defect: lowest -> end | runner-up matches template: min / end | worst margin / mean: min / end | held-out acc end |
|---|---|---|---|---|---|
| zp113_tf_s0 | 0.16 -> 0.24 | 0.029 -> 0.033 | 0.12 / 0.13 | -0.58 / 0.24 | 1.000 |
| zp113_tf_s1 | 0.14 -> 0.35 | 0.023 -> 0.040 | 0.14 / 0.20 | -0.62 / 0.12 | 1.000 |
| zp113_tf_s2 | 0.22 -> 0.22 | 0.051 -> 0.052 | 0.13 / 0.14 | -0.55 / 0.03 | 1.000 |
| zp113_tf_s3_40k | 0.21 -> 0.48 | 0.039 -> 0.081 | 0.07 / 0.08 | -0.60 / -0.60 | 0.997 |
| zp113_tf_s4 | 0.11 -> 0.39 | 0.017 -> 0.041 | 0.09 / 0.12 | -0.33 / 0.07 | 1.000 |
