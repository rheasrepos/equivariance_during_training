# Check 54 (post hoc): certified-share decline after grokking, margin vs deviation

Rule: notes/observations.md (54). Window = held-out accuracy >= 99%. g = max_{s!=0} delta(s) - delta(0) per held-out pair; certified iff g < M.

| seed | peak step | certified at peak | end step | certified at end | M peak -> end | median g peak -> end | dlogM | dlogG | category |
|---|---|---|---|---|---|---|---|---|---|
| zp113_tf_s0 | 22,841 | 0.75 | 30,000 | 0.37 | 12.78 -> 20.72 | 10.13 -> 22.95 | +0.48 | +0.82 | deviation-driven |
| zp113_tf_s1 | 16,171 | 0.34 | 30,000 | 0.01 | 19.48 -> 16.00 | 22.33 -> 32.80 | -0.20 | +0.38 | both |
| zp113_tf_s2 | 23,686 | 0.62 | 30,000 | 0.53 | 12.33 -> 22.12 | 10.49 -> 21.53 | +0.58 | +0.72 | deviation-driven |
| zp113_tf_s3_40k | 26,223 | 0.31 | 40,000 | 0.06 | 11.74 -> 16.83 | 14.89 -> 28.16 | +0.36 | +0.64 | deviation-driven |
| zp113_tf_s4 | 11,449 | 0.95 | 30,000 | 0.27 | 19.91 -> 17.95 | 11.90 -> 21.10 | -0.10 | +0.57 | deviation-driven |

Counts: {'both': 1, 'deviation-driven': 4}
