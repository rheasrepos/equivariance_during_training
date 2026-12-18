# Normalized defect and threshold sensitivity (src/robust_defect.py)

Normalized defect: each pair's wrong-answer margins with the pair's own offset and scale removed (see docstring).
Lead = steps by which the defect reaches the given fraction of its drop BEFORE held-out accuracy passes 50% (positive = defect first). n/a = held-out accuracy passes 50% by step 3000, before the memorization window (steps 500-3000) ends, so the onset is undefined; '>=X (floor)' = the onset is the first checkpoint after 3000, so the true lead is at least X (src/common.py onset_checked).

| run | held-out acc 50% | defect at end: original / normalized | lead, original defect: 5% / 10% / 20% / 50% | lead, normalized defect: 5% / 10% / 20% / 50% |
|---|---|---|---|---|
| zp113_tf_s0 | 20112 | 0.24 / 0.25 | +5.3k / +4.2k / +3.0k / +0.7k | +5.1k / +3.9k / +2.7k / +0.4k |
| zp113_tf_s1 | 13241 | 0.35 / 0.36 | +7.2k / +6.1k / +4.8k / +2.6k | +7.1k / +6.0k / +4.7k / +2.6k |
| zp113_tf_s2 | 20857 | 0.22 / 0.22 | +8.5k / +7.1k / +5.5k / +0.7k | +8.3k / +6.9k / +5.0k / +0.4k |
| zp113_tf_s3_40k | 25190 | 0.48 / 0.50 | +6.6k / +5.0k / +3.3k / +1.5k | +6.2k / +4.6k / +3.3k / +1.5k |
| zp113_tf_s4 | 9721 | 0.39 / 0.41 | +4.2k / +3.4k / +2.6k / +1.2k | +4.1k / +3.3k / +2.5k / +1.2k |
| zp113_tf_symneg1_s0 | 20481 | 1.00 / 0.75 | — / — / — / — | +4.3k / +3.1k / +1.1k / +0.0k |
| zp113_tf_symneg1_s1 | 22026 | 0.99 / 0.56 | — / — / — / — | +7.3k / +6.1k / +5.6k / +1.5k |
| zp113_tf_symflat1_s0 | 9039 | 1.00 / 0.14 | — / — / — / — | +2.2k / +1.2k / +0.6k / -0.2k |
| zp113_tf_symflat1_s1 | 8560 | 1.00 / 0.12 | — / — / — / — | +5.0k / +4.1k / +2.8k / +0.3k |
| zp113_tf_symrelabel1_s0 | never | 1.02 / 1.00 | — / — / — / — | — / — / — / — |
| zp113_tf_symrelabel1_s1 | never | 1.02 / 1.00 | — / — / — / — | — / — / — / — |
| zp113_tf_outrandom1_s0 | 16770 | 0.14 / 0.14 | +7.0k / +5.7k / +3.8k / +0.6k | +6.7k / +5.3k / +3.5k / +0.6k |
| zp113_tf_outrandom1_s1 | 15037 | 0.11 / 0.12 | +10.8k / +9.7k / +7.2k / +1.6k | +10.7k / +9.4k / +6.8k / +1.3k |
| zp113_tf_outfourier0.01_s0 | never | 1.06 / 1.00 | — / — / — / — | — / — / — / — |
| zp113_tf_outfourier10_s0 | never | 1.05 / 1.00 | — / — / — / — | — / — / — / — |
| zp113_tf_outfourier1_long_s0 | never | 1.06 / 1.00 | — / — / — / — | — / — / — / — |
| zp113_tf_neufourier1_s0 | never | 1.04 / 1.00 | — / — / — / — | — / — / — / — |
| zp113_tf_neufourier1_s1 | never | 1.05 / 1.00 | — / — / — / — | — / — / — / — |
| zp113_tf_d1024_s1 | 3710 | 0.07 / 0.07 | >=+0.7k (floor) / >=+0.7k (floor) / >=+0.7k (floor) / +0.3k | >=+0.7k (floor) / >=+0.7k (floor) / >=+0.7k (floor) / +0.3k |
| zp113_mlp_frac0.8_comm1_s0 | 150 | 0.01 / 0.02 | n/a / n/a / n/a / n/a | n/a / n/a / n/a / n/a |
| zp113_mlp_frac0.8_comm1_s1 | 150 | 0.02 / 0.03 | n/a / n/a / n/a / n/a | n/a / n/a / n/a / n/a |
| zp113_mlp_frac0.8_comm1_s2 | 150 | 0.02 / 0.02 | n/a / n/a / n/a / n/a | n/a / n/a / n/a / n/a |
| zp113_mlp_frac0.8_wd0_comm1_embkey_s0 | 100 | 0.31 / 0.30 | n/a / n/a / n/a / n/a | n/a / n/a / n/a / n/a |
| zp113_mlp_frac0.8_wd0_comm1_embrand_s0 | 50 | 0.04 / 0.02 | n/a / n/a / n/a / n/a | n/a / n/a / n/a / n/a |
| zp113_mlp_frac0.8_wd0_comm1_s0 | 150 | 0.55 / 0.78 | n/a / n/a / n/a / n/a | n/a / n/a / n/a / n/a |
| zp113_mlp_frac0.8_wd0_comm1_s1 | 150 | 0.55 / 0.76 | n/a / n/a / n/a / n/a | n/a / n/a / n/a / n/a |
| zp113_mlp_frac0.8_wd0_comm1_s2 | 150 | 0.56 / 0.80 | n/a / n/a / n/a / n/a | n/a / n/a / n/a / n/a |
| zp113_mlp_frac0.8_wd0_s0 | 1350 | 0.81 / 0.86 | n/a / n/a / n/a / n/a | n/a / n/a / n/a / n/a |
| zp113_mlp_frac0.8_wd0_s1 | 1250 | 0.81 / 0.86 | n/a / n/a / n/a / n/a | n/a / n/a / n/a / n/a |
| zp113_mlp_frac0.8_wd0_s2 | 1400 | 0.84 / 0.89 | n/a / n/a / n/a / n/a | n/a / n/a / n/a / n/a |
| zp113_mlp_frac0.8_wd0_sym1_s0 | 250 | 0.00 / 0.00 | n/a / n/a / n/a / n/a | n/a / n/a / n/a / n/a |
| zp113_mlp_frac0.8_wd0_sym1_s1 | 250 | 0.00 / 0.00 | n/a / n/a / n/a / n/a | n/a / n/a / n/a / n/a |
| zp113_mlp_frac0.8_wd0_sym1_s2 | 250 | 0.00 / 0.00 | n/a / n/a / n/a / n/a | n/a / n/a / n/a / n/a |
