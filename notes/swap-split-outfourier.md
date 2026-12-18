# Test accuracy split by whether the swapped pair was trained (src/swap_split.py)

Last checkpoint. 'swap held out' = neither (a, b) nor (b, a) was trained: the only pairs commutativity lookup cannot answer. Each cell: number of pairs / accuracy / normalized defect / decisive defect.

| run | train frac | swap trained | swap held out | diagonal |
|---|---|---|---|---|
| zp113_tf_outfourier1_s0 | 0.3 | 2687 / 78.3% / 1.00 / 2.341 | 6174 / 0.1% / 1.00 / 1.906 | 78 / 0.0% / 1.00 / 2.050 |
| zp113_tf_outfourier1_s1 | 0.3 | 2665 / 70.8% / 1.00 / 3.251 | 6202 / 0.0% / 1.00 / 1.916 | 72 / 0.0% / 1.00 / 2.109 |
| zp113_tf_outfourier1_s2 | 0.3 | 2598 / 74.9% / 1.00 / 2.825 | 6256 / 0.0% / 1.00 / 1.916 | 85 / 0.0% / 1.00 / 2.060 |
| zp113_tf_outfourier1_s3 | 0.3 | 2614 / 94.2% / 1.00 / 0.760 | 6252 / 0.0% / 1.00 / 1.889 | 73 / 0.0% / 1.00 / 2.183 |
| zp113_tf_outfourier1_s4 | 0.3 | 2643 / 75.9% / 1.00 / 2.461 | 6220 / 0.0% / 1.00 / 1.906 | 76 / 0.0% / 1.00 / 2.107 |
