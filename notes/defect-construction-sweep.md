# (35) Construction sweep for the defect's onset - EXPLORATORY (explore/defect_construction_sweep.py)

Descriptive grid (no bar). Each cell: leads out of 5 / median(onset - t50) in steps over seeds where both exist.
Variant = formula | template | scored pairs. 50% column = the (28a) definition for 'equivariance|train|test'.

## zp59_mlp

| variant | 10% | 25% | 50% | 75% |
|---|---|---|---|---|
| comp|-|test | 5/5 / -2143 | 4/5 / -601 | 0/5 / +1336 | 0/5 / +4469 |
| decisive-abs|all|swap-held-out | 0/5 / +2169 | 0/5 / +2747 | 0/5 / +4268 | 0/5 / +6777 |
| decisive-abs|all|test | 0/5 / +2169 | 0/5 / +2747 | 0/5 / +4024 | 0/5 / +6777 |
| decisive-abs|half-train|swap-held-out | 0/5 / +1986 | 0/5 / +2357 | 0/5 / +3592 | 0/5 / +6167 |
| decisive-abs|half-train|test | 0/5 / +1808 | 0/5 / +2357 | 0/5 / +3592 | 0/5 / +5874 |
| decisive-abs|train|swap-held-out | 0/5 / +1986 | 0/5 / +2357 | 0/5 / +3592 | 0/5 / +6167 |
| decisive-abs|train|test | 0/5 / +1808 | 0/5 / +2357 | 0/5 / +3592 | 0/5 / +5874 |
| equivariance|all|swap-held-out | 5/5 / -601 | 0/5 / +1336 | 0/5 / +4024 | 0/5 / +7094 |
| equivariance|all|test | 5/5 / -601 | 0/5 / +1336 | 0/5 / +4024 | 0/5 / +7094 |
| equivariance|half-train|swap-held-out | 3/5 / -127 | 0/5 / +1336 | 0/5 / +3786 | 0/5 / +6777 |
| equivariance|half-train|test | 3/5 / -127 | 0/5 / +1203 | 0/5 / +3786 | 0/5 / +6777 |
| equivariance|train|swap-held-out | 3/5 / -127 | 0/5 / +1336 | 0/5 / +3786 | 0/5 / +6777 |
| equivariance|train|test | 3/5 / -127 | 0/5 / +1203 | 0/5 / +3786 | 0/5 / +6777 |
| normalized|all|swap-held-out | 2/5 / +152 | 0/5 / +2759 | 0/5 / +5588 | 0/5 / +8450 |
| normalized|all|test | 2/5 / +144 | 0/5 / +2759 | 0/5 / +5588 | 0/5 / +8450 |
| normalized|half-train|swap-held-out | 2/5 / +152 | 0/5 / +2759 | 0/5 / +5588 | 0/5 / +8450 |
| normalized|half-train|test | 2/5 / +152 | 0/5 / +2759 | 0/5 / +5588 | 0/5 / +8450 |
| normalized|train|swap-held-out | 2/5 / +152 | 0/5 / +2759 | 0/5 / +5588 | 0/5 / +8450 |
| normalized|train|test | 2/5 / +152 | 0/5 / +2759 | 0/5 / +5588 | 0/5 / +8450 |
| unexplained|-|test | 4/5 / -487 | 0/5 / +3948 | 0/5 / +8450 | 0/5 / +11796 |

## zp113_mlp

| variant | 10% | 25% | 50% | 75% |
|---|---|---|---|---|
| comp|-|test | 5/5 / -1165 | 4/5 / -365 | 1/5 / +693 | 0/5 / +2459 |
| decisive-abs|all|swap-held-out | 0/5 / +85 | 0/5 / +427 | 0/5 / +1127 | 0/5 / +2102 |
| decisive-abs|all|test | 0/5 / +85 | 0/5 / +427 | 0/5 / +1098 | 0/5 / +2048 |
| decisive-abs|half-train|swap-held-out | 0/5 / +0 | 0/5 / +337 | 0/5 / +914 | 0/5 / +1712 |
| decisive-abs|half-train|test | 0/5 / +0 | 0/5 / +337 | 0/5 / +914 | 0/5 / +1712 |
| decisive-abs|train|swap-held-out | 0/5 / +85 | 0/5 / +337 | 0/5 / +914 | 0/5 / +1712 |
| decisive-abs|train|test | 0/5 / +0 | 0/5 / +337 | 0/5 / +914 | 0/5 / +1712 |
| equivariance|all|swap-held-out | 5/5 / -608 | 0/5 / +237 | 0/5 / +1431 | 0/5 / +2824 |
| equivariance|all|test | 5/5 / -608 | 0/5 / +237 | 0/5 / +1317 | 0/5 / +2824 |
| equivariance|half-train|swap-held-out | 5/5 / -539 | 0/5 / +237 | 0/5 / +1317 | 0/5 / +2672 |
| equivariance|half-train|test | 5/5 / -539 | 0/5 / +237 | 0/5 / +1317 | 0/5 / +2672 |
| equivariance|train|swap-held-out | 5/5 / -539 | 0/5 / +237 | 0/5 / +1317 | 0/5 / +2672 |
| equivariance|train|test | 5/5 / -539 | 0/5 / +237 | 0/5 / +1317 | 0/5 / +2672 |
| normalized|all|swap-held-out | 5/5 / -485 | 0/5 / +583 | 0/5 / +1668 | 0/5 / +3305 |
| normalized|all|test | 5/5 / -485 | 0/5 / +583 | 0/5 / +1668 | 0/5 / +3305 |
| normalized|half-train|swap-held-out | 5/5 / -485 | 0/5 / +583 | 0/5 / +1668 | 0/5 / +3305 |
| normalized|half-train|test | 5/5 / -485 | 0/5 / +583 | 0/5 / +1668 | 0/5 / +3305 |
| normalized|train|swap-held-out | 5/5 / -485 | 0/5 / +583 | 0/5 / +1668 | 0/5 / +3305 |
| normalized|train|test | 5/5 / -485 | 0/5 / +583 | 0/5 / +1668 | 0/5 / +3305 |
| unexplained|-|test | 5/5 / -365 | 0/5 / +1469 | 0/5 / +4224 | 0/5 / +8348 |

## s5_mlp

| variant | 10% | 25% | 50% | 75% |
|---|---|---|---|---|
| decisive-abs|all|test | 5/5 / -1086 | 2/5 / +0 | 0/5 / +1238 | 0/5 / +2577 |
| decisive-abs|half-train|test | 5/5 / -953 | 2/5 / +0 | 0/5 / +814 | 0/5 / +2119 |
| decisive-abs|train|test | 5/5 / -953 | 2/5 / +0 | 0/5 / +814 | 0/5 / +2119 |
| equivariance|all|test | 5/5 / -13801 | 5/5 / -3690 | 0/5 / +814 | 0/5 / +3047 |
| equivariance|half-train|test | 5/5 / -13151 | 5/5 / -2787 | 0/5 / +814 | 0/5 / +3047 |
| equivariance|train|test | 5/5 / -13151 | 5/5 / -2787 | 0/5 / +814 | 0/5 / +3047 |
| normalized|all|test | 5/5 / -14001 | 5/5 / -4254 | 0/5 / +1238 | 0/5 / +3047 |
| normalized|half-train|test | 5/5 / -14001 | 5/5 / -4254 | 0/5 / +1238 | 0/5 / +3047 |
| normalized|train|test | 5/5 / -14001 | 5/5 / -4254 | 0/5 / +1238 | 0/5 / +3047 |

## zp113_tf

| variant | 10% | 25% | 50% | 75% |
|---|---|---|---|---|
| comp|-|test | 5/5 / -11706 | 5/5 / -5704 | 5/5 / -1463 | 0/5 / +0 |
| decisive-abs|all|swap-held-out | 5/5 / -5566 | 5/5 / -3394 | 5/5 / -2078 | 5/5 / -512 |
| decisive-abs|all|test | 5/5 / -6232 | 5/5 / -4287 | 5/5 / -2078 | 5/5 / -718 |
| decisive-abs|half-train|swap-held-out | 5/5 / -3845 | 5/5 / -2722 | 5/5 / -1812 | 5/5 / -512 |
| decisive-abs|half-train|test | 5/5 / -3845 | 5/5 / -2722 | 5/5 / -1812 | 5/5 / -512 |
| decisive-abs|train|swap-held-out | 5/5 / -3845 | 5/5 / -2722 | 5/5 / -1812 | 5/5 / -512 |
| decisive-abs|train|test | 5/5 / -3845 | 5/5 / -2722 | 5/5 / -1812 | 5/5 / -512 |
| equivariance|all|swap-held-out | 5/5 / -3941 | 5/5 / -2184 | 5/5 / -512 | 2/5 / +0 |
| equivariance|all|test | 5/5 / -4287 | 5/5 / -2403 | 5/5 / -1015 | 2/5 / +0 |
| equivariance|half-train|swap-held-out | 5/5 / -3644 | 5/5 / -2078 | 5/5 / -718 | 2/5 / +0 |
| equivariance|half-train|test | 5/5 / -4287 | 5/5 / -2403 | 5/5 / -1015 | 2/5 / +0 |
| equivariance|train|swap-held-out | 5/5 / -3644 | 5/5 / -2184 | 5/5 / -718 | 2/5 / +0 |
| equivariance|train|test | 5/5 / -4287 | 5/5 / -2403 | 5/5 / -1015 | 2/5 / +0 |
| normalized|all|swap-held-out | 5/5 / -3644 | 5/5 / -2078 | 5/5 / -512 | 2/5 / +0 |
| normalized|all|test | 5/5 / -4287 | 5/5 / -2403 | 5/5 / -512 | 2/5 / +0 |
| normalized|half-train|swap-held-out | 5/5 / -3644 | 5/5 / -2078 | 5/5 / -512 | 2/5 / +0 |
| normalized|half-train|test | 5/5 / -3941 | 5/5 / -2184 | 5/5 / -512 | 2/5 / +0 |
| normalized|train|swap-held-out | 5/5 / -3644 | 5/5 / -2078 | 5/5 / -512 | 2/5 / +0 |
| normalized|train|test | 5/5 / -3941 | 5/5 / -2184 | 5/5 / -512 | 2/5 / +0 |
| unexplained|-|test | 5/5 / -10213 | 5/5 / -2078 | 1/5 / +360 | 0/5 / +1169 |

## zp59_tf

| variant | 10% | 25% | 50% | 75% |
|---|---|---|---|---|
| comp|-|test | 4/5 / -25842 | 4/5 / -13880 | 4/5 / -3722 | 0/5 / +674 |
| decisive-abs|all|swap-held-out | 4/5 / -20498 | 4/5 / -16106 | 4/5 / -7324 | 4/5 / -2242 |
| decisive-abs|all|test | 4/5 / -21737 | 4/5 / -17614 | 4/5 / -8384 | 4/5 / -2444 |
| decisive-abs|half-train|swap-held-out | 4/5 / -20407 | 4/5 / -16448 | 4/5 / -8080 | 4/5 / -2893 |
| decisive-abs|half-train|test | 4/5 / -21228 | 4/5 / -16557 | 4/5 / -8384 | 4/5 / -3090 |
| decisive-abs|train|swap-held-out | 4/5 / -20407 | 4/5 / -16448 | 4/5 / -8080 | 4/5 / -2893 |
| decisive-abs|train|test | 4/5 / -21228 | 4/5 / -16557 | 4/5 / -8384 | 4/5 / -3090 |
| equivariance|all|swap-held-out | 4/5 / -18169 | 4/5 / -11574 | 4/5 / -6122 | 3/5 / -681 |
| equivariance|all|test | 4/5 / -19712 | 4/5 / -13381 | 4/5 / -7526 | 3/5 / -1347 |
| equivariance|half-train|swap-held-out | 4/5 / -18881 | 4/5 / -12835 | 4/5 / -6122 | 3/5 / -1140 |
| equivariance|half-train|test | 4/5 / -20424 | 4/5 / -13865 | 4/5 / -7236 | 3/5 / -1347 |
| equivariance|train|swap-held-out | 4/5 / -18968 | 4/5 / -12835 | 4/5 / -6122 | 3/5 / -1140 |
| equivariance|train|test | 4/5 / -20252 | 4/5 / -13969 | 4/5 / -7383 | 3/5 / -1347 |
| normalized|all|swap-held-out | 4/5 / -17688 | 4/5 / -11688 | 4/5 / -3863 | 3/5 / -1140 |
| normalized|all|test | 4/5 / -19523 | 4/5 / -13076 | 4/5 / -6716 | 3/5 / -1347 |
| normalized|half-train|swap-held-out | 4/5 / -17294 | 4/5 / -10663 | 4/5 / -3675 | 3/5 / -681 |
| normalized|half-train|test | 4/5 / -18983 | 4/5 / -12016 | 4/5 / -5000 | 3/5 / -1347 |
| normalized|train|swap-held-out | 4/5 / -17294 | 4/5 / -10663 | 4/5 / -3675 | 3/5 / -681 |
| normalized|train|test | 4/5 / -18983 | 4/5 / -12016 | 4/5 / -5000 | 3/5 / -1347 |
| unexplained|-|test | 4/5 / -26226 | 4/5 / -12414 | 4/5 / -1515 | 0/5 / +1282 |

