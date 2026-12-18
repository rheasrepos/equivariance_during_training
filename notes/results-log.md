# Results log

> **Nov 13 note:** runs/zp113_tf_s0 was retrained on Nov 4; the current run groks at 20.1k (test acc > 50%), not
> ~17k. Numbers for seed 0 in the Oct 28–30 entries below are from the earlier run. Current numbers: notes/seeds-summary.md,
> notes/compare-runs.md (regenerated Nov 13 with the shared onset definition in src/common.py).

## Run zp113_tf_s0 (Oct 28, 2026) — first real run
p=113, 1-layer transformer (Nanda config), train_frac 0.3, AdamW lr 1e-3 wd 1.0, full batch, 30k steps, seed 0. CPU, 84 min.
Grokking: test acc flat ≈ 27% until ~14k, rises 15k → 17.5k (93.8% at 17,077; 99.9% at 18,034).

Findings
> **[Dec 2 audit] Findings 1-13 use an EARLIER version of runs/zp113_tf_s0 (retrained Nov 4; it now groks at
> 20.1k, not ~17k), so their step numbers and some values (e.g. finding 1: 0.79 at 13.9k; the current run reads 1.02
> there) no longer match the files. Their qualitative points were re-checked on the 5-seed runs in findings 24-30;
> cite those numbers, not these. Current zp113_tf_s0: floor median 0.22 (0.16-0.27), certified median 0.62 after
> 99% held-out accuracy; 30.1% of test pairs have their swap in training (finding 3 unchanged).**

1. **Equivariance defect is a leading indicator.** On centered logits it sits at ≈ 1.05 through memorization,
   starts falling at ~11k (0.99), 13.9k → 0.79, 15.9k → 0.60, 17k → 0.36, 18k → 0.20. Test accuracy does not move
   until ~14k. So the function starts becoming equivariant ~3k steps before accuracy responds — consistent with
   Nanda et al.'s "circuit formation" phase, measured without reference to ground-truth Fourier structure.
   Composition defect and unexplained-Fourier-power move in step with it; Wu-style CV of the correct logit drops
   later and more sharply (looks like a *lagging* measure).
2. **Post-grokking floor ≈ 0.22–0.25, not 0.** At 100% test accuracy, 20–25% of the (centered) logit energy on
   test pairs is non-equivariant. The network is exact in its decisions but not in its function. Open: is this
   non-key-frequency noise, the '=' readout, or something structural? (Try: longer training, higher wd, restrict
   to key freqs before computing the defect.)
3. **The 27% memorization-phase plateau is commutativity.** 30.1% of test pairs have their swap (b,a) in the
   training set; at step 5,951 the net is 88.5% correct on those and 0.1% on the rest. The symmetric
   architecture (attention from '=' to {a,b}) generalizes memorized facts across argument order. The certified
   bound tracks this (≈25%) — it certifies swap-symmetry, which is a genuine (partial) equivariance.
   Consequence: the right "chance" baseline for test accuracy in this setup is ~0.3 × train acc, not 1/p.
4. **Certificate tightness after grokking ≈ 50%.** See bound.md.

Measurement bugs found by this run (all fixed; keep for the report's "methods" section)
- Un-centered logits: a large per-pair constant offset made the relative-energy defect read 0.02 during memorization.
- Two-sided sup-norm certificate: certified 0% even at 100% accuracy; one-sided version certifies 40–60%.

### Head-to-head with Nanda et al. progress measures (Oct 30) — figures/zp113_tf_s0_compare.png
5. **On Z_p the equivariance defect ≈ 1 − (key-frequency logit fraction), almost exactly** (curves overlap from
   step 0 to 30k). Decomposition at 14k / 18k / 30k: logit energy that is key-frequency but NOT equivariant ≈ 0.002–0.003;
   energy that is equivariant but NOT at a key frequency ≈ 0.000–0.009. So the two measures agree because both
   cross terms are ~0 in this network — an empirical fact, not an identity. They would differ for a network that is
   equivariant through non-key frequencies, or that puts key-frequency energy into cos(w(a+b+c))-type terms.
   **Consequence:** on Z_p our headline metric is not new information; it is a basis-free re-derivation of Nanda's
   measure (useful as validation: it needs no frequency choice and no ground-truth Fourier basis).
6. ~~Restricted loss leads the defect by ~2k steps~~ — **corrected Oct 30** with a defined onset criterion
   (step where a measure has moved 10% / 50% of the way from its memorization plateau to its final value;
   restricted loss on log scale). See the two-seed table below: at onset the defect and restricted loss are tied
   (within ~1k steps); at 50% the defect is ~1.2k steps *earlier*. The first read was eyeballing a noisy curve.
7. Answers open question from finding 2: the post-grokking floor (≈0.22) is energy outside the key frequencies,
   and that energy is essentially all non-equivariant.

## Seed 1 + shuffled-label control (Oct 30) — figures/zp113_seeds_control.png
Same config as seed 0 (seed controls init, split, and the data order).

| | seed 0 | seed 1 |
|---|---|---|
| key frequencies | 18, 5, 27, 48, 54 | 11, 35, 55, 6, 22 |
| test acc > 50% / > 95% | 16.5k / 17.4k | 12.8k / 13.5k |
| defect_eq 10% onset / 50% | 11.7k / 15.3k | 6.2k / 10.5k |
| 1 − key fraction 10% / 50% | 11.2k / 15.3k | 6.2k / 10.5k |
| restricted loss 10% / 50% | 10.8k / 16.5k | 6.3k / 11.7k |
| max abs(defect − (1 − keyfrac)) | 0.012 | 0.081 |
| final defect_eq (median last 20 ckpts) | 0.26 | 0.35 |
| final certified test acc | 0.43 | 0.09 |

8. **Lead over test accuracy replicates.** The defect's onset precedes test acc > 50% by ~5k (s0) and ~6.6k (s1);
   its 50% point precedes it by ~1.2k and ~2.3k.
9. **Defect ≈ Nanda's key fraction replicates** (max gap 0.08, at 24–25k in seed 1, i.e. post-grokking only).
10. **Control behaves.** Shuffled labels: defect = 1.000 at every checkpoint, certified ≤ 0.006, test acc ≈ 1/p
    (no commutativity plateau, since a pair and its swap get different shuffled labels). No false positives.
11. **Seed 1 un-equivariates after grokking.** Defect bottoms at 0.14 (~15k), then climbs to ~0.4 at 20k and drifts
    back to 0.25 by 30k, while test acc stays 100%. Certified accuracy collapses from 0.44 to ~0.05–0.19.
    The network keeps the right answers but drifts away from the clean equivariant function — exactly the gap
    between "correct" and "implements the rule" the project is about. Brief training instability at ~28.9k
    (train acc 0.992). Worth checking: does this track weight norm / a slingshot?
12. **Bound tightness is seed-dependent** (0.43 vs 0.09 certified at 100% accuracy). Needs ≥5 seeds before any claim.
13. Excluded loss is not usable as an onset marker here: it oscillates by orders of magnitude during memorization.

## Item 2 — is the leftover used? (Nov 1) — src/ablate_leftover.py, figures/zp113_tf_s{0,1}_ablation.png
Causal ablation inside the network: take the MLP neurons at '=' as functions of (a,b), 2-D Fourier transform,
split into the key part (freqs (0,0), (±k,0), (0,±k), (±k,±k) for key k — Nanda et al.'s circuit) and the rest,
re-run mlp_out → unembed with only one part.

| | seed 0 | seed 1 |
|---|---|---|
| neuron energy in key part, memorizing (~4k) → after grokking | 0.46 → 0.97 | 0.44 → 0.96 |
| memorizing (~4k): train acc key-only / rest-only | 0.18 / 0.98 | 0.22 / 0.94 |
| test acc key-only vs full, mid-transition | 0.66 vs 0.39 (15.9k) | 0.64 vs 0.38 (12.1k) |
| after grokking: test acc key-only / rest-only | 1.00 / 0.03 | 1.00 / 0.03 |
| test loss at 30k: full vs key-only | 9.9e-4 vs 2.9e-4 | 2.1e-5 vs 5.1e-7 |

14. **Inside the network, the leftover is not used for generalization.** After grokking, deleting the non-key
    neuron content keeps 100% test accuracy and *lowers* test loss; the non-key content alone gets ~3% (≈ chance
    plus a little). The rotation/Fourier explanation is causally faithful at the neuron level.
15. **Before grokking, the leftover IS the memorization.** At ~4k the non-key neuron content alone reproduces 94–98%
    of the training answers and most of the 27% commutative test accuracy; the key part alone gets ~20% train.
16. **The generalizing circuit is ready before the network shows it.** Mid-transition, the key-only network already
    scores 64–66% on test pairs while the full network scores 38–39%: the memorization component is actively
    hurting test accuracy until it's cleaned up. This is Nanda et al.'s "circuit formation → cleanup" story,
    now shown by a direct causal ablation at each checkpoint.
17. **So where does the ~0.25 logit-level defect floor come from?** Not the neurons' leftover, and not the
    attention/embedding path (its share of logit energy after grokking is ~0). Even with neurons restricted to pure
    functions of a+b at key frequencies, the logit defect is still ~0.23 and accuracy 100%. So the floor is created
    downstream, in how mlp_out + unembed read the key neurons out over the output classes. Part of it (~5–8% of
    logit energy) is key-frequency input patterns read out at the wrong output frequency; the rest is not yet
    pinned down. PRELIMINARY — needs one more decomposition. If it holds, it is exactly the proposal's
    "readout error" term, located.
18. **Consequence for the measurement and the bound.** The function-level defect over-states unfaithfulness: a
    25% floor sits on top of a mechanism that is causally complete for the answers. A tighter certificate should
    use the key-only network as the "ideal" instead of the plain average — next thing to try for Result 2.

## Item 1 — where does the rule appear? (Nov 1) — src/layer_defect.py, figures/zp113_tf_s{0,1}_layers.png
At each stage at the '=' position: sum-defect = share of the activation's variation (test pairs) NOT explained
by a+b (per-sum average fit on train pairs). 0 = the stage "only knows the sum"; ≈1 = it doesn't.
Sanity: a pure function of a+b → 0.000; random features → 1.03.

| stage (sum-defect at 30k) | seed 0 | seed 1 |
|---|---|---|
| attention output / resid_mid | 1.01 | 0.97 |
| MLP pre-activations | 1.03 | 1.00 |
| MLP neurons (after ReLU) | 0.89 | 0.85 |
| MLP output (after W_out) | 0.17 | 0.05 |
| final residual | 0.20 | 0.08 |
| logits | 0.03 | 0.02 |
| logits, equivariance defect | 0.25 | 0.25 |

19. **The sum a+b is formed in the MLP's output projection, not before.** Attention and the MLP input never depend
    only on the sum (≈1.0 all of training). The neurons barely do (0.85–0.89): each neuron holds products like
    cos(wa)cos(wb) = ½cos(w(a+b)) + ½cos(w(a−b)), and the a−b half isn't sum-only. The MLP output weights cancel
    the a−b halves, and the sum-defect drops to 0.05–0.17 there. This matches Nanda et al.'s description of the
    algorithm; here it is measured stage by stage over training.
20. **Stages fall in order, downstream first.** The logits' sum-defect falls first and furthest, then MLP output,
    then the neurons only slightly; attention never. (Seed 0: logits 0.92 at 13k while MLP out is 0.99.) The
    unembedding can read out the sum from a partial signal before the MLP output is clean.
21. **The equivariance floor is entirely in the readout shape over classes — now confirmed.** After grokking the
    logits depend on a+b alone (sum-defect 0.02–0.03), yet the equivariance defect is ~0.25. Forcing the logits to
    be exactly sum-only (replace each pair's logits by its sum's average) leaves 88–98% of the floor. So given the
    sum t, the network's score pattern over the 113 answers is not just a shifted copy of one template: its shape
    varies with t. That is the readout term, located. It does not affect answers (finding 14).
22. **Seed 1's post-grokking drift (finding 11) is readout-only.** Its equivariance defect goes 0.14 → 0.40 → 0.25,
    while its logits' sum-defect stays at 0.02–0.04 throughout. The network never stops computing the sum; what
    drifts is the shape of its readout.
23. Refines finding 17: "~5–8% read out at the wrong output frequency" was part of this same readout-shape effect.

Implications for the project (to discuss)
- Result 1 should be reframed from "a new, better progress measure" to "a basis-free equivariance measure that
  recovers Nanda's on Z_p and is defined where Fourier analysis isn't (S5, nonabelian groups)".
- That makes **S5 the decisive experiment**: there the defect needs only the multiplication table, while Nanda's
  measures need irrep extraction. If they agree there too, it's validation; if they disagree, that's the finding.
- The certificate/bound (Result 2) and the composition defect are unaffected and remain distinct contributions.

Next
- Seeds 2–4, and the MLP. (Seed 1 + control done.)
- S5 run: defect_eq now works for any group from its table (src/defect.py main_general; tested on S4).
- Nanda's restricted/excluded loss on the same checkpoints for the head-to-head.
- Per-example trajectories (trajectories.npz) — do the "swap-in-train" test examples get fit first?

## Five seeds on Rhea's Mac (Nov 4) — notes/seeds-summary.md, figures/seeds_summary.png
All runs below were trained and analyzed on Rhea's Mac (supersedes the cloud-run numbers above for the report).
Regenerate: python src/summarize_seeds.py runs/zp113_tf_s{0,1,2,3,4} --control runs/zp113_tf_s0_shuf

24. **Grokking time varies ~3×**: test acc > 50% at 9.7k–28.4k. Seed 3 grokked at 28.4k, so it has only 2
    post-grokking checkpoints — fine for the transition, not for floor/certificate numbers.
25. **Lead replicates in 5/5 seeds**: defect starts falling 3.5k–10.7k steps before test acc passes 50%
    (mean 6.4k ± 2.8k).
    **[Correction, Nov 17]** Superseded by the Nov 13 onset fix (README status log): the end level is now the
    post-grokking level, which moved seed 3's lead from 10.7k to 4.3k. Current values (notes/seeds-summary.md):
    3.4k–7.1k (s0 4.2k, s1 6.1k, s2 7.1k, s3 4.3k, s4 3.4k), mean 5.0k ± 1.5k. Still 5/5 seeds.
26. **Defect ≈ Nanda key-frequency share in 5/5** (max gap 0.011–0.078).
27. **Defect vs restricted loss: no consistent winner.** At the 10% point restricted loss is earlier in 3/5
    (by up to 8.7k in seed 3), later in 1, tied in 1; at the 50% point the defect is earlier in 4/5 by 0.6–1.8k.
    Report as "comparable", not "earlier".
28. **Ablation replicates in 5/5 and is the strongest result.** Memorizing: leftover alone gives 98–100% train acc,
    rotation part alone 20–36%. Mid-transition (last checkpoint before t50 with full test acc ≥ 0.3): rotation-only
    0.80–0.92 test acc vs full 0.44–0.50. End: rotation-only 100% test acc and lower test loss than full in every seed;
    leftover alone 2–5%.
29. **Floor**: post-grokking equivariance defect 0.25 ± 0.03 (medians). **Certificate** is unstable: 0.14–0.62.
30. **Where a+b forms (end of training)**: attention ≈1.0, neurons 0.88 ± 0.04, MLP out 0.18 ± 0.14, logits 0.05 ± 0.03;
    equivariance 0.28 ± 0.08 → floor is in the readout in every seed. MLP-out is higher in seeds 2–3 (0.31, 0.35),
    the two latest groks — likely still cleaning up.
31. Control (Mac): defect exactly 1.000 throughout, certified ≤ 0.006, test acc 0.009.
32. **An earlier signal already in the data (Nov 4): rotation-only TRAIN accuracy.** Step where it has risen 10% of
    the way to its final value vs the defect's 10% point vs test acc 50%:
    s0 10.3k / 15.9k / 20.1k · s1 4.1k / 7.0k / 13.2k · s2 8.9k / 13.7k / 20.9k · s3 6.3k / 17.7k / 28.4k · s4 3.2k / 6.2k / 9.7k.
    So the rotation circuit starts fitting the training pairs 3–11k steps before the defect moves and 6–22k before
    test accuracy. Rotation-only TEST acc and the neurons' rotation share move about when the defect does.
    Caveat: s4's onset (3.2k) sits right after the 500–3000 baseline window; check with a different window.

## First S5 run (Nov 8) — runs/s5_mlp_s0 (MLP, train_frac 0.4, 100k steps, Rhea's Mac)
33. **Grokked.** Train acc 100% by 500 steps; test acc < 1% until ~10k (no commutative plateau: S5 is nonabelian),
    > 50% at 17.7k, > 99% at 21.2k, 100% through 100k.
34. **Defect starts early but falls slowly.** 10% point at 4.9k (12.8k before test acc 50%), but its 50% point is
    19.6k, i.e. AFTER test acc passes 50%. Path: 1.02 (2k) → 0.95 (5k) → 0.90 (10k) → 0.82 (14k) → 0.66 (17.7k)
    → 0.35 (21.8k) → 0.07 (30k) → 0.011 (50k+). Wu-style CV of the correct logit: 10% point 5.7k.
    The 10% point is sensitive to the 500–3000 baseline window here (defect is 1.15 at 500, 1.02 at 2k).
35. **Near-exact equivariance after grokking: floor 0.011** (vs 0.25 ± 0.03 for the Z_113 transformer).
36. **Certificate certifies 100% of test pairs after grokking** (median over 60 post-grokking checkpoints),
    vs 0.14–0.62 on Z_113.
    CONFOUNDS for 35–36: different group AND different architecture (MLP vs transformer) AND longer training
    (100k vs 30k) AND train_frac (0.4 vs 0.3). Need: S5 seeds 1–4; Z_113 with the MLP (and/or S5 with the
    transformer) to separate group from architecture; Z_113 run to 100k to separate training length.
37. Framing note for Result 2: our certificate evaluates the network on every test pair, so as a *proof of accuracy*
    it is no cheaper than measuring accuracy directly (unlike Wu et al.'s compact proofs from the weights). Its value
    is as a faithfulness measure: how much of the accuracy is explained by equivariance alone.

## Early signals, 5 seeds (Nov 8) — notes/early-signals.md, figures/early_signals.png
38. **Memorization ranks the right answer worse than chance, in 5/5 seeds.** For test pairs memory can't answer,
    the median rank of the correct answer during steps 1k–4k is 74–80 out of 113 (random guessing ≈ 57).
39. **Right-answer rank starts improving before the defect in 5/5**: 4.1–8.1k vs defect 6.2–17.7k
    (2.1k–11.4k earlier). Normalized margin moves about with the defect (5.7–13.2k).
40. **Clock choice is early**: 4 of the 5 final key frequencies are the embedding's top 5 for good by 1.1–6.8k
    (1.1–2.8k in s0, s2, s4; ~6.7k in s1, s3). The exact top-5 match is late/noisy (near-ties) — not used.
41. **Attention+MLP+unembedding weight size peaks at 1.4–2.4k** (right after train acc hits 100%) and is falling
    by 4.3–6.5k in every seed. Caveat: the 10%-onset baseline window (500–3000) contains the peak, so read the
    peak step, not the onset.
42. Order, every seed: clocks chosen and weights start shrinking (~1–7k) → right answers climb the ranking (~4–8k)
    → rotation-only TRAIN acc rises (3–10k, finding 32) → defect falls (6–18k) → test accuracy jumps (10–28k).

## S5 seeds 1–2 + the architecture control (Nov 8) — all MLP, train_frac 0.4, 100k steps, Rhea's Mac
| run | test acc 50% / 99% | defect 10% / 50% | post-grokking floor | certified (post) |
|---|---|---|---|---|
| s5_mlp_s0 | 17.7k / 21.2k | 4.9k / 19.6k | 0.012 | 1.00 |
| s5_mlp_s1 | 14.7k / 16.8k | 7.6k / 15.5k | 0.009 | 1.00 |
| s5_mlp_s2 | 18.6k / 23.0k | 3.0k / 20.7k | 0.019 | 1.00 |
| zp113_mlp_s0 | 3.1k / 4.6k | (3.0k) / 4.8k | 0.030 | 1.00 |
43. **S5 replicates on 3 seeds**: floor 0.009–0.019 and 100% certified after grokking. Defect 10% point is early
    (3–7.6k) but its 50% point lands 0.8–2.1k AFTER test acc 50% in all three: a long slow slope, not a lead.
44. **The control says it's the architecture, not the group.** Z_113 with the same MLP and settings also goes
    near-exact: floor 0.03, 100% certified (already by ~10k, so not run length either). The transformer's ~0.25 floor
    and weak certificate (findings 21, 29) are a transformer/readout effect.
    Remaining confound: train_frac (0.4 MLP vs 0.3 transformer). To separate: transformer on Z_113 at train_frac 0.4
    (or MLP at 0.3).
45. Z_113 MLP groks very fast (50% at 3.1k), inside the 500–3000 baseline window, so its onset numbers are not
    meaningful; use its floor/certificate only.

## Transformer at 40% training data (Nov 8) — runs/zp113_tf40_s0
46. Grokked at 6.1k (test acc 50%). Post-grokking floor 0.246, certified (equivariant) 0.38 — same as the 30%
    transformers (0.25 ± 0.03). So training fraction is NOT why the MLP is near-exact: it's the architecture.

## Batch: architecture x group, weight decay, certificates (Nov 9) — notes/compare-runs.md, figures/compare_runs.png
47. **Certificates are sound in every run** (certified ≤ actual at every checkpoint, both explanations, 19 runs).
48. **MLP: 100% certified by both explanations, on both groups** (Z113: 3 seeds, S5: 7 runs incl. weight-decay sweep).
49. **Transformer on Z113: "depends only on a+b" certifies 0.57–0.98 (mean 0.81), full equivariance 0.14–0.62
    (mean 0.42).** The gap = the readout's shape varying with the sum (findings 21, 22). Lowest product-only values are
    seed 3 (only 2 post-grokking checkpoints) and seed 2.
50. **The transformer floor is structural, not unfinished training**: trained 100k steps it stays at 0.25
    (certified 0.43 / 0.92); at 40% training data also 0.25 (0.38 / 0.98).
51. **Transformer on S5 did not grok in 100k steps** (test acc ≤ 1.6%, train 100%). Its defect still fell partway,
    1.07 → 0.78, with no generalization: partial equivariance can exist without accuracy. (compare_runs lists defect
    onsets 7.8k / 9.7k for this run — misleading, it never grokked.) Needs different settings (more steps, more data,
    or Chughtai-style hyperparameters) before the 2x2 is complete.
52. **Weight decay (S5 MLP): grokking time 43.4k / 17.0k / 14.0k at wd 0.3 / 1.0 / 3.0; fitted slope −0.50**, not the
    −1 the weight-decay-clock theory predicts. 0.3 → 1.0 is close to proportional (2.6×), 1.0 → 3.0 saturates (1.2×).
    wd 3.0 seed 0 has a higher floor (0.09). Only 2–3 seeds per setting.
53. **In the MLP, Nanda's 5-key-frequency picture undercounts, but equivariance doesn't.** zp113_mlp_s0 at 100k:
    neurons only 74% key-frequency; the non-key part ALONE gives 98% test accuracy, key part alone 100%; defect.py's
    "unexplained" Fourier power 0.32 while the equivariance defect is 0.02. The MLP spreads the rule over more than
    the top 5 frequencies, so a fixed-key-frequency measure calls ~30% "unexplained" that is in fact rule-following.
    First concrete case where the basis-free defect says something Nanda-style measures get wrong. Check other MLP seeds
    (run ablate_leftover.py on zp113_mlp_s1/s2) and with more key frequencies (defect.py K).
54. **Finding 53 replicates on all 3 MLP seeds (Z113).** End of training (100k): neurons 74% / 90% / 80% in the top-5
    key frequencies; the NON-key part alone gets 98% / 61% / 65% test accuracy (chance ≈ 1%); key part alone 100%.
    Fixed-5-frequency "unexplained" power 0.43 / 0.19 / 0.32, while the equivariance defect is 0.03 / 0.01 / 0.02.
55. **MLP and transformer use their "leftover" in opposite ways.** Transformer: mid-transition the key-only network
    BEATS the full one on test (0.80–0.92 vs 0.44–0.50); the leftover is memorization holding it back, and alone it
    gets 2–5% at the end. MLP: mid-transition the FULL network beats key-only (e.g. s0 at ~4k: 0.91 vs 0.30) and the
    non-key part alone reaches 0.95–0.99 test acc at ~6k; the leftover is more of the rule, spread over extra
    frequencies, then partly pruned (its solo accuracy falls to 0.61–0.98 by 100k).

## Model size (Nov 10) — transformer on Z113, 30% data, 30k steps; only width/depth change
| size | runs | test acc 50% (mean) | floor | cert equivariant | cert product-only |
|---|---|---|---|---|---|
| width 128, 1 layer (original) | 5 | 18.5k | 0.25 | 0.42 | 0.81 |
| width 256, 1 layer | 2 | 9.1k | 0.17 | 0.74 | 0.96 |
| width 512, 1 layer | 1 | 4.6k | 0.19 | 0.29 | 0.97 |
| width 1024, 1 layer | 1 | 3.5k | 0.05 | 0.99 | 1.00 |
| width 128, 2 layers | 2 | 9.0k | 0.09 | 0.70 | 0.92 |
56. **The transformer floor shrinks with size: 0.25 → 0.17–0.19 → 0.05 from width 128 to 1024, and 0.09 with 2 layers.**
    This revises findings 44 and 50: the floor does not shrink with more training time or data, but it does with
    capacity. At width 1024 the transformer is nearly as exactly equivariant as the MLP (0.05 vs 0.01–0.03) and the
    equivariant certificate covers 99%. So the readout floor is a small-model effect, not a fixed transformer property.
57. Bigger models also grok sooner (18.5k → 3.5k steps). Width 512 is an outlier on the certificate (0.29) despite a
    0.19 floor; one seed. Width 512 and 1024 are single runs; width 1024 grokked at 3.5k, so its timing/onset numbers
    are unreliable (inside the 500–3000 baseline window). Need seeds for 512 and 1024 before quoting a trend line.

## Pythia, final checkpoints (Nov 10) — src/llm_defect.py, runs_llm/pythia_results.csv (2-shot prompts)
| size | weekdays acc | months acc | mod13 acc | add10 acc | add10 "only the total" defect | add10 certified |
|---|---|---|---|---|---|---|
| 70m | 0.14 | 0.08 | 0.08 | 0.09 | 0.64 | 0.04 |
| 160m | 0.08 | 0.08 | 0.09 | 0.08 | 0.71 | 0.00 |
| 410m | 0.12 | 0.08 | 0.08 | 0.21 | 0.24 | 0.01 |
| 1b | 0.18 | 0.09 | 0.07 | 0.33 | 0.57 | 0.13 |
| 1.4b | 0.18 | 0.10 | 0.08 | 0.87 | 0.37 | 0.55 |
58. **Weekdays, months and mod13: no rule at any size up to 1.4b.** Accuracy ≈ chance (1/7, 1/12, 1/13) and the
    equivariance defect sits at the "same scores for every prompt" value (N/(N−1))² = 1.042 / 1.014 / 1.012.
    The models ignore the question. (Engels et al. found weekday/month arithmetic in 7–8B models, not small ones.)
59. **Plain addition (add10) appears with size: accuracy 0.09 → 0.21 (410m) → 0.33 (1b) → 0.87 (1.4b).**
    At 1.4b the "depends only on a+b" certificate covers 55% of prompts, but the defect is still 0.37: much of the
    prompt-to-prompt variation in scores is not explained by the sum even when the answer is usually right.
    Defect is not monotone in size (410m: 0.24 at 21% accuracy) — one prompt format, one checkpoint per size.
60. Next: add10 across training checkpoints for 1.4b (and 1b, 410m) — does the defect move before accuracy, as in the
    toy transformer? And pythia-2.8b final checkpoint on all tasks.

## Pythia add10 across training (Nov 10–11) — figures/pythia_add10.png
"only the total" defect / accuracy at steps 1k, 4k, 16k, 33k, 66k, 100k, 143k:
  1.4b: defect 0.80, 0.91, 0.37, 0.45, 0.38, 0.42, 0.37 | acc 0.09, 0.03, 0.14, 0.44, 0.55, 0.74, 0.87 | cert 0, 0, .03, .14, .16, .47, .55
  410m: defect 0.85, 0.58, 0.37, 0.31, 0.24, 0.23, 0.24 | acc 0.09, 0.07, 0.17, 0.18, 0.23, 0.09, 0.21
  1b:   defect 1.08, 0.49, 0.39, 0.81, 0.92, 0.62, 0.57 | acc 0.09, 0.09, 0.06, 0.04, 0.13, 0.19, 0.33
61. **Pythia-1.4b: structure first, accuracy later — the same order as the toy transformer.** Between steps 4k and 16k
    the defect drops 0.91 → 0.37 while accuracy is still 0.14; accuracy then climbs to 0.87 over 16k–143k while the
    defect stays ~0.4. The certificate follows accuracy (0.03 → 0.55).
62. **Pythia-410m: the structure arrives without the accuracy.** Defect falls steadily 0.85 → 0.24, accuracy stays
    0.07–0.23. Like the toy S5 transformer (finding 51): partial rule structure without generalization.
63. **Pythia-1b does not fit the pattern**: defect goes down then back up (0.39 at 16k, 0.92 at 66k) with accuracy near
    chance until the end. Unexplained; could be prompt sensitivity.
64. Caveats: one 2-shot prompt format, 100 prompts, 7 checkpoints, one model per size, sum-only measure only (plain
    addition is not a group). Next checks: a second prompt format; denser checkpoints between 4k and 33k for 1.4b.

## Pythia-1.4b add10: denser checkpoints + prompt formats (Nov 11) — figures/pythia_add10.png
equation, 2-shot — defect / acc:
  1k .80/.09 · 4k .91/.03 · 6k .40/.16 · 8k .31/.28 · 10k .52/.12 · 12k .49/.19 · 14k .67/.06 · 16k .37/.14 · 20k .52/.19 ·
  25k .48/.31 · 33k .45/.44 · 66k .38/.55 · 100k .42/.74 · 143k .37/.87
words ("4 plus 7 is"), 2-shot — defect / acc:  1k .98/.09 · 4k .47/.10 · 6k .66/.12 · 16k .61/.09 · 33k .70/.08 · 66k .71/.14 · 100k .57/.14 · 143k .48/.24
words, 0-shot — defect / acc:  .70–.95 / .01–.10 throughout; full-vocab accuracy 0.00 at every checkpoint
65. **Correction to finding 61:** the defect drops early (0.91 at 4k → 0.40 at 6k) but is NOISY afterwards
    (0.31–0.67 between 8k and 25k, mean ~0.47), and only settles around 0.37–0.45 later. "Structure first, accuracy
    later" holds in the coarse sense — the defect has fallen by roughly half by 6k while accuracy is ~15%, and accuracy
    then needs until 143k to reach 87% — but there is no clean, single drop. Quote the band, not one checkpoint.
66. **Format matters a lot.** Final accuracy: equation 0.87, words + 2 examples 0.24, words with no examples ≈ chance.
    In words 2-shot the defect also falls before accuracy rises (0.98 → 0.47 by 4k; accuracy only 0.24 at 143k).
67. **With no examples, "4 plus 7 is" is not treated as arithmetic**: the model's top next token is never the digit
    answer (full-vocab accuracy 0.00 at all 8 checkpoints). Pythia-1.4b's addition is tied to math-like contexts,
    not plain next-word prediction. (Its top guesses weren't recorded; worth checking what it predicts instead.)

## New toy experiments (Nov 11) — src/digit_model.py, src/notation_transfer.py (scripts added; full runs pending on the Mac)
68. PRELIMINARY (one 1,000-step run on the cloud CPU, a + b mod 100, digits, tens first, seed 0): the digit-by-digit
    model generalizes with NO grokking delay — test acc 0.72 at step 150, 0.94 at step 300, moving together with train
    acc — but its equivariance defect stays ~0.46 and the certificate covers only ~6%. If this holds, the digit model
    solves the task by a different route (digit-wise, with carries) that is not the shift symmetry of Z_100, so the
    Z_100 defect reads "not following the rule" for a model that generalizes. Needs: the full run, the whole-number
    baseline on the same split, ones_first, more seeds.

## Digit-by-digit vs whole-number tokens, a + b mod 100 (Nov 11, Rhea's Mac, seed 0, same split)
| run | train > 99% | test > 50% | test > 99% | defect at end | certified at end |
|---|---|---|---|---|---|
| whole numbers (30k steps) | 300 | 19.0k | 19.8k | 0.29 | 0.02 |
| digits, tens first (10k) | 350 | 150 | 2.9k | 0.31 | 0.32 |
| digits, ones first (10k) | 200 | 150 | 500 | 0.39 | 0.65 |
69. **Digit tokens remove the grokking delay** (confirms finding 68 on a full run). Whole-number tokens: memorize by
    step 300, generalize at ~19k (27% plateau in between, as on Z_113). Digit tokens: test accuracy passes 50% at step
    150, before training accuracy reaches 99%. Writing the ones digit first is faster still (99% test by 500 vs 2.9k).
70. **All three end with a similar equivariance defect (0.29–0.39) at 100% test accuracy**, so on this task the Z_100
    defect does not separate the digit model from the whole-number transformer. The earlier guess (68) that the digit
    model is "less symmetric" is not supported: its defect falls from ~0.45–0.5 to ~0.3–0.4 after it is already right.
71. The whole-number run's certificate is poor and unstable here (0.23 at 20k, 0.02 at 30k; defect 0.20 → 0.29):
    same post-grokking drift as Z_113 seed 1 (finding 11). One seed each — repeat before quoting.

## The proposal's own defect, reported as proposed (Nov 11) — src/proposal_defect_report.py
(avg ||R(g)R(h) − R(g+h)||², R(g) from the embedding's key-frequency planes; range 0–8; from the saved defect.npz files)
72. Transformer, Z113, 5 seeds: 2.5–2.9 while memorizing → 0.07–0.61 after grokking; starts falling 2.7k–6.1k steps
    before test accuracy passes 50% (mean 4.3k). Shuffled-label control: 2.83 → 3.85 (random angles ≈ 4), i.e. it
    moves the WRONG way when there is no rule. MLP (2 seeds checked): → 0.00–0.01.
    So the proposal's Result 1 holds for the measure as proposed, with the known limit that it only looks at the
    embedding. Seed 1 ends higher (0.61) than the others (≤ 0.11 for s0, s2, s4).
73. Sweep script added (src/defect_sweep.py): reads R(g) from embedding vs unembedding, K = 1/3/5/10 frequencies,
    equal vs power weighting. Only tested on one cloud run so far (there the unembedding with K=3 led by 8.7k steps vs
    4.8–7.4k for most embedding variants) — NOT a finding until run on the 5 Mac seeds.

## Training map (Nov 11) — src/training_map.py; tested on seeds 0–2 from the saved result files
74. Order of events, halfway points relative to test accuracy = 50% (mean of seeds 0–2; rerun on all 5 for the report):
    excluded loss −5.8k · rotation-only TRAIN acc −3.4k · leftover-only train acc −2.4k · spread of correct-answer
    score −1.9k · equivariance defect −1.4k (= key-frequency share of logits −1.4k) · rotation-only test acc −1.1k ·
    composition defect −1.0k · proposal's defect −0.7k · restricted loss 0.0k · test accuracy +0.4k · test loss +1.1k.
    Measures of what the neurons/logits compute move before measures of the embedding's shape, which move before accuracy.

## Sweep + training map on all 5 Mac seeds (Nov 11) — notes/defect-sweep.md, notes/training-map-order.md
75. **The proposal's defect leads by about twice as long when the rotations are read from the OUTPUT layer
    (unembedding) instead of the input embedding.** Mean lead before test acc 50%: unembedding 7.8k–8.9k steps
    (every K with power weighting, and K ≤ 5 with equal weighting) vs embedding 4.1k–5.7k. Holds in each of the 5 seeds
    for the K=3 and K=5 variants (unembedding 5.3k–13.2k; embedding 2.7k–8.3k). The embedding version ends cleaner
    (drop 89–99% vs 76–91%). K=10 with equal weighting is poor in both places (weak frequencies add noise).
    16 variants were tried; the place effect is consistent across variants, the exact best (K, weighting) is not.
    To confirm on runs not used to pick it: the width-256 / 2-layer runs, or new seeds.
76. Order of events over 5 seeds (halfway points relative to test acc 50%): excluded loss −5.4k · rotation-only train
    acc −3.4k (−3.0k to −3.8k, very consistent) · leftover-only train acc −2.3k · equivariance defect −1.2k ·
    rotation-only test acc −1.2k · composition defect −1.1k · proposal's defect −0.7k · restricted loss −0.2k ·
    test acc +0.3k · certified (only the sum) +0.7k · test loss +0.9k. "certified: equivariant" is too unstable to
    place (−20.9k to +1.2k).
## Corpus control, first look (mixed corpus, step ~6k, still running)
77. While memorizing: accuracy on pairs seen only in the other notation (0.42) = accuracy on never-seen pairs
    (0.41–0.42), and neuron sharing 0.01. Nothing memorized is carried across notations; the 0.42 is the flipped-pair
    effect inside each notation (each notation sees 40% of pairs). Two separate lookup tables so far.

## Corpus control, 3 runs (Nov 11–12) — src/notation_transfer.py, separate number tokens ("11" ≠ "eleven"), seed 0
| corpus | math notation: test acc 50% at | words notation: 50% at | neuron sharing (max) |
|---|---|---|---|
| mixed: 20% both, 20% math only, 20% words only | 7.8k (transfer) / 8.0k (new) | 7.0k / 7.0k | 0.02 |
| words only (40%), no math at all | never (chance, 0–1%) | 3.8k | 0.06 |
| words 40% + math 1% (~127 pairs) | never: memorizes its 127 pairs, 1% on the rest | 4.0k | 0.06 |
78. **Mixed corpus: both notations generalize, ~1k steps apart, with separate neurons.** Pairs seen only in the other
    notation never do better than never-seen pairs (math 7.8k vs 8.0k; words 7.0k vs 7.0k). Neuron sharing stays
    ≤ 0.02. Reading: the rule is learned twice, in parallel, not once and reused. Caveat: the sharing measure compares
    the same neuron across notations; two copies of the same algorithm on different neurons or frequencies also read 0.
79. **Words only: math notation stays at chance.** Expected and uninformative with separate number tokens: the math
    number tokens never appear in training, so nothing could link them.
80. **1% math is not enough to connect "+ =" to a rule the network already knows in words.** It memorizes the ~127
    math pairs (100%) and gets 1% on all other math pairs, even after the words rule is at 100%.
81. The informative versions use --number_tokens shared (same number tokens, only the operator words differ): then
    "words only" asks whether an unseen "+ =" can borrow the rule. Not run yet.

## Notation control with shared number tokens (Nov 12) — one seed each; steps = test accuracy reaches 50%
| corpus | number tokens | math on pairs seen only in words | math on new pairs | words on new pairs | neuron sharing |
|---|---|---|---|---|---|
| words only | separate | 0.00 (never) | 0.00 (never) | 3.8k | 0.00 |
| words only | shared | 1.00 (1.45k) | 1.00 (5.2k) | 5.4k | 0.99 |
| 1% math | separate | 0.01 (never) | 0.01 (never) | 4.0k | 0.03 |
| 1% math | shared | 1.00 (5.7k) | 1.00 (5.9k) | 5.6k | 1.00 |
| mixed (0.2/0.2/0.2) | separate | 1.00 (7.8k) | 1.00 (8.0k) | 7.0k | 0.01 |
| mixed (0.2/0.2/0.2) | shared | 1.00 (0.35k) | 1.00 (0.95k) | 1.0k | 1.00 |
82. **Shared number tokens → one circuit and full transfer; separate tokens → two circuits and none.** Neuron sharing is
    0.99–1.00 with shared tokens and 0.00–0.03 with separate ones, in every corpus. With shared tokens a network that
    never saw "+ =" answers math questions perfectly; with separate tokens even 1% math examples are only memorized.
83. **Memorized pairs cross notations before the rule exists.** Words only, shared tokens: math questions on pairs seen
    in words reach 50% at 1.45k steps, long before generalization to new pairs in either notation (5.2k–5.4k).
    What crosses first is memorized answers, not the rule.
84. **Mixed corpus: separate tokens learn the rule twice** (words new 50% at 7.0k, math at 8.0k; sharing 0.01).
85. **Mixed corpus with shared tokens groks ~7x faster (1.0k vs 7–8k).** Likely a data effect, not notation: with
    shared tokens one circuit gets the union of both notations' pairs (60% of pairs) instead of 40% per circuit,
    and more data is known to shorten the delay (40%-data transformer: 6.1k vs 18.5k). Not yet separated from other causes.

## Digit-token model: how small still generalizes? (Nov 12) — a+b mod 100, digit tokens, 10k steps, one seed each
| width | final train / test | test 50% / 90% | train 99% | defect (test) | certified |
|---|---|---|---|---|---|
| 4 | 0.07 / 0.07 | never | never | 0.18 | 0.00 |
| 8 | 0.98 / 0.97 | 1.3k / 2.0k | never | 0.61 | 0.00 |
| 16 | 1.00 / 1.00 | 0.6k / 1.2k | 1.45k | 0.34 | 0.21 |
| 32 | 1.00 / 1.00 | 0.35k / 0.45k | 0.55k | 0.43 | 0.04 |
| 64 | 1.00 / 1.00 | 0.2k / 0.3k | 0.35k | 0.47 | 0.05 |
| 128 | 1.00 / 1.00 | 0.15k / 0.25k | 0.35k | 0.41 | 0.17 |
| 128, whole-number tokens | 1.00 / 1.00 | 20.5k / 21.6k | 0.3k | 0.34 | 0.21 |
86. **Width 8 is enough with digit tokens (97% test); width 4 fails (7%).** At every width that works, train and test
    accuracy rise together (train 99% is never earlier than test 90%): no memorize-first phase, so no grokking delay.
87. **Solving the task does not require the Z_100 symmetry.** Digit models are 97-100% accurate with defects 0.34-0.61
    and certify 0-21%; they are no more symmetric than the whole-number model. Likely they compute column by column
    (with a carry), whose scores are not a single profile slid along the circle. Width 4 has a LOW defect (0.18) at 7%
    accuracy: a symmetric but wrong profile; the certificate correctly gives 0 there (low defect alone is not enough).

## Forcing experiment: add mu * D_eq(train pairs) to the loss (Nov 12) — Z113 transformer, 30% data, 30k steps
| run | test acc 50% / 99% | final test acc | D_eq train / test (end) | certified (end) |
|---|---|---|---|---|
| baseline s0 / s1 / s2 | 20.1k / 13.2k / 20.9k (to 50%) | 1.00 | 0.24 / 0.24 (s0) | 0.37 (s0) |
| mu = 1, seeds 0 / 1 / 2 | 1.3k / 3.8k / 2.7k (to 50%) | 1.00 | 0.00 / 0.00 (s0) | 1.00 |
| mu = 0.1 | 1.3k / 1.8k | 1.00 | 0.00 / 0.00 | 1.00 |
| random-order control, mu = 1, s0 / s1 | never | 0.30 / 0.29 | 0.89 / 1.21 (s0) | 0.30 |
| mu = -1 (penalize), s0 / s1 | 20.5k / 22.0k (to 50%) | 0.99 / 0.99 | 1.00 / 1.00 | 0.78 / 0.88 |
| no weight decay | never | 0.27 | 0.99 / 1.04 | 0.24 |
| no weight decay, mu = 1 | never | 0.28 | 0.07 / 0.12 | 0.04 |
88. **Rewarding symmetry makes grokking 5-15x faster** (50% test at 1.3k-3.8k vs 13-21k, 4 runs incl. mu = 0.1) and makes
    the transformer exactly symmetric (defect 0.00, 100% certified; no 0.25 floor).
89. **The control does not help; it blocks generalization** (stuck at 0.30). So the speedup is specific to the group's
    symmetry, not a generic "right answer high, rest the same" pressure. But the control is not neutral (it fights the
    rule's own score shape), so it shows specificity, not that a neutral penalty would do nothing.
90. **Penalizing symmetry does not stop grokking** (99% test at normal timing) while the defect stays at ~1.0. The network
    gamed the penalty with a direction that does not change the winner: the correct answer's score varies enormously
    across pairs (std/mean 15.1 and 6.5 vs 0.10 baseline), which the defect counts as asymmetry, and 78-88% of pairs
    are still certified (the certificate is one-sided and ignores a higher-than-template correct score).
    => The defect counts harmless deviations. A symmetry that matters for the answer needs a scale-free / one-sided
       version (e.g. normalize each pair's scores, or penalize only deviations that can flip the winner).
91. **Without weight decay the penalty does not produce generalization** (0.28 test) even though training AND test
    outputs become nearly symmetric (defect 0.07 / 0.12). Fourier unexplained stays 0.87: it found a symmetric-looking
    output without the rotation mechanism, and only 4% of pairs certify. Symmetry of the outputs is not sufficient;
    weight decay is doing something the penalty does not.

## Pythia 1.4b, final checkpoint, add10: what it says instead (Nov 12)
| prompt format | examples | accuracy (digit answers) | top token is a digit / a number word | most common top tokens |
|---|---|---|---|---|
| "4 + 7 =" | 0 | 0.01 | 0.51 / 0.00 | " 0" x51, " -" x49 |
| "4 + 7 =" | 2 | 0.87 | 1.00 / 0.00 | spread over answers |
| "4 plus 7 is" | 0 | 0.07 | 0.00 / 0.00 | " a" x69, " the" x24, " equal" x6 |
| "4 plus 7 is" | 2 | 0.24 | 1.00 / 0.00 | " 7" x40, " 6" x18 |
| "four plus seven is" | 0 | 0.19 (word answers 0.22) | 0.00 / 0.57 | " a" x34, then number words |
| "four plus seven is" | 2 | 0.47 (word answers 0.40) | 0.00 / 1.00 | " seven", " six", " twelve", " eleven" |
92. **It never says " eleven" to a digit question, and with no examples it mostly doesn't answer at all**: "4 plus 7 is"
    continues as a sentence (" a", " the"). It answers in the question's own script (digits -> digits, spelled -> words).
93. **Same digit tokens, different operator words: 87% vs 24%.** In the toy model, sharing number tokens was enough for
    full transfer; in Pythia it is not — "4 plus 7 is" with 2 examples mostly repeats one favourite (" 7" 40 times).
    The format dependence is in the context (operator words, framing), not only in the number tokens.

## Normalized defect, threshold check, representations of penalty and width runs (Nov 12)
94. **Normal training: the normalized defect matches the original** (end 0.22-0.41 vs 0.22-0.39, 5 seeds), so the
    transformer's ~0.25 leftover is a real difference in the wrong-answer pattern, not harmless offset/scale.
95. **The lead is robust to the threshold.** Defect ahead of test acc 50% in all 5 seeds at 5% / 10% / 20% / 50% of
    its drop, for both versions: +4.4-8.5k / +3.5-7.1k / +2.7-5.5k / +0.7-3.0k (original); normalized within 0.8k of it.
96. **mu = -1: part of the gaming was the correct-answer offset, part was real.** Normalized defect 0.75 and 0.56 (vs
    1.00 original) at 99% test accuracy, and the embeddings stay rule-shaped (0.84 vs 0.97 baseline). So these networks
    keep most of the rotation geometry inside while their wrong-answer pattern is substantially (not fully) scrambled.
97. **Penalty runs inside:** reward (mu = 1) gives a clean circle (top-2 PCs 63% of embedding variance vs 24%) and a
    tiny leftover in ~4 directions; random-order control and no weight decay have no rule geometry (0.01-0.02); no
    weight decay + mu = 1 has symmetric outputs (defect 0.12) WITHOUT rule-shaped embeddings (0.08): symmetry imposed
    at the output, not built into the representation, and it does not generalize (28%).
98. **The width leftover gets more concentrated, not noise-like** (effective directions 24 -> 17 -> 11 -> 10 for width
    128 -> 1024; top-4 share 0.33 -> 0.55). Favors a systematic approximation error over averaging-away of neuron
    noise. Single seeds; width 512's leftover is still 0.25 at end.
99. Final embeddings of different runs barely resemble each other (CKA 0.01-0.27) even though each is 0.97-0.99
    rule-shaped: each run uses its own key frequencies, so cross-run similarity is low by construction.

## Loss landscape and seed-1 timeline (Nov 12)
100. **Loss landscape (plane through the training path, captures 93% / 90% of it).** Baseline: the path memorizes fast,
     then travels a long curved valley where training loss is already low but test loss is high, toward lower weight
     norm, and test loss only drops in a pit at the end. mu = 1: test acc passes 50% at step 1,300, early on its path,
     before that long valley; most of the remaining training is refinement. (2-D slices; the two planes are different,
     so coordinates are not comparable across the two figures.)
101. **After grokking, the transformer drifts partly back away from symmetry in some seeds.** Defect lowest -> end:
     s0 0.16 -> 0.23, s1 0.14 -> 0.34, s2 0.22 -> 0.26, s3 0.22 -> 0.26, s4 0.16 -> 0.34, with test acc at 100% all
     along. The certificate follows: peak -> end s0 0.75 -> 0.37, s1 0.34 -> 0.01, s4 0.95 -> 0.27. So "42% certified"
     (median after grokking) hides a peak-then-decline; report peak and end. Open question: why the leftover regrows
     (weight norm is flat then) - candidate: weight decay keeps trading margin for norm once all pairs are right.

## Weights and neurons in the Fourier basis (src/weights_figure.py, Nov 12)
102. **Neurons become single-frequency "clock" neurons, each explaining ~90-96% of its activity with one frequency.**
     Transformer s0 at end: 506/512 neurons tuned to one of its 5 key frequencies, 6 mixed, 0 other. MLP s0: 252 tuned to
     its top-5 frequencies, 232 tuned to OTHER single frequencies, 0 mixed, 28 silent.
103. **The MLP uses ~10 frequencies, not 5.** Its "non-key" neurons are clean clock neurons at extra frequencies, so
     finding "Fourier measure calls 19-43% unexplained yet that part gets 61-98% right" is a measurement artifact of
     fixing the key set at 5 frequencies, not structure outside the rotation algorithm.
104. **Neuron reassignment dynamics differ by architecture.** Transformer: all 512 neurons switch from mixed to tuned
     abruptly at the jump (~18-21k steps). MLP: gradual from ~1k steps; several frequencies grow and then die out
     (e.g. k~13 and k~42 fade by 1e4-3e4), and ~90 neurons go silent around 2e4 before partly recovering: a competition
     in which weight decay prunes losing frequencies.
105. **The template is robust to outlier pairs**: defect with mean / median / 10%-trimmed template 0.239 / 0.240 / 0.240
     (transformer), 0.032 / 0.033 / 0.033 (MLP); templates correlate at 1.000. Per-pair defect: transformer 0.10-0.45
     (every pair deviates somewhat, no outliers), MLP 0.01-0.08. Since the transformer's neurons are ~95% pure, its
     0.24 leftover arises after the neurons (consistent with the layer analysis: readout).

## Mechanism penalty (block few-frequency embeddings) and more weight figures (Nov 12)
106. **Blocking the few-frequency embedding structure prevents or delays grokking.** Penalty nu x (share of embedding
     power in its top 5 frequencies) held that share at 0.09 (= power spread evenly over all 56 frequencies) in all runs.
     nu = 1, seeds 0/1: never generalize in 30k steps (test 0.11 / 0.16, below the 0.27 memorization level). nu = 10:
     still flat at 0.21-0.28 until ~28k, then rising steeply (0.66 at 30k; 50% at 29.5k vs 20.1k baseline) with defect
     0.27 at the end. So in 2 of 3 runs no generalization within budget, and in 1 a late jump WITHOUT concentrated
     embeddings - the structure may have moved past the embeddings. 60k-step versions queued; run weights_figure on
     fourier10 to see where its frequencies live.
107. **Width 1024: clock neurons carry 97% of all neuron variance**, though only 1903 of 4096 neurons are tuned
     (1396 mixed, 797 silent): the big model leaves many neurons weak or unused. Defect 0.027.
108. **Symmetry reward (mu = 1): 512/512 neurons tuned to key frequencies, readout 99% in key frequencies, defect 0.000.**

## Neuron transitions, the embedding-penalty loophole, and persistence (Nov 12)
109. **Blocking concentrated EMBEDDINGS does not block the mechanism.** In the nu = 10 run the embeddings stayed
     spread over all frequencies (top-5 share 0.09), yet from ~20k steps neurons moved mixed -> k = 48 (69), 5 (58),
     18 (46): the same frequencies seed 0 uses without the penalty. Later layers can pull single frequencies out of a
     spread-out embedding. So the embedding penalty slows/prevents grokking (nu = 1: never in 30k) but is NOT a
     necessity test of the rotation circuit; that needs a penalty on the neurons' frequency concentration.
110. **MLP competition, neuron by neuron:** frequencies alive (>= 5 neurons) rise to 23 by ~7-11k steps and fall to 10
     by the end. 123 neurons go silent (99 of them straight from mixed, ~17-28k steps); 95 come back in a different
     bucket (47 key, 48 other), 28 stay silent. k = 13 dies entirely (22 neurons -> silent -> never back).
111. **Transformer: brief competition too.** No frequency bucket exists until ~14k; then 7 frequencies form and 5
     survive (k = 7 gains 12 neurons at 18.7-21k and loses all 12 at 22.4k; k = 1 gets 10). No neuron goes silent.
112. **Early symmetry persists as generalization, not as exact symmetry.** Reward mu = 1 only for the first 1,000
     steps, then plain training: s0 test 0.54 at the switch-off, 99% at 2.15k (baseline 21.2k); s1 0.32 at switch-off,
     50% / 99% at 6.6k / 7.8k (baseline 13.2k / 14.5k). Until 500 steps: 100% test by ~4.2k (baseline 20k). Test
     accuracy never falls back. But the training-pair defect relaxes from 0.002 to 0.29-0.40 (above the baseline's 0.24).
113. **Correction to 109: the loophole is about readout COST, not dimension count.** Minimum weight size for a
     linear readout to extract a clean unit wave of frequency k from the final embeddings:
     baseline s0: used frequencies 6-9 (k = 5, 18, 48, 27), unused ~100-146 (k = 1, 7, 30); all 112 directions nonzero
     but ~11 effective. Embedding penalty nu = 10: power equal across frequencies (penalty satisfied) and the whole
     embedding shrank 10x (top singular value 0.6 vs 5.6), but the frequencies its neurons use are still the cheapest
     to read (k = 48: 340, 5: 670, 18: 1,100 vs k = 27: 8,700, 7: 4,200, 30: 5,100). nu = 1: every frequency about
     equally expensive (650-2,100) - and that run never generalized. So the penalty saw equal POWER, but the geometry
     (how frequencies overlap) still made a few frequencies cheap; under weight decay, cheap is what matters.

## Memorization test per neuron + threshold calibration (Nov 12)
114. **Calibration:** with random initial weights the best single frequency explains at most 0.15 (transformer) / 0.10
     (MLP) of a neuron's activity, so "tuned" (>= 0.5) cannot happen by chance. End-of-training counts barely depend
     on the threshold (transformer 511 / 506 / 498 / 422 at 0.3 / 0.5 / 0.7 / 0.9; MLP 484 at all four); counts AT the
     jump do (transformer 207 / 113 / 55 / 0) - report mid-transition counts with that caveat.
115. **The mixed bucket IS memorization (direct per-neuron test, no longer an inference).** Neurons that push the
     correct answer up on training pairs more than on test pairs (z > 3 vs 50 random splits): at initialization 1/396
     (transformer) and 0/512 (MLP) - the test's false-positive rate is ~0; when memorized 399/512 (transformer) and
     512/512 (MLP). At the end: 0/6 mixed and 0/506 tuned (transformer), 7/484 tuned (MLP) - memorization is gone.
116. **Mid-transition, MLP clock neurons still carry memorization:** at test acc 50%, 58 of its 106 tuned neurons are
     train-selective (transformer: 7 of 113). In the MLP, neurons take on a frequency first and shed their memorized
     part later; in the transformer, tuning and dropping memorization happen together.
117. **MLP frequency competition is wider than the >= 5-neuron count showed:** frequencies with at least one tuned
     neuron rise to 44 by ~4.4k steps, then fall to 10.
118. **Second seeds for the symmetry penalty.** Reward mu = 0.1, seed 1: test 50% at 3.2k vs 13.2k baseline (now 2 seeds
     for mu = 0.1, 5 runs with mu > 0 in total, all 4-15x faster). Penalize mu = -1, seed 2: 50% at 24.6k vs 20.9k.
     Across the 3 penalize seeds the jump is later in every one (+0.4k, +8.8k, +3.7k), so penalizing output symmetry
     delays grokking modestly but never prevents it.

## Where each answer gets a shared representation (src/answer_representation.py, Nov 12)
119. **Individual neurons do not represent the answer; their combined output does.** Same-answer similarity /
     answer readable (nearest training centroid, chance 0.009) at the end, transformer s0: embeddings -0.01 / 0.02,
     attention out 0.03 / 0.06, MLP neurons 0.16 / 0.28, MLP out 0.90 / 1.00, final residual 0.86 / 1.00, scores
     0.92 / 1.00. MLP s0: hidden neurons 0.11 / 0.99, scores 0.97 / 1.00. The 113 questions with the same answer fire
     the neurons differently (each neuron responds to a and b separately, in a lattice); summing the neurons is what
     makes them identical. In the MLP the answer is already linearly readable from the neurons (0.99) even though
     same-answer questions do not look alike neuron by neuron (0.11): the answer is a direction across the population.
120. **The shared answer representation appears only at the jump.** Transformer: MLP-out similarity 0.02 while
     memorized, 0.38 at test acc 50%, 0.90 at the end. Memorized networks carry almost no answer information for
     unseen questions in any layer (readable <= 0.13).

## The answer x pair factorization, checked (src/factorization_check.py, transformer s0, end of training)
121. **Each tuned neuron's pre-activation is a wave in a plus a wave in b of its frequency, with EQUAL amplitudes.**
     506 tuned neurons: that form explains a median 93% of pre-activation variance (10th percentile 89%); amplitude
     ratio min/max median 0.999. So the identity cos(X) + cos(Y) = 2 cos((X+Y)/2) cos((X-Y)/2) applies almost exactly:
     each neuron = (factor set by the answer a + b) x (factor set by the pair, a - b), before the ReLU.
122. **Combining neurons cancels the pair factor.** Pair dependence (within-answer share of variance): single tuned
     neurons 0.86; each frequency group's combined push on the MLP output 0.09-0.34 (k = 5, 18, 27, 48, 11:
     0.12, 0.09, 0.20, 0.12, 0.34); full MLP output 0.11. The answer is assembled by summing neurons whose pair-factors
     cancel - the mechanism behind "same-answer similarity 0.16 in neurons -> 0.90 at the MLP output" (finding 119).

## Reinstatement: is a number coded the same way when read, formed and written? (src/reinstatement.py, transformer s0)
123. **Yes, after grokking.** RSA between the three codes for the numbers - input (embedding), answer (MLP output
     averaged over questions with that answer), output (readout row) - memorized -> end: input vs answer 0.03 -> 0.85,
     input vs output 0.04 -> 0.93, answer vs output 0.46 -> 0.77. Angle match (number n at the same angle on each
     frequency's circle, up to one rotation/flip): 0.95-0.99 for k = 5, 18, 27, 48 in every pair; k = 11 (the weakest
     group, 65 neurons) 0.96 input vs output but ~0.5 for the answer code. So the network reads, forms and writes a
     number in one shared circular code ("reinstatement"), which exists only after the jump.
124. **MLP factorization is even cleaner than the transformer's** (zp113_mlp_s0): wave-in-a + wave-in-b explains a
     median 98% of each tuned neuron's input (min 93%), amplitude ratio 0.99; pair dependence single neurons 0.88 ->
     each frequency group combined 0.013-0.022 -> output 0.030 (transformer: 0.86 -> 0.09-0.34 -> 0.11).

## Nov 13: queue results, Q5, swap split (notes/q5-decisive-defect.md, notes/robust-defect.md, notes/swap-split.md)
125. **Output penalty blocks at every strength and length**: nu = 0.01 / 10 end at 24% / 19% test; nu = 1 for 90k
     steps still 21%. Normalized defect stays 1.00 in all.
126. **MLP, 80% data, 3 seeds each (defect original / normalized at end)**: no weight decay 0.81-0.84 / 0.86-0.89,
     test 79-84%; no wd + commutativity loss 0.55-0.56 / 0.76-0.80, test 100%; wd + commutativity loss 0.01-0.02 /
     0.02-0.03; no wd + symmetry reward 0.00 / 0.00. The no-wd commutativity-loss MLP generalizes without the rule.
127. **Q5: the post-grokking regrowth is mostly outside the deciding scores.** Decisive defect (spread of correct minus
     runner-up margin) lowest -> end: 0.017-0.070 -> 0.033-0.070, vs ordinary 0.11-0.22 -> 0.22-0.39. But worst
     margin / mean ends at 0.03 (s2) and -0.27 (s3): the hardest pairs are near or past flipping. Runner-up identity
     agrees with the template on only 9-20% of pairs (near-ties), so that column is not informative.
128. **Swap split: the MLP generalization is NOT commutativity lookup.** On test pairs whose swap was also held out
     (464-536 per run), no-wd MLP 78-83% (same as on swap-trained pairs, 80-85%), no-wd + commutativity loss
     99.6-100%, wd + comm 100%, symmetry reward 100%. The no-wd commutativity-loss MLP's decisive defect is 0.002 on
     swap-trained pairs but 0.94-0.97 on swap-held-out pairs: its margins are uniform where the swap was memorized and
     very uneven where it generalizes. Transformer seeds: 99.8-100% on swap-held-out pairs.
129. **The MLP/transformer difference without weight decay is the architecture, not the data fraction.** At the
     transformer's 30% data: MLP no wd memorizes and gets 0% test (0% even on swap-trained pairs: unlike the
     transformer, it does not even pick up commutativity), defect 1.09; MLP no wd + symmetry reward 98.3% test
     (98.3% on swap-held-out pairs), defect 0.002. Transformer no wd + reward stays at 28% (finding 91), and on its
     swap-held-out pairs it gets only 8.4%: most of its 28% is commutativity. (1 seed each.)

## Per-example trajectories, 5 transformer seeds (Nov 16) — notes/trajectories.md, figures/trajectories.png
130. **Generalization is nearly simultaneous across pairs.** Among test pairs whose swap is also held out, 10% -> 90%
     are learned for good within 1.2k-1.7k steps in every seed, centered on test acc 50% (checkpoints there are
     170-540 steps apart, so this is 3-8 checkpoints). Swap-trained pairs: median 0.1k, but their 90% point is just
     before grokking (6.2k-26.4k): the last of them wait for the rule.
131. **Which pair is learned late is not a property of the pair.** Rank correlation of the learned-for-good step between
     two seeds, on ~3,000 shared swap-held-out pairs: -0.06 to +0.04, mean 0.00 over 10 pairs of seeds. Training
     support barely matters: training pairs sharing its a or b -0.01 to -0.05; with the same answer -0.08 to -0.12.
132. **Late-learned pairs end with smaller margins, weakly** (rank correlation -0.09 to -0.31). The 1% smallest final
     margins sit at 0.54 / 0.70 / 0.83 / 0.97 / 0.55 of the learning order (s0-s4; 1 = last). Strongest in s3, the
     seed with 10 swap-held-out pairs still wrong at the end; so the near-flipping pairs of finding 127 are late learners there.
133. **Forgetting is common before grokking and rare after.** Test pairs forgotten at least once: 814-1673 of 8939
     (1114-2492 events); wrong at some checkpoint after test acc >= 99%: 32-109 pairs. Training pairs forgotten at
     least once: 73-176 of 3830.

## What the no-weight-decay commutativity-loss MLP computes (Nov 16) — notes/weights-, neuron-transitions-zp113_mlp_frac0.8_wd0_comm1_s0.md, representations-nowd_comm.md
134. **It is the frequency algorithm frozen before cleanup, not a different algorithm.** zp113_mlp_frac0.8_wd0_comm1_s0
     (100% test, defect 0.55): 23 frequencies stay alive to the end (22 already at step 1,300; none die), 281 of 512
     neurons stay mixed, 0 silent; 231 are tuned (57 to the 5 key frequencies, 174 to others), and no neuron passes
     0.9 single-frequency purity. Key frequencies hold only 0.16 of neuron variance / 0.12 of embedding power.
     Embedding rule-shaped 0.05, vs 0.99 for its weight-decay twin (zp113_mlp_frac0.8_comm1_s0: defect 0.01, leftover
     in 16 effective directions vs 81). With weight decay the MLP's alive frequencies rise to 23 and then fall to 10
     (finding 110); without it they never fall. The defect is spread evenly over pairs (per-pair median 0.544, 90th
     percentile 0.682), and only 3 of 281 mixed neurons are train-selective at the end, so the leftover is not
     memorization. 1 seed analysed.

## Nov 16 queue: seeds for 129, normalized / decisive losses, matrix representations — notes/irrep-defect.md
135. **Finding 129 holds in 3 seeds each.** 30% data, no weight decay: MLP alone 0% test (3/3); MLP + symmetry reward
     98.3% / 98.7% / 98.6% test, passing 50% at 1,450 / 1,100 / 1,000 steps, defect 0.000; transformer + symmetry
     reward 28% / 27.4% / 24.6% test with defect 0.000-0.002 (never generalizes). Architecture, not data fraction.
136. **Rewarding the NORMALIZED (scale-free) defect is as fast as the plain reward**: 50% test at 1,400 (s0) and 4,873
     (s1), vs 1,300 and 3,847 for the plain reward on the same seeds (logs).
137. **Penalizing the normalized defect (mu = -1) blocks generalization: the gaming of finding 90 is closed.** Max test
     accuracy 27.7% / 27.8% (s0, s1), never past the commutativity plateau, train 100%. The plain mu = -1 penalty was
     gamed and still reached 99% test (finding 90). So once harmless offset / scale changes no longer count, the network
     cannot both break the wrong-answer pattern and generalize. 2 seeds; no control yet for "any penalty of this form blocks".
138. **The decisive-margin loss as first written is degenerate (design flaw, not a result).** var(m)/mean(m^2) is 0 when
     every margin is equally NEGATIVE, and raising margins toward 0 raises it. zp113_tf_symdec1_s0 sat at 0.0-0.1% TRAIN
     accuracy for 30k steps (below chance). Replaced by --sym_target decisive_abs (spread of the margin relative to the
     scores' size); runs queued. zp113_tf_symdecneg1_s0 (old loss) stalled at step ~27.9k and was dropped from the queue.
139. **Matrix representations (basis-free linear-action defect, step 0 -> end).** Z113: transformer 0.93 -> 0.14, MLP
     0.93 -> 0.00. S5 MLP (3 seeds, embedding of a): LEFT action 0.65-0.70 -> 0.11-0.18 with residual -> 0.00, but RIGHT
     action stays 0.61-0.88: the a-embedding carries the group acting on one side only. S5 transformer (shared
     embedding, 60% data): left 0.46, right 0.47, residual 0.10 at the end, and it was lower at grokking (0.39 / 0.40).
     Key irreps at the end: standard in all four S5 runs (0.41-0.87 of embedding power), plus 5-dim, standard x sign or
     5-dim x sign depending on the seed. Caveat: residual ~0 with defect 0.11-0.18 means the defect is being driven by
     low-variance principal directions (m = 33-40 may exceed the embedding's effective rank); treat the S5 MLP's 0.11-0.18
     as an upper bound until m is chosen by effective rank.

## Nov 17 overnight queue: fixed decisive loss, third normalized seed, un-grokking (PRELIMINARY)
140. **Normalized penalty now blocks in 3/3 seeds** (max test 27.7% / 27.8% / 27.6%); normalized reward s2 passes 50%
     at 1,100 (plain reward s2: 2.7k; no reward s2: 20.9k).
141. **Rewarding equal DECISIVE margins (decisive_abs, mu = 1) slows grokking and does not produce the rule.** 50% test
     at 23.7k (s0) and 26.9k (s1) vs 20.1k and 13.2k with no reward; ends at 99.0% / 99.3% test with the group defect on
     training pairs at 0.99 / 0.97 (rule absent). ~~Penalizing it (mu = -1, s0) grokked EARLIER, 10.1k vs 20.1k (1 seed).~~
     **[Withdrawn Dec 2, code review]** With mu < 0 the penalty is clamped at --sym_cap 1.0, but this defect is not
     bounded by 1, so the penalty had zero gradient whenever it exceeded 1; we cannot tell how much of that run was
     penalized. The run is not evidence either way.
     So equalizing only the deciding margin is not a substitute for the full symmetry; the decisive defect is a useful
     measurement (finding 127) but not a useful training target.
142. **PRELIMINARY, 1 seed, fresh optimizer: the output Fourier penalty does NOT un-grok a grokked network.** Starting
     from zp113_tf_s0 at step 30k, nu = 1: the output's top-5 frequency share falls 0.87 -> 0.12 within 200 steps and
     to 0.09 (about 5/56, i.e. flat) by 2k, but test accuracy only drops to 92-93% (minimum 91.6%) for the whole 10k
     steps; train stays 100%. Penalty off: test 99.9% within ~450 steps, share back to 0.72-0.97. Random-basis control:
     test never below 99.96%. Read with finding 125 (the same penalty from scratch blocks at 19-24%): few-frequency
     output is needed to FIND the solution, not to KEEP it - once grokked, the network answers 92% of test pairs with a
     flat output spectrum, and the ability returns almost immediately. For the unlearning discussion: a targeted
     penalty that removes the structure from the output does not remove the capability.

## Nov 17: last pre-freeze runs (control for 137/140, un-grokking seed 1 and nu = 10, S5 with m fixed)
143. **The normalized-penalty block is specific to the group.** Control: the same scale-free penalty (mu = -1) measured
     against a RELABELED arrangement groks normally - 50% test at 18.4k (s0) and 20.5k (s1), vs 20.1k and 13.2k with no
     loss; 100% test at the end. The penalty against the group's own arrangement blocks at 27.6-27.8% (3 seeds, 137/140).
     So breaking the group's symmetry specifically, not any consistent pattern, is what stops generalization.
144. **Un-grokking replicates (2 seeds; still PRELIMINARY: fresh optimizer).** Output Fourier penalty on a grokked
     network, output top-5 share driven to 0.09 in both: lowest test accuracy while on 91.6% (s0) / 96.8% (s1), median
     92.8% / 99.6%; back to 99.8-99.9% within ~500 steps after it stops. 10x stronger penalty (nu = 10, s0): lowest 90.2%,
     median 91.2% - barely different from nu = 1. Random-basis control (s1): never below 99.9%.
145. **S5 matrix representations with m set by effective rank** (m = directions holding 99% of the final embedding's
     variance; replaces the upper bounds of finding 139). Basis-free defect, step 0 -> test acc 50% -> end. S5 MLP, left
     action: 0.80 -> 0.20 -> 0.06 (s0), 0.89 -> 0.09 -> 0.00 (s1), 0.86 -> 0.21 -> 0.00 (s2), residual 0.00 at the end;
     right action ends 0.71 / 0.50 / 0.57. The a-embedding carries the group acting on one side only (3/3). S5
     transformer (shared embedding): left 0.84 -> 0.07 -> 0.23, right 0.84 -> 0.05 -> 0.23 - nearly exact at grokking,
     then drifts back up, like the Z113 regrowth (finding 101). Z113 runs unchanged (m = 6 already).
146. **Swap split, transformer + symmetry reward, no weight decay (3 seeds):** 7.9-8.6% on swap-held-out pairs vs
     65.4-74.5% on swap-trained pairs: its 25-28% test accuracy is commutativity, not generalization.

## Nov 23 correction (code review): compare-runs tables Nov 18-23 mixed in intervention runs
`src/common.py changed_loss` counted only extra LOSS terms as "not plain", so the frequency-restriction runs (stage 1
and 2), the frozen-embedding, op-token and `--init_from` runs entered the "plain loss" tables of notes/compare-runs.md
and the weight-decay fit there. The committed version from Nov 21 (d4138a4) shows, for the transformer at 30% data,
wd 0: n = 48, test 50% at 1.1k; wd 1: n = 60, 4.7k. Those numbers are WRONG (they are mostly restricted runs); before
the restriction runs existed (e978ad9) the table read wd 0: n = 1, never; wd 1: n = 5, 18.5k. Fixed by adding the
structural interventions to `changed_loss`; compare-runs.md is regenerated by the next run_experiments.py. No finding
in this log used those table rows; the per-run rows of compare-runs.md were always correct.

## Nov 18-25: frequency restriction, built-in structure, follow-ups (DRAFT by Claude from the notes; Rhea to edit wording)
Sources: notes/restrict-summary.md, notes/restrict2-summary.md, notes/dynamics-scan.md, notes/collapse-check.md,
notes/modl-summary.md, notes/harmonic-check.md, notes/observations.md, notes/reading-list.md.

147. **Stage 1 (pre-registered R1-R10, 201 runs, 3 seeds): building a few frequencies into the embedding replaces the
     search.** Hard restriction (+ readout) reaches 99% clean by 0.1k-0.3k steps in tfwd (baseline 14.5k-22.4k), and
     rescues the no-weight-decay setups (tfnowd hardro and fdrop05; mlp30 hard and hardro: 3/3 at 99% clean, baselines
     never generalize). "Other" frequencies work about as well as the run's own key frequencies; a random 11-dim
     subspace never does (<= 0.3% clean). Neuron gating works only with weight decay. The soft penalty rescues tfnowd
     only to 89.8-93.5%.
148. **Normalized defect (R7) confirms the rescue is the rule, not scale:** e.g. tfnowd hardro key 0.010 / 0.011 / 0.024
     vs baseline about 1.000; restricting the readout too gives the cleanest result (tfwd hardro 0.000-0.005).
     Restricting only the embedding in tfwd groks fast but ends with a LARGER defect than baseline (0.55-0.58 vs
     0.22-0.35): the leftover sits in the readout.
149. **Weight size (R10): Fourier dropout rescues with the embedding norm unchanged** (tfnowd fdrop05 final embed sqnorm
     ratio x1.00), so the rescue is not explained by smaller weights; hard restriction does shrink the embedding
     (about 2,070 vs 14,600), so for it norm is a confound. **But Fourier dropout does not confine the embedding either**
     (Nov 26 check, notes/loose-ends.md part 15): a median 81% of its final embedding power lies OUTSIDE the allowed
     frequencies, and more outside power goes with higher accuracy (Spearman +0.50, 81 runs). So its rescue works
     through the training-time noise on non-allowed frequencies, not by restricting what the embedding holds.
150. **Stage 2 (part of R11 chosen after stage 1; 162 runs): one frequency is enough for hard restriction.** Smallest
     number of key frequencies at which the rescue / speed-up holds 3/3: 1 (strongest- or weakest-first) for hardro in all
     three setups and for fdrop05 in the transformers; none of 1-3 for fdrop05 in the MLP and for soft1 (both need 5).
     One-frequency tfwd hardro runs reach 99% but end at 80-98% (final defect about 0.18); 2-3 frequencies end at 100%.
151. **EXPLORATORY: frozen exact-wave embeddings remove the grokking delay** (zp113_tf_fixedemb, 3 seeds each): 99% test
     by 200-750 steps with the run's own key frequencies and 350-700 with other frequencies, vs 14.5k-22.4k.
152. **EXPLORATORY, 1 seed each: an operation token.** A constant '+' token groks at about the baseline time (50% at
     21.5k, 99% at 23.0k); mixing + and - slows it (50% at 26.4k, 99% at 37.2k).
153. **EXPLORATORY: sparse probes.** The embedding basis is not privileged (own units about equal to a random rotation:
     e.g. cos(w_5 a) 0.79 vs 0.74 at K = 1); neurons are privileged from 2 neurons up (k = 48: 0.86 vs 0.38 at K = 2;
     k = 11: 0.58 vs 0.07 at K = 5). No single neuron carries cos(w(a+b)).
154. **EXPLORATORY: per-position outputs.** At step 30,000 the '=' position has 86% of its variance in a+b (logit-lens
     100%); the b position already 59% (logit-lens 77.4%).
155. **EXPLORATORY, post hoc thresholds: training dynamics of the restriction runs.** Only hard restriction removes
     memorization (memorize-first in hardro 1/93, hard 9/39, fdrop05 29/81, gates 45/57, soft 84/93; rough, all test
     pairs). 30 runs reach high clean accuracy and end > 5 points lower; 143 more show train-loss spikes after fitting
     (slingshot-like) and recover. Pre-registered verdicts count "ever reached"; report final accuracy next to them.
156. **EXPLORATORY, rule fixed before checking: the MLP output collapses into a few directions just before grokking.**
     Top-3 share rises >= 0.30 above the memorization level before test 50% in 3/4 other seeds (s1 0.73, s2 0.84, s3
     0.81; s4 0.36; discovery seed s0 0.91), 175-2,403 steps before test 50%; the shuffled-label control does not (0.30).
     At the peak PC1 encodes a and b separately and PC2-3 encode a+b (s0-s3).
157. **Modular-learner experiment (pre-registered M1-M8, 180 runs): built-in structure cuts the data needed about 3x,
     not 30x.** Data threshold (final >= 99% clean, 3/3): plain MLP 30% (wd 1), never without weight decay; mod5 (rotation
     input and product built in, readout learned) 10% with either weight decay, reaching 99% in 500-900 steps. mod1 never
     works (0-1% with wd 1, 18-38% without); sine activation gives no data gain (30%, wd 1 only). Predictions: P1 holds,
     P2 does not hold, P3 3 of 6 cells, P4 holds (21 vs 9).
158. **EXPLORATORY, exact: mod5's accuracy at low data equals the share of test pairs whose answer was seen in
     training,** to three decimals in 18/18 runs (e.g. 0.5%: 46/113 answers seen, 0.404 = 0.404). The readout is a
     lookup table keyed by answer; coverage follows 1 - (1 - 1/p)^n (notes/appendix-readout-coverage.md).
159. **EXPLORATORY: harmonic pairs are not general.** The "mitotic" embedding of zp113_restr_tfwd_fdrop05_key_s2 is
     frequency 17 (22.6% of power) plus its 3rd harmonic 51 (11.8%), but only 34/370 = 9.2% of other runs have a harmonic
     top-2 pair (bar 10.9%): rule not met. That run's embedding is led by frequencies outside its allowed set.
160. **Related work that anticipates findings 147-150:** Jeong, Kim & Hwang (2026, arXiv 2611.30116) project embeddings
     onto a "right subspace" computed from the group (one frequency on Z_n), removing the delay with or without weight
     decay, with a same-rank random-subspace control that fails. Present 147-150 as an independent replication on Z_113;
     what they do not measure is cleanliness (148), Fourier dropout (149), readout restriction (148) and the MLP vs
     transformer difference (150).
161. **EXPLORATORY, rule fixed first, NOT met narrowly (63% vs bar 67%): one frequency gives smaller margins than two.**
     Normalized margin (correct minus best wrong logit, over the logit std), median per run, 54 matched stage-2 pairs:
     the 1-frequency run is lower in 34 / 54. Split by type (after seeing the result): hardro 16 / 18 plus one tie at
     three decimals, and every 1-frequency hardro run sits at a median of 0.001-0.002 (right, but only barely; cf. the
     one-frequency gap 1 - cos(2 pi / 113) = 0.0015); fdrop05 6 / 18, with LARGE 1-frequency margins in the transformers
     (tfnowd 1.02-1.87, tfwd 0.58-1.07), consistent with 165; soft1 11 / 18 (notes/loose-ends.md, part 17).
162. **EXPLORATORY, rule fixed first, NOT met: failing restricted transformers do not fail at the MLP output** (lowest
     clock share in 1 / 41 runs ending < 90% clean; 3 / 125 among runs ending >= 99%). Where they fail depends on the
     restriction: failing soft-penalty runs have the lowest share at the READOUT (tfnowd 0.16-0.20); failing hardro runs
     at the pre-ReLU neurons (0.64-0.89, the rest at 0.70-1.00); gate runs are flat everywhere (0.05-0.14, 0% clean).
     Caveat: layers differ in size, so their shares are not strictly comparable (notes/loose-ends.md, part 18).
163. **EXPLORATORY, descriptive, 1 seed: '+' and '-' share one circuit.** zp113_plusminus_s0 reaches 100% on both
     operations with the SAME top-5 logit frequencies (1, 2, 3, 21, 28), and all 384 neurons tuned under both operations
     are tuned to the same frequency. The '-' token has norm 2.63 vs '+' 0.87, cosine -0.81. (A constant '+' token alone,
     zp113_plus_s0: 100%, frequencies 35, 1, 47, 28, 2.) Not tested: whether '-' works by flipping the sign of b's phase.
     (19, the constraint-graph check, was not run: no arm learns its angles with the rotation built in.)
164. **EXPLORATORY, rule fixed first, MET 5 / 5: attention's a+b comes from input-dependent weights** (follow-up to the
     informative miss in part 22, where cos(w(a+b)) was already readable after attention, held-out R^2 0.36-0.66).
     Recomputing attention with each head's weights replaced by their mean over pairs (same values) drops the max
     held-out R^2 to -0.04 in every seed; the recomputation matches the model at every checkpoint (notes/followup2.md).
165. **EXPLORATORY, rule fixed first, NOT met: whether Fourier dropout USES its allowed frequencies depends on the
     model** (follow-up to part 15). Keeping only the allowed frequencies at evaluation leaves accuracy within 1 point in
     15 / 54 runs; keeping only the others drops it below 10% in 11 / 54. Split after seeing the result: MLPs use the
     allowed frequencies (13 / 13 unchanged); transformers with weight decay run on the OTHER frequencies (allowed only:
     0.003-0.19; non-allowed only: 0.32-1.00); tfnowd is mixed. Qualifies 149: in the transformers the rescue does not
     come from the allowed frequencies (notes/followup2.md).
166. **DRAFT by Claude (Nov 28; data already in runs/*/defect.npz, not reported before): the output Fourier penalty
     DOES break equivariance - the network keeps its answers without the shared rule.** Held-out defect, before -> highest
     while the penalty is on -> end: ungrok s0 / s1 0.24 / 0.35 -> 0.93 / 0.98 -> 0.33 / 0.33; nu = 10 0.24 -> 0.93 -> 0.30;
     ungrok30k s0-s2 0.22-0.35 -> 0.97-0.99 -> 0.27-0.37; random-basis control 0.24 -> 0.25 -> 0.33. Lowest held-out
     accuracy meanwhile 90.2-96.8% (control 99.9%). An equivariant sharp peak would have defect ~0 whatever its spectrum,
     so this is not the same equivariant function in more frequencies (the alternative an outside review raised).
     Sharpens 142/144: capability survives the loss of the rule's shared form, and the rule returns once the penalty
     stops. Still PRELIMINARY (fresh optimizer; see observations (32)).

167. **[DRAFT, post-freeze, observations (28a)] The defect leads only in transformers.** Same onset definition for all
     runs (halfway between the defect at memorization and after 99% held-out accuracy). Z59 transformer: leads in 4/5
     seeds by 3.1k-17.2k steps (s3 never passes 27.5% held-out). MLPs: lags in 15/15 - Z59 +2.5k to +5.0k, Z113 +0.9k
     to +1.6k, S5 +0.4k to +2.1k steps after held-out accuracy passes 50%. So findings 25 / 95 (the lead) are a transformer
     result; in MLPs the defect is a measure of the transition, not an early warning. Descriptive (computed after the rule,
     no bar): the MLP lag is about the time from 50% to 99% held-out accuracy (Z113 lag 0.9k-1.6k vs 50->99% 1.3k-1.5k;
     Z59 2.5k-5.0k vs 2.7k-5.0k), so the MLP defect drops halfway at roughly the 99% point. A short transition does
     not explain it: the transformers' 50->99% climb is as short (Z113 0.9k-1.6k, Z59 1.9k-3.8k) and they still lead.
168. **[DRAFT, post-freeze, (28b-d)] Interventions replicate.** Z59 reward: t50 1.6k-2.0k vs baseline median 41.6k (3/3);
     relabeled control never passes 31% (3/3). Z113 normalized penalty, 5 seeds: max held-out 27.4-28.6% (5/5); its
     relabeled control reaches 50% in 4/5. No-wd reward transformer, 5 seeds: ends at 24.6-29.1% (5/5).
169. **[DRAFT, post-freeze, (30), descriptive] S5 MLP splits left and right.** At step 100k embed_a has left
     linear-action defect 0.000-0.059 and right 0.500-0.707; embed_b is the mirror (left 0.500-0.693, right
     0.000-0.070), 3/3 seeds; both start at 0.79-0.90 on both sides. Replaces the "one-sided" caveat of 139 / 145.
170. **[DRAFT, post-freeze, (33)] The ~30% stalls are not one mechanism.** Normalized-penalty and Z59 relabeled runs answer
     only pairs whose swap was trained (swap-held-out 0.0-0.1% and 0.7-1.8%, near chance); the no-wd reward runs also
     get 7.9-8.6% of swap-held-out pairs (chance 0.9%). Rule (33) not met (8/13).
171. **[DRAFT, post-freeze, (34)] In Z_p MLPs the rule appears in the neurons first, then the logits, then the shape over
     classes - all after t50.** Neurons +0.5k to +1.4k after t50, logit rule-defect +0.8k to +4.5k, equivariance defect
     +0.9k to +5.0k. S5: logit rule-defect leads in 3/5, equivariance lags 5/5. Rule (34) not met (0/3).
172. **[DRAFT, post-freeze, (35), descriptive] Amends 167: the MLP lag depends on the threshold.** At 10% of the drop the
     MLP defect leads (Z113 5/5, S5 5/5, Z59 3/5); from 50% on it never does. Transformers lead at 10-50% with every
     formula. Template and scored pairs do not change this. So: transformers - most of the defect's drop comes before
     the accuracy jump; MLPs - only its start does. 170-172 are many comparisons on the same runs; treat 172 as
     description, not a test.
173. **[DRAFT, post-freeze, (31a, 31b)] Small and non-abelian transformers are seed-fragile.** Width: Spearman(width,
     final defect) -0.84 over 14 runs (rule met), -0.75 over the 12 that generalize; width 64 generalizes in 1/3 seeds
     at 30k. S5 transformer at 60% data: 1/3 seeds generalize within 100k (s0 at 67.4k; s1, s2 stay at 2.2-2.5%;
     rule (31b) not met).
174. **[DRAFT, post-freeze, (32)] Un-grokking survives keeping the optimizer.** Continuing the same AdamW state gives the
     same pattern as a fresh one: defect 0.26 -> 0.98 -> 0.34, held-out accuracy never below 93.6%, output top-5 share
     0.83 -> 0.12 -> 0.79. Removes the fresh-optimizer caveat on 142 / 144 / 166 (one seed).
175. **[DRAFT, post-freeze, (36)] Cleanup explains the transformer lead, not the MLP lag.** Transformers shed their
     memorizing neurons before test accuracy passes 50% (5/5, -0.2k to -3.6k steps), together with the defect's drop.
     In MLPs the defect's halfway drop (+0.9k to +5.0k after t50) comes long BEFORE the cleanup (frequencies +7.8k to
     +15.5k, memorizing neurons +5.8k to +18.5k): rule (36a) not met, 0/10. Why the MLP defect falls after accuracy
     remains open.
176. **[DRAFT, post-freeze, (37)] Margin spread at t50 does not separate the architectures (rule not met), and the
     measure was badly chosen** (mean margin ~0 at 50% accuracy makes std/mean unstable). Descriptive: at the end MLP
     margins are nearly equal (CV 0.05-0.13), transformer margins less so (0.18-0.33). Why the MLP defect lags
     accuracy stays open.
177. **[DRAFT, post-freeze, (38)] Each MLP neuron reads a and b at the same frequency, equal strength, unrelated phase.**
     zp113_mlp_s0-4: 447-498 tuned neurons; |c_b| / |c_a| median 0.999-1.000; b's power at the neuron's frequency
     0.97-1.00; phase differences spread around the circle (concentration 0.02-0.05). Explains why "n as a" and "n as b"
     are orthogonal on average (explorer, Dec 3) although both tables carry the same frequencies. Caveat: seeds 2-3 show
     a preference for multiples of 90 degrees that this statistic does not detect.

