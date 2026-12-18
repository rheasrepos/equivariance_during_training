# Observations log (exploratory)

One entry per thing noticed by eye. Write the rule BEFORE checking the other seeds; the seed it was noticed in is not
counted. Tool: explore/replicate.py (siblings, control, count). Nothing here is a pre-registered result.

## 2026-11-25 - MLP output collapses into a few non-clock directions before grokking
- Noticed in: layer explorer, zp113_tf_s0, step 15,880 (MLP output: top-3 PCA share 0.69, clock axes 0.09; earlier
  frames 0.14-0.29). Test accuracy 24%, passes 50% at 20.1k.
- Rule (fixed now, before looking at s1-s4): in the MLP output at '=', the peak top-3 PCA share before test accuracy
  reaches 50% exceeds the memorization-phase median (steps 500-5,000) by at least 0.30. Counted over zp113_tf_s1..s4.
  Control: zp113_tf_s0_shuf (shuffled labels, nothing to learn) should NOT meet it.
- Also recorded, not counted: what the top-3 directions encode at the peak (share explained by a, b, a+b, a-b).
- Check: python explore/collapse_check.py
- Result (Nov 25, explore/collapse_check.py, all 190 checkpoints): rule met in **3 / 4** other seeds (s1 0.73, s2 0.84,
  s3 0.81; s4 peaks at only 0.36, +0.23); discovery seed s0 0.91; shuffled-label control NOT met (0.30, at step 50).
  The peak comes shortly before test accuracy passes 50%: 175-2,403 steps (s0 2,403; not ~4,000 as first read from the
  28-frame explorer). At the peak, PC1 encodes a and b separately (share explained by a 0.26-0.42 and by b 0.33-0.45,
  by a+b about 0) and PC2-PC3 encode a+b (0.57-0.84) in s0-s3; in s4 all three encode a+b. The control's top
  directions encode only a and b. Reading (hypothesis, not tested): just before grokking the MLP output carries a large
  component that depends on a and b separately, next to the a+b circle, and that component then shrinks. A natural
  candidate is the per-input part of cos(wa) + cos(wb) that the output layer has not yet cancelled; checking PC1's
  frequency content over a would test it. Exploratory, 4 seeds.

## 2026-11-25 - mod5's accuracy at low data is exactly the share of answers seen in training
- Noticed in: notes/modl-summary.md (pre-registered modular-learner tables): mod5 final accuracy 96-99% at 3%, 67-69% at
  1%, 40-44% at 0.5%, identical with weight decay 1 and 0.
- Check (post hoc, all 18 mod5 runs at 3%, 1%, 0.5%): final test accuracy equals the fraction of test pairs whose answer
  a+b appears among the training pairs' answers, to three decimals in 18 / 18 runs (e.g. 0.5% s0: 46 of 113 answers seen,
  0.404 = 0.404). Reading: with the rotation and product built in, the model is right on every answer it has seen and
  cannot answer the others, because the readout has an independent row per answer that only training examples with that
  answer can set. The data limit moved from the representation to the readout table (coupon collector: about
  p ln p = 535 pairs, 4.2%, to see every answer).

## 2026-11-25 - "mitotic" embedding: a frequency and its harmonic?
- Noticed in: layer explorer, zp113_restr_tfwd_fdrop05_key_s2, final step, embedding in the clock axes (frequencies 51
  and 17): an outer ring with an inner loop, like a dividing cell. 51 = 3 x 17.
- Rule (fixed now, before computing anything): (1) in that run's final embedding, frequencies 17 and 51 are both among
  the 5 strongest; (2) across ALL other restriction and baseline runs, the two strongest embedding frequencies k1, k2
  satisfy k2 = +-2 k1 or +-3 k1 (mod 113) in more than 3x the chance rate. Chance for a random pair of distinct
  frequencies is 2 / 55 = 3.6%, so the bar is 10.9%. The discovery run is not counted in (2).
- Check: python explore/harmonic_check.py
- Result (Nov 25, notes/harmonic-check.md): part (1) met (17: 22.6% of embedding power, 51: 11.8%; 34, 45, 28 and 11
  each <= 0.6%). Part (2) NOT met: 34 / 370 = 9.2% of other runs, below the 10.9% bar. So: one harmonic pair in this
  run, no evidence that harmonic pairs are a general pattern. Caveat found afterwards: the 3.6% chance rate assumes any
  pair of frequencies is equally likely, which is false for restricted runs (their embedding is confined to an allowed
  set, which may itself contain such pairs); the rule's verdict stands as written.
  Side observation (not part of the rule): this run's allowed frequencies are 41, 54, 7, 40, 51, yet its embedding is
  led by NON-allowed ones (17, 4, 46, 44 = 70% of its top-5 power); Fourier dropout at p = 0.5 did not keep them out.

## 2026-11-25 - batch of follow-up checks (rules fixed BEFORE explore/loose_ends.py was written or run)
Script: python explore/loose_ends.py (all parts) -> notes/loose-ends.md. Exploratory; final checkpoints unless stated.
"Clean" accuracy = clean held-out pairs (R2). Restricted runs = zp113_restr_* and zp113_restr2_*, random-subspace
controls (rsub) excluded.
- (14) Clock vs pizza. Measure ("a-b dependence"): the correct answer's centered logit is averaged over held-out pairs with
  the same d = a - b (mod 113); a-b dependence = std over d of these averages / their mean. A clock's correct logit does
  not depend on a - b (about 0); a pizza's is scaled by |cos(w(a-b)/2)| (large). [Amended before any run: a variance
  share was first written, but for a perfect clock the correct logit is nearly constant, so a share of its tiny variance
  would measure noise.] Groups among restricted
  runs with final clean >= 99%: CLEAN (final defect < 0.10) and CORRECT-NOT-CLEAN (final defect >= 0.20). Rule: the
  median a-b dependence of CORRECT-NOT-CLEAN exceeds 0.10 and is more than twice CLEAN's.
- (15) Dropout leakage. Fourier-dropout runs (fdrop05, stage 1 and 2): share of final embedding power outside the allowed
  frequencies. Rule: Spearman correlation with final clean accuracy below -0.3.
- (16) Collapse mechanism. For the 4 baseline seeds that met the collapse rule (s0-s3), at the peak checkpoint: share of
  PC1's power (its mean over b as a function of a, and over a as a function of b) at the run's 5 strongest final logit
  frequencies. Rule: >= 0.5 in at least 3 of the 4 seeds.
- (17) Margins. Stage-2 runs, normalized margin per clean held-out pair = (correct logit - best wrong logit) / std of the
  logits over answers; median per run. Matched pairs (same setup, type, order, seed) of 1 vs 2 frequencies. Rule: the
  1-frequency run has the lower median in at least 2/3 of matched pairs.
- (18) Which layer is broken. Restricted TRANSFORMER runs ending below 90% clean: clock-axes share (as in the explorer)
  of embedding, pre-ReLU neurons, MLP output, readout. Rule: the MLP output is the lowest of the four in at least 2/3 of
  these runs (the same rate among runs ending >= 99% is reported for comparison, not part of the rule).
- (19) Constraint graph (Yap Ch. IV): NOT RUN. None of the arms learns the angles with the rotation built in (rot arms
  freeze the angles; the others learn the whole embedding), so the check does not apply to any existing run.
- (20) '+' / '-' token (zp113_plus_s0, zp113_plusminus_s0, 1 seed each): descriptive only, no rule.
- (21) Defect variants for zp113_tf_s0-s4 over training: per-frequency defect, defect in loss units, worst-10% defect,
  commutativity defect. Rule (per-frequency only): the first frequency whose per-frequency defect falls below 0.5 is one
  of the run's 2 strongest final logit frequencies in at least 3 of 5 seeds. The rest descriptive.
- (22) Rotation in the residual stream. zp113_tf_s0-s4: linear probe (fit on train pairs, R^2 on held-out pairs) for
  cos and sin of w(a+b) at the strongest final frequency, from the residual stream after attention and just before the
  unembedding. Rule: after attention, held-out R^2 < 0.2 at every checkpoint; before the unembedding, > 0.8 at the end;
  in 5 of 5 seeds.
- Results (Nov 25-26, notes/loose-ends.md): 1 of 7 rules met.
  (14) NOT met: median a-b dependence 0.084 (correct-not-clean, 68 runs) vs 0.034 (clean, 99 runs): 2.5x, but below 0.10.
  (15) NOT met, opposite sign: Spearman +0.50 (81 runs). More embedding power OUTSIDE the allowed set goes with HIGHER
       accuracy; outside share median 0.81 (0.67-1.00), so Fourier dropout does not confine the embedding at all.
  (16) NOT met: PC1's power at the 5 final key frequencies 0.13-0.42 (0 / 4 >= 0.5); the "uncancelled cos(wa)+cos(wb)"
       reading is not supported at the key frequencies.
  (17) NOT met narrowly: 1-frequency run has the lower median margin in 34 / 54 = 63% of matched pairs (bar 67%).
  (18) NOT met: MLP output lowest in 1 / 41 failing runs (3 / 125 succeeding). In the failing soft-penalty runs the READOUT
       has the lowest clock share (0.16-0.20). Caveat: shares in different layers sit in spaces of different size and are
       not strictly comparable.
  (20) Descriptive, 1 seed: in zp113_plusminus_s0 both operations use the SAME five logit frequencies (1, 2, 3, 21, 28)
       and 384 / 512 neurons are tuned to the same frequency under '+' and '-': one shared circuit. The '-' token embedding
       has norm 2.63 vs '+' 0.87 and points nearly opposite (cosine -0.81).
  (21) MET 4 / 5: the first frequency to fall below 0.5 per-frequency defect is among the final top 2 (s2: 51, not).
       Commutativity defect is small throughout (<= 0.06); worst-10% defect > 1 during memorization; loss-unit defect
       falls from about 24 nats to 0.
  (22) NOT met: a linear probe already reads cos(w(a+b)) from the residual stream right after attention with held-out
       R^2 0.36-0.66 (max over steps); before the unembedding 0.94-0.99 at the end. So attention does more than an
       additive average of a and b (its per-pair weights depend on a and b). Earlier "resid_mid sum-defect about 1.0"
       is consistent: the decodable a+b part carries little of that stream's variance.

## 2026-11-26 - two follow-ups to informative misses (rules fixed BEFORE explore/followup2.py was written or run)
- (22b) Where does the a+b in the residual stream after attention come from? Recompute attention at '=' with each head's
  weights replaced by their MEAN over all pairs (constant weights, same values), and probe cos/sin of w(a+b) as in (22).
  Sanity: recomputed real attention must match the model's own output (max abs difference < 1e-3) or no table.
  Rule: with constant weights the max held-out R^2 over steps is < 0.2 in 5 of 5 seeds (zp113_tf_s0-s4), i.e. the a+b
  information comes from attention weights that depend on the inputs.
- (15b) Does a Fourier-dropout network use the embedding power outside its allowed frequencies? For fdrop05 runs ending
  >= 99% clean, at evaluation only: (i) keep only the allowed frequencies (+ the mean) in the number embedding;
  (ii) keep only the non-allowed ones (+ the mean). Rule: (i) changes final clean accuracy by less than 1 point in at
  least 2/3 of runs AND (ii) drops it below 10% in at least 2/3 of runs (= the outside power is carried but not used).
- Results (Nov 26, notes/followup2.md):
  (22b) MET 5 / 5. Sanity passed at every checkpoint. Max held-out R^2 after attention, real weights / constant weights:
        0.616 / -0.043, 0.645 / -0.036, 0.659 / -0.037, 0.363 / -0.043, 0.650 / -0.043 (s0-s4). The a+b information after
        attention comes entirely from weights that depend on the inputs (std of the '=' -> a weight over pairs 0.29-0.34).
  (15b) NOT met: only-allowed changes accuracy < 1 point in 15 / 54; only-non-allowed drops it below 10% in 11 / 54.
        Descriptive split (after seeing the result): MLP runs (mlp30, mlp80c; 13) keep accuracy with only the allowed
        frequencies in 13 / 13 (non-allowed only: 0.001-0.002 mlp30, 0.018-0.243 mlp80c). Transformers with weight decay
        (tfwd) fall to 0.003-0.192 with only the allowed frequencies and keep 0.32-1.00 with only the non-allowed ones.
        tfnowd is mixed (stage-2 1-frequency runs 0.085-0.140 allowed-only; stage-1 runs 0.78-1.00).

## 2026-11-26 - post-freeze replications (rules fixed BEFORE explore/postfreeze_checks.py was written or run; decisions by Rhea, pop-ups)
- (23) Late re-tuning in the MLP. Seen in figures/neuron_paths_zp113_mlp_s0.png (some neurons lose their frequency long
  after generalizing and re-tune). Definition: a neuron re-tunes late if it is tuned (share of its best frequency >= 0.5,
  same shares as explore/neuron_paths.py) at the first checkpoint where test accuracy >= 99%, and at the final checkpoint
  is tuned to a DIFFERENT frequency. Rule: >= 5% of the 512 neurons (>= 26) re-tune late in BOTH zp113_mlp_s1 and
  zp113_mlp_s2. s0 (where it was seen) is reported but not counted.
- (24) '-' as a sign flip of b. New runs zp113_plusminus_s1, s2 (and zp113_plus_s1, s2), same settings as s0 (30% of
  each operation's pairs, 60k steps). For each neuron tuned (> 0.5, as in part 20) under both operations: correlation
  over all pairs between its activation on 'a - b =' and on 'a + (-b mod 113) ='. Rule: median correlation >= 0.9 in at
  least 2 of the 3 plusminus seeds.
- (25) Replication of 163: '+' and '-' use the same top-5 logit frequencies (as a set) in at least 2 of the 3 plusminus
  seeds. Replication of 152 (grok times, plus vs plusminus): descriptive only, no rule.
- Results (Nov 27, notes/postfreeze-checks.md; plusminus_s2 rerun after the restart, finished Nov 27):
  (23) MET 2 / 2: late re-tuning in zp113_mlp_s1 76 / 512 = 14.8%, s2 56 / 512 = 10.9% (s0, where it was seen: 89 = 17.4%).
       75-88 neurons per seed also lose their tuning (best share < 0.2) at some later checkpoint.
  (24) MET 3 / 3: median r('a - b', 'a + (-b)') 0.993 (s0), 0.950 (s1), 0.958 (s2): '-' acts as a sign flip of b.
  (25) MET 3 / 3: same top-5 sets ([1, 2, 21, 28, 3] s0; [55, 3, 30, 52, 6] s1; [17, 46, 34, 21, 51] s2). The token-
       embedding cosine does NOT replicate (s0 -0.81, s1 -0.08, s2 0.07). Grok times (152, descriptive): plus 50% at 21.5k / 58.6k / 10.8k;
       plusminus 26.4k / 23.5k / 30.9k (s1 and s2 never reach 99% test: 98.8% and 95.8% at the end).

## 2026-11-26 - two questions from a discussion (rules fixed BEFORE explore/mlp_where_sym.py was written or run; bars chosen by Rhea)
Runs: zp113_mlp_frac0.8_wd0_comm1_s0-s2 ("comm": 80% data, no weight decay, commutativity loss) and
zp113_mlp_frac0.8_wd0_s0-s2 ("no-comm": same without the loss). Clean pairs = held-out pairs whose swap is also held out.
- (26) Where does the learned computation live? At the final checkpoint, put one part back to its step-0 weights and
  measure clean accuracy: (i) the embeddings (embed_a, embed_b), (ii) the hidden layer (weight + bias), (iii) the readout.
  Rule: resetting the embeddings lowers clean accuracy by at most 5 points in >= 2 of 3 comm seeds. Reported, not ruled:
  (ii), (iii), the no-comm runs, and each part's relative weight change ||W_end - W_0|| / ||W_0||.
- (27) Are a and b treated symmetrically inside? For each number n, its input to the 512 hidden units as a
  (W_hidden[:, a-block] @ embed_a[n]) and as b (W_hidden[:, b-block] @ embed_b[n]); Pearson correlation over the 512 units,
  median over the 113 numbers. Rule: at the final checkpoint the median is >= 0.9 in >= 2 of 3 comm seeds AND < 0.5 in >= 2
  of 3 no-comm seeds. Reported, not ruled: the same over training, and output-level agreement argmax f(a,b) = argmax f(b,a)
  over all pairs.
- Results (Nov 27, notes/mlp-where-sym.md):
  (26) MET 3 / 3: resetting the embeddings to step 0 costs 2.7-3.5 points in the comm runs (0.996 -> 0.969 etc.);
       resetting the hidden layer or the readout drops clean accuracy to 0-1%. Relative weight change, comm runs:
       embeddings 0.21, hidden 3.9-4.0, readout 7.1-7.2. Without the comm loss the embeddings matter more (reset:
       0.82 -> 0.44, 0.78 -> 0.42, 0.83 -> 0.40) and move more (0.80-0.81).
  (27) NOT met, and the opposite way round: the comm runs stay ASYMMETRIC inside (median corr 0.07-0.08 at the end)
       while giving the same answer for (a, b) and (b, a) on 100% of pairs; the runs WITHOUT the loss become symmetric
       inside late (corr ~0 until step 4,785, 0.77-0.80 at 10,081, 0.90-0.91 at the end; output agreement 0.92-0.94).

## 2026-11-26 - POST-FREEZE runs from the proposal: Z_59 and more seeds (rules fixed BEFORE any of these runs; decisions by Rhea, pop-ups)
The proposal (notes/Honors ML Project Proposal.pdf) named p = 59 and 113 and "at least five seeds per setup". These
runs are after the Nov 24 freeze and are reported as such. Settings: Z_59 transformer 30% data, 60k steps; Z_59 MLP 40%
data, 100k steps (same fractions as Z_113, twice the transformer steps in case grokking is slower at p = 59).
Runs: zp59_tf_s0-4, zp59_mlp_s0-4, zp59_tf_sym1_s0-2 (reward), zp59_tf_symrelabel1_s0-2 (relabeled control);
zp113_mlp_s3-4, s5_mlp_s3-4, zp113_tf_symnormneg1_s3-4, zp113_tf_symnormrelneg1_s3-4, zp113_tf_sym1_wd0_s3-4.
Definitions (one for all runs here, also applied to the existing seeds for comparison):
  t50 = first step with held-out accuracy > 50% (src/common.py grok_step).
  defect midpoint = halfway between the test defect at the first checkpoint where training accuracy >= 99% and its
  median over checkpoints after held-out accuracy >= 99%; defect onset50 = first step after memorization where the
  defect is below the midpoint. The defect "leads" when onset50 < t50. (src/common.py onset() needs steps > 3000 and a
  500-3000 memorization window, which the MLP and Z_59 runs may not have, so it is not used here.)
- (28a) Result 1 replicates: the defect leads in >= 4 of 5 seeds, separately for zp59_tf, zp59_mlp, zp113_mlp (s0-4),
  s5_mlp (s0-4). A run that never reaches 50% counts as not met.
- (28b) Result 3 on Z_59: the reward's t50 is below the median t50 of zp59_tf_s0-4 in 3 of 3 seeds, AND the relabeled
  control's is not below it (or it never reaches 50%) in 3 of 3.
- (28c) Normalized penalty on Z_113 with 5 seeds: max held-out accuracy < 50% in >= 4 of 5 zp113_tf_symnormneg1 seeds AND
  its relabeled control reaches 50% in >= 4 of 5.
- (28d) No-weight-decay reward transformer (the unexplained case) with 5 seeds: ends below 50% held-out accuracy in
  >= 4 of 5 (the failure replicates).
- Results (Nov 30, explore/check28.py -> notes/check28.md):
  (28a) zp59_tf MET 4/5 (onset50 leads t50 by 3.1k-17.2k; s3 never reaches 50%, max 27.5%). zp59_mlp NOT MET 0/5,
        zp113_mlp NOT MET 0/5, s5_mlp NOT MET 0/5: in every MLP run the defect onset50 comes AFTER t50 (Z59 +2.5k to
        +5.0k, Z113 +0.9k to +1.6k, S5 +0.4k to +2.1k). So Result 1 (defect leads accuracy) holds for transformers only.
  (28b) MET: reward t50 1.6k-2.0k vs baseline median 41.6k (3/3); relabeled control max 29.7-30.8% (3/3 never 50%).
  (28c) MET: penalty max 27.4-28.6% (5/5 < 50%); relabeled control reaches 50% in 4/5 (s3 stays at 31.7%).
  (28d) MET: no-wd reward transformer ends at 24.6-29.1% (5/5 < 50%); the failure replicates.

## 2026-11-26 - (29) readout dynamics: does the readout set its direction early, then only grow? (rule fixed BEFORE explore/readout_dynamics.py was written or run; bars by Rhea)
Prediction (from logistic regression on separable data; Soudry et al. 2018, JMLR): once the features are fixed, the
readout's direction settles and its norm grows like log t without weight decay; with weight decay it levels off.
Runs: zp113_modl_mod5_f30_wd0_s0-2 and _wd1_s0-2 (rotation and product built in, only the readout learned; 30% data).
Measures per checkpoint: median over the 113 readout rows of cos(row_t, row_end); Frobenius norm of the readout.
t99 = first checkpoint with held-out accuracy >= 99%.
- (29a) Direction: the median cosine is >= 0.8 at t99, in >= 2 of 3 seeds for wd 0 AND in >= 2 of 3 for wd 1.
- (29b) Norm: wd 0: a least-squares line ||W|| = alpha + beta log t over checkpoints after t99 has R^2 >= 0.9 and
  beta > 0, in >= 2 of 3 seeds; wd 1: ||W|| changes by < 5% over the last half of training (steps 15k-30k), in >= 2 of 3.
- Descriptive (no rule): the same curves for zp113_restr2_tfnowd_hardro_top1_s1 (explorer run, 1 seed) and the
  baseline transformer zp113_tf_s0 (to compare with a network that must find its features).
- Results (Nov 27, notes/readout-dynamics.md, figures/readout_dynamics.png):
  (29a) MET (wd 0 3/3, wd 1 3/3): median cos(row, final row) at t99 0.931-0.934 (wd 0), 0.960-0.982 (wd 1); at 10% of
        t99 only 0.26-0.42, at 50% 0.84-0.92. So the direction settles during the climb to 99%, not at the start.
  (29b) MET (wd 0 3/3, wd 1 3/3): wd 0 norm grows like log t after t99 (slope 59-65, R^2 0.930-0.939); wd 1 norm
        changes 0.0% over steps 15k-30k. Descriptive: the one-frequency transformer's readout is set from very early
        (0.93 at 10% of t99, 0.998 at t99); the baseline transformer's is not (0.27 / 0.35 / 0.785, and its norm falls
        66% over the last half), consistent with it having to find its features first.

## 2026-11-28 - closing checks from an outside review (rules fixed BEFORE any of these were run; bars chosen by Rhea, pop-ups)
- (30) S5 MLP, embed_b. Finding 145 measured only embed_a (left action 0.00-0.06, right 0.50-0.71). For f(g, h) = gh the
  first input is expected to carry the left action and the second the right one. explore/irrep_embed_b.py computes the
  same basis-free linear-action defect (src/irreps.py, m by effective rank as in src/irrep_defect.py) on embed_b of
  s5_mlp_s0-s2. Descriptive only (no rule).
- (31a) Width (post-freeze runs zp113_tf_d64_s1, s2): over all width runs (d64 s0-s2, d128 = zp113_tf_s0-s4,
  d256 / d512 / d1024 s0-s1), Spearman correlation between width and final held-out defect <= -0.6.
- (31b) S5 transformer at 60% data (post-freeze s5_tf_frac0.6_s1, s2): held-out accuracy >= 99% within 100k steps in 2 of 2.
- (32) Un-grokking with the optimizer state kept (post-freeze; needs train.py to save / load AdamW state, disclosed as a
  pipeline change): retrain zp113_tf_s0's settings saving AdamW at 30k, then 30k steps with the output Fourier penalty
  (nu = 1) and 30k without, continuing the SAME optimizer. Descriptive only, next to the fresh-optimizer runs.
- Results (30, Nov 30, notes/irrep-embed-b.md; descriptive): embed_b mirrors embed_a in 3/3 seeds. At step 100k
  embed_a: left defect 0.000-0.059, right 0.500-0.707; embed_b: left 0.500-0.693, right 0.000-0.070. Both start at
  0.79-0.90 on both sides at step 0. So the first input carries the left action and the second the right one.
  (31a) MET as written (Nov 30): Spearman(width, final held-out defect) = -0.84 over 14 runs (bar <= -0.6). Caveat:
        zp113_tf_d64_s1 and s2 never generalize in 30k steps (max held-out 26.2% / 28.3%, defect 1.04 / 1.03), which
        helps the correlation; over the 12 runs that do generalize it is -0.75 (descriptive, computed after the rule).
        New: width 64 generalizes in only 1 of 3 seeds at 30k steps.
  (31b) NOT MET (0/2, Dec 1): s5_tf_frac0.6_s1 and s2 end at 2.3% / 2.2% held-out after 100k steps (max 2.5% /
        2.2%). With s0 (99% at 67.4k) the S5 transformer at 60% data generalizes in 1 of 3 seeds.
  (32) Descriptive (Dec 1). zp113_tf_optsave_s0 reproduces zp113_tf_s0 closely but not exactly (t50 20,112 in both;
        t99 21,629 vs 21,239; largest held-out accuracy gap at a checkpoint 4.7 points). Un-grok with the SAME AdamW
        state continued (zp113_tf_ungrok30k_opt_s0) vs fresh optimizer (zp113_tf_ungrok30k_s0):
        defect start -> highest while the penalty is on -> end: 0.26 -> 0.98 -> 0.34 (same optimizer) vs
        0.24 -> 0.97 -> 0.37 (fresh); lowest held-out accuracy while on 93.6% vs 91.9%; output top-5 share
        0.83 -> 0.12 -> 0.79 vs 0.87 -> 0.19 -> 0.86. The fresh optimizer does not explain the un-grok result (one seed;
        the two runs start from slightly different networks).
  Pipeline change for (32), disclosed (Nov 30): src/train.py gained --save_opt_at and --init_opt_from (default off, so
  every earlier run is unchanged). zp113_tf_optsave_s0 retrains zp113_tf_s0's settings to get the AdamW state; compare
  its curves to zp113_tf_s0 before using it (bit-identical only if training is deterministic on this machine).

## 2026-11-30 - patterns we may have missed (rules fixed BEFORE any of these were computed; bars chosen by Rhea, pop-ups)
Onset definition for (34) and (35) is the one from (28): midpoint between the test defect at the first checkpoint with
train acc >= 99% and its median after held-out acc >= 99%; t50 = first step with held-out acc > 50%; "leads" = onset < t50.
- (33) One ceiling for the failures? The stalled runs end at 24.6-32.2% held-out accuracy. Prediction: they answer only
  pairs whose swap (b, a) was trained. Runs (13): zp113_tf_symnormneg1_s0-4, zp113_tf_sym1_wd0_s0-4,
  zp59_tf_symrelabel1_s0-2. Measure: src/swap_split.py, last checkpoint, accuracy on "swap held out" test pairs.
  MET if that accuracy is <= 5% in 13 of 13 (chance is 1/p). Swap-trained accuracy is reported alongside.
- (34) Where does the MLP defect drop? explore/mlp_stage_onset.py, per checkpoint on the 15 MLP runs (zp59_mlp,
  zp113_mlp, s5_mlp; s0-4): the neurons' rule-defect (src/layer_defect.py sum-defect with the answer label
  G.table[a, b] in place of a + b, so it applies to S5 too; template from train pairs, scored on test pairs), the
  logits' rule-defect, and the logit equivariance defect (defect.npz). MET if the NEURONS' onset is before t50 in
  >= 4 of 5 seeds in each of the three families (the equivariance defect lags there, (28a)). Other stages descriptive.
- (35) Is the MLP lag (28a) an artifact of how the defect is built? explore/defect_construction_sweep.py. Descriptive
  grid only (no bar: many variants, some will lead by chance). Runs: the 15 MLP runs, plus zp113_tf_s0-4 and
  zp59_tf_s0-4 for contrast. Axes: onset threshold (10 / 25 / 50 / 75% of the way down; 50% = (28a));
  formula (twirled equivariance as in defect.py; normalized, src/robust_defect.py; decisive-abs, src/train.py
  decisive_abs_defect; plus, Z_p only, composition defect_comp_test and Nanda's unexplained from defect.npz);
  template fit on (train pairs = current; all pairs; a fixed random half of train, seed 0); pairs scored (all test
  pairs = current; Z_p only, swap-held-out test pairs). Reported: per family x variant, leads out of 5 and the median
  of onset - t50.
- Results (Nov 30):
  (33) NOT MET (8/13; notes/swap-split-33.md). Swap-held-out accuracy: normalized penalty 0.0-0.1% (5/5) and Z59
       relabeled 0.7-1.8% (3/3, chance 1.7%) fit "commutativity only" (their swap-trained accuracy 70.8-88.0% and 100%).
       The no-wd reward runs do not: 7.9-8.6% swap-held-out in 5/5 (chance 0.9%), as already in finding 146. So the
       ~27-32% stalls are two things: pure swap lookup (penalty, relabeled) and lookup plus a little real generalization
       (no-wd reward).
  (34) NOT MET (0/3 families; notes/mlp-stage-onset.md). The neurons' halfway drop also comes after t50 in every MLP
       run, but before the logits': onset - t50 for neurons / logit rule-defect / logit equivariance = Z59 +1.0k to
       +1.4k / +2.4k to +4.5k / +2.5k to +5.0k; Z113 +0.5k to +0.7k / +0.8k to +1.5k / +0.9k to +1.6k. S5: neurons
       +0 to +2.5k; the logit rule-defect leads in 3/5 (s1-s3) while the equivariance defect lags in 5/5. In Z_p MLPs
       the order is neurons, then logits, then the logit shape over classes.
  (35) Descriptive (notes/defect-construction-sweep.md). Template (train / all / half-train) and pairs scored (test /
       swap-held-out) barely move anything. The THRESHOLD is what matters:
       - MLPs: at 10% of the way down the twirled defect leads in Z113 5/5 (median -0.5k), S5 5/5 (-13.2k), Z59 3/5
         (-0.1k); at 25% it no longer leads in Z_p (0/5, +0.2k to +1.3k; composition still 4/5) but still does in S5 (5/5,
         -2.8k); at 50% and 75% no formula leads in any MLP family.
       - Transformers: every twirled formula leads at 10%, 25% and 50% (Z113 5/5, Z59 4/5); decisive-abs even at 75%.
       So in MLPs the defect starts to fall slightly before accuracy rises but does most of its falling after; in
       transformers most of the drop comes first. (28a)'s 0/15 is a fact about the halfway point, not about whether the
       MLP defect moves early at all.

## 2026-12-01 - (36) Why does the MLP defect drop after accuracy? (rule fixed BEFORE explore/cleanup_timing.py was written or run; bars by Rhea, pop-ups)
Proposed explanation (from findings 55, 104, 116, 117 and (34)): the transformer forms the rule first and accuracy waits
on memorization being shed; the MLP reaches accuracy with a mix of many frequencies plus memorizing neurons and only
later cleans up, and the defect (shape of the output) falls with the cleanup.
Measures per checkpoint (src/neuron_transitions.py labels_at, tuned threshold 0.5): active frequencies = number of
frequencies with >= 1 neuron tuned to them; memorizing neurons = alive neurons with z > 3 (push the correct answer more
on training than on test pairs). Cleanup point of each = first checkpoint after its peak where it has fallen halfway
from the peak to its final value. Defect onset and t50 as in (28).
- (36a) MLPs, zp59_mlp_s0-4 and zp113_mlp_s0-4: MET if, in >= 4 of 5 seeds per family, the defect onset is closer
  in steps to BOTH cleanup points than to t50.
- (36b) Contrast, zp113_tf_s0-4: MET if the memorizing-neuron cleanup point is at or before t50 in >= 4 of 5.
- Results (Dec 2, notes/cleanup-timing.md; steps relative to t50):
  (36a) NOT MET (0/5 Z59, 0/5 Z113). The MLP cleanup comes far later than the defect's halfway drop:
        defect +0.9k to +1.6k (Z113), +2.5k to +5.0k (Z59); active-frequency cleanup +7.8k to +9.7k (Z113, peak 37-44 ->
        end 7-10), +11.0k to +15.5k (Z59, 25-29 -> 7-10); memorizing-neuron cleanup +5.8k to +7.2k (Z113),
        +8.7k to +18.5k (Z59; peak 512 -> end 7-51). So the MLP defect does not wait for the cleanup: it falls between
        t50 and the cleanup, much nearer t50. The explanation is wrong for the MLP side.
  (36b) MET (5/5). Transformer memorizing neurons are halfway shed before t50 in every seed (-0.2k to -3.6k), and the
        defect's halfway drop is also before t50 (-0.7k to -2.6k). Active frequencies barely change (peak 5-8 -> end 3-5).

## 2026-12-02 - (37) Margin spread when accuracy first passes 50% (rule fixed BEFORE explore/margin_spread.py was written or run; bar by Rhea, pop-up)
Hypothesis from Dec 1: MLPs reach accuracy with uneven margins (many frequencies + memorizing neurons), transformers
after their margins are already even. Theory (Morwani et al. 2024): at the max-margin solution all margins are equal, so
the spread goes to 0 eventually; the question is the spread at t50. Measure: lined-up logits F (defect.py twirl, centered
per pair), margin m = F_0 - max_{s != 0} F_s on held-out pairs, CV = std(m) / |mean(m)|, at the first checkpoint with
held-out acc > 50%. Runs: zp113_mlp_s0-4 vs zp113_tf_s0-4; zp59_mlp_s0-4 vs zp59_tf_s0, s1, s2, s4 (s3 never reaches 50%).
- (37) MET if, in BOTH Z113 and Z59, every MLP seed's CV is above every transformer seed's CV (no overlap).
- Descriptive (no bar): the same CV over all checkpoints, to see when each architecture's spread falls.
- Results (Dec 2, notes/margin-spread.md): (37) NOT MET (overlap in both groups). CV at t50: Z113 MLP 12.4-264 vs
  transformer 2.1-18.4; Z59 MLP 17.9-81.8 vs transformer 1.9-18.5. MLP medians are higher (33.5 vs 7.7; 44.4 vs 7.8)
  but the ranges overlap. DESIGN FLAW (noticed after): at ~50% accuracy the mean margin is near 0 by construction, so
  CV = std / |mean| is dominated by a near-zero denominator (hence 260+); it is not a stable measure at t50. The
  uneven-margin explanation is therefore neither supported nor cleanly tested. Descriptive: CV at the END is lower in
  MLPs (0.05-0.13) than transformers (0.18-0.33), no overlap - MLP margins end nearly equal, as max-margin theory
  predicts for 1-hidden-layer networks (Morwani et al. 2024); the transformers' do not.

## 2026-12-02 - noticed in figures/trajectories.png panel (a) (visual audit; descriptive, no rule)
- Test pairs whose swap (b, a) was trained are "learned for good" at memorization only in part: the dotted curves jump
  to about 52-79% depending on seed (read off the figure, not computed), and the rest are learned for good only around
  grokking, together with the clean pairs. Seed differences in that share are not written up anywhere else. If it goes
  in the report: compute the exact shares from runs/zp113_tf_s*/trajectories.npz first.

## 2026-12-03 - "Where is b?" export (explore/export_viz.py "ab"; descriptive, no rule)
MLP runs, contributions of a and b to the hidden pre-activation, A[n] = W_a E_a[n], B[n] = W_b E_b[n] (512-d, same space).
- Mean cosine between A[n] and B[n] over numbers n (centered, full 512-d): about 0.00 at every checkpoint in every MLP run
  exported (range -0.06 to 0.08); size ratio |B| / |A| about 1.00 throughout.
- On axes fitted jointly to cos / sin of the run's strongest frequency, a's and b's angles agree for every n in the grokked
  MLPs (mean offset 0.1 deg and 0.4 deg, concentration 0.999), but this agreement is forced by fitting both to the same
  target and is not evidence; in the 80%-data no-weight-decay MLP they do not agree even there (concentration 0.09).
- Reading (untested): each neuron sees a and b through the same frequency at about equal strength (finding 124) with
  phases unrelated across neurons. A neuron-by-neuron phase check would test it.

## 2026-12-03 - (38) Do a and b enter each MLP neuron at equal strength with unrelated phases? (rule fixed BEFORE explore/phase_check.py was written or run; bar by Rhea, pop-up)
Runs zp113_mlp_s0-4, last checkpoint. A_j(n) = (W_a E_a[n])_j, B_j(n) = (W_b E_b[n])_j for neuron j. Tuned neuron: one
frequency k carries >= 50% of A_j's non-constant power (as in src/neuron_transitions.py). At that k, the Fourier
coefficients c_a = sum_n A_j(n) e^{-i w n}, c_b likewise (w = 2 pi k / 113): strength ratio |c_b| / |c_a|, phase difference
angle(c_a) - angle(c_b).
- (38) MET if, in >= 4 of 5 seeds, the median strength ratio over tuned neurons is within 0.9-1.1 AND the phase
  differences are spread out: concentration |mean over tuned neurons of e^{i (phase difference)}| < 0.2. If they cluster
  (>= 0.2), report where.
- Descriptive: number of tuned neurons; share of B_j's power at the same k.
- Results (Dec 3, notes/phase-check.md): (38) MET 5/5. Tuned neurons 447-498 of 512; median strength ratio
  0.999-1.000; B's power at the neuron's frequency 0.97-1.00 (median); phase-difference concentration 0.023-0.053.
  Descriptive, noticed after: the 30-degree histograms are not flat in every seed - s2 and s3 have peaks about 90 degrees
  apart (s2: 69 / 77 / 54 / 65 neurons in the 0, 90, 180, 270 degree bins vs 19-31 elsewhere). A 4-fold pattern
  cancels in the concentration statistic, so "unrelated phases" is right for the first harmonic but the phases may
  prefer multiples of 90 degrees in some seeds; not tested.

## 2026-12-03 - (39) Does the defect fall when the embedding becomes Fourier? (rule fixed BEFORE explore/check39_embed_fourier.py was written or run; bar chosen by Rhea, "Order + in-step")
Motivation: SDL project (separate; notes/open_search_rsa_holdout.md there) found the embedding's Fourier concentration
changes in step with the unembedding's (speed-of-change r = +0.88). Not shared code or runs; cited only.
Measures, every saved checkpoint: embedding key share E(t) = share of the token embedding's non-constant Fourier power
(freq 1..56) at the run's 5 key frequencies (defect.npz key_freqs), same formula as src/early_signals.py; for MLPs the
a-embedding (embed_a); b-embedding reported descriptively. Defect D(t) = defect_eq_test from defect.npz, E interpolated
onto D's steps. Onsets use explore/defect_lib30.onset (memorization = first checkpoint with train acc >= 99%; end =
median after test acc >= 99%), applied to -E for the rising curve.
- (39a) ORDER: E's 10% onset <= D's 10% onset.
- (39b) IN STEP: on D's steps from memorization to the first step with test acc >= 99%, both curves smoothed with a
  centered 5-point moving average, speed = np.gradient(curve, step); Pearson r(speed_E, speed_D) <= -0.7.
- (39) MET if (39a) AND (39b) hold in >= 4 of 5 seeds of zp113_mlp_s0-4. Fewer than 10 checkpoints in the (39b) window
  -> that seed counts as not met (too few points), and I say so.
- Transformers zp113_tf_s0-4 reported with the same code but EXPLORATORY: the 10% order there was already seen
  (notes/early-signals.md, old onset: E first in 4/5, s1 0.4k later).
- Descriptive: E onset - D onset in steps; r; b-embedding share for MLPs.

## 2026-12-03 - (40) Is the defect specific to addition mod p? Two new tasks (rule fixed BEFORE any run; tasks and bars chosen by Rhea)
Why (Rhea): the aim is a general tool for opening the black box, so the defect has to work beyond modular addition.
Setup for both: 1-layer transformer, 30% training pairs, lr 1e-3, wd 1, seeds 0-4, same code as zp113_tf except the
table; 40k steps (addition's slowest seed reached 50% at 28.4k of 30k, so 30k could cut a slow seed short).
- (40a) zp_mul: a * b mod 113 on 1..112 (the group Z_112, numbers in discrete-log order, not size order). Defect =
  equivariance defect twirled with zp_mul's own table (src/defect.py main_general; test pairs, template fitted on train).
  MET if in >= 4 of 5 seeds: held-out accuracy reaches 95%, AND the final defect <= 0.4, AND the defect's 10% onset
  (explore/defect_lib30.onset, frac 0.1) comes before t50. Rhea's prediction: same as addition (the defect follows the
  group, not the order of the inputs).
- (40b) zp_lin2: a + 2b mod 113. Not a group operation (not associative, not symmetric), but the output shifts by g + 2h
  when a shifts by g and b by h. Defect = the same formula with the "output-shift" twirl F[(a,b), s] = f(T(a,b) + s | a, b),
  which for addition equals the group twirl. Descriptive (no pass bar was chosen): does it reach 95% held-out, final
  defect, onset vs t50, and whether the embedding's top frequencies look Fourier (src/early_signals.py style key share).
  Reading if it groks with a falling defect: the method needs a known symmetry of the task, not specifically a group.
- Caveat written now: train.py's logged sym-defect column uses the group twirl and is not meaningful for zp_lin2; use
  defect.npz only.

## 2026-12-03 - (41) How exactly does the network follow the addition circuit? (rule fixed BEFORE explore/check41_circuit_fit.py was written or run; bar chosen by Rhea)
Runs zp113_tf_s0-4, last checkpoint, held-out pairs. Logits centered per pair. Fit, pooled over held-out pairs, by least
squares: logit(c | a, b) ~ sum over the 5 key frequencies k (defect.npz key_freqs) of
alpha_k cos(w_k (a + b - c)) + beta_k sin(w_k (a + b - c)), w_k = 2 pi k / 113.
R^2 = 1 - residual sum of squares / total sum of squares (of the centered logits).
- (41) MET if in >= 4 of 5 seeds: R^2 >= 0.6 AND every key frequency has alpha_k > 0 and |beta_k| / alpha_k <= 0.1.
- Already known before this rule (progress.npz, defect.npz): key-frequency share of logits 0.64-0.80; final defect
  0.22-0.39. The bar sits under the share so that it tests the exact cosine form, not just which frequencies.
- Descriptive: alpha_k (relative sizes across k), beta_k, R^2 per seed; R^2 on train pairs for comparison.

## 2026-12-03 - (42) Does writing numbers as digits flip the defect's lead? (rule fixed BEFORE seeds 1-4 are run; bar chosen by Rhea)
src/digit_model.py (restored from src/archive), a + b mod 100, 1 layer, d_model 128, 30% training pairs, lr 1e-3, wd 1.
Two tokenizations, seeds 0-4: digits (tens first, 10k steps) and whole-number tokens (30k steps), as in the Nov 11 runs.
The defect is computed during training (metrics.npz "defect", test pairs, template fitted on train). Onset =
explore/defect_lib30.onset, frac 0.1; t50 = first logged step with held-out accuracy > 0.5.
- (42) MET if, in >= 4 of 5 seeds, the digit model's defect onset is AFTER its t50, AND, in >= 4 of 5 seeds, the
  whole-number model's onset is BEFORE its t50.
- Seed 0 of both was seen before this rule (digits: t50 150, onset 1850; whole: t50 20481, onset 10841); seeds 1-4 are the test.
- Caveat written now: digits reach 50% within the first few logged steps, so "after t50" is easy to meet when t50 is tiny;
  also report the digit model's held-out accuracy when its defect starts falling.

## 2026-12-03 - (43) Where does the transformer's leftover defect come from? (rule fixed BEFORE explore/check43_paths.py was written or run; bar chosen by Rhea)
Hypothesis (Claude, from the MLP phase-averaging reading): in the transformer the residual stream carries a and b to the
output directly, and those non-MLP terms make the 22-39% final defect. No LayerNorm, so at the '=' position the logits
split exactly: L = L_eq + L_attn + L_mlp, where L_eq = W_U (embedding of '=' + its position) (same for every pair),
L_attn = W_U (attention output), L_mlp = W_U (MLP output). The twirled deviation dev = F - Fbar is linear in the logits,
so dev = dev_eq + dev_attn + dev_mlp, and the share of the defect carried by path X is
sum over held-out pairs <dev_X, dev> / sum ||dev||^2 (shares add to 1; template fitted on train pairs, logits centered per pair).
- (43) MET (hypothesis holds) if share_eq + share_attn >= 0.5 at the last checkpoint, in >= 4 of 5 of zp113_tf_s0-4.
- Descriptive: each share; defect of L_mlp alone; shares over training at every checkpoint (saved, not judged).
- Caveat written now: attention mixes a and b with pair-dependent weights, so L_attn is not purely "a alone or b alone".

## 2026-12-03 - (44) Can the newer onset replace common.onset? (rule fixed BEFORE explore/check44_onset.py was written or run; bar chosen by Rhea)
Old: src/common.onset (baseline = median over steps 500-3000; only steps > 3000 count). New: explore/defect_lib30.onset
(baseline = defect at the first checkpoint with train acc >= 99%; end = median after test acc >= 99%; only steps from that
checkpoint on). Both at frac 0.1 on defect_eq_test from defect.npz; metrics from metrics.npz.
- (44a) AGREE: on zp113_tf_s0-4, zp59_tf_s0-4, s5_mlp_s0-4 (old onset valid: these grok well after 3000), the two
  onsets are within 1,000 steps in >= 12 of 15.
- (44b) NOT STUCK: on zp113_mlp_s0-4 the new onset is later than the memorization checkpoint it starts from in >= 4 of 5.
- (44) SWITCH if (44a) AND (44b); otherwise keep the old function and flag onsets at the floor.
- Descriptive: both onsets and their difference per run; zp59_mlp_s0-4 as well.
- Results (Dec 3, notes/check44-onset.md): (44a) NOT met, 9/15 within 1k (Z113 transformers 5/5 within 0.3k; Z59
  transformers 3/4 with one run having no onset; S5 MLPs 1/5, the new onset 0.3-7.7k earlier). (44b) met 5/5 (new
  onsets 2.3-2.7k for Z113 MLPs vs old floor 3044). -> KEEP the old function; onset_floor() added to src/common.py and
  compare_runs.py now prints floor values as "<=X (floor)". Noticed after: s5_mlp_s2's old onset is also the floor (3044),
  and the two definitions disagree most on runs that memorize at step ~100 and then drift slowly (S5 MLPs), so "when the
  defect starts falling" depends on the baseline there; quote S5 MLP onsets with both definitions or not at all.
- Results (40), Dec 4 (Rhea's Mac runs; onsets computed on the VM from defect.npz / metrics.npz):
  (40a) zp_mul MET 4/5. Held-out 100% in 5/5; t50 15.9k-25.2k (addition: 9.7k-28.4k); defect 10% onset 3.3k-8.5k
  before t50 in 5/5; final defect 0.198 / 0.371 / 0.323 / 0.421 / 0.376 (s3 misses the 0.4 bar); certificate
  0.004-0.688. Expected afterwards (Dec 3 discussion, written after the rule but before the runs finished): with learned
  token embeddings, multiplication is addition mod 112 with the tokens renamed (discrete log), so this is a sanity check.
  (40b) zp_lin2 (a + 2b) did NOT generalize in any of 5 seeds in 40k steps: train 100%, held-out at most 0.7-0.9%
  (chance 0.9%), final defect 1.10, certificate 0.001. Corrects a claim made Dec 3 (by Claude) that a + 2b is also
  just a renaming: the transformer shares ONE embedding table between the a and b positions, so renaming b -> 2b
  while leaving a alone is not free for it (the MLP has separate embed_a / embed_b, where it would be free; not run).
  Also: held-out accuracy at memorization is 0.1-0.3% here vs 27-29% for addition and multiplication, consistent with
  the reading that addition's pre-grokking 28% comes from commutativity (swap-trained pairs), which a + 2b lacks.
  Untested: whether more steps, or the MLP, generalizes a + 2b.

## 2026-12-04 - (45) Does the MLP learn a + 2b, and does it pair frequency k (a) with 2k (b)? (rule fixed while runs zp113_lin2_mlp_s0-4 were training, BEFORE any of their results were seen; bars chosen by Rhea)
Why: (40b) the transformer never learned a + 2b; hypothesis (Claude, Dec 4): its single embedding table shared by the a
and b positions makes "b -> 2b" costly, while the MLP has separate embed_a / embed_b, where it is a free renaming.
Runs: src/train.py --group zp_lin2 --model mlp, 30% train, lr 1e-3, wd 1, 10k steps, seeds 0-4.
- (45a) MET if held-out accuracy reaches >= 95% in >= 4 of 5 seeds within 10k steps.
- (45b) Last checkpoint. Power spectrum of each centered embedding table (freq 1..56, as src/early_signals.py); top-5 of
  embed_a = K_a, top-5 of embed_b = K_b; fold(k) = min(k mod 113, 113 - k mod 113). Paired count = #{k in K_a : fold(2k) in K_b}.
  MET if, among the seeds that generalize, paired count >= 4 in >= 4 of 5 seeds (if fewer than 4 seeds generalize,
  (45b) cannot be met), AND in the addition MLPs zp113_mlp_s0-4 the same count is <= 1 in >= 4 of 5 (control).
- Descriptive: K_a, K_b per seed; for addition, |K_a & K_b| (expected 5, finding 124).
- Results (45), Dec 4 (notes/check45-lin2-mlp.md): (45a) NOT MET, 1/5 reach 95% (best held-out 0.81 / 0.58 / 0.99 /
  0.83 / 0.92). (45b) NOT MET by the rule (it needs 4 generalizing seeds); control met 5/5 (addition MLPs: a and b share
  all 5 top frequencies, k -> 2k pairs 0).
  Descriptive, outside the bars: all 5 MLP seeds pass 50% held-out (t50 8.0k-9.8k) and were still rising at the 10k
  cut, while the transformer stayed at chance for 40k steps. In every seed a's and b's top frequencies are disjoint
  (0 shared) and k -> 2k pairs are 5 / 4 / 5 / 3 / 4, i.e. >= 4 in 4/5 seeds regardless of accuracy. Final defect
  0.42-0.80, certificate 0.28-0.92. Noticed after: the 10k budget was chosen from addition MLPs (t50 ~3k) and was too
  short for a + 2b (t50 ~3x later). Reading: the frequency-doubling prediction holds; the shared-embedding explanation
  of the transformer failure is supported (the MLP moves off chance quickly) but not tested by a transformer with
  separate a / b tables.

## 2026-12-04 - (45L) Same test with a longer budget (rule fixed BEFORE runs zp113_lin2_mlp30k_s0-4 exist; Rhea: "add longer")
Reason: (45) used 10k steps, chosen from addition MLPs (t50 ~3k); a + 2b MLPs reached t50 at 8.0-9.8k and were still
rising at the cut. Rerun with 30k steps, everything else identical (seeds 0-4, 30% train, lr 1e-3, wd 1).
Bars unchanged from (45) (Rhea's): (45La) held-out >= 95% in >= 4 of 5; (45Lb) k -> 2k pairs >= 4 in >= 4 of 5
generalizing seeds, control as in (45). NOT blind: the 10k results (pairing 5/4/5/3/4, accuracy still rising) were
seen before this rule, so (45L) is a confirmation of the budget, not an independent test of the pairing.
- Results (45L), Dec 4 (notes/check45-zp113_lin2_mlp30k.md): (45La) MET 5/5 (held-out 100%; t50 8.1k-10.3k, 95% at
  9.7k-11.9k, so the 10k cut in (45) fell just before the 95% point). (45Lb) MET: k -> 2k pairs 5/5 in all 5 seeds, a and
  b share 0 frequencies; control 5/5. Final defect (output-shift twirl) 0.020-0.051, certificate 1.000 in 5/5, the same
  tight pattern as addition MLPs. Not blind (see rule). Overall: a + 2b is learned by the MLP (separate a / b tables)
  with b's frequencies exactly doubled, and not by the transformer (shared table) in 40k steps; a transformer with
  separate tables, the direct test of the shared-embedding reading, was not run.

## 2026-12-05 - Results of (39), (41), (42), (43) (Rhea's Mac; read from the notes/check*.md files)
- (39) NOT MET, 1/5. In step: yes in 5/5 MLP seeds (r = -0.91 to -0.97). Order: no in 4/5; the embedding's key share
  starts rising 0-485 steps AFTER the defect starts falling (s4 tie). Reading: in MLPs the embedding and the defect move
  together, with the embedding not ahead. Transformers (exploratory): embedding first in 5/5, by 1.1k-12.5k steps;
  in step in 4/5 (s1 r = -0.32).
- (41) NOT MET, 3/5. R^2 >= 0.6 in 5/5 (0.61-0.78 held-out; train within 0.01). Failures come from the weakest key
  frequency: s1 has a key frequency with alpha ~ 0 (freq 35; ratio 4.0), s3's 5th frequency has alpha 0.69 (ratio 0.12).
  Noticed after: for every frequency with alpha > 1, |beta|/alpha <= 0.1 in all seeds, so the cosine form holds where the
  circuit actually puts weight; "key frequency" (top 5 of the embedding) includes frequencies the logits barely use.
- (42) MET. Digits: defect onset after t50 in 5/5 (t50 = 150 in every seed; held-out accuracy at onset 0.94-1.00).
  Whole numbers: onset before t50 in 5/5, by 5.8k-10.0k steps. Caveat from the rule stands: digit t50 is the second
  logged step, so the digit models generalize before any defect movement can be seen.
- (43) NOT MET, 0/5: the hypothesis is refuted. The MLP path carries 94.5-98.7% of the held-out defect; '=' + attention
  carry 1.3-5.5%. The MLP path alone has defect 0.22-0.38, about equal to the total. So the transformer's leftover is in
  its MLP output, not in a direct a / b path. Untested reading: the transformer's MLP neurons read a residual stream
  in which attention has already mixed a and b, so the phase averaging seen in the MLP model (38) may not happen there.
- Race figure, MLP row (descriptive, Dec 5; figures/race.png): unlike the transformer, the MLP's "everything else" part
  (neurons minus their key-frequency part, src/ablate_leftover.key_mask) also answers held-out pairs: it peaks at
  97.5-100% in 5/5 seeds within the plotted window (to t50 + 6k) and keeps 100% train, while the key-only part climbs
  more slowly than the full network. CORRECTED Dec 5 (number check): by the end of training (100k steps) the rest-only
  held-out accuracy falls to 61% / 65% in s1 / s2 and stays at 98% in s0, s3, s4; key-only ends at 100% in 5/5. So the
  non-key part is cleaned up slowly and only in some seeds. So in the MLP the rule is not
  confined to the 5 key frequencies of a + b. Untested reading: ReLU creates harmonics and a/b-mixed components that
  also encode a + b. The "race against memorization" framing holds for the transformer only; figure retitled.

## 2026-12-05 - (45B) Blind confirmation of the a + 2b doubling on fresh seeds (rule fixed BEFORE runs zp113_lin2_mlp30k_s5-9 exist; Rhea chose this run)
Same setup and bars as (45L), seeds 5-9 (never run before, so no result for them has been seen):
- (45Ba) held-out >= 95% within 30k steps in >= 4 of 5.
- (45Bb) k -> 2k pairs >= 4 (of a's top-5, fold(2k) in b's top-5) in >= 4 of 5 generalizing seeds; control unchanged
  (addition MLPs s0-4, <= 1 pair in >= 4 of 5).
This is the pre-registered test of the doubling; (45L) stays reported as not blind.
- Results (45B), Dec 5 (notes/check45-zp113_lin2_mlp30k-s56789.md): MET. Held-out 100% in 5/5 (t50 7.7k-9.9k);
  k -> 2k pairs 5/5 in all 5 seeds (a and b share 0 frequencies, 1 in s7); control 5/5. Final defect 0.023-0.062,
  certificate 1.000 in 5/5. Pre-registered: the frequency doubling now holds blind in 5/5 fresh seeds.

## 2026-12-05 - (46) The proposal's Result 2, numerically: is the Markov bound non-vacuous? (rule fixed BEFORE explore/check46_markov.py was written or run; bar chosen by Rhea)
notes/bound.md theorem: test_err <= Pr[||delta||_2 >= M/2] <= B = 4 D / M^2 (+ 1 if M <= 0), where, per checkpoint,
logits centered per pair, F = twirled logits (src/defect.twirl_index), template fbar = mean of F over TRAIN pairs,
delta = F - fbar on HELD-OUT pairs, D = mean ||delta||^2 over held-out pairs, M = fbar(0) - max_{s != 0} fbar(s).
B is capped at 1 (a bound above 1 says nothing).
- (46) MET, separately per architecture, if at the last checkpoint B < 1 in >= 4 of 5 seeds (zp113_tf_s0-4; zp113_mlp_s0-4).
- Descriptive, per seed, last checkpoint and over training: B; the middle term Pr[||delta||_2 >= M/2]; the certificate
  bound 1 - certified (lemma, one-sided); actual held-out error; tightness = actual error / B.
- Known before this rule: certified (lemma) at the end is 0.01-0.53 for transformers and 1.00 for MLPs, so the
  certificate bound is 0.47-0.99 / 0.00; B is never tighter than the middle term.
- Results (46), Dec 6 (notes/check46-markov.md): NOT MET for both. Markov bound B = 1 (vacuous) in 5/5 transformers and
  4/5 MLPs (MLP s4: B = 0.805). Actual held-out error 0-0.0011 everywhere. Where the chain loses: the lemma certifies
  100% of MLP pairs and 1-53% of transformer pairs, but the middle step Pr[||delta||_2 >= M/2] is already 1.000 for all
  transformers and 0.18-0.73 for MLPs. So the loss is the step from the one-sided per-class condition to the l2 norm
  (delta spread over 112 wrong classes makes ||delta||_2 large even when no single wrong class comes close to the right
  one), not Markov itself. Reading for Result 2: a bound in terms of the (l2) defect alone is vacuous here; the useful
  guarantee is the per-pair one-sided certificate. Tightness ratio actual / B is ~0 throughout.

- (46b) Dec 15, DESCRIPTIVE / POST HOC (no rule before it ran; explore/check46b_markov_linf.py, notes/check46b-markov-linf.md):
  (i) check 46 re-verified: an independent twirl (direct indexing, not defect.twirl_index) reproduces err, certified, M and
  Pr[l2 >= M/2] at the last checkpoint of all 10 runs, and err <= 1 - certified <= Pr[l2 >= M/2] <= B holds at all 1,900
  saved checkpoints. (ii) Same chain with the l-infinity norm in place of l2 (bound.md's first inequality, then Markov):
  4 E||delta||_inf^2 / M^2 = 0.06-0.08 for the 5 Z113 MLPs (NON-vacuous; Pr[||delta||_inf >= M/2] = 0) but 7.0-75 for the
  5 transformers (Pr[||delta||_inf >= M/2] = 1.000: some wrong class deviates by >= M/2 on every held-out pair). So check
  46's reading is confirmed: the l2 step loses the bound for MLPs; for transformers even the two-sided per-class step
  does, and only the one-sided lemma (certified 1-53%) says anything.

## 2026-12-07 - (47) Data-fraction control: Z113 MLPs at 30% training data (rule fixed BEFORE runs zp113_mlp_f03_s0-4 exist; Rhea chose to run rather than state the confound)
Why: every transformer-vs-MLP comparison in the report also differs in training data (transformers 30%, main MLPs 40%).
Runs: src/train.py --group zp --p 113 --model mlp --train_frac 0.3 --wd 1 --lr 1e-3, seeds 0-4, 30k steps (40%-data
MLPs reach t50 at ~3k; 30% may be slower). Measures as in (28a): t50 = first step with held-out accuracy > 50%;
defect onset50 = explore/defect_lib30.onset at frac 0.5; certificate = certified_test at the last checkpoint.
- (47a) The MLP lag replicates at 30% data: defect onset50 comes AFTER t50 in >= 4 of 5 seeds.
- (47b) The tight certificate replicates: certified_test >= 0.95 at the last checkpoint in >= 4 of 5 seeds.
- (47) MET if both. If either fails, the 40%-vs-30% difference is part of the architecture story and must be reported.
- Descriptive: t50, onset10, lag in steps, final defect; a run that never reaches 50% counts as not met.
- Results (47), Dec 7 (zp113_mlp_f03_s0-4, computed on the VM from metrics.npz / defect.npz): MET. (47a) 5/5: defect
  onset50 after t50 by +0.5k to +2.0k (t50 8.4k-10.6k, about 3x later than at 40% data; onset10 leads t50 by 1.0k-2.2k,
  as at 40%). (47b) 5/5: certified 1.000; final defect 0.023-0.046. So the MLP lag and the tight certificate are
  properties of the architecture, not of the 40% data fraction. The report can still note that the main MLP runs use
  40% and cite these as the matched-data control.

## 2026-12-07 - Three closing runs (rules fixed BEFORE any of them is written or run; choices by Rhea)
- (48) Widened ablation mask, DESCRIPTIVE (Rhea: no bar). Why: in the race figure the MLP's "rest" (neurons minus the
  5-key-frequency part) still answers 61-98% of held-out pairs. Wide mask = all 2-D Fourier terms (s, t) with s, t in
  {0} or +-W, W = fold({k, 2k, 3k : k in key_freqs}) (harmonics from ReLU, and every mixed a/b term among them).
  Last checkpoint of zp113_mlp_s0-4 (transformers zp113_tf_s0-4 for comparison). Report held-out accuracy of
  key-only, rest-only (narrow mask, as before), wide-only and wide-rest; and the share of neuron variance in each.
  Correction to an earlier Claude claim: this needs neuron activations, so torch, not "numpy on existing files".
- (49) zp113_tf_s3 retrained to 40k steps (same seed and settings, new name zp113_tf_s3_40k), DESCRIPTIVE. Why: s3
  reaches 50% at 28.4k of 30k, so its "final" defect and certificate rest on ~2 checkpoints. Report: t50 (compare
  28.4k; hardware nondeterminism may shift it), defect and certificate at 30k and at 40k, mean over the last 10 checkpoints.
- (50) Necessity claim to 5 seeds: zp113_tf_outfourier1_s2-4 and zp113_tf_outrandom1_s2-4 (same flags as s0-1).
  Bar = the claim already in the report (finding 125 / necessity figure): MET if the Fourier output penalty never
  reaches 50% held-out in >= 4 of 5 seeds (s0-4) AND the random-direction control reaches 50% in >= 4 of 5.
  (48) caveat written before running: for zp113_tf_s0 the wide mask holds 14 of 56 frequencies and 841 of 12,769 2-D
  Fourier terms, vs 41 for the narrow mask, so part of any drop in "rest (wide)" is simply removing more. Read it next
  to the variance shares, which the script reports.
- Results (48), Dec 8 (notes/check48-wide-mask.md; descriptive): adding harmonics 2k, 3k and mixed terms does NOT
  confine the MLP's rule. Rest outside the wide mask still answers 97.8% / 8.4% / 32.7% / 83.6% / 96.5% of held-out
  pairs (s0-s4; narrow-mask rest 98.1 / 61.0 / 65.0 / 98.0 / 98.3%); wide mask holds 74-91% of neuron variance.
  Only s1 is largely explained. Transformers: rest is 1.2-4.8% under either mask; key part holds 94-97% of neuron
  variance (wide 98-99%). So the transformer's MLP rule sits in the key frequencies; the MLP model's rule is spread
  over many frequencies, beyond simple harmonics, in 4/5 seeds. Why stays open.
- Results (49), Dec 8: zp113_tf_s3_40k (retrained on Rhea's Mac): t50 25.2k (original run 28.4k: hardware
  nondeterminism), defect onset50 23.7k (lead 1.5k). After grokking it does NOT settle near the other seeds: over
  30k-40k (15 checkpoints) defect median 0.436 (range 0.370-0.483), certified median 0.075; last checkpoint 0.478 /
  0.059. Other seeds, median after t50 + 2k: defect 0.225-0.297, certified 0.14-0.61. Report: transformer final
  defect 0.22-0.44 using the 40k run for s3, and say s3 is the outlier (largest residue, near-vacuous certificate).
  The original 30k value (0.224 at the last checkpoint) was a low point of a noisy curve, not representative.
- Results (50), Dec 8: MET 5/5 and 5/5. Fourier output penalty (zp113_tf_outfourier1_s0-4): max held-out 26.5-28.5%,
  never 50%. Random-direction control (zp113_tf_outrandom1_s0-4): 100% held-out, t50 15.0k-20.9k (plain baseline
  9.7k-28.4k). The necessity claim now rests on 5 seeds per arm.

## Dec 9: figure and widget forms borrowed from the SDL project (Rhea: "borrow the type of table from sodl and also the animations")
Forms only (SDL scripts/blog_widgets.py and checkin Fig5); no SDL data or results are used. All DESCRIPTIVE, NOT BLIND:
the ordering they show was already seen in headline_tf_vs_mlp.png (check 36 / finding on defect lead and MLP lag).
- (51) Transition windows (src/transition_windows.py -> figures/transition_windows.png). Definitions fixed before drawing:
  runs zp113_tf_s0-4 and zp113_mlp_s0-4. Measures: held-out accuracy (metrics.npz test_acc), equivariance defect
  (defect.npz defect_eq_test), certified share of held-out pairs (defect.npz certified_test), memorizing neurons and
  frequencies in use (cleanup_timing.npz). Each measure's progress = (value - start) / (end - start), start = value at
  the first checkpoint >= 200 steps, end = median over the last 10% of checkpoints. Start / half / finish = first
  checkpoint where progress >= 0.1 / 0.5 / 0.9. Time = step / t50 (that run's 50% held-out step), as in SDL Fig2.
  A run whose measure never reaches a threshold gets an arrow to the right edge. No smoothing.
- (52) Widgets (explore/export_widgets.py, torch -> viz_data/<run>_widgets.npz; explore/explainers/build.py pages):
  answer table (every pair a,b: correct or not; held-out pairs also certified or not by the per-pair test, with
  fbar fitted on training pairs at that checkpoint, as src/certificates.py); embedding cloud (3-D, from the existing
  export_viz frames); two neurons' activation surfaces over all (a,b) (neurons chosen at the last checkpoint by fixed
  rules: largest outgoing-weight norm, largest mean activation; ties lowest index); run paths in 3-D (training loss,
  equivariance defect, held-out accuracy; 5 seeds per architecture). Runs zp113_tf_s0 and zp113_mlp_s0 for the
  per-pair pages. Checkpoints: 60 evenly spaced in index plus the checkpoints nearest t50.
- (51) amendment, Dec 9, made AFTER seeing the first table: seed 3 uses zp113_tf_s3_40k (check 49), because the 30k run
  ends 1.6k steps after its t50 and the "end = median of the last 10%" rule then reads a pre-plateau value (held-out
  accuracy "half" came out at 0.50 x t50, which is impossible for a run that passes 50% at t50). The neuron measures
  for s3_40k need cleanup_timing.npz, which explore/cleanup_timing.py (a check script with a fixed run list) does not
  make; those two transformer rows therefore show 4 seeds (s0, s1, s2, s4). State this in the caption.
- (51) Dec 9: explore/cleanup_timing.py now takes run names (writes only runs/<run>/cleanup_timing.npz, same
  computation; check 36's table untouched) so zp113_tf_s3_40k can get neuron data. transition_windows.py drops the
  4-seed caption line once that file exists.

## Dec 15: report Table 1 (descriptive; recomputed, no new runs)
- Definitions fixed for the report: t50 = common.grok_step; onsets = common.onset (10% and 50%; floor = first checkpoint
  after 3,000); final defect and certified share = medians over checkpoints after grokking (held-out accuracy >= 99%,
  common.after_grokking; changed Dec 16 from "at or after t50 + 2k", the rule check 49 used, so that Table 1 and every
  script use one window).
  Runs: zp113_tf_s0, s1, s2, s3_40k, s4; zp113_mlp_s0-4 (40%); zp113_mlp_f03_s0-4 (30%).
- Transformer: t50 9.7-25.2k (median 20.1k); onset10 -3.4 to -7.1k; onset50 -0.7 to -2.6k; final defect 0.23-0.41
  (median 0.27); certified 0.08-0.61 (median 0.46). MLP 40%: t50 2.9-3.2k; onset10 all at the 3,000 floor; onset50
  +0.9 to +1.6k; final defect 0.01-0.03; certified 1.00. MLP 30%: t50 8.4-10.6k; onset10 -2.3 to -3.4k; onset50 +0.2
  to +1.6k; final defect 0.07-0.10; certified 1.00.
- Dec 16, window changed to held-out accuracy >= 99% (Rhea): transformer final defect 0.27 [0.22, 0.41] (was 0.27
  [0.23, 0.41]), certified 0.47 [0.09, 0.62] (was 0.46 [0.08, 0.61]); MLP 30% final defect 0.06 [0.05, 0.10] (was 0.07
  [0.07, 0.10]); MLP 40% unchanged (0.03 [0.01, 0.03], certified 1.00). Per run, transformer s0 / s1 / s2 / s3_40k / s4:
  defect 0.224 / 0.239 / 0.295 / 0.406 / 0.266, certified 0.617 / 0.140 / 0.467 / 0.085 / 0.616. timeline_figures.py
  switched from "after the first >= 99% checkpoint" to the same window (s0 floor 0.224 either way).
- Note: check 47's numbers (onset50 +0.5 to +2.0k, onset10 leads by 1.0-2.2k) used explore/defect_lib30.onset (baseline
  = first checkpoint with train acc >= 99%), so they differ from the common.onset numbers above. Same direction, 5/5.
  The report uses common.onset everywhere.
- Dec 16 correction to the Dec 15 Table 1 entry: with common.onset_checked, zp113_mlp_s1 and s2 (40%) pass 50% held-out
  at 2,888 and 2,965 steps, inside the 500-3,000 baseline window, so their onsets are undefined ("early"); s0, s3, s4
  have 10% onsets at the 3,044 floor and 50% onsets +1.6, +1.1, +0.9k. Report Table 1 now gives the MLP 40% 50% onset
  as +1.1k [+0.9, +1.6] over 3 seeds and leans on the 30% control (t50 8.4-10.6k, no flags) for the MLP timing claim.

## 2026-12-16 - (53) Matched data: Z113 transformers at 40% training data (POST-FREEZE; rule fixed BEFORE runs zp113_tf40_s1-4 exist and BEFORE any onset is computed for zp113_tf40_s0; Rhea chose this run, pop-up)
- Why: the report's timing contrast compares transformers at 30% data with MLPs at 40%. Check 47 matched the MLP down to
  30%; this matches the transformer up to 40%, and shortens its plateau (s0 passed 50% at 6.1k, finding 46).
- Runs: zp113_tf40_s0 (trained Nov 9; only its t50, floor and certified share were looked at, finding 46) and new
  zp113_tf40_s1-s4, same command (--train_frac 0.4 --steps 30000). Analysis: explore/check53_tf40.py.
- Measures, the same definitions as report Table 1: t50 = common.grok_step; onsets = common.onset_checked at 10% and
  50% on defect_eq_test ("early"/"floor" flags reported, never counted as measurements); final defect and certified
  share = medians over checkpoints with held-out accuracy >= 99% (common.after_grokking).
- Rule: the transformer lead holds at matched data if the 10% onset comes before t50 in >= 4 of 5 runs AND the 50%
  onset comes at or before t50 in >= 3 of 5 runs. Not met if the 50% onset comes after t50 in >= 3 of 5 runs (the MLP
  pattern). Inconclusive if >= 2 runs have flagged or missing onsets, or fewer than 4 runs pass 50% held-out.
- Descriptive only (no rule): final defect and certified share vs the 30% transformers (0.27 / 0.47 medians).

- Result of (53), Dec 16 (explore/check53_tf40.py -> notes/check53-tf40.md): **MET**. 10% onset before t50 in 4/4
  measured runs (s1 at the 3,000 floor, flagged, not counted); 50% onset at or before t50 in 5/5 (-1.0, -0.7, -0.2,
  -0.8, -0.9k); all 5 pass 50% held-out (t50 4.5-9.5k, median 6.8k). Descriptive: final defect 0.13-0.25 (median 0.20),
  certified 0.09-0.80 (median 0.60), vs 0.27 / 0.47 at 30% data and 0.03 / 1.00 for the 40% MLPs. So at matched data the
  transformer still leads and the MLP still lags; the transformer's floor stays well above the MLP's.

## 2026-12-17 - (54) Why does the transformer's certified share decline after grokking: smaller margin or larger deviations? (POST HOC, exploratory; asked by a Dec 17 review; rule written by Claude BEFORE explore/check54_cert_decline.py was run; Rhea said yes)
Runs: TF_SEEDS (zp113_tf_s0, s1, s2, s3_40k, s4). Window: checkpoints after grokking (common.after_grokking, held-out
accuracy >= 99%). At each checkpoint, with the shared pattern fit on training pairs as in src/defect.py:
  M     = the shared pattern's margin, Fbar(0) - max_{s != 0} Fbar(s)
  g_ab  = max_{s != 0} delta_ab(s) - delta_ab(0) for each held-out pair (certified iff g_ab < M, Lemma 1)
  G     = median of g_ab over held-out pairs
Peak = the window checkpoint with the highest certified share; end = the last checkpoint.
Certification depends on g / M, so log(G/M) rises from peak to end by dlogG - dlogM. Per seed:
  margin-driven     if -dlogM is at least 2/3 of that rise
  deviation-driven  if  dlogG is at least 2/3 of that rise
  both              otherwise (or if the rise is <= 0, report "no rise").
Descriptive only, no pass bar: report the category per seed and the counts. The report may state the majority category
only as post hoc, with the counts.

## 2026-12-17 - S5 MLP output defect (descriptive, from existing files; explore/s5_mlp_summary.py)
s5_mlp_s0-4, medians after grokking: held-out defect 0.012 / 0.009 / 0.019 / 0.013 / 0.005; certified share 1.00 in 5/5;
final held-out accuracy 1.000 in 5/5. (The left/right numbers 0.00-0.06 / 0.00-0.07 in the Discussion to-do are the
EMBEDDING's one-sided linear action, 3 seeds after the Nov 24 freeze, a different measure.)
- Result of (54), Dec 17 (explore/check54_cert_decline.py -> notes/check54-cert-decline.md, run by Rhea): deviation-driven
  4/5 (s0, s2, s3_40k, s4), both 1/5 (s1). The margin M does not shrink in 3/5 (it grows: s0 12.8->20.7, s2 12.3->22.1,
  s3 11.7->16.8) and shrinks only slightly in 2/5 (s1 -0.20, s4 -0.10 in log); the median deviation g grows in 5/5
  (dlogG +0.38 to +0.82). So the post-grokking decline is held-out pairs drifting away from the shared pattern faster than
  the margin grows, not weight decay shrinking the margin. Post hoc.
- Dec 17 correction to (53): the 40% transformers' certified share ranges 0.08-0.80, not 0.09-0.80 (s4 = 0.0849, which
  rounds to 0.08). Found by explore/verify_table2.py, which recomputes every Table 2 cell from the run files; after the
  fix all cells match.

## 2026-12-17 - Seed 3 sensitivity of the 30%-data transformer column (descriptive; explore/seed3_sensitivity.py)
As reported (s3 = 40k retrain): t50 20.1k, 10% onset -5.0k, 50% onset -1.2k, final defect 0.27, certified 0.47 [0.09, 0.62].
Without seed 3: 16.7k, -5.2k, -0.95k, 0.25, certified 0.54 [0.14, 0.62]. With the original 30k run of seed 3 (only 2
checkpoints after grokking): 20.1k, -4.3k, -1.0k, 0.24, 0.47 [0.14, 0.62]. Every version: the defect leads in 5/5 (or 4/4)
seeds and the certified share stays far below the MLP's 1.00, so no headline depends on seed 3.

## 2026-12-17 - (55) Side by side with Hwang & Park's commutativity violation (POST HOC, exploratory; asked by a Dec 17 review; rule written by Claude BEFORE explore/check55_commutativity.py was run; Rhea said yes)
Measure (a version of Hwang & Park's Sec. 6.1 violation; their exact formula is in their Appendix A, not read verbatim):
  C = mean over held-out pairs (a, b) of the symmetric KL divergence between softmax f(.|a,b) and softmax f(.|b,a).
Runs: TF_SEEDS, zp113_mlp_s0-4, zp113_mlp_f03_s0-4. Per run: C's 10% and 50% onsets relative to t50 with
common.onset_checked (same definitions as Table 2), next to the defect's.
Descriptive only, no pass bar. Report per setting: how often C's onset comes before the defect's, and the median gap.
Expected from the algebra (zero defect implies zero commutativity violation on Z_p, not the reverse): C can fall earlier
than the defect; if it does in the transformer, the defect is the stricter but later signal.

## 2026-12-17 - Averaged bound over the Table 2 window (descriptive; explore/markov_window.py, reads markov.npz)
Median of B over checkpoints after grokking: 1.000 (capped) for all 5 transformers (30k runs; no markov.npz for the 40k
retrain) and MLP s0-s3; MLP s4 0.895 -> 0.89 (0.8055 -> 0.81 at the last checkpoint). Same conclusion as at the last checkpoint.
- Result of (55), Dec 17 (explore/check55_commutativity.py -> notes/check55-commutativity.md, run by Rhea). Transformer
  (30%): the defect starts falling before the commutativity violation C in 5/5 (10% onset, median 3.1k earlier) and is
  half done first in 5/5; C's 50% onset is at or just before t50 (-0.50k to 0.00k). MLPs: C falls with or before the
  defect; C's 50% onset is at or before t50 in all 8 measurable runs (30%: -0.56k to -0.88k; 40%: -0.08k to 0.00k)
  while the defect's comes after (+0.16k to +1.63k). So in MLPs commutativity is in place by the time accuracy rises and
  only the full shift symmetry lags; in transformers the defect is the earlier of the two. Post hoc.
