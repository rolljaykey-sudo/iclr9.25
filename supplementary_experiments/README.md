# OnePass V3 supplementary experiments

[Paired effects (PDF)](p0_effects.pdf) · [MAE decomposition (PDF)](mae_identity.pdf) · [Scores](metrics.csv) · [Paired intervals](comparisons.csv) · [Polarity lock](#polarity-lock-and-text-recalibration) · [Verification](#verification) · [Offline intervals](#verify-the-intervals-offline)

**Does access to audio and video improve on an independently trained text model?** On CH-SIMS, full V3 lowers test MAE by 0.03622 with Qwen2.5-7B and 0.05499 with Llama-2-7B. On MOSI, both intervals include zero. The single fused TAV control gives a different answer. V3 beats that control in all four matched settings, including both MOSI runs.

**Do the extra outputs help?** The clearest gain over two-output supervision occurs for Llama on CH-SIMS. In this case V3 actually cancels *less* error. A larger drop in the weighted error of its predictions accounts for the net improvement. The other three matched settings do not establish a benefit over two-output supervision.

## Models and comparisons

The four outputs use text (T), text and audio (TA), text and vision (TV), or all three modalities (TAV). The independent baseline **T** and V3's own **internal_T** answer different questions.

| Model | Training | Evaluation |
| --- | --- | --- |
| T | Separate text-only fit with its own epoch selection, transcripts and the main sentiment target | Calibrated text prediction |
| B1 | Single TAV prediction | Calibrated TAV prediction |
| A | Original layout, supervise only T and TAV | Calibrated mixture of T and TAV |
| B | Same checkpoint as C, trained on all four outputs | Refit the same two-output rule as A |
| C | Full OnePass V3 | Calibrated T, TA, TV and TAV with static convex weights for each input availability pattern |
| internal_T | Same checkpoint as C | Separately calibrated text output alone |

A preserves the TAV loss coefficient and normalization. Its soft minimum has one term. A and B use their own calibrated text fallback if audio or vision is missing. A retains the full sequence layout, so it cannot measure speed savings from a shorter sequence.

- **T − C** measures the net change from an independent text system to V3, including all training and readout changes. **B1 − C** compares two multimodal designs.
- **A − B** changes auxiliary training while retaining the two-output evaluation rule. The fitted calibration parameters may differ. A fixed-parameter check appears below.
- **B − C** changes the available readouts and their calibration on the same checkpoint. **A − C** combines both steps.

## Test MAE

Lower MAE is better. Positive differences favor the model on the right. Differences use full-precision values before rounding. A dash indicates a control outside the experiment plan.

| Backbone | Dataset | T | B1 | A | B | C | internal_T | T − C [95% CI] |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Qwen2.5-7B | MOSI | 0.53044 | 0.55696 | 0.52851 | 0.52724 | 0.53021 | 0.53537 | +0.00022 [−0.00895, +0.01026] |
| Llama-2-7B | MOSI | 0.55473 | 0.57523 | 0.54371 | 0.54415 | 0.54738 | 0.55324 | +0.00734 [−0.00376, +0.01922] |
| Qwen2.5-7B | CH-SIMS | 0.35684 | 0.34894 | 0.32952 | 0.32752 | 0.32062 | 0.35852 | +0.03622 [+0.01407, +0.05722] |
| Llama-2-7B | CH-SIMS | 0.42574 | 0.39564 | 0.41090 | 0.38617 | 0.37075 | 0.42834 | +0.05499 [+0.02791, +0.08079] |
| Qwen2.5-7B | MOSEI | 0.47105 | — | — | 0.46187 | 0.46000 | 0.47020 | +0.01106 [+0.00614, +0.01569] |
| Qwen2.5-7B | CH-SIMS v2 | 0.29487 | — | — | 0.24461 | 0.24152 | 0.29529 | +0.05336 [+0.03733, +0.07021] |

![Paired test MAE changes for five contrasts on MOSI and CH-SIMS](p0_effects.png)

Qwen also improves over T on MOSEI and CH-SIMS v2. Only MOSI and CH-SIMS have both backbones and the full control set. On Qwen MOSI the restricted readout B slightly outperforms C, with B − C of −0.00298 [−0.00557, −0.00022]. The results do not justify requiring all four outputs for every task.

## Where the MAE gain comes from

For one clip and one seed, let $p_j$ be the calibrated prediction of output $j$, $y$ the target, and $w_j$ its deployed weight. Assume $w_j \geq 0$ and $\sum_j w_j=1$. Write $e_j=p_j-y$ and $[x]_+=\max(x,0)$. The positive and negative error masses are

$$
P=\sum_j w_j [e_j]_+,\qquad N=\sum_j w_j [-e_j]_+ .
$$

Define the weighted absolute error $Q=P+N=\sum_j w_j |e_j|$ and the amount canceled $J=2\min(P,N)$. Then

$$
\left|\sum_j w_j p_j-y\right|=|P-N|=P+N-2\min(P,N)=Q-J .
$$

For equally weighted errors of +0.4 and −0.2, $Q=0.30$ and $J=0.20$, leaving 0.10 absolute error. Change the second error to +0.2 and $Q$ stays at 0.30 while $J$ falls to zero. Cancellation requires positively weighted predictions on **both sides of the target**. It is bounded by $0\leq J\leq Q$ and is always zero for a single prediction.

Averaging over matched clips and seeds gives an exact accounting of any change from X to Y.

$$
\mathrm{MAE}_X-\mathrm{MAE}_Y
=\underbrace{\mathbb{E}[Q_X-Q_Y]}_{\Delta Q}
+\underbrace{\mathbb{E}[J_Y-J_X]}_{\Delta J}.
$$

Positive ΔQ means lower weighted error. Positive ΔJ means more cancellation. Q depends on prediction quality, calibration and mixture weights. A positive ΔJ against a single prediction is possible for any mixture and alone cannot establish modality-specific complementarity. This diagnostic describes the measured loss and does not identify causal pathways. Point estimates add before rounding. Each interval uses the same paired draws. The lower and upper limits do not generally add.

| Backbone | Dataset | Change | ΔQ | ΔJ | MAE reduction [95% CI] |
| --- | --- | --- | ---: | ---: | ---: |
| Qwen2.5-7B | MOSI | T → C | −0.01793 | +0.01816 | +0.00022 [−0.00895, +0.01026] |
| Llama-2-7B | MOSI | T → C | −0.00808 | +0.01542 | +0.00734 [−0.00376, +0.01922] |
| Qwen2.5-7B | CH-SIMS | T → C | +0.01938 | +0.01684 | +0.03622 [+0.01407, +0.05722] |
| Llama-2-7B | CH-SIMS | T → C | +0.04390 | +0.01109 | +0.05499 [+0.02791, +0.08079] |
| Qwen2.5-7B | MOSEI | T → C | +0.00103 | +0.01002 | +0.01106 [+0.00614, +0.01569] |
| Qwen2.5-7B | CH-SIMS v2 | T → C | +0.04131 | +0.01205 | +0.05336 [+0.03733, +0.07021] |
| Qwen2.5-7B | MOSI | A → C | −0.00427 | +0.00257 | −0.00170 [−0.00589, +0.00254] |
| Llama-2-7B | MOSI | A → C | −0.00224 | −0.00143 | −0.00367 [−0.00800, +0.00011] |
| Qwen2.5-7B | CH-SIMS | A → C | +0.00620 | +0.00271 | +0.00890 [−0.00336, +0.02007] |
| Llama-2-7B | CH-SIMS | A → C | +0.05007 | −0.00992 | +0.04015 [+0.02594, +0.05602] |
| Llama-2-7B | CH-SIMS | A → B | +0.03015 | −0.00542 | +0.02473 [+0.01371, +0.03608] |
| Llama-2-7B | CH-SIMS | B → C | +0.01992 | −0.00449 | +0.01542 [+0.00736, +0.02402] |

![Weighted error reduction, extra cancellation and net MAE reduction with paired intervals](mae_identity.png)

**MOSI with Qwen.** The increase in weighted error almost exactly offsets the cancellation benefit. A small net effect can hide two large opposing changes. On MOSEI the weighted-error change is small (ΔQ of +0.00103 [−0.00380, +0.00561]) and most of the measured gain coincides with cancellation.

**CH-SIMS with Llama.** For A → C, ΔQ is +0.05007 [+0.03605, +0.06437] and ΔJ is −0.00992 [−0.01444, −0.00519]. Both A → B and B → C lower MAE despite less cancellation. Validation shows the same direction for A → C (ΔQ +0.03253, ΔJ −0.00921, net +0.02332). With both sensors present, C assigns weights of 0.0099, 0, 0.5721 and 0.4180 to T, TA, TV and TAV. Zero weight for TA at inference leaves open whether supervising TA helps training.

### Can recalibration explain A → B?

As a post-hoc check, we apply the *same* two-output parameters to both A and B, first using A's fitted parameters, then B's. Each check fixes the temperatures, scalar/median mixing coefficient and TAV weight without refitting. We use clips with both sensors available to avoid the text fallback (685/686 on MOSI and 457/457 on CH-SIMS).

| Test MAE reduction A → B | A's parameters [95% CI] | B's parameters [95% CI] |
| --- | ---: | ---: |
| Qwen · MOSI | +0.00064 [−0.00284, +0.00382] | +0.00122 [−0.00303, +0.00516] |
| Llama · MOSI | −0.00083 [−0.00368, +0.00189] | −0.00084 [−0.00369, +0.00189] |
| Qwen · CH-SIMS | +0.00072 [−0.00709, +0.00832] | −0.00102 [−0.01103, +0.00847] |
| Llama · CH-SIMS | +0.02174 [+0.01191, +0.03234] | +0.02769 [+0.01680, +0.03925] |

The Llama CH-SIMS gain persists with either shared readout. This supports a contribution from the training change in that setting. It leaves the individual roles of TA and TV unresolved. [Fixed-readout results](fixed_readouts.csv) · [Fitted parameters](readout_parameters.json)

### Why the earlier control matters

We also decomposed the [earlier Qwen ablations](../outputs_p0v3/comparisons.csv). B3 has four full-input queries. B4 retains a text output alongside three full-input queries. Both are mixtures and can already cancel errors.

| Test change | ΔQ | ΔJ [95% CI] | MAE reduction [95% CI] |
| --- | ---: | ---: | ---: |
| CH-SIMS · B3 → V3 | +0.00231 | +0.01579 [+0.01228, +0.01906] | +0.01809 [+0.00209, +0.03333] |
| CH-SIMS · B4 → V3 | +0.01614 | +0.00031 [−0.00275, +0.00313] | +0.01644 [+0.00347, +0.02927] |
| MOSI · B4 → V3 | −0.00408 | +0.00474 [+0.00260, +0.00695] | +0.00066 [−0.00480, +0.00578] |

On CH-SIMS the [mean pairwise correlation of absolute errors](../outputs_p0v3/error_correlations.csv) falls from 0.785 for B4 to 0.674 for V3. The change in cancellation is only +0.00031. Absolute-error correlation discards the signs needed to measure cancellation. Conversely, on MOSI extra cancellation coexists with little net gain. Even on CH-SIMS, the attribution changes substantially when the starting model includes a text output.

[Earlier component means](prior_risks.csv) · [Earlier paired contrasts and calibration checks](prior_contrasts.csv). In these two files, weighted_loss is Q, cancellation is J, weighted_advantage is ΔQ and gain is the total reduction. The equal-weight comparisons distinguish raw scalar averaging, calibrated averaging and learned weighting.

## Protocol and scope

- We freeze the Qwen2.5-7B and Llama-2-7B base models and train the applicable adapters and prediction modules. Llama uses its own tokenizer, beginning-of-sequence token and rotary frequencies. Its last four layers use dedicated adapters and refresh starts at layer 16 (zero-based). The replay limit is 32 tokens. Tokenization differs, so the primary comparisons are within each backbone.
- We fit calibration using out-of-fold predictions from five source-grouped training folds and lock it before validation and test scoring. The six independent T runs and two new Llama V3 runs each use five inner selection fits, five out-of-fold refits and three deployment fits. The four A and two new B1 runs reuse the corresponding V3 epoch budgets and each need eight fits. This totals **152 new fits and 14 assessments**. Qwen V3 and Qwen B1 reuse archived runs. B requires no extra model training.
- Scores are mean absolute errors on each dataset's native scale (MOSI and MOSEI from −3 to 3, CH-SIMS and CH-SIMS v2 from −1 to 1). We average paired **loss differences** across deployment seeds 1111, 2222 and 3333 for each clip. We then resample source video groups with replacement 5,000 times (seed 20261213), retaining all clips of each sampled group. Intervals are the 2.5th and 97.5th percentiles of clip-weighted estimates. The standard deviations in the score tables describe variation across seeds.
- Intervals condition on these checkpoints and are unadjusted across comparisons. Earlier Qwen test findings informed the follow-up questions. Treat these analyses as exploratory. An interval spanning zero does not establish equivalence.
- The [split audit](splits.csv) groups by the prefix of the clip ID before the delimiter `$_$`. No full test clip ID occurs in training. Test source groups overlap with training for 59/59 groups on CH-SIMS and 127/142 on CH-SIMS v2, compared with zero on MOSI and MOSEI. The Chinese benchmark results therefore do not establish generalization to entirely unseen sources. A shared prefix alone cannot determine speaker identity or label leakage.

## Verification

From the repository root, run the first checker with Python 3.10 or later and the standard library.

~~~bash
python3 -B supplementary_experiments/check_release.py
~~~

The checker validates the [protocol](protocol.json), four source tables, [fit and assessment records](receipts.json) and [recorded hashes](verified.json). It cross-checks score differences, component means, readout weights and the earlier test contrasts. See [progress](progress.csv) and [epoch selection](selection.csv) for fit counts and budgets.

- [metrics.csv](metrics.csv) and [comparisons.csv](comparisons.csv) contain validation and test results. The raw variants omit histogram blending. C_raw retains the learned weights and C_equal averages the calibrated outputs equally.
- [mae_components.csv](mae_components.csv) gives per-seed means of Q, J and MAE. The cancellation rate is the fraction of clips with J above 1e−12. [mae_contrasts.csv](mae_contrasts.csv) gives both terms and the total with paired intervals.
- [plot_p0.py](plot_p0.py) and [plot_identity.py](plot_identity.py) redraw the figures from public tables using Matplotlib.

This is an aggregate results release. The anonymous source sums below support offline interval verification. Rebuilding those sums from individual clips requires the original prediction archives and calibration files, which are excluded along with data and checkpoints. With the original run tree available, [decompose.py](decompose.py) and [check_readouts.py](check_readouts.py) regenerate the new diagnostic tables using NumPy and SciPy. The project directory must contain `outputs_acl_p0` and `outputs_stage3_v3`.

~~~bash
python3 supplementary_experiments/decompose.py /path/to/project --out /path/to/recomputed
python3 supplementary_experiments/check_readouts.py /path/to/project --out /path/to/recomputed
~~~

## Polarity lock and text recalibration

**How much can C gain while keeping the sign of a text prediction?** For an anchor t we set `C_locked = sign(t) × abs(C)`. The lock uses no labels and returns zero when t is exactly zero. We run it separately with the independent T and with internal_T. For every clip and seed, the MAE reduction from t to C equals the sum of the reduction from t to C_locked and the reduction from C_locked to C. This is a decomposition along one specified path. The first step still uses the multimodal prediction and can reflect differences in training as well as input information.

The [score table](polarity_lock_metrics.csv) gives native-scale MAE, sample SD, seed scores and fitted slopes. The [paired differences](polarity_lock_contrasts.csv) are left MAE minus right MAE. A positive value favors the model on the right. The table below uses independent T on test. Brackets give 95% paired source bootstrap intervals.

| Backbone | Dataset | T − C | T − locked [95% CI] | Retained | αT − locked [95% CI] | Isotonic − locked [95% CI] |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| Qwen | MOSI | +0.00022 | −0.00015 [−0.00858, +0.00922] | — | +0.00338 [−0.01204, +0.02024] | +0.00296 [−0.00918, +0.01642] |
| Llama | MOSI | +0.00734 | +0.00502 [−0.00525, +0.01592] | — | +0.00948 [−0.00939, +0.02927] | +0.02005 [+0.00453, +0.03658] |
| Qwen | MOSEI | +0.01106 | +0.01020 [+0.00564, +0.01464] | 92.24% | +0.00984 [+0.00500, +0.01437] | +0.03032 [+0.02469, +0.03596] |
| Qwen | CH-SIMS | +0.03622 | +0.02370 [+0.00711, +0.04016] | 65.44% | +0.01993 [+0.00154, +0.03757] | +0.04633 [+0.02060, +0.07017] |
| Llama | CH-SIMS | +0.05499 | +0.02972 [+0.00844, +0.05039] | 54.04% | +0.02900 [+0.00591, +0.05056] | +0.05957 [+0.03817, +0.07793] |
| Qwen | CH-SIMS v2 | +0.05336 | +0.03496 [+0.02561, +0.04476] | 65.51% | +0.03457 [+0.02525, +0.04434] | +0.04870 [+0.03837, +0.05887] |

For the four settings outside MOSI, the locked prediction improves on T and both fitted controls. **MOSEI and CH-SIMS differ in the remaining gain from changing signs.** The MOSEI interval for locked − C includes zero (+0.00086 [−0.00011, +0.00188]). The CH-SIMS intervals exclude zero on both Qwen (+0.01252 [+0.00270, +0.02292]) and Llama (+0.02527 [+0.00968, +0.04032]). Neither MOSI run establishes an overall gain over T.

- **Retained gain** divides the mean reduction from the anchor to C_locked by the mean reduction from the anchor to C. The ratio repeats across contrasts for the same anchor. It can be negative or exceed one and is blank for a zero denominator. We omit MOSI percentages above because both total-gain intervals include zero. The CSV keeps the estimates.
- **Linear control** fits a nonnegative slope for each anchor and deployment seed on validation. The MAE minimizer is the first weighted median of y/t with weights abs(t), excluding zeros of t and flooring the result at zero. We use zero if all t are zero. `lin_scale` keeps the unbounded predictions. `lin_scale_clipped` clips the same fit to [−1, 1] on the Chinese datasets and otherwise repeats the linear predictions. The clipped control minus locked is +0.01936 on Qwen CH-SIMS, +0.02891 on Llama CH-SIMS and +0.03457 on Qwen CH-SIMS v2.
- **Isotonic control** fits a nondecreasing L2 regression of abs(y) on abs(t) for each anchor and seed on validation. Predictions use the text sign, native magnitude bounds and endpoint values beyond the fitted input range. Both controls are frozen before test evaluation. Validation scores for these controls are in-sample. These comparisons address the two fitted calibration rules. They cannot exclude every possible text-only transformation.
- **Historical anchor**. Earlier Qwen calculations used `head_T` under the four-head calibration. The new `internal_T` uses the separately calibrated `text` array, as in [metrics.csv](metrics.csv). In MOSEI, CH-SIMS and CH-SIMS v2 order, the retained percentages are 96.73%, 65.28%, 67.54% for `head_T` and 95.81%, 67.56%, 67.01% for `internal_T`. The recomputation prints both for comparison.

### CH-SIMS v2 source overlap

We reconstruct the training source set from all five out-of-fold partitions, verify membership counts against [splits.csv](splits.csv), and keep the original validation fits for every test subset. [Subset results](simsv2_unseen_sources.csv) include both anchors, model MAEs and the ΔQ and ΔJ components of T − C and B − C. Here locked uses independent T.

| Training prefix overlap | Sources | Clips | T − C [95% CI] | T − locked [95% CI] | B − C [95% CI] |
| --- | ---: | ---: | ---: | ---: | ---: |
| Unseen | 15 | 190 | +0.08725 [+0.03548, +0.16012] | +0.04685 [+0.02233, +0.07706] | −0.00324 [−0.01447, +0.00808] |
| Seen | 127 | 844 | +0.04573 [+0.03157, +0.06050] | +0.03228 [+0.02250, +0.04225] | +0.00452 [+0.00019, +0.00889] |
| All | 142 | 1034 | +0.05336 [+0.03733, +0.07021] | +0.03496 [+0.02561, +0.04476] | +0.00309 [−0.00104, +0.00733] |

Among the 15 unseen sources, T, locked and C have MAEs of 0.36307, 0.31622 and 0.27582. The locked prediction retains 53.7% of the reduction and beats αT by 0.04494 [0.02062, 0.07522]. Allowing C to change the sign contributes another 0.04040 [0.00567, 0.08650]. The total reduction decomposes into ΔQ of +0.06480 and ΔJ of +0.02244, up to rounding. The gain over independent text persists on this subset. The B − C interval spans zero, so the subset alone provides no clear evidence for a four-output readout advantage. With just 15 source groups, the estimate is sensitive to which groups are sampled. No difference between the two subsets was tested.

### Oracle headroom

[Oracle utilization](oracle_utilization.csv) covers validation and test for all six settings. We use the calibrated outputs of the same V3 checkpoint. The strict two-head oracle minimizes absolute error over T and TAV when both audio and vision are available and defaults to T otherwise. The four-head oracle chooses among T and all feasible TA, TV and TAV outputs. Both oracles use labels and serve only as diagnostics.

- `extra_oracle_headroom` is two-head minus four-head oracle MAE. `utilization_ratio` divides the signed MAE gain B − C by this gap. B has its own two-head calibration, so the ratio is descriptive and can fall outside [0, 1]. On Llama CH-SIMS the ratio is 32.1%, with B − C of +0.01542 [+0.00736, +0.02402]. Both MOSI ratios are negative.
- `lo` and `hi` bracket B − C. The headroom columns bracket the oracle gap. `positive_clip_rate` is the fraction of clips where the three-seed mean loss of B exceeds C's. `oracle_improved_clip_rate` uses the same convention for the oracle gap with a threshold of 1e−10.
- The [archived summary](../outputs_stage3_v3/test_summary.md) allowed the TAV slot to use the remaining modalities on incomplete clips. We keep this convention in `Oracle_2_hard_archived_rule`, with separate headroom and utilization columns. The script checks the archived two-head and four-head losses against every saved Qwen clip and seed on both splits and matches all four test summaries at their published precision. Switching to the strict rule changes Qwen two-head test MAE from 0.42065 to 0.42069 on MOSI (1 incomplete clip) and from 0.37971 to 0.38045 on MOSEI (60 incomplete clips). Both Chinese datasets and all four-head results agree under both rules. Llama MOSI also changes from 0.42481 to 0.42495.

### Verify the intervals offline

[video_aggregates.csv](video_aggregates.csv) contains 1,556 rows. Each `video_idx` is a zero-based integer in sorted prefix order within one backbone, dataset and split. Each row records a training overlap flag and a clip count. Each sum first averages a quantity across the three seeds per clip and then adds those values across the source. Single predictions use Q = MAE and J = 0. Empty A and B1 fields indicate unavailable controls. Suffixes `_T` and `_intT` identify the independent and internal anchors. Additional MAE sums cover the raw and oracle comparisons. The table excludes source names, clip IDs, URLs, text, features and individual predictions.

Run both commands from the repository root. The [second checker](check_video_aggregates.py) uses only NumPy and the standard library. It checks the recorded source hashes, reconstructs 144 MAE means, and repeats 5,000 whole-source draws with seed 20261213, dividing by the number of clips drawn each time. It verifies 555 intervals at absolute tolerance 1e−10 and zero relative tolerance across comparisons (84), MAE components and totals (216), polarity controls (144), source subsets (87) and oracles (24). The anonymous sums support these aggregate checks. They cannot recover per-clip signs, fit the controls again or determine clip-level win rates.

~~~bash
python3 -B supplementary_experiments/check_release.py
python3 -B supplementary_experiments/check_video_aggregates.py
~~~

### Recompute from archived predictions

[eval_polarity_lock.py](eval_polarity_lock.py) recreates all five new CSV files on CPU from the original `outputs_acl_p0/` and `outputs_stage3_v3/` trees, including held-out fold IDs, deployment predictions, readouts, presence masks and calibration files. We used Python 3.10, NumPy 1.26.2, SciPy 1.11.4 and scikit-learn 1.3.2. The script checks IDs, seeds, targets, the loss identity, agreement with the existing per-seed MAEs and the two oracle conventions.

~~~bash
python3 -B supplementary_experiments/eval_polarity_lock.py /path/to/project --out /path/to/recomputed
~~~

### P0 training source

The released [acl_p0 package](../acl_p0/) includes the original `loss.py`, `models.py`, `plan.py` and `train.py` with their exact [registered hashes](protocol.json). No path edits were made to these files. [assess.py](../acl_p0/assess.py) matches [verified.json](verified.json). A new [entry point](../acl_p0/__main__.py) calls these modules without the original cluster scheduler. Run `python3 -B -m acl_p0 status` to inspect the local task graph. A fresh checkout has no local fits.

Full retraining requires the original prepared data under `outputs_stage3_mid/prepared_4ds`, the V3 and B1 run trees under `outputs_stage3_v3` and `outputs_p0v3`, and the project dependencies. The workspace paths relative to the repository are `../datasets/MSA/data`, `../models/Meta/Llama-2-7b-hf` and `../models/Qwen/Qwen2.5-7B`. With those artifacts available, `python3 -B -m acl_p0 init` records a local protocol and prepares the Qwen references. `python3 -B -m acl_p0 run` processes ready tasks on one visible BF16-capable GPU. Append `--once` for a single task. `python3 -B -m acl_p0 report` writes summaries in `outputs_acl_p0`. None of these training steps is needed for the offline checks.
