# Where RocketIDM loses top-1 accuracy

A small classifier using motion in the car's own axes reached **32.8% exact top-1** and **78.1% when ignoring two kinds of inactive inputs** on 9,634 held-out decisions. It trained on 625,832 labels from the four Mac collections. The [saved measurements](diagnostics/results/action_accuracy.json) include the controls behind each miss, the data checks and the replay tests. The existing Transformer and collector defaults are unchanged.

## What a wrong guess means

On 24 new episodes with 45% exploration when eligible, we replayed all 279 bins for each sampled car with the opponent action fixed. We kept 346 of 450 car decisions. The same classifier made one guess per decision.

| What happened to the guess | Count | Share |
|---|---:|---:|
| Exactly matched the recorded bin | 123 | 35.5% |
| Differed only in grounded rotation inputs or empty-tank boost | 152 | 43.9% |
| Differed in another control but reached the same endpoint | 36 | 10.4% |
| Produced a different endpoint | 35 | 10.1% |

**188 of 223 wrong guesses reproduced the eight-tick endpoint.** This tests all 41 observed values within [numerical tolerances](diagnostics/counterfactual_diagnostics.py). The screen rejected 38 cases where the clone disagreed with the live trajectory beyond the looser reference tolerance and 66 where the reconstructed branch disagreed with the deep clone. Repeats and a second branch check passed on the retained sample. This selection can favor easy-to-simulate transitions. Equal endpoints can hide differences in timers, the next policy decision or future movement.

Only 84/346 transitions had one fitting bin. The classifier matched **72/84 (85.7%)** of those and **51/262 (19.5%)** of the others. On the older independent 65 single-answer cases, the Mac Transformer got 37 right. The new classifier trained on the same 304,840 examples got 48 right and the mixed-data version got 51 right. The training recipes differ.

### How high could exact accuracy go?

For the 346 cases, we gave an observer every fitting bin, Nexto's actual proposal probabilities, the exploration rate and the pre-decision counts. It sums the probability of reaching each bin via every possible source, then normalizes over the fitting bins. The mean probability of the most likely answer was **45.8%**. Picking that answer scored **46.5%** against the labels. The model scored 35.5% on these same cases. That suggests about ten points of headroom in this particular one-step comparison.

A second calculation on all 53,810 fresh high-exploration labels gives the observer the true action except for two audited ambiguities. We ignore pitch, yaw and roll if grounded throughout with jump off, and boost if the tank stays empty throughout. The observer reached **53.5% expected exact top-1** with 1.41 nats of residual uncertainty. The corresponding estimates were 56.7% at 20% exploration and 58.8% with no substitutions. On 3,342 high-exploration samples, also revealing up to 15 future action pairs moved the estimate from 53.2% to 53.5%. This calculation assumes the ignored controls leave subsequent physics unchanged. It accounts for Nexto seeing the last executed input and for both players changing sampler counts.

These estimates answer different questions. The first uses one observed endpoint and can merge actions later context could separate. The second grants the observer every other control, even when the motion leaves it unclear. Neither establishes a Bayes limit for a bidirectional model or human replays.

## What the model sees

The [production IDM](idm.py) receives snapshots at 15 Hz. Position, velocity and spin are three-component vectors. Normalization divides each component by a fixed scale. Values can exceed one.

| Object | Fields | Divisors in field order |
|---|---|---|
| Ball, 9 values | Position, velocity, spin | 4,096, 6,000, 6 |
| Target car, 16 | Position, velocity, spin, forward direction, up direction, boost remaining | 4,096, 2,300, 5.5, 1, 1, 100 |
| Opponent, 16 | Same as target | Same as target |

Orange's inputs rotate 180° around the vertical axis, with the target car placed first. The desktop model sees 15 previous snapshots, both endpoints and 15 following snapshots. Its head also sees the normalized endpoint difference. A full boost drain over eight ticks can be only about 0.022 on that scale.

The [diagnostic classifier](diagnostics/accuracy.py) uses six snapshots, two on each side of the target pair. It processes five intervals of target-car motion. It derives velocity and rotation changes, displacement relative to constant velocity, gravity-adjusted acceleration, height, orientation, boost changes and related features. Vectors are projected onto the car's forward, lateral and up axes. No proposal, executed input, previous buttons or all-tick grading flags enter the classifier. Unless explicitly stated, it uses only the ordinary snapshots. Episode boundaries are zero padded.

## Which changes helped?

The controlled input tests used the same 90 training episodes (44,176 labels), 22 validation episodes (9,634 labels), minibatch order within each seed, batch 256 and 15 epochs. Each row averages two initialization and shuffle seeds. The baseline network is a three-hidden-layer MLP with 101,655 parameters and a 279-class head. The last column grades its first guess while allowing the two inactive-control rules above.

| Input or training change | Exact top-1 | Ignoring inactive inputs |
|---|---:|---:|
| Normalized target-car state and differences | 19.2% | 54.6% |
| Rescaled motion features in world coordinates | 19.9% | 61.6% |
| Same motion features in car coordinates | **25.4%** | **69.0%** |
| Car coordinates plus 27 simulator values at start | 25.6% | 69.7% |
| Also include 22 contact, event and timer values at end | 26.2% | 70.0% |
| Car coordinates with inverse-square-root class weights | 22.7% | 65.4% |
| Car coordinates with the two rules in the loss | 23.7% | 70.2% |
| Car coordinates, 36,567 parameters | 24.5% | 67.5% |
| Car coordinates, 268,567 parameters | 24.1% | 68.3% |

The 41 values omit internal state. We tested wheel and world contact, jump and flip status, timing, demolition, contact cooldown, initial handbrake ramp, boost timer and flip torque. The endpoint arm excludes the final five actuator and torque fields. See the [field list](diagnostics/observability.py). These additions were worth less than one exact point overall on average, about two points outside steady ground driving. Other hidden state may matter. The trial does not establish full observability or replay availability.

### Data versus epochs

With car-relative features, 45% eligible swaps and seed 11, 44,176 → 129,760 → 365,168 training labels gave **25.5 → 30.3 → 32.9%** exact top-1 at 15 epochs. Repeating the 44,176 labels for 45 epochs gave **23.8%**. The 129,760-label test and the longer small-data run made nearly the same number of optimizer updates. This agrees with the limited gains in the [desktop 100-epoch run](diagnostics/results/validation_epoch100.json), which used different data and a different holdout.

| Model | Training labels | Pure Nexto test | 20% swap test | 45% swap test | Original / added on 45% test |
|---|---:|---:|---:|---:|---:|
| Mac Transformer, 20 epochs | 304,840 | 27.9% | 25.2% | 22.9% | 30.5 / 9.2% |
| Car-relative, lower exploration | 304,840 | 36.0% | 32.9% | 31.7% | 39.3 / 18.0% |
| Car-relative, higher exploration | 315,074 | 33.2% | 31.8% | 32.5% | 37.3 / 23.9% |
| Car-relative, mixed exploration | 625,832 | 35.6% | 33.3% | 32.8% | 39.0 / 21.6% |

All entries are exact top-1, with the same models scored on fresh holdouts of 9,796, 11,702 and 9,634 decisions. The lower and higher exploration runs used 659 episodes each. Exploration changes both the labels and the trajectories. The first two models share training episodes but differ in architecture, features, context and optimization.

The mixed model scored **32.8 / 50.1 / 60.6%** exact top-1/3/5 and **78.1 / 86.5 / 89.0%** under the two rules on the high-exploration holdout. Resampling whole episodes gave approximate 95% intervals of 30.5–35.0% and 75.0–80.9% for the two top-1 scores. These measure episode variation for fixed weights.

## Where to focus

- **Airborne motion, jumps and contact changes** contributed 1,222 of the 2,110 misses remaining under the two rules, from only 2,062 of 9,634 examples. This group reached 40.7%, versus 88.3% during steady ground driving. Check which controls actually affect the longer trajectory before expanding the rules.
- **Ground throttle** differed on 555 of the remaining 888 ground misses. It was the only disagreement on 375. Boost was the only disagreement on 21. Across all 7,623 examples where fuel was available at some point, the boost button was correct on 99.1%.
- **Additional bins** contributed 1,089 of 2,110 remaining misses from 3,437 decisions. In the new 45% collection every added bin occurred, with counts from 2 to 383 and a median of 94. Frequency weighting traded away overall exact accuracy in the small experiment.

## How the labels are generated

Both cars sample Nexto with beta 0.65 at every decision. The [collector](main.py) applies the [executed bin](actions.py) immediately for eight 120 Hz ticks, then feeds the executed controls to Nexto. The saved label belongs to that interval. Replaying the sampler from the proposals, seeds and cumulative counts reproduced all **707,242** labels across the four original Mac collections and three fresh ones. The check also confirmed eight-tick spacing. It verifies sampler consistency separately from the simulator's consumed-control audit.

The [substitution lists](substitutions.json) were [generated by a distance heuristic](build_actions.py). They preserve jump and boost, cover 189 added bins and leave 15 of 90 Nexto proposals ineligible. Sampling favors infrequent candidates within each list. The lists ignore actual wheel contact. For example, proposal 0 can go from reversing left to bin 68, zero throttle and steering with left yaw. During steady ground driving that loses both requested driving inputs.

At 45% eligibility-based exploration, 19,050 of 53,810 labels were actually swapped (35.4%). Of 14,270 ground swaps, 9,428 changed throttle or steering by at least 1.0 on a −1 to +1 scale. Across all swaps, 1,127 left the two-rule target unchanged. Use contact-aware candidate lists and measure coverage by maneuver and effective motion alongside bin counts.

## Human replay test before scaling

Test-time rounding of positions to whole game units dropped the mixed model from 32.8% to 22.4% exact. Rounding velocity or fuel alone to whole units moved it less than 0.2 points. On 44,176 training examples, randomly using whole-unit positions half the time improved the rounded test from 18.8% to 24.1%. Clean accuracy moved from 25.5% to 24.4%. This was synthetic rounding. Measure real timestamp offsets, interpolation and precision on a small set of replays with recorded inputs, then reproduce those effects during training. Retain the exact metric and the simulator checks separately.

## Reproduction

Run from the repository root using the configured environment. Use the original Mac collections in the [README](README.md) and the local Nexto package. The reference comparison and previous single-fit check require the saved Mac checkpoints and holdout. The new collections and experiment subdirectories must be fresh. RocketSim trajectories can vary across runs.

```sh
python -m diagnostics.observability --nexto-dir ../rl_Bot/RLbot/nexto --output runs/observability
python -m diagnostics.accuracy inputs --output runs/observability/inputs11
python -m diagnostics.accuracy inputs --seed 23 --output runs/observability/inputs23
python -m diagnostics.accuracy data --output runs/observability/scale
python -m diagnostics.accuracy mix --output runs/observability/mix
python -m diagnostics.accuracy reference --output runs/observability/references
python -m diagnostics.accuracy precision --output runs/observability/precision
python -m diagnostics.policy_ambiguity --nexto-dir ../rl_Bot/RLbot/nexto
python -m diagnostics.replay_sweep --nexto-dir ../rl_Bot/RLbot/nexto --output runs/observability/sweep
python -m diagnostics.check_accuracy
```

The mixed checkpoint is local at `runs/observability/mix/mixed.pt`. Load it with `diagnostics.accuracy.build` using the saved width and car-relative features. It has a different architecture from `idm.InverseDynamics`.
