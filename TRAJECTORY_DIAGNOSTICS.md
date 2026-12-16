# RocketIDM trajectory diagnostic

## Summary

The epoch-100 IDM identifies exact action bins more reliably in some situations than others. Kickoffs were above overall accuracy in all three evaluation sets. Boosting while driving or turning was consistently difficult for exact-bin prediction. Fast ground turns without observed boost drain were among the strongest groups. Aerial accuracy fell when the car rotated especially quickly.

## Evaluation

The classifier used its full 279-bin output. The primary evaluation scored both cars in six full Nexto-vs-Nexto matches with action swaps disabled, covering 54,404 decisions. One match went to overtime. Two additional holdouts contained 96 fresh episodes each. The native holdout had 45,702 decisions and used only original Nexto actions. The high-swap holdout had 43,716 decisions and used a 45% swap chance when an eligible substitute existed.

The motion groups use observed state at the start and end of each eight-tick decision. Kickoff covers the first three seconds at most and ends when the ball moves more than five game units. Driving and ground turns require an upright car near the floor, moving at least 500 game units per second outside kickoff. Straight means yaw below 0.35 rad/s and velocity aligned with the car. Moderate turns have yaw from 0.50 to 1.80 rad/s. Fast turns have yaw of at least 1.80 rad/s. Boost drain means the tank fell by at least one point over the interval. Aerials use a height and arena-clearance check, with angular speeds of at least 2 rad/s for dynamic aerials and 3 rad/s for very dynamic aerials. The simulator checked the floor and air proxies in the full matches. They agreed with wheel contact status 99.1% and 92.7% of the time, respectively.

## Exact-bin top-1 accuracy

| Observed motion | Full Nexto matches | Fresh native holdout | Fresh high-swap holdout | Decisions in full matches |
|---|---:|---:|---:|---:|
| All decisions | 28.2% | 25.7% | 24.5% | 54,404 |
| Kickoff | 29.2% | 29.6% | 31.5% | 4,276 |
| Straight drive, no boost drain | 33.9% | 24.5% | 16.7% | 3,343 |
| Straight drive, with boost drain | 13.7% | 12.4% | 12.9% | 783 |
| Moderate turn, no boost drain | 30.8% | 23.9% | 26.5% | 12,295 |
| Moderate turn, with boost drain | 14.0% | 13.0% | 18.6% | 4,200 |
| Fast ground turn, no boost drain | 35.1% | 32.1% | 35.3% | 4,302 |
| Fast ground turn, with boost drain | 12.2% | 16.1% | 19.1% | 1,286 |
| Dynamic aerial | 28.8% | 27.9% | 24.3% | 2,157 |
| Very dynamic aerial | 23.6% | 20.8% | 18.4% | 1,458 |

Very dynamic aerials are a subset of dynamic aerials. The table groups selected maneuvers, so their counts do not sum to the total.

## Which patterns repeated

- **Kickoffs were relatively easy.** Kickoff top-1 exceeded overall accuracy in five of six full matches and both separate holdouts. In the full matches, it was 29.1% on bins with adequate support both during and outside kickoff, compared with 24.7% outside kickoff after matching the bin mix.
- **Boost drain marked the strongest drop.** In all six full matches, straight driving, moderate turns, and fast ground turns each scored lower with boost drain. The drop also appeared in both holdouts. Matching the action-bin mix left a gap for moderate turns with boost drain in both native datasets. In the full matches, exact-bin accuracy was 12–14% across the three boosted ground groups, while throttle, steer, jump, boost, and handbrake were jointly correct in 65–73% of those transitions. In the two separate holdouts, the model got the boost button right in 93–95% of wrong-bin guesses in those groups, so the other controls explain most of the exact-bin errors.
- **Unboosted fast turns scored well.** Fast ground turns without boost drain beat overall accuracy in every full match and both holdouts. Straight driving without boost drain also did well in the full matches, with weaker results on the separate holdouts.
- **Rapid aerial rotation mattered.** Very dynamic aerials scored below overall accuracy in all six full matches and both holdouts. The broader dynamic aerial group was near or above overall accuracy. Stable aerials were sparse, with only 114 examples in the full matches.

## Implications for pseudo-labeling

In the full matches, 1,620 of 54,404 decisions passed the 0.90 confidence cutoff. The selected predictions were **95.0% exact at 3.0% coverage**. Kickoffs, moderate turns without boost drain, and fast turns without boost drain made up **55%** of selected predictions and **38%** of all decisions. A confidence-filtered dataset will therefore overrepresent some maneuvers.

Boost drain measures a change in the observed tank and can differ from the instantaneous boost-button label. The categories describe trajectories, and comparisons across them are observational. One repeated seed produced a different match score. The table describes the archived evaluation draws. The tests used RocketSim, so accuracy and coverage for human replays still need to be measured against recorded controls.

## Result files

- [Trajectory metrics, per-match counts, and confidence intervals](diagnostics/results/trajectory_diagnostics.json)
- [Full epoch-100 holdout diagnostics](diagnostics/results/checkpoint_diagnostics_epoch100.json)
- [Counterfactual replay diagnostics](diagnostics/results/counterfactual_diagnostics.json)
- [Training validation report](diagnostics/results/validation_epoch100.json)
