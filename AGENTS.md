# RocketIDM agent handoff

## Goal and status

Train a bidirectional inverse dynamics model (IDM) on labeled 1v1 RocketSim episodes. The long-term goal is to pseudo-label roughly 1.5 million human 1v1 Rocket League replays for behavioural cloning, with potential action-conditioned JEPA training and PPO fine-tuning. Simulation collection, IDM training, and simulator validation work. Human replay alignment and validation against recorded human controls are the next milestone.

## Action and timing contracts

- Use `actions_279.csv` for class IDs. It contains 90 exact Nexto control vectors and 189 additional vectors. `ActionSpace.nexto_to_bin` maps Nexto proposal IDs to model class IDs. The source action table and the 81 missing exact Nexto vectors are in `actions_supplied.csv` and `nexto_missing.csv`.
- Nexto proposes controls for both cars at 15 Hz. Eligible proposals may be replaced using `substitutions.json`. RocketSim applies the executed controls immediately for eight 120 Hz ticks. Label `t` describes the transition from `states[t]` to `states[t+1]` and carries the executed action ID.
- Each episode NPZ has `states[T+1,41]`, `ticks[T+1]`, `labels[T,2]`, and `proposals[T,2]`. Player order is blue then orange. The states contain ball position and velocities, then each car's position, velocities, forward and up vectors, and boost. Preserve episode and kickoff reset boundaries when building windows. The IDM converts states to the target car's viewpoint.
- The working RLGym v2 Nexto adapter and checkpoint come from the user's `rl_Bot/RLbot/nexto` package. On the desktop they are under `.local/nexto`. Generated NPZs, virtual environments, and weight checkpoints are local artifacts.

## Desktop training and evaluation

The desktop regenerated the four Mac collections using the recipes in [README.md](README.md). They contain **1,344 episodes and 636,694 labels**, with 630,150 training labels and 6,544 held-out labels. Use `runs/coverage` as the primary collection and seed 11 to preserve the desktop's 13-episode holdout. Pass `runs/expanded-collection`, `runs/tenfold-collection`, and `runs/balanced-collection` as separate `--extra-data` arguments. The last collection uses 45% swap probability when eligible. The other three use 20%. The regenerated episodes differ from those on the Mac.

The desktop comparisons all used 15 states on either side of the two target endpoints, batch size 256, seed 11, and inverse-square-root class frequency weighting. Validation loss is unweighted cross-entropy. Accuracy triplets below are top-1 / top-3 / top-5.

| Desktop run | Parameters | Validation loss | Overall | Nexto | Added | Nexto / added macro recall |
|---|---:|---:|---|---|---|---|
| Width 96, 3 layers, 20 epochs | 297,208 | 2.593 | 25.9 / 45.7 / 58.6% | 26.8 / 47.4 / 61.2% | 20.7 / 36.1 / 44.0% | 29.3 / 19.6% |
| Width 64, 2 layers, 20 epochs | 119,448 | 2.789 | 23.6 / 42.2 / 55.2% | 24.6 / 43.5 / 57.5% | 17.8 / 34.4 / 42.5% | 25.3 / 16.3% |
| Width 64, 2 layers, 100 compiled epochs | 119,448 | 2.648 | 25.2 / 44.9 / 58.1% | 25.8 / 46.5 / 60.6% | 21.6 / 36.3 / 43.7% | 27.1 / 20.1% |

The earlier small Mac run used 10 context states per side, batch size 128, and 304,840 training labels. It reached 29.3 / 51.8 / 65.0% on original bins and 10.8 / 21.9 / 28.5% on added bins on its 13-episode holdout. The desktop width/depth comparison above uses the same desktop data and training settings.

The latest local checkpoint is `runs/desktop-context15-width64-layers2-100ep-compiled/idm.pt`. Its lowest validation loss was 2.602 at epoch 95, and the saved weights are from epoch 100. The trainer writes `validation.json` and the latest `idm.pt` after each completed epoch. `--init-checkpoint` loads matching weights and starts a fresh optimizer. See the [archived epoch log](diagnostics/results/validation_epoch100.json).

On the RTX 3060, PyTorch 2.10 with CUDA 12.8 and Windows Triton 3.6 supported `--device cuda --compile`. Compiled steady-state epochs initially averaged about 24.5 seconds, compared with 27.5 seconds for eager training. To reproduce the 100-epoch run, use the README training command with `--width 64 --layers 2 --epochs 100 --device cuda --compile` and a new output directory.

## Diagnostic findings

- At epoch 100, the two fresh holdouts together had **25.1% exact top-1** across 89,418 predictions. A 0.90 softmax confidence cutoff retained **2.9%** of predictions, with **94.2% exact accuracy** within that subset. The confidence figure applies to the selected simulator predictions.
- Six additional full Nexto matches scored 28.2 / 47.5 / 59.9% across 54,404 decisions. Kickoffs and fast ground turns without boost drain scored relatively well. Boost-draining ground maneuvers and the fastest rotating aerials scored worse. The boost button was still correct in 93–95% of wrong-bin guesses within boosted ground groups on the separate holdouts. See [trajectory results](TRAJECTORY_DIAGNOSTICS.md).
- In paired RocketSim clones, 538 of 865 screened wrong-bin predictions gave numerically equivalent observed states after eight ticks. Agreement was much more common on the ground. The one-step result has stronger support than the full-window comparison. See [counterfactual results](diagnostics/results/counterfactual_diagnostics.json).
- The small train–validation gap measured at epoch 52 provided limited evidence of overfitting on the primary collection at that checkpoint. Later epochs improved top-1 by roughly 1–1.5 points over epoch 20 across the three saved holdouts. See [holdout metrics](diagnostics/results/checkpoint_diagnostics_epoch100.json).

## Reproducing diagnostics and next steps

Scripts under `diagnostics/` run from the repository root. They read local checkpoints and data and write fresh results under `runs/diagnostics`. The archived results under `diagnostics/results` are the measurements cited in this handoff.

- For the two fresh holdouts, collect 96 episodes each with Nexto beta 0.65. Use `runs/diagnostics/native-nexto` with `--explore 0 --seed 101` and `runs/diagnostics/high-swap` with `--explore 0.45 --seed 103`. Use the normal 300-decision episode limit. Keep both collections held out.
- Run `python -m diagnostics.checkpoint_diagnostics` for the epoch-20 versus latest small-checkpoint comparison. It also uses the original desktop holdout and expects the corresponding local training run directories.
- Run `python -m diagnostics.trajectory_diagnostics` for maneuver breakdowns, or `python -m diagnostics.counterfactual_diagnostics --episodes 24` for the paired RocketSim replay. Resimulated matches can vary even with the same seed.
- Validate selected labels on a small human 1v1 set with recorded controls and replay-compatible state snapshots. Report confidence precision and coverage by maneuver before scaling. For broader coverage, test state-equivalent action sets or soft targets alongside exact-bin targets. Keep angle, jump, boost, and dodge errors visible in the evaluation.
