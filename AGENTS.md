# RocketIDM

## Goal

Train a bidirectional inverse dynamics model (IDM) on labeled 1v1 RocketSim episodes. The eventual goal is to pseudo-label roughly 1.5 million human 1v1 Rocket League replays for behavioural cloning, potentially train an action-conditioned JEPA model, and fine-tune a policy with PPO. Work so far covers simulation collection and IDM validation. Human replay alignment, labeling, BC, JEPA, and PPO are future work.

## Action and timing contracts

- Use `actions_279.csv` for model class IDs. It contains all 90 exact Nexto control vectors and 189 additional vectors. Nexto IDs and model IDs differ. `ActionSpace.nexto_to_bin` projects the former onto the latter. The original user table is in `actions_supplied.csv` and the 81 missing exact Nexto vectors are in `nexto_missing.csv`.
- Nexto proposes an action for each of the two cars at 15 Hz. When there is an eligible entry in `substitutions.json`, collection can replace the proposal with a mechanically similar added bin. RocketSim applies the executed controls immediately for eight 120 Hz ticks. The label at index `t` is the executed bin for `states[t]` to `states[t+1]`.
- Each episode NPZ has `states[T+1,41]`, `ticks[T+1]`, and `labels[T,2]` and `proposals[T,2]` in blue then orange order. States contain ball position and velocities followed by both cars' positions, velocities, forward and up vectors, and boost levels. The trainer converts states to the target car's viewpoint. Preserve episode boundaries when building windows.
- The Nexto checkpoint and its working RLGym v2 adapter come from the user's `rl_Bot/RLbot/nexto` directory. Place that package under `.local/nexto` on a new machine and point `--nexto-dir` to it. Generated rollouts, local dependencies, and checkpoints live outside tracked source.

## Experiments and validation

- `main.py` contains collection and training commands. `simulation.py` runs Nexto and RocketSim, `actions.py` validates and samples controller bins, and `idm.py` trains and evaluates the model. `README.md` has the desktop setup and reproduction commands.
- The previous 20-epoch run used 10 snapshots on each side of the target interval, batch size 128, and a width-64 two-layer Transformer with 118,808 parameters. It trained on 304,840 labels. On 13 held-out episodes it reached 29.3%, 51.8%, and 65.0% top-1/3/5 for original Nexto bins and 10.8%, 21.9%, and 28.5% for the added bins.
- The larger configuration uses 15 snapshots before and after the two state endpoints, a width-96 three-layer Transformer with 297,208 parameters, batches of 256, and inverse-square-root frequency loss weighting. The four combined collections contain 631,934 labels across 1,344 episodes, including 625,832 training labels. The newest collection uses a 45% swap chance when a list exists. Earlier collections use 20%.
- Use `runs/coverage` as the primary dataset with training seed 11 to retain the 13 original validation episodes. Pass fresh collections with `--extra-data` so all their episodes go into training. The validation split has all 90 original bins and 158 of 189 added bins. Report top-1, top-3, top-5, and macro recall separately for the two groups. Collection coverage and held-out coverage measure different things.
- In each run directory, `collection.json` tracks counts and the action-table fingerprint. Training writes `validation.json` and `idm.pt` after each completed epoch. When transferring an IDM checkpoint, `--init-checkpoint` loads matching model weights and starts a fresh optimizer.

## Next validation milestones

Compare per-bin and per-control errors, especially jump, boost, and dodge direction. Test against a small set of human matches with recorded controller inputs and replay-compatible states before large-scale pseudo-labeling. The existing scores all come from simulated episodes.
