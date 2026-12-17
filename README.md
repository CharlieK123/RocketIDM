# RocketIDM

RocketSim collection and a bidirectional inverse dynamics model for 1v1 physics states. The pilot uses two Nexto players and a 279-class head. See the [Video PreTraining paper](https://arxiv.org/abs/2206.11795) for the training pattern.

## Run the pilot

Use a Nexto package with `agent.py`, `nexto_obs.py`, `encoder.py` with `encode_state_v2`, and `nexto-model.pt`. Copy the working `rl_Bot/RLbot/nexto` directory to `.local/nexto` on a new machine. The published checkpoint comes from the [Nexto repository](https://github.com/Rolv-Arild/Necto/tree/master/rlbot-support/Nexto).

```sh
python -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
```

On Windows, use `.venv\Scripts\python.exe` for commands that use `.venv/bin/python`.

On Python 3.13, RLGym's NumPy pin predates wheels for this Python version. Install the RLGym Rocket League package after the requirements above. The pilot exercised this adapter with NumPy 2.

```sh
.venv/bin/python -m pip install --no-deps rlgym-rocket-league==2.0.1
```

```sh
.venv/bin/python main.py compare-actions
.venv/bin/python main.py collect --nexto-dir .local/nexto \
    --output runs/coverage --episodes 64 --beta 0.65 --explore 0.2 --seed 11
.venv/bin/python main.py train --data runs/coverage --seed 11 --epochs 6
```

The collector expects a new output directory. It writes one NPZ per episode and per-bin counts in `collection.json`. The trainer writes `validation.json` and `idm.pt` there.

Use `--extra-data` for each additional collection and `--output` for the new model and report. With the same seed, the original `--data` collection supplies the same validation episodes and the additional episodes go into training.

For the ground-equivalence experiment, collect with `--record-ground-contact`. This records a contact flag for each car at the start and through all eight physics ticks. Train on that collection with `--ground-equivalence` to accept any bin with the same throttle, steer, jump, boost, and handbrake when contact held throughout and jump was off. The trainer reports exact and compatible scores on that collection, including when training with the exact-bin objective.

Collect with `--record-empty-boost` to record whether each tank stayed empty through all eight ticks. Train with `--empty-boost-equivalence` to accept either boost-button value on those transitions. If the car gains fuel during the interval, the recorded button still matters. The two training flags can be used together.

## Desktop handoff

Copy `runs/coverage`, `runs/expanded-collection`, `runs/tenfold-collection`, and `runs/balanced-collection` to reuse all 1,344 episodes. To regenerate the datasets, use the pilot collection command and these additional collections with the same Nexto adapter.

| Output | Episodes | Nexto beta | Swap chance | Seed |
| --- | ---: | ---: | ---: | ---: |
| `runs/coverage` | 64 | 0.65 | 0.20 | 11 |
| `runs/expanded-collection` | 192 | 0.65 | 0.20 | 29 |
| `runs/tenfold-collection` | 416 | 0.65 | 0.20 | 47 |
| `runs/balanced-collection` | 672 | 0.65 | 0.45 | 61 |

```sh
.venv/bin/python main.py train --data runs/coverage --extra-data runs/expanded-collection --extra-data runs/tenfold-collection --extra-data runs/balanced-collection --output runs/desktop-context15 --seed 11 --epochs 20 --before 15 --after 15 --batch-size 256 --width 96 --layers 3 --class-balance 0.5
```

Add `--device cuda` when PyTorch on the desktop has CUDA available. To start from the transferred weights, add `--init-checkpoint runs/balanced-context15/idm.pt`. This initializes a new optimizer. The output directory must be new. The trainer saves the latest completed epoch's model and validation scores after each epoch.

Add `--compile` to use PyTorch Inductor. On Windows with PyTorch 2.10 and NVIDIA CUDA, install `triton-windows>=3.6,<3.7` in the project environment first. The first epoch includes compilation time.

## Actions and timing

- [actions_supplied.csv](actions_supplied.csv) is the input table. [nexto_missing.csv](nexto_missing.csv) lists the 81 Nexto controller vectors missing from it.
- [actions_279.csv](actions_279.csv) retains 198 supplied rows at their original IDs and replaces 81 rows with missing Nexto controls. The 279 vectors are distinct. The nine exact Nexto controls already present keep their IDs.
- [substitutions.json](substitutions.json) maps Nexto IDs to added bin IDs. The lists are built using jump and boost agreement, control direction, and analog distance. Handbrake agreement also influences the choice. Fifteen Nexto IDs have empty lists and always execute as proposed. Among eligible alternatives, the collector weights sampling toward bins it has seen less often.
- Each episode stores `states[T+1,41]` in world coordinates, `ticks[T+1]`, `labels[T,2]` and `proposals[T,2]` for blue and orange. `labels[t]` contains the bin IDs executed for the eight 120 Hz physics ticks between `states[t]` and `states[t+1]`. `proposals[t]` stores the raw Nexto IDs. Nexto receives the previous executed controls.
- The IDM sees fifteen earlier states, the two states that bound the target interval, and fifteen later states by default. Each snapshot is eight physics ticks apart, which gives one second of extra context on either side of the target interval. The trainer masks unavailable context at episode boundaries and holds out entire episodes.
- Training defaults to three Transformer layers of width 96, batches of 256, and inverse-square-root class-frequency loss weights. The loss weights come from the training split. Validation scores use the original held-out class distribution.

## Pilot results

| Nexto sampling beta | Labels | Nexto bins exercised | Added bins exercised |
| ---: | ---: | ---: | ---: |
| 0.80 | 17,552 | 90 / 90 | 183 / 189 |
| 0.65 | 30,304 | 90 / 90 | 189 / 189 |

Both runs used a 20% exploration probability when a substitution list was available. In each run, RocketSim's last consumed controls matched the selected vectors for both cars on all 1,024 audited ticks. The original six-epoch model used two context states on either side of the target and reached the following scores on 13 held-out episodes.

| Group | Validation labels | Bins represented | Top-1 | Top-5 |
| --- | ---: | ---: | ---: | ---: |
| Nexto | 5,155 | 90 / 90 | 16.4% | 42.2% |
| Added | 947 | 158 / 189 | 0.1% | 2.2% |
