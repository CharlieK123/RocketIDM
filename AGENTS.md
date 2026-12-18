# RocketIDM Agent Handoff

## Goal, Repo State, and Reporting Rules

Train a bidirectional inverse dynamics model (IDM) to infer Rocket League controller inputs from physics states, ultimately to pseudo-label ~1.5M human 1v1 replays for behavioral cloning (and potentially action-conditioned JEPA + PPO). All completed experiments use Nexto self-play in RocketSim; validation on human replays with recorded controls is still pending.

**IDM vs. Policy Observation Independence:** The IDM's input representation does **not** need to match the downstream BC/PPO policy's 92-dim `observations.py:build_obs` format. Optimize the IDM's features and architecture solely for maximum inverse-dynamics accuracy using replay-available physics (`states[T+1, 41]`, no simulator-only cheats). Keep `observations.py` as an optional reference only—do not constrain the IDM to it.

**Repo state:**
- Includes ground & empty-boost equivalence recording/loss (`main.py`, `simulation.py`, `actions.py`, `idm.py`, `README.md`), action-observability & car-relative diagnostics (`ACTION_ACCURACY.md`, `diagnostics/results/action_accuracy.json`, `diagnostics/{accuracy,observability,observation_model,policy_ambiguity,replay_sweep,check_accuracy,unique_fit}.py`), and the optional BC observation reference (`observations.py`).
- **Desktop sync:** Run `git pull` on the RTX 3060 desktop to fetch all changes above. Keep the desktop's `.local/nexto` adapter and its Windows CUDA environment (PyTorch 2.10, CUDA 12.8, `triton-windows>=3.6,<3.7`). Generated NPZs, checkpoints, and `.venv` are local ignored artifacts; tracked reports live under `diagnostics/results/`.

**Reporting discipline:**
- Lead with the main result in plain language; keep supporting data concise and directly comparable.
- Always state: (1) which checkpoint/architecture, (2) which training and evaluation episodes/regimes, (3) which grading rule (exact 8-control match, two-rule compatible, or RocketSim physics-match), and (4) top-1 vs top-k.
- Compare model/loss arms only on identical training episodes, validation splits, and counterfactual test sets.

---

## Data, Timing, and Observation Contracts

- **Action table (`actions_279.csv`)**: 279 distinct 8-control vectors (`throttle, steer, pitch, yaw, roll, jump, boost, handbrake`) — 90 exact Nexto vectors + 189 added vectors. Preserve the table SHA-256 fingerprint (`e3cd0f5c5045201232a3625f394508540ee53800ec2c1acf271e86eea2bfd495`). `ActionSpace.nexto_to_bin` maps Nexto proposal IDs to class IDs.
- **Timing**: Decisions run at **15 Hz** (each executed input is applied immediately and held for **8 RocketSim 120 Hz physics ticks**, ~66.7 ms). `labels[t]` is the executed bin causing `states[t] -> states[t+1]`. Nexto receives the previous executed controls. Preserve episode and kickoff boundaries.
- **Episode NPZ layout**:
  - Core: `states[T+1, 41]` (ball pos/vel/ang_vel [9], blue car [16], orange car [16]), `ticks[T+1]`, `labels[T, 2]`, `proposals[T, 2]` (blue then orange).
  - All-tick flags: `--record-ground-contact` writes `grounded_throughout[T, 2]`; `--record-empty-boost` writes `empty_boost_throughout[T, 2]`. Both verify the condition at interval start and across all 8 physics ticks.
  - BC 92-dim observations: `observations.py:simulation_observer()` produces `observations[T+1, 2, 92]` matching the user's `Rocket_BC` loader layout.
- **Audited inactive-control equivalence rules** (implemented in `idm.py:action_equivalence_masks` & `equivalence_loss`):
  - **Ground rule (`--ground-equivalence`)**: Ignore `pitch, yaw, roll` iff `grounded_throughout` AND recorded `jump == 0`. Audited in RocketSim: zeroing those 3 axes reproduced every tick in **201/201** ground-only transitions, while changing endpoints in **69/69** jumps starting on the ground (start-of-interval contact alone is invalid).
  - **Empty-boost rule (`--empty-boost-equivalence`)**: Ignore `boost` iff `empty_boost_throughout`. Audited in RocketSim: flipping boost reproduced every tick in **38/38** empty-tank checks (including 10 airborne). Mid-interval boost pickup keeps boost active.
  - Both rules preserve the 279-bin head and logged exact labels; equivalence loss (`logsumexp` over compatible bins) rewards total probability mass on the allowed set.
- **Car-relative body-frame motion features** (`diagnostics/accuracy.py:features(states, "body")`, 41 dims/interval):
  - Computes world-space $\Delta v$, $\Delta \omega$, constant-velocity position residual $\Delta p - v / 15$, gravity-adjusted $\Delta v$, forward/up deltas, boost & boost delta, then projects all 3D vectors into the car's `(forward, right, up)` frame at interval start $t$.
  - **Critical math rule**: Never subtract two already-local vectors from consecutive frames (that conflates car rotation with linear/angular acceleration). Subtract in world frame first, then rotate into frame $t$.
- **BC 92-dim object observation builder (`observations.py:build_obs`, optional reference only)**:
  - Verified against real `Rocket_BC` shards (for the downstream policy, not required for the IDM). Un-normalizes anisotropic per-axis positions (`POS_DIV=(4096, 6000, 2044)`) and per-object velocities (`CAR_VEL_DIV=23000`, `BALL_VEL_DIV=60000`) before subtracting and rotating into the agent frame, then rescales isotropically (`POS_SCALE=5120`, `VEL_SCALE=23000`).
  - Returns 5 object vectors of lengths `OBJ_LENGTHS = (18, 18, 9, 7, 170)` (self, opponent, ball, env, 34 pads × 5).
- **Known collection & replay caveats**:
  - **Substitution flaw**: All 707,242 audited labels matched the sampler (`substitutions.json`), but the distance heuristic ignores wheel contact: 66% (9,428/14,270) of ground swaps changed throttle or steer by $\ge 1.0$, and 1,127 swaps left the two-rule target unchanged. Fifteen Nexto proposals have empty swap lists.
  - **BC-shard cadence & precision gap (RESOLVED against live Backblaze `BC-data-rl` `v2-15hz` shards)**:
  - Verified directly on `v2-15hz/champ3/shard_00000.{zst,json,events.bin}`: Backblaze shards are **15 Hz (8 ticks, 66.7 ms nominal)**, **70-dim `float16` in raw `sprocket-carball` units** (`pos` in uu, `vel * 10`, `ang_vel * 1000`, `fwd/right/up` in `[-1, 1]`, `boost` in `0..255`), with `obj_lengths = (10, 26, 26, 8)`.
  - **Four verified B2-vs-RocketSim schema facts**:
    1. **`ang_vel` sign flip**: Backblaze `ang_vel / 1000` is `[-1, -1, +1]` relative to RocketSim's `[+1, +1, +1]` world angular velocity (`r = -0.979, -0.980, +0.980` across 29,813 human spin updates); `pos`, `vel/10`, gravity (`-655.7` vs `-650`), and orientation handedness (`dot(u × f, right) = +1.0000`) match RocketSim 1:1.
    2. **Async ~12 Hz car rigid-body replication**: **19.16%** of moving human rows have frozen car `ReplicatedRBState` (`Δp = 0, Δv = 0`) even when `env.dt > 0`; actual car physics updates occur mostly every **10–11 ticks** (`10t: 59.3%`, `11t: 15.2%`, `8t: 9.8%`, `12t: 4.3%`).
    3. **Odd/even ability counters**: `jump_active` (`0..62`), `dodge_active` (`0..55`), `double_jump_active` (`0..8`) are Unreal `ReplicatedActive` odd/even counters (`round(x) % 2 == 1` = active, NOT `> 0`); `boost_active` is a `0/1` boolean.
    4. **Fragile `dp` channels fixed**: Clean-trained `native_v2` models crashed by ~32 pts under `b2_carball_f16` purely due to 6 sub-unit position-residual channels (`dp/3` and `(dp*15 - 0.5625*dv)/5`). Dropping those 6 channels (`native_v2_replay`, 86 dims) + 50% `b2_carball_f16` augmentation reduced the drop to **−0.07 pts** (Arm 5: **94.78%** true physics match & **3.86 uu** 10-step p90 drift under exact `b2_carball_f16`).

### 5. Completed RTX 3060 GPU Experiment (`diagnostics/results/gpu_3060_experiment.json`)
Unified 15 Hz dataset (`runs/gpu_3060`): **648,500** training labels (1,344 eps: 672 `swap20` + 672 `swap45`, 279/279 bins, both all-tick flags), 3 fixed holdouts (`val_native` 15,336, `val_swap20` 15,856, `val_swap45` 23,102), **1,378** screened counterfactual decisions (310 single-fit, 1,068 multi-fit) with full `fit[279]` + 279-bin endpoints, and **180** verified 10-step rollout anchors (90 ground, 90 airborne). All new arms: 2.20M-param Conv+Bidirectional Transformer (`width=192, layers=4, heads=6, ±8 context`, `class_balance=0`, 28 ep, seed 42).

| Arm | Input Eval | Tier-1 Physics Match (1,378) | Single-Fit Exact (310) | 10-Step Rollout p90 (≤20 uu) | `val_swap45` Exact / Compat | Empty-Tank Boost-On Bias |
|---|---|---:|---:|---:|---:|---:|
| **Arm 1** (CE, `native_v2` 92d, ep 21) | Clean `f32` | 95.21% | **93.55%** | 6.09 uu (96.1%) | **35.30%** / 82.08% | 62.50% |
| **Arm 2** (Equiv, `native_v2` 92d, ep 24) | Clean `f32` | **95.28%** | 92.90% | **3.17 uu** (97.2%) | 31.86% / **82.54%** | **32.61%** |
| **Arm 5** (CE, `native_v2_replay` 86d + 50% `b2_f16`, ep 25) | Clean `f32` | 94.85% | 93.23% | 3.73 uu (**98.3%**) | 35.07% / 81.46% | 63.10% |
| **Arm 4** (Legacy Desktop Raw-World, 119k, ep 100) | Clean `f32` | 70.83% | 62.90% | 76.78 uu (72.8%) | 24.26% / 63.67% | 68.01% |
| **Arm 1** (CE, `native_v2`) | **Backblaze `b2_f16`** | 63.21% | 56.13% | 70.95 uu (57.8%) | 20.18% / 51.83% | — |
| **Arm 5** (B2-Robust CE, `native_v2_replay`) | **Backblaze `b2_f16`** | **94.78%** | **92.90%** | **3.86 uu (98.3%)** | **35.06% / 81.40%** | 63.10% |

- **Airborne mystery solved**: On Arm 1's 395 airborne/other counterfactuals, **35.2% (139/395)** were same-physics aliases (inert mid-air `steer`/`handbrake`/flip-locked axes), so true airborne physics match is **87.6–88.1%** (not 44%).

### 6. Completed Production Backblaze `v2-15hz` IDM & Human-Polish Run (`production_b2/`)
Built the full Backblaze-native 106-dim feature pipeline (`production_b2/b2_features.py`: `native_v2_replay` + `[-1, -1, +1]` `ang_vel` fix + async `dt_car` normalization + 20-dim row-exact B2 actor flags), trained a **5,432,043-param** `IDMTransformer` (`width=256, layers=6, heads=8, ±10 ctx`, Two-Rule Equivalence Loss, EMA `0.999`) on **3,003,334** B2-replicated labels (24 ep), then warm-start fine-tuned (`prod_b2_human_polish_6m`, 12 ep) on **4,284,890** phase-aligned labels (6,000 phase-patched base eps + 1,600 fresh human-style analog/aerial eps with live ~29 Hz boost & exact `t+1`-peaking actor timing matching `shard_00000`).

- **Additional verified B2 schema facts (`shard_00000`):** `boost_amount` stays live on the ~29 Hz stream (changing on **28.2%** of frozen `RBState` rows), `boost_active` peaks at row **`t+1` (96.2%)** when boost burns across `[t → t+1]`, and `jump_active` rising edge peaks at lag `0 / -1` (`lag +1 == 0.0%`).
- **Winning ship checkpoint:** `runs/production_b2/models/prod_b2_human_polish_6m/best_ema_compat.pt` (ep 12, 5.43M params; reports in `diagnostics/results/{production_b2_eval,production_b2_polish_eval,real_human_b2_eval,real_human_b2_eval_polish_final}.json`):
  - **Clean 15 Hz `b2_f16` (1,448 counterfactuals, 180 rollouts):** **95.65%** 1-step physics match (ground **98.50%**, airborne **85.21%**), **94.57%** single-fit exact (N=313), 5-step p90 **0.55 uu**, **10-step p90 1.94 uu** (vs Arm 5's 3.86 uu).
  - **Real Champ-3 Human Backblaze Replays (`shard_00000` + `shard_00001`, 50 games, 234,607 live frames, zero human training data):**
    - **Boost vs `boost_active`:** **97.01% Acc / 94.42% F1** (**99.90% precision**, 89.52% recall; Top-3/5: 97.29% / 97.45%).
    - **Jump/Dodge vs odd/even counters (5,958 onsets):** **70.59% exact-frame recall** (up from 24.09%), **81.94% ±1-frame F1**, **87.65% / 93.12% / 95.22%** ±1-frame Top-1/3/5 recall.
    - **1-Step 279-Bin RocketSim Physics Match (315 oracle-valid transitions):** Tight **59.0% / 73.7% / 76.2%** (Air: 60.6% / 78.7% / 79.5%), Loose **70.2% / 78.4% / 80.6%** (median pos **1.68 / 1.26 / 1.11 uu** vs Oracle **0.90 uu**, Coast **3.00 uu**).
  - **Phase-aligned holdouts (`val_native` / `val_human_style`):** Boost (fuel) **99.93% / 99.92%**, Ground Steer dir **98.2% / 96.9%**, Ground Throttle dir **95.9% / 96.9%**, Ground Handbrake **98.0% acc (88.8% / 95.0% F1)**, Air P/Y/R direction **77–81%**.

### 7. Completed 1-Pass Full-Sequence `SeqIDM` & Backblaze Corpus Labeling (`production_b2/seq_idm.py`, `label_shards.py`)
Replaced the slow 21×-redundant sliding-window architecture with a **1-Pass Full-Sequence Bidirectional RoPE Banded (`±16`) Conv+Transformer** (`SeqIDM`, **5,494,507 params**, `k=3` + `k=5` multi-scale conv stem, 6 RoPE banded layers, trained from scratch 36 ep in 21.7 min on all **4,284,890** phase-aligned labels with Two-Rule Equivalence Loss, EMA `0.998`).

- **Final Production Ship Checkpoint:** `runs/production_b2/models/prod_b2_seq_6m/best_ema_compat.pt` (ep 20, 5.49M params; also uploaded to Backblaze `BC-data-rl` at `models/rocketidm_b2_seq_ep20.pt`, 22.01 MB; reports in `diagnostics/results/{production_b2_seq_eval,real_human_b2_eval_seq}.json`):
  - **Clean 15 Hz `b2_f16` (1,448 counterfactuals, 180 rollouts):** **95.86%** 1-step physics match (ground **98.50%**, airborne **86.17%** — all-time record!), **95.85%** single-fit exact (N=313, all-time record!), 5-step p90 **0.56 uu**, 10-step p90 **1.95 uu**.
  - **Real Champ-3 Human Backblaze Replays (`shard_00000` + `shard_00001`, 50 games, 234,607 live frames):**
    - **Boost vs `boost_active`:** **96.92% Acc / 94.26% F1** (**99.89% precision**, 89.24% recall; Top-3/5: 97.05% / 97.15%).
    - **Jump/Dodge vs odd/even counters (5,958 onsets):** **90.55% exact-frame recall** (up from 70.59% / 24.09%!), **86.08% ±1-frame F1** (78.1% P / 95.9% R), **95.79% / 98.41% / 99.31%** ±1-frame Top-1/3/5 recall.
    - **Phase-aligned holdouts (`val_native` / `val_human_style`):** Compat1 **79.60% / 76.75%**, Exact1 **36.15% / 56.27%**, Boost **99.94% / 99.93%** (empty-tank bias **33.7%**), Ground Steer dir **98.1% / 97.2%**, Ground Throttle dir **96.5% / 97.0%**, Ground Handbrake **97.6% acc (86.1% / 94.2% F1)**, Jump F1 **85.3% / 82.6%**, Air P/Y/R dir **77–81%**.
- **Optimized Colab A100 Labeling Pipeline (`production_b2/label_shards.py`, `COLAB_LABELING.md`):**
  - Pure-`fp16` `SeqIDM` (`99.805%` FP32 exact match), fullgraph `torch.compile` (`0` graph breaks), compiled tight 64-frame short-segment buckets, Linux `ProcessPoolExecutor` GIL-free CPU features, 6-thread parallel B2 download prefetch (`q=45–48`), 4-thread background zstd compression & B2 upload, 8h B2 auth refresh.
  - **Live Colab A100 throughput:** **`9.5–9.7s/shard`** (`gpu=4.1s`, `cpu_wait=3.9s`, ~540k player-decisions/sec; `boost=0.969` across real GC1+/SSL shards; RTX 3060 desktop runs `37.8s/shard`).
  - **Completed & Audited Backblaze Corpus (`production_b2/audit_b2_labels.py`, VERDICT: `PASS`, 0 failures, 0 warnings):**
    - **`v2-15hz-idm/gc/`:** **1,083 / 1,083** complete shards (**540,789** replays, **2,881,120,925** valid rows / **5.76B** 2P decisions, **91.79 GB**). Uniform checkpoint (`prod_b2_seq_6m` ep 20, `table_sha256=e3cd0f5c5045...`), `boost` mean **96.80%** (min 96.52%, max 97.02%), 0 outliers.
    - **`v2-15hz-idm/champ3/`:** **455 / 455** complete shards (**227,211** replays, **1,193,161,943** valid rows / **2.39B** 2P decisions, **37.92 GB**). Uniform checkpoint (`prod_b2_seq_6m` ep 20, `table_sha256=e3cd0f5c5045...`), `boost` mean **96.92%** (min 96.69%, max 97.17%), 0 outliers.
    - *(14 early shards — `gc/shard_00000..00011,00013` and `champ3/shard_00000` — initially labeled by `prod_b2_human_polish_6m` ep 12 were caught by Layer A and overwritten with `prod_b2_seq_6m` ep 20.)*
    - **Deep Audit (12 stratified shards, ~58.2M player-decisions):** **0** hard contract failures (exact shapes/dtypes, zero NaNs/Infs, zero replay/gap boundary leaks, clean `65535` sentinels); Player vs Opponent symmetry **0.99990–0.99992** cosine (JSD `0.00005`), boost **96.85/96.84%** (`gc`) & **96.94/96.92%** (`champ3`), exact-frame jump recall **88.25/88.14%** (`gc`) & **89.09/89.06%** (`champ3`, Top-5 ±1 recall **98.7–98.8%**); **279/279** bins active (`H1 = 4.41–4.44`, 78–79% of max); clean ground-vs-air separation (`pitch` 15% ground → 51–53% air, `roll` 16% → 39–41%); zero tile-seam discontinuity; cross-split `gc`-vs-`champ3` cosine **0.999529**.
    - **BC Training Guidance:** Train on **100% of `valid == True` rows** (do **not** drop `conf < 0.30` — that's ~40% of frames, mostly steady ground with the highest boost accuracy `97.42–97.45%` due to equivalence mass spread) using **Top-5 soft cross-entropy** over renormalized `topk_probs` (captures **73% mass overall**, **86–99%** when `conf >= 0.30`).
  - **Output format (1:1 row-aligned with `shard_NNNNN.zst`, both players `col 0=player, col 1=opponent`):** `shard_NNNNN.idm.npz.zst` (~84 MB: `top1 uint16[N,2]`, `conf float16[N,2]`, `topk_ids uint16[N,2,5]`, `topk_probs float16[N,2,5]`, `valid bool[N]`, invalid sentinel `65535`) + `shard_NNNNN.idm.json`.
- **Next Step (`Rocket_BC`):** Integrate `v2-15hz-idm/` into `Rocket_BC` `loader.py` (Top-5 soft CE on all `valid == True` rows across both perspectives, plus `round(x) % 2 == 1` odd/even decoding for `jump/dodge/double_jump_active` and `[-1, -1, +1]` `ang_vel` sign fix).

---

## Summary of Verified Findings

Read [ACTION_ACCURACY.md](ACTION_ACCURACY.md) and [diagnostics/results/action_accuracy.json](diagnostics/results/action_accuracy.json) for full tables.

### 1. Prior Desktop RTX 3060 Baseline (Raw World Features, `idm.py`)
Trained on 630,150 labels (1,344 episodes), 6,544 held out, context 15/side, batch 256, `class_balance=0.5`.
- **Width 96, 3 layers, 20 ep** (297k params): **25.9 / 45.7 / 58.6%** exact top-1/3/5 (Nexto 26.8%, Added 20.7%).
- **Width 64, 2 layers, 100 compiled ep** (119k params): **25.2 / 44.9 / 58.1%** exact (~24.5s/ep compiled; gained only +1.1–1.5 pts over epoch 20 across three holdouts; jump-onset detection was 86–87%).

### 2. Action-to-Motion Ambiguity Dominates Raw Exact Top-1
- In a 260-transition sweep (`diagnostics/unique_fit.py`), only **65/260 (25%)** had a unique fitting bin among all 279; **195/260 (75%)** had multiple fits, and checking all 8 intermediate 120 Hz ticks resolved **0/195**.
- On **346 separately screened decisions** (`diagnostics/replay_sweep.py`, 45% exploration) graded with the 625k mixed car-relative MLP (`runs/observability/mix/mixed.pt`):
  - **35.5%** (123/346): Exact recorded bin.
  - **43.9%** (152/346): Differed *only* in grounded pitch/yaw/roll or empty-tank boost.
  - **10.4%** (36/346): Differed in another control yet reproduced the **exact same 8-tick RocketSim endpoint** within numerical tolerance.
  - **10.1%** (35/346): Produced a different physics endpoint → **89.9% (311/346) reproduced the observed simulator physics.**
  - On the **84/346 single-fit** decisions, exact top-1 was **85.7% (72/84)** vs **19.5% (51/262)** on multi-fit decisions.
- **One-step Bayes ceiling estimates (Nexto simulator only, not human replays)**:
  - Combining full 279-bin `fit` masks with Nexto's proposal probabilities and swap odds on the 346 cases gave **45.8%** expected / **46.5%** posterior-mode exact top-1 (~10 pts headroom above the MLP's 35.5%).
  - Granting an oracle all controls except the two audited inactive-control ambiguities over 53,810 labels gave **53.5%** exact top-1 at 45% swap (56.7% at 20% swap, 58.8% native).

### 3. Input Representation, Hidden State, Loss, and Data Scaling
Controlled 2-seed ablations (`diagnostics/accuracy.py`, 44,176 train / 9,634 val, 15 ep, 102k-param MLP):

| Change | Exact Top-1 | Two-Rule Compatible Top-1 |
|---|---:|---:|
| Normalized target-car state + diff (world) | 19.2% | 54.6% |
| Rescaled motion features (world) | 19.9% | 61.6% |
| **Car-relative body-frame motion features** | **25.4%** | **69.0%** |
| +27 simulator internals at start / +22 end events | 25.6% / 26.2% | 69.7% / 70.0% |
| +Inverse-sqrt class weights (`balance=0.5`) | 22.7% | 65.4% |
| +Two-rule equivalence loss | 23.7% | 70.2% |
| Smaller (37k) / Wider (269k) MLP on 44k labels | 24.5% / 24.1% | 67.5% / 68.3% |

- **Data beats epochs**: With body-frame features, 44k → 130k → 365k labels at 15 ep gave **25.5% → 30.3% → 32.9%** exact top-1; 45 epochs on 44k labels dropped to **23.8%**.
- **625,832-label mixed car-relative MLP** (`runs/observability/mix/mixed.pt`, 102k params, 6 snapshots): **32.8 / 50.1 / 60.6%** exact and **78.1 / 86.5 / 89.0%** two-rule compatible on 9,634 held-out 45%-swap decisions (**35.6%** exact on pure Nexto).
- **Where remaining real errors sit**: **Airborne / jumps / contact transitions** reached only **40.7%** two-rule compatible (1,222 of 2,110 misses from just 2,062 examples) vs **88.3%** on steady ground. Ground throttle accounted for 555/888 ground misses; fuel-available boost was **99.1%** accurate.
- **Equivalence-loss tradeoff** (earlier 39.9k-param paired probes): Ground rule improved ground-compatible top-1 from **41.6% → 49.7%** (top-5: 68.6% → 78.4%) while lowering exact top-1 on ground/single-fit because mass spreads over equivalent bins. Adding the empty-boost rule cut empty-tank boost-on bias from **71.0% → 48.3%** and nudged fuel-available boost accuracy from 78.1% → 79.5%.

### 4. BC 92-Dim Observation Builder vs Motion-Only MLP (Small CPU Prototype)
2-seed average on `runs/bc-obs-rollouts` (50,534 train / 14,524 val, 15 ep, context 2/side, `diagnostics/observation_model.py`):

| Model | Params | Exact Top-1 | Two-Rule Compat Top-1 | Ground Compat | Non-Ground Exact |
|---|---:|---:|---:|---:|---:|
| Small Transformer, world obs only | 91k | 18.1% | 55.8% | 67.4% | 6.8% |
| Small Transformer, BC `build_obs` only | 91k | 20.4% | 59.4% | 70.7% | 11.3% |
| Small Transformer, world obs + body motion | 91k | 22.5% | 65.3% | 77.2% | 15.0% |
| Small Transformer, BC `build_obs` + body motion | 91k | **23.6%** | **66.3%** | **78.1%** | **16.1%** |
| Motion-only MLP (`diagnostics/accuracy.py`) | 102k | **25.1%** | **69.1%** | **80.7%** | **19.7%** |

`build_obs` helped the Transformer (+2.2 exact alone, +1.0 with motion), but the small 1-layer Transformer with 2-frame context still trailed the motion-only MLP by 1.6 exact / 2.8 compatible points at 50k labels.

---

## Next Task: Large RTX 3060 GPU Experiment

Your job on the desktop RTX 3060 is to **design the best IDM-native input representation and architecture (free from the PPO/BC 92-dim `build_obs` constraint), train at scale, and rigorously evaluate it** so we get a true, unambiguous measurement of how good the model is despite many-to-one action-to-physics equivalence.

### Step 1: Verify Sync and Environment
1. Confirm all local Mac changes (`observations.py`, `diagnostics/*`, updated `idm.py`/`main.py`/`simulation.py`/`actions.py`) are present on the desktop.
2. Verify CUDA (`torch.cuda.is_available()`), `triton` (`--compile`), and `.local/nexto`.

### Step 2: Build One Unified Large Dataset + Fixed Counterfactual Physics Benchmark
Use 15 Hz RocketSim rollouts (`beta=0.65`) for apples-to-apples comparison against all prior benchmarks, recording `states[T+1, 41]`, `grounded_throughout`, and `empty_boost_throughout` in every episode (no need to restrict inputs to `observations[T+1, 2, 92]`; everything the IDM consumes should be derivable cleanly from replay-available physics `states[T+1, 41]`):
1. **Training pool (~1,200–1,400 episodes, ~600k–700k+ labels)**: Mix moderate exploration (~600–700 eps at `explore=0.20`) and high exploration (~600–700 eps at `explore=0.45`) with distinct seeds. Ensure zero episode overlap with any holdout.
2. **Three fixed episode holdouts** (never trained on, reused across all arms):
   - `native` (`explore=0.0`, 32 episodes)
   - `swap20` (`explore=0.20`, 32 episodes)
   - `swap45` (`explore=0.45`, 48 episodes)
3. **Dedicated Counterfactual Physics Truth Suite** (the core evaluation against many-to-one ambiguity):
   - Run a `diagnostics/replay_sweep.py`-style capture over ~60 fresh episodes (e.g., 30 `native` + 30 `swap45`), collecting **≥1,000 screened car decisions** with full 279-bin RocketSim `fit[279]` masks, Nexto proposal probabilities, sampler counts, and saved `states`/flags so **every GPU checkpoint can be evaluated on the exact same `fit[279]` truth table without re-running the 279-bin sweep**.
   - Also keep a small set of **multi-step rollout anchors** (e.g., 100–200 anchors across ground and airborne maneuvers) where we replay **5–10 consecutive predicted IDM actions** in RocketSim against the true trajectory, exposing hidden-state errors (handbrake ramp, jump/flip timers, aerial drift) that a single 1-step endpoint check can miss.

### Step 3: Design the Best IDM-Native Representation & Train Matched GPU Arms (`--device cuda --compile`)
Build a fast GPU training pipeline (CUDA + `--compile`, cosine LR schedule, best-checkpoint selection, `class_balance=0` default since `0.5` hurt both exact and compatible accuracy). Because IDM observations are independent of the BC/PPO policy, engineer the strongest **replay-available physics representation** directly from `states[T+1, 41]`:

- **Target IDM-Native Feature Upgrades** (extending `diagnostics/accuracy.py:features(states, "body")` to directly attack the known error buckets — airborne/jumps/contacts at 40.7% compatible, plus ground throttle & handbrake):
  - Keep all proven **car-relative body-frame motion features** (world-space $\Delta v, \Delta \omega$, constant-velocity position residual $\Delta p - v/15$, gravity-adjusted $\Delta v$, boost & $\Delta\text{boost}$, rotated into frame $t$).
  - Add **exact 3D orientation / rotation-delta cues** ($R_t^T R_{t+1}$ or axis-angle rotation vector in body frame) and **angular-acceleration / jerk** across neighboring intervals to sharpen airborne pitch/yaw/roll and flip detection.
  - Add **lateral-slip & speed-regime cues** (body-frame $v_{\text{fwd}}, v_{\text{right}}, v_{\text{up}}$, slip angle, speed magnitude vs supersonic threshold) to disambiguate handbrake/powerslide and ground throttle.
  - Add **arena surface proximity cues** derived purely from car `(x, y, z)` and `up` vector (distances to floor, side walls, back walls, ceiling) so the IDM immediately distinguishes floor, wall, ceiling, and free-flight physics.
  - Add **ball & opponent interaction / collision cues** in the target car's body frame (relative position, relative velocity, distances, and ball/opponent $\Delta v$ spikes during the interval) so the IDM does not mistake a ball touch or bump for a controller input.
  - Run a fast controlled feature ablation on a subset or early epochs to verify the upgraded IDM-native feature set genuinely beats the 41-dim `body` baseline before committing full multi-arm training.

- **Matched Full-Scale GPU Model Arms** (identical 600k+ training split, identical holdouts, identical counterfactual suite, `class_balance=0`):
  - **Arm 1 — Best IDM-Native Bidirectional Transformer (or Conv+Transformer Hybrid, Exact CE)**:
    - Uses the winning IDM-native per-interval features across a wider bidirectional context window (e.g., `before=8..15, after=8..15`), width `128–192`, `3–4` layers (~500k–2M params).
  - **Arm 2 — Same Best IDM-Native Architecture (Two-Rule Equivalence Loss)**:
    - Identical architecture, features, data, and seed as Arm 1, trained with `--ground-equivalence --empty-boost-equivalence`.
    - Answers at full scale whether equivalence training improves true physics-match rate and eliminates empty-tank boost bias, and quantifies any single-fit exact accuracy cost.
  - **Arm 3 — Scaled Non-Attention Baseline (ResNet-MLP or Multi-Scale 1D-TCN, Exact CE)**:
    - Trained on the exact same winning IDM-native features, context window, and 600k+ dataset.
    - Directly tests whether bidirectional self-attention actually beats a strong temporal ConvNet / ResNet-MLP once both use optimal IDM-native physics features at scale.
  - **Arm 4 (Reference) — Legacy Raw-World `idm.py` Transformer**:
    - Evaluate the existing desktop epoch-100 checkpoint (if compatible on `states[T+1,41]`) or train one matched raw-world arm on the new split so the before/after improvement is measured on identical holdouts.

Train until validation loss / two-rule compatible top-1 plateaus (expect ~20–40 epochs at ~15–40s/ep on the RTX 3060; save best checkpoint by validation loss AND best by two-rule compatible top-1).

### Step 4: Mandatory 4-Tier Evaluation Scorecard
Do **not** report raw exact top-1 in isolation. Evaluate every arm on the exact same holdouts and save full JSON metrics to `diagnostics/results/gpu_3060_experiment.json`:

1. **Tier 1 — True Physics-Match Rate (Counterfactual Suite, ≥1,000 screened decisions)**:
   - **1-step Physics-Reproducing Top-1** (`fit[pred] == True`): % of predictions that reproduce the exact 8-tick RocketSim endpoint.
   - **Single-Fit Exact Top-1** (`fit.sum() == 1`): Exact accuracy when physics uniquely determines one bin (zero ambiguity excuse).
   - **Multi-Fit Exact Top-1 vs One-Step Bayes Ceiling**: Model exact top-1 vs Bayes posterior mode (Nexto proposal × swap prior normalized over `fit[279]`) to measure remaining headroom.
   - **Physics-Miss Severity & 5–10-Step Rollout Drift**: When `fit[pred] == False`, report median/p90 position, velocity, and angular-velocity error; report multi-step rollout position/velocity divergence when chaining predicted IDM actions.
2. **Tier 2 — Full-Holdout Fast Proxy (`native`, `swap20`, `swap45`)**:
   - Exact Top-1/3/5 AND Two-Rule Compatible Top-1/3/5 across `all`, `nexto` (90 bins), and `added` (189 bins).
3. **Tier 3 — Regime, Per-Control, and Confidence Breakdown (BC Readiness)**:
   - Split **Steady Ground** vs **Airborne / Jumps / Contact Transitions** (our main error bucket: previously 88.3% vs 40.7%).
   - Per-control accuracy/F1: **jump onset F1**, **boost accuracy (fuel available)** + **empty-tank boost-on rate**, **throttle**, **steer**, **handbrake**, and **airborne pitch/yaw/roll**.
   - **Confidence–Coverage Curve**: Physics-match rate and exact accuracy at probability cutoffs `0.50 / 0.70 / 0.90`, separated by ground vs airborne.
4. **Tier 4 — BC-Shard Precision Stress Test**:
   - Evaluate the winning GPU checkpoint under float16 / whole-unit position rounding (matching `Rocket_BC` shards) to measure degradation. Do **not** label 1.5M human replays with a 15 Hz float32 checkpoint — use these results to decide the next step (10 Hz + float16-augmented training + contact-aware substitutions + small human-replay validation set with recorded inputs).
