# Colab Backblaze `v2-15hz-idm-v2` Pseudo-Labeling Guide

Label the Backblaze `v2-15hz` corpus (`player` + `opponent` perspectives, Top-K soft labels + confidence) using our **1-Pass Full-Sequence `SeqIDM`** (`prod_b2_seq_6m`, Epoch 20, 5.49M params) with the verified `D = diag(1, 1, -1)` orientation repair, full 100-row receptive-field tiling (`overlap=100`), FP32 softmax normalization, and kickoff/teleport reset isolation.

> **Important:** Always write repaired labels to **`v2-15hz-idm-v2/`** — never mix with legacy pre-fix `v2-15hz-idm/` outputs.

---

## One-Time Setup in Google Colab

1. Open a new Colab notebook and select **Runtime → Change runtime type → L4 GPU** (~2.3 CU/hr, ~15s/shard, ~12–15 CU full corpus) or **A100 GPU** (~9.6 CU/hr, ~10s/shard).
2. Click the **key icon (Secrets)** in the left Colab sidebar and add 3 secrets (toggle **"Notebook access"** ON for all 3):
   - `B2_BUCKET` (`BC-data-rl`)
   - `B2_KEY_ID` (**must be a Read & Write Application Key** on `BC-data-rl`)
   - `B2_APP_KEY`
3. Checkpoint is hosted in `BC-data-rl` at `models/rocketidm_b2_seq_ep20.pt` (22 MB) and auto-downloads on first run.

---

## Cell 1 — Clone Repo & Install `zstandard`

```python
!rm -rf /content/RocketIDM
!git clone https://github.com/CharlieK123/RocketIDM.git /content/RocketIDM
%cd /content/RocketIDM
!pip install -q zstandard
import torch
print("GPU:", torch.cuda.get_device_name(0), "| VRAM:", round(torch.cuda.get_device_properties(0).total_memory / 1e9, 1), "GB")
```

---

## Cell 2 — Load Backblaze Secrets into Environment

```python
import os
from google.colab import userdata

for k in ("B2_BUCKET", "B2_KEY_ID", "B2_APP_KEY"):
    os.environ[k] = userdata.get(k)
print("Loaded B2 bucket:", os.environ["B2_BUCKET"])
```

---

## Cell 3 — Run 1-Pass `SeqIDM` Labeling into `v2-15hz-idm-v2/`

### 20-Shard Isolated Pilot (GC + Champ3, ~5 min on L4)
```bash
!python /content/RocketIDM/production_b2/label_shards.py \
  --checkpoint /content/rocketidm_b2_seq_ep20.pt \
  --checkpoint-b2 models/rocketidm_b2_seq_ep20.pt \
  --b2-prefix v2-15hz/gc/ \
  --out-dir /content/idm_out_v2/gc \
  --upload-prefix v2-15hz-idm-v2/gc/ \
  --max-shards 10 \
  --overwrite \
  --delete-local-after-upload \
  --perspectives both \
  --top-k 5 \
  --compile \
  --cpu-workers 8 \
  --dl-workers 6 \
  --prefetch-shards 24 \
  --ul-workers 4
```

### Full Corpus (GC1+/SSL 1,083 shards + Champ-3 455 shards)
```bash
!python /content/RocketIDM/production_b2/label_shards.py \
  --checkpoint /content/rocketidm_b2_seq_ep20.pt \
  --checkpoint-b2 models/rocketidm_b2_seq_ep20.pt \
  --b2-prefix v2-15hz/gc/ \
  --out-dir /content/idm_out_v2/gc \
  --upload-prefix v2-15hz-idm-v2/gc/ \
  --delete-local-after-upload \
  --perspectives both \
  --top-k 5 \
  --compile \
  --cpu-workers 8 \
  --dl-workers 6 \
  --prefetch-shards 48 \
  --ul-workers 4
```

*(For **Champ-3**, swap `gc` → `champ3`. For parallel multi-tab labeling, add `--num-workers 3 --worker-id 0/1/2` using the same `models/rocketidm_b2_seq_ep20.pt` checkpoint and `v2-15hz-idm-v2/` prefix.)*

---

## Loading Labels in `Rocket_BC`

Every `shard_NNNNN.zst` gets a 1-to-1 row-aligned `shard_NNNNN.idm.npz.zst` + `shard_NNNNN.idm.json`.
**Required `Rocket_BC` loader rules:**
1. Use the exact **279-row `actions_279.csv`** (SHA-256 `e3cd0f5c5045201232a3625f394508540ee53800ec2c1acf271e86eea2bfd495`) — do NOT index into legacy 300-row tables.
2. Apply the `D = diag(1, 1, -1)` repair once to **both** cars' raw `v2-15hz` orientations (`fwd *= [1,1,-1]`, `right *= [1,1,-1]`, `up *= [-1,-1,1]`) and keep `ang_vel = raw / 1000.0` at `[+1,+1,+1]`.
3. Decode `jump_active`, `dodge_active`, `double_jump_active` by parity (`round(x) % 2 == 1`, NOT `> 0`).
4. Mask `valid == True` (and sentinel `65535`) before gathering, and compute renormalized Top-K soft cross-entropy in `float32` over all 279 logits.

```python
import io, numpy as np, zstandard as zstd

with open("shard_00000.idm.npz.zst", "rb") as f:
    lbl = np.load(io.BytesIO(zstd.ZstdDecompressor().decompress(f.read())))

# Arrays aligned 1-to-1 with shard_00000.zst rows [N, 70]:
#   lbl["top1"]       -> uint16[N, 2]     (col 0 = player, col 1 = opponent; 65535 = invalid boundary)
#   lbl["conf"]       -> float16[N, 2]    (Top-1 softmax probability)
#   lbl["topk_ids"]   -> uint16[N, 2, K]  (Top-K action IDs in actions_279.csv)
#   lbl["topk_probs"] -> float16[N, 2, K] (Top-K FP32-normalized softmax probabilities)
#   lbl["valid"]      -> bool[N]          (True for clean valid transitions not crossing resets/gaps)
```
