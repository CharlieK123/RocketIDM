# Colab A100 Backblaze Pseudo-Labeling Guide

Label the full Backblaze `v2-15hz` corpus (`player` + `opponent` perspectives, Top-5 soft labels + confidence) using our winning **1-Pass Full-Sequence `SeqIDM`** (`prod_b2_seq_6m`, Epoch 20, 5.49M params — **4×–6× faster** than sliding-window AND beats it on real human jump detection & clean physics!).

---

## One-Time Setup in Google Colab

1. Open a new Colab notebook and select **Runtime → Change runtime type → A100 GPU** (High-RAM).
2. Click the **key icon (Secrets)** in the left Colab sidebar and add 3 secrets (toggle **"Notebook access"** ON for all 3):
   - `B2_BUCKET` (`BC-data-rl`)
   - `B2_KEY_ID` (**must be a Read & Write Application Key** on `BC-data-rl` so Colab can upload labeled shards back to Backblaze!)
   - `B2_APP_KEY`
3. Checkpoint is already hosted in `BC-data-rl` at `models/rocketidm_b2_seq_ep20.pt` (22 MB) and auto-downloads on first run.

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

## Cell 3 — Run 1-Pass `SeqIDM` Labeling (~12–15s/shard on A100, ~38s/shard on RTX 3060!)

### Single A100 Session (GC1+/SSL — 1,083 shards ≈ ~3.5–4.5 hrs)
```bash
!python /content/RocketIDM/production_b2/label_shards.py \
  --checkpoint /content/rocketidm_b2_seq_ep20.pt \
  --checkpoint-b2 models/rocketidm_b2_seq_ep20.pt \
  --b2-prefix v2-15hz/gc/ \
  --out-dir /content/idm_out/gc \
  --upload-prefix v2-15hz-idm/gc/ \
  --delete-local-after-upload \
  --perspectives both \
  --top-k 5 \
  --compile \
  --cpu-workers 10 \
  --dl-workers 12 \
  --prefetch-shards 48 \
  --ul-workers 8
```

*(For **Champ-3**, 455 shards ≈ ~1.5–2 hrs on A100 or ~4.8 hrs free on RTX 3060, swap `gc` → `champ3`!)*

### Parallel Multi-Colab A100 Tabs (e.g., 3 Tabs in Parallel = 3× Faster!)
Open 3 Colab A100 tabs and pass `--num-workers 3` with `--worker-id 0`, `1`, and `2` respectively — zero collisions:
```bash
# Tab 1: --worker-id 0 --num-workers 3
# Tab 2: --worker-id 1 --num-workers 3
# Tab 3: --worker-id 2 --num-workers 3
!python production_b2/label_shards.py \
  --checkpoint /content/rocketidm_b2_polish_ep12.pt \
  --checkpoint-b2 models/rocketidm_b2_polish_ep12.pt \
  --b2-prefix v2-15hz/champ3/ \
  --out-dir /content/idm_out/champ3 \
  --upload-prefix v2-15hz-idm/champ3/ \
  --delete-local-after-upload \
  --perspectives both \
  --top-k 5 \
  --compile \
  --cpu-workers 10 \
  --worker-id 0 \
  --num-workers 3
```

*(Swap `v2-15hz/champ3/` → `v2-15hz/gc/` and `--upload-prefix v2-15hz-idm/gc/` once Champ-3 finishes!)*

---

## Loading Labels in `Rocket_BC`

Every `shard_NNNNN.zst` gets a matching 1-to-1 row-aligned `shard_NNNNN.idm.npz.zst` + `shard_NNNNN.idm.json`:

```python
import io, numpy as np, zstandard as zstd

with open("shard_00000.idm.npz.zst", "rb") as f:
    lbl = np.load(io.BytesIO(zstd.ZstdDecompressor().decompress(f.read())))

# Arrays aligned 1-to-1 with shard_00000.zst rows [N, 70]:
#   lbl["top1"]       -> uint16[N, 2]     (col 0 = player, col 1 = opponent; 65535 = invalid boundary)
#   lbl["conf"]       -> float16[N, 2]    (Top-1 softmax probability)
#   lbl["topk_ids"]   -> uint16[N, 2, 5]  (Top-5 action IDs in actions_279.csv)
#   lbl["topk_probs"] -> float16[N, 2, 5] (Top-5 softmax probabilities)
#   lbl["valid"]      -> bool[N]          (True for valid transitions not crossing replay/goal resets)
```
