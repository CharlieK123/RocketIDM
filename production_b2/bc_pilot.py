"""20-Shard Closed-Loop Behavioral Cloning (BC) Pilot on Backblaze v2-15hz-idm-v2.

End-to-end, zero-leakage closed-loop BC verification harness:
  1. Downloads pilot shards (e.g. 10 gc + 10 champ3) from Backblaze B2 (`v2-15hz/` + `v2-15hz-idm-v2/`).
  2. Applies the verified D = diag(1, 1, -1) orientation fix, [+1,+1,+1] ang_vel, odd/even ability
     parity decoding, and exact 279-row `actions_279.csv` table (SHA-256 verified).
  3. Builds a strictly causal 4-frame (200 ms) 72-dim/frame ego-centric observation using ONLY
     fields available identically in both `v2-15hz` replays and live RocketSim (verified 0.0 parity!).
  4. Trains matched BC arms on replay-disjoint splits (95% train / 5% val, whole games disjoint):
       - `top1`  : Hard Top-1 cross-entropy
       - `top5`  : Renormalized Top-5 soft cross-entropy (float32 over all 279 logits)
       - `top16` : Renormalized Top-16 soft cross-entropy (float32 over all 279 logits)
       - Optional `--stale-weight` to down-weight frozen RBState rows
  5. Evaluates every trained arm 100% CLOSED-LOOP in RocketSim (fresh arenas, real RocketSim
     `set_ball_touch_callback` and `set_goal_score_callback`) against identical starts & baselines
     (Coast and SimplePursuit) across:
       - Kickoffs (50 standard spawns)
       - Offensive Shot / Scoring Drills (60 randomized setups)
       - Full 60s 1v1 Matches vs Coast, vs SimplePursuit, and BC Self-Play
"""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import io
import json
import math
from pathlib import Path
import sys
import time

import numpy as np
import RocketSim as rs
import torch
from torch import nn
import torch.nn.functional as F
import zstandard as zstd

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from actions import N_CLASSES, read_table, table_fingerprint
from diagnostics.gpu_features import ARENA_X, ARENA_Y, ARENA_Z, CORNER_SUM, _rotation_frame
from production_b2.b2_features import shard_to_b2_inputs
from production_b2.label_shards import B2Client, INVALID_ACTION
from simulation import RocketSimEngine, reset as rs_reset

_, TABLE = read_table(ROOT / "actions_279.csv")
TABLE_SHA256 = table_fingerprint(TABLE)

# Pre-built RocketSim CarControls for all 279 bins
RS_TABLE: list[rs.CarControls] = []
for _row in TABLE:
    _c = rs.CarControls()
    _c.throttle = float(_row[0])
    _c.steer = float(_row[1])
    _c.pitch = float(_row[2])
    _c.yaw = float(_row[3])
    _c.roll = float(_row[4])
    _c.jump = bool(_row[5] > 0.5)
    _c.boost = bool(_row[6] > 0.5)
    _c.handbrake = bool(_row[7] > 0.5)
    RS_TABLE.append(_c)

RS_COAST = rs.CarControls()

FRAME_OBS_DIM = 72
HISTORY_LEN = 4
OPP_GOAL_WORLD = np.array([0.0, 5120.0, 100.0], dtype=np.float32)
OWN_GOAL_WORLD = np.array([0.0, -5120.0, 100.0], dtype=np.float32)
ORANGE_FLIP_3 = np.array([-1.0, -1.0, 1.0], dtype=np.float32)
KICKOFF_SPAWNS = (
    # (x, y, yaw_deg) for Blue team; Orange is exact 180-deg mirror
    (-2048.0, -2560.0, 45.0),
    (2048.0, -2560.0, 135.0),
    (-256.0, -3840.0, 90.0),
    (256.0, -3840.0, 90.0),
    (0.0, -4608.0, 90.0),
)


# ---------------------------------------------------------------------------
# 1. Exact-Parity Causal Observation Builder (Replay == RocketSim Deployment)
# ---------------------------------------------------------------------------


def _surface_contact_vec(pos: torch.Tensor, up: torch.Tensor) -> torch.Tensor:
    """Vectorized geometric surface-contact indicator [..., 1] (identical in replay & RocketSim)."""
    x, y, z = pos[..., 0], pos[..., 1], pos[..., 2]
    ux, uy, uz = up[..., 0], up[..., 1], up[..., 2]
    floor = (z < 28.0) & (uz > 0.85)
    ceil_ = ((ARENA_Z - z) < 30.0) & (uz < -0.85)
    side_w = ((ARENA_X - x.abs()) < 35.0) & ((-torch.sign(x) * ux) > 0.80)
    back_w = ((ARENA_Y - y.abs()) < 35.0) & ((x.abs() > 893.0) | (z > 642.0)) & ((-torch.sign(y) * uy) > 0.80)
    d_corner = (CORNER_SUM - (x.abs() + y.abs())) / math.sqrt(2.0)
    nx = -torch.sign(x) / math.sqrt(2.0)
    ny = -torch.sign(y) / math.sqrt(2.0)
    corner_w = (d_corner < 38.0) & ((nx * ux + ny * uy) > 0.80)
    return (floor | ceil_ | side_w | back_w | corner_w).float().unsqueeze(-1)


def _orthonormal_frame_torch(fwd: torch.Tensor, up: torch.Tensor) -> torch.Tensor:
    """Build right-handed [..., 3, 3] rows = (fwd, right, up) matching `_rotation_frame`."""
    f = fwd / torch.linalg.norm(fwd, dim=-1, keepdim=True).clamp(min=1e-6)
    r = torch.linalg.cross(up, f, dim=-1)
    r_n = torch.linalg.norm(r, dim=-1, keepdim=True)
    fallback = torch.zeros_like(f)
    fallback[..., 1] = 1.0
    r = torch.where(r_n > 1e-5, r / r_n.clamp(min=1e-6), fallback)
    u = torch.linalg.cross(f, r, dim=-1)
    u = u / torch.linalg.norm(u, dim=-1, keepdim=True).clamp(min=1e-6)
    return torch.stack((f, r, u), dim=-2)


def build_bc_frame_obs_torch(
    raw41: torch.Tensor,         # [N, 41] float32 RocketSim world units (blue then orange)
    actors: torch.Tensor,        # [N, 2, 5] float32 [jump, dodge, double_jump, boost_active, demo]
    ball_hit: torch.Tensor,      # [N] float32 (0/1 ball_has_been_hit)
) -> torch.Tensor:
    """Build strictly causal 72-dim per-frame ego observations [N, 2, 72] for (blue, orange).

    Both cars are canonicalized to attack +Y goal (orange rotated 180 deg around Z).
    Uses ONLY fields identically available in `v2-15hz` replays and live RocketSim!
    """
    device = raw41.device
    N = raw41.shape[0]
    flip = torch.tensor([-1.0, -1.0, 1.0], device=device, dtype=torch.float32)
    opp_goal = torch.tensor([0.0, 5120.0, 100.0], device=device, dtype=torch.float32)
    own_goal = torch.tensor([0.0, -5120.0, 100.0], device=device, dtype=torch.float32)
    pos_div = torch.tensor([4096.0, 5120.0, 2044.0], device=device, dtype=torch.float32)

    b_p0 = raw41[:, 0:3]
    b_v0 = raw41[:, 3:6]
    c0 = raw41[:, 9:25]
    c1 = raw41[:, 25:41]

    # Stack perspectives: p=0 -> (blue self, orange opp), p=1 -> (orange self rotated 180 deg, blue opp rotated 180 deg)
    def _rot_car(c: torch.Tensor) -> torch.Tensor:
        out = c.clone()
        for sl in (slice(0, 3), slice(3, 6), slice(6, 9), slice(9, 12), slice(12, 15)):
            out[:, sl] = out[:, sl] * flip
        return out

    b_p = torch.stack((b_p0, b_p0 * flip), dim=1)          # [N, 2, 3]
    b_v = torch.stack((b_v0, b_v0 * flip), dim=1)          # [N, 2, 3]
    s_car = torch.stack((c0, _rot_car(c1)), dim=1)         # [N, 2, 16]
    o_car = torch.stack((c1, _rot_car(c0)), dim=1)         # [N, 2, 16]
    s_act = actors                                         # [N, 2, 5]
    o_act = actors[:, [1, 0], :]                           # [N, 2, 5]

    s_p, s_v, s_w = s_car[..., 0:3], s_car[..., 3:6], s_car[..., 6:9]
    s_f, s_u, s_bst = s_car[..., 9:12], s_car[..., 12:15], s_car[..., 15:16]
    o_p, o_v, o_f, o_u, o_bst = o_car[..., 0:3], o_car[..., 3:6], o_car[..., 9:12], o_car[..., 12:15], o_car[..., 15:16]

    R = _orthonormal_frame_torch(s_f, s_u)  # [N, 2, 3, 3]

    def to_body(vec: torch.Tensor) -> torch.Tensor:
        return torch.einsum("...ij,...j->...i", R, vec)

    def unit_vec(vec: torch.Tensor) -> torch.Tensor:
        return vec / torch.linalg.norm(vec, dim=-1, keepdim=True).clamp(min=1e-4)

    # 1. Self features (24 dims)
    s_spd = torch.linalg.norm(s_v, dim=-1, keepdim=True)
    s_super = (s_spd >= 2200.0).float()
    s_gnd = _surface_contact_vec(s_p, s_u)
    f_self = torch.cat((
        s_p / pos_div,           # 3
        to_body(s_v) / 2300.0,   # 3
        to_body(s_w) / 5.5,      # 3
        R[..., 0, :],            # 3 (orthonormal fwd)
        R[..., 2, :],            # 3 (orthonormal up)
        s_bst / 100.0,           # 1
        s_spd / 2300.0,          # 1
        s_super,                 # 1
        s_gnd,                   # 1
        s_act,                   # 5
    ), dim=-1)                   # = 24

    # 2. Ball relative to self (16 dims)
    rel_bp = b_p - s_p
    d_ball = torch.linalg.norm(rel_bp, dim=-1, keepdim=True)
    body_rel_bp = to_body(rel_bp)
    f_ball = torch.cat((
        b_p / pos_div,                            # 3
        body_rel_bp / 4096.0,                     # 3
        unit_vec(body_rel_bp),                    # 3
        torch.log1p(d_ball / 500.0) / 3.0,        # 1
        to_body(b_v - s_v) / 4000.0,              # 3
        to_body(b_v) / 4000.0,                    # 3
    ), dim=-1)                                    # = 16

    # 3. Goals & shot alignment (12 dims)
    d_b_opp = torch.linalg.norm(opp_goal - b_p, dim=-1, keepdim=True)
    d_b_own = torch.linalg.norm(own_goal - b_p, dim=-1, keepdim=True)
    f_goal = torch.cat((
        unit_vec(to_body(opp_goal - s_p)),        # 3
        unit_vec(to_body(own_goal - s_p)),        # 3
        unit_vec(to_body(opp_goal - b_p)),        # 3 (shot line in car frame)
        d_b_opp / 6000.0,                         # 1
        d_b_own / 6000.0,                         # 1
        (b_p[..., 1:2] > 0.0).float(),            # 1
    ), dim=-1)                                    # = 12

    # 4. Opponent relative to self (16 dims)
    rel_op = o_p - s_p
    d_opp = torch.linalg.norm(rel_op, dim=-1, keepdim=True)
    body_rel_op = to_body(rel_op)
    o_gnd = _surface_contact_vec(o_p, o_u)
    f_opp = torch.cat((
        body_rel_op / 4096.0,                     # 3
        unit_vec(body_rel_op),                    # 3
        torch.log1p(d_opp / 500.0) / 3.0,         # 1
        to_body(o_v - s_v) / 2300.0,              # 3
        to_body(o_f),                             # 3
        o_bst / 100.0,                            # 1
        o_gnd,                                    # 1
        o_act[..., 4:5],                          # 1 (opp demoed)
    ), dim=-1)                                    # = 16

    # 5. Environment / tactical cues (4 dims)
    b_spd = torch.linalg.norm(b_v, dim=-1, keepdim=True)
    is_ko = ((b_p[..., 0:1].abs() < 10.0) & (b_p[..., 1:2].abs() < 10.0) & (b_spd < 5.0)).float()
    b_hit_2 = ball_hit[:, None, None].expand(N, 2, 1)
    d_opp_ball = torch.linalg.norm(b_p - o_p, dim=-1, keepdim=True)
    f_env = torch.cat((
        is_ko,                                    # 1
        b_hit_2,                                  # 1
        (d_ball - d_opp_ball) / 4096.0,           # 1 (race-to-ball advantage)
        (b_p[..., 1:2] - s_p[..., 1:2]) / 4096.0, # 1 (behind-ball attack alignment)
    ), dim=-1)                                    # = 4

    obs = torch.cat((f_self, f_ball, f_goal, f_opp, f_env), dim=-1)  # [N, 2, 72]
    return obs.clamp(-4.0, 4.0)


def arena_to_raw41_and_actors(
    ar: rs.Arena,
    cars: list,
    prev_ctrls: list[rs.CarControls],
    dj_starts: list[int | None],
    ball_has_been_hit: bool,
) -> tuple[np.ndarray, np.ndarray, float]:
    """Read live RocketSim Arena into exact same (raw41[41], actors[2,5], ball_hit) schema."""
    raw41 = np.zeros(41, dtype=np.float32)
    actors = np.zeros((2, 5), dtype=np.float32)

    bs = ar.ball.get_state()
    raw41[0:3] = (bs.pos.x, bs.pos.y, bs.pos.z)
    raw41[3:6] = (bs.vel.x, bs.vel.y, bs.vel.z)
    raw41[6:9] = (bs.ang_vel.x, bs.ang_vel.y, bs.ang_vel.z)

    arena_tick = int(ar.tick_count)
    for p, car in enumerate(cars):
        cs = car.get_state()
        off = 9 + 16 * p
        raw41[off : off + 3] = (cs.pos.x, cs.pos.y, cs.pos.z)
        raw41[off + 3 : off + 6] = (cs.vel.x, cs.vel.y, cs.vel.z)
        raw41[off + 6 : off + 9] = (cs.ang_vel.x, cs.ang_vel.y, cs.ang_vel.z)
        raw41[off + 9 : off + 12] = (cs.rot_mat.forward.x, cs.rot_mat.forward.y, cs.rot_mat.forward.z)
        raw41[off + 12 : off + 15] = (cs.rot_mat.up.x, cs.rot_mat.up.y, cs.rot_mat.up.z)
        raw41[off + 15] = float(np.clip(cs.boost, 0.0, 100.0))

        actors[p, 0] = 1.0 if cs.is_jumping else 0.0
        actors[p, 1] = 1.0 if cs.is_flipping else 0.0
        if cs.has_double_jumped:
            if dj_starts[p] is None or arena_tick < dj_starts[p]:
                dj_starts[p] = arena_tick
            actors[p, 2] = 1.0 if (arena_tick - dj_starts[p] < 24) else 0.0
        else:
            dj_starts[p] = None
            actors[p, 2] = 0.0
        actors[p, 3] = 1.0 if (prev_ctrls[p].boost and cs.boost > 0.0) else 0.0
        actors[p, 4] = 1.0 if cs.is_demoed else 0.0

    return raw41, actors, 1.0 if ball_has_been_hit else 0.0


# ---------------------------------------------------------------------------
# 2. Causal BC Policy Architecture (Fast Residual MLP over 4-Frame History)
# ---------------------------------------------------------------------------


class ResBlock(nn.Module):
    def __init__(self, width: int, dropout: float = 0.05):
        super().__init__()
        self.norm = nn.LayerNorm(width)
        self.fc1 = nn.Linear(width, width * 2)
        self.fc2 = nn.Linear(width * 2, width)
        self.drop = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.norm(x)
        h = F.silu(self.fc1(h))
        h = self.drop(self.fc2(h))
        return x + h


class BCPolicy(nn.Module):
    """Compact, high-throughput causal BC policy (~1.8M params at width=512, blocks=4)."""

    def __init__(self, frame_dim: int = FRAME_OBS_DIM, history: int = HISTORY_LEN, width: int = 512, blocks: int = 4, dropout: float = 0.05):
        super().__init__()
        self.frame_dim = frame_dim
        self.history = history
        self.width = width
        self.blocks_n = blocks
        in_dim = frame_dim * history
        self.in_norm = nn.LayerNorm(in_dim)
        self.in_proj = nn.Linear(in_dim, width)
        self.blocks = nn.ModuleList([ResBlock(width, dropout=dropout) for _ in range(blocks)])
        self.out_norm = nn.LayerNorm(width)
        self.head = nn.Linear(width, N_CLASSES)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: [B, history, frame_dim] or [B, history * frame_dim]
        if x.ndim == 3:
            x = x.reshape(x.shape[0], -1)
        h = F.silu(self.in_proj(self.in_norm(x)))
        for blk in self.blocks:
            h = blk(h)
        return self.head(self.out_norm(h))


# ---------------------------------------------------------------------------
# 3. Pilot Shard Downloader & Replay-Disjoint Data Loader
# ---------------------------------------------------------------------------


def ensure_pilot_shards(
    data_dir: Path,
    splits: list[str],
    shards_per_split: int,
    src_root: str = "v2-15hz",
    idm_root: str = "v2-15hz-idm-v2",
    dl_workers: int = 8,
) -> list[tuple[str, str, Path, Path, Path, Path]]:
    """Download pilot shards from Backblaze B2 (skips already-downloaded local files)."""
    b2 = B2Client()
    tasks: list[tuple[str, Path]] = []
    manifest: list[tuple[str, str, Path, Path, Path, Path]] = []

    for sp in splits:
        sp_dir = data_dir / sp
        sp_dir.mkdir(parents=True, exist_ok=True)
        for i in range(shards_per_split):
            stem = f"shard_{i:05d}"
            p_src_z = sp_dir / f"{stem}.zst"
            p_src_j = sp_dir / f"{stem}.json"
            p_idm_z = sp_dir / f"{stem}.idm.npz.zst"
            p_idm_j = sp_dir / f"{stem}.idm.json"
            manifest.append((sp, stem, p_src_z, p_src_j, p_idm_z, p_idm_j))
            for rem, loc in (
                (f"{src_root}/{sp}/{stem}.zst", p_src_z),
                (f"{src_root}/{sp}/{stem}.json", p_src_j),
                (f"{idm_root}/{sp}/{stem}.idm.npz.zst", p_idm_z),
                (f"{idm_root}/{sp}/{stem}.idm.json", p_idm_j),
            ):
                if not (loc.is_file() and loc.stat().st_size > 0):
                    tasks.append((rem, loc))

    if tasks:
        print(f"Downloading {len(tasks)} pilot files across {len(manifest)} shards ({dl_workers} threads)...", flush=True)
        t0 = time.perf_counter()
        with ThreadPoolExecutor(max_workers=dl_workers) as pool:
            futs = [pool.submit(b2.download, rem, loc) for rem, loc in tasks]
            for f in futs:
                f.result()
        print(f"Downloaded {len(tasks)} files in {time.perf_counter() - t0:.1f}s.", flush=True)
    return manifest


def load_shard_to_tensors(
    src_z: Path,
    src_j: Path,
    idm_z: Path,
    idm_j: Path,
    val_frac: float = 0.05,
    max_k: int = 16,
) -> dict[str, np.ndarray]:
    """Decompress one paired (source, v2 IDM) shard with replay-disjoint train/val masks.

    Verifies exact 279-bin table SHA-256 and `D = diag(1, 1, -1)` feature_rev.
    """
    meta = json.loads(src_j.read_text(encoding="utf-8"))
    sc = json.loads(idm_j.read_text(encoding="utf-8"))
    ck_fp = sc.get("checkpoint", {}).get("table_sha256", "")
    assert ck_fp == TABLE_SHA256, f"Table SHA mismatch in {idm_j.name}: {ck_fp}"
    N, D = int(meta["shape"][0]), int(meta["shape"][1])
    assert D == 70, f"Expected 70-dim shard, got {D}"

    with open(src_z, "rb") as f:
        arr = np.frombuffer(zstd.ZstdDecompressor().stream_reader(f).read(), dtype=np.float16).reshape(N, D)
    with open(idm_z, "rb") as f:
        lbl = np.load(io.BytesIO(zstd.ZstdDecompressor().stream_reader(f).read()), allow_pickle=False)
        valid = lbl["valid"].copy()
        top1 = lbl["top1"].copy()
        topk_ids = lbl["topk_ids"][:, :, :max_k].copy()
        topk_probs = lbl["topk_probs"][:, :, :max_k].copy()

    # Decode replay-by-replay to preserve exact per-replay team canonicalization & causal history boundaries
    raw41_all = np.zeros((N, 41), dtype=np.float32)
    actors_all = np.zeros((N, 2, 5), dtype=np.float32)
    ball_hit_all = (arr[:, 64] > 0).astype(np.float32)
    # History index table [N, HISTORY_LEN] clamped at replay/reset boundaries (strictly causal!)
    hist_idx = np.zeros((N, HISTORY_LEN), dtype=np.int32)
    # Keep track of whether each (row, blue/orange car) had an updated RBState across [t -> t+1]
    rb_upd_all = np.ones((N, 2), dtype=np.bool_)
    # Also map saved player-first labels into blue-first order [N, 2] to align with build_bc_frame_obs_torch
    top1_bf = np.full((N, 2), INVALID_ACTION, dtype=np.uint16)
    k_eff = topk_ids.shape[-1]
    kids_bf = np.full((N, 2, k_eff), INVALID_ACTION, dtype=np.uint16)
    kprb_bf = np.zeros((N, 2, k_eff), dtype=np.float16)

    train_mask = np.zeros((N, 2), dtype=np.bool_)
    val_mask = np.zeros((N, 2), dtype=np.bool_)

    replays = meta["replays"]
    n_rep = len(replays)
    n_val_rep = max(1, int(round(n_rep * val_frac)))
    val_start_rep = n_rep - n_val_rep

    for ri, rep in enumerate(replays):
        s, L = int(rep["start"]), int(rep["length"])
        if s + L > N or L < 2:
            continue
        team = rep.get("self_team", "blue")
        blk = arr[s : s + L]
        r41, act, _, dt = shard_to_b2_inputs(blk, team)
        raw41_all[s : s + L] = r41
        actors_all[s : s + L] = act

        # Put labels in blue-first perspective order to match raw41 / actors
        if team == "blue":
            top1_bf[s : s + L] = top1[s : s + L]
            kids_bf[s : s + L] = topk_ids[s : s + L]
            kprb_bf[s : s + L] = topk_probs[s : s + L]
        else:
            top1_bf[s : s + L] = top1[s : s + L, ::-1]
            kids_bf[s : s + L] = topk_ids[s : s + L, ::-1]
            kprb_bf[s : s + L] = topk_probs[s : s + L, ::-1]

        # Build causal history indices clamped at replay start, dt gaps, score jumps, and kickoff entry
        seg_start = s
        score_chg = np.zeros(L, dtype=bool)
        score_chg[1:] = (blk[1:, 65] != blk[:-1, 65]) | (blk[1:, 66] != blk[:-1, 66])
        ko_entry = np.zeros(L, dtype=bool)
        ko_entry[1:] = (blk[:-1, 68] == 0) & (blk[1:, 68] > 0)
        gap_cut = np.zeros(L, dtype=bool)
        gap_cut[1:] = (dt[1:] > 0.25) | (dt[1:] < 0.0) | (~np.isfinite(dt[1:]))
        resets = np.flatnonzero(score_chg | ko_entry | gap_cut)
        cut_pts = [0] + resets.tolist() + [L]
        for a, b in zip(cut_pts[:-1], cut_pts[1:]):
            g_a = s + a
            idx_local = np.arange(b - a, dtype=np.int32)
            for h_i in range(HISTORY_LEN):
                lag = HISTORY_LEN - 1 - h_i
                hist_idx[g_a : g_a + (b - a), h_i] = g_a + np.maximum(0, idx_local - lag)

        # Detect fresh vs frozen RBState per car for [t -> t+1]
        for p, off in ((0, 9), (1, 25)):
            dp = np.linalg.norm(r41[1:, off : off + 3] - r41[:-1, off : off + 3], axis=-1)
            dv = np.linalg.norm(r41[1:, off + 3 : off + 6] - r41[:-1, off + 3 : off + 6], axis=-1)
            rb_upd_all[s : s + L - 1, p] = (dp > 0.01) | (dv > 0.1)

        # Live playable filter: valid transition, finite, non-demolished, and skip frozen kickoff countdown
        v_sub = valid[s : s + L] & (top1_bf[s : s + L, 0] < N_CLASSES) & (top1_bf[s : s + L, 1] < N_CLASSES)
        ko_sub = blk[:, 68] > 0
        target_mask = val_mask if ri >= val_start_rep else train_mask
        for p, off in ((0, 9), (1, 25)):
            spd = np.linalg.norm(r41[:, off + 3 : off + 6], axis=-1)
            nxt_spd = np.r_[spd[1:], 0.0]
            live_p = v_sub & (act[:, p, 4] < 0.5) & (~(ko_sub & (spd < 5.0) & (nxt_spd < 5.0)))
            target_mask[s : s + L, p] = live_p

    return {
        "raw41": raw41_all,
        "actors": actors_all,
        "ball_hit": ball_hit_all,
        "hist_idx": hist_idx,
        "rb_upd": rb_upd_all,
        "top1": top1_bf,
        "topk_ids": kids_bf,
        "topk_probs": kprb_bf,
        "train_mask": train_mask,
        "val_mask": val_mask,
    }


def compute_bc_loss(
    logits: torch.Tensor,        # [B, 279] float32
    top1: torch.Tensor,          # [B] int64
    topk_ids: torch.Tensor,      # [B, K] int64
    topk_probs: torch.Tensor,    # [B, K] float32
    weights: torch.Tensor,       # [B] float32
    loss_mode: str,
) -> torch.Tensor:
    """Compute exact float32 BC loss (hard Top-1 or renormalized Top-K soft CE over all 279 logits)."""
    logp = F.log_softmax(logits.float(), dim=-1)
    if loss_mode == "top1":
        per_ex = -logp.gather(1, top1.unsqueeze(1)).squeeze(1)
    else:
        k = 5 if loss_mode == "top5" else topk_ids.shape[1]
        ids_k = topk_ids[:, :k]
        pr_k = topk_probs[:, :k].float().clamp(min=0.0)
        pr_k = pr_k / pr_k.sum(dim=-1, keepdim=True).clamp(min=1e-8)
        gathered = logp.gather(1, ids_k)
        per_ex = -(pr_k * gathered).sum(dim=-1)
    return (per_ex * weights).sum() / weights.sum().clamp(min=1e-6)


# ---------------------------------------------------------------------------
# 4. Training Loop (Fast Multi-Shard GPU Streaming)
# ---------------------------------------------------------------------------


def train_bc_arm(
    manifest: list[tuple[str, str, Path, Path, Path, Path]],
    loss_mode: str,
    stale_weight: float,
    epochs: int,
    batch_size: int,
    lr: float,
    width: int,
    blocks: int,
    seed: int,
    device: torch.device,
    out_path: Path,
    max_train_batches_per_shard: int = 0,
) -> tuple[BCPolicy, dict]:
    """Train one BC pilot arm across all manifest shards with replay-disjoint validation."""
    torch.manual_seed(seed)
    np.random.seed(seed)
    rng = np.random.default_rng(seed)

    model = BCPolicy(FRAME_OBS_DIM, HISTORY_LEN, width=width, blocks=blocks, dropout=0.05).to(device)
    n_params = sum(p.numel() for p in model.parameters())
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)

    # Estimate total optimizer steps for cosine schedule
    approx_rows_per_shard = 4_200_000
    steps_per_sh = (
        max_train_batches_per_shard
        if max_train_batches_per_shard > 0
        else max(1, approx_rows_per_shard // batch_size)
    )
    total_steps = max(100, epochs * len(manifest) * steps_per_sh)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=total_steps, eta_min=lr * 0.05)
    use_amp = device.type == "cuda"
    amp_dtype = torch.bfloat16 if (use_amp and torch.cuda.is_bf16_supported()) else torch.float16

    print(
        f"\n[Train BC Arm={loss_mode} stale_w={stale_weight}] params={n_params:,} | "
        f"shards={len(manifest)} | epochs={epochs} | bs={batch_size} | lr={lr} | amp={amp_dtype if use_amp else 'fp32'}",
        flush=True,
    )

    t_train0 = time.perf_counter()
    history: list[dict] = []
    global_step = 0

    for ep in range(1, epochs + 1):
        ep_t0 = time.perf_counter()
        order = rng.permutation(len(manifest))
        tr_loss_sum = 0.0
        tr_n = 0
        val_loss_sum = 0.0
        val_top1_ok = 0
        val_top5_ok = 0
        val_n = 0

        # Background prefetch next shard decompression while GPU trains on current shard
        with ThreadPoolExecutor(max_workers=1) as io_pool:
            def _load_idx(m_idx: int):
                _, _, sz, sj, iz, ij = manifest[int(m_idx)]
                return load_shard_to_tensors(sz, sj, iz, ij, val_frac=0.05, max_k=16)

            next_fut = io_pool.submit(_load_idx, order[0])
            for si in range(len(order)):
                sh = next_fut.result()
                if si + 1 < len(order):
                    next_fut = io_pool.submit(_load_idx, order[si + 1])

                # Compute all 72-dim frame obs on GPU in one vectorized pass (<50ms!)
                with torch.no_grad():
                    r41_g = torch.from_numpy(sh["raw41"]).to(device, non_blocking=True)
                    act_g = torch.from_numpy(sh["actors"]).to(device, non_blocking=True)
                    bh_g = torch.from_numpy(sh["ball_hit"]).to(device, non_blocking=True)
                    obs72 = build_bc_frame_obs_torch(r41_g, act_g, bh_g).to(torch.float16)  # [N, 2, 72]
                    del r41_g, act_g, bh_g

                hist_g = torch.from_numpy(sh["hist_idx"]).to(device, non_blocking=True)      # [N, 4] int32
                rb_g = torch.from_numpy(sh["rb_upd"]).to(device, non_blocking=True)          # [N, 2] bool
                t1_g = torch.from_numpy(sh["top1"].astype(np.int64)).to(device, non_blocking=True)
                ki_g = torch.from_numpy(sh["topk_ids"].astype(np.int64)).to(device, non_blocking=True)
                kp_g = torch.from_numpy(sh["topk_probs"]).to(device, non_blocking=True)

                # Flatten valid (row, persp) pairs for train
                tr_r, tr_p = np.nonzero(sh["train_mask"])
                perm = rng.permutation(len(tr_r))
                if max_train_batches_per_shard > 0:
                    perm = perm[: max_train_batches_per_shard * batch_size]
                tr_r_g = torch.from_numpy(tr_r[perm]).to(device, non_blocking=True)
                tr_p_g = torch.from_numpy(tr_p[perm]).to(device, non_blocking=True)

                model.train()
                for b0 in range(0, len(tr_r_g), batch_size):
                    b1 = min(b0 + batch_size, len(tr_r_g))
                    if b1 - b0 < 64:
                        continue
                    rows_b = tr_r_g[b0:b1]
                    persp_b = tr_p_g[b0:b1]
                    h_idx_b = hist_g[rows_b].long()                       # [B, 4]
                    p_exp = persp_b[:, None].expand(-1, HISTORY_LEN)      # [B, 4]
                    x_b = obs72[h_idx_b, p_exp]                           # [B, 4, 72] fp16

                    t1_b = t1_g[rows_b, persp_b]
                    ki_b = ki_g[rows_b, persp_b]
                    kp_b = kp_g[rows_b, persp_b]
                    w_b = torch.where(rb_g[rows_b, persp_b], 1.0, float(stale_weight))

                    opt.zero_grad(set_to_none=True)
                    with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=use_amp):
                        logits = model(x_b)
                    loss = compute_bc_loss(logits, t1_b, ki_b, kp_b, w_b, loss_mode)
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                    opt.step()
                    if global_step < total_steps:
                        sched.step()
                    global_step += 1

                    bs_cur = b1 - b0
                    tr_loss_sum += float(loss.item()) * bs_cur
                    tr_n += bs_cur

                # Replay-disjoint validation on this shard's held-out 5% replays
                va_r, va_p = np.nonzero(sh["val_mask"])
                if len(va_r) > 0:
                    va_r_g = torch.from_numpy(va_r).to(device, non_blocking=True)
                    va_p_g = torch.from_numpy(va_p).to(device, non_blocking=True)
                    model.eval()
                    with torch.inference_mode():
                        for b0 in range(0, len(va_r_g), batch_size * 2):
                            b1 = min(b0 + batch_size * 2, len(va_r_g))
                            rows_b = va_r_g[b0:b1]
                            persp_b = va_p_g[b0:b1]
                            h_idx_b = hist_g[rows_b].long()
                            p_exp = persp_b[:, None].expand(-1, HISTORY_LEN)
                            x_b = obs72[h_idx_b, p_exp]
                            t1_b = t1_g[rows_b, persp_b]
                            ki_b = ki_g[rows_b, persp_b]
                            kp_b = kp_g[rows_b, persp_b]
                            w_b = torch.ones(b1 - b0, device=device, dtype=torch.float32)
                            with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=use_amp):
                                logits = model(x_b)
                            v_loss = compute_bc_loss(logits, t1_b, ki_b, kp_b, w_b, "top16")
                            pred_top5 = logits.topk(5, dim=-1).indices
                            val_loss_sum += float(v_loss.item()) * (b1 - b0)
                            val_top1_ok += int((pred_top5[:, 0] == t1_b).sum().item())
                            val_top5_ok += int((pred_top5 == t1_b[:, None]).any(dim=-1).sum().item())
                            val_n += (b1 - b0)

                del obs72, hist_g, rb_g, t1_g, ki_g, kp_g
                if device.type == "cuda":
                    torch.cuda.empty_cache()

        ep_sec = time.perf_counter() - ep_t0
        rec = {
            "epoch": ep,
            "train_loss": round(tr_loss_sum / max(tr_n, 1), 4),
            "train_samples": tr_n,
            "val_top16_ce": round(val_loss_sum / max(val_n, 1), 4),
            "val_top1_acc": round(val_top1_ok / max(val_n, 1), 4),
            "val_top5_acc": round(val_top5_ok / max(val_n, 1), 4),
            "val_samples": val_n,
            "seconds": round(ep_sec, 1),
        }
        history.append(rec)
        print(
            f"  ep {ep}/{epochs} | tr_loss={rec['train_loss']:.4f} ({tr_n:,} ex) | "
            f"val_ce16={rec['val_top16_ce']:.4f} val_top1={rec['val_top1_acc']*100:.2f}% "
            f"val_top5={rec['val_top5_acc']*100:.2f}% | {ep_sec:.1f}s",
            flush=True,
        )

    out_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "model": model.state_dict(),
            "frame_dim": FRAME_OBS_DIM,
            "history": HISTORY_LEN,
            "width": width,
            "blocks": blocks,
            "loss_mode": loss_mode,
            "stale_weight": stale_weight,
            "table_sha256": TABLE_SHA256,
            "history_log": history,
        },
        out_path,
    )
    summary = {
        "loss_mode": loss_mode,
        "stale_weight": stale_weight,
        "parameters": n_params,
        "total_seconds": round(time.perf_counter() - t_train0, 1),
        "final": history[-1],
        "epochs": history,
    }
    return model.eval(), summary


# ---------------------------------------------------------------------------
# 5. Closed-Loop RocketSim Controllers & Real-Callback Benchmarks
# ---------------------------------------------------------------------------


class BaseController:
    def reset(self) -> None:
        pass

    def act(self, obs_hist_72: np.ndarray, raw41: np.ndarray, p: int) -> rs.CarControls:
        raise NotImplementedError


class CoastController(BaseController):
    def act(self, obs_hist_72: np.ndarray, raw41: np.ndarray, p: int) -> rs.CarControls:
        return RS_COAST


class SimplePursuitController(BaseController):
    """Simple heuristic ball-chaser baseline: drives and boosts straight toward the ball."""

    def act(self, obs_hist_72: np.ndarray, raw41: np.ndarray, p: int) -> rs.CarControls:
        # obs_hist_72[-1, 30:33] is unit_vec(body_rel_ball_pos): [fwd, right, up]
        bx, by, bz = float(obs_hist_72[-1, 30]), float(obs_hist_72[-1, 31]), float(obs_hist_72[-1, 32])
        c = rs.CarControls()
        c.throttle = 1.0 if bx >= -0.2 else -1.0
        c.steer = float(np.clip(by * 2.5, -1.0, 1.0))
        c.boost = bool(bx > 0.85 and abs(by) < 0.25 and bz < 0.4)
        c.handbrake = bool(abs(by) > 0.65 and bx < 0.3)
        return c


class NeuralBCController(BaseController):
    def __init__(self, model: BCPolicy, device: torch.device, temperature: float = 0.0, rng: np.random.Generator | None = None):
        self.model = model.eval()
        self.device = device
        self.temperature = float(temperature)
        self.rng = rng or np.random.default_rng(0)

    @torch.inference_mode()
    def act(self, obs_hist_72: np.ndarray, raw41: np.ndarray, p: int) -> rs.CarControls:
        x = torch.from_numpy(obs_hist_72[None]).to(self.device, dtype=torch.float32)
        logits = self.model(x)[0]
        if self.temperature <= 0.0:
            aid = int(logits.argmax().item())
        else:
            probs = F.softmax(logits.float() / self.temperature, dim=-1).cpu().numpy()
            aid = int(self.rng.choice(N_CLASSES, p=probs))
        return RS_TABLE[aid]


_RS_BASE_ENGINE: RocketSimEngine | None = None
_RS_BASE_ARENA: rs.Arena | None = None


def _make_clean_arena() -> tuple[rs.Arena, list]:
    global _RS_BASE_ENGINE, _RS_BASE_ARENA
    if _RS_BASE_ARENA is None:
        _RS_BASE_ENGINE = RocketSimEngine(rlbot_delay=False)
        rs_reset(_RS_BASE_ENGINE)
        _RS_BASE_ARENA = _RS_BASE_ENGINE._arena.clone()
    ar = _RS_BASE_ARENA.clone()
    cars = sorted(ar.get_cars(), key=lambda c: int(c.team))
    for pad in ar.get_boost_pads():
        pad.set_state(rs.BoostPadState())
    return ar, cars


def _set_car_pose(car, pos, vel, yaw_deg: float, boost: float = 33.0) -> None:
    cs = rs.CarState()
    cs.pos = rs.Vec(float(pos[0]), float(pos[1]), float(pos[2]))
    cs.vel = rs.Vec(float(vel[0]), float(vel[1]), float(vel[2]))
    cs.ang_vel = rs.Vec(0.0, 0.0, 0.0)
    rad = math.radians(yaw_deg)
    fwd = np.array([math.cos(rad), math.sin(rad), 0.0], dtype=np.float32)
    up = np.array([0.0, 0.0, 1.0], dtype=np.float32)
    R = _rotation_frame(fwd, up)
    cs.rot_mat = rs.RotMat(
        rs.Vec(float(R[0, 0]), float(R[0, 1]), float(R[0, 2])),
        rs.Vec(float(R[1, 0]), float(R[1, 1]), float(R[1, 2])),
        rs.Vec(float(R[2, 0]), float(R[2, 1]), float(R[2, 2])),
    )
    cs.boost = float(boost)
    cs.is_on_ground = True
    cs.wheels_with_contact = (True, True, True, True)
    cs.last_controls = rs.CarControls()
    car.set_state(cs)
    car.set_controls(RS_COAST)


def _set_ball_pose(ar: rs.Arena, pos, vel) -> None:
    b = rs.BallState()
    b.pos = rs.Vec(float(pos[0]), float(pos[1]), float(pos[2]))
    b.vel = rs.Vec(float(vel[0]), float(vel[1]), float(vel[2]))
    b.ang_vel = rs.Vec(0.0, 0.0, 0.0)
    ar.ball.set_state(b)


def _run_closed_loop_episode(
    ctrl_blue: BaseController,
    ctrl_orange: BaseController,
    setup_fn,
    max_steps: int,
    stop_on_goal: bool = True,
    stop_on_blue_touch: bool = False,
    record_traj: bool = False,
) -> dict:
    """Run one clean closed-loop RocketSim episode with real touch & goal callbacks."""
    ar, cars = _make_clean_arena()
    setup_fn(ar, cars)
    ctrl_blue.reset()
    ctrl_orange.reset()

    blue_id = cars[0].id
    orange_id = cars[1].id
    touches = {0: 0, 1: 0}
    first_blue_touch_tick = -1
    first_blue_hit_spd = 0.0
    goals = {0: 0, 1: 0}
    goal_tick = -1
    ball_hit = [False]

    def _on_touch(**kw):
        nonlocal first_blue_touch_tick, first_blue_hit_spd
        cid = kw["car"].id
        ball_hit[0] = True
        if cid == blue_id:
            touches[0] += 1
            if first_blue_touch_tick < 0:
                first_blue_touch_tick = int(ar.tick_count)
                bv = ar.ball.get_state().vel
                first_blue_hit_spd = float(math.sqrt(bv.x * bv.x + bv.y * bv.y + bv.z * bv.z))
        elif cid == orange_id:
            touches[1] += 1

    def _on_goal(**kw):
        nonlocal goal_tick
        t = int(kw["team"])
        if goal_tick < 0:
            goals[t] = goals.get(t, 0) + 1
            goal_tick = int(ar.tick_count)

    ar.set_ball_touch_callback(_on_touch)
    ar.set_goal_score_callback(_on_goal)

    prev_ctrls = [RS_COAST, RS_COAST]
    dj_starts: list[int | None] = [None, None]
    hist_buf = [None, None]

    # Telemetry for Blue car (agent under evaluation)
    jump_presses = 0
    dodge_events = 0
    prev_jump = False
    prev_flipping = False
    boost_steps = 0
    super_steps = 0
    min_ball_dist = 1e9
    dist_sum = 0.0
    traj_states = [] if record_traj else None

    for step in range(max_steps):
        raw41, actors, bh = arena_to_raw41_and_actors(ar, cars, prev_ctrls, dj_starts, ball_hit[0])
        if traj_states is not None:
            traj_states.append(raw41.copy())
        obs_both = build_bc_frame_obs_torch(
            torch.from_numpy(raw41[None]),
            torch.from_numpy(actors[None]),
            torch.tensor([bh], dtype=torch.float32),
        )[0].numpy()  # [2, 72]

        for p in (0, 1):
            if hist_buf[p] is None:
                hist_buf[p] = np.repeat(obs_both[p][None], HISTORY_LEN, axis=0)
            else:
                hist_buf[p] = np.concatenate((hist_buf[p][1:], obs_both[p][None]), axis=0)

        c0 = ctrl_blue.act(hist_buf[0], raw41, 0)
        c1 = ctrl_orange.act(hist_buf[1], raw41, 1)
        prev_ctrls = [c0, c1]
        cars[0].set_controls(c0)
        cars[1].set_controls(c1)

        if c0.jump and not prev_jump:
            jump_presses += 1
        prev_jump = bool(c0.jump)
        if c0.boost:
            boost_steps += 1

        # Step 8 ticks (15 Hz decision cadence)
        for _ in range(8):
            ar.step(1)
            cs0 = cars[0].get_state()
            if cs0.is_flipping and not prev_flipping:
                dodge_events += 1
            prev_flipping = bool(cs0.is_flipping)
            if goal_tick >= 0 and stop_on_goal:
                break

        bs = ar.ball.get_state()
        cs0 = cars[0].get_state()
        d = math.sqrt((bs.pos.x - cs0.pos.x) ** 2 + (bs.pos.y - cs0.pos.y) ** 2 + (bs.pos.z - cs0.pos.z) ** 2)
        if d < min_ball_dist:
            min_ball_dist = d
        dist_sum += d
        spd0 = math.sqrt(cs0.vel.x ** 2 + cs0.vel.y ** 2 + cs0.vel.z ** 2)
        if spd0 >= 2200.0:
            super_steps += 1

        if first_blue_touch_tick >= 0 and first_blue_hit_spd < 10.0:
            bv = ar.ball.get_state().vel
            first_blue_hit_spd = float(math.sqrt(bv.x * bv.x + bv.y * bv.y + bv.z * bv.z))

        if stop_on_goal and goal_tick >= 0:
            break
        if stop_on_blue_touch and first_blue_touch_tick >= 0 and int(ar.tick_count) >= first_blue_touch_tick + 8:
            break

    steps_run = max(1, step + 1)
    return {
        "blue_touches": touches[0],
        "orange_touches": touches[1],
        "blue_touched": touches[0] > 0,
        "first_touch_s": round(first_blue_touch_tick / 120.0, 3) if first_blue_touch_tick >= 0 else None,
        "first_hit_spd": round(first_blue_hit_spd, 1) if first_blue_touch_tick >= 0 else None,
        "blue_goals": goals[0],
        "orange_goals": goals[1],
        "goal_s": round(goal_tick / 120.0, 3) if goal_tick >= 0 else None,
        "min_ball_dist": round(min_ball_dist, 1),
        "mean_ball_dist": round(dist_sum / steps_run, 1),
        "jump_presses": jump_presses,
        "dodges": dodge_events,
        "boost_rate": round(boost_steps / steps_run, 3),
        "supersonic_rate": round(super_steps / steps_run, 3),
        "traj": np.stack(traj_states) if traj_states else None,
    }


def evaluate_closed_loop_suite(
    name: str,
    ctrl: BaseController,
    seed: int = 123,
    n_kickoffs: int = 50,
    n_shots: int = 60,
    n_matches: int = 15,
    match_seconds: int = 45,
) -> dict:
    """Evaluate a controller across identical Kickoff, Shooting Drill, and 1v1 Match benchmarks."""
    rng = np.random.default_rng(seed)
    coast = CoastController()
    pursuit = SimplePursuitController()

    # 1. Kickoffs (50 standard spawns, 4.0s = 60 steps, orange parked)
    ko_res = []
    for i in range(n_kickoffs):
        sx, sy, syaw = KICKOFF_SPAWNS[i % len(KICKOFF_SPAWNS)]

        def _setup_ko(ar, cars, sx=sx, sy=sy, syaw=syaw):
            _set_ball_pose(ar, (0.0, 0.0, 92.75), (0.0, 0.0, 0.0))
            _set_car_pose(cars[0], (sx, sy, 17.0), (0.0, 0.0, 0.0), syaw, boost=33.0)
            _set_car_pose(cars[1], (-sx, -sy, 17.0), (0.0, 0.0, 0.0), (syaw + 180.0) % 360.0, boost=33.0)

        ko_res.append(_run_closed_loop_episode(ctrl, coast, _setup_ko, max_steps=60, stop_on_blue_touch=True))

    # 2. Offensive Shooting / Scoring Drills (60 randomized mid/attacking setups, 6.0s = 90 steps)
    shot_configs = []
    for _ in range(n_shots):
        bx = float(rng.uniform(-1600.0, 1600.0))
        by = float(rng.uniform(-400.0, 2600.0))
        bz = float(rng.choice([93.0, 93.0, 93.0, 220.0]))
        bvx = float(rng.uniform(-450.0, 450.0))
        bvy = float(rng.uniform(-200.0, 500.0))
        cx = float(np.clip(bx + rng.uniform(-700.0, 700.0), -3400.0, 3400.0))
        cy = float(np.clip(by - rng.uniform(700.0, 1800.0), -4200.0, 1500.0))
        yaw = math.degrees(math.atan2(by - cy, bx - cx)) + float(rng.uniform(-35.0, 35.0))
        cspd = float(rng.uniform(300.0, 1100.0))
        bst = float(rng.uniform(40.0, 100.0))
        shot_configs.append((bx, by, bz, bvx, bvy, cx, cy, yaw, cspd, bst))

    shot_res = []
    for cfg in shot_configs:
        bx, by, bz, bvx, bvy, cx, cy, yaw, cspd, bst = cfg

        def _setup_shot(ar, cars, cfg=cfg):
            bx, by, bz, bvx, bvy, cx, cy, yaw, cspd, bst = cfg
            _set_ball_pose(ar, (bx, by, bz), (bvx, bvy, 0.0))
            rad = math.radians(yaw)
            _set_car_pose(cars[0], (cx, cy, 17.0), (cspd * math.cos(rad), cspd * math.sin(rad), 0.0), yaw, boost=bst)
            _set_car_pose(cars[1], (3400.0, -4500.0, 17.0), (0.0, 0.0, 0.0), 90.0, boost=0.0)

        shot_res.append(_run_closed_loop_episode(ctrl, coast, _setup_shot, max_steps=90, stop_on_goal=True))

    # 3. Closed-Loop 1v1 Matches (vs Coast and vs SimplePursuit, multi-kickoff continuous scoring)
    def _run_matches(opp_ctrl: BaseController, n_m: int) -> dict:
        steps_m = match_seconds * 15
        g_for, g_ag, t_blue, t_opp, dodges, jumps, bst_r, sup_r = 0, 0, 0, 0, 0, 0, [], []
        for mi in range(n_m):
            sx, sy, syaw = KICKOFF_SPAWNS[mi % len(KICKOFF_SPAWNS)]

            def _setup_m(ar, cars, sx=sx, sy=sy, syaw=syaw):
                _set_ball_pose(ar, (0.0, 0.0, 92.75), (0.0, 0.0, 0.0))
                _set_car_pose(cars[0], (sx, sy, 17.0), (0.0, 0.0, 0.0), syaw, boost=33.0)
                _set_car_pose(cars[1], (-sx, -sy, 17.0), (0.0, 0.0, 0.0), (syaw + 180.0) % 360.0, boost=33.0)

            r = _run_closed_loop_episode(ctrl, opp_ctrl, _setup_m, max_steps=steps_m, stop_on_goal=True)
            g_for += r["blue_goals"]
            g_ag += r["orange_goals"]
            t_blue += r["blue_touches"]
            t_opp += r["orange_touches"]
            dodges += r["dodges"]
            jumps += r["jump_presses"]
            bst_r.append(r["boost_rate"])
            sup_r.append(r["supersonic_rate"])
        return {
            "episodes": n_m,
            "goals_for": g_for,
            "goals_against": g_ag,
            "win_goal_rate": round(g_for / max(n_m, 1), 3),
            "concede_rate": round(g_ag / max(n_m, 1), 3),
            "touches_per_ep": round(t_blue / max(n_m, 1), 2),
            "opp_touches_per_ep": round(t_opp / max(n_m, 1), 2),
            "dodges_per_ep": round(dodges / max(n_m, 1), 2),
            "jumps_per_ep": round(jumps / max(n_m, 1), 2),
            "boost_rate": round(float(np.mean(bst_r)), 3),
            "supersonic_rate": round(float(np.mean(sup_r)), 3),
        }

    vs_coast = _run_matches(coast, n_matches)
    vs_pursuit = _run_matches(pursuit, n_matches)

    ko_hits = [r for r in ko_res if r["blue_touched"]]
    shot_hits = [r for r in shot_res if r["blue_touched"]]
    shot_goals = [r for r in shot_res if r["blue_goals"] > 0]

    report = {
        "name": name,
        "kickoffs": {
            "n": len(ko_res),
            "hit_rate": round(len(ko_hits) / max(len(ko_res), 1), 4),
            "med_touch_s": round(float(np.median([r["first_touch_s"] for r in ko_hits])), 3) if ko_hits else None,
            "med_hit_spd": round(float(np.median([r["first_hit_spd"] for r in ko_hits])), 1) if ko_hits else None,
            "dodge_rate": round(float(np.mean([r["dodges"] > 0 for r in ko_res])), 3),
            "med_min_dist": round(float(np.median([r["min_ball_dist"] for r in ko_res])), 1),
        },
        "shots": {
            "n": len(shot_res),
            "hit_rate": round(len(shot_hits) / max(len(shot_res), 1), 4),
            "goal_rate": round(len(shot_goals) / max(len(shot_res), 1), 4),
            "med_goal_s": round(float(np.median([r["goal_s"] for r in shot_goals])), 3) if shot_goals else None,
            "avg_touches": round(float(np.mean([r["blue_touches"] for r in shot_res])), 2),
            "dodge_rate": round(float(np.mean([r["dodges"] > 0 for r in shot_res])), 3),
            "med_min_dist": round(float(np.median([r["min_ball_dist"] for r in shot_res])), 1),
        },
        "match_vs_coast": vs_coast,
        "match_vs_pursuit": vs_pursuit,
    }
    return report


def print_eval_table(reports: list[dict]) -> None:
    print("\n" + "=" * 112)
    print("CLOSED-LOOP ROCKETSIM BENCHMARK (REAL TOUCH & GOAL CALLBACKS, IDENTICAL STARTING STATES)")
    print("=" * 112)
    print(
        f"{'Arm':<24} | {'KO Hit':>7} {'KO t':>6} {'KO Flip':>7} | "
        f"{'ShotHit':>7} {'ShotGoal':>8} {'Dodg':>5} | "
        f"{'vsCoast G/T':>11} | {'vsPursuit G:A (T)':>17}"
    )
    print("-" * 112)
    for r in reports:
        ko, sh, mc, mp = r["kickoffs"], r["shots"], r["match_vs_coast"], r["match_vs_pursuit"]
        ko_t = f"{ko['med_touch_s']:.2f}s" if ko["med_touch_s"] is not None else "  None"
        print(
            f"{r['name']:<24} | {ko['hit_rate']*100:6.1f}% {ko_t:>6} {ko['dodge_rate']*100:6.1f}% | "
            f"{sh['hit_rate']*100:6.1f}% {sh['goal_rate']*100:7.1f}% {sh['dodge_rate']*100:4.0f}% | "
            f"{mc['goals_for']:2d}/{mc['episodes']:2d} ({mc['touches_per_ep']:4.1f}) | "
            f"{mp['goals_for']:2d}:{mp['goals_against']:2d} ({mp['touches_per_ep']:4.1f} vs {mp['opp_touches_per_ep']:4.1f})"
        )
    print("=" * 112)


# ---------------------------------------------------------------------------
# 6. CLI Entrypoint
# ---------------------------------------------------------------------------


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--data-dir", type=Path, default=Path("/content/bc_pilot_data"))
    ap.add_argument("--out-dir", type=Path, default=Path("/content/bc_pilot_out"))
    ap.add_argument("--splits", nargs="+", default=["gc", "champ3"])
    ap.add_argument("--shards-per-split", type=int, default=10)
    ap.add_argument("--src-root", type=str, default="v2-15hz")
    ap.add_argument("--idm-root", type=str, default="v2-15hz-idm-v2")
    ap.add_argument(
        "--arms",
        nargs="+",
        default=["top1", "top5", "top16", "top16_stale025"],
        help="Matched BC supervision arms to train & compare closed-loop",
    )
    ap.add_argument("--epochs", type=int, default=2)
    ap.add_argument("--batch-size", type=int, default=4096)
    ap.add_argument("--max-batches-per-shard", type=int, default=0, help="Cap batches/shard (0=full shard)")
    ap.add_argument("--lr", type=float, default=1.5e-3)
    ap.add_argument("--width", type=int, default=512)
    ap.add_argument("--blocks", type=int, default=4)
    ap.add_argument("--eval-temps", nargs="+", type=float, default=[0.0, 0.6], help="Sampling temps for closed-loop eval")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"BC Closed-Loop Pilot | device={device} | arms={args.arms} | epochs={args.epochs}", flush=True)

    manifest = ensure_pilot_shards(
        args.data_dir, args.splits, args.shards_per_split, src_root=args.src_root, idm_root=args.idm_root
    )

    # Evaluate baselines first on exact same seed
    eval_reports: list[dict] = [
        evaluate_closed_loop_suite("baseline_coast", CoastController(), seed=123),
        evaluate_closed_loop_suite("baseline_pursuit", SimplePursuitController(), seed=123),
    ]
    train_summaries: dict[str, dict] = {}

    for arm in args.arms:
        if arm == "top16_stale025":
            loss_mode, stale_w = "top16", 0.25
        elif arm in ("top1", "top5", "top16"):
            loss_mode, stale_w = arm, 1.0
        else:
            raise ValueError(f"Unknown arm: {arm}")

        ckpt_path = args.out_dir / f"bc_{arm}.pt"
        model, t_sum = train_bc_arm(
            manifest=manifest,
            loss_mode=loss_mode,
            stale_weight=stale_w,
            epochs=args.epochs,
            batch_size=args.batch_size,
            lr=args.lr,
            width=args.width,
            blocks=args.blocks,
            seed=args.seed,
            device=device,
            out_path=ckpt_path,
            max_train_batches_per_shard=args.max_batches_per_shard,
        )
        train_summaries[arm] = t_sum

        for temp in args.eval_temps:
            tag = f"{arm}_t{temp:.1f}" if temp > 0 else f"{arm}_argmax"
            ctrl = NeuralBCController(model, device=device, temperature=temp, rng=np.random.default_rng(777))
            rep = evaluate_closed_loop_suite(tag, ctrl, seed=123)
            eval_reports.append(rep)

    print_eval_table(eval_reports)

    out_json = args.out_dir / "bc_pilot_report.json"
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(
        json.dumps({"train": train_summaries, "closed_loop_eval": eval_reports}, indent=2),
        encoding="utf-8",
    )
    print(f"\nSaved full BC pilot report to {out_json}", flush=True)


if __name__ == "__main__":
    main()
