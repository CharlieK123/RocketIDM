"""1-Pass Full-Sequence Bidirectional RoPE Conv+Transformer IDM (SeqIDM).

Processes an entire replay segment (or 512-frame tile with 32-frame overlap) in ONE
single forward pass instead of T separate overlapping 21-frame windows — cutting
token FLOPs by ~18x-20x while preserving full bidirectional temporal context!

Key design choices:
  - Input: x [B, L, 106], valid_mask [B, L] bool (True where real frame, False where padded)
  - Local multi-scale masked depthwise-separable ConvStem (k=3 + k=5) for sharp local
    derivatives (vel/jerk/boost/jump edges).
  - 6 Bidirectional Pre-LN Transformer blocks with Rotary Position Embeddings (RoPE)
    and exact banded local attention (|i - j| <= band_radius, default 16 -> ±16 frames
    per layer, zero length-extrapolation shift between 500-frame train & 7,000-frame replays!).
  - Same proven readout head: concat(h[t-1], h[t], h[t+1], x[t]) -> MLP -> 279 logits.
"""

from __future__ import annotations

import math
import torch
from torch import nn
import torch.nn.functional as F

from actions import N_CLASSES


def _build_rope_cache(max_len: int, d_head: int, device: torch.device, dtype: torch.dtype, base: float = 1000.0):
    half = d_head // 2
    inv_freq = 1.0 / (base ** (torch.arange(0, half, device=device, dtype=torch.float32) / half))
    pos = torch.arange(max_len, device=device, dtype=torch.float32)
    freqs = torch.outer(pos, inv_freq)  # [L, half]
    cos = torch.cos(freqs).to(dtype)[None, None, :, :]  # [1, 1, L, half]
    sin = torch.sin(freqs).to(dtype)[None, None, :, :]
    return cos, sin


def _apply_rope(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    # x: [B, H, L, Dh]
    half = x.shape[-1] // 2
    x1, x2 = x[..., :half], x[..., half:]
    return torch.cat((x1 * cos - x2 * sin, x2 * cos + x1 * sin), dim=-1)


class MaskedConvBlock(nn.Module):
    def __init__(self, width: int, kernel_size: int = 3, dilation: int = 1, dropout: float = 0.05):
        super().__init__()
        pad = ((kernel_size - 1) * dilation) // 2
        self.norm = nn.LayerNorm(width)
        self.dw = nn.Conv1d(width, width, kernel_size=kernel_size, padding=pad, dilation=dilation, groups=width)
        self.act = nn.GELU()
        self.pw = nn.Linear(width, width)
        self.drop = nn.Dropout(dropout)

    def forward(self, h: torch.Tensor, valid_f: torch.Tensor | None) -> torch.Tensor:
        r = self.norm(h)
        if valid_f is not None:
            r = r * valid_f
        r = self.dw(r.transpose(1, 2)).transpose(1, 2)
        r = self.drop(self.pw(self.act(r)))
        out = h + r
        if valid_f is not None:
            out = out * valid_f
        return out


class RoPEBandedBlock(nn.Module):
    def __init__(self, width: int, heads: int, ffn_mult: int = 4, dropout: float = 0.1):
        super().__init__()
        assert width % heads == 0
        self.width = width
        self.heads = heads
        self.d_head = width // heads

        self.norm1 = nn.LayerNorm(width)
        self.qkv = nn.Linear(width, 3 * width)
        self.out_proj = nn.Linear(width, width)
        self.attn_drop = dropout
        self.drop1 = nn.Dropout(dropout)

        self.norm2 = nn.LayerNorm(width)
        self.fc1 = nn.Linear(width, width * ffn_mult)
        self.fc2 = nn.Linear(width * ffn_mult, width)
        self.drop2 = nn.Dropout(dropout)

    def forward(
        self,
        h: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        attn_bias: torch.Tensor,
        valid_f: torch.Tensor | None,
    ) -> torch.Tensor:
        B, L, D = h.shape
        x1 = self.norm1(h)
        qkv = self.qkv(x1).view(B, L, 3, self.heads, self.d_head).permute(2, 0, 3, 1, 4)
        q = _apply_rope(qkv[0], cos, sin)
        k = _apply_rope(qkv[1], cos, sin)
        v = qkv[2]
        dp = self.attn_drop if self.training else 0.0
        a = F.scaled_dot_product_attention(q, k, v, attn_mask=attn_bias, dropout_p=dp)
        a = a.transpose(1, 2).reshape(B, L, D)
        h = h + self.drop1(self.out_proj(a))
        if valid_f is not None:
            h = h * valid_f

        x2 = self.norm2(h)
        h = h + self.drop2(self.fc2(F.gelu(self.fc1(x2))))
        if valid_f is not None:
            h = h * valid_f
        return h


def compute_tile_plan(T: int, tile_len: int = 512, overlap: int = 100) -> list[tuple[int, int, int]]:
    """Return disjoint-ownership (start, l_cut, r_cut) tile plan covering [0, T).

    Uses midpoint ownership between adjacent overlapping tiles so:
      - Every output index in [0, T) is written exactly once (zero overwrites, zero gaps).
      - Every interior row receives >= `overlap` rows of context on both sides
        (exact receptive field for 6-layer band=16 SeqIDM is 1+2+6*16+1 = 100 rows/side).
    """
    if T <= tile_len:
        return [(0, 0, T)]
    stride = tile_len - 2 * overlap
    if stride <= 0:
        raise ValueError(f"tile_len ({tile_len}) must be > 2*overlap ({2 * overlap})")
    starts = list(range(0, T - tile_len + 1, stride))
    if starts[-1] + tile_len < T:
        starts.append(T - tile_len)
    n_st = len(starts)
    plan: list[tuple[int, int, int]] = []
    for i, s in enumerate(starts):
        if i == 0:
            l_cut = 0
        else:
            prev_end = starts[i - 1] + tile_len
            mid = (s + prev_end) // 2
            l_cut = mid - s
        if i == n_st - 1:
            r_cut = tile_len
        else:
            next_s = starts[i + 1]
            mid = (next_s + s + tile_len) // 2
            r_cut = mid - s
        plan.append((s, l_cut, r_cut))
    return plan


class SeqIDM(nn.Module):
    """1-Pass Full-Sequence Bidirectional RoPE Conv+Transformer IDM."""

    def __init__(
        self,
        in_dim: int = 106,
        width: int = 256,
        layers: int = 6,
        heads: int = 8,
        band_radius: int = 16,
        dropout: float = 0.1,
    ):
        super().__init__()
        self.in_dim = in_dim
        self.width = width
        self.layers_n = layers
        self.heads = heads
        self.d_head = width // heads
        self.band_radius = band_radius

        self.input_proj = nn.Sequential(
            nn.Linear(in_dim, width),
            nn.LayerNorm(width),
            nn.GELU(),
        )
        self.conv1 = MaskedConvBlock(width, kernel_size=3, dilation=1, dropout=dropout * 0.5)
        self.conv2 = MaskedConvBlock(width, kernel_size=5, dilation=1, dropout=dropout * 0.5)
        self.blocks = nn.ModuleList(
            [RoPEBandedBlock(width, heads, ffn_mult=4, dropout=dropout) for _ in range(layers)]
        )

        readout_dim = 3 * width + in_dim
        self.head = nn.Sequential(
            nn.LayerNorm(readout_dim),
            nn.Linear(readout_dim, width * 2),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(width * 2, N_CLASSES),
        )

        # Pre-computed non-persistent buffers up to max_len=512 (fullgraph torch.compile safe,
        # zero state_dict keys so existing checkpoints load cleanly!)
        max_len = 512
        cos, sin = _build_rope_cache(max_len, self.d_head, torch.device("cpu"), torch.float32)
        idx = torch.arange(max_len)
        allowed = (idx[:, None] - idx[None, :]).abs() <= self.band_radius
        band = torch.zeros((1, 1, max_len, max_len), dtype=torch.float32)
        band.masked_fill_(~allowed[None, None, :, :], float("-inf"))
        self.register_buffer("_rope_cos", cos, persistent=False)
        self.register_buffer("_rope_sin", sin, persistent=False)
        self.register_buffer("_band_bias", band, persistent=False)

    def _get_rope(self, L: int, device: torch.device, dtype: torch.dtype):
        if L <= self._rope_cos.shape[2]:
            return self._rope_cos[:, :, :L].to(dtype=dtype), self._rope_sin[:, :, :L].to(dtype=dtype)
        return _build_rope_cache(L, self.d_head, device, dtype)

    def _get_band_bias(self, L: int, device: torch.device, dtype: torch.dtype) -> torch.Tensor:
        if L <= self._band_bias.shape[2]:
            return self._band_bias[:, :, :L, :L].to(dtype=dtype)
        idx = torch.arange(L, device=device)
        allowed = (idx[:, None] - idx[None, :]).abs() <= self.band_radius
        bias = torch.zeros((1, 1, L, L), device=device, dtype=dtype)
        bias.masked_fill_(~allowed[None, None, :, :], float("-inf"))
        return bias

    def forward(self, x: torch.Tensor, padding: torch.Tensor | None = None) -> torch.Tensor:
        """Forward pass over full sequences or tiles.

        Args:
            x:       [B, L, in_dim]
            padding: [B, L] bool (True where padded beyond sequence end), or None if unpadded.
        Returns:
            logits:  [B, L, 279]
        """
        B, L, _ = x.shape
        device, dtype = x.device, x.dtype
        valid_f = (~padding).unsqueeze(-1).to(dtype) if padding is not None else None

        h = self.input_proj(x)
        if valid_f is not None:
            h = h * valid_f
        h = self.conv1(h, valid_f)
        h = self.conv2(h, valid_f)

        cos, sin = self._get_rope(L, device, dtype)
        band = self._get_band_bias(L, device, dtype)
        if padding is not None:
            # Broadcast [1, 1, L, L] + [B, 1, 1, L] (fuses in Triton, zero giant .clone()!)
            # Padded queries attend to themselves (diag=0) or valid keys; outputs at padded
            # positions are masked out and never read.
            key_mask = torch.zeros((B, 1, 1, L), device=device, dtype=dtype)
            key_mask.masked_fill_(padding[:, None, None, :], float("-inf"))
            attn_bias = band + key_mask
            # Ensure padded queries always have at least one finite entry (key 0 is always valid since T>=2)
            attn_bias[:, :, :, 0] = torch.where(padding[:, None, :], torch.zeros((), device=device, dtype=dtype), attn_bias[:, :, :, 0])
        else:
            attn_bias = band

        for blk in self.blocks:
            h = blk(h, cos, sin, attn_bias, valid_f)

        # Readout: concat(h[t-1], h[t], h[t+1], x[t]) with zeros at sequence edges
        zeros = torch.zeros((B, 1, self.width), device=device, dtype=dtype)
        h_left = torch.cat((zeros, h[:, :-1]), dim=1)
        h_right = torch.cat((h[:, 1:], zeros), dim=1)
        feats = torch.cat((h_left, h, h_right, x), dim=-1)
        return self.head(feats)

    @torch.inference_mode()
    def predict_sequence(
        self,
        seq_feats: torch.Tensor,
        tile_len: int = 512,
        overlap: int = 100,
        batch_tiles: int = 64,
    ) -> torch.Tensor:
        """Predict logits [T, 279] for an arbitrary-length contiguous segment [T, in_dim]
        using overlapping tiles with full receptive-field margin and midpoint ownership.
        """
        T = seq_feats.shape[0]
        device = seq_feats.device
        dtype = next(self.parameters()).dtype
        if T <= tile_len:
            lg = self.forward(seq_feats.to(dtype).unsqueeze(0), padding=None)[0]
            return lg

        plan = compute_tile_plan(T, tile_len=tile_len, overlap=overlap)
        tiles = torch.stack([seq_feats[s : s + tile_len] for s, _, _ in plan], dim=0).to(dtype)
        out = torch.empty((T, N_CLASSES), device=device, dtype=dtype)
        for bi in range(0, len(plan), batch_tiles):
            lg_b = self.forward(tiles[bi : bi + batch_tiles], padding=None)
            for j, (s, l_cut, r_cut) in enumerate(plan[bi : bi + batch_tiles]):
                out[s + l_cut : s + r_cut] = lg_b[j, l_cut:r_cut]
        return out
