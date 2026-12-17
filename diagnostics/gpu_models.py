"""GPU IDM architectures for the RTX 3060 multi-arm experiment.

All models consume identical interval-window tensors:
    x:       [B, W, D] float32 (W = before + after + 1, target interval at index `before`)
    padding: [B, W] bool (True where padded beyond episode boundary)
and output logits of shape [B, 279].
"""

from __future__ import annotations

import torch
from torch import nn

from actions import N_CLASSES


class ConvStem(nn.Module):
    """Lightweight masked local temporal conv stem before global layers."""

    def __init__(self, width: int, dropout: float = 0.05):
        super().__init__()
        self.norm = nn.LayerNorm(width)
        self.dw = nn.Conv1d(width, width, kernel_size=3, padding=1, groups=width)
        self.act = nn.GELU()
        self.pw = nn.Linear(width, width)
        self.drop = nn.Dropout(dropout)

    def forward(self, h: torch.Tensor, valid: torch.Tensor) -> torch.Tensor:
        # h: [B, W, C], valid: [B, W, 1] float mask
        r = self.norm(h) * valid
        r = self.dw(r.transpose(1, 2)).transpose(1, 2)
        r = self.drop(self.pw(self.act(r)))
        return (h + r) * valid


class IDMTransformer(nn.Module):
    """Arm 1 & Arm 2: IDM-native Conv + Bidirectional Transformer Hybrid."""

    def __init__(
        self,
        in_dim: int,
        before: int = 10,
        after: int = 10,
        width: int = 192,
        layers: int = 4,
        heads: int = 6,
        dropout: float = 0.1,
    ):
        super().__init__()
        self.in_dim = in_dim
        self.before = before
        self.after = after
        self.window = before + after + 1
        self.width = width
        self.layers = layers
        self.heads = heads

        self.input_proj = nn.Sequential(
            nn.Linear(in_dim, width),
            nn.LayerNorm(width),
            nn.GELU(),
        )
        self.stem = ConvStem(width, dropout=dropout * 0.5)
        self.pos = nn.Parameter(torch.randn(1, self.window, width) * 0.02)

        enc_layer = nn.TransformerEncoderLayer(
            d_model=width,
            nhead=heads,
            dim_feedforward=width * 4,
            dropout=dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.encoder = nn.TransformerEncoder(enc_layer, num_layers=layers, enable_nested_tensor=False)

        # Readout combines center + immediate neighbors + direct raw physics skip
        readout_dim = 3 * width + in_dim
        self.head = nn.Sequential(
            nn.LayerNorm(readout_dim),
            nn.Linear(readout_dim, width * 2),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(width * 2, N_CLASSES),
        )

    def forward(self, x: torch.Tensor, padding: torch.Tensor) -> torch.Tensor:
        valid = (~padding).unsqueeze(-1).to(x.dtype)
        h = self.input_proj(x) * valid
        h = self.stem(h, valid)
        h = (h + self.pos) * valid
        h = self.encoder(h, src_key_padding_mask=padding)
        c = self.before
        left = h[:, c - 1] if c > 0 else torch.zeros_like(h[:, c])
        mid = h[:, c]
        right = h[:, c + 1] if c + 1 < self.window else torch.zeros_like(h[:, c])
        feats = torch.cat((left, mid, right, x[:, c]), dim=-1)
        return self.head(feats)


class TCNBlock(nn.Module):
    """Multi-scale dilated ConvNeXt-1D residual block with boundary masking."""

    def __init__(self, width: int, kernel_size: int = 3, dilation: int = 1, expand: int = 3, dropout: float = 0.1):
        super().__init__()
        pad = (kernel_size - 1) * dilation // 2
        self.dw = nn.Conv1d(width, width, kernel_size=kernel_size, padding=pad, dilation=dilation, groups=width)
        self.norm = nn.LayerNorm(width)
        self.pw1 = nn.Linear(width, width * expand)
        self.act = nn.GELU()
        self.drop = nn.Dropout(dropout)
        self.pw2 = nn.Linear(width * expand, width)

    def forward(self, h: torch.Tensor, valid: torch.Tensor) -> torch.Tensor:
        r = self.dw((h * valid).transpose(1, 2)).transpose(1, 2)
        r = self.norm(r)
        r = self.pw2(self.drop(self.act(self.pw1(r))))
        return (h + r) * valid


class IDMConvNet(nn.Module):
    """Arm 3: Scaled Non-Attention Multi-Scale 1D-TCN / ConvNeXt-1D Baseline."""

    def __init__(
        self,
        in_dim: int,
        before: int = 10,
        after: int = 10,
        width: int = 256,
        dropout: float = 0.1,
    ):
        super().__init__()
        self.in_dim = in_dim
        self.before = before
        self.after = after
        self.window = before + after + 1
        self.width = width

        self.input_proj = nn.Sequential(
            nn.Linear(in_dim, width),
            nn.LayerNorm(width),
            nn.GELU(),
        )
        self.pos = nn.Parameter(torch.randn(1, self.window, width) * 0.02)

        # Receptive field covers full 21-step window with multi-scale dilations
        specs = (
            (3, 1),
            (5, 1),
            (3, 2),
            (5, 2),
            (3, 4),
            (3, 1),
        )
        self.blocks = nn.ModuleList([
            TCNBlock(width, kernel_size=k, dilation=d, expand=3, dropout=dropout)
            for k, d in specs
        ])

        readout_dim = 3 * width + in_dim
        self.head = nn.Sequential(
            nn.LayerNorm(readout_dim),
            nn.Linear(readout_dim, width * 2),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(width * 2, N_CLASSES),
        )

    def forward(self, x: torch.Tensor, padding: torch.Tensor) -> torch.Tensor:
        valid = (~padding).unsqueeze(-1).to(x.dtype)
        h = (self.input_proj(x) + self.pos) * valid
        for blk in self.blocks:
            h = blk(h, valid)
        c = self.before
        left = h[:, c - 1] if c > 0 else torch.zeros_like(h[:, c])
        mid = h[:, c]
        right = h[:, c + 1] if c + 1 < self.window else torch.zeros_like(h[:, c])
        feats = torch.cat((left, mid, right, x[:, c]), dim=-1)
        return self.head(feats)


def build_model(arch: str, in_dim: int, before: int, after: int, **kwargs) -> nn.Module:
    if arch == "transformer":
        return IDMTransformer(in_dim=in_dim, before=before, after=after, **kwargs)
    if arch == "convnet":
        return IDMConvNet(in_dim=in_dim, before=before, after=after, **kwargs)
    raise ValueError(f"Unknown architecture: {arch}")
