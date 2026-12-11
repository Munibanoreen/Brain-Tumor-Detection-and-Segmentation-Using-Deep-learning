"""Attention modules used by AE-KDLight.

* SEBlock          - Squeeze-and-Excitation (paper Eq. 4)
* ECA              - Efficient Channel Attention
* CBAM             - Convolutional Block Attention Module (paper Eqs. 9-11)
* RoPEAttention2D  - multi-head self-attention with 2-D Rotary Positional
                     Encoding (paper Eqs. 5 and 13)
"""
from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F


# --------------------------------------------------------------------------- #
# Squeeze-and-Excitation
# --------------------------------------------------------------------------- #
class SEBlock(nn.Module):
    """F_se = sigma(W2 * delta(W1 * z)) * F   (Eq. 4)."""

    def __init__(self, channels: int, reduction: int = 16):
        super().__init__()
        hidden = max(8, channels // reduction)
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.fc1 = nn.Conv2d(channels, hidden, 1)
        self.fc2 = nn.Conv2d(hidden, channels, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        z = self.pool(x)
        w = torch.sigmoid(self.fc2(F.relu(self.fc1(z), inplace=True)))
        return x * w


# --------------------------------------------------------------------------- #
# Efficient Channel Attention
# --------------------------------------------------------------------------- #
class ECA(nn.Module):
    """ECA-Net: 1-D conv over the channel descriptor with adaptive kernel size."""

    def __init__(self, channels: int, gamma: int = 2, b: int = 1):
        super().__init__()
        t = int(abs((math.log2(channels) + b) / gamma))
        k = t if t % 2 else t + 1
        self.conv = nn.Conv1d(1, 1, kernel_size=k, padding=k // 2, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        y = x.mean(dim=(2, 3)).unsqueeze(1)          # B,1,C
        y = torch.sigmoid(self.conv(y)).squeeze(1)   # B,C
        return x * y[:, :, None, None]


# --------------------------------------------------------------------------- #
# CBAM
# --------------------------------------------------------------------------- #
class ChannelAttention(nn.Module):
    """M_c(F) = sigma(MLP(AvgPool(F)) + MLP(MaxPool(F)))   (Eq. 9)."""

    def __init__(self, channels: int, reduction: int = 16):
        super().__init__()
        hidden = max(4, channels // reduction)
        self.mlp = nn.Sequential(
            nn.Conv2d(channels, hidden, 1, bias=False),
            nn.ReLU(inplace=True),
            nn.Conv2d(hidden, channels, 1, bias=False),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        avg = self.mlp(F.adaptive_avg_pool2d(x, 1))
        mx = self.mlp(F.adaptive_max_pool2d(x, 1))
        return torch.sigmoid(avg + mx)


class SpatialAttention(nn.Module):
    """M_s(F) = sigma(f7x7([AvgPool(F); MaxPool(F)]))   (Eq. 10)."""

    def __init__(self, kernel_size: int = 7):
        super().__init__()
        self.conv = nn.Conv2d(2, 1, kernel_size, padding=kernel_size // 2, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        avg = x.mean(dim=1, keepdim=True)
        mx = x.amax(dim=1, keepdim=True)
        return torch.sigmoid(self.conv(torch.cat([avg, mx], dim=1)))


class CBAM(nn.Module):
    """F' = M_c(F) * F ;  F_cbam = M_s(F') * F'   (Eq. 11)."""

    def __init__(self, channels: int, reduction: int = 16, kernel_size: int = 7):
        super().__init__()
        self.ca = ChannelAttention(channels, reduction)
        self.sa = SpatialAttention(kernel_size)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x * self.ca(x)
        return x * self.sa(x)


# --------------------------------------------------------------------------- #
# 2-D Rotary Positional Encoding + self-attention
# --------------------------------------------------------------------------- #
def _axis_angles(n: int, dim: int, base: float, device, dtype) -> torch.Tensor:
    """Rotation angles for one spatial axis: (n, dim/2)."""
    inv_freq = 1.0 / (base ** (torch.arange(0, dim, 2, device=device, dtype=torch.float32) / dim))
    pos = torch.arange(n, device=device, dtype=torch.float32)
    return torch.outer(pos, inv_freq).to(dtype)


def rope_2d_cos_sin(h: int, w: int, head_dim: int, base: float = 100.0,
                    device=None, dtype=torch.float32):
    """Axial 2-D RoPE. Half of each head encodes the row, half the column.

    Returns cos/sin tensors of shape (h*w, head_dim/2).
    """
    if head_dim % 4 != 0:
        raise ValueError(f"head_dim must be divisible by 4 for 2-D RoPE, got {head_dim}")
    half = head_dim // 2
    ang_y = _axis_angles(h, half, base, device, dtype)          # h, half/2
    ang_x = _axis_angles(w, half, base, device, dtype)          # w, half/2
    ang = torch.cat([
        ang_y[:, None, :].expand(h, w, -1),
        ang_x[None, :, :].expand(h, w, -1),
    ], dim=-1).reshape(h * w, half)                             # N, head_dim/2
    return ang.cos(), ang.sin()


def apply_rope(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    """Rotate consecutive feature pairs of x (..., N, D) by the given angles."""
    x1, x2 = x[..., 0::2], x[..., 1::2]
    out = torch.stack((x1 * cos - x2 * sin, x1 * sin + x2 * cos), dim=-1)
    return out.flatten(-2)


class RoPEAttention2D(nn.Module):
    """Multi-head self-attention over the H*W tokens of a feature map, with
    rotary positional encoding applied to queries and keys.

    Attention(Q,K,V) = softmax(QK^T / sqrt(d_k)) V      (Eq. 5)

    Args:
        dim:       number of input channels C.
        num_heads: attention heads.
        attn_dim:  internal width (defaults to ``dim``). Use a smaller value
                   for very wide feature maps (e.g. 2016-channel RegNetY-8GF).
        residual:  if True returns x + attn(x); if False returns attn(x) only.
    """

    def __init__(self, dim: int, num_heads: int = 4, attn_dim: int | None = None,
                 attn_drop: float = 0.0, proj_drop: float = 0.0,
                 rope_base: float = 100.0, residual: bool = True):
        super().__init__()
        attn_dim = attn_dim or dim
        assert attn_dim % num_heads == 0, "attn_dim must be divisible by num_heads"
        self.num_heads = num_heads
        self.head_dim = attn_dim // num_heads
        self.rope_base = rope_base
        self.residual = residual
        self.attn_drop = attn_drop

        self.norm = nn.LayerNorm(dim)
        self.qkv = nn.Linear(dim, 3 * attn_dim)
        self.proj = nn.Linear(attn_dim, dim)
        self.proj_drop = nn.Dropout(proj_drop)
        # learnable residual scale, initialised small for stable training
        self.gamma = nn.Parameter(torch.full((dim,), 0.1))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, c, h, w = x.shape
        tokens = x.flatten(2).transpose(1, 2)                         # B,N,C
        qkv = self.qkv(self.norm(tokens))
        qkv = qkv.reshape(b, h * w, 3, self.num_heads, self.head_dim).permute(2, 0, 3, 1, 4)
        q, k, v = qkv[0], qkv[1], qkv[2]                              # B,heads,N,hd

        cos, sin = rope_2d_cos_sin(h, w, self.head_dim, self.rope_base, x.device, q.dtype)
        q, k = apply_rope(q, cos, sin), apply_rope(k, cos, sin)

        out = F.scaled_dot_product_attention(
            q, k, v, dropout_p=self.attn_drop if self.training else 0.0)
        out = out.transpose(1, 2).reshape(b, h * w, -1)
        out = self.proj_drop(self.proj(out)) * self.gamma            # B,N,C
        out = out.transpose(1, 2).reshape(b, c, h, w)
        return x + out if self.residual else out
