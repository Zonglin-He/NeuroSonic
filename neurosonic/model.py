"""EEG-conditioned clean waveform predictor. Equations (4)–(10)."""

import math

import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint

from .config import Config


class Attention(nn.Module):
    def __init__(self, width, heads, dropout):
        super().__init__()
        self.heads = heads
        self.qkv = nn.Linear(width, 3 * width)
        self.q_norm = nn.RMSNorm(width // heads, eps=1e-6)
        self.k_norm = nn.RMSNorm(width // heads, eps=1e-6)
        self.dropout = dropout
        self.out = nn.Sequential(nn.Linear(width, width), nn.Dropout(dropout))

    def forward(self, x):
        b, n, d = x.shape
        q, k, v = (
            self.qkv(x)
            .reshape(b, n, 3, self.heads, d // self.heads)
            .permute(2, 0, 3, 1, 4)
        )
        # Normalize over d_head, leaving each head and token independent.
        y = F.scaled_dot_product_attention(
            self.q_norm(q).to(v.dtype),
            self.k_norm(k).to(v.dtype),
            v,
            dropout_p=self.dropout if self.training else 0.0,
        )
        return self.out(y.transpose(1, 2).reshape(b, n, d))


class GatedMLP(nn.Module):
    def __init__(self, width, hidden, dropout):
        super().__init__()
        self.up = nn.Linear(width, 2 * hidden)
        self.down = nn.Linear(hidden, width)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x):
        gate, value = self.up(x).chunk(2, dim=-1)
        return self.dropout(self.down(F.silu(gate) * value))


class Block(nn.Module):
    def __init__(self, cfg, dropout):
        super().__init__()
        d = cfg.width
        self.attn = Attention(d, cfg.heads, dropout)
        self.mlp = GatedMLP(d, d * cfg.expansion, dropout)
        self.mod = nn.Sequential(nn.SiLU(), nn.Linear(d, 6 * d))
        self.norm1 = nn.LayerNorm(d, elementwise_affine=False)
        self.norm2 = nn.LayerNorm(d, elementwise_affine=False)

    def forward(self, x, time):
        s1, b1, g1, s2, b2, g2 = self.mod(time).unsqueeze(1).chunk(6, dim=-1)
        x = x + g1 * self.attn(self.norm1(x) * (1 + s1) + b1)
        return x + g2 * self.mlp(self.norm2(x) * (1 + s2) + b2)


class NeuroSonic(nn.Module):
    def __init__(self, cfg: Config, checkpoint_blocks=False):
        super().__init__()
        self.cfg = cfg
        self.checkpoint_blocks = checkpoint_blocks
        d = cfg.width
        self.ne = cfg.eeg_len // cfg.eeg_patch
        self.na = cfg.audio_len // cfg.audio_patch
        self.eeg = nn.Linear(cfg.channels * cfg.eeg_patch, d)
        self.audio = nn.Linear(cfg.audio_patch, d)
        self.modality = nn.Parameter(torch.randn(2, d) * 0.02)
        self.position = nn.Parameter(torch.randn(max(self.ne, self.na), d) * 0.02)
        self.register_buffer(
            "freq", torch.exp(-math.log(10000.0) * torch.arange(d // 2) / (d // 2))
        )
        self.time = nn.Sequential(nn.Linear(d, d), nn.SiLU(), nn.Linear(d, d))
        self.blocks = nn.ModuleList(
            [
                Block(
                    cfg,
                    cfg.dropout
                    if cfg.edge_blocks <= i < cfg.depth - cfg.edge_blocks
                    else 0.0,
                )
                for i in range(cfg.depth)
            ]
        )
        self.decoder = nn.Sequential(nn.LayerNorm(d), nn.Linear(d, cfg.audio_patch))

    def forward(self, z, t, eeg):
        """z [B, samples], t [B], eeg [B, C, time] -> clean audio [B, samples]."""
        b = z.shape[0]
        c = self.cfg
        if (
            z.shape != (b, c.audio_len)
            or eeg.shape != (b, c.channels, c.eeg_len)
            or t.shape != (b,)
        ):
            raise ValueError(
                f"invalid z/t/eeg shapes: {z.shape}, {t.shape}, {eeg.shape}"
            )
        patches = eeg.unfold(-1, c.eeg_patch, c.eeg_patch).transpose(1, 2).flatten(2)
        e = self.eeg(patches) + self.modality[0] + self.position[: self.ne]
        a = (
            self.audio(z.reshape(b, self.na, c.audio_patch))
            + self.modality[1]
            + self.position[: self.na]
        )
        x = torch.cat((e, a), dim=1)
        angles = (t[:, None] * 1000) * self.freq
        time = self.time(torch.cat((angles.cos(), angles.sin()), dim=-1))
        for block in self.blocks:
            if self.checkpoint_blocks and self.training:
                x = checkpoint(block, x, time, use_reentrant=False)
            else:
                x = block(x, time)
        return self.decoder(x[:, self.ne :]).flatten(1)
