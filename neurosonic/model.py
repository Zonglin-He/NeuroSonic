"""EEG-conditioned clean waveform predictor, equations (4)–(10)."""

import math

import torch
from torch import Tensor, nn
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint

from .config import Config


class Attention(nn.Module):
    """Global self-attention over EEG and audio tokens, with per-head Q/K RMSNorm."""

    def __init__(self, width: int, heads: int, dropout: float):
        super().__init__()
        self.heads = heads
        self.qkv = nn.Linear(width, 3 * width)
        self.q_norm = nn.RMSNorm(width // heads, eps=1e-6)
        self.k_norm = nn.RMSNorm(width // heads, eps=1e-6)
        self.dropout = dropout
        self.out = nn.Sequential(nn.Linear(width, width), nn.Dropout(dropout))

    def forward(self, x: Tensor) -> Tensor:
        batch, tokens, width = x.shape
        # Split projections into [batch, heads, tokens, head_dim] before RMSNorm.
        qkv = self.qkv(x).reshape(batch, tokens, 3, self.heads, width // self.heads)
        query, key, value = qkv.permute(2, 0, 3, 1, 4)
        # Eqs. (9)–(10): normalize Q and K within each head.
        attended = F.scaled_dot_product_attention(
            self.q_norm(query).to(value.dtype),
            self.k_norm(key).to(value.dtype),
            value,
            dropout_p=self.dropout if self.training else 0.0,
        )
        return self.out(attended.transpose(1, 2).reshape(batch, tokens, width))


class GatedMLP(nn.Module):
    """SwiGLU feed-forward branch."""

    def __init__(self, width: int, hidden: int, dropout: float):
        super().__init__()
        self.up = nn.Linear(width, 2 * hidden)
        self.down = nn.Linear(hidden, width)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x: Tensor) -> Tensor:
        gate, value = self.up(x).chunk(2, dim=-1)
        return self.dropout(self.down(F.silu(gate) * value))


class Block(nn.Module):
    """Each residual branch has its own time-dependent scale, shift and gate."""

    def __init__(self, cfg: Config, dropout: float):
        super().__init__()
        width = cfg.width
        self.attn = Attention(width, cfg.heads, dropout)
        self.mlp = GatedMLP(width, width * cfg.expansion, dropout)
        self.mod = nn.Sequential(nn.SiLU(), nn.Linear(width, 6 * width))
        self.norm1 = nn.LayerNorm(width, elementwise_affine=False)
        self.norm2 = nn.LayerNorm(width, elementwise_affine=False)

    def forward(self, x: Tensor, time: Tensor) -> Tensor:
        # One set of modulation parameters per example, shared across tokens.
        attn_scale, attn_shift, attn_gate, mlp_scale, mlp_shift, mlp_gate = (
            self.mod(time).unsqueeze(1).chunk(6, dim=-1)
        )
        # Eqs. (7)–(8): AdaLN followed by a gated residual for each branch.
        attn_input = self.norm1(x) * (1 + attn_scale) + attn_shift
        x = x + attn_gate * self.attn(attn_input)
        mlp_input = self.norm2(x) * (1 + mlp_scale) + mlp_shift
        return x + mlp_gate * self.mlp(mlp_input)


class NeuroSonic(nn.Module):
    """Predict clean audio from a noisy waveform, its flow time and paired EEG."""

    def __init__(self, cfg: Config, checkpoint_blocks: bool = False):
        super().__init__()
        self.cfg = cfg
        self.checkpoint_blocks = checkpoint_blocks
        width = cfg.width
        self.ne = cfg.eeg_len // cfg.eeg_patch
        self.na = cfg.audio_len // cfg.audio_patch
        self.eeg = nn.Linear(cfg.channels * cfg.eeg_patch, width)
        self.audio = nn.Linear(cfg.audio_patch, width)
        self.modality = nn.Parameter(torch.randn(2, width) * 0.02)
        self.position = nn.Parameter(torch.randn(max(self.ne, self.na), width) * 0.02)

        half = width // 2
        self.register_buffer(
            "freq", torch.exp(-math.log(10000.0) * torch.arange(half) / half)
        )
        self.time = nn.Sequential(
            nn.Linear(width, width), nn.SiLU(), nn.Linear(width, width)
        )

        self.blocks = nn.ModuleList()
        for index in range(cfg.depth):
            in_middle = cfg.edge_blocks <= index < cfg.depth - cfg.edge_blocks
            self.blocks.append(Block(cfg, cfg.dropout if in_middle else 0.0))
        self.decoder = nn.Sequential(
            nn.LayerNorm(width), nn.Linear(width, cfg.audio_patch)
        )

    def _tokenize(self, eeg: Tensor, waveform: Tensor) -> Tensor:
        """Concatenate modalities along the sequence axis, EEG first (Eq. 6)."""
        patch = self.cfg.eeg_patch
        # [B,C,T] -> [B,C,Ne,P] -> [B,Ne,C*P]. Preserve channel order within each patch.
        eeg_patches = eeg.unfold(-1, patch, patch).transpose(1, 2).flatten(2)
        audio_patches = waveform.reshape(len(waveform), self.na, self.cfg.audio_patch)
        # Eqs. (4)–(5): patch projection + modality embedding + position.
        eeg_tokens = self.eeg(eeg_patches) + self.modality[0] + self.position[: self.ne]
        audio_tokens = (
            self.audio(audio_patches) + self.modality[1] + self.position[: self.na]
        )
        return torch.cat((eeg_tokens, audio_tokens), dim=1)

    def _embed_time(self, t: Tensor) -> Tensor:
        angles = (t[:, None] * 1000) * self.freq
        return self.time(torch.cat((angles.cos(), angles.sin()), dim=-1))

    def forward(self, z: Tensor, t: Tensor, eeg: Tensor) -> Tensor:
        """z [B, samples], t [B], eeg [B, C, time] -> clean audio [B, samples]."""
        batch = z.shape[0]
        if (
            z.shape != (batch, self.cfg.audio_len)
            or eeg.shape != (batch, self.cfg.channels, self.cfg.eeg_len)
            or t.shape != (batch,)
        ):
            raise ValueError(
                f"invalid z/t/eeg shapes: {z.shape}, {t.shape}, {eeg.shape}"
            )

        tokens = self._tokenize(eeg, z)
        time = self._embed_time(t)
        for block in self.blocks:
            if self.checkpoint_blocks and self.training:
                tokens = checkpoint(block, tokens, time, use_reentrant=False)
            else:
                tokens = block(tokens, time)

        audio_tokens = tokens[:, self.ne :]  # [B, Na, d], discard the EEG prefix
        return self.decoder(audio_tokens).flatten(1)
