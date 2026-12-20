"""NeuroSonic §2.2. B = batch size, C = EEG channels, T1/T2 = EEG/audio lengths."""

import torch
from torch import Tensor, nn
from torch.nn import functional as F


def flow_loss(
    model: nn.Module,
    eeg: Tensor,
    audio: Tensor,
    *,
    t: Tensor | None = None,
    noise: Tensor | None = None,
) -> Tensor:
    """One training objective. Optional t and noise allow controlled comparisons."""
    x_clean = audio.float()  # X [B,T2]
    if t is None:
        t = torch.rand(len(x_clean), device=x_clean.device) * model.cfg.t_max
    elif t.shape != (len(x_clean),) or not ((t >= 0) & (t < 1)).all():
        raise ValueError("training requires one 0 <= t < 1 per example")
    epsilon = torch.randn_like(x_clean) if noise is None else noise
    if epsilon.shape != x_clean.shape:
        raise ValueError("noise and audio shapes must match")

    # Eq. (3): one time per waveform, broadcast from [B,1] to [B,T2].
    time = t.float()[:, None]
    z_t = time * x_clean + (1 - time) * epsilon
    x_pred = model(z_t, t, eeg).float()  # X_pred [B,T2]
    if model.cfg.objective == "x":  # Table 3 ablation
        return F.l1_loss(x_pred, x_clean)

    # Eq. (11): v_pred - v_t = (X_pred - X)/(1-t). The shared z_t cancels.
    return ((x_pred - x_clean).abs() / (1 - time)).mean()


def predict_velocity(
    model: nn.Module, eeg: Tensor, z_t: Tensor, index: int, steps: int
) -> Tensor:
    """§2.2 before Eq. (11): v_pred = (X_pred - z_t)/(1-t), shape [B,T2]."""
    if not 0 <= index < steps:
        raise ValueError("velocity requires 0 <= t < 1")
    t = z_t.new_full((len(z_t),), index / steps)
    x_pred = model(z_t, t, eeg).float()
    remaining_time = (steps - index) / steps
    return (x_pred - z_t) / remaining_time


def heun_step(
    model: nn.Module, eeg: Tensor, z_t: Tensor, index: int, steps: int, endpoint: str
) -> Tensor:
    """§2.2, §3.2. One fixed-grid ODE update, [B,T2] -> [B,T2]."""
    dt = 1.0 / steps
    v_start = predict_velocity(model, eeg, z_t, index, steps)
    z_trial = z_t + dt * v_start

    if index + 1 < steps:
        v_end = predict_velocity(model, eeg, z_trial, index + 1, steps)
    elif endpoint == "euler":
        return z_trial
    else:
        # Independent endpoint convention. Eq. (11)'s denominator vanishes at t=1.
        # Estimate the final secant from z_t, the start of the last interval.
        t_end = z_trial.new_ones(len(z_trial))
        x_end = model(z_trial, t_end, eeg).float()
        v_end = (x_end - z_t) / dt

    return z_t + (0.5 * dt) * (v_start + v_end)


@torch.inference_mode()
def sample(
    model: nn.Module,
    eeg: Tensor,
    *,
    noise: Tensor | None = None,
    generator: torch.Generator | None = None,
    steps: int | None = None,
    endpoint: str | None = None,
) -> Tensor:
    """Transport z_0 = ε to z_1. Only the initial state is random."""
    if model.training:
        raise ValueError("call model.eval() before ODE integration")
    steps = model.cfg.steps if steps is None else steps
    endpoint = model.cfg.endpoint if endpoint is None else endpoint
    if steps < 1 or endpoint not in ("heun", "euler"):
        raise ValueError("invalid integration settings")

    shape = (len(eeg), model.cfg.audio_len)
    if noise is None:
        noise = torch.randn(shape, device=eeg.device, generator=generator)
    if noise.shape != shape:
        raise ValueError("wrong initial state")

    z_t = noise.float()
    for index in range(steps):
        z_t = heun_step(model, eeg, z_t, index, steps, endpoint)

    if not torch.isfinite(z_t).all():
        raise FloatingPointError("non-finite audio at ODE endpoint")
    return z_t
