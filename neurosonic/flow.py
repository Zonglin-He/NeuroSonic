"""Linear probability path, velocity supervision and fixed-grid transport."""

import torch
from torch.nn import functional as F


def flow_loss(model, eeg, audio, *, t=None, noise=None):
    """Eq. (3), (11). The x-loss control changes only the supervised quantity."""
    x = audio.float()
    if t is None:
        t = torch.rand(len(x), device=x.device) * model.cfg.t_max
    elif t.shape != (len(x),) or not ((t >= 0) & (t < 1)).all():
        raise ValueError("training requires one 0 <= t < 1 per example")
    if noise is None:
        noise = torch.randn_like(x)
    if noise.shape != x.shape:
        raise ValueError("noise and audio shapes must match")
    u = t.float()[:, None]
    z = u * x + (1 - u) * noise
    pred = model(z, t, eeg).float()
    if model.cfg.objective == "x":
        return F.l1_loss(pred, x)
    # (v_pred - v_target) = (pred - x)/(1-t). Cancel z before subtraction.
    return ((pred - x).abs() / (1 - u)).mean()


@torch.inference_mode()
def sample(model, eeg, *, noise=None, generator=None, steps=None, endpoint=None):
    """No target audio is consumed. Reusing the initial noise fixes the trajectory."""
    if model.training:
        raise ValueError("call model.eval() before ODE integration")
    cfg = model.cfg
    n = cfg.steps if steps is None else steps
    endpoint = cfg.endpoint if endpoint is None else endpoint
    if n < 1 or endpoint not in ("heun", "euler"):
        raise ValueError("invalid integration settings")
    shape = (len(eeg), cfg.audio_len)
    if noise is None:
        noise = torch.randn(shape, device=eeg.device, generator=generator)
    if noise.shape != shape:
        raise ValueError("wrong initial state")
    z = noise.float()
    h = 1.0 / n

    def velocity(state, i, previous=None):
        t = state.new_full((len(state),), i / n)
        clean = model(state, t, eeg).float()
        # Use the last interval's secant at t=1. This preserves constant velocity.
        if i == n:
            return (clean - previous) / h
        return (clean - state) / ((n - i) / n)

    for i in range(n):
        k1 = velocity(z, i)
        trial = z + h * k1
        if i == n - 1 and endpoint == "euler":
            z = trial
        else:
            k2 = velocity(trial, i + 1, z)
            z = z + (0.5 * h) * (k1 + k2)
    if not torch.isfinite(z).all():
        raise FloatingPointError("non-finite audio at ODE endpoint")
    return z
