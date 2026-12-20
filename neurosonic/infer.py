"""Reconstruct one EEG window from a .npy or paired .npz file using EMA weights."""

import argparse
from pathlib import Path
import numpy as np
import torch
from scipy.io import wavfile

from .data import normalize_eeg
from .flow import sample
from .train import load_ema


def write_wav(path, rate, audio):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    wavfile.write(path, rate, audio.detach().cpu().float().numpy())


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("checkpoint")
    p.add_argument("eeg", type=Path)
    p.add_argument("wav", type=Path)
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--steps", type=int)
    p.add_argument("--endpoint", choices=["heun", "euler"])
    a = p.parse_args()
    model, _ = load_ema(a.checkpoint, a.device)
    if a.eeg.suffix.lower() == ".npz":
        with np.load(a.eeg, allow_pickle=False) as data:
            eeg = data["eeg"]
    else:
        eeg = np.load(a.eeg, allow_pickle=False)
    eeg = torch.from_numpy(normalize_eeg(eeg, model.cfg))[None].to(a.device)
    rng = torch.Generator(device=a.device).manual_seed(a.seed)
    y = sample(model, eeg, generator=rng, steps=a.steps, endpoint=a.endpoint)
    write_wav(a.wav, model.cfg.audio_rate, y[0])
    print(f"{a.wav}: {y.shape[1]} samples, peak={y.abs().max().item():.5g}")


if __name__ == "__main__":
    main()
