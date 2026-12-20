"""Reconstruct one EEG window from a .npy or paired .npz file using EMA weights."""

import argparse
from pathlib import Path

import numpy as np
import torch
from scipy.io import wavfile

from .checkpoints import load_ema
from .data import normalize_eeg
from .flow import sample


def write_wav(path, rate, audio):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    wavfile.write(path, rate, audio.detach().cpu().float().numpy())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint")
    parser.add_argument("eeg", type=Path)
    parser.add_argument("wav", type=Path)
    parser.add_argument(
        "--device", default="cuda" if torch.cuda.is_available() else "cpu"
    )
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--steps", type=int)
    parser.add_argument("--endpoint", choices=["heun", "euler"])
    args = parser.parse_args()
    model, _ = load_ema(args.checkpoint, args.device)
    if args.eeg.suffix.lower() == ".npz":
        with np.load(args.eeg, allow_pickle=False) as data:
            eeg = data["eeg"]
    else:
        eeg = np.load(args.eeg, allow_pickle=False)
    eeg = torch.from_numpy(normalize_eeg(eeg, model.cfg))[None].to(args.device)
    rng = torch.Generator(device=args.device).manual_seed(args.seed)
    waveform = sample(
        model, eeg, generator=rng, steps=args.steps, endpoint=args.endpoint
    )
    write_wav(args.wav, model.cfg.audio_rate, waveform[0])
    print(
        f"{args.wav}: {waveform.shape[1]} samples, peak={waveform.abs().max().item():.5g}"
    )


if __name__ == "__main__":
    main()
