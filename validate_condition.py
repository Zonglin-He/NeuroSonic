"""Can the model use EEG when the noisy state is identical across examples?"""

import json
from dataclasses import replace
import torch

from neurosonic.config import Config
from neurosonic.flow import flow_loss
from neurosonic.model import NeuroSonic


def main():
    torch.set_num_threads(2)
    torch.manual_seed(42)
    cfg = replace(Config.read("configs/smoke.json"), dropout=0.0)
    model = NeuroSonic(cfg)
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.001)
    t = torch.zeros(2)
    noise = torch.randn(1, cfg.audio_len).expand(2, -1)
    # Two distinct, standardized channel patterns. Identical audio input at t=0.
    axis = torch.arange(cfg.eeg_len) / cfg.eeg_rate
    pattern = torch.sin(2 * torch.pi * axis * 5)
    eeg = torch.stack([pattern, pattern, -pattern, -pattern])
    eeg = torch.stack([eeg, -eeg])
    wave = (
        torch.sin(2 * torch.pi * torch.arange(cfg.audio_len) * 200 / cfg.audio_rate)
        * 0.3
    )
    audio = torch.stack([wave, -wave])

    def loss(e):
        return flow_loss(model, e, audio, t=t, noise=noise)

    initial = loss(eeg).item()
    for _ in range(150):
        optimizer.zero_grad()
        loss(eeg).backward()
        optimizer.step()
    model.eval()
    with torch.no_grad():
        matched = loss(eeg).item()
        swapped = loss(eeg.flip(0)).item()
    print(
        json.dumps(
            dict(
                seed=42,
                steps=150,
                t=0,
                examples=2,
                initial_l1=initial,
                matched_l1=matched,
                swapped_l1=swapped,
            )
        )
    )
    assert matched < initial and matched < swapped


if __name__ == "__main__":
    main()
