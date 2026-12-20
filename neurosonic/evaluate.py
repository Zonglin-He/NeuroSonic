"""Evaluate held-out subjects using only EEG and seeded Gaussian initial states."""

import argparse
import csv
import json
import time
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

from .checkpoints import load_ema
from .data import Pairs
from .flow import sample
from .infer import write_wav
from .metrics import VGGish, dnsmos, frechet, spectral


def timed_sample(model, eeg, rng, steps, endpoint):
    """Time only ODE integration. CUDA work must complete before reading the clock."""
    if eeg.is_cuda:
        torch.cuda.synchronize(eeg.device)
    start = time.perf_counter()
    prediction = sample(model, eeg, generator=rng, steps=steps, endpoint=endpoint)
    if eeg.is_cuda:
        torch.cuda.synchronize(eeg.device)
    elapsed = time.perf_counter() - start
    return prediction.cpu(), elapsed / len(prediction)


def score_clips(prediction, reference, audio_rate, dns):
    """Compute per-clip metrics. FAD needs embeddings from the whole dataset."""
    lsd, sc = spectral(prediction, reference)
    scores = {"LSD": lsd, "SC": sc}
    if dns:
        predicted_mos = dnsmos(prediction, audio_rate)
        reference_mos = dnsmos(reference, audio_rate)
        for index, name in enumerate(("SIG", "BAK", "OVRL")):
            scores[name] = predicted_mos[:, index]
            scores["reference_" + name] = reference_mos[:, index]
    return scores


@torch.inference_mode()
def evaluate(
    checkpoint,
    root,
    out,
    *,
    device="cpu",
    batch_size=1,
    seed=42,
    steps=None,
    endpoint=None,
    vggish=None,
    dns=False,
    wavs=False,
):
    model, training_subjects = load_ema(checkpoint, device)
    cfg = model.cfg
    dataset = Pairs(root, cfg, "test")
    if set(dataset.subjects).intersection(training_subjects):
        raise ValueError("test subject seen in checkpoint training")
    if vggish and (cfg.audio_rate != 16000 or cfg.seconds < 1):
        raise ValueError("VGGish requires 16 kHz and at least one second")
    embed = VGGish(vggish) if vggish else None
    rng = torch.Generator(device=device).manual_seed(seed)
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    rows = []
    reference_embeddings, predicted_embeddings = [], []
    for eeg, reference in DataLoader(dataset, batch_size=batch_size, shuffle=False):
        eeg = eeg.to(device)
        prediction, seconds_per_clip = timed_sample(model, eeg, rng, steps, endpoint)
        batch_metrics = score_clips(prediction, reference, cfg.audio_rate, dns)
        if embed:
            reference_embeddings.append(embed(reference))
            predicted_embeddings.append(embed(prediction))
        # The loader preserves manifest order, including a short final batch.
        for i, waveform in enumerate(prediction):
            clip_index = len(rows)
            path, subject = dataset.items[clip_index]
            row = dict(subject=subject, file=path.name)
            for name, values in batch_metrics.items():
                row[name] = float(values[i])
            row["seconds_per_clip"] = seconds_per_clip
            rows.append(row)
            if wavs:
                write_wav(
                    out / "wav" / f"{clip_index:06d}.wav", cfg.audio_rate, waveform
                )

    with (out / "clips.csv").open("w", encoding="utf-8", newline="") as f:
        columns = ["subject", "file", "LSD", "SC", "seconds_per_clip"]
        if dns:
            columns.extend(
                [
                    "SIG",
                    "reference_SIG",
                    "BAK",
                    "reference_BAK",
                    "OVRL",
                    "reference_OVRL",
                ]
            )
        writer = csv.DictWriter(f, fieldnames=columns)
        writer.writeheader()
        writer.writerows(rows)
    metrics = {
        key: float(np.mean([row[key] for row in rows]))
        for key in columns
        if key not in ("subject", "file")
    }
    if embed:
        metrics["FAD"] = frechet(
            np.concatenate(reference_embeddings), np.concatenate(predicted_embeddings)
        )
    summary = dict(
        dataset=cfg.dataset,
        objective=cfg.objective,
        test_subjects=dataset.subjects,
        clips=len(dataset),
        seed=seed,
        steps=cfg.steps if steps is None else steps,
        endpoint=endpoint or cfg.endpoint,
        device=str(device),
        batch_size=batch_size,
        weights="ema",
        checkpoint=str(checkpoint),
        fad_backend="torchaudio-2.8-vggish" if vggish else None,
        dnsmos_backend="torchmetrics-p835" if dns else None,
        metrics=metrics,
    )
    result = json.dumps(summary, indent=2, allow_nan=False)
    (out / "summary.json").write_text(result, encoding="utf-8")
    print(result)
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint")
    parser.add_argument("root")
    parser.add_argument("out")
    parser.add_argument(
        "--device", default="cuda" if torch.cuda.is_available() else "cpu"
    )
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--steps", type=int)
    parser.add_argument("--endpoint", choices=["heun", "euler"])
    parser.add_argument("--vggish", type=Path, help="torchaudio 2.8 VGGish .pt for FAD")
    parser.add_argument(
        "--dns",
        action="store_true",
        help="score generated and reference speech with DNSMOS",
    )
    parser.add_argument("--wavs", action="store_true")
    args = parser.parse_args()
    evaluate(
        args.checkpoint,
        args.root,
        args.out,
        device=args.device,
        batch_size=args.batch_size,
        seed=args.seed,
        steps=args.steps,
        endpoint=args.endpoint,
        vggish=args.vggish,
        dns=args.dns,
        wavs=args.wavs,
    )


if __name__ == "__main__":
    main()
