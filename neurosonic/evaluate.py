"""Evaluate held-out subjects using only EEG and seeded Gaussian initial states."""

import argparse
import csv
import json
import time
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

from .data import Pairs
from .flow import sample
from .infer import write_wav
from .metrics import spectral, frechet, VGGish, dnsmos
from .train import load_ema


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
    model, seen = load_ema(checkpoint, device)
    c = model.cfg
    ds = Pairs(root, c, "test")
    if set(ds.subjects).intersection(seen):
        raise ValueError("test subject seen in checkpoint training")
    if vggish and (c.audio_rate != 16000 or c.seconds < 1):
        raise ValueError("VGGish requires 16 kHz and at least one second")
    embed = VGGish(vggish) if vggish else None
    rng = torch.Generator(device=device).manual_seed(seed)
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    rows, real, fake = [], [], []
    for eeg, ref in DataLoader(ds, batch_size=batch_size, shuffle=False):
        eeg = eeg.to(device)
        if eeg.is_cuda:
            torch.cuda.synchronize(eeg.device)
        start = time.perf_counter()
        pred = sample(model, eeg, generator=rng, steps=steps, endpoint=endpoint)
        if eeg.is_cuda:
            torch.cuda.synchronize(eeg.device)
        elapsed = time.perf_counter() - start
        pred = pred.cpu()
        lsd, sc = spectral(pred, ref)
        if embed:
            real.append(embed(ref))
            fake.append(embed(pred))
        if dns:
            mos = dnsmos(pred, c.audio_rate)
            gt = dnsmos(ref, c.audio_rate)
        for i in range(len(pred)):
            p, subject = ds.items[len(rows)]
            row = dict(
                subject=subject,
                file=p.name,
                LSD=lsd[i].item(),
                SC=sc[i].item(),
                seconds_per_clip=elapsed / len(pred),
            )
            if dns:
                for j, name in enumerate(["SIG", "BAK", "OVRL"]):
                    row[name] = float(mos[i, j])
                    row["reference_" + name] = float(gt[i, j])
            if wavs:
                write_wav(out / "wav" / f"{len(rows):06d}.wav", c.audio_rate, pred[i])
            rows.append(row)
    with (out / "clips.csv").open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    metrics = {key: float(np.mean([r[key] for r in rows])) for key in list(rows[0])[2:]}
    if embed:
        metrics["FAD"] = frechet(np.concatenate(real), np.concatenate(fake))
    summary = dict(
        dataset=c.dataset,
        objective=c.objective,
        test_subjects=ds.subjects,
        clips=len(ds),
        seed=seed,
        steps=steps or c.steps,
        endpoint=endpoint or c.endpoint,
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
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("checkpoint")
    p.add_argument("root")
    p.add_argument("out")
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--batch-size", type=int, default=1)
    p.add_argument("--steps", type=int)
    p.add_argument("--endpoint", choices=["heun", "euler"])
    p.add_argument("--vggish", type=Path, help="torchaudio 2.8 VGGish .pt for FAD")
    p.add_argument(
        "--dns",
        action="store_true",
        help="score generated and reference speech with DNSMOS",
    )
    p.add_argument("--wavs", action="store_true")
    evaluate(**vars(p.parse_args()))


if __name__ == "__main__":
    main()
