"""Epoch-based AdamW training, EMA and restartable checkpoints."""

import argparse
import copy
import hashlib
import json
from dataclasses import asdict, replace
from pathlib import Path

import torch
from torch.utils.data import DataLoader

from .checkpoints import load_ema, restore_training, save
from .config import Config
from .data import Pairs
from .flow import flow_loss
from .model import NeuroSonic

# Keep the original training-module imports available to existing scripts.
__all__ = ["train", "train_epoch", "update_ema", "load_ema", "save"]


@torch.no_grad()
def update_ema(ema: NeuroSonic, model: NeuroSonic, decay: float) -> None:
    """Update once per optimizer step, regardless of the number of micro-batches."""
    for average, weight in zip(ema.parameters(), model.parameters()):
        average.lerp_(weight, 1 - decay)


def train_epoch(
    model: NeuroSonic,
    ema: NeuroSonic,
    loader: DataLoader,
    optimizer: torch.optim.Optimizer,
    *,
    device: torch.device,
    micro_batch: int,
    bf16: bool,
) -> float:
    """Return mean loss per example, including a potentially short final batch."""
    model.train()
    total_loss = 0.0
    for eeg, audio in loader:
        optimizer.zero_grad(set_to_none=True)
        batch_size = len(audio)
        for eeg_part, audio_part in zip(
            eeg.split(micro_batch), audio.split(micro_batch)
        ):
            eeg_part = eeg_part.to(device, non_blocking=True)
            audio_part = audio_part.to(device, non_blocking=True)
            with torch.autocast(device.type, dtype=torch.bfloat16, enabled=bf16):
                loss = flow_loss(model, eeg_part, audio_part)

            # Each micro-batch contributes in proportion to its actual sample count.
            fraction = len(audio_part) / batch_size
            (loss * fraction).backward()
            total_loss += loss.item() * len(audio_part)

        torch.nn.utils.clip_grad_norm_(
            model.parameters(), model.cfg.grad_clip, error_if_nonfinite=True
        )
        optimizer.step()
        update_ema(ema, model, model.cfg.ema)
    return total_loss / len(loader.dataset)


def train(
    c: Config,
    root,
    out,
    *,
    device="cpu",
    workers=0,
    micro_batch=None,
    bf16=False,
    checkpoint_blocks=False,
    resume=False,
    stop_after=None,
):
    """Train from scratch or resume last.pt without changing the learning-rate schedule."""
    cfg = c
    root, out = Path(root), Path(out)
    device = torch.device(device)
    micro_batch = cfg.batch_size if micro_batch is None else micro_batch
    if not 1 <= micro_batch <= cfg.batch_size:
        raise ValueError("micro-batch must be in [1, batch_size]")
    if bf16 and (device.type != "cuda" or not torch.cuda.is_bf16_supported()):
        raise ValueError("--bf16 requires BF16-capable CUDA")

    torch.manual_seed(cfg.seed)
    data = Pairs(root, cfg, "train")
    manifest = hashlib.sha256((root / "pairs.csv").read_bytes()).hexdigest()
    execution = dict(
        micro_batch=micro_batch, bf16=bf16, checkpoint_blocks=checkpoint_blocks
    )
    out.mkdir(exist_ok=True, parents=True)
    path = out / "last.pt"
    if not resume and (path.exists() or (out / "history.jsonl").exists()):
        raise FileExistsError("use --resume or a different run directory")

    model = NeuroSonic(cfg, checkpoint_blocks).to(device)
    ema = copy.deepcopy(model).requires_grad_(False).eval()
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=cfg.epochs)

    start = 0
    if resume:
        start = restore_training(
            path,
            model,
            ema,
            optimizer,
            scheduler,
            manifest=manifest,
            execution=execution,
            device=device,
        )
    end = cfg.epochs if stop_after is None else min(stop_after, cfg.epochs)
    if end <= start:
        raise ValueError("no remaining epochs under the specified limit")
    (out / "config.json").write_text(
        json.dumps(asdict(cfg), indent=2), encoding="utf-8"
    )
    run_info = dict(
        device=str(device),
        torch=str(torch.__version__),
        train_subjects=data.subjects,
        examples=len(data),
        params=sum(param.numel() for param in model.parameters()),
    )
    print(json.dumps(run_info), flush=True)

    for epoch in range(start, end):
        # Shuffle only training subjects. Keep the final partial batch.
        loader = DataLoader(
            data,
            batch_size=cfg.batch_size,
            shuffle=True,
            num_workers=workers,
            pin_memory=device.type == "cuda",
            generator=torch.Generator().manual_seed(cfg.seed + epoch),
        )
        lr = optimizer.param_groups[0]["lr"]
        mean_loss = train_epoch(
            model,
            ema,
            loader,
            optimizer,
            device=device,
            micro_batch=micro_batch,
            bf16=bf16,
        )
        scheduler.step()
        record = dict(epoch=epoch + 1, train_loss=mean_loss, lr=lr)

        state = dict(
            config=asdict(cfg),
            execution=execution,
            epoch=epoch + 1,
            model=model.state_dict(),
            ema=ema.state_dict(),
            optimizer=optimizer.state_dict(),
            scheduler=scheduler.state_dict(),
            subjects=data.subjects,
            manifest=manifest,
            rng=torch.get_rng_state(),
            cuda_rng=torch.cuda.get_rng_state(device)
            if device.type == "cuda"
            else None,
        )
        save(state, path)
        with (out / "history.jsonl").open("a", encoding="utf-8") as f:
            f.write(json.dumps(record) + "\n")
        print(json.dumps(record), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("config")
    parser.add_argument("root")
    parser.add_argument("out")
    parser.add_argument("--objective", choices=["velocity", "x"])
    parser.add_argument(
        "--device", default="cuda" if torch.cuda.is_available() else "cpu"
    )
    parser.add_argument("--workers", type=int, default=0)
    parser.add_argument("--micro-batch", type=int)
    parser.add_argument("--bf16", action="store_true")
    parser.add_argument("--checkpoint-blocks", action="store_true")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument(
        "--stop-after",
        type=int,
        help="stop at this epoch without changing cosine schedule",
    )
    args = parser.parse_args()
    cfg = Config.read(args.config)
    if args.objective:
        cfg = replace(cfg, objective=args.objective)
    train(
        cfg,
        args.root,
        args.out,
        device=args.device,
        workers=args.workers,
        micro_batch=args.micro_batch,
        bf16=args.bf16,
        checkpoint_blocks=args.checkpoint_blocks,
        resume=args.resume,
        stop_after=args.stop_after,
    )


if __name__ == "__main__":
    main()
