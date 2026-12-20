"""Epoch-based AdamW training, EMA and restartable checkpoints."""

import argparse
import copy
import hashlib
import json
from dataclasses import asdict, replace
from pathlib import Path
import torch
from torch.utils.data import DataLoader

from .config import Config
from .model import NeuroSonic
from .flow import flow_loss
from .data import Pairs


def save(state, path):
    tmp = path.with_suffix(".tmp")
    torch.save(state, tmp)
    tmp.replace(path)


def load_ema(path, device):
    # Avoid loading optimizer tensors into GPU memory during inference.
    state = torch.load(path, map_location="cpu", weights_only=True, mmap=True)
    with torch.device("meta"):
        net = NeuroSonic(Config(**state["config"]))
    net.load_state_dict(state["ema"], assign=True)
    return net.eval().to(device), state["subjects"]


def train(
    c,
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
    root, out = Path(root), Path(out)
    device = torch.device(device)
    micro = c.batch_size if micro_batch is None else micro_batch
    if not 1 <= micro <= c.batch_size:
        raise ValueError("micro-batch must be in [1, batch_size]")
    if bf16 and (device.type != "cuda" or not torch.cuda.is_bf16_supported()):
        raise ValueError("--bf16 requires BF16-capable CUDA")
    torch.manual_seed(c.seed)
    data = Pairs(root, c, "train")
    manifest = hashlib.sha256((root / "pairs.csv").read_bytes()).hexdigest()
    execution = dict(micro_batch=micro, bf16=bf16, checkpoint_blocks=checkpoint_blocks)
    out.mkdir(exist_ok=True, parents=True)
    path = out / "last.pt"
    if not resume and (path.exists() or (out / "history.jsonl").exists()):
        raise FileExistsError("use --resume or a different run directory")
    net = NeuroSonic(c, checkpoint_blocks).to(device)
    ema = copy.deepcopy(net).requires_grad_(False).eval()
    opt = torch.optim.AdamW(net.parameters(), lr=c.lr, weight_decay=c.weight_decay)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=c.epochs)
    start = 0
    if resume:
        state = torch.load(path, map_location="cpu", weights_only=True, mmap=True)
        if state["config"] != asdict(c) or state["manifest"] != manifest:
            raise ValueError("checkpoint config or data manifest changed")
        if state.get("execution", execution) != execution:
            raise ValueError(
                "resume with the same micro-batch, precision and checkpointing"
            )
        net.load_state_dict(state["model"])
        ema.load_state_dict(state["ema"])
        opt.load_state_dict(state["optimizer"])
        sched.load_state_dict(state["scheduler"])
        start = state["epoch"]
        torch.set_rng_state(state["rng"])
        if device.type == "cuda" and state["cuda_rng"] is not None:
            torch.cuda.set_rng_state(state["cuda_rng"], device)
        # CPU AdamW may keep references to the memory-mapped checkpoint on Windows.
        for group in opt.state.values():
            for key, val in group.items():
                if torch.is_tensor(val):
                    group[key] = val.clone()
        del state
    end = c.epochs if stop_after is None else min(stop_after, c.epochs)
    if end <= start:
        raise ValueError("no remaining epochs under the specified limit")
    (out / "config.json").write_text(json.dumps(asdict(c), indent=2), encoding="utf-8")
    print(
        json.dumps(
            dict(
                device=str(device),
                torch=str(torch.__version__),
                train_subjects=data.subjects,
                examples=len(data),
                params=sum(p.numel() for p in net.parameters()),
            )
        ),
        flush=True,
    )
    for epoch in range(start, end):
        # Shuffle only training subjects. Keep the final partial batch.
        loader = DataLoader(
            data,
            batch_size=c.batch_size,
            shuffle=True,
            num_workers=workers,
            pin_memory=device.type == "cuda",
            generator=torch.Generator().manual_seed(c.seed + epoch),
        )
        lr = opt.param_groups[0]["lr"]
        total = 0.0
        for eeg, x in loader:
            opt.zero_grad(set_to_none=True)
            for ei, xi in zip(eeg.split(micro), x.split(micro)):
                ei, xi = (
                    ei.to(device, non_blocking=True),
                    xi.to(device, non_blocking=True),
                )
                with torch.autocast(device.type, dtype=torch.bfloat16, enabled=bf16):
                    loss = flow_loss(net, ei, xi)
                (loss * (len(xi) / len(x))).backward()
                total += loss.item() * len(xi)
            torch.nn.utils.clip_grad_norm_(
                net.parameters(), c.grad_clip, error_if_nonfinite=True
            )
            opt.step()
            with torch.no_grad():
                for avg, param in zip(ema.parameters(), net.parameters()):
                    avg.lerp_(param, 1 - c.ema)
        sched.step()
        record = dict(epoch=epoch + 1, train_loss=total / len(data), lr=lr)
        save(
            dict(
                config=asdict(c),
                execution=execution,
                model=net.state_dict(),
                ema=ema.state_dict(),
                optimizer=opt.state_dict(),
                scheduler=sched.state_dict(),
                epoch=epoch + 1,
                subjects=data.subjects,
                manifest=manifest,
                rng=torch.get_rng_state(),
                cuda_rng=torch.cuda.get_rng_state(device)
                if device.type == "cuda"
                else None,
            ),
            path,
        )
        with (out / "history.jsonl").open("a", encoding="utf-8") as f:
            f.write(json.dumps(record) + "\n")
        print(json.dumps(record), flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("config")
    p.add_argument("root")
    p.add_argument("out")
    p.add_argument("--objective", choices=["velocity", "x"])
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--workers", type=int, default=0)
    p.add_argument("--micro-batch", type=int)
    p.add_argument("--bf16", action="store_true")
    p.add_argument("--checkpoint-blocks", action="store_true")
    p.add_argument("--resume", action="store_true")
    p.add_argument(
        "--stop-after",
        type=int,
        help="stop at this epoch without changing cosine schedule",
    )
    args = vars(p.parse_args())
    c = Config.read(args.pop("config"))
    objective = args.pop("objective")
    train(replace(c, objective=objective or c.objective), **args)


if __name__ == "__main__":
    main()
