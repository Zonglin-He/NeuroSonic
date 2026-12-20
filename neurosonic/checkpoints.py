"""Training checkpoints and EMA-only loading for inference."""

from dataclasses import asdict
from pathlib import Path

import torch

from .config import Config
from .model import NeuroSonic


def save(state: dict, path: Path) -> None:
    """Replace the previous checkpoint only after the new one has been written."""
    temporary = path.with_suffix(".tmp")
    torch.save(state, temporary)
    temporary.replace(path)


def load_ema(
    path: str | Path, device: str | torch.device
) -> tuple[NeuroSonic, list[str]]:
    """Return the EMA model and training subject IDs for the leakage check."""
    state = torch.load(path, map_location="cpu", weights_only=True, mmap=True)
    # Allocate only the EMA weights, leaving optimizer tensors on disk.
    with torch.device("meta"):
        model = NeuroSonic(Config(**state["config"]))
    model.load_state_dict(state["ema"], assign=True)
    return model.eval().to(device), state["subjects"]


def restore_training(
    path: Path,
    model: NeuroSonic,
    ema: NeuroSonic,
    optimizer,
    scheduler,
    *,
    manifest: str,
    execution: dict,
    device: torch.device,
) -> int:
    """Restore an epoch boundary and return the number of completed epochs."""
    state = torch.load(path, map_location="cpu", weights_only=True, mmap=True)
    if state["config"] != asdict(model.cfg) or state["manifest"] != manifest:
        raise ValueError("checkpoint config or data manifest changed")
    # Older checkpoints predate the execution settings.
    if state.get("execution", execution) != execution:
        raise ValueError(
            "resume with the same micro-batch, precision and checkpointing"
        )

    model.load_state_dict(state["model"])
    ema.load_state_dict(state["ema"])
    optimizer.load_state_dict(state["optimizer"])
    scheduler.load_state_dict(state["scheduler"])
    torch.set_rng_state(state["rng"])
    if device.type == "cuda" and state["cuda_rng"] is not None:
        torch.cuda.set_rng_state(state["cuda_rng"], device)

    # Windows cannot replace last.pt while CPU AdamW tensors still reference its mmap.
    for moment in optimizer.state.values():
        for key, value in moment.items():
            if torch.is_tensor(value) and value.device.type == "cpu":
                moment[key] = value.clone()
    return state["epoch"]
