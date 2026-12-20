import json
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class Config:
    dataset: str
    channels: int
    eeg_rate: int
    seconds: float
    eeg_patch: int
    audio_rate: int = 16000
    audio_patch: int = 320

    depth: int = 16
    width: int = 1024
    heads: int = 16
    expansion: int = 4
    dropout: float = 0.1
    edge_blocks: int = 4

    epochs: int = 400
    batch_size: int = 32
    lr: float = 1e-4
    weight_decay: float = 0.01
    ema: float = 0.9999
    t_max: float = 0.999
    objective: str = "velocity"
    steps: int = 100
    endpoint: str = "heun"
    seed: int = 42
    grad_clip: float = 1.0

    def __post_init__(self):
        if (
            min(
                self.channels,
                self.eeg_patch,
                self.audio_patch,
                self.eeg_rate,
                self.audio_rate,
                self.width,
                self.depth,
                self.heads,
                self.expansion,
                self.epochs,
                self.batch_size,
                self.steps,
                self.seconds,
                self.lr,
                self.grad_clip,
            )
            <= 0
        ):
            raise ValueError(
                "dimensions, rates, steps and training budget must be positive"
            )
        if self.width % self.heads or self.width % 2:
            raise ValueError("width must be even and divisible by heads")
        if not 0 <= self.edge_blocks * 2 <= self.depth:
            raise ValueError("invalid dropout region")
        if not (0 < self.t_max < 1 and 0 <= self.ema < 1 and 0 <= self.dropout < 1):
            raise ValueError("invalid t_max, ema or dropout")
        if self.objective not in ("velocity", "x") or self.endpoint not in (
            "heun",
            "euler",
        ):
            raise ValueError("invalid loss or solver")
        for rate, patch in [
            (self.eeg_rate, self.eeg_patch),
            (self.audio_rate, self.audio_patch),
        ]:
            if (self.seconds * rate) % patch:
                raise ValueError(
                    "each window must contain whole non-overlapping patches"
                )

    @property
    def eeg_len(self):
        return int(self.eeg_rate * self.seconds)

    @property
    def audio_len(self):
        return int(self.audio_rate * self.seconds)

    @classmethod
    def read(cls, path):
        return cls(**json.loads(Path(path).read_text(encoding="utf-8")))
