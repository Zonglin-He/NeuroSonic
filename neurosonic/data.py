"""Windowed EEG/audio pairs with subject-disjoint splits."""

import csv
import json
from dataclasses import asdict
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset


def geometry(c):
    return {
        k: asdict(c)[k]
        for k in ("dataset", "channels", "eeg_rate", "audio_rate", "seconds")
    }


def normalize_eeg(eeg, c):
    x = np.asarray(eeg, dtype=np.float32)
    if x.shape != (c.channels, c.eeg_len) or not np.isfinite(x).all():
        raise ValueError(f"invalid EEG shape or values: {x.shape}")
    # Per-window/channel z score, no fitted statistics shared across subjects.
    return (x - x.mean(-1, keepdims=True)) / x.std(-1, keepdims=True).clip(min=1e-12)


def read_manifest(root, cfg):
    root = Path(root)
    if json.loads((root / "geometry.json").read_text(encoding="utf-8")) != geometry(
        cfg
    ):
        raise ValueError("dataset identity, window or sampling settings differ")
    splits = {"train": [], "test": []}
    subjects, files = {}, set()
    with (root / "pairs.csv").open(encoding="utf-8-sig", newline="") as f:
        for row in csv.DictReader(f):
            s, split = row["subject"].strip().casefold(), row["split"].strip()
            p = (root / row["path"]).resolve()
            if not s or split not in splits or subjects.setdefault(s, split) != split:
                raise ValueError(f"invalid split or cross-subject leakage: {row}")
            if p in files:
                raise ValueError(f"repeated sample: {p}")
            files.add(p)
            splits[split].append((p, s))
    if not all(splits.values()):
        raise ValueError("train and test must each have at least one subject")
    return splits


class Pairs(Dataset):
    def __init__(self, root, cfg, split):
        self.cfg = cfg
        self.items = read_manifest(root, cfg)[split]
        self.subjects = sorted({s for _, s in self.items})

    def __len__(self):
        return len(self.items)

    def __getitem__(self, i):
        p, _ = self.items[i]
        with np.load(p, allow_pickle=False) as f:
            eeg = normalize_eeg(f["eeg"], self.cfg)
            audio = np.asarray(f["audio"], dtype=np.float32)
        if audio.shape != (self.cfg.audio_len,) or not np.isfinite(audio).all():
            raise ValueError(f"invalid audio in {p}")
        return torch.from_numpy(eeg), torch.from_numpy(audio)
