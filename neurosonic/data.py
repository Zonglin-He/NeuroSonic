"""Windowed EEG/audio pairs with subject-disjoint splits."""

import csv
import json
from pathlib import Path

import numpy as np
import torch
from scipy import io, signal
from torch.utils.data import Dataset

from .config import Config


def filter_eeg(x, rate):
    """Apply on a run/trial before cutting windows. Requires prior artifact handling."""
    b, a = signal.iirnotch(50.0, 30.0, fs=rate)
    x = signal.filtfilt(b, a, x, axis=-1)
    sos = signal.butter(4, [0.1, 30.0], fs=rate, btype="bandpass", output="sos")
    return signal.sosfiltfilt(sos, x, axis=-1).astype(np.float32)


def eav_mat(path, key):
    """Locate the 200-trial tensor by dimensions, also allowing partial test fixtures."""

    def select(arrays):
        matches = []
        for name, a in arrays:
            if (
                (key is None or name == key)
                and len(a.shape) == 3
                and 10000 in a.shape
                and 30 in a.shape
            ):
                matches.append(a)
        if len(matches) != 1:
            raise ValueError(
                f"expected one [trials,10000,30] tensor in {path}, check --mat-key"
            )
        x = np.asarray(matches[0], dtype=np.float32)
        # MATLAB v7.3 may store axes in reverse order. Keep trials on axis 0.
        channel_axis = x.shape.index(30)
        time_axis = x.shape.index(10000)
        return np.moveaxis(x, (channel_axis, time_axis), (1, 2))

    try:
        content = io.loadmat(path)
    except NotImplementedError:
        import h5py

        with h5py.File(path, "r") as f:
            return select((k, v) for k, v in f.items() if isinstance(v, h5py.Dataset))
    return select((k, v) for k, v in content.items() if isinstance(v, np.ndarray))


def geometry(c: Config):
    return {
        k: getattr(c, k)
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
    metadata = json.loads((root / "geometry.json").read_text(encoding="utf-8"))
    if metadata != geometry(cfg):
        raise ValueError("dataset identity, window or sampling settings differ")
    splits = {"train": [], "test": []}
    subject_splits = {}
    files = set()
    with (root / "pairs.csv").open(encoding="utf-8-sig", newline="") as f:
        for row in csv.DictReader(f):
            subject = row["subject"].strip().casefold()
            split = row["split"].strip()
            path = (root / row["path"]).resolve()
            if not subject or split not in splits:
                raise ValueError(f"invalid split or subject: {row}")
            if subject in subject_splits and subject_splits[subject] != split:
                raise ValueError(f"cross-subject leakage: {subject} is in both splits")
            if path in files:
                raise ValueError(f"repeated sample: {path}")

            subject_splits[subject] = split
            files.add(path)
            splits[split].append((path, subject))
    if not all(splits.values()):
        raise ValueError("train and test must each have at least one subject")
    return splits


class Pairs(Dataset):
    """Load a normalized EEG window [C,T1] and its mono waveform [T2]."""

    def __init__(self, root, cfg, split):
        self.cfg = cfg
        self.items = read_manifest(root, cfg)[split]
        self.subjects = sorted({s for _, s in self.items})

    def __len__(self):
        return len(self.items)

    def __getitem__(self, i):
        path, _ = self.items[i]
        with np.load(path, allow_pickle=False) as pair:
            eeg = normalize_eeg(pair["eeg"], self.cfg)
            audio = np.asarray(pair["audio"], dtype=np.float32)
        if audio.shape != (self.cfg.audio_len,) or not np.isfinite(audio).all():
            raise ValueError(f"invalid audio in {path}")
        return torch.from_numpy(eeg), torch.from_numpy(audio)
