"""Prepare synthetic data, EAV speaking trials or time-aligned CineBrain runs."""

import argparse
import csv
import json
import math
import re
from collections import Counter
from pathlib import Path

import numpy as np
from scipy import io, signal
from scipy.io import wavfile

from .config import Config
from .data import geometry, read_manifest


def read_audio(path, rate):
    sr, x = wavfile.read(path)
    if x.dtype.kind == "i":
        x = x.astype(np.float32) / float(2 ** (8 * x.dtype.itemsize - 1))
    elif x.dtype == np.uint8:
        x = (x.astype(np.float32) - 128) / 128
    else:
        x = x.astype(np.float32)
    if x.ndim == 2:
        x = x.mean(1)
    if sr != rate:
        g = math.gcd(sr, rate)
        x = signal.resample_poly(x, rate // g, sr // g)
    return x


def filter_eeg(x, rate):
    """Apply on a run/trial before cutting windows. Requires prior artifact handling."""
    b, a = signal.iirnotch(50.0, 30.0, fs=rate)
    x = signal.filtfilt(b, a, x, axis=-1)
    sos = signal.butter(4, [0.1, 30.0], fs=rate, btype="bandpass", output="sos")
    return signal.sosfiltfilt(sos, x, axis=-1).astype(np.float32)


def windows(eeg, audio, c, apply_filter, *, count=None):
    if eeg.ndim != 2 or eeg.shape[0] != c.channels or audio.ndim != 1:
        raise ValueError("expected [channels, time] EEG and mono audio")
    if count is None:
        if abs(eeg.shape[1] / c.eeg_rate - len(audio) / c.audio_rate) > 1 / c.eeg_rate:
            raise ValueError(
                "duration mismatch: check synchronization or specify window count"
            )
        count = min(eeg.shape[1] // c.eeg_len, len(audio) // c.audio_len)
    if (
        count <= 0
        or eeg.shape[1] < count * c.eeg_len
        or len(audio) < count * c.audio_len
    ):
        raise ValueError("recording shorter than requested complete paired windows")
    eeg = eeg[:, : count * c.eeg_len]
    if apply_filter:
        eeg = filter_eeg(eeg, c.eeg_rate)
    for i in range(count):
        yield (
            eeg[:, i * c.eeg_len : (i + 1) * c.eeg_len],
            audio[i * c.audio_len : (i + 1) * c.audio_len],
        )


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
        t, ch = x.shape.index(10000), x.shape.index(30)
        return x.transpose(3 - t - ch, ch, t)

    try:
        content = io.loadmat(path)
    except NotImplementedError:
        import h5py

        with h5py.File(path, "r") as f:
            return select((k, v) for k, v in f.items() if isinstance(v, h5py.Dataset))
    return select((k, v) for k, v in content.items() if isinstance(v, np.ndarray))


def eav(root, c, apply_filter, key, cleaned=None):
    # Audio filenames are numbered by interaction, including the listening trials.
    for folder in sorted(root.glob("subject*")):
        if not folder.is_dir() or not re.fullmatch("subject[0-9]+", folder.name):
            continue
        subject = folder.name
        if cleaned:
            if apply_filter:
                raise ValueError("cleaned trials have already been filtered")
            trials = np.load(
                cleaned / f"{subject}.npy", mmap_mode="r", allow_pickle=False
            )
            if trials.ndim != 3 or trials.shape[1:] != (30, 10000):
                raise ValueError("expected cleaned [trials,30,10000]")
        else:
            trials = eav_mat(folder / "EEG" / f"{subject}_eeg.mat", key)
        seen = set()
        for wav in sorted((folder / "Audio").iterdir()):
            if wav.suffix.lower() != ".wav" or "speaking" not in wav.name.lower():
                continue
            number = int(wav.name.split("_")[0])
            if number in seen or not 1 <= number <= len(trials):
                raise ValueError(f"duplicate or invalid trial number in {wav}")
            seen.add(number)
            audio = read_audio(wav, c.audio_rate)
            if abs(len(audio) - 20 * c.audio_rate) > c.audio_rate // 20:
                raise ValueError(f"expected aligned 20 s trial: {wav}")
            for i, (e, x) in enumerate(
                windows(trials[number - 1], audio, c, apply_filter, count=4)
            ):
                yield subject, f"{wav.name}#{i}", e, x
        if not seen:
            raise ValueError(f"no numbered Speaking WAVs in {folder}")
        if len(seen) != 100:
            print(f"Warning: {subject} has {len(seen)} speaking trials (expected 100)")


def cinebrain(index, c, apply_filter):
    # EEG and audio offsets are independent and expressed in seconds.
    with index.open(encoding="utf-8-sig", newline="") as f:
        for line, row in enumerate(csv.DictReader(f), 2):
            e = np.load(index.parent / row["eeg"], mmap_mode="r", allow_pickle=False)
            a = read_audio(index.parent / row["audio"], c.audio_rate)
            i0 = round(float(row.get("eeg_start") or 0) * c.eeg_rate)
            j0 = round(float(row.get("audio_start") or 0) * c.audio_rate)
            if min(i0, j0) < 0:
                raise ValueError("negative offset")
            count = int(row["windows"]) if row.get("windows") else None
            for i, (x, y) in enumerate(
                windows(e[:, i0:], a[j0:], c, apply_filter, count=count)
            ):
                yield row["subject"].strip(), f"row{line}#{i}", x, y


def synthetic(c):
    rng = np.random.default_rng(c.seed)
    for sid in range(3):
        for trial in range(8):
            freq = rng.uniform(3, 10)
            t = np.arange(c.eeg_len) / c.eeg_rate
            a = np.arange(c.audio_len) / c.audio_rate
            eeg = np.sin(
                2 * np.pi * freq * t + np.arange(c.channels)[:, None]
            ) + rng.normal(0, 0.1, (c.channels, len(t)))
            audio = 0.3 * np.sin(2 * np.pi * (120 + freq * 8) * a)
            yield f"sim{sid}", str(trial), eeg, audio


def write_pairs(records, out, c, held):
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    if any(out.iterdir()):
        raise FileExistsError(f"choose an empty output directory: {out}")
    held = {s.strip().casefold() for s in held}
    counts = Counter()
    with (out / "pairs.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["path", "subject", "split", "source"])
        for n, (subject, source, e, x) in enumerate(records):
            s = subject.strip().casefold()
            if not s or not np.isfinite(e).all() or not np.isfinite(x).all():
                raise ValueError(f"invalid pair: {subject}, {source}")
            name = f"{n:06d}.npz"
            np.savez(out / name, eeg=e.astype(np.float32), audio=x.astype(np.float32))
            writer.writerow([name, s, "test" if s in held else "train", source])
            counts[s] += 1
    if held - counts.keys():
        raise ValueError(f"missing test subjects: {held - counts.keys()}")
    (out / "geometry.json").write_text(json.dumps(geometry(c)), encoding="utf-8")
    splits = read_manifest(out, c)
    print(
        json.dumps(
            dict(
                subject_counts=counts,
                train=len(splits["train"]),
                test=len(splits["test"]),
            )
        )
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("config", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--source", type=Path)
    p.add_argument("--test", nargs="+")
    p.add_argument(
        "--filter",
        action="store_true",
        help="additional notch and band-pass, only for unfiltered EEG",
    )
    p.add_argument("--mat-key")
    p.add_argument(
        "--cleaned", type=Path, help="folder with EAV subjectN.npy files after ICA"
    )
    args = p.parse_args()
    c = Config.read(args.config)
    if c.dataset == "synthetic":
        records = synthetic(c)
    elif not args.source or not args.test:
        p.error("real data require --source and --test subject IDs")
    elif c.dataset == "cinebrain":
        records = cinebrain(args.source, c, args.filter)
    elif c.dataset == "eav":
        records = eav(args.source, c, args.filter, args.mat_key, args.cleaned)
    else:
        p.error("unknown dataset")
    write_pairs(records, args.out, c, args.test or ["sim2"])
    (args.out / "prepare.json").write_text(
        json.dumps(vars(args), default=str, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )


if __name__ == "__main__":
    main()
