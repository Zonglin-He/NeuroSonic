"""Prepare synthetic data, EAV speaking trials or time-aligned CineBrain runs."""

import argparse
import csv
import json
import math
import re
from collections import Counter
from pathlib import Path

import numpy as np
from scipy import signal
from scipy.io import wavfile

from .config import Config
from .data import eav_mat, filter_eeg, geometry, read_manifest


def read_audio(path, rate):
    source_rate, audio = wavfile.read(path)
    if audio.dtype.kind == "i":
        audio = audio.astype(np.float32) / float(2 ** (8 * audio.dtype.itemsize - 1))
    elif audio.dtype == np.uint8:
        audio = (audio.astype(np.float32) - 128) / 128
    else:
        audio = audio.astype(np.float32)
    if audio.ndim == 2:
        audio = audio.mean(1)
    if source_rate != rate:
        divisor = math.gcd(source_rate, rate)
        audio = signal.resample_poly(audio, rate // divisor, source_rate // divisor)
    return audio


def windows(eeg, audio, c, apply_filter, *, count=None):
    """Slice aligned [C,T1] EEG and [T2] audio using their own sample rates."""
    if eeg.ndim != 2 or eeg.shape[0] != c.channels or audio.ndim != 1:
        raise ValueError("expected [channels, time] EEG and mono audio")
    if count is None:
        eeg_seconds = eeg.shape[1] / c.eeg_rate
        audio_seconds = len(audio) / c.audio_rate
        if abs(eeg_seconds - audio_seconds) > 1 / c.eeg_rate:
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


def speaking_trials(audio_dir: Path, trial_count: int):
    """Match EAV speech files to the original trial numbers, without renumbering."""
    seen = set()
    for wav in sorted(audio_dir.iterdir()):
        if wav.suffix.lower() != ".wav" or "speaking" not in wav.name.lower():
            continue
        number = int(wav.name.split("_")[0])
        if number in seen or not 1 <= number <= trial_count:
            raise ValueError(f"duplicate or invalid trial number in {wav}")
        seen.add(number)
        yield number, wav

    if not seen:
        raise ValueError(f"no numbered Speaking WAVs in {audio_dir}")
    if len(seen) != 100:
        print(
            f"Warning: {audio_dir.parent.name} has {len(seen)} speaking trials (expected 100)"
        )


def eav(root, c, apply_filter, key, cleaned=None):
    """Yield four aligned 5-second windows for every EAV speaking trial."""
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
        for number, wav in speaking_trials(folder / "Audio", len(trials)):
            # WAV prefixes are 1-based interaction IDs, including listening trials.
            eeg = trials[number - 1]
            audio = read_audio(wav, c.audio_rate)
            if abs(len(audio) - 20 * c.audio_rate) > c.audio_rate // 20:
                raise ValueError(f"expected aligned 20 s trial: {wav}")
            clips = windows(eeg, audio, c, apply_filter, count=4)
            for index, (eeg_clip, audio_clip) in enumerate(clips):
                yield subject, f"{wav.name}#{index}", eeg_clip, audio_clip


def cinebrain(index, c, apply_filter):
    # EEG and audio offsets are independent and expressed in seconds.
    with index.open(encoding="utf-8-sig", newline="") as f:
        for line, row in enumerate(csv.DictReader(f), 2):
            eeg = np.load(index.parent / row["eeg"], mmap_mode="r", allow_pickle=False)
            audio = read_audio(index.parent / row["audio"], c.audio_rate)
            eeg_start = round(float(row.get("eeg_start") or 0) * c.eeg_rate)
            audio_start = round(float(row.get("audio_start") or 0) * c.audio_rate)
            if min(eeg_start, audio_start) < 0:
                raise ValueError("negative offset")
            count = int(row["windows"]) if row.get("windows") else None
            for i, (eeg_clip, audio_clip) in enumerate(
                windows(
                    eeg[:, eeg_start:],
                    audio[audio_start:],
                    c,
                    apply_filter,
                    count=count,
                )
            ):
                yield row["subject"].strip(), f"row{line}#{i}", eeg_clip, audio_clip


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
    held = {subject_id.strip().casefold() for subject_id in held}
    counts = Counter()
    with (out / "pairs.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["path", "subject", "split", "source"])
        for n, (subject, source, eeg, audio) in enumerate(records):
            subject_id = subject.strip().casefold()
            if (
                not subject_id
                or not np.isfinite(eeg).all()
                or not np.isfinite(audio).all()
            ):
                raise ValueError(f"invalid pair: {subject}, {source}")
            name = f"{n:06d}.npz"
            np.savez(
                out / name, eeg=eeg.astype(np.float32), audio=audio.astype(np.float32)
            )
            writer.writerow(
                [name, subject_id, "test" if subject_id in held else "train", source]
            )
            counts[subject_id] += 1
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
