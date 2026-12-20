"""Optional event-template correction and reviewed ICA for one recording."""

import argparse
import warnings
from pathlib import Path
import numpy as np
from .prepare import filter_eeg, eav_mat


def subtract_template(eeg, starts, length):
    """Subtract the mean artifact at known non-overlapping, sample-aligned events."""
    starts = np.asarray(starts)
    if (
        starts.ndim != 1
        or starts.dtype.kind not in "iu"
        or len(starts) < 2
        or length < 1
    ):
        raise ValueError(
            "need >=2 integer event onsets and a positive length in samples"
        )
    starts = np.sort(starts.astype(np.int64))
    if (
        starts[0] < 0
        or starts[-1] + length > eeg.shape[-1]
        or np.any(np.diff(starts) < length)
    ):
        raise ValueError("events must be in range and non-overlapping")
    y = np.array(eeg, dtype=np.float32, copy=True)
    template = np.zeros((len(y), length), dtype=np.float64)
    for i in starts:
        template += y[:, i : i + length]
    template /= len(starts)
    for i in starts:
        y[:, i : i + length] -= template
    return y


def fit(x, rate, components=None):
    """Input [C,T] or [trials,C,T]. Fit one decomposition per recording/subject."""
    from sklearn.decomposition import FastICA
    from sklearn.exceptions import ConvergenceWarning

    if x.ndim not in (2, 3) or not np.isfinite(x).all():
        raise ValueError("expected finite [C,T] or [trials,C,T]")
    # Filter each trial independently. Decimate only the ICA fitting matrix.
    y = filter_eeg(x, rate)
    channels = y.shape[-2]
    matrix = np.moveaxis(y, -2, -1).reshape(-1, channels)
    fit_x = matrix[:: max(1, rate // 125)].astype(np.float64)
    rank = np.linalg.matrix_rank(fit_x - fit_x.mean(0))
    k = components or rank
    if not 1 <= k <= rank:
        raise ValueError(f"ICA components must be in 1..{rank}")
    model = FastICA(
        n_components=k,
        whiten="unit-variance",
        random_state=42,
        max_iter=1000,
        whiten_solver="eigh",
    )
    with warnings.catch_warnings():
        warnings.simplefilter("error", ConvergenceWarning)
        model.fit(fit_x)
    sources = (matrix - model.mean_.astype(np.float32)) @ model.components_.astype(
        np.float32
    ).T
    return dict(
        filtered=y,
        sources=sources.T,
        mixing=model.mixing_.astype(np.float32),
        rate=rate,
    )


def remove(decomp, exclude):
    y = decomp["filtered"]
    sources = decomp["sources"]
    if (
        not exclude
        or len(set(exclude)) != len(exclude)
        or min(exclude) < 0
        or max(exclude) >= len(sources)
    ):
        raise ValueError("supply unique, reviewed zero-based component indices")
    nuisance = decomp["mixing"][:, exclude] @ sources[exclude]
    # Subtract only selected sources, preserving any residual outside the ICA subspace.
    return y - np.moveaxis(
        nuisance.T.reshape(*y.shape[:-2], y.shape[-1], y.shape[-2]), -1, -2
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    commands = p.add_subparsers(dest="action", required=True)
    fit_cmd = commands.add_parser("fit")
    fit_cmd.add_argument("input", type=Path)
    fit_cmd.add_argument("output", type=Path)
    fit_cmd.add_argument("--rate", type=int, required=True)
    fit_cmd.add_argument("--mat-key")
    fit_cmd.add_argument("--components", type=int)
    fit_cmd.add_argument(
        "--events", nargs=2, action="append", metavar=("STARTS_NPY", "LENGTH")
    )
    apply = commands.add_parser("apply")
    apply.add_argument("input", type=Path)
    apply.add_argument("output", type=Path)
    apply.add_argument("--exclude", type=int, nargs="+", required=True)
    args = p.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    if args.action == "fit":
        if args.output.suffix != ".npz":
            p.error("decomposition must end in .npz")
        x = (
            eav_mat(args.input, args.mat_key)
            if args.input.suffix.lower() == ".mat"
            else np.load(args.input, allow_pickle=False)
        )
        for path, length in args.events or []:
            if x.ndim != 2:
                p.error("event correction expects a continuous [C,T] recording")
            x = subtract_template(x, np.load(path, allow_pickle=False), int(length))
        decomp = fit(x, args.rate, args.components)
        np.savez(args.output, **decomp)
        print("sources [components,samples]", decomp["sources"].shape)
    else:
        if args.output.suffix != ".npy":
            p.error("cleaned recording must end in .npy")
        with np.load(args.input, allow_pickle=False) as decomp:
            np.save(args.output, remove(decomp, args.exclude))


if __name__ == "__main__":
    main()
