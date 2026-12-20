"""Explicit evaluation conventions. The paper does not report these settings."""

import numpy as np
import torch


def spectral(pred, ref, n_fft=1024, hop=256, eps=1e-7):
    def magnitude(audio):
        window = torch.hann_window(n_fft, device=audio.device)
        return torch.stft(
            audio,
            n_fft,
            hop_length=hop,
            window=window,
            return_complex=True,
            pad_mode="constant",
        ).abs()

    a, b = magnitude(pred), magnitude(ref)
    delta = 20 * (a.clamp_min(eps).log10() - b.clamp_min(eps).log10())
    lsd = delta.square().mean(dim=1).sqrt().mean(dim=1)
    sc = (a - b).flatten(1).norm(dim=1) / b.flatten(1).norm(dim=1).clamp_min(eps)
    return lsd, sc


def frechet(a, b):
    """Gaussian Frechet distance using a symmetric PSD sandwich, in float64."""
    if min(len(a), len(b)) < 2:
        raise ValueError("FAD requires at least two embeddings per set")
    x, y = np.asarray(a, dtype=np.float64), np.asarray(b, dtype=np.float64)
    ca, cb = np.cov(x, rowvar=False), np.cov(y, rowvar=False)
    w, u = np.linalg.eigh(ca)
    root = (u * np.sqrt(np.maximum(w, 0))) @ u.T
    trace = np.sqrt(np.maximum(np.linalg.eigvalsh(root @ cb @ root), 0)).sum()
    d = ((x.mean(0) - y.mean(0)) ** 2).sum() + np.trace(ca) + np.trace(cb) - 2 * trace
    return max(float(d), 0.0)


class VGGish:
    def __init__(self, weights):
        from torchaudio.prototype.pipelines import VGGISH

        self.proc = VGGISH.get_input_processor()
        self.model = VGGISH.VGGish()
        self.model.load_state_dict(
            torch.load(weights, weights_only=True, map_location="cpu")
        )
        self.model.eval()

    @torch.inference_mode()
    def __call__(self, batch):
        features = torch.cat([self.proc(audio.cpu()) for audio in batch])
        return self.model(features).numpy()


def dnsmos(audio, rate):
    from torchmetrics.functional.audio.dnsmos import (
        deep_noise_suppression_mean_opinion_score,
    )

    scores = deep_noise_suppression_mean_opinion_score(
        audio.cpu(), rate, personalized=False, device="cpu", num_threads=2
    )
    return scores.reshape(-1, 4)[:, 1:].numpy()
