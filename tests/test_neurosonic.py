from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest
import torch
from scipy.io import savemat, wavfile

from neurosonic.config import Config
from neurosonic.clean import subtract_template, fit, remove
from neurosonic.data import Pairs
from neurosonic.flow import sample, flow_loss
from neurosonic.metrics import spectral, frechet
from neurosonic.model import NeuroSonic
from neurosonic.prepare import eav, cinebrain, synthetic, write_pairs, filter_eeg
from neurosonic.train import load_ema, train
from neurosonic.evaluate import evaluate


@pytest.fixture(scope="module", autouse=True)
def threads():
    old = torch.get_num_threads()
    torch.set_num_threads(2)
    yield
    torch.set_num_threads(old)


def config(name="smoke"):
    return Config.read(
        Path(__file__).resolve().parents[1] / "configs" / (name + ".json")
    )


class Oracle(torch.nn.Module):
    def __init__(self, target):
        super().__init__()
        self.cfg = config()
        self.target = target
        self.times = []

    def forward(self, z, t, e):
        self.times.append(float(t[0]))
        self.last = z
        return self.target


def test_equations_and_x_loss():
    x = torch.randn(2, 16000)
    noise = torch.randn_like(x)
    t = torch.tensor([0.1, 0.8])
    u = t[:, None]
    pred = torch.randn_like(x, requires_grad=True)
    oracle = Oracle(pred)
    loss = flow_loss(oracle, None, x, t=t, noise=noise)
    z = u * x + (1 - u) * noise
    assert torch.equal(z, oracle.last)
    torch.testing.assert_close((x - z) / (1 - u), x - noise)
    expected = ((pred - z) / (1 - u) - (x - z) / (1 - u)).abs().mean()
    torch.testing.assert_close(loss, expected)
    loss.backward()
    torch.testing.assert_close(
        pred.grad, (pred.detach() - x).sign() / ((1 - u) * x.numel())
    )
    oracle.cfg = replace(oracle.cfg, objective="x")
    torch.testing.assert_close(
        flow_loss(oracle, None, x, t=t, noise=noise), (x - pred).abs().mean()
    )
    with pytest.raises(ValueError):
        flow_loss(oracle, None, x, t=torch.ones(2))


@pytest.mark.parametrize("endpoint,nfe", [("heun", 200), ("euler", 199)])
def test_ode_constant_clean_target(endpoint, nfe):
    x = torch.randn(2, 16000)
    net = Oracle(x).eval()
    y = sample(net, torch.ones(2, 1), noise=torch.randn_like(x), endpoint=endpoint)
    torch.testing.assert_close(y, x, atol=1e-6, rtol=1e-6)
    assert (
        len(net.times) == nfe
        and net.times[0] == 0
        and net.times[-1] == pytest.approx(1 if endpoint == "heun" else 0.99)
    )


def test_heun_corrector_uses_trial_state():
    class Linear(Oracle):
        def forward(self, z, t, e):
            return z + (1 - t[:, None]) * z

    net = Linear(None).eval()
    # dz/dt=z. Two half steps, Heun then Euler.
    x = sample(
        net, torch.ones(1, 1), noise=torch.ones(1, 16000), steps=2, endpoint="euler"
    )
    torch.testing.assert_close(x, torch.full_like(x, (1 + 0.5 + 0.125) * 1.5))


def test_attention_and_conditioning():
    torch.manual_seed(123)
    c = replace(config(), eeg_patch=8)
    net = NeuroSonic(c, checkpoint_blocks=True)
    assert [b.attn.dropout for b in net.blocks] == [0, 0.1, 0]
    eeg = torch.randn(2, c.channels, c.eeg_len, requires_grad=True)
    z = torch.randn(2, c.audio_len)
    loss = flow_loss(net, eeg, z)
    loss.backward()
    for param in [
        eeg,
        net.eeg.weight,
        net.audio.weight,
        net.time[0].weight,
        net.blocks[0].attn.q_norm.weight,
        net.blocks[-1].mlp.down.weight,
    ]:
        assert torch.isfinite(param.grad).all() and param.grad.abs().sum() > 0
    net.eval()
    a = sample(net, eeg, noise=z, steps=3)
    b = sample(net, eeg, noise=z, steps=3)
    assert torch.equal(a, b)
    assert not torch.equal(a, sample(net, eeg.flip(0), noise=z, steps=3))


def test_subject_leakage(tmp_path):
    c = config()
    write_pairs(synthetic(c), tmp_path, c, ["sim2"])
    path = tmp_path / "pairs.csv"
    path.write_text(path.read_text().replace("sim2,test", "sim0,test", 1))
    with pytest.raises(ValueError, match="leakage"):
        Pairs(tmp_path, c, "train")


def test_eav_indexing_and_resample(tmp_path):
    folder = tmp_path / "subject5"
    (folder / "Audio").mkdir(parents=True)
    (folder / "EEG").mkdir()
    trials = np.zeros((2, 10000, 30), dtype=np.float32)
    trials[1, :, 0] = np.arange(10000)
    savemat(folder / "EEG" / "subject5_eeg.mat", {"data": trials})
    wavfile.write(
        folder / "Audio" / "002_Trial_02_Speaking_Neutral_Aud.wav",
        8000,
        np.full((160000, 2), 16384, dtype=np.int16),
    )
    clips = list(eav(tmp_path, config("eav"), False, None))
    assert len(clips) == 4 and clips[1][2].shape == (30, 2500)
    assert clips[1][2][0, 0] == 2500 and clips[-1][2][0, -1] == 9999
    assert clips[0][3].shape == (80000,) and abs(clips[0][3].mean() - 0.5) < 1e-4


def test_cine_offsets_and_filters(tmp_path):
    c = config("cinebrain")
    np.save(tmp_path / "eeg.npy", np.tile(np.arange(9000), (64, 1)))
    wavfile.write(tmp_path / "run.wav", 16000, np.arange(160000, dtype=np.float32))
    p = tmp_path / "runs.csv"
    p.write_text(
        "subject,eeg,audio,eeg_start,audio_start,windows\nS1,eeg.npy,run.wav,1,2,2\n"
    )
    clips = list(cinebrain(p, c, False))
    assert len(clips) == 2 and clips[-1][2].shape == (64, 4000)
    assert clips[1][2][0, 0] == 5000 and clips[1][3][0] == 96000
    t = np.arange(20000) / 1000
    filtered = filter_eeg(np.sin(2 * np.pi * np.array([10, 50])[:, None] * t), 1000)
    assert np.std(filtered[1, 2000:-2000]) < 0.1 * np.std(filtered[0, 2000:-2000])


def test_metrics():
    pred = torch.randn(2, 16000)
    lsd, sc = spectral(pred, pred)
    assert lsd.max() == sc.max() == 0
    lsd, sc = spectral(pred * 2, pred)
    torch.testing.assert_close(lsd, torch.full_like(lsd, float(20 * np.log10(2))))
    torch.testing.assert_close(sc, torch.ones_like(sc))
    a = np.random.default_rng(2).standard_normal((60, 6))
    assert frechet(a, a) == pytest.approx(0, abs=1e-9)
    assert frechet(a, a + 1) == pytest.approx(6.0)


def test_artifact_correction():
    pulse = np.array([[1.0, -2.0, 1.0, 0.0], [0.0, 2.0, -3.0, 1.0]])
    np.testing.assert_allclose(subtract_template(np.tile(pulse, 3), [0, 4, 8], 4), 0)
    with pytest.raises(ValueError):
        subtract_template(np.tile(pulse, 3), [0, 2, 8], 4)
    t = np.arange(5000) / 500
    signals = np.stack([np.sin(2 * np.pi * 7 * t), np.sign(np.cos(2 * np.pi * 13 * t))])
    x = np.array([[1.0, 0.5], [-0.2, 1.0]]) @ signals
    for y in [x, np.stack([x, -x])]:
        state = fit(y, 500)
        cleaned = remove(state, [0])
        assert cleaned.shape == y.shape
        expected = np.outer(state["mixing"][:, 0], state["sources"][0])
        actual = np.moveaxis(state["filtered"] - cleaned, -2, 0).reshape(2, -1)
        np.testing.assert_allclose(expected, actual, atol=2e-6)


def test_resume_ema_and_eval(tmp_path):
    c = replace(config(), epochs=2, steps=2, width=16, depth=1, edge_blocks=0)
    data = tmp_path / "data"
    write_pairs(synthetic(c), data, c, ["sim2"])
    a, b = tmp_path / "full", tmp_path / "resume"
    train(c, data, a, micro_batch=2)
    train(c, data, b, micro_batch=2, stop_after=1)
    train(c, data, b, micro_batch=2, resume=True)
    assert (a / "history.jsonl").read_bytes() == (b / "history.jsonl").read_bytes()
    ma, _ = load_ema(a / "last.pt", "cpu")
    mb, _ = load_ema(b / "last.pt", "cpu")
    assert all(torch.equal(x, y) for x, y in zip(ma.parameters(), mb.parameters()))
    summary = evaluate(b / "last.pt", data, b / "eval", batch_size=4, wavs=True)
    assert summary["clips"] == 8 and summary["test_subjects"] == ["sim2"]
    assert wavfile.read(b / "eval" / "wav" / "000000.wav")[1].shape == (16000,)
    manifest = data / "pairs.csv"
    manifest.write_text(manifest.read_text().replace("sim0,train", "sim0,test"))
    with pytest.raises(ValueError, match="seen in checkpoint"):
        evaluate(b / "last.pt", data, b / "invalid")
