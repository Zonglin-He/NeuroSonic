"""CPU-friendly architecture check, no checkpoint or training data required."""

import json
import argparse
import gc
import time
from pathlib import Path
import torch
from neurosonic.config import Config
from neurosonic.model import NeuroSonic
from neurosonic.flow import flow_loss


def check(path, backward):
    torch.manual_seed(42)
    c = Config.read(path)
    net = NeuroSonic(c, checkpoint_blocks=backward).eval()
    eeg = torch.randn(1, c.channels, c.eeg_len)
    z = torch.randn(1, c.audio_len)
    t = torch.tensor([0.5])
    start = time.perf_counter()
    with torch.inference_mode():
        y = net(z, t, eeg)
    assert y.shape == z.shape and torch.isfinite(y).all()
    duration = time.perf_counter() - start
    result = {}
    if backward:
        net.train()
        loss = flow_loss(net, eeg, z, t=t)
        loss.backward()
        assert all(
            p.grad is not None and torch.isfinite(p.grad).all()
            for p in net.parameters()
        )
        assert net.eeg.weight.grad.norm() > 0
        result = dict(
            backward_finite=True,
            loss=loss.item(),
            eeg_grad_norm=net.eeg.weight.grad.norm().item(),
        )
    print(
        json.dumps(
            dict(
                config=str(path),
                torch=str(torch.__version__),
                device=str(y.device),
                parameters=sum(p.numel() for p in net.parameters()),
                eeg=list(eeg.shape),
                audio=list(y.shape),
                tokens=net.ne + net.na,
                finite=True,
                forward_seconds=duration,
                **result,
            )
        ),
        flush=True,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--backward", action="store_true")
    args = parser.parse_args()
    for name in ("eav", "cinebrain"):
        check(Path("configs") / (name + ".json"), args.backward)
        gc.collect()
