# Fast checks for the prepared data, shape conventions, causality, and parameter count.

import json
import sys
from pathlib import Path

import numpy as np
import torch

from model import ModelConfig, TransformerLM, count_trainable_parameters
from train import learning_rate, schedule_summary


ROOT = Path(__file__).resolve().parent.parent
PROCESSED_DIR = ROOT / "data" / "processed"


def check_processed_data():
    meta = json.loads((PROCESSED_DIR / "data_meta.json").read_text())
    assert meta["vocab_size"] == 8192
    assert meta["context_length"] == 256
    for split in ("train", "validation", "test"):
        windows = np.load(PROCESSED_DIR / f"{split}_windows.npy")
        assert windows.ndim == 2
        assert windows.shape[1] == 257
        assert windows.dtype == np.uint16
        assert int(windows.min()) >= 0
        assert int(windows.max()) < 8192
        assert np.array_equal(windows[:-1, -1], windows[1:, 0])
        assert meta["splits"][split]["num_windows"] == len(windows)
        print(split, tuple(windows.shape), windows.dtype, "OK")


def check_model():
    config = ModelConfig()
    torch.manual_seed(123)
    model = TransformerLM(config).eval()
    num_params = count_trainable_parameters(model)
    print("parameter count:", num_params)
    assert num_params == 3_671_296

    tokens = torch.randint(0, config.vocab_size, (2, 32))
    targets = torch.randint(0, config.vocab_size, (2, 32))
    logits, loss, weights = model(tokens, targets=targets, return_attn=True)
    assert logits.shape == (2, 32, 8192)
    assert loss.ndim == 0 and torch.isfinite(loss)
    assert len(weights) == 2
    assert weights[0].shape == (2, 4, 32, 32)
    assert torch.allclose(
        weights[0].sum(dim=-1), torch.ones_like(weights[0].sum(dim=-1)), atol=1e-5
    )
    future_max = torch.triu(weights[0], diagonal=1).detach().abs().max()
    assert float(future_max) == 0.0

    # Changing future tokens must not change any earlier-position logits.
    changed = tokens.clone()
    changed[:, 20:] = torch.randint(0, config.vocab_size, (2, 12))
    logits_a, _ = model(tokens)
    logits_b, _ = model(changed)
    assert torch.equal(logits_a[:, :20], logits_b[:, :20])
    assert (logits_a[:, 20:] - logits_b[:, 20:]).abs().max() > 0

    # RoPE is parameter-free: removing it leaves the parameter count unchanged.
    no_rope_config = ModelConfig(use_rope=False)
    no_rope = TransformerLM(no_rope_config)
    assert count_trainable_parameters(no_rope) == num_params
    print("forward shape, causal mask, future leakage, parameter count OK")

    # Check the endpoint behavior of both schedules for a small horizon.
    for name in ("cosine", "wsd"):
        schedule = {"name": name, "warmup_fraction": 0.05}
        if name == "wsd":
            schedule["decay_fraction"] = 0.20
        values = [
            learning_rate(step, 1000, 1e-3, schedule) for step in range(1000)
        ]
        assert values[0] > 0
        assert max(values) <= 1e-3 + 1e-12
        assert values[-1] == 0.0
        info = schedule_summary(1000, 1e-3, schedule)
        print(name, info["warmup_steps"], info["max_lr"], info["final_lr"])


if __name__ == "__main__":
    check_processed_data()
    check_model()
    print("ALL SANITY CHECKS PASSED")
