# Train one language-model run and write its configuration and training logs.

import argparse
import json
import math
import random
import time
from pathlib import Path

import numpy as np
import torch

from model import ModelConfig, TransformerLM, count_trainable_parameters


ROOT = Path(__file__).resolve().parent.parent
PROCESSED_DIR = ROOT / "data" / "processed"
RUNS_DIR = ROOT / "runs"
CONTEXT_LENGTH = 256


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.backends.mps.is_available():
        torch.mps.manual_seed(seed)


def choose_device(name=None):
    if name is not None:
        return torch.device(name)
    return torch.device("mps" if torch.backends.mps.is_available() else "cpu")


def learning_rate(step, total_steps, peak_lr, schedule):
    # step is zero based: step=0 is the first optimizer update.
    warmup_fraction = schedule["warmup_fraction"]
    warmup_steps = max(1, int(round(total_steps * warmup_fraction)))
    if step < warmup_steps:
        return peak_lr * (step + 1) / warmup_steps

    name = schedule["name"]
    if name == "cosine":
        progress = (step - warmup_steps + 1) / (total_steps - warmup_steps)
        return peak_lr * 0.5 * (1.0 + math.cos(math.pi * progress))

    if name == "wsd":
        decay_steps = max(
            1, int(round(total_steps * schedule.get("decay_fraction", 0.20)))
        )
        stable_steps = total_steps - warmup_steps - decay_steps
        if step < warmup_steps + stable_steps:
            return peak_lr
        progress = (step - warmup_steps - stable_steps + 1) / decay_steps
        return peak_lr * 0.5 * (1.0 + math.cos(math.pi * progress))

    raise ValueError(f"Unknown learning-rate schedule: {name}")


def schedule_summary(total_steps, peak_lr, schedule):
    warmup_steps = max(
        1, int(round(total_steps * schedule["warmup_fraction"]))
    )
    values = [
        learning_rate(step, total_steps, peak_lr, schedule)
        for step in range(total_steps)
    ]
    info = {
        "name": schedule["name"],
        "warmup_steps": warmup_steps,
        "peak_lr": peak_lr,
        "first_lr": values[0],
        "max_lr": max(values),
        "final_lr": values[-1],
    }
    if schedule["name"] == "wsd":
        info["decay_steps"] = max(
            1, int(round(total_steps * schedule.get("decay_fraction", 0.20)))
        )
        info["stable_steps"] = (
            total_steps - warmup_steps - info["decay_steps"]
        )
    return info


def set_optimizer_lr(optimizer, lr):
    for group in optimizer.param_groups:
        group["lr"] = lr


def make_optimizer(config, model):
    optimizer_cfg = config["optimizer"]
    name = optimizer_cfg["name"]
    if name == "adamw":
        return torch.optim.AdamW(
            model.parameters(),
            lr=optimizer_cfg["lr"],
            betas=tuple(optimizer_cfg["betas"]),
            eps=optimizer_cfg["eps"],
            weight_decay=optimizer_cfg["weight_decay"],
        )
    if name == "sgd":
        # PyTorch's SGD weight_decay is coupled L2; apply decoupled decay below.
        optimizer = torch.optim.SGD(
            model.parameters(),
            lr=optimizer_cfg["lr"],
            momentum=optimizer_cfg["momentum"],
            weight_decay=0.0,
        )
        for group in optimizer.param_groups:
            group["decoupled_weight_decay"] = optimizer_cfg["weight_decay"]
        return optimizer
    raise ValueError(f"Unknown optimizer: {name}")


def apply_decoupled_weight_decay(optimizer):
    # Used by SGD; AdamW already does this inside its step.
    with torch.no_grad():
        for group in optimizer.param_groups:
            weight_decay = group.get("decoupled_weight_decay", 0.0)
            if weight_decay == 0.0:
                continue
            for param in group["params"]:
                param.mul_(1.0 - group["lr"] * weight_decay)


def batch_from_windows(windows, indices, device):
    block = torch.from_numpy(windows[indices].astype(np.int64))
    return block[:, :-1].to(device), block[:, 1:].to(device)


@torch.no_grad()
def evaluate(model, windows, device, batch_size):
    # Average the negative log-likelihood over all target tokens.
    model.eval()
    total_loss = 0.0
    total_tokens = 0
    for start in range(0, len(windows), batch_size):
        indices = np.arange(start, min(start + batch_size, len(windows)))
        inputs, targets = batch_from_windows(windows, indices, device)
        _, loss = model(inputs, targets)
        total_loss += float(loss.item()) * targets.numel()
        total_tokens += targets.numel()
    model.train()
    return total_loss / total_tokens


def save_history(path, payload):
    path.write_text(json.dumps(payload, indent=2) + "\n")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--config", default=str(ROOT / "configs" / "baseline.json")
    )
    parser.add_argument("--device", default=None)
    parser.add_argument("--run-dir", default=None)
    parser.add_argument(
        "--max-updates",
        type=int,
        default=None,
        help="Optional short debug run; it uses this smaller schedule horizon.",
    )
    args = parser.parse_args()

    config = json.loads(Path(args.config).read_text())
    if config["training"].get("epochs", 1) != 1:
        raise ValueError("This assignment trains for exactly one epoch")
    run_dir = (
        Path(args.run_dir)
        if args.run_dir is not None
        else RUNS_DIR / config["name"]
    )
    run_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / "config.json").write_text(json.dumps(config, indent=2) + "\n")

    seed = config["seed"]
    set_seed(seed)
    device = choose_device(args.device)
    print("device:", device, "seed:", seed)

    model_config = ModelConfig(**config["model"])
    model = TransformerLM(model_config).to(device)
    num_params = count_trainable_parameters(model)
    print("trainable parameters:", f"{num_params:,}")

    train_windows = np.load(PROCESSED_DIR / "train_windows.npy")
    val_windows = np.load(PROCESSED_DIR / "validation_windows.npy")
    training_cfg = config["training"]
    global_batch = training_cfg["global_batch_size"]
    micro_batch = training_cfg["micro_batch_size"]
    if global_batch % micro_batch != 0:
        raise ValueError("micro_batch_size must divide global_batch_size")
    accumulation_steps = global_batch // micro_batch
    updates_per_epoch = len(train_windows) // global_batch
    total_steps = min(updates_per_epoch, args.max_updates or updates_per_epoch)

    optimizer = make_optimizer(config, model)
    schedule = config["schedule"]
    lr_summary = schedule_summary(total_steps, config["optimizer"]["lr"], schedule)
    print("schedule:", lr_summary)

    rng = np.random.default_rng(seed)
    order = rng.permutation(len(train_windows))
    done_updates = 0
    tokens_seen = 0
    train_points = []
    val_points = []
    start_time = time.perf_counter()
    eval_every = training_cfg["eval_every"]
    grad_clip = training_cfg.get("grad_clip")

    initial_val = evaluate(model, val_windows, device, training_cfg["eval_batch_size"])
    val_points.append({"update": 0, "tokens_seen": 0, "val_ce": initial_val})
    print(f"step 0 | val_ce {initial_val:.4f}")

    for step in range(total_steps):
        lr = learning_rate(step, total_steps, config["optimizer"]["lr"], schedule)
        set_optimizer_lr(optimizer, lr)
        optimizer.zero_grad(set_to_none=True)

        loss_total = torch.zeros((), device=device)
        token_total = 0
        first = step * global_batch
        for micro in range(accumulation_steps):
            begin = first + micro * micro_batch
            indices = order[begin : begin + micro_batch]
            inputs, targets = batch_from_windows(train_windows, indices, device)
            _, loss = model(inputs, targets)
            # Every micro-batch has the same number of target tokens.
            (loss / accumulation_steps).backward()
            loss_total += loss.detach().float() * targets.numel()
            token_total += targets.numel()

        if grad_clip is not None:
            grad_norm_t = torch.nn.utils.clip_grad_norm_(
                model.parameters(), grad_clip
            )
            grad_norm = float(grad_norm_t)
        else:
            grad_norm = float(
                torch.sqrt(
                    sum(
                        p.grad.detach().float().pow(2).sum()
                        for p in model.parameters()
                        if p.grad is not None
                    )
                )
            )

        if config["optimizer"]["name"] == "sgd":
            apply_decoupled_weight_decay(optimizer)
        optimizer.step()

        done_updates = step + 1
        tokens_seen += global_batch * CONTEXT_LENGTH
        train_loss = float((loss_total / token_total).item())
        elapsed = time.perf_counter() - start_time
        train_points.append(
            {
                "update": done_updates,
                "tokens_seen": tokens_seen,
                "lr": lr,
                "train_ce": train_loss,
                "grad_norm": grad_norm,
                "elapsed_sec": elapsed,
            }
        )

        if done_updates % training_cfg["log_every"] == 0 or done_updates == total_steps:
            print(
                f"step {done_updates}/{total_steps} | tokens {tokens_seen:,} "
                f"| lr {lr:.6g} | train_ce {train_loss:.4f} | elapsed {elapsed:.1f}s"
            )

        if done_updates % eval_every == 0 or done_updates == total_steps:
            val_ce = evaluate(
                model, val_windows, device, training_cfg["eval_batch_size"]
            )
            val_points.append(
                {
                    "update": done_updates,
                    "tokens_seen": tokens_seen,
                    "val_ce": val_ce,
                }
            )
            print(f"step {done_updates} | val_ce {val_ce:.4f}")

        if done_updates % eval_every == 0:
            payload = {
                "config": config,
                "num_trainable_parameters": num_params,
                "device": str(device),
                "updates_per_epoch": updates_per_epoch,
                "completed_updates": done_updates,
                "tokens_seen": tokens_seen,
                "schedule": lr_summary,
                "train": train_points,
                "validation": val_points,
            }
            save_history(run_dir / "history.json", payload)

    elapsed = time.perf_counter() - start_time
    payload = {
        "config": config,
        "num_trainable_parameters": num_params,
        "device": str(device),
        "updates_per_epoch": updates_per_epoch,
        "completed_updates": done_updates,
        "tokens_seen": tokens_seen,
        "elapsed_sec": elapsed,
        "schedule": lr_summary,
        "train": train_points,
        "validation": val_points,
    }
    save_history(run_dir / "history.json", payload)

    checkpoint = {
        "model": {key: value.detach().cpu() for key, value in model.state_dict().items()},
        "config": config,
        "num_trainable_parameters": num_params,
        "completed_updates": done_updates,
        "tokens_seen": tokens_seen,
        "val_ce": val_points[-1]["val_ce"],
    }
    torch.save(checkpoint, run_dir / "checkpoint.pt")
    print("saved:", run_dir)


if __name__ == "__main__":
    main()
