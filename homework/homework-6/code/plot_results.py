# Create the required loss curves from the training logs.

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


ROOT = Path(__file__).resolve().parent.parent
RUNS_DIR = ROOT / "runs"
FIGURES_DIR = ROOT / "figures"


def load_history(run_name):
    path = RUNS_DIR / run_name / "history.json"
    if not path.exists():
        raise FileNotFoundError(f"Run history not found: {path}")
    return json.loads(path.read_text())


def smooth(values, alpha=0.05):
    # Exponentially smoothed series for readable training-loss curves.
    result = []
    current = 0.0
    for index, value in enumerate(values):
        current = value if index == 0 else alpha * value + (1.0 - alpha) * current
        result.append(current)
    return np.asarray(result)


def arrays(history):
    train = history["train"]
    val = history["validation"]
    return {
        "train_tokens": np.asarray([row["tokens_seen"] for row in train]),
        "train_ce": np.asarray([row["train_ce"] for row in train]),
        "train_lr": np.asarray([row["lr"] for row in train]),
        "val_tokens": np.asarray([row["tokens_seen"] for row in val]),
        "val_ce": np.asarray([row["val_ce"] for row in val]),
    }


def plot_baseline():
    history = load_history("baseline")
    data = arrays(history)
    fig, ax = plt.subplots(figsize=(8, 4.8))
    ax.plot(
        data["train_tokens"],
        data["train_ce"],
        color="tab:blue",
        alpha=0.18,
        linewidth=0.7,
        label="training per update",
    )
    ax.plot(
        data["train_tokens"],
        smooth(data["train_ce"]),
        color="tab:blue",
        linewidth=1.8,
        label="training EMA",
    )
    ax.plot(
        data["val_tokens"],
        data["val_ce"],
        color="tab:orange",
        marker="o",
        markersize=3,
        linewidth=1.8,
        label="validation",
    )
    ax.set_xlabel("Cumulative training tokens")
    ax.set_ylabel("Cross-entropy loss")
    ax.set_title("Baseline: training and validation loss")
    ax.grid(alpha=0.25)
    ax.legend()
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "part2_baseline_loss.png", dpi=200)
    plt.close(fig)


def plot_schedules():
    cosine = arrays(load_history("baseline"))
    wsd = arrays(load_history("wsd"))
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
    for data, label, color in (
        (cosine, "warmup + cosine", "tab:blue"),
        (wsd, "WSD", "tab:green"),
    ):
        axes[0].plot(
            data["train_tokens"],
            smooth(data["train_ce"]),
            label=label,
            color=color,
        )
        axes[1].plot(
            data["val_tokens"],
            data["val_ce"],
            label=label,
            color=color,
            marker="o",
            markersize=3,
        )
    axes[0].set_title("Training loss")
    axes[1].set_title("Validation loss")
    for ax in axes:
        ax.set_xlabel("Cumulative training tokens")
        ax.set_ylabel("Cross-entropy loss")
        ax.grid(alpha=0.25)
        ax.legend()
    fig.suptitle("Learning-rate schedules: warmup + cosine versus WSD")
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "part3_schedule_comparison.png", dpi=200)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(8, 4.8))
    for data, label, color in (
        (cosine, "warmup + cosine", "tab:blue"),
        (wsd, "WSD", "tab:green"),
    ):
        ax.plot(data["train_tokens"], data["train_lr"], label=label, color=color)
    ax.set_xlabel("Cumulative training tokens")
    ax.set_ylabel("Learning rate")
    ax.set_title("Learning-rate schedules")
    ax.grid(alpha=0.25)
    ax.legend()
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "part3_lr_schedules.png", dpi=200)
    plt.close(fig)


def collect_history_records():
    records = []
    for path in sorted(RUNS_DIR.glob("*/history.json")):
        history = json.loads(path.read_text())
        # Ignore short debugging runs that did not complete one epoch.
        if history["completed_updates"] != history["updates_per_epoch"]:
            continue
        if history["config"]["model"]["use_rope"] is not True:
            continue
        if history["config"]["schedule"]["name"] != "cosine":
            continue
        records.append(history)
    return records


def plot_optimizers():
    records = collect_history_records()
    groups = {"adamw": {}, "sgd": {}}
    for history in records:
        optimizer = history["config"]["optimizer"]
        name = optimizer["name"]
        if name in groups:
            groups[name][optimizer["lr"]] = history

    for name in groups:
        if len(groups[name]) < 3:
            raise RuntimeError(
                f"Need at least three completed peak learning rates for {name}; "
                f"found {len(groups[name])}"
            )

    fig, axes = plt.subplots(2, 2, figsize=(13, 8.5))
    for row, name in enumerate(("adamw", "sgd")):
        entries = sorted(groups[name].items())
        colors = plt.cm.viridis(np.linspace(0.05, 0.9, len(entries)))
        for color, (lr, history) in zip(colors, entries):
            data = arrays(history)
            axes[row, 0].plot(
                data["train_tokens"],
                smooth(data["train_ce"]),
                color=color,
                label=f"peak lr={lr:g}",
            )
            axes[row, 1].plot(
                data["val_tokens"],
                data["val_ce"],
                color=color,
                marker="o",
                markersize=2.5,
                label=f"peak lr={lr:g}",
            )
        title = "AdamW" if name == "adamw" else "SGD with momentum 0.9"
        axes[row, 0].set_title(f"{title}: training loss")
        axes[row, 1].set_title(f"{title}: validation loss")
        for col in range(2):
            axes[row, col].set_xlabel("Cumulative training tokens")
            axes[row, col].set_ylabel("Cross-entropy loss")
            axes[row, col].grid(alpha=0.25)
            axes[row, col].legend()
    fig.suptitle("Optimizer comparison over peak learning rates")
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "part4_optimizer_comparison.png", dpi=200)
    plt.close(fig)


def plot_rope():
    baseline = arrays(load_history("baseline"))
    no_rope = arrays(load_history("no_rope"))
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
    for data, label, color in (
        (baseline, "with RoPE", "tab:blue"),
        (no_rope, "without RoPE", "tab:red"),
    ):
        axes[0].plot(
            data["train_tokens"], smooth(data["train_ce"]), label=label, color=color
        )
        axes[1].plot(
            data["val_tokens"],
            data["val_ce"],
            label=label,
            color=color,
            marker="o",
            markersize=3,
        )
    axes[0].set_title("Training loss")
    axes[1].set_title("Validation loss")
    for ax in axes:
        ax.set_xlabel("Cumulative training tokens")
        ax.set_ylabel("Cross-entropy loss")
        ax.grid(alpha=0.25)
        ax.legend()
    fig.suptitle("RoPE ablation")
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "part5_rope_comparison.png", dpi=200)
    plt.close(fig)


def main():
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    plot_baseline()
    plot_schedules()
    plot_optimizers()
    plot_rope()
    print("Saved figures to:", FIGURES_DIR)


if __name__ == "__main__":
    main()
