# Plot one attention head of the trained baseline on a short validation sentence.

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from tokenizers import Tokenizer

from model import ModelConfig, TransformerLM


ROOT = Path(__file__).resolve().parent.parent
TOKENIZER_PATH = ROOT / "data" / "tokenizer.json"
CHECKPOINT_PATH = ROOT / "runs" / "baseline" / "checkpoint.pt"
FIGURES_DIR = ROOT / "figures"
DEFAULT_TEXT = (
    "Aquaculture systems for H. gammarus are under development , "
    "and production rates are still very low ."
)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", default=str(CHECKPOINT_PATH))
    parser.add_argument("--text", default=DEFAULT_TEXT)
    parser.add_argument("--layer", type=int, default=1, help="zero-based layer index")
    parser.add_argument("--head", type=int, default=1, help="zero-based head index")
    parser.add_argument("--output", default=str(FIGURES_DIR / "part2_attention_map.png"))
    parser.add_argument("--device", default=None)
    args = parser.parse_args()

    device = torch.device(
        args.device
        if args.device is not None
        else ("mps" if torch.backends.mps.is_available() else "cpu")
    )

    checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    config = checkpoint["config"]
    model = TransformerLM(ModelConfig(**config["model"])).to(device)
    model.load_state_dict(checkpoint["model"])
    model.eval()

    tokenizer = Tokenizer.from_file(str(TOKENIZER_PATH))
    encoding = tokenizer.encode(args.text, add_special_tokens=False)
    if len(encoding.ids) > config["model"]["context_length"]:
        raise ValueError("The chosen text is longer than the context length")
    if not (0 <= args.layer < config["model"]["n_layers"]):
        raise ValueError("layer index is out of range")
    if not (0 <= args.head < config["model"]["n_heads"]):
        raise ValueError("head index is out of range")

    input_ids = torch.tensor(encoding.ids, dtype=torch.long, device=device).unsqueeze(0)
    with torch.no_grad():
        _, _, all_weights = model(input_ids, return_attn=True)
    weights = all_weights[args.layer][0, args.head].detach().cpu().numpy()
    num_tokens = len(encoding.ids)

    future_weight = float(np.max(np.triu(weights, k=1)))
    row_sums = weights.sum(axis=-1)
    diag_mean = float(np.mean(np.diag(weights)))
    previous_mean = float(
        np.mean([weights[i, i - 1] for i in range(1, num_tokens)])
    )
    mean_by_key = weights.mean(axis=0)
    top_keys = np.argsort(mean_by_key)[::-1][:5]
    summary = {
        "checkpoint": str(Path(args.checkpoint).resolve()),
        "text": args.text,
        "tokens": encoding.tokens,
        "layer_one_based": args.layer + 1,
        "head_one_based": args.head + 1,
        "num_tokens": num_tokens,
        "future_weight_max": future_weight,
        "row_sum_min": float(row_sums.min()),
        "row_sum_max": float(row_sums.max()),
        "mean_self_attention": diag_mean,
        "mean_previous_token_attention": previous_mean,
        "top_attended_keys": [
            {"position": int(index), "token": encoding.tokens[int(index)],
             "mean_weight": float(mean_by_key[int(index)])}
            for index in top_keys
        ],
    }

    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    plt.rcParams["font.size"] = 9
    labels = [
        token.replace("Ġ", "·").replace("Ċ", "\\n") for token in encoding.tokens
    ]
    fig, ax = plt.subplots(figsize=(9.5, 8))
    image = ax.imshow(weights, cmap="viridis", aspect="auto", vmin=0.0)
    ax.set_xticks(range(num_tokens))
    ax.set_yticks(range(num_tokens))
    ax.set_xticklabels(labels, rotation=90, fontsize=7)
    ax.set_yticklabels(labels, fontsize=7)
    ax.set_xlabel("Key token")
    ax.set_ylabel("Query token")
    ax.set_title(
        f"Baseline attention: layer {args.layer + 1}, head {args.head + 1}\n"
        "Post-softmax weights; · marks a leading space"
    )
    colorbar = fig.colorbar(image, ax=ax)
    colorbar.set_label("Attention weight")
    fig.tight_layout()
    fig.savefig(args.output, dpi=220)
    plt.close(fig)

    output_path = Path(args.output)
    summary_path = output_path.with_suffix(".json")
    summary_path.write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2))
    print("Saved:", output_path)


if __name__ == "__main__":
    main()
