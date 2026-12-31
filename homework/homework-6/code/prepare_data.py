# Load WikiText-2, fit or load the tokenizer, and build training windows.

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from datasets import load_dataset
from tokenizers import Tokenizer, decoders, models, pre_tokenizers, trainers


ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data" / "wikitext-2-raw-v1"
CACHE_DIR = ROOT / "data" / ".cache"
PROCESSED_DIR = ROOT / "data" / "processed"
TOKENIZER_PATH = ROOT / "data" / "tokenizer.json"
CONTEXT_LENGTH = 256
VOCAB_SIZE = 8192
SPECIAL_TOKENS = ["<|endoftext|>"]


def load_splits():
    # Return a DatasetDict with train, validation, and test splits.
    files = {
        split: str(DATA_DIR / f"{split}-00000-of-00001.parquet")
        for split in ("train", "validation", "test")
    }
    return load_dataset("parquet", data_files=files, cache_dir=str(CACHE_DIR))


def train_tokenizer(dataset):
    # Fit a byte-level BPE tokenizer on the training split only.
    tokenizer = Tokenizer(models.BPE())
    tokenizer.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    tokenizer.decoder = decoders.ByteLevel()

    trainer = trainers.BpeTrainer(
        vocab_size=VOCAB_SIZE,
        special_tokens=SPECIAL_TOKENS,
        initial_alphabet=pre_tokenizers.ByteLevel.alphabet(),
        show_progress=False,
    )
    tokenizer.train_from_iterator(dataset["train"]["text"], trainer=trainer)
    tokenizer.save(str(TOKENIZER_PATH))
    return tokenizer


def get_tokenizer(dataset, retrain=False):
    # Reuse the single tokenizer for every split and every experiment.
    if TOKENIZER_PATH.exists() and not retrain:
        return Tokenizer.from_file(str(TOKENIZER_PATH))
    return train_tokenizer(dataset)


def file_sha256(path):
    # Record which tokenizer produced the processed data.
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def encode_split(dataset, split, tokenizer):
    # "".join preserves the newlines contained in the raw rows.
    text = "".join(dataset[split]["text"])
    ids = tokenizer.encode(text, add_special_tokens=False).ids
    if not ids:
        raise ValueError(f"No tokens were produced for split {split!r}")
    if max(ids) >= VOCAB_SIZE:
        raise ValueError("Token id outside the configured vocabulary")
    return np.asarray(ids, dtype=np.uint16)


def build_windows(ids, context_length=CONTEXT_LENGTH):
    # Each row contains T inputs and T next-token targets in one array.
    # The target is obtained by shifting the window one position to the right.
    num_windows = (len(ids) - 1) // context_length
    if num_windows == 0:
        raise ValueError("Not enough tokens to build one training window")
    starts = np.arange(num_windows, dtype=np.int64) * context_length
    windows = np.stack(
        [ids[start : start + context_length + 1] for start in starts]
    )
    return windows.astype(np.uint16, copy=False)


def prepare_processed_data(dataset, tokenizer):
    # Save uint16 arrays of shape [num_windows, T + 1].
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    metadata = {
        "dataset": "Salesforce/wikitext",
        "config": "wikitext-2-raw-v1",
        "vocab_size": tokenizer.get_vocab_size(),
        "context_length": CONTEXT_LENGTH,
        "eos_token": SPECIAL_TOKENS[0],
        "eos_id": tokenizer.token_to_id(SPECIAL_TOKENS[0]),
        "dtype": "uint16",
        "tokenizer_sha256": file_sha256(TOKENIZER_PATH),
        "splits": {},
    }
    if metadata["vocab_size"] != VOCAB_SIZE:
        raise ValueError(f"Expected vocabulary size {VOCAB_SIZE}")

    for split in ("train", "validation", "test"):
        ids = encode_split(dataset, split, tokenizer)
        windows = build_windows(ids)
        np.save(PROCESSED_DIR / f"{split}_windows.npy", windows)

        num_windows = len(windows)
        metadata["splits"][split] = {
            "num_source_tokens": int(len(ids)),
            "num_windows": int(num_windows),
            "num_input_positions": int(num_windows * CONTEXT_LENGTH),
            "num_used_source_tokens": int(num_windows * CONTEXT_LENGTH + 1),
            "num_unused_tail_tokens": int(
                len(ids) - (num_windows * CONTEXT_LENGTH + 1)
            ),
        }
        print(
            f"{split}: {len(ids):,} tokens -> {num_windows:,} windows "
            f"of shape ({CONTEXT_LENGTH + 1},)"
        )

    (PROCESSED_DIR / "data_meta.json").write_text(
        json.dumps(metadata, indent=2) + "\n"
    )
    print("Saved processed data to:", PROCESSED_DIR)
    return metadata


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--retrain-tokenizer",
        action="store_true",
        help="Refit the byte-level BPE tokenizer on the training split.",
    )
    args = parser.parse_args()

    dataset = load_splits()
    print(dataset)

    tokenizer = get_tokenizer(dataset, retrain=args.retrain_tokenizer)
    print("vocabulary size:", tokenizer.get_vocab_size())
    print("EOS id:", tokenizer.token_to_id(SPECIAL_TOKENS[0]))

    prepare_processed_data(dataset, tokenizer)


if __name__ == "__main__":
    main()
