# Homework 6: Train a Tiny Language Model

PyTorch implementation of the assignment. Each run has a complete configuration
and seed in `configs/`; a copy is saved in `runs/<name>/config.json`.

## Environment

Tested with Python 3.14.7 on macOS arm64 using PyTorch MPS. Install the pinned
versions in `requirements.txt`:

```bash
python -m pip install -r requirements.txt
```

The pinned versions are: `torch 2.15.0`, `numpy 2.5.5`, `matplotlib 3.11.2`,
`tokenizers 0.23.3`, `datasets 5.2.0`, and `tqdm 4.70.2`.

Use `tokenizers==0.23.3`. Version 1.0.0 in this environment lacks the BPE
trainer and ByteLevel components needed by the assignment.

On this machine:

```bash
source /Users/adven/Documents/python-envs/pytorch/bin/activate
cd /Users/adven/Desktop/Mathematical-Introduction-to-ML/homework/homework-6
```

## Code

```text
code/
  download_data.sh      download WikiText-2 raw files
  prepare_data.py       fit/load the tokenizer and build token windows
  model.py              RMSNorm, RoPE, causal attention, FFN, TransformerLM
  train.py              training, validation, logging, checkpointing
  sanity_check.py       data, causality, schedule and parameter checks
  plot_results.py       loss-curve figures
  attention_map.py      attention map for one head
  run_all.sh            run all eight configurations
configs/                one JSON config per run
data/processed/         token windows and metadata
runs/<name>/            config.json, history.json, checkpoint.pt
figures/                generated figures
```

## Data

The official `wikitext-2-raw-v1` parquet splits belong in
`data/wikitext-2-raw-v1/`. Download them with:

```bash
bash code/download_data.sh
HF_ENDPOINT=https://hf-mirror.com bash code/download_data.sh
```

Then prepare the tokenizer and model inputs:

```bash
python code/prepare_data.py
```

This fits one byte-level BPE tokenizer with `vocab_size=8192` on the training
split only, saves `data/tokenizer.json`, and encodes all splits with that same
tokenizer. The token stream is cut into windows of 257 tokens. For a window
`w`, the input is `x = w[:-1]` and the target is `y = w[1:]`, both of length
256. Counts are recorded in `data/processed/data_meta.json`. Use
`--retrain-tokenizer` to refit the tokenizer.

## Model and training

- 2 layers, `d_model=256`, 4 heads, `d_ff=1024`, context length 256.
- Bias-free linear layers, Pre-Norm RMSNorm, final RMSNorm, GELU FFN, RoPE on Q and K.
- Tied input/output embeddings, initialized `N(0, 0.02)`; RMSNorm scales initialized to one.
- AdamW, betas 0.9 and 0.95, epsilon `1e-8`, peak learning rate `1e-3`.
- 5% linear warmup, then cosine decay to zero at the final update.
- Decoupled weight decay 0.1 on all trainable parameters.
- Global batch of 4 sequences, using four one-sequence micro-batches.
- Gradient-norm clipping 1.0. Seed 42. One epoch gives 2,631 updates and
  2,694,144 input tokens.

The trainable parameter count is 3,671,296. Run `python code/sanity_check.py`
to check the data, shapes, causal mask and both schedule endpoints.

## Runs

All runs use seed 42. Full settings are in the corresponding config file.

| Config | Optimizer | Peak LR | Schedule | RoPE |
|---|---|---:|---|---|
| `baseline.json` | AdamW | `1e-3` | warmup + cosine | yes |
| `adamw_lr_3e-4.json` | AdamW | `3e-4` | warmup + cosine | yes |
| `adamw_lr_3e-3.json` | AdamW | `3e-3` | warmup + cosine | yes |
| `sgd_lr_0.03.json` | SGD, momentum 0.9 | `0.03` | warmup + cosine | yes |
| `sgd_lr_0.1.json` | SGD, momentum 0.9 | `0.1` | warmup + cosine | yes |
| `sgd_lr_0.3.json` | SGD, momentum 0.9 | `0.3` | warmup + cosine | yes |
| `wsd.json` | AdamW | `1e-3` | WSD | yes |
| `no_rope.json` | AdamW | `1e-3` | warmup + cosine | no |

SGD uses the same decoupled weight decay, applied separately from the gradient.
The baseline is the AdamW `1e-3` grid point.

## Reproduce

With the environment active and from the `homework-6` directory:

```bash
python code/prepare_data.py
python code/sanity_check.py
bash code/run_all.sh
```

Single commands:

```bash
python code/train.py --config configs/baseline.json
python code/plot_results.py
python code/attention_map.py --checkpoint runs/baseline/checkpoint.pt --layer 1 --head 1
```

`plot_results.py` reads each `runs/<name>/history.json` and writes the loss
curves in `figures/`. `attention_map.py` writes
`figures/part2_attention_map.png` and a JSON summary.
