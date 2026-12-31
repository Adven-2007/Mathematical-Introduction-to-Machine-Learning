#!/usr/bin/env bash
set -euo pipefail

# Run the baseline, four comparison conditions, and the optimizer LR grid.
# Adjust PYTHON if your interpreter is not the default one.
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PYTHON="${PYTHON:-python}"
cd "$ROOT"

"$PYTHON" code/prepare_data.py

for name in baseline wsd no_rope adamw_lr_3e-4 adamw_lr_3e-3 \
            sgd_lr_0.03 sgd_lr_0.1 sgd_lr_0.3; do
    "$PYTHON" code/train.py --config "configs/$name.json"
done

"$PYTHON" code/plot_results.py
"$PYTHON" code/attention_map.py
echo "All runs and figures completed."
