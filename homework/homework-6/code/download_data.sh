#!/usr/bin/env bash
set -euo pipefail

# Download the three official WikiText-2 raw parquet files.
# On a network that cannot reach huggingface.co, run:
#   HF_ENDPOINT=https://hf-mirror.com bash code/download_data.sh
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
DEST="$ROOT/data/wikitext-2-raw-v1"
ENDPOINT="${HF_ENDPOINT:-https://huggingface.co}"
BASE="$ENDPOINT/datasets/Salesforce/wikitext/resolve/main/wikitext-2-raw-v1"

mkdir -p "$DEST"
for split in train validation test; do
    file="$DEST/${split}-00000-of-00001.parquet"
    if [ -f "$file" ]; then
        echo "already present: $file"
        continue
    fi
    curl -fL --retry 3 "$BASE/${split}-00000-of-00001.parquet" -o "$file"
done
echo "WikiText-2 raw files are ready in $DEST"
