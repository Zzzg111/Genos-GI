#!/usr/bin/env bash
set -euo pipefail

if [[ $# -ne 3 ]]; then
  echo "Usage: bash examples/predict_with_released_model.sh <checkpoint_dir> <input_tsv> <output_csv>" >&2
  exit 2
fi

checkpoint_dir="$1"
input_tsv="$2"
output_csv="$3"

: "${GENOS_MODEL_PATH:?Set GENOS_MODEL_PATH to the local Genos-10B directory}"
: "${HG38_FASTA:?Set HG38_FASTA to the local GRCh38/hg38 FASTA}"

python scripts/predict_external_pairs.py \
  --input-tsv "$input_tsv" \
  --output-csv "$output_csv" \
  --model-dir "$checkpoint_dir" \
  --model-path "$GENOS_MODEL_PATH" \
  --fasta-path "$HG38_FASTA" \
  --gene-embedding-cache examples/gene_embeddings.pt \
  --force-reextract

