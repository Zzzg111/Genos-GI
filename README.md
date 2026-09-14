# Genos-GI

Genos-GI predicts directed gene regulatory interactions from DNA sequence. It combines TSS-centered Genos-10B sequence representations with a lightweight multi-task MLP to estimate whether a source-target gene pair forms a regulatory interaction and whether the signed effect is activation or inhibition.

This public repository contains the Genos-GI code, small examples, and a downloadable downstream classifier checkpoint. It does not include the Genos-10B backbone, GRCh38/hg38 FASTA, GENCODE annotation, extracted embeddings, full training outputs, or restricted/unpublished datasets.

## What Is Included

```text
Genos-GI/
├── README.md
├── LICENSE
├── NOTICE
├── CITATION.cff
├── THIRD_PARTY_RESOURCES.md
├── MODEL_CARD.md
├── requirements.txt
├── examples/
│   ├── gene_pairs.tsv
│   ├── predictions_example.csv
│   └── predict_with_released_model.sh
└── scripts/
    ├── download_kegg_kgml.py
    ├── prepare_gene_pairs_dataset.py
    ├── extract_gene_pair_embedding.py
    ├── train_gene_interaction.py
    ├── predict_gene_pair.py
    ├── predict_external_pairs.py
    ├── build_external_causal_benchmarks.py
    ├── evaluate_external_causal_benchmarks.py
    └── check_gene_identity_bias.py
```

The released Genos-GI classifier checkpoint is provided separately through GitHub Releases.

## Installation

```bash
git clone https://github.com/Zzzg111/Genos-GI.git
cd Genos-GI
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

For GPU runs, install a PyTorch build that matches your CUDA environment before installing the remaining packages.

## Download The Genos-GI Checkpoint

Download the released downstream classifier:

```bash
gh release download v1.0.0 \
  --repo Zzzg111/Genos-GI \
  -p "genos-gi-v1-checkpoint.tar.gz"

tar -xzf genos-gi-v1-checkpoint.tar.gz
```

After extraction, the checkpoint directory should contain:

```text
genos-gi-v1/
├── best_model.pt
├── norm_params.pt
├── test_results.json
├── MODEL_CARD.md
└── SHA256SUMS
```

Verify the package:

```bash
cd genos-gi-v1
sha256sum -c SHA256SUMS
cd ..
```

## Required External Resources

Prepare these resources locally:

- Genos-10B model directory
- GRCh38/hg38 FASTA
- GENCODE gene annotation GFF3 if using `predict_gene_pair.py`
- A Genos-GI checkpoint directory, such as `genos-gi-v1/`

You may pass paths explicitly or set environment variables:

```bash
export GENOS_MODEL_PATH=/path/to/Genos_10B
export HG38_FASTA=/path/to/hg38.fa
export GENCODE_GFF3=/path/to/gencode.annotation.gff3.gz
```

## Quick Prediction

The example TSV shows the batch input format: source gene, target gene, genomic windows, TSS-relative positions, and labels.

```bash
bash examples/predict_with_released_model.sh \
  genos-gi-v1 \
  examples/gene_pairs.tsv \
  examples/predictions.csv
```

Equivalent explicit command:

```bash
python scripts/predict_external_pairs.py \
  --input-tsv examples/gene_pairs.tsv \
  --output-csv examples/predictions.csv \
  --model-dir genos-gi-v1 \
  --model-path "$GENOS_MODEL_PATH" \
  --fasta-path "$HG38_FASTA" \
  --gene-embedding-cache examples/gene_embeddings.pt \
  --force-reextract
```

The file `examples/predictions_example.csv` illustrates the output columns:

- `interact_prob`: probability that the ordered pair forms a regulatory interaction.
- `direction_activation_prob`: probability that an interacting pair is activation rather than inhibition.
- `pred_label`: final predicted label among `activation`, `inhibition`, and `no_interaction`.

## Training Workflow

1. Build or provide a directed gene-pair TSV with source gene, target gene, genomic window coordinates, TSS-relative positions, and labels.
2. Extract Genos-10B pair embeddings:

```bash
python scripts/extract_gene_pair_embedding.py \
  --data-tsv data/train.tsv \
  --output-dir embedding/train \
  --model-path "$GENOS_MODEL_PATH" \
  --fasta-path "$HG38_FASTA" \
  --merge
```

3. Train the multi-task classifier:

```bash
python scripts/train_gene_interaction.py \
  --train-emb embedding/train/embeddings_merged.pt \
  --val-emb embedding/val/embeddings_merged.pt \
  --test-emb embedding/test/embeddings_merged.pt \
  --output-dir outputs/genos_gi \
  --epochs 100 \
  --alpha 1.0 \
  --beta 2.0 \
  --threshold 0.3
```

4. Use `predict_external_pairs.py` or `predict_gene_pair.py` for downstream prediction.

## Data And License Notes

KEGG, GENCODE, GRCh38, Genos, SIGNOR, and related resources should be obtained from their original providers and used according to their licenses. This repository intentionally excludes large generated artifacts, full embeddings, and restricted data.

Original Genos-GI source code and documentation are licensed under the Apache License 2.0. The downstream classifier checkpoint is released under Apache-2.0 to the extent that the Genos-GI authors own the relevant rights. This license does not relicense third-party datasets, model weights, reference genomes, annotations or restricted derived materials. See `THIRD_PARTY_RESOURCES.md` before redistributing data or model artifacts.
