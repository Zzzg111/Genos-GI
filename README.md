# Genos-GI

Genos-GI predicts directed gene regulatory interactions from DNA sequence. It uses TSS-centered genomic sequence representations from Genos-10B and a lightweight multi-task MLP to estimate whether a source-target gene pair forms a regulatory interaction and whether the signed effect is activation or inhibition.

This repository contains the public code skeleton and small examples for reproducing the Genos-GI workflow. Large resources, trained checkpoints, extracted embeddings, full benchmark outputs, and restricted or unpublished datasets are not included.

## Repository Layout

```text
Genos-GI/
├── README.md
├── requirements.txt
├── examples/
│   ├── gene_pairs.tsv
│   └── predictions_example.csv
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

## Installation

```bash
git clone https://github.com/Zzzg111/Genos-GI.git
cd Genos-GI
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

For GPU runs, install a PyTorch build that matches your CUDA environment before installing the remaining packages.

## Required External Resources

Genos-GI does not redistribute large or license-controlled resources. Prepare these files locally:

- Genos-10B model directory
- GRCh38/hg38 FASTA
- GENCODE gene annotation GFF3
- Genos-GI classifier checkpoint directory containing `best_model.pt` and `norm_params.pt`

You can pass these paths through command-line arguments. The scripts do not require any fixed local directory layout.

## Quick Prediction Example

The example TSV shows the expected input format for batch prediction. To run prediction with your local resources:

```bash
python scripts/predict_external_pairs.py \
  --input-tsv examples/gene_pairs.tsv \
  --output-csv examples/predictions.csv \
  --model-dir /path/to/genos_gi_checkpoint \
  --model-path /path/to/Genos_10B \
  --fasta-path /path/to/hg38.fa \
  --gene-embedding-cache examples/gene_embeddings.pt \
  --force-reextract
```

The file `examples/predictions_example.csv` illustrates the output columns and score format.

## Training Workflow

1. Build or provide a directed gene-pair TSV with source gene, target gene, genomic window coordinates, and labels.
2. Extract Genos-10B pair embeddings:

```bash
python scripts/extract_gene_pair_embedding.py \
  --data-tsv data/train.tsv \
  --output-dir embedding/train \
  --model-path /path/to/Genos_10B \
  --fasta-path /path/to/hg38.fa \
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

## Data and License Notes

KEGG, GENCODE, GRCh38, Genos, SIGNOR, and related resources should be obtained from their original providers and used according to their licenses. This repository intentionally excludes large generated artifacts and restricted data.

No open-source license has been selected yet. Unless a license file is added later, all rights are reserved by the authors.

