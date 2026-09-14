# Genos-GI v1.0.0 Model Card

## Model Summary

Genos-GI is a sequence-based model for directed gene regulatory interaction prediction. It uses frozen Genos-10B TSS-centered gene embeddings and a multi-task MLP classifier.

The released checkpoint contains only the downstream Genos-GI classifier:

- `best_model.pt`: multi-task MLP weights
- `norm_params.pt`: training-set embedding normalization parameters
- `test_results.json`: held-out test metrics

It does not include the Genos-10B backbone, reference genome, gene annotation, extracted embeddings, or full training outputs.

## Intended Use

Genos-GI is intended for ranking and prioritizing candidate source-target gene regulatory interactions from DNA sequence representations. It predicts:

- interaction probability for an ordered gene pair
- activation probability for interacting pairs
- final label among `activation`, `inhibition`, and `no_interaction`

The model is designed for candidate generation and prioritization. It is not a substitute for perturbation, reporter, expression-response, ChIP, or functional rescue experiments.

## Input And Output

The classifier input is an 8,192-dimensional directed pair embedding:

```text
[source_gene_embedding_4096 ; target_gene_embedding_4096]
```

The expected gene embeddings are produced from 8,192 bp TSS-centered DNA windows with Genos-10B and Gaussian pooling around the TSS.

The model outputs:

- `interact_prob`: probability of a directed regulatory interaction
- `direction_activation_prob`: probability that a positive interaction is activation

## Reported Metrics

On the KEGG-derived directed regulatory interaction task, the released model achieved:

- interaction AUC: 0.9129
- interaction PR-AUC: 0.9032
- interaction MCC: 0.6771
- interaction F1: 0.8459
- direction accuracy: 0.9534
- direction AUC: 0.9857
- direction MCC: 0.8898

## Limitations

Genos-GI learns from curated pathway-derived supervision and therefore reflects the coverage and study biases of known pathway databases. It is strongest as a prioritization tool within biologically plausible gene spaces and should be interpreted with external evidence, cell context, and experimental validation.

The model does not explicitly encode cell type, stimulation condition, chromatin contact, distal enhancer activity, or measured expression state.

## License

Original Genos-GI source code and documentation are licensed under the Apache License 2.0. The downstream classifier checkpoint is released under Apache-2.0 to the extent that the Genos-GI authors own the relevant rights. Third-party resources, including Genos-10B, KEGG, GRCh38 and GENCODE, are not relicensed and remain subject to their original terms. See `THIRD_PARTY_RESOURCES.md`.
