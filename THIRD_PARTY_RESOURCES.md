# Third-Party Resources

The Apache License 2.0 in this repository covers original Genos-GI source code
and documentation only. It does not relicense third-party resources or grant
permission to redistribute them.

| Resource | Use in Genos-GI | Distribution policy |
|---|---|---|
| Genos-10B | Frozen genomic sequence encoder | Obtain from the Genos authors under their terms; model weights are not redistributed here. |
| KEGG PATHWAY/KGML | Construction of pathway-derived training labels | Obtain through the KEGG API or licensed services. Raw KGML and KEGG-derived pair manifests are not included in a public Genos-GI release without separate permission. |
| GRCh38/hg38 | Reference genome sequence | Obtain from an official genome provider under its applicable terms. |
| GENCODE release 48 | Gene coordinates and TSS annotations | Obtain from GENCODE under its applicable terms. |
| SIGNOR, OmniPath, TRRUST, CollecTRI, DoRothEA, STRING, IntAct and JASPAR | External evaluation or comparator construction | Obtain from the original providers and follow each resource's license and citation requirements. |

Generated embeddings are excluded because they encode third-party genomic
sequence and model outputs at large scale. The downstream classifier checkpoint
is distributed separately with its model card and checksums. Users are
responsible for confirming that their use of all external resources is permitted.

## KEGG release gate

The local `v1.0.1` reproducibility candidate contains KEGG-derived manifests in
a `pending_kegg_permission` directory marked `DO_NOT_PUBLISH`. Those files must
not be uploaded to GitHub Releases until the authors have documented permission
or another applicable legal basis for redistribution. Academic access through
the KEGG website or API is not treated as redistribution permission.
