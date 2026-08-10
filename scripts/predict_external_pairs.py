#!/usr/bin/env python3
"""Predict external benchmark pairs with the released Genos-GI checkpoint."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Dict, Tuple

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from pyfaidx import Fasta
from transformers import AutoModel, AutoTokenizer


WINDOW = 8192
SIGMA = 1024.0


class GeneInteractionMultiTask(nn.Module):
    def __init__(self, input_dim: int = 8192, hidden_dim: int = 2048, dropout: float = 0.3):
        super().__init__()
        self.shared = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.LayerNorm(hidden_dim // 2),
            nn.ReLU(),
            nn.Dropout(dropout / 2),
        )
        self.interact_head = nn.Linear(hidden_dim // 2, 1)
        self.direction_head = nn.Linear(hidden_dim // 2, 1)

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        feat = self.shared(x)
        return self.interact_head(feat).squeeze(-1), self.direction_head(feat).squeeze(-1)


def sigmoid(x: torch.Tensor) -> torch.Tensor:
    return torch.sigmoid(torch.clamp(x, min=-80, max=80))


def gaussian_pooling(hidden_state: torch.Tensor, attention_mask: torch.Tensor, center: torch.Tensor, sigma: float) -> torch.Tensor:
    _, length, _ = hidden_state.shape
    positions = torch.arange(length, device=hidden_state.device, dtype=torch.float32).unsqueeze(0)
    distances = positions - center.unsqueeze(-1).float()
    weights = torch.exp(-(distances ** 2) / (2.0 * sigma ** 2)) * attention_mask.float()
    weights = weights / (weights.sum(dim=1, keepdim=True) + 1e-9)
    return (hidden_state * weights.unsqueeze(-1)).sum(dim=1)


def fetch_seq(fasta: Fasta, chrom: str, start: int, end: int) -> str:
    chrom = str(chrom)
    if chrom not in fasta and chrom.startswith("chr") and chrom[3:] in fasta:
        chrom = chrom[3:]
    elif chrom not in fasta and not chrom.startswith("chr") and f"chr{chrom}" in fasta:
        chrom = f"chr{chrom}"
    return fasta[chrom][int(start) : int(end)].seq.upper()


def extract_gene_embedding(
    model: nn.Module,
    tokenizer,
    fasta: Fasta,
    coord: dict,
    device: torch.device,
    dtype: torch.dtype,
) -> torch.Tensor:
    seq = fetch_seq(fasta, coord["chr"], int(coord["win_start"]), int(coord["win_end"]))
    enc = tokenizer(seq, max_length=WINDOW, padding="max_length", truncation=True, return_tensors="pt")
    input_ids = enc["input_ids"].to(device)
    attention_mask = enc["attention_mask"].to(device)
    center = torch.tensor([int(coord["tss_rel"])], device=device)
    with torch.no_grad():
        with torch.autocast(device_type="cuda", dtype=dtype, enabled=device.type == "cuda"):
            out = model(input_ids=input_ids, attention_mask=attention_mask, output_hidden_states=True)
        pooled = gaussian_pooling(out.hidden_states[-1], attention_mask, center, SIGMA)
    return pooled.float().cpu().squeeze(0)


def load_reusable_gene_embeddings(paths: list[str]) -> Dict[str, torch.Tensor]:
    cache: Dict[str, torch.Tensor] = {}
    for raw_path in paths:
        path = Path(raw_path)
        if not path.exists():
            continue
        data = torch.load(path, map_location="cpu", weights_only=False)
        if isinstance(data, dict):
            for key, value in data.items():
                if isinstance(value, torch.Tensor):
                    cache[str(key)] = value.float().cpu()
            continue
        if not isinstance(data, list):
            continue
        for item in data:
            if not isinstance(item, dict) or "embedding" not in item:
                continue
            emb = item["embedding"].float().cpu()
            if emb.numel() != 8192:
                continue
            a = str(item.get("gene_a", ""))
            b = str(item.get("gene_b", ""))
            if a:
                cache.setdefault(a, emb[:4096].clone())
            if b:
                cache.setdefault(b, emb[4096:].clone())
    return cache


def ensure_gene_embeddings(args: argparse.Namespace, df: pd.DataFrame) -> Dict[str, torch.Tensor]:
    cache_path = Path(args.gene_embedding_cache)
    if cache_path.exists() and not args.force_reextract:
        embeddings = torch.load(cache_path, map_location="cpu", weights_only=False)
    else:
        embeddings = load_reusable_gene_embeddings(args.reuse_gene_embedding_from)
    needed = {}
    for prefix in ["a", "b"]:
        for _, row in df.iterrows():
            gene = str(row[f"gene_{prefix}"])
            if gene in embeddings:
                continue
            needed[gene] = {
                "chr": row[f"chr_{prefix}"],
                "win_start": row[f"win_{prefix}_start"],
                "win_end": row[f"win_{prefix}_end"],
                "tss_rel": row[f"tss_{prefix}_rel"],
            }
    if needed:
        device = torch.device(args.device if args.device else ("cuda" if torch.cuda.is_available() else "cpu"))
        dtype = torch.bfloat16 if args.dtype == "bfloat16" else torch.float16 if args.dtype == "float16" else torch.float32
        print(f"Loading Genos-10B on {device}; extracting {len(needed)} genes", flush=True)
        tokenizer = AutoTokenizer.from_pretrained(args.model_path, trust_remote_code=True, local_files_only=True)
        base_model = AutoModel.from_pretrained(
            args.model_path,
            trust_remote_code=True,
            torch_dtype=dtype,
            local_files_only=True,
        ).to(device)
        base_model.eval()
        fasta = Fasta(args.fasta_path, sequence_always_upper=True)
        try:
            for i, (gene, coord) in enumerate(needed.items(), start=1):
                if i % 50 == 1:
                    print(f"Extracting gene {i}/{len(needed)}: {gene}", flush=True)
                embeddings[gene] = extract_gene_embedding(base_model, tokenizer, fasta, coord, device, dtype)
                if args.checkpoint_interval > 0 and i % args.checkpoint_interval == 0:
                    cache_path.parent.mkdir(parents=True, exist_ok=True)
                    torch.save(embeddings, cache_path)
        finally:
            fasta.close()
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(embeddings, cache_path)
    return embeddings


def load_classifier(model_dir: Path, device: torch.device) -> tuple[GeneInteractionMultiTask, dict]:
    model = GeneInteractionMultiTask()
    model.load_state_dict(torch.load(model_dir / "best_model.pt", map_location=device, weights_only=False), strict=True)
    model.to(device).eval()
    norm = torch.load(model_dir / "norm_params.pt", map_location="cpu", weights_only=False)
    return model, norm


def pred_label(interact_prob: float, direction_prob: float, interact_threshold: float, direction_threshold: float) -> str:
    if interact_prob < interact_threshold:
        return "no_interaction"
    return "activation" if direction_prob >= direction_threshold else "inhibition"


def main() -> None:
    parser = argparse.ArgumentParser(description="Predict external benchmark TSV with Genos-GI.")
    parser.add_argument("--input-tsv", required=True)
    parser.add_argument("--output-csv", required=True)
    parser.add_argument("--model-dir", default="outputs/layer2_majority_multitask_v2_alpha1_beta2")
    parser.add_argument("--model-path", default=None)
    parser.add_argument("--fasta-path", default=None)
    parser.add_argument("--gene-embedding-cache", default="outputs/external_benchmark/gene_embeddings.pt")
    parser.add_argument(
        "--reuse-gene-embedding-from",
        nargs="*",
        default=[
            "embedding/layer2_majority/train/embeddings_merged.pt",
            "embedding/layer2_majority/val/embeddings_merged.pt",
            "embedding/layer2_majority/test/embeddings_merged.pt",
            "outputs/literature_gene_pair_predictions/gene_embeddings.pt",
        ],
    )
    parser.add_argument("--device", default=None)
    parser.add_argument("--dtype", choices=["bfloat16", "float16", "float32"], default="bfloat16")
    parser.add_argument("--interact-threshold", type=float, default=0.3)
    parser.add_argument("--direction-threshold", type=float, default=0.5)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--checkpoint-interval", type=int, default=100)
    parser.add_argument("--force-reextract", action="store_true")
    args = parser.parse_args()
    args.model_path = args.model_path or __import__("os").environ.get("GENOS_MODEL_PATH")
    args.fasta_path = args.fasta_path or __import__("os").environ.get("HG38_FASTA")
    if not args.model_path:
        parser.error("--model-path is required unless GENOS_MODEL_PATH is set")
    if not args.fasta_path:
        parser.error("--fasta-path is required unless HG38_FASTA is set")

    df = pd.read_csv(args.input_tsv, sep="\t", dtype=str, low_memory=False)
    output_path = Path(args.output_csv)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    if df.empty:
        pd.DataFrame().to_csv(output_path, index=False)
        (output_path.with_suffix(".status.json")).write_text(
            json.dumps({"status": "empty_input", "input_tsv": args.input_tsv}, indent=2) + "\n",
            encoding="utf-8",
        )
        return

    for col in ["label", "win_a_start", "win_a_end", "tss_a_rel", "win_b_start", "win_b_end", "tss_b_rel"]:
        df[col] = pd.to_numeric(df[col], errors="coerce")
    embeddings = ensure_gene_embeddings(args, df)
    missing = sorted({g for g in set(df["gene_a"].astype(str)) | set(df["gene_b"].astype(str)) if g not in embeddings})
    if missing:
        raise RuntimeError(f"Missing embeddings for {len(missing)} genes, examples: {missing[:10]}")

    device = torch.device(args.device if args.device else ("cuda" if torch.cuda.is_available() else "cpu"))
    model, norm = load_classifier(Path(args.model_dir), device)
    mean = norm["mean"].cpu()
    std = norm["std"].cpu()

    rows = []
    for start in range(0, len(df), args.batch_size):
        batch = df.iloc[start : start + args.batch_size]
        x = torch.stack([torch.cat([embeddings[str(r.gene_a)], embeddings[str(r.gene_b)]]) for r in batch.itertuples(index=False)])
        x = (x - mean) / std
        with torch.no_grad():
            interact_logits, direction_logits = model(x.to(device))
            interact_probs = sigmoid(interact_logits).detach().cpu().numpy()
            direction_probs = sigmoid(direction_logits).detach().cpu().numpy()
        for i, (_, row) in enumerate(batch.iterrows()):
            ip = float(interact_probs[i])
            dp = float(direction_probs[i])
            meta = row.to_dict()
            meta.update(
                {
                    "interact_prob": ip,
                    "direction_prob": dp,
                    "direction_activation_prob": dp,
                    "pred_interact": int(ip >= args.interact_threshold),
                    "pred_direction": "activation" if dp >= args.direction_threshold else "inhibition",
                    "pred_label": pred_label(ip, dp, args.interact_threshold, args.direction_threshold),
                    "interact_threshold": args.interact_threshold,
                    "direction_threshold": args.direction_threshold,
                }
            )
            rows.append(meta)
    out = pd.DataFrame(rows)
    out.to_csv(output_path, index=False)
    status = {
        "status": "ok",
        "input_tsv": args.input_tsv,
        "output_csv": args.output_csv,
        "rows": len(out),
        "model_dir": args.model_dir,
        "interact_threshold": args.interact_threshold,
        "direction_threshold": args.direction_threshold,
    }
    output_path.with_suffix(".status.json").write_text(json.dumps(status, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps(status, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
