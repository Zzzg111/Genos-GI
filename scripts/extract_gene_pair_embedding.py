#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
================================================================================
Genos-10B 基因对 Embedding 提取脚本 (8K 双基因窗口)
================================================================================
基于 eQTL extract_genos10_embedding_v6.py 适配，用于基因互作任务:
- **Gene A window**: 8K bp TSS-centered
- **Gene B window**: 8K bp TSS-centered
- Final embedding = concat([P_gene_A, P_gene_B]) = 2 × hidden_size

功能:
1. 从 TSV (train/val/test) 读取基因对坐标
2. 从 hg38 fasta 实时提取两个基因的 8K TSS-centered 序列
3. 使用 Genos-10B tokenizer + base model
4. Gaussian pooling (sigma=1024) 提取 embedding
5. 单卡或分布式提取，支持断点续传

输出格式 (每个样本):
    {
        "pair_id": str,
        "gene_a": str,
        "gene_b": str,
        "label": int,            # 1=positive, 0=negative
        "embedding": torch.Tensor # [hidden_size*2], float32, [P_gene_A, P_gene_B]
    }

用法 (单卡):
    python extract_gene_pair_embedding.py \
        --data-tsv ../data/kegg_pairs_8k/train.tsv \
        --output-dir ../embedding/kegg_pairs_8k/train \
        --model-path /path/to/Genos_10B \
        --fasta-path /path/to/hg38.fa

用法 (分布式):
    OMP_NUM_THREADS=4 torchrun --nproc_per_node=8 \
        extract_gene_pair_embedding.py \
        --data-tsv ../data/kegg_pairs_8k/train.tsv \
        --output-dir ../embedding/kegg_pairs_8k/train \
        --model-path ... --fasta-path ... --batch-size 1
================================================================================
"""
from __future__ import annotations
import argparse
import json
import os
import sys
import time
import warnings
from pathlib import Path
from typing import List, Dict, Any

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.distributed as dist
from torch.utils.data import Dataset, DataLoader, SequentialSampler
from transformers import AutoModel, AutoTokenizer
from tqdm import tqdm
from pyfaidx import Fasta

warnings.filterwarnings('ignore')

# ==============================================================================
# 常量
# ==============================================================================
DEFAULT_WINDOW_SIZE = 8192
DEFAULT_SIGMA = 1024.0
BASE_OUTPUT_COLUMNS = {
    "pair_id",
    "gene_a",
    "gene_b",
    "gene_a_name",
    "gene_b_name",
    "chr_a",
    "chr_b",
    "strand_a",
    "strand_b",
    "tss_a",
    "tss_b",
    "win_a_start",
    "win_a_end",
    "tss_a_rel",
    "win_b_start",
    "win_b_end",
    "tss_b_rel",
    "label",
    "idx",
}


def scalar_to_int(value: Any) -> int:
    if hasattr(value, "item"):
        return int(value.item())
    return int(value)


def setup_distributed():
    """初始化分布式环境，兼容 torchrun 和单卡运行。"""
    if 'RANK' in os.environ and 'WORLD_SIZE' in os.environ:
        rank = int(os.environ['RANK'])
        world_size = int(os.environ['WORLD_SIZE'])
        local_rank = int(os.environ.get('LOCAL_RANK', 0))
        torch.cuda.set_device(local_rank)
        if not dist.is_initialized():
            dist.init_process_group(backend='nccl', init_method='env://')
        return rank, world_size, local_rank
    else:
        return 0, 1, 0


def cleanup_distributed():
    if dist.is_initialized():
        dist.destroy_process_group()


# ==============================================================================
# 序列提取
# ==============================================================================
def fetch_sequence(
    fasta: Fasta,
    chrom: str,
    window_start: int,
    window_end: int,
) -> str:
    """从参考基因组提取指定区间的序列。"""
    chrom = str(chrom)
    if not chrom.startswith('chr'):
        chrom = 'chr' + chrom
    seq = fasta[chrom][window_start:window_end].seq.upper()
    return seq


# ==============================================================================
# Dataset
# ==============================================================================
class GenePairExtractionDataset(Dataset):
    """
    基因对 TSV -> (tokenized gene_A seq, gene_B seq, metadata)
    """

    def __init__(
        self,
        df: pd.DataFrame,
        tokenizer: AutoTokenizer,
        fasta: Fasta,
        window_size: int = DEFAULT_WINDOW_SIZE,
        keep_extra_metadata: bool = True,
    ):
        self.df = df.reset_index(drop=True)
        self.tokenizer = tokenizer
        self.fasta = fasta
        self.window_size = window_size
        self.keep_extra_metadata = keep_extra_metadata
        self.extra_columns = [
            col for col in self.df.columns
            if col not in BASE_OUTPUT_COLUMNS
        ] if keep_extra_metadata else []

    def __len__(self) -> int:
        return len(self.df)

    def __getitem__(self, idx: int) -> Dict[str, Any]:
        row = self.df.iloc[idx]

        # --- Gene A window ---
        gene_a_seq = fetch_sequence(
            self.fasta, str(row['chr_a']),
            int(row['win_a_start']), int(row['win_a_end'])
        )
        gene_a_enc = self.tokenizer(
            gene_a_seq, max_length=self.window_size,
            padding="max_length", truncation=True, return_tensors="pt"
        )

        # --- Gene B window ---
        gene_b_seq = fetch_sequence(
            self.fasta, str(row['chr_b']),
            int(row['win_b_start']), int(row['win_b_end'])
        )
        gene_b_enc = self.tokenizer(
            gene_b_seq, max_length=self.window_size,
            padding="max_length", truncation=True, return_tensors="pt"
        )

        item = {
            # Model inputs
            "gene_a_input_ids": gene_a_enc["input_ids"].squeeze(0),
            "gene_a_attention_mask": gene_a_enc["attention_mask"].squeeze(0),
            "gene_a_tss_rel": int(row['tss_a_rel']),
            "gene_b_input_ids": gene_b_enc["input_ids"].squeeze(0),
            "gene_b_attention_mask": gene_b_enc["attention_mask"].squeeze(0),
            "gene_b_tss_rel": int(row['tss_b_rel']),
            # Metadata
            "pair_id": str(row['pair_id']),
            "gene_a": str(row['gene_a']),
            "gene_b": str(row['gene_b']),
            "gene_a_name": str(row.get('gene_a_name', '')),
            "gene_b_name": str(row.get('gene_b_name', '')),
            "label": int(row['label']),
            "idx": idx,
        }
        for col in self.extra_columns:
            item[col] = "" if pd.isna(row[col]) else str(row[col])
        return item


# ==============================================================================
# Feature Extractor (Gaussian Pooling)
# ==============================================================================
class GenePairFeatureExtractor(nn.Module):
    """
    双基因窗口特征提取:
    - Gene A window: 8K -> Gaussian pooling at TSS
    - Gene B window: 8K -> Gaussian pooling at TSS
    - Output: concat([P_gene_A, P_gene_B]) = [B, 2H]
    """

    def __init__(
        self,
        base_model: nn.Module,
        sigma: float = DEFAULT_SIGMA,
        layer_idx: int = None,
    ):
        super().__init__()
        self.base_model = base_model
        self.sigma = sigma
        self.hidden_size = base_model.config.hidden_size
        self.layer_idx = layer_idx

    def gaussian_pooling(
        self,
        hidden_state: torch.Tensor,
        attention_mask: torch.Tensor,
        centers: torch.Tensor,
        sigma: float = None,
    ) -> torch.Tensor:
        if sigma is None:
            sigma = self.sigma
        B, L, D = hidden_state.shape
        device = hidden_state.device
        dtype = hidden_state.dtype

        positions = torch.arange(L, device=device, dtype=torch.float32).unsqueeze(0).expand(B, -1)
        centers_expanded = centers.unsqueeze(-1).expand(-1, L).to(torch.float32)
        distances = positions - centers_expanded
        weights = torch.exp(-(distances ** 2) / (2.0 * sigma ** 2))
        mask = attention_mask.to(torch.float32)
        weights = weights * mask
        weights = weights / (weights.sum(dim=1, keepdim=True) + 1e-9)
        pooled = (hidden_state * weights.unsqueeze(-1).to(dtype)).sum(dim=1)
        return pooled

    def forward(
        self,
        gene_a_input_ids: torch.Tensor,
        gene_b_input_ids: torch.Tensor,
        gene_a_attention_mask: torch.Tensor,
        gene_b_attention_mask: torch.Tensor,
        gene_a_tss_rel: torch.Tensor,
        gene_b_tss_rel: torch.Tensor,
    ) -> torch.Tensor:
        # --- Gene A + Gene B: concat -> forward once -> split ---
        B = gene_a_input_ids.size(0)
        input_ids = torch.cat([gene_a_input_ids, gene_b_input_ids], dim=0)      # [2B, L]
        attention_mask = torch.cat([gene_a_attention_mask, gene_b_attention_mask], dim=0)
        tss_pos = torch.cat([gene_a_tss_rel, gene_b_tss_rel], dim=0)

        out = self.base_model(
            input_ids=input_ids,
            attention_mask=attention_mask,
            output_hidden_states=True
        )

        if self.layer_idx is not None:
            H = out.hidden_states[self.layer_idx]
        else:
            H = out.last_hidden_state if hasattr(out, 'last_hidden_state') else out[0]

        P = self.gaussian_pooling(H, attention_mask, tss_pos)  # [2B, D]
        P_gene_a = P[:B]   # [B, D]
        P_gene_b = P[B:]   # [B, D]

        return torch.cat([P_gene_a, P_gene_b], dim=-1)  # [B, 2D]


# ==============================================================================
# Collate function
# ==============================================================================
def collate_fn(features: List[Dict[str, Any]]) -> Dict[str, Any]:
    batch = {}
    for key in features[0].keys():
        values = [f[key] for f in features]
        if isinstance(values[0], torch.Tensor):
            batch[key] = torch.stack(values)
        elif isinstance(values[0], (int, float, np.ndarray)):
            batch[key] = torch.tensor(values)
        else:
            batch[key] = values
    return batch


# ==============================================================================
# 提取主逻辑
# ==============================================================================
def extract_embeddings(
    rank: int,
    world_size: int,
    local_rank: int,
    data_tsv: str,
    output_dir: str,
    model_path: str,
    fasta_path: str,
    batch_size: int = 1,
    dtype: torch.dtype = torch.bfloat16,
    attn_impl: str = "sdpa",
    window_size: int = DEFAULT_WINDOW_SIZE,
    sigma: float = DEFAULT_SIGMA,
    max_samples: int = None,
    checkpoint_interval: int = 100,
    layer_idx: int = None,
    keep_extra_metadata: bool = True,
) -> str:
    device = torch.device(f"cuda:{local_rank}")

    # 加载数据
    if rank == 0 or world_size == 1:
        print(f"[Rank {rank}] 加载数据: {data_tsv}")
    df = pd.read_csv(data_tsv, sep='\t')
    total = len(df)

    # 按 rank 分片
    per_rank = total // world_size
    start_idx = rank * per_rank
    end_idx = start_idx + per_rank if rank < world_size - 1 else total
    df_shard = df.iloc[start_idx:end_idx].copy()

    if max_samples is not None and max_samples > 0:
        df_shard = df_shard.iloc[:max_samples].copy()

    if rank == 0 or world_size == 1:
        print(f"[Rank {rank}] 总样本: {total}, 每卡约: {per_rank}, 本卡: {len(df_shard)}")

    # 检查断点续传
    os.makedirs(output_dir, exist_ok=True)
    shard_path = os.path.join(output_dir, f"shard_rank{rank}.pt")
    checkpoint_tmp = os.path.join(output_dir, f"checkpoint_rank{rank}.pt")
    all_features = []
    resumed_count = 0

    if os.path.exists(shard_path):
        print(f"[Rank {rank}] 🔄 发现已有 shard: {shard_path}")
        all_features = torch.load(shard_path, weights_only=False)
        resumed_count = len(all_features)
        print(f"[Rank {rank}] ✅ 已处理: {resumed_count} 样本，跳过")
        return shard_path

    if os.path.exists(checkpoint_tmp):
        print(f"[Rank {rank}] 🔄 发现 checkpoint: {checkpoint_tmp}")
        all_features = torch.load(checkpoint_tmp, weights_only=False)
        resumed_count = len(all_features)
        print(f"[Rank {rank}] ✅ 续传: 已处理 {resumed_count} / {len(df_shard)} 样本")

    # 加载模型
    tokenizer = AutoTokenizer.from_pretrained(
        model_path, trust_remote_code=True,
        padding_side="right", local_files_only=True
    )
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    kwargs = {
        "trust_remote_code": True,
        "torch_dtype": dtype,
        "local_files_only": True
    }
    if attn_impl:
        kwargs["attn_implementation"] = attn_impl

    base_model = AutoModel.from_pretrained(model_path, **kwargs)
    base_model.config.use_cache = False
    model = GenePairFeatureExtractor(
        base_model, sigma=sigma, layer_idx=layer_idx
    ).to(dtype).to(device)
    model.eval()

    # 加载 fasta
    fasta = Fasta(fasta_path, sequence_always_upper=True)

    # Dataset
    dataset = GenePairExtractionDataset(
        df_shard, tokenizer, fasta, window_size=window_size,
        keep_extra_metadata=keep_extra_metadata,
    )
    if resumed_count > 0:
        from torch.utils.data import Subset
        remaining_indices = list(range(resumed_count, len(dataset)))
        dataset = Subset(dataset, remaining_indices)
        print(f"[Rank {rank}] ⏭️  跳过前 {resumed_count} 样本，剩余 {len(dataset)} 样本")

    sampler = SequentialSampler(dataset)
    loader = DataLoader(
        dataset, batch_size=batch_size, sampler=sampler,
        num_workers=0, pin_memory=True, collate_fn=collate_fn
    )

    # 提取
    start_time = time.time()
    last_checkpoint_count = resumed_count
    pbar = tqdm(loader, total=len(dataset), desc=f"Rank {rank} extracting",
                position=rank, leave=False, unit="sample", initial=0)

    with torch.no_grad():
        for batch in pbar:
            gene_a_ids = batch["gene_a_input_ids"].to(device, non_blocking=True)
            gene_b_ids = batch["gene_b_input_ids"].to(device, non_blocking=True)
            gene_a_mask = batch["gene_a_attention_mask"].to(device, non_blocking=True)
            gene_b_mask = batch["gene_b_attention_mask"].to(device, non_blocking=True)
            tss_a = batch["gene_a_tss_rel"].to(device, non_blocking=True)
            tss_b = batch["gene_b_tss_rel"].to(device, non_blocking=True)

            with torch.autocast(device_type="cuda", dtype=dtype):
                Z = model(gene_a_ids, gene_b_ids, gene_a_mask, gene_b_mask, tss_a, tss_b)
            Z_fp32 = Z.float().cpu()

            batch_samples = len(Z_fp32)
            for i in range(batch_samples):
                raw_idx = scalar_to_int(batch["idx"][i])
                global_idx = raw_idx + start_idx
                sample = {
                    "embedding": Z_fp32[i],
                    "pair_id": batch["pair_id"][i],
                    "gene_a": batch["gene_a"][i],
                    "gene_b": batch["gene_b"][i],
                    "gene_a_name": batch["gene_a_name"][i],
                    "gene_b_name": batch["gene_b_name"][i],
                    "label": scalar_to_int(batch["label"][i]),
                    "idx": global_idx,
                }
                if keep_extra_metadata:
                    for key, value in batch.items():
                        if key in sample or key.endswith("_input_ids") or key.endswith("_attention_mask") or key.endswith("_tss_rel"):
                            continue
                        if key in {"idx", "label"}:
                            continue
                        if isinstance(value, list):
                            sample[key] = value[i]
                all_features.append(sample)

            total_now = resumed_count + len(all_features)
            elapsed = time.time() - start_time
            speed = total_now / elapsed if elapsed > 0 else 0
            pbar.set_postfix(speed=f"{speed:.1f}samp/s", total=total_now)

            if checkpoint_interval > 0 and total_now - last_checkpoint_count >= checkpoint_interval:
                torch.save(all_features, checkpoint_tmp)
                last_checkpoint_count = total_now

    fasta.close()
    pbar.close()

    # 保存最终 shard
    torch.save(all_features, shard_path)
    if os.path.exists(checkpoint_tmp):
        os.remove(checkpoint_tmp)

    final_count = len(all_features)
    elapsed_total = time.time() - start_time
    speed_avg = final_count / elapsed_total if elapsed_total > 0 else 0
    print(f"[Rank {rank}] ✅ 提取完成: {final_count} 样本, 耗时 {elapsed_total:.1f}s, 速度 {speed_avg:.1f} 样本/s")

    # 保存进度日志
    progress = {
        "rank": rank,
        "world_size": world_size,
        "samples_total": final_count,
        "elapsed_seconds": round(elapsed_total, 2),
        "samples_per_second": round(speed_avg, 2),
        "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
    }
    progress_path = os.path.join(output_dir, f"progress_rank{rank}.json")
    with open(progress_path, "w", encoding="utf-8") as f:
        json.dump(progress, f, indent=2, ensure_ascii=False)

    return shard_path


# ==============================================================================
# Shard 合并
# ==============================================================================
def merge_shards(output_dir: str, world_size: int, wait_seconds: int = 300):
    all_data = []
    for rank in range(world_size):
        shard_path = os.path.join(output_dir, f"shard_rank{rank}.pt")
        deadline = time.time() + wait_seconds
        while not os.path.exists(shard_path) and time.time() < deadline:
            print(f"[Merge] 等待 shard_rank{rank}.pt 写入...")
            time.sleep(5)
        if not os.path.exists(shard_path):
            raise FileNotFoundError(f"Shard 文件缺失: {shard_path}")
        data = torch.load(shard_path, weights_only=False)
        all_data.extend(data)
        print(f"[Merge] 加载 shard_rank{rank}.pt: {len(data)} 样本")
    all_data.sort(key=lambda x: x['idx'])
    merged_path = os.path.join(output_dir, "embeddings_merged.pt")
    torch.save(all_data, merged_path)
    print(f"[Merge] 合并完成: {merged_path}, 总样本: {len(all_data)}")
    return merged_path


# ==============================================================================
# 主函数
# ==============================================================================
def main():
    parser = argparse.ArgumentParser(description="Genos-10B 基因对 Embedding 提取 (8K)")
    parser.add_argument("--data-tsv", type=str, required=True)
    parser.add_argument("--output-dir", type=str, required=True)
    parser.add_argument("--model-path", type=str, default=os.environ.get("GENOS_MODEL_PATH"), required=os.environ.get("GENOS_MODEL_PATH") is None)
    parser.add_argument("--fasta-path", type=str, default=os.environ.get("HG38_FASTA"), required=os.environ.get("HG38_FASTA") is None)
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--window-size", type=int, default=DEFAULT_WINDOW_SIZE)
    parser.add_argument("--sigma", type=float, default=DEFAULT_SIGMA)
    parser.add_argument("--dtype", type=str, default="bfloat16",
                        choices=["bfloat16", "float16", "float32"])
    parser.add_argument("--attn-impl", type=str, default="sdpa",
                        choices=["eager", "sdpa", "flash_attention_2"])
    parser.add_argument("--extract-layer", type=int, default=None,
                        help="指定提取的 transformer 层 (1~12). None=最后一层")
    parser.add_argument("--merge", action="store_true", default=False)
    parser.add_argument("--keep-shards", action="store_true")
    parser.add_argument("--max-samples", type=int, default=None)
    parser.add_argument("--checkpoint-interval", type=int, default=100)
    parser.add_argument("--drop-extra-metadata", action="store_true",
                        help="Do not copy extra TSV columns into embedding metadata.")

    args = parser.parse_args()

    dtype_map = {
        "bfloat16": torch.bfloat16,
        "float16": torch.float16,
        "float32": torch.float32
    }
    dtype = dtype_map[args.dtype]

    rank, world_size, local_rank = setup_distributed()
    is_main = rank == 0

    try:
        if is_main:
            print("=" * 70)
            print("Genos-10B 基因对 Embedding 提取 (8K)")
            print("=" * 70)
            print(f"模型: {args.model_path}")
            print(f"数据: {args.data_tsv}")
            print(f"输出: {args.output_dir}")
            print(f"卡数: {world_size}, batch_size: {args.batch_size}, dtype: {args.dtype}")
            layer_info = f"layer={args.extract_layer}" if args.extract_layer else "layer=last"
            print(f"窗口: {args.window_size}, sigma: {args.sigma}, {layer_info}")
            print("=" * 70)

        if world_size > 1:
            dist.barrier()

        extract_embeddings(
            rank=rank, world_size=world_size, local_rank=local_rank,
            data_tsv=args.data_tsv,
            output_dir=args.output_dir,
            model_path=args.model_path,
            fasta_path=args.fasta_path,
            batch_size=args.batch_size,
            dtype=dtype,
            attn_impl=args.attn_impl,
            window_size=args.window_size,
            sigma=args.sigma,
            max_samples=args.max_samples,
            checkpoint_interval=args.checkpoint_interval,
            layer_idx=args.extract_layer,
            keep_extra_metadata=not args.drop_extra_metadata,
        )

        if is_main:
            all_progress = []
            for r in range(world_size):
                progress_path = os.path.join(args.output_dir, f"progress_rank{r}.json")
                if os.path.exists(progress_path):
                    with open(progress_path, "r") as f:
                        all_progress.append(json.load(f))

            if all_progress:
                total_samples = sum(p["samples_total"] for p in all_progress)
                max_elapsed = max(p["elapsed_seconds"] for p in all_progress)
                avg_speed = sum(p["samples_per_second"] for p in all_progress) / len(all_progress)
                print(f"\n{'='*60}")
                print(f"📊 提取进度汇总: 总样本 {total_samples}, 耗时 {max_elapsed:.1f}s, 平均 {avg_speed:.1f} samp/s")
                print(f"{'='*60}")

        if world_size > 1:
            dist.barrier()

        if args.merge and is_main:
            print("\n[Rank 0] 开始合并 shards...")
            merged = merge_shards(args.output_dir, world_size)
            if not args.keep_shards:
                for r in range(world_size):
                    shard_path = os.path.join(args.output_dir, f"shard_rank{r}.pt")
                    if os.path.exists(shard_path):
                        os.remove(shard_path)
                        print(f"[Merge] 删除 shard: {shard_path}")

        if is_main:
            print("\n✅ 提取任务完成!")

    finally:
        cleanup_distributed()


if __name__ == "__main__":
    main()
