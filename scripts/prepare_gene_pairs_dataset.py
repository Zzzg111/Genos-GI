#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
================================================================================
基因互作数据准备脚本
================================================================================
功能:
1. 从 gencode gff3 解析人类基因坐标 (Ensembl gene ID -> chr/start/end/strand/tss)
2. 读取 KEGG gene_pairs.txt，匹配基因坐标
3. 为每对基因构造 TSS-centered 8K 窗口
4. 按 70/15/15 划分 train/val/test (仅正样本)
5. 输出 TSV 文件

用法:
    python prepare_gene_pairs_dataset.py \
        --gene-pairs ../data/gene_pairs.txt \
        --gencode /path/to/gencode.annotation.gff3.gz \
        --output-dir ../data/kegg_pairs_8k \
        --window-size 8192

输出:
    {output_dir}/train.tsv
    {output_dir}/val.tsv
    {output_dir}/test.tsv
    {output_dir}/gene_coords.tsv   (基因坐标缓存)
    {output_dir}/dataset_stats.json
================================================================================
"""
from __future__ import annotations
import argparse
import gzip
import json
import os
import random
from typing import Dict, List, Tuple

import pandas as pd


# ==============================================================================
# 解析 gencode GFF3
# ==============================================================================
def parse_gencode_gene_coords(gencode_path: str) -> Dict[str, Dict]:
    """
    从 gencode GFF3 提取基因坐标信息。
    Returns:
        dict: gene_id (without version) -> {chr, start, end, strand, tss, gene_name, gene_type}
    """
    gene_coords = {}
    opener = gzip.open if gencode_path.endswith('.gz') else open

    with opener(gencode_path, 'rt') as f:
        for line in f:
            if line.startswith('#'):
                continue
            parts = line.strip().split('\t')
            if len(parts) < 9:
                continue
            if parts[2] != 'gene':
                continue

            chrom = parts[0]
            # GFF3 格式: chr, source, type, start, end, score, strand, phase, attributes
            start = int(parts[3]) - 1  # GFF3 is 1-based, convert to 0-based
            end = int(parts[4])        # GFF3 is 1-based inclusive, end becomes 0-based exclusive
            strand = parts[6]

            # 解析 attributes
            attrs = {}
            for attr in parts[8].split(';'):
                if '=' in attr:
                    k, v = attr.split('=', 1)
                    attrs[k.strip()] = v.strip()

            gene_id_full = attrs.get('gene_id', '')
            gene_name = attrs.get('gene_name', '')
            gene_type = attrs.get('gene_type', '')

            # 去掉版本号: ENSG00000000419.14 -> ENSG00000000419
            gene_id = gene_id_full.split('.')[0]

            # TSS 定义: strand='+' -> start, strand='-' -> end
            if strand == '+':
                tss = start  # 0-based
            else:
                tss = end - 1  # 0-based

            gene_coords[gene_id] = {
                'chr': chrom,
                'start': start,
                'end': end,
                'strand': strand,
                'tss': tss,
                'gene_name': gene_name,
                'gene_type': gene_type,
            }

    print(f"✅ 从 gencode 解析到 {len(gene_coords)} 个基因坐标")
    return gene_coords


# ==============================================================================
# 构造 TSS-centered 窗口
# ==============================================================================
def make_tss_window(
    tss: int, strand: str, window_size: int, chrom_len: int = None
) -> Tuple[int, int, int]:
    """
    以 TSS 为中心构造窗口。
    Returns:
        (win_start, win_end, tss_rel_pos)
    """
    half = window_size // 2
    if strand == '+':
        win_start = max(0, tss - half)
        win_end = win_start + window_size
    else:
        win_end = tss + half + 1
        win_start = win_end - window_size
        if win_start < 0:
            win_start = 0
            win_end = window_size

    # 边界修正
    if win_start < 0:
        win_start = 0
        win_end = window_size

    tss_rel_pos = tss - win_start
    return win_start, win_end, tss_rel_pos


# ==============================================================================
# 主逻辑
# ==============================================================================
def main():
    parser = argparse.ArgumentParser(description="基因互作数据准备")
    parser.add_argument("--gene-pairs", type=str, required=True,
                        help="KEGG gene_pairs.txt 路径")
    parser.add_argument("--gencode", type=str, required=True,
                        help="gencode GFF3 路径 (支持 .gz)")
    parser.add_argument("--output-dir", type=str, required=True,
                        help="输出目录")
    parser.add_argument("--window-size", type=int, default=8192,
                        help="TSS-centered 窗口大小 (默认 8192)")
    parser.add_argument("--seed", type=int, default=42,
                        help="随机种子")
    parser.add_argument("--train-ratio", type=float, default=0.70,
                        help="训练集比例")
    parser.add_argument("--val-ratio", type=float, default=0.15,
                        help="验证集比例")
    parser.add_argument("--gene-coords-cache", type=str, default=None,
                        help="基因坐标缓存 TSV (若存在则跳过 gencode 解析)")

    args = parser.parse_args()
    os.makedirs(args.output_dir, exist_ok=True)
    rng = random.Random(args.seed)

    # ---- 1. 加载基因坐标 ----
    coords_cache_path = args.gene_coords_cache or os.path.join(args.output_dir, "gene_coords.tsv")

    if os.path.exists(coords_cache_path):
        print(f"📦 从缓存加载基因坐标: {coords_cache_path}")
        coord_df = pd.read_csv(coords_cache_path, sep='\t')
        gene_coords = {}
        for _, row in coord_df.iterrows():
            gene_coords[row['gene_id']] = {
                'chr': row['chr'],
                'start': int(row['start']),
                'end': int(row['end']),
                'strand': row['strand'],
                'tss': int(row['tss']),
                'gene_name': row['gene_name'],
                'gene_type': row.get('gene_type', ''),
            }
        print(f"✅ 加载 {len(gene_coords)} 个基因坐标")
    else:
        print(f"📦 解析 gencode: {args.gencode}")
        gene_coords = parse_gencode_gene_coords(args.gencode)
        # 保存缓存
        coord_records = []
        for gid, info in gene_coords.items():
            coord_records.append({
                'gene_id': gid,
                'chr': info['chr'],
                'start': info['start'],
                'end': info['end'],
                'strand': info['strand'],
                'tss': info['tss'],
                'gene_name': info['gene_name'],
                'gene_type': info['gene_type'],
            })
        pd.DataFrame(coord_records).to_csv(coords_cache_path, sep='\t', index=False)
        print(f"✅ 基因坐标缓存已保存: {coords_cache_path}")

    # ---- 2. 加载基因对 ----
    print(f"📦 加载基因对: {args.gene_pairs}")
    pairs_raw = []
    with open(args.gene_pairs, 'r') as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            parts = line.split(',')
            if len(parts) >= 2:
                pairs_raw.append((parts[0].strip(), parts[1].strip()))

    print(f"✅ 原始基因对: {len(pairs_raw)}")

    # ---- 3. 匹配基因坐标 ----
    matched_pairs = []
    skipped_no_coord = 0
    skipped_same_gene = 0

    for gene_a, gene_b in pairs_raw:
        if gene_a == gene_b:
            skipped_same_gene += 1
            continue
        if gene_a not in gene_coords or gene_b not in gene_coords:
            skipped_no_coord += 1
            continue
        matched_pairs.append((gene_a, gene_b))

    print(f"✅ 匹配成功的基因对: {len(matched_pairs)}")
    print(f"   跳过: 同基因={skipped_same_gene}, 无坐标={skipped_no_coord}")

    # ---- 4. 构造正样本记录 ----
    positive_pair_set = set()
    positive_records = []

    for idx, (gene_a, gene_b) in enumerate(matched_pairs):
        coord_a = gene_coords[gene_a]
        coord_b = gene_coords[gene_b]

        win_a_start, win_a_end, tss_a_rel = make_tss_window(
            coord_a['tss'], coord_a['strand'], args.window_size
        )
        win_b_start, win_b_end, tss_b_rel = make_tss_window(
            coord_b['tss'], coord_b['strand'], args.window_size
        )

        record = {
            'pair_id': f"pos_{idx}",
            'gene_a': gene_a,
            'gene_b': gene_b,
            'gene_a_name': coord_a['gene_name'],
            'gene_b_name': coord_b['gene_name'],
            'chr_a': coord_a['chr'],
            'chr_b': coord_b['chr'],
            'strand_a': coord_a['strand'],
            'strand_b': coord_b['strand'],
            'tss_a': coord_a['tss'],
            'tss_b': coord_b['tss'],
            'win_a_start': win_a_start,
            'win_a_end': win_a_end,
            'tss_a_rel': tss_a_rel,
            'win_b_start': win_b_start,
            'win_b_end': win_b_end,
            'tss_b_rel': tss_b_rel,
            'label': 1,
        }
        positive_records.append(record)

        pair_key = (min(gene_a, gene_b), max(gene_a, gene_b))
        positive_pair_set.add(pair_key)

    print(f"✅ 正样本记录: {len(positive_records)}")

    all_gene_ids = list(set(
        [g for p in matched_pairs for g in p]
    ))
    print(f"   独立基因数: {len(all_gene_ids)}")

    # ---- 5. 划分 train/val/test (仅正样本) ----
    all_records = list(positive_records)
    rng.shuffle(all_records)

    n_total = len(all_records)
    n_train = int(n_total * args.train_ratio)
    n_val = int(n_total * args.val_ratio)

    train_records = all_records[:n_train]
    val_records = all_records[n_train:n_train + n_val]
    test_records = all_records[n_train + n_val:]

    # 保存 TSV
    columns = [
        'pair_id', 'gene_a', 'gene_b', 'gene_a_name', 'gene_b_name',
        'chr_a', 'chr_b', 'strand_a', 'strand_b',
        'tss_a', 'tss_b',
        'win_a_start', 'win_a_end', 'tss_a_rel',
        'win_b_start', 'win_b_end', 'tss_b_rel',
        'label',
    ]

    for split_name, records in [
        ('train', train_records),
        ('val', val_records),
        ('test', test_records),
    ]:
        df = pd.DataFrame(records, columns=columns)
        out_path = os.path.join(args.output_dir, f"{split_name}.tsv")
        df.to_csv(out_path, sep='\t', index=False)
        n_pos = (df['label'] == 1).sum()
        n_neg = (df['label'] == 0).sum()
        print(f"  {split_name}: {len(df)} 样本 (pos={n_pos}, neg={n_neg}) -> {out_path}")

    # ---- 6. 保存统计 ----
    stats = {
        'total_pairs_raw': len(pairs_raw),
        'matched_pairs': len(matched_pairs),
        'skipped_same_gene': skipped_same_gene,
        'skipped_no_coord': skipped_no_coord,
        'unique_genes': len(all_gene_ids),
        'total_samples': len(all_records),
        'window_size': args.window_size,
        'train_size': len(train_records),
        'val_size': len(val_records),
        'test_size': len(test_records),
        'seed': args.seed,
        'note': '仅正样本 (KEGG 通路内基因对)',
    }
    stats_path = os.path.join(args.output_dir, "dataset_stats.json")
    with open(stats_path, 'w') as f:
        json.dump(stats, f, indent=2)

    print(f"\n✅ 数据准备完成! 输出目录: {args.output_dir}")
    print(f"   总样本: {stats['total_samples']} (仅正样本)")
    print(f"   Train: {stats['train_size']}, Val: {stats['val_size']}, Test: {stats['test_size']}")


if __name__ == "__main__":
    main()
