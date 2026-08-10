#!/usr/bin/env python3
"""
预测单个基因对的互作关系
用法: python predict_gene_pair.py --gene-a ENSG00000114166 --gene-b ENSG00000124813
"""
import argparse
import gzip
import json
import os
import torch
import numpy as np
from transformers import AutoModel, AutoTokenizer
from pyfaidx import Fasta

WINDOW = 8192
SIGMA = 1024.0

def get_gene_coords(gene_ids, gencode_path):
    """从 gencode 获取基因坐标"""
    coords = {}
    with gzip.open(gencode_path, 'rt') as f:
        for line in f:
            if line.startswith('#') or '\tgene\t' not in line:
                continue
            parts = line.strip().split('\t')
            attrs = {}
            for a in parts[8].split(';'):
                if '=' in a:
                    k, v = a.split('=', 1)
                    attrs[k.strip()] = v.strip()
            gid = attrs.get('gene_id', '').split('.')[0]
            if gid in gene_ids:
                chrom = parts[0]
                start = int(parts[3]) - 1
                end = int(parts[4])
                strand = parts[6]
                tss = start if strand == '+' else end - 1
                half = WINDOW // 2
                if strand == '+':
                    win_start = max(0, tss - half)
                else:
                    win_start = max(0, tss - half + 1)
                win_end = win_start + WINDOW
                tss_rel = tss - win_start
                coords[gid] = {
                    'chr': chrom, 'start': start, 'end': end,
                    'strand': strand, 'tss': tss,
                    'win_start': win_start, 'win_end': win_end,
                    'tss_rel': tss_rel,
                    'name': attrs.get('gene_name', gid)
                }
    return coords

def gaussian_pooling(hidden_state, attention_mask, center, sigma):
    """Gaussian pooling"""
    B, L, D = hidden_state.shape
    device = hidden_state.device
    positions = torch.arange(L, device=device, dtype=torch.float32).unsqueeze(0).expand(B, -1)
    distances = positions - center.unsqueeze(-1).expand(-1, L).to(torch.float32)
    weights = torch.exp(-(distances ** 2) / (2.0 * sigma ** 2))
    mask = attention_mask.to(torch.float32)
    weights = weights * mask
    weights = weights / (weights.sum(dim=1, keepdim=True) + 1e-9)
    pooled = (hidden_state * weights.unsqueeze(-1)).sum(dim=1)
    return pooled

def extract_embedding(model, tokenizer, fasta, coord, device, dtype):
    """提取单个基因的 embedding"""
    chrom = coord['chr']
    if not chrom.startswith('chr'):
        chrom = 'chr' + chrom
    seq = fasta[chrom][coord['win_start']:coord['win_end']].seq.upper()

    enc = tokenizer(seq, max_length=WINDOW, padding="max_length", truncation=True, return_tensors="pt")
    input_ids = enc["input_ids"].to(device)
    attention_mask = enc["attention_mask"].to(device)
    tss_pos = torch.tensor([coord['tss_rel']], device=device)

    with torch.no_grad():
        with torch.autocast(device_type="cuda", dtype=dtype):
            out = model(input_ids=input_ids, attention_mask=attention_mask, output_hidden_states=True)
        H = out.hidden_states[-1]
        pooled = gaussian_pooling(H, attention_mask, tss_pos, SIGMA)
    return pooled.float().cpu().squeeze(0)

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--gene-a', required=True, help='Gene A Ensembl ID')
    parser.add_argument('--gene-b', required=True, help='Gene B Ensembl ID')
    parser.add_argument('--model-dir', default='outputs/kegg_clean_baseline', help='Model directory')
    parser.add_argument('--model-path', default=os.environ.get('GENOS_MODEL_PATH'), required=os.environ.get('GENOS_MODEL_PATH') is None)
    parser.add_argument('--fasta-path', default=os.environ.get('HG38_FASTA'), required=os.environ.get('HG38_FASTA') is None)
    parser.add_argument('--gencode', default=os.environ.get('GENCODE_GFF3'), required=os.environ.get('GENCODE_GFF3') is None)
    parser.add_argument('--interact-threshold', type=float, default=0.3, help='Interaction decision threshold')
    parser.add_argument('--direction-threshold', type=float, default=0.5, help='Activation/inhibition decision threshold')
    args = parser.parse_args()

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    dtype = torch.bfloat16

    # 获取基因坐标
    print(f'获取基因坐标: {args.gene_a}, {args.gene_b}')
    coords = get_gene_coords({args.gene_a, args.gene_b}, args.gencode)
    if args.gene_a not in coords or args.gene_b not in coords:
        print('❌ 基因坐标未找到')
        return

    ca = coords[args.gene_a]
    cb = coords[args.gene_b]
    print(f'  {args.gene_a} ({ca["name"]}): {ca["chr"]}:{ca["win_start"]}-{ca["win_end"]}')
    print(f'  {args.gene_b} ({cb["name"]}): {cb["chr"]}:{cb["win_start"]}-{cb["win_end"]}')

    # 加载模型
    print(f'加载 Genos-10B...')
    tokenizer = AutoTokenizer.from_pretrained(args.model_path, trust_remote_code=True, local_files_only=True)
    base_model = AutoModel.from_pretrained(args.model_path, trust_remote_code=True, torch_dtype=dtype, local_files_only=True).to(device)
    base_model.eval()

    # 提取 embedding
    print(f'提取 embedding...')
    fasta = Fasta(args.fasta_path, sequence_always_upper=True)
    emb_a = extract_embedding(base_model, tokenizer, fasta, coords[args.gene_a], device, dtype)
    emb_b = extract_embedding(base_model, tokenizer, fasta, coords[args.gene_b], device, dtype)
    fasta.close()

    combined = torch.cat([emb_a, emb_b]).unsqueeze(0)  # [1, 8192]
    print(f'  Embedding shape: {combined.shape}')

    # 加载归一化参数和分类模型
    norm_path = os.path.join(args.model_dir, 'norm_params.pt')
    model_path = os.path.join(args.model_dir, 'best_model.pt')

    if not os.path.exists(norm_path) or not os.path.exists(model_path):
        print(f'❌ 模型文件不存在: {args.model_dir}')
        return

    norm = torch.load(norm_path)
    mean, std = norm['mean'], norm['std']
    combined_norm = (combined - mean) / std

    # 加载分类模型 (多任务架构)
    import torch.nn as nn
    from typing import Tuple

    class GeneInteractionMultiTask(nn.Module):
        def __init__(self, input_dim=8192, hidden_dim=2048, dropout=0.3):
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

        def forward(self, x):
            shared_feat = self.shared(x)
            interact_logits = self.interact_head(shared_feat).squeeze(-1)
            direction_logits = self.direction_head(shared_feat).squeeze(-1)
            return interact_logits, direction_logits

    model = GeneInteractionMultiTask()
    model.load_state_dict(torch.load(model_path, map_location=device))
    model.to(device)
    model.eval()

    # 预测
    with torch.no_grad():
        interact_logits, direction_logits = model(combined_norm.to(device))
        interact_prob = torch.sigmoid(interact_logits).item()
        direction_prob = torch.sigmoid(direction_logits).item()

    name_a = coords[args.gene_a]["name"]
    name_b = coords[args.gene_b]["name"]
    interact_result = "有互作" if interact_prob >= args.interact_threshold else "无互作"
    interact_conf = "高" if abs(interact_prob - args.interact_threshold) > 0.3 else "中" if abs(interact_prob - args.interact_threshold) > 0.15 else "低"
    direction_result = "activation (激活)" if direction_prob >= args.direction_threshold else "inhibition (抑制)"
    direction_conf = "高" if abs(direction_prob - args.direction_threshold) > 0.3 else "中" if abs(direction_prob - args.direction_threshold) > 0.15 else "低"
    pred_label = "no_interaction" if interact_prob < args.interact_threshold else ("activation" if direction_prob >= args.direction_threshold else "inhibition")

    print(f'')
    print(f'=== 预测结果 ===')
    print(f'基因 A: {name_a} ({args.gene_a})')
    print(f'基因 B: {name_b} ({args.gene_b})')
    print(f'')
    print(f'--- 互作检测 ---')
    print(f'互作概率: {interact_prob:.4f}')
    print(f'预测结果: {interact_result} (阈值={args.interact_threshold})')
    print(f'置信度: {interact_conf}')
    print(f'最终标签: {pred_label}')
    print(f'')
    print(f'--- 方向预测 ---')
    print(f'激活概率: {direction_prob:.4f}')
    print(f'预测方向: {direction_result} (阈值={args.direction_threshold})')
    print(f'置信度: {direction_conf}')

if __name__ == '__main__':
    main()
