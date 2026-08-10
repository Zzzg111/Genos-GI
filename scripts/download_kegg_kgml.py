#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
================================================================================
KEGG KGML 批量下载 + 关系解析 + Gene Symbol -> Ensembl 映射
================================================================================
功能:
1. 并发下载所有人类通路 KGML (XML)
2. 解析每个 KGML 中的 gene-gene 关系 (含关系类型)
3. 从 KGML graphics name 提取 gene symbol
4. 通过 Ensembl REST API 批量映射 symbol -> Ensembl gene ID
5. 输出结构化的基因对 + 关系类型 TSV

用法:
    python download_kegg_kgml.py \
        --output-dir ../data/kegg_kgml \
        --workers 16

输出:
    {output_dir}/kgml/                    # 原始 KGML XML 文件
    {output_dir}/symbol2ensembl.tsv       # Gene Symbol -> Ensembl 映射
    {output_dir}/kegg_relations.tsv       # 最终: 基因对 + 关系类型
    {output_dir}/download_stats.json      # 统计信息
================================================================================
"""
from __future__ import annotations
import argparse
import json
import os
import sys
import time
import xml.etree.ElementTree as ET
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Dict, List, Tuple, Set

import requests
from tqdm import tqdm

KEGG_API = "https://rest.kegg.jp"
ENSEMBL_API = "https://rest.ensembl.org"


# ==============================================================================
# Step 1: 获取人类通路列表
# ==============================================================================
def get_human_pathways() -> List[Tuple[str, str]]:
    url = f"{KEGG_API}/list/pathway/hsa"
    resp = requests.get(url, timeout=30)
    resp.raise_for_status()
    pathways = []
    for line in resp.text.strip().split('\n'):
        if not line.strip():
            continue
        parts = line.split('\t')
        pid = parts[0].replace('path:', '')
        title = parts[1] if len(parts) > 1 else ''
        pathways.append((pid, title))
    return pathways


# ==============================================================================
# Step 2: 并发下载 KGML
# ==============================================================================
def download_one_kgml(pathway_id: str, output_dir: str, max_retries: int = 3) -> Tuple[str, bool, str]:
    out_path = os.path.join(output_dir, f"{pathway_id}.xml")
    if os.path.exists(out_path) and os.path.getsize(out_path) > 100:
        return pathway_id, True, "cached"

    url = f"{KEGG_API}/get/{pathway_id}/kgml"
    for attempt in range(max_retries):
        try:
            resp = requests.get(url, timeout=60)
            if resp.status_code in (403, 429):
                time.sleep(2 * (attempt + 1))
                continue
            resp.raise_for_status()
            if len(resp.text) < 50:
                time.sleep(1)
                continue
            with open(out_path, 'w') as f:
                f.write(resp.text)
            return pathway_id, True, f"{len(resp.text)} bytes"
        except Exception as e:
            if attempt < max_retries - 1:
                time.sleep(1 * (attempt + 1))
            else:
                return pathway_id, False, str(e)
    return pathway_id, False, "max retries exceeded"


def download_all_kgml(pathways: List[Tuple[str, str]], output_dir: str, workers: int = 16) -> Dict:
    os.makedirs(output_dir, exist_ok=True)
    results = {"success": 0, "failed": 0, "cached": 0, "failed_ids": []}

    with ThreadPoolExecutor(max_workers=workers) as executor:
        futures = {
            executor.submit(download_one_kgml, pid, output_dir): pid
            for pid, _ in pathways
        }
        pbar = tqdm(as_completed(futures), total=len(futures), desc="Downloading KGML")
        for future in pbar:
            pid, success, msg = future.result()
            if success:
                if msg == "cached":
                    results["cached"] += 1
                else:
                    results["success"] += 1
            else:
                results["failed"] += 1
                results["failed_ids"].append(pid)
            pbar.set_postfix(ok=results["success"]+results["cached"], fail=results["failed"])

    return results


# ==============================================================================
# Step 3: 解析 KGML 提取关系 + gene symbol
# ==============================================================================
def parse_one_kgml(xml_path: str) -> Tuple[List[Dict], Dict[str, str]]:
    """
    解析单个 KGML 文件。
    Returns:
        relations: [{pathway_id, entry_id_a, entry_id_b, gene_symbol_a, gene_symbol_b,
                     kegg_gene_a, kegg_gene_b, relation_type, primary_subtype, subtypes}, ...]
        entry_symbols: {entry_id: gene_symbol}  (KGML entry id -> 第一个 gene symbol)
    """
    try:
        tree = ET.parse(xml_path)
    except ET.ParseError:
        return [], {}

    root = tree.getroot()
    pathway_id = root.get('number', '')
    pathway_name = root.get('title', '')

    # 构建 entry_id -> {gene_ids, gene_symbol}
    entry_info = {}  # entry_id -> {kegg_ids: [...], symbol: str}
    for entry in root.findall('entry'):
        if entry.get('type') != 'gene':
            continue
        eid = entry.get('id')
        names = entry.get('name', '').split()
        kegg_ids = [n for n in names if n.startswith('hsa:')]

        # 从 graphics name 提取第一个 gene symbol
        gfx = entry.find('graphics')
        symbol = ''
        if gfx is not None:
            raw_name = gfx.get('name', '')
            # graphics name 格式: "MTOR, FRAP, FRAP1, ..."
            symbol = raw_name.split(',')[0].strip().split('...')[0].strip()

        if kegg_ids:
            entry_info[eid] = {
                'kegg_ids': kegg_ids,
                'symbol': symbol,
            }

    # 解析 relation
    relations = []
    for rel in root.findall('relation'):
        e1 = rel.get('entry1')
        e2 = rel.get('entry2')
        rel_type = rel.get('type', '')

        if e1 not in entry_info or e2 not in entry_info:
            continue

        # 只保留 PPrel (protein-protein)
        if rel_type != 'PPrel':
            continue

        subtypes = []
        for subtype in rel.findall('subtype'):
            st_name = subtype.get('name', '')
            st_value = subtype.get('value', '')
            subtypes.append(f"{st_name}:{st_value}")

        if not subtypes:
            continue

        info_a = entry_info[e1]
        info_b = entry_info[e2]

        # 展开多基因 entry (如 "hsa:1977 hsa:253314 hsa:9470")
        for ka in info_a['kegg_ids']:
            for kb in info_b['kegg_ids']:
                if ka == kb:
                    continue
                relations.append({
                    'pathway_id': f"hsa{pathway_id}",
                    'pathway_name': pathway_name,
                    'entry_id_a': e1,
                    'entry_id_b': e2,
                    'kegg_gene_a': ka,
                    'kegg_gene_b': kb,
                    'gene_symbol_a': info_a['symbol'],
                    'gene_symbol_b': info_b['symbol'],
                    'relation_type': rel_type,
                    'primary_subtype': subtypes[0].split(':')[0],
                    'subtypes': '|'.join(subtypes),
                })

    # 返回 entry_id -> symbol 映射
    entry_symbols = {eid: info['symbol'] for eid, info in entry_info.items() if info['symbol']}
    return relations, entry_symbols


def parse_all_kgml(kgml_dir: str) -> Tuple[List[Dict], Dict[str, str]]:
    """解析所有 KGML，返回 (关系列表, 全局 entry_id->symbol 映射)"""
    all_relations = []
    all_symbols = {}  # kegg_gene_id -> symbol (全局去重)
    xml_files = sorted(Path(kgml_dir).glob("hsa*.xml"))
    print(f"📦 解析 {len(xml_files)} 个 KGML 文件...")

    for xf in tqdm(xml_files, desc="Parsing KGML"):
        rels, syms = parse_one_kgml(str(xf))
        all_relations.extend(rels)
        # 合并 symbol 映射 (用 entry_id 对应的 kegg_gene_id 作为 key)
        # 但这里我们直接从 relation 中提取 symbol

    # 从关系中构建 kegg_gene -> symbol 映射
    for rel in all_relations:
        ga = rel['kegg_gene_a']
        gb = rel['kegg_gene_b']
        sa = rel['gene_symbol_a']
        sb = rel['gene_symbol_b']
        if sa and ga not in all_symbols:
            all_symbols[ga] = sa
        if sb and gb not in all_symbols:
            all_symbols[gb] = sb

    print(f"✅ 解析得到 {len(all_relations)} 条关系, {len(all_symbols)} 个基因 symbol")
    return all_relations, all_symbols


# ==============================================================================
# Step 4: Gene Symbol -> Ensembl 映射 (Ensembl REST API)
# ==============================================================================
def batch_symbol_to_ensembl(
    symbols: List[str], species: str = "human", workers: int = 8
) -> Dict[str, str]:
    """
    通过 Ensembl REST API 批量将 gene symbol 映射到 Ensembl gene ID。
    使用 POST /lookup/symbol/{species} 批量查询。
    Returns: {symbol: ensembl_id, ...}
    """
    print(f"📦 通过 Ensembl API 映射 {len(symbols)} 个 gene symbol -> Ensembl...")

    mapping = {}

    def lookup_batch(batch_symbols):
        """POST 批量查询"""
        url = f"{ENSEMBL_API}/lookup/symbol/{species}"
        headers = {"Content-Type": "application/json", "Accept": "application/json"}
        payload = {"symbols": batch_symbols}
        try:
            resp = requests.post(url, json=payload, headers=headers, timeout=60)
            if resp.status_code == 200:
                data = resp.json()
                result = {}
                for sym, info in data.items():
                    if info and isinstance(info, dict) and 'id' in info:
                        result[sym.upper()] = info['id']
                return result
            else:
                return {}
        except Exception:
            return {}

    # 分批查询 (Ensembl POST 支持最多 1000 个)
    batch_size = 1000
    batches = [symbols[i:i+batch_size] for i in range(0, len(symbols), batch_size)]

    with ThreadPoolExecutor(max_workers=workers) as executor:
        futures = {executor.submit(lookup_batch, b): i for i, b in enumerate(batches)}
        pbar = tqdm(as_completed(futures), total=len(futures), desc="Ensembl symbol lookup")
        for future in pbar:
            result = future.result()
            mapping.update(result)
            pbar.set_postfix(mapped=len(mapping))

    print(f"✅ 映射到 {len(mapping)} 个 Ensembl gene ID")
    return mapping


# ==============================================================================
# 主逻辑
# ==============================================================================
def main():
    parser = argparse.ArgumentParser(description="KEGG KGML 下载与关系解析")
    parser.add_argument("--output-dir", type=str, required=True)
    parser.add_argument("--workers", type=int, default=16)
    parser.add_argument("--skip-download", action="store_true")
    parser.add_argument("--skip-mapping", action="store_true")

    args = parser.parse_args()
    os.makedirs(args.output_dir, exist_ok=True)
    kgml_dir = os.path.join(args.output_dir, "kgml")

    # ---- 1. 获取通路列表 ----
    pathways_path = os.path.join(args.output_dir, "pathway_list.tsv")
    if os.path.exists(pathways_path) and args.skip_download:
        import pandas as pd
        df = pd.read_csv(pathways_path, sep='\t')
        pathways = list(zip(df['pathway_id'], df['title']))
        print(f"📦 从缓存加载 {len(pathways)} 个通路")
    else:
        print("📦 获取人类通路列表...")
        pathways = get_human_pathways()
        print(f"✅ 共 {len(pathways)} 个人类通路")
        import pandas as pd
        pd.DataFrame(pathways, columns=['pathway_id', 'title']).to_csv(pathways_path, sep='\t', index=False)

    # ---- 2. 下载 KGML ----
    if not args.skip_download:
        print(f"\n📦 并发下载 KGML (workers={args.workers})...")
        dl_stats = download_all_kgml(pathways, kgml_dir, workers=args.workers)
        print(f"   成功: {dl_stats['success']}, 缓存: {dl_stats['cached']}, 失败: {dl_stats['failed']}")

    # ---- 3. 解析关系 ----
    print(f"\n📦 解析 KGML 关系...")
    all_relations, all_symbols = parse_all_kgml(kgml_dir)
    if not all_relations:
        print("❌ 未解析到任何关系!")
        return

    import pandas as pd
    df_rel = pd.DataFrame(all_relations)
    print(f"   原始关系数: {len(df_rel)}")

    # 按基因对去重
    df_rel_dedup = df_rel.drop_duplicates(
        subset=['kegg_gene_a', 'kegg_gene_b'], keep='first'
    )
    print(f"   去重后 (按基因对): {len(df_rel_dedup)}")

    # 统计关系类型
    print(f"\n📊 关系类型分布:")
    for st, count in df_rel_dedup['primary_subtype'].value_counts().items():
        print(f"   {st:30s}: {count}")

    # ---- 4. Symbol -> Ensembl 映射 ----
    if not args.skip_mapping:
        # 收集所有出现在去重关系中的 symbol
        symbols_in_relations = set()
        for _, row in df_rel_dedup.iterrows():
            sa = row['gene_symbol_a']
            sb = row['gene_symbol_b']
            if sa:
                symbols_in_relations.add(sa.split(',')[0].strip())
            if sb:
                symbols_in_relations.add(sb.split(',')[0].strip())

        symbols_list = sorted(symbols_in_relations)
        print(f"\n   需要映射的 gene symbol: {len(symbols_list)}")

        symbol2ensembl = batch_symbol_to_ensembl(symbols_list, workers=args.workers)

        # 保存映射
        sym2ens_path = os.path.join(args.output_dir, "symbol2ensembl.tsv")
        pd.DataFrame(
            list(symbol2ensembl.items()), columns=['gene_symbol', 'ensembl_gene_id']
        ).to_csv(sym2ens_path, sep='\t', index=False)
    else:
        # 加载已有映射
        sym2ens_path = os.path.join(args.output_dir, "symbol2ensembl.tsv")
        df_sym = pd.read_csv(sym2ens_path, sep='\t')
        symbol2ensembl = dict(zip(df_sym['gene_symbol'].str.upper(), df_sym['ensembl_gene_id']))

    # ---- 5. 构建最终输出 ----
    final_records = []
    unmapped = 0
    for _, row in df_rel_dedup.iterrows():
        sa = row['gene_symbol_a'].split(',')[0].strip().upper() if row['gene_symbol_a'] else ''
        sb = row['gene_symbol_b'].split(',')[0].strip().upper() if row['gene_symbol_b'] else ''

        ens_a = symbol2ensembl.get(sa, '')
        ens_b = symbol2ensembl.get(sb, '')

        if not ens_a or not ens_b:
            unmapped += 1
            continue

        final_records.append({
            'ensembl_gene_a': ens_a,
            'ensembl_gene_b': ens_b,
            'gene_symbol_a': row['gene_symbol_a'],
            'gene_symbol_b': row['gene_symbol_b'],
            'kegg_gene_a': row['kegg_gene_a'],
            'kegg_gene_b': row['kegg_gene_b'],
            'relation_type': row['relation_type'],
            'primary_subtype': row['primary_subtype'],
            'subtypes': row['subtypes'],
            'pathway_id': row['pathway_id'],
            'pathway_name': row['pathway_name'],
        })

    df_final = pd.DataFrame(final_records)
    if len(df_final) > 0:
        df_final = df_final.drop_duplicates(subset=['ensembl_gene_a', 'ensembl_gene_b'], keep='first')

    output_path = os.path.join(args.output_dir, "kegg_relations.tsv")
    df_final.to_csv(output_path, sep='\t', index=False)
    print(f"\n✅ 最终输出: {len(df_final)} 条基因对关系 -> {output_path}")
    print(f"   未映射: {unmapped} 条")

    if len(df_final) > 0:
        print(f"\n📊 最终关系类型分布:")
        for st, count in df_final['primary_subtype'].value_counts().items():
            print(f"   {st:30s}: {count}")

    # 保存统计
    stats = {
        'total_pathways': len(pathways),
        'total_raw_relations': len(df_rel),
        'dedup_by_gene_pair': len(df_rel_dedup),
        'final_records': len(df_final),
        'unmapped_pairs': unmapped,
        'unique_symbols': len(all_symbols),
        'mapped_symbols': len(symbol2ensembl),
        'relation_type_distribution': df_final['primary_subtype'].value_counts().to_dict() if len(df_final) > 0 else {},
    }
    with open(os.path.join(args.output_dir, "download_stats.json"), 'w') as f:
        json.dump(stats, f, indent=2, ensure_ascii=False)

    print(f"\n✅ 完成!")


if __name__ == "__main__":
    main()
