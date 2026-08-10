#!/usr/bin/env python3
"""Build strict external causal and TF-target benchmarks for Genos-GI.

This script is intentionally conservative: database records that cannot be
mapped to unique GENCODE protein-coding genes, have ambiguous signs, conflict
with KEGG labels, or lack evidence are excluded from main benchmark sets and
recorded in funnel/conflict tables.
"""
from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import math
import time
from dataclasses import dataclass
from pathlib import Path
import os
from typing import Iterable
from urllib.parse import urlencode

import numpy as np
import pandas as pd
import requests
import torch
from pyfaidx import Fasta


SEED_DEFAULT = 20260804
WINDOW = 8192
OMNIPATH_URL = "https://omnipathdb.org/interactions"
TRRUST_URL = "https://www.grnpedia.org/trrust/data/trrust_rawdata.human.tsv"
COLLECTRI_URL = "https://rescued.omnipathdb.org/CollecTRI.csv"
SIGNOR_RELEASE_URL = "https://signor.uniroma2.it/releases/Jul2026_release.txt"
SIGNOR_LATEST_URL = "https://signor.uniroma2.it/releases/getLatestRelease.php"
SIGNOR_HUMAN_API_URL = "https://signor.uniroma2.it/API/getHumanData.php"


STRICT_COLUMNS = [
    "pair_id",
    "resource",
    "source_symbol",
    "target_symbol",
    "source_ensembl",
    "target_ensembl",
    "true_label",
    "label",
    "evidence_count",
    "references",
    "source_database",
    "directed_key",
    "canonical_key",
    "relation_type",
    "benchmark_layer",
]

GENOS_TSV_EXTRA_COLUMNS = [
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
]


def normalize_symbol(value: object) -> str:
    if value is None or (isinstance(value, float) and math.isnan(value)):
        return ""
    text = str(value).strip().upper()
    return text.replace(" ", "")


def canonical_key(a: object, b: object) -> str:
    left = normalize_symbol(a)
    right = normalize_symbol(b)
    return "||".join(sorted([left, right]))


def directed_key(a: object, b: object) -> str:
    return f"{normalize_symbol(a)}->{normalize_symbol(b)}"


def sign_from_text(value: object) -> str:
    text = str(value).strip().lower()
    positive = {
        "activation",
        "activates",
        "activate",
        "up",
        "up-regulates",
        "upregulates",
        "up-regulate",
        "upregulate",
        "positive",
        "stimulation",
        "stimulates",
        "stimulate",
        "increase",
        "increases",
        "receptor activation",
    }
    negative = {
        "repression",
        "inhibition",
        "inhibits",
        "inhibit",
        "down",
        "down-regulates",
        "downregulates",
        "down-regulate",
        "downregulate",
        "negative",
        "represses",
        "repress",
        "decrease",
        "decreases",
    }
    if text in positive or any(tok in text for tok in ["up-regulat", "stimulat", "activat"]):
        return "activation"
    if text in negative or any(tok in text for tok in ["down-regulat", "inhibit", "repress"]):
        return "inhibition"
    return ""


def label_from_sign(sign: str) -> int:
    if sign == "activation":
        return 1
    if sign == "inhibition":
        return 0
    return -9


def safe_bool(value: object) -> bool:
    text = str(value).strip().lower()
    return text in {"true", "1", "yes", "y", "t"}


def signor_entity_is_gene_product(value: object) -> bool:
    text = str(value).strip().lower().replace(" ", "")
    return text in {"protein", "gene"}


def signor_tax_is_human(value: object) -> bool:
    text = str(value).strip().lower()
    return any(token in text for token in ["9606", "human", "homo sapiens"])


def count_refs(value: object) -> int:
    if value is None or (isinstance(value, float) and math.isnan(value)):
        return 0
    text = str(value).strip()
    if not text:
        return 0
    pieces = [p for p in text.replace(",", ";").replace("|", ";").split(";") if p.strip()]
    return len(pieces)


def file_sha256(path: Path) -> str:
    if not path.exists():
        return ""
    h = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def read_any_table(path: Path) -> pd.DataFrame:
    if path.suffix.lower() in {".tsv", ".tab", ".txt"}:
        return pd.read_csv(path, sep="\t", dtype=str, low_memory=False)
    return pd.read_csv(path, dtype=str, low_memory=False)


def validate_tsv(path: Path, required_columns: Iterable[str]) -> tuple[bool, int, str]:
    if not path.exists() or path.stat().st_size == 0:
        return False, 0, "file_missing_or_empty"
    try:
        df = pd.read_csv(path, sep="\t", dtype=str, low_memory=False)
    except Exception as exc:  # noqa: BLE001
        return False, 0, f"parse_failed={exc!r}"
    missing = [col for col in required_columns if col not in df.columns]
    if missing:
        return False, len(df), f"missing_columns={missing}"
    return True, len(df), "ok"


def pick_col(df: pd.DataFrame, candidates: Iterable[str]) -> str | None:
    normalized = {c.lower().replace(" ", "").replace("_", "").replace("-", ""): c for c in df.columns}
    for candidate in candidates:
        key = candidate.lower().replace(" ", "").replace("_", "").replace("-", "")
        if key in normalized:
            return normalized[key]
    return None


@dataclass
class ResourceStatus:
    resource: str
    status: str
    url: str = ""
    raw_path: str = ""
    raw_rows: int = 0
    strict_rows: int = 0
    message: str = ""

    def to_dict(self) -> dict:
        return {
            "resource": self.resource,
            "status": self.status,
            "url": self.url,
            "raw_path": self.raw_path,
            "raw_rows": self.raw_rows,
            "strict_rows": self.strict_rows,
            "message": self.message,
            "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
        }


def load_gene_maps(coords_path: Path) -> tuple[pd.DataFrame, dict[str, str], dict[str, dict]]:
    coords = pd.read_csv(coords_path, sep="\t", dtype=str)
    for col in ["start", "end", "tss"]:
        coords[col] = pd.to_numeric(coords[col], errors="coerce").astype("Int64")
    protein = coords[coords["gene_type"].eq("protein_coding")].copy()
    counts = protein["gene_name"].map(normalize_symbol).value_counts()
    unique_symbols = {s for s, n in counts.items() if s and n == 1}
    protein["symbol_upper"] = protein["gene_name"].map(normalize_symbol)
    unique = protein[protein["symbol_upper"].isin(unique_symbols)].copy()
    symbol_to_ensg = unique.set_index("symbol_upper")["gene_id"].to_dict()
    coord_by_ensg = coords.set_index("gene_id").to_dict("index")
    return coords, symbol_to_ensg, coord_by_ensg


def make_window(coord: dict, window_size: int = WINDOW) -> tuple[int, int, int]:
    tss = int(coord["tss"])
    strand = str(coord["strand"])
    half = window_size // 2
    if strand == "+":
        start = max(0, tss - half)
        end = start + window_size
    else:
        end = tss + half + 1
        start = end - window_size
        if start < 0:
            start = 0
            end = window_size
    return int(start), int(end), int(tss - start)


def add_genos_tsv_columns(df: pd.DataFrame, coord_by_ensg: dict[str, dict]) -> pd.DataFrame:
    rows = []
    for i, row in df.reset_index(drop=True).iterrows():
        a = str(row["source_ensembl"])
        b = str(row["target_ensembl"])
        ca = coord_by_ensg.get(a)
        cb = coord_by_ensg.get(b)
        if ca is None or cb is None:
            continue
        wa0, wa1, ra = make_window(ca)
        wb0, wb1, rb = make_window(cb)
        out = row.to_dict()
        out.update(
            {
                "pair_id": row.get("pair_id") or f"{row['resource']}_{i:07d}_{a}_{b}",
                "gene_a": a,
                "gene_b": b,
                "gene_a_name": ca.get("gene_name", row.get("source_symbol", "")),
                "gene_b_name": cb.get("gene_name", row.get("target_symbol", "")),
                "chr_a": ca["chr"],
                "chr_b": cb["chr"],
                "strand_a": ca["strand"],
                "strand_b": cb["strand"],
                "tss_a": int(ca["tss"]),
                "tss_b": int(cb["tss"]),
                "win_a_start": wa0,
                "win_a_end": wa1,
                "tss_a_rel": ra,
                "win_b_start": wb0,
                "win_b_end": wb1,
                "tss_b_rel": rb,
            }
        )
        rows.append(out)
    return pd.DataFrame(rows)


def load_kegg_exclusion(
    embedding_dir: Path,
    coords: pd.DataFrame,
    out_path: Path,
) -> tuple[pd.DataFrame, set[str], set[str], set[str], set[str]]:
    id_to_symbol = coords.drop_duplicates("gene_id").set_index("gene_id")["gene_name"].to_dict()
    records = []
    for split in ["train", "val", "test"]:
        path = embedding_dir / split / "embeddings_merged.pt"
        if not path.exists():
            continue
        data = torch.load(path, map_location="cpu", weights_only=False)
        for d in data:
            source = str(d.get("gene_a", ""))
            target = str(d.get("gene_b", ""))
            source_symbol = normalize_symbol(id_to_symbol.get(source, d.get("gene_a_name", "")))
            target_symbol = normalize_symbol(id_to_symbol.get(target, d.get("gene_b_name", "")))
            label = int(d.get("label", -9))
            if label == 1:
                true_label = "activation"
            elif label == 0:
                true_label = "inhibition"
            elif label == -1:
                true_label = "no_interaction"
            else:
                true_label = f"unknown_{label}"
            records.append(
                {
                    "split": split,
                    "source_ensembl": source,
                    "target_ensembl": target,
                    "source_symbol": source_symbol,
                    "target_symbol": target_symbol,
                    "label": label,
                    "true_label": true_label,
                    "directed_key": directed_key(source_symbol, target_symbol),
                    "canonical_key": canonical_key(source_symbol, target_symbol),
                    "ensembl_directed_key": f"{source}->{target}",
                    "ensembl_canonical_key": "||".join(sorted([source, target])),
                }
            )
    kegg = pd.DataFrame(records)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    kegg.to_csv(out_path, sep="\t", index=False)
    all_canonical = set(kegg["canonical_key"]) if not kegg.empty else set()
    pos_canonical = set(kegg.loc[kegg["label"].isin([0, 1]), "canonical_key"]) if not kegg.empty else set()
    neg_canonical = set(kegg.loc[kegg["label"].eq(-1), "canonical_key"]) if not kegg.empty else set()
    directed = set(kegg["directed_key"]) if not kegg.empty else set()
    return kegg, all_canonical, pos_canonical, neg_canonical, directed


def map_and_screen(
    raw: pd.DataFrame,
    resource: str,
    symbol_to_ensg: dict[str, str],
    kegg_all: set[str],
    kegg_neg: set[str],
    benchmark_layer: str,
) -> tuple[pd.DataFrame, pd.DataFrame, list[dict]]:
    funnel: list[dict] = []

    def step(name: str, df: pd.DataFrame) -> pd.DataFrame:
        funnel.append({"resource": resource, "step": name, "rows": int(len(df))})
        return df

    df = step("raw_signed_records", raw.copy())
    if df.empty:
        return empty_strict(), pd.DataFrame(), funnel

    for col in ["source_symbol", "target_symbol"]:
        df[col] = df[col].map(normalize_symbol)
    df["sign"] = df["sign"].fillna("").map(sign_from_text)
    df = step("activation_or_inhibition", df[df["sign"].isin(["activation", "inhibition"])].copy())
    df = step("non_self_loop", df[df["source_symbol"].ne(df["target_symbol"])].copy())
    df["evidence_count"] = pd.to_numeric(df.get("evidence_count", 0), errors="coerce").fillna(0).astype(int)
    df["references"] = df.get("references", pd.Series([""] * len(df))).fillna("").astype(str)
    if "has_reference" in df.columns:
        df = step("has_literature_evidence", df[df["has_reference"].astype(bool)].copy())
    else:
        df = step("has_literature_evidence", df[(df["evidence_count"] > 0) | df["references"].ne("")].copy())
    df["source_ensembl"] = df["source_symbol"].map(symbol_to_ensg).fillna("")
    df["target_ensembl"] = df["target_symbol"].map(symbol_to_ensg).fillna("")
    df = step("unique_gencode_protein_coding_mapped", df[df["source_ensembl"].ne("") & df["target_ensembl"].ne("")].copy())
    df["directed_key"] = [directed_key(a, b) for a, b in zip(df["source_symbol"], df["target_symbol"])]
    df["canonical_key"] = [canonical_key(a, b) for a, b in zip(df["source_symbol"], df["target_symbol"])]

    grouped = (
        df.groupby(["source_symbol", "target_symbol", "source_ensembl", "target_ensembl"], dropna=False)
        .agg(
            signs=("sign", lambda x: ";".join(sorted(set(x)))),
            evidence_count=("evidence_count", "sum"),
            references=("references", lambda x: ";".join(sorted({v for v in x.astype(str) if v}))[:2000]),
            source_database=("source_database", lambda x: ";".join(sorted({v for v in x.astype(str) if v}))[:1000]),
            relation_type=("relation_type", lambda x: ";".join(sorted({v for v in x.astype(str) if v}))[:1000]),
            raw_records=("sign", "size"),
            canonical_key=("canonical_key", "first"),
            directed_key=("directed_key", "first"),
        )
        .reset_index()
    )
    conflicts = grouped[grouped["signs"].str.contains(";")].copy()
    conflicts["resource"] = resource
    conflicts["conflict_type"] = "external_sign_conflict"
    grouped = step("remove_external_sign_conflict", grouped[~grouped["signs"].str.contains(";")].copy())
    grouped = grouped.rename(columns={"signs": "true_label"})
    grouped["label"] = grouped["true_label"].map(label_from_sign)

    kegg_overlap = grouped[grouped["canonical_key"].isin(kegg_all)].copy()
    if not kegg_overlap.empty:
        kegg_overlap["resource"] = resource
        kegg_overlap["conflict_type"] = np.where(
            kegg_overlap["canonical_key"].isin(kegg_neg),
            "external_positive_vs_kegg_hard_negative_or_labeled_overlap",
            "external_positive_vs_kegg_positive_overlap",
        )
        conflicts = pd.concat([conflicts, kegg_overlap], ignore_index=True, sort=False)
    grouped = step("exclude_any_kegg_train_val_test_canonical_overlap", grouped[~grouped["canonical_key"].isin(kegg_all)].copy())
    grouped["resource"] = resource
    grouped["benchmark_layer"] = benchmark_layer
    grouped["pair_id"] = [
        f"{resource}_{i:07d}_{src}_{tgt}"
        for i, (src, tgt) in enumerate(zip(grouped["source_ensembl"], grouped["target_ensembl"]))
    ]
    cols = [c for c in STRICT_COLUMNS if c in grouped.columns]
    grouped = grouped[cols + [c for c in grouped.columns if c not in cols]].copy()
    return grouped, conflicts, funnel


def empty_strict() -> pd.DataFrame:
    return pd.DataFrame(columns=STRICT_COLUMNS)


def empty_genos_tsv(extra_columns: Iterable[str] | None = None) -> pd.DataFrame:
    columns = list(dict.fromkeys(STRICT_COLUMNS + GENOS_TSV_EXTRA_COLUMNS + list(extra_columns or [])))
    return pd.DataFrame(columns=columns)


def trrust_records(path: Path) -> tuple[pd.DataFrame, ResourceStatus]:
    if not path.exists():
        return pd.DataFrame(), ResourceStatus("TRRUST", "missing", TRRUST_URL, str(path), message="TRRUST raw file not found.")
    raw = pd.read_csv(path, sep="\t", header=None, names=["source", "target", "mode", "pmid"], dtype=str)
    out = pd.DataFrame(
        {
            "source_symbol": raw["source"],
            "target_symbol": raw["target"],
            "sign": raw["mode"].map(sign_from_text),
            "evidence_count": raw["pmid"].map(count_refs),
            "references": raw["pmid"].fillna(""),
            "source_database": "TRRUST",
            "relation_type": "tf_target_regulation",
        }
    )
    return out, ResourceStatus("TRRUST", "ok_from_cache", TRRUST_URL, str(path), len(raw), 0)


def collectri_records(path: Path) -> tuple[pd.DataFrame, ResourceStatus]:
    if not path.exists():
        return pd.DataFrame(), ResourceStatus("CollecTRI", "missing", COLLECTRI_URL, str(path), message="CollecTRI raw file not found.")
    raw = pd.read_csv(path, dtype=str, low_memory=False)
    weight = pd.to_numeric(raw.get("weight", pd.Series([np.nan] * len(raw))), errors="coerce")
    sign = np.where(weight > 0, "activation", np.where(weight < 0, "inhibition", ""))
    refs = raw.get("PMID", pd.Series([""] * len(raw))).fillna("").astype(str)
    out = pd.DataFrame(
        {
            "source_symbol": raw["source"],
            "target_symbol": raw["target"],
            "sign": sign,
            "evidence_count": refs.map(count_refs),
            "references": refs,
            "source_database": raw.get("resources", pd.Series(["CollecTRI"] * len(raw))).fillna("CollecTRI"),
            "relation_type": "tf_target_regulation",
        }
    )
    return out, ResourceStatus("CollecTRI", "ok_from_cache", COLLECTRI_URL, str(path), len(raw), 0)


def download_omnipath(raw_path: Path, timeout: int) -> ResourceStatus:
    params = {
        "datasets": "omnipath,pathwayextra,kinaseextra",
        "organisms": "9606",
        "format": "tsv",
        "genesymbols": "1",
        "fields": "sources,references,curation_effort",
        "directed": "1",
        "signed": "1",
        "entity_types": "protein",
        "types": "post_translational",
    }
    url = f"{OMNIPATH_URL}?{urlencode(params)}"
    if raw_path.exists() and raw_path.stat().st_size > 0:
        return ResourceStatus("OmniPath", "ok_from_cache", url, str(raw_path), message=f"sha256={file_sha256(raw_path)}")
    raw_path.parent.mkdir(parents=True, exist_ok=True)
    try:
        response = requests.get(url, timeout=(20, timeout), headers={"User-Agent": "Genos-GI external benchmark"})
        response.raise_for_status()
        tmp_path = raw_path.with_suffix(raw_path.suffix + ".partial")
        tmp_path.write_text(response.text, encoding="utf-8")
        ok, rows, reason = validate_tsv(
            tmp_path,
            ["source", "target", "source_genesymbol", "target_genesymbol", "is_directed", "is_stimulation", "is_inhibition", "sources", "references"],
        )
        if not ok:
            return ResourceStatus("OmniPath", "download_validation_failed", url, str(raw_path), rows, message=reason)
        tmp_path.replace(raw_path)
        return ResourceStatus("OmniPath", "ok_downloaded", url, str(raw_path), message=f"sha256={file_sha256(raw_path)}")
    except Exception as exc:  # noqa: BLE001
        return ResourceStatus("OmniPath", "download_failed", url, str(raw_path), message=repr(exc))


def download_signor(raw_path: Path, timeout: int) -> ResourceStatus:
    if raw_path.exists() and raw_path.stat().st_size > 0:
        ok, rows, reason = validate_tsv(raw_path, ["ENTITYA", "TYPEA", "ENTITYB", "TYPEB", "EFFECT", "PMID", "DIRECT"])
        status = "ok_from_cache" if ok else "cache_validation_failed"
        return ResourceStatus("SIGNOR", status, SIGNOR_HUMAN_API_URL, str(raw_path), rows, message=f"{reason}; sha256={file_sha256(raw_path)}")

    raw_path.parent.mkdir(parents=True, exist_ok=True)
    errors = []
    for url in [SIGNOR_HUMAN_API_URL, SIGNOR_RELEASE_URL, SIGNOR_LATEST_URL]:
        try:
            response = requests.get(url, timeout=(20, timeout), headers={"User-Agent": "Genos-GI external benchmark"}, stream=True)
            response.raise_for_status()
            tmp_path = raw_path.with_suffix(raw_path.suffix + ".partial")
            with tmp_path.open("wb") as handle:
                for chunk in response.iter_content(chunk_size=1024 * 256):
                    if chunk:
                        handle.write(chunk)
            ok, rows, reason = validate_tsv(tmp_path, ["ENTITYA", "TYPEA", "ENTITYB", "TYPEB", "EFFECT", "PMID", "DIRECT"])
            if not ok:
                errors.append(f"{url}: {reason}")
                continue
            tmp_path.replace(raw_path)
            return ResourceStatus("SIGNOR", "ok_downloaded", url, str(raw_path), rows, message=f"sha256={file_sha256(raw_path)}")
        except Exception as exc:  # noqa: BLE001
            errors.append(f"{url}: {exc!r}")
    return ResourceStatus("SIGNOR", "download_failed", SIGNOR_RELEASE_URL, str(raw_path), 0, message="; ".join(errors))


def omnipath_records(path: Path) -> tuple[pd.DataFrame, ResourceStatus]:
    status = ResourceStatus("OmniPath", "missing", raw_path=str(path))
    if not path.exists() or path.stat().st_size == 0:
        return pd.DataFrame(), status
    raw = pd.read_csv(path, sep="\t", dtype=str, low_memory=False)
    source_col = pick_col(raw, ["source_genesymbol", "genesymbol_source", "source"])
    target_col = pick_col(raw, ["target_genesymbol", "genesymbol_target", "target"])
    if source_col is None or target_col is None:
        return pd.DataFrame(), ResourceStatus("OmniPath", "failed", raw_path=str(path), raw_rows=len(raw), message=f"source/target columns not found: {list(raw.columns)[:20]}")
    stim = raw.get("is_stimulation", pd.Series(["False"] * len(raw))).map(safe_bool)
    inhib = raw.get("is_inhibition", pd.Series(["False"] * len(raw))).map(safe_bool)
    sign = np.where(stim & ~inhib, "activation", np.where(inhib & ~stim, "inhibition", ""))
    refs = raw.get("references", pd.Series([""] * len(raw))).fillna("").astype(str)
    sources = raw.get("sources", pd.Series(["OmniPath"] * len(raw))).fillna("OmniPath").astype(str)
    out = pd.DataFrame(
        {
            "source_symbol": raw[source_col],
            "target_symbol": raw[target_col],
            "sign": sign,
            "evidence_count": raw.get("curation_effort", refs.map(count_refs)),
            "references": refs,
            "has_reference": refs.map(count_refs) > 0,
            "source_database": sources,
            "relation_type": "directed_signed_causal_ppi",
            "contains_signor_source": sources.str.contains("SIGNOR", case=False, na=False),
        }
    )
    status = ResourceStatus("OmniPath", "ok_from_cache", raw_path=str(path), raw_rows=len(raw), message=f"sha256={file_sha256(path)}")
    return out, status


def signor_records(raw_dir: Path, preferred_path: Path, omnipath_raw: pd.DataFrame) -> tuple[pd.DataFrame, ResourceStatus]:
    candidates = []
    if preferred_path.exists() and preferred_path.stat().st_size > 0:
        candidates.append(preferred_path)
    candidates.extend(sorted(raw_dir.glob("*signor*.*")))
    candidates.extend(sorted(Path("data/direct_benchmark/resources").glob("*signor*.*")))
    candidates = [p for p in candidates if p.is_file() and p.stat().st_size > 0 and not p.name.endswith(".partial")]
    deduped = []
    seen = set()
    for path in candidates:
        resolved = str(path.resolve())
        if resolved not in seen:
            deduped.append(path)
            seen.add(resolved)
    candidates = deduped
    if candidates:
        path = candidates[0]
        try:
            raw = read_any_table(path)
            raw_rows = len(raw)
            source_col = pick_col(raw, ["source", "entitya", "entity_a", "source_name", "regulator"])
            target_col = pick_col(raw, ["target", "entityb", "entity_b", "target_name"])
            effect_col = pick_col(raw, ["effect", "sign", "relation", "relation_type"])
            type_a_col = pick_col(raw, ["typea", "entitya_type", "source_type"])
            type_b_col = pick_col(raw, ["typeb", "entityb_type", "target_type"])
            pmid_col = pick_col(raw, ["pmid", "references", "reference", "pubmed"])
            direct_col = pick_col(raw, ["direct", "directed", "is_directed"])
            organism_col = pick_col(raw, ["tax_id", "organism", "species"])
            if source_col is None or target_col is None or effect_col is None:
                raise ValueError(f"Could not infer SIGNOR source/target/effect columns from {list(raw.columns)[:30]}")
            filt = pd.Series(True, index=raw.index)
            if type_a_col:
                filt &= raw[type_a_col].map(signor_entity_is_gene_product)
            if type_b_col:
                filt &= raw[type_b_col].map(signor_entity_is_gene_product)
            if direct_col:
                filt &= raw[direct_col].map(safe_bool)
            if organism_col:
                filt &= raw[organism_col].map(signor_tax_is_human)
            raw = raw[filt].copy()
            refs = raw[pmid_col].fillna("").astype(str) if pmid_col else pd.Series([""] * len(raw))
            out = pd.DataFrame(
                {
                    "source_symbol": raw[source_col],
                    "target_symbol": raw[target_col],
                    "sign": raw[effect_col].map(sign_from_text),
                    "evidence_count": refs.map(count_refs),
                    "references": refs,
                    "source_database": "SIGNOR",
                    "relation_type": "signed_causal_interaction",
                }
            )
            url = SIGNOR_HUMAN_API_URL if "human" in path.name.lower() else SIGNOR_RELEASE_URL
            return out, ResourceStatus("SIGNOR", "ok_from_local_raw", url, str(path), raw_rows, 0, f"sha256={file_sha256(path)}")
        except Exception as exc:  # noqa: BLE001
            return pd.DataFrame(), ResourceStatus("SIGNOR", "local_raw_parse_failed", SIGNOR_RELEASE_URL, str(path), message=repr(exc))

    if not omnipath_raw.empty and "contains_signor_source" in omnipath_raw.columns:
        derived = omnipath_raw[omnipath_raw["contains_signor_source"]].copy()
        status = ResourceStatus(
            "SIGNOR",
            "derived_from_omnipath_sources",
            SIGNOR_RELEASE_URL,
            "",
            len(derived),
            0,
            "No standalone SIGNOR raw table found; using OmniPath records whose sources include SIGNOR. Treat as SIGNOR-derived, not a standalone SIGNOR download.",
        )
        return derived, status
    return (
        pd.DataFrame(),
        ResourceStatus(
            "SIGNOR",
            "missing_raw_and_no_omnipath_signor_source",
            SIGNOR_RELEASE_URL,
            "",
            0,
            0,
            "Run scripts/download_external_benchmark_resources.py or place SIGNOR release TSV under data/external_benchmark/raw/signor/.",
        ),
    )


def resource_to_tsv(df: pd.DataFrame, coord_by_ensg: dict[str, dict], path: Path) -> pd.DataFrame:
    path.parent.mkdir(parents=True, exist_ok=True)
    if df.empty:
        out = empty_genos_tsv()
        out.to_csv(path, sep="\t", index=False)
        return out
    out = add_genos_tsv_columns(df, coord_by_ensg)
    out.to_csv(path, sep="\t", index=False)
    return out


def compute_gene_attributes(
    coords: pd.DataFrame,
    fasta_path: Path,
    out_path: Path,
) -> pd.DataFrame:
    if out_path.exists() and out_path.stat().st_size > 0:
        return pd.read_csv(out_path, sep="\t", dtype={"gene_id": str})
    protein = coords[coords["gene_type"].eq("protein_coding")].copy()
    rows = []
    fasta = Fasta(str(fasta_path), sequence_always_upper=True)
    try:
        for _, row in protein.iterrows():
            coord = row.to_dict()
            win_start, win_end, tss_rel = make_window(coord)
            chrom = str(coord["chr"])
            if chrom not in fasta and chrom.startswith("chr") and chrom[3:] in fasta:
                chrom = chrom[3:]
            elif chrom not in fasta and not chrom.startswith("chr") and f"chr{chrom}" in fasta:
                chrom = f"chr{chrom}"
            seq = fasta[chrom][win_start:win_end].seq.upper()
            valid = [base for base in seq if base in {"A", "C", "G", "T"}]
            gc = (valid.count("G") + valid.count("C")) / len(valid) if valid else np.nan
            rows.append(
                {
                    "gene_id": row["gene_id"],
                    "gene_symbol": normalize_symbol(row["gene_name"]),
                    "gene_length": int(row["end"]) - int(row["start"]),
                    "gc_8k": gc,
                    "chr": row["chr"],
                    "strand": row["strand"],
                    "tss": int(row["tss"]),
                    "mappability_status": "not_available",
                }
            )
    finally:
        fasta.close()
    attr = pd.DataFrame(rows)
    attr["length_decile"] = pd.qcut(attr["gene_length"], 10, labels=False, duplicates="drop")
    attr["gc_decile"] = pd.qcut(attr["gc_8k"], 10, labels=False, duplicates="drop")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    attr.to_csv(out_path, sep="\t", index=False)
    return attr


def fetch_gene_body_sequence(fasta: Fasta, coord: dict) -> str:
    chrom = str(coord["chr"])
    if chrom not in fasta and chrom.startswith("chr") and chrom[3:] in fasta:
        chrom = chrom[3:]
    elif chrom not in fasta and not chrom.startswith("chr") and f"chr{chrom}" in fasta:
        chrom = f"chr{chrom}"
    return fasta[chrom][int(coord["start"]) : int(coord["end"])].seq.upper()


def build_positive_universe(kegg: pd.DataFrame, strict_sets: list[pd.DataFrame]) -> set[str]:
    positives = set()
    if not kegg.empty:
        positives |= set(kegg.loc[kegg["label"].isin([0, 1]), "canonical_key"])
    for df in strict_sets:
        if not df.empty and "canonical_key" in df.columns:
            positives |= set(df["canonical_key"])
    return positives


def build_glm_compatible_subset(
    tf_df: pd.DataFrame,
    coords: pd.DataFrame,
    motif_path: Path,
    fasta_path: Path,
    out_dir: Path,
    name: str,
    max_gene_body_length: int = 12000,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    out_dir.mkdir(parents=True, exist_ok=True)
    if tf_df.empty:
        empty = empty_genos_tsv(
            [
                "true_interact",
                "true_direction",
                "source_symbol_upper",
                "target_sequence_available",
                "target_sequence_length",
                "target_sequence_lt_12kb",
                "tf_motif_available",
                "num_tf_motifs",
                "tf_motif_ids",
                "tf_consensus_sequences",
                "glm_input_ready",
                "glm_missing_reason",
                "target_sequence",
            ]
        )
        empty.to_csv(out_dir / f"{name}_glm_eval_pairs.tsv", sep="\t", index=False)
        empty.to_csv(out_dir / f"{name}_glm_ready_pairs_metadata.tsv", sep="\t", index=False)
        empty.to_csv(out_dir / f"{name}_glm_ready_pairs_lt12kb.tsv", sep="\t", index=False)
        return empty, empty
    if not motif_path.exists():
        out = tf_df.copy()
        out["tf_motif_available"] = False
        out["target_sequence_available"] = False
        out["target_gene_body_length"] = np.nan
        out["target_sequence_length"] = np.nan
        out["target_sequence_lt_12kb"] = False
        out["glm_input_ready"] = False
        out["glm_missing_reason"] = "jaspar_consensus_file_missing"
        out.to_csv(out_dir / f"{name}_glm_eval_pairs.tsv", sep="\t", index=False)
        out.iloc[0:0].to_csv(out_dir / f"{name}_glm_ready_pairs_metadata.tsv", sep="\t", index=False)
        out.iloc[0:0].to_csv(out_dir / f"{name}_glm_ready_pairs_lt12kb.tsv", sep="\t", index=False)
        return out.iloc[0:0].copy(), out.iloc[0:0].copy()
    motifs = pd.read_csv(motif_path, sep="\t", dtype=str)
    motif_map = {
        symbol: group.to_dict("records")
        for symbol, group in motifs.assign(source_symbol_upper=motifs["source_symbol"].astype(str).str.upper())
        .groupby("source_symbol_upper", sort=False)
    }
    coord_idx = coords.drop_duplicates("gene_id").set_index("gene_id")
    out = tf_df.copy().reset_index(drop=True)
    out["source_symbol_upper"] = out["source_symbol"].astype(str).str.upper()
    out["true_interact"] = out["true_label"].isin(["activation", "inhibition"]).astype(int)
    out["true_direction"] = out["true_label"].where(out["true_interact"].eq(1), "")

    motif_ids = []
    motif_consensus = []
    motif_counts = []
    motif_available = []
    target_available = []
    target_lengths = []
    for row in out.itertuples(index=False):
        motifs_for_tf = motif_map.get(str(row.source_symbol_upper), [])
        motif_ids.append(";".join([str(m["motif_id"]) for m in motifs_for_tf]))
        motif_consensus.append(";".join([str(m["consensus"]) for m in motifs_for_tf]))
        motif_counts.append(len(motifs_for_tf))
        motif_available.append(bool(motifs_for_tf))
        ensg = str(row.target_ensembl)
        if ensg in coord_idx.index:
            coord = coord_idx.loc[ensg]
            target_available.append(True)
            target_lengths.append(int(coord["end"]) - int(coord["start"]))
        else:
            target_available.append(False)
            target_lengths.append(np.nan)

    out["target_sequence_available"] = target_available
    out["target_sequence_length"] = target_lengths
    out["target_gene_body_length"] = target_lengths
    out["target_sequence_lt_12kb"] = pd.to_numeric(out["target_sequence_length"], errors="coerce") < max_gene_body_length
    out["tf_motif_available"] = motif_available
    out["num_tf_motifs"] = motif_counts
    out["tf_motif_ids"] = motif_ids
    out["tf_consensus_sequences"] = motif_consensus
    out["glm_input_ready"] = out["target_sequence_available"] & out["tf_motif_available"]
    out["glm_missing_reason"] = ""
    out.loc[~out["target_sequence_available"], "glm_missing_reason"] = "target_gene_body_missing"
    out.loc[~out["tf_motif_available"], "glm_missing_reason"] = np.where(
        out.loc[~out["tf_motif_available"], "glm_missing_reason"].astype(str).eq(""),
        "tf_motif_missing",
        out.loc[~out["tf_motif_available"], "glm_missing_reason"].astype(str) + ";tf_motif_missing",
    )

    compatible = out[out["glm_input_ready"]].copy()
    compatible_lt12kb = compatible[compatible["target_sequence_lt_12kb"]].copy()
    seq_by_ensg: dict[str, str] = {}
    fasta = Fasta(str(fasta_path), sequence_always_upper=True)
    try:
        for ensg in sorted(set(compatible_lt12kb["target_ensembl"].astype(str))):
            if ensg not in coord_idx.index:
                continue
            seq_by_ensg[ensg] = fetch_gene_body_sequence(fasta, coord_idx.loc[ensg].to_dict())
    finally:
        fasta.close()
    compatible_lt12kb["target_sequence"] = compatible_lt12kb["target_ensembl"].astype(str).map(seq_by_ensg).fillna("")
    out.to_csv(out_dir / f"{name}_glm_eval_pairs.tsv", sep="\t", index=False)
    compatible.to_csv(out_dir / f"{name}_glm_ready_pairs_metadata.tsv", sep="\t", index=False)
    compatible_lt12kb.to_csv(out_dir / f"{name}_glm_ready_pairs_lt12kb.tsv", sep="\t", index=False)
    return compatible, compatible_lt12kb


def write_glm_target_sequence_table(
    target_gene_ids: Iterable[str],
    coords: pd.DataFrame,
    fasta_path: Path,
    out_path: Path,
    max_gene_body_length: int = 12000,
) -> pd.DataFrame:
    coord_idx = coords.drop_duplicates("gene_id").set_index("gene_id")
    rows = []
    fasta = Fasta(str(fasta_path), sequence_always_upper=True)
    try:
        for ensg in sorted({str(x) for x in target_gene_ids if str(x)}):
            if ensg not in coord_idx.index:
                continue
            coord = coord_idx.loc[ensg].to_dict()
            length = int(coord["end"]) - int(coord["start"])
            if length >= max_gene_body_length:
                continue
            rows.append(
                {
                    "target_ensembl": ensg,
                    "target_symbol": coord.get("gene_name", ensg),
                    "chr": coord["chr"],
                    "start": int(coord["start"]),
                    "end": int(coord["end"]),
                    "strand": coord["strand"],
                    "target_sequence_length": length,
                    "target_sequence": fetch_gene_body_sequence(fasta, coord),
                }
            )
    finally:
        fasta.close()
    out = pd.DataFrame(rows)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(out_path, sep="\t", index=False)
    return out


def annotate_glm_inputs(
    df: pd.DataFrame,
    coords: pd.DataFrame,
    motif_path: Path,
    fasta_path: Path,
    max_gene_body_length: int = 12000,
    include_target_sequence: bool = True,
) -> pd.DataFrame:
    if df.empty:
        return df.copy()
    if not motif_path.exists():
        out = df.copy()
        out["glm_input_ready"] = False
        out["glm_missing_reason"] = "jaspar_consensus_file_missing"
        return out
    motifs = pd.read_csv(motif_path, sep="\t", dtype=str)
    motif_map = {
        symbol: group.to_dict("records")
        for symbol, group in motifs.assign(source_symbol_upper=motifs["source_symbol"].astype(str).str.upper())
        .groupby("source_symbol_upper", sort=False)
    }
    coord_idx = coords.drop_duplicates("gene_id").set_index("gene_id")
    out = df.copy().reset_index(drop=True)
    out["source_symbol_upper"] = out["source_symbol"].astype(str).str.upper()
    out["true_interact"] = out["true_label"].isin(["activation", "inhibition"]).astype(int)
    out["true_direction"] = out["true_label"].where(out["true_interact"].eq(1), "")
    motif_ids = []
    motif_consensus = []
    motif_counts = []
    target_available = []
    target_lengths = []
    for row in out.itertuples(index=False):
        motifs_for_tf = motif_map.get(str(row.source_symbol_upper), [])
        motif_ids.append(";".join([str(m["motif_id"]) for m in motifs_for_tf]))
        motif_consensus.append(";".join([str(m["consensus"]) for m in motifs_for_tf]))
        motif_counts.append(len(motifs_for_tf))
        ensg = str(row.target_ensembl)
        if ensg in coord_idx.index:
            coord = coord_idx.loc[ensg]
            target_available.append(True)
            target_lengths.append(int(coord["end"]) - int(coord["start"]))
        else:
            target_available.append(False)
            target_lengths.append(np.nan)

    out["target_sequence_available"] = target_available
    out["target_sequence_length"] = target_lengths
    out["target_gene_body_length"] = target_lengths
    out["target_sequence_lt_12kb"] = pd.to_numeric(out["target_sequence_length"], errors="coerce") < max_gene_body_length
    out["tf_motif_available"] = [count > 0 for count in motif_counts]
    out["num_tf_motifs"] = motif_counts
    out["tf_motif_ids"] = motif_ids
    out["tf_consensus_sequences"] = motif_consensus
    out["glm_input_ready"] = out["target_sequence_available"] & out["tf_motif_available"]
    out["glm_missing_reason"] = ""
    out.loc[~out["target_sequence_available"], "glm_missing_reason"] = "target_gene_body_missing"
    out.loc[~out["tf_motif_available"], "glm_missing_reason"] = np.where(
        out.loc[~out["tf_motif_available"], "glm_missing_reason"].astype(str).eq(""),
        "tf_motif_missing",
        out.loc[~out["tf_motif_available"], "glm_missing_reason"].astype(str) + ";tf_motif_missing",
    )
    out = out[out["glm_input_ready"] & out["target_sequence_lt_12kb"]].copy()
    if "target_sequence" in out.columns:
        out = out.drop(columns=["target_sequence"])
    if include_target_sequence:
        seq_by_ensg: dict[str, str] = {}
        fasta = Fasta(str(fasta_path), sequence_always_upper=True)
        try:
            for ensg in sorted(set(out["target_ensembl"].astype(str))):
                if ensg not in coord_idx.index:
                    continue
                seq_by_ensg[ensg] = fetch_gene_body_sequence(fasta, coord_idx.loc[ensg].to_dict())
        finally:
            fasta.close()
        out["target_sequence"] = out["target_ensembl"].astype(str).map(seq_by_ensg).fillna("")
    return out.copy()


def sample_unknowns_for(
    positives: pd.DataFrame,
    attrs: pd.DataFrame,
    coord_by_ensg: dict[str, dict],
    known_positive: set[str],
    kegg_all: set[str],
    ratio: int,
    rng: np.random.Generator,
    allowed_target_gene_ids: set[str] | None = None,
) -> pd.DataFrame:
    if positives.empty:
        return empty_genos_tsv(["pu_class", "match_ratio", "mappability_status"])
    attrs = attrs.dropna(subset=["length_decile", "gc_decile"]).copy()
    if allowed_target_gene_ids is not None:
        attrs = attrs[attrs["gene_id"].astype(str).isin(allowed_target_gene_ids)].copy()
    attr_by_gene = attrs.set_index("gene_id").to_dict("index")
    symbol_by_gene = {
        str(row["gene_id"]): normalize_symbol(row["gene_symbol"])
        for _, row in attrs.iterrows()
    }
    candidate_ids = attrs["gene_id"].astype(str).tolist()
    buckets: dict[tuple[int, int], list[str]] = {}
    for _, row in attrs.iterrows():
        key = (int(row["length_decile"]), int(row["gc_decile"]))
        buckets.setdefault(key, []).append(str(row["gene_id"]))
    rows = []
    for _, pos in positives.iterrows():
        source_symbol = normalize_symbol(pos["source_symbol"])
        source_ensg = str(pos["source_ensembl"])
        target_ensg = str(pos["target_ensembl"])
        t_attr = attr_by_gene.get(target_ensg, {})
        length_decile = t_attr.get("length_decile")
        gc_decile = t_attr.get("gc_decile")
        chosen: list[str] = []
        seen: set[str] = set()
        for delta in [0, 1, 2, 3, 4, 9]:
            if length_decile is not None and gc_decile is not None and delta < 9:
                candidate_pool = []
                for ld in range(int(length_decile) - delta, int(length_decile) + delta + 1):
                    for gd in range(int(gc_decile) - delta, int(gc_decile) + delta + 1):
                        candidate_pool.extend(buckets.get((ld, gd), []))
            else:
                candidate_pool = candidate_ids
            pool = []
            for cand in candidate_pool:
                if cand in seen:
                    continue
                seen.add(cand)
                if cand == source_ensg or cand == target_ensg:
                    continue
                target_symbol = symbol_by_gene.get(cand, "")
                ckey = canonical_key(source_symbol, target_symbol)
                if ckey in known_positive or ckey in kegg_all:
                    continue
                pool.append(cand)
            if len(pool) >= ratio:
                chosen = list(rng.choice(pool, size=ratio, replace=False))
                break
        for j, cand in enumerate(chosen):
            c = coord_by_ensg[cand]
            rows.append(
                {
                    "pair_id": f"{pos['resource']}_PU{ratio}x_{len(rows):07d}_{source_ensg}_{cand}",
                    "resource": pos["resource"],
                    "source_symbol": source_symbol,
                    "target_symbol": normalize_symbol(c.get("gene_name", "")),
                    "source_ensembl": source_ensg,
                    "target_ensembl": cand,
                    "true_label": "unlabeled",
                    "label": -1,
                    "evidence_count": 0,
                    "references": "",
                    "source_database": "matched_unlabeled",
                    "directed_key": directed_key(source_symbol, c.get("gene_name", "")),
                    "canonical_key": canonical_key(source_symbol, c.get("gene_name", "")),
                    "relation_type": f"matched_unlabeled_{ratio}x",
                    "benchmark_layer": "positive_vs_unlabeled_interaction",
                    "pu_class": "unlabeled",
                    "matched_positive_pair_id": pos["pair_id"],
                    "match_ratio": ratio,
                    "match_length_decile": length_decile,
                    "match_gc_decile": gc_decile,
                    "mappability_status": "not_available",
                }
            )
    unknowns = pd.DataFrame(rows)
    pos_copy = positives.copy()
    pos_copy["pu_class"] = "positive"
    pos_copy["match_ratio"] = ratio
    pos_copy["mappability_status"] = "not_available"
    combined = pd.concat([pos_copy, unknowns], ignore_index=True, sort=False)
    return add_genos_tsv_columns(combined, coord_by_ensg)


def dataset_summary_row(name: str, df: pd.DataFrame, kegg: pd.DataFrame | None = None) -> dict:
    if df.empty:
        return {
            "dataset": name,
            "pairs": 0,
            "activation": 0,
            "inhibition": 0,
            "unlabeled": 0,
            "unique_sources": 0,
            "unique_targets": 0,
            "kegg_canonical_overlap_after_filter": 0,
        }
    kegg_keys = set(kegg["canonical_key"]) if kegg is not None and not kegg.empty else set()
    return {
        "dataset": name,
        "pairs": int(len(df)),
        "activation": int(df["true_label"].eq("activation").sum()) if "true_label" in df.columns else 0,
        "inhibition": int(df["true_label"].eq("inhibition").sum()) if "true_label" in df.columns else 0,
        "unlabeled": int(df["true_label"].eq("unlabeled").sum()) if "true_label" in df.columns else 0,
        "unique_sources": int(df["source_ensembl"].nunique()) if "source_ensembl" in df.columns else 0,
        "unique_targets": int(df["target_ensembl"].nunique()) if "target_ensembl" in df.columns else 0,
        "kegg_canonical_overlap_after_filter": int(df["canonical_key"].isin(kegg_keys).sum()) if "canonical_key" in df.columns else 0,
    }


def write_run_commands(out_path: Path) -> None:
    text = """# External benchmark prediction commands

# Download official external resources with resumable curl
python scripts/download_external_benchmark_resources.py

# Build strict datasets and GLM-compatible TF-target PU sets
python scripts/build_external_causal_benchmarks.py

# Predict positive-only direction sets with Genos-GI
python scripts/predict_external_pairs.py --input-tsv data/external_benchmark/processed/signor_strict.tsv --output-csv outputs/external_benchmark/predictions/signor_strict_predictions.csv
python scripts/predict_external_pairs.py --input-tsv data/external_benchmark/processed/omnipath_strict.tsv --output-csv outputs/external_benchmark/predictions/omnipath_strict_predictions.csv

# Predict PU interaction sets
python scripts/predict_external_pairs.py --input-tsv data/external_benchmark/pu/signor_pu_1x.tsv --output-csv outputs/external_benchmark/predictions/signor_pu_1x_predictions.csv
python scripts/predict_external_pairs.py --input-tsv data/external_benchmark/pu/signor_pu_5x.tsv --output-csv outputs/external_benchmark/predictions/signor_pu_5x_predictions.csv
python scripts/predict_external_pairs.py --input-tsv data/external_benchmark/pu/omnipath_pu_1x.tsv --output-csv outputs/external_benchmark/predictions/omnipath_pu_1x_predictions.csv
python scripts/predict_external_pairs.py --input-tsv data/external_benchmark/pu/omnipath_pu_5x.tsv --output-csv outputs/external_benchmark/predictions/omnipath_pu_5x_predictions.csv

# Predict GLM-compatible TF-target PU sets with Genos-GI
python scripts/predict_external_pairs.py --input-tsv data/external_benchmark/processed/glm_prior_tf_target/pu/trrust_glm_lt12kb_pu_1x.tsv --output-csv outputs/external_benchmark/predictions/trrust_glm_lt12kb_pu_1x_genosgi_predictions.csv
python scripts/predict_external_pairs.py --input-tsv data/external_benchmark/processed/glm_prior_tf_target/pu/trrust_glm_lt12kb_pu_5x.tsv --output-csv outputs/external_benchmark/predictions/trrust_glm_lt12kb_pu_5x_genosgi_predictions.csv
python scripts/predict_external_pairs.py --input-tsv data/external_benchmark/processed/glm_prior_tf_target/pu/collectri_glm_lt12kb_pu_1x.tsv --output-csv outputs/external_benchmark/predictions/collectri_glm_lt12kb_pu_1x_genosgi_predictions.csv
python scripts/predict_external_pairs.py --input-tsv data/external_benchmark/processed/glm_prior_tf_target/pu/collectri_glm_lt12kb_pu_5x.tsv --output-csv outputs/external_benchmark/predictions/collectri_glm_lt12kb_pu_5x_genosgi_predictions.csv
python scripts/predict_external_pairs.py --input-tsv data/external_benchmark/processed/glm_prior_tf_target/pu/collectri_novel_glm_lt12kb_pu_1x.tsv --output-csv outputs/external_benchmark/predictions/collectri_novel_glm_lt12kb_pu_1x_genosgi_predictions.csv
python scripts/predict_external_pairs.py --input-tsv data/external_benchmark/processed/glm_prior_tf_target/pu/collectri_novel_glm_lt12kb_pu_5x.tsv --output-csv outputs/external_benchmark/predictions/collectri_novel_glm_lt12kb_pu_5x_genosgi_predictions.csv

# Score exactly the same GLM-compatible PU files with GLM-Prior.
# Use --truncate-target-to 12000 only for ready non-lt12kb sensitivity analyses; lt12kb main files do not need truncation.
python scripts/run_glm_prior_benchmark.py --input data/external_benchmark/processed/glm_prior_tf_target/pu/trrust_glm_lt12kb_pu_1x.tsv --target-sequences data/external_benchmark/processed/glm_prior_tf_target/glm_target_sequences_lt12kb.tsv --output-dir outputs/external_benchmark/glm_prior_tf_target/trrust_glm_lt12kb_pu_1x
python scripts/run_glm_prior_benchmark.py --input data/external_benchmark/processed/glm_prior_tf_target/pu/trrust_glm_lt12kb_pu_5x.tsv --target-sequences data/external_benchmark/processed/glm_prior_tf_target/glm_target_sequences_lt12kb.tsv --output-dir outputs/external_benchmark/glm_prior_tf_target/trrust_glm_lt12kb_pu_5x
python scripts/run_glm_prior_benchmark.py --input data/external_benchmark/processed/glm_prior_tf_target/pu/collectri_glm_lt12kb_pu_1x.tsv --target-sequences data/external_benchmark/processed/glm_prior_tf_target/glm_target_sequences_lt12kb.tsv --output-dir outputs/external_benchmark/glm_prior_tf_target/collectri_glm_lt12kb_pu_1x
python scripts/run_glm_prior_benchmark.py --input data/external_benchmark/processed/glm_prior_tf_target/pu/collectri_glm_lt12kb_pu_5x.tsv --target-sequences data/external_benchmark/processed/glm_prior_tf_target/glm_target_sequences_lt12kb.tsv --output-dir outputs/external_benchmark/glm_prior_tf_target/collectri_glm_lt12kb_pu_5x

# Evaluate metrics and generate figures
python scripts/evaluate_external_causal_benchmarks.py
python scripts/generate_external_benchmark_figures.py
"""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(text, encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description="Build Genos-GI external benchmark datasets.")
    parser.add_argument("--coords", default="data/gencode_v48_gene_coords.tsv")
    parser.add_argument("--fasta", default=os.environ.get("HG38_FASTA"))
    parser.add_argument("--kegg-embedding-dir", default="embedding/layer2_majority")
    parser.add_argument("--raw-dir", default="data/external_benchmark/raw")
    parser.add_argument("--processed-dir", default="data/external_benchmark/processed")
    parser.add_argument("--pu-dir", default="data/external_benchmark/pu")
    parser.add_argument("--trrust", default="data/direct_benchmark/resources/trrust_rawdata.human.tsv")
    parser.add_argument("--collectri", default="data/direct_benchmark/resources/CollecTRI.csv")
    parser.add_argument("--jaspar-consensus", default="data/direct_benchmark/glm_prior/jaspar_tf_consensus_sequences.tsv")
    parser.add_argument("--max-gene-body-length", type=int, default=12000)
    parser.add_argument("--signor-timeout", type=int, default=600)
    parser.add_argument("--omnipath-timeout", type=int, default=600)
    parser.add_argument("--download-signor", action="store_true", help="Attempt Python streaming download of SIGNOR release. Preferred workflow is scripts/download_external_benchmark_resources.py.")
    parser.add_argument("--skip-omnipath-download", action="store_true")
    parser.add_argument("--seed", type=int, default=SEED_DEFAULT)
    args = parser.parse_args()
    if not args.fasta:
        parser.error("--fasta is required unless HG38_FASTA is set")

    raw_dir = Path(args.raw_dir)
    processed = Path(args.processed_dir)
    pu_dir = Path(args.pu_dir)
    processed.mkdir(parents=True, exist_ok=True)
    pu_dir.mkdir(parents=True, exist_ok=True)
    (raw_dir / "omnipath").mkdir(parents=True, exist_ok=True)
    (raw_dir / "signor").mkdir(parents=True, exist_ok=True)

    coords, symbol_to_ensg, coord_by_ensg = load_gene_maps(Path(args.coords))
    kegg, kegg_all, kegg_pos, kegg_neg, _ = load_kegg_exclusion(
        Path(args.kegg_embedding_dir),
        coords,
        processed / "kegg_exclusion_pairs.tsv",
    )

    statuses: list[ResourceStatus] = []
    funnel_rows: list[dict] = []
    conflicts: list[pd.DataFrame] = []

    trrust_raw, trrust_status = trrust_records(Path(args.trrust))
    trrust, trrust_conflicts, funnel = map_and_screen(
        trrust_raw, "TRRUST", symbol_to_ensg, kegg_all, kegg_neg, "tf_target_compatible"
    )
    trrust_status.strict_rows = len(trrust)
    statuses.append(trrust_status)
    conflicts.append(trrust_conflicts)
    funnel_rows.extend(funnel)

    collectri_raw, collectri_status = collectri_records(Path(args.collectri))
    collectri, collectri_conflicts, funnel = map_and_screen(
        collectri_raw, "CollecTRI", symbol_to_ensg, kegg_all, kegg_neg, "tf_target_compatible"
    )
    collectri_status.strict_rows = len(collectri)
    statuses.append(collectri_status)
    conflicts.append(collectri_conflicts)
    funnel_rows.extend(funnel)

    signor_path = raw_dir / "signor" / "signor_human_data.tsv"
    if args.download_signor:
        signor_download_status = download_signor(signor_path, args.signor_timeout)
    else:
        signor_download_status = ResourceStatus("SIGNOR", "download_not_attempted", raw_path=str(signor_path))

    omnipath_path = raw_dir / "omnipath" / "omnipath_interactions_9606_genesymbols.tsv"
    if args.skip_omnipath_download:
        omni_download_status = ResourceStatus("OmniPath", "download_skipped", raw_path=str(omnipath_path))
    else:
        omni_download_status = download_omnipath(omnipath_path, args.omnipath_timeout)
    omnipath_raw, omni_parse_status = omnipath_records(omnipath_path)
    if omni_parse_status.raw_rows:
        omni_download_status.raw_rows = omni_parse_status.raw_rows
        omni_download_status.message = f"{omni_download_status.message}; {omni_parse_status.message}".strip("; ")
    signor_raw, signor_status = signor_records(raw_dir / "signor", signor_path, omnipath_raw)
    if signor_download_status.status not in {"download_skipped", "download_not_attempted"}:
        signor_status.status = signor_download_status.status if signor_status.status.startswith("missing") else signor_status.status
        if signor_download_status.raw_rows:
            signor_status.raw_rows = max(signor_status.raw_rows, signor_download_status.raw_rows)
        if signor_download_status.url:
            signor_status.url = signor_download_status.url
        if signor_download_status.message and signor_download_status.message not in signor_status.message:
            signor_status.message = f"{signor_status.message}; {signor_download_status.message}".strip("; ")
    signor, signor_conflicts, funnel = map_and_screen(
        signor_raw, "SIGNOR", symbol_to_ensg, kegg_all, kegg_neg, "external_signed_causal"
    )
    signor_status.strict_rows = len(signor)
    statuses.append(signor_status)
    conflicts.append(signor_conflicts)
    funnel_rows.extend(funnel)

    if not omnipath_raw.empty and "contains_signor_source" in omnipath_raw.columns:
        omnipath_raw = omnipath_raw[~omnipath_raw["contains_signor_source"]].copy()
    omnipath, omnipath_conflicts, funnel = map_and_screen(
        omnipath_raw, "OmniPath", symbol_to_ensg, kegg_all, kegg_neg, "external_signed_causal"
    )
    if not signor.empty:
        signor_keys = set(signor["canonical_key"])
        duplicated = omnipath[omnipath["canonical_key"].isin(signor_keys)].copy()
        if not duplicated.empty:
            duplicated["resource"] = "OmniPath"
            duplicated["conflict_type"] = "overlap_with_signor_strict"
            conflicts.append(duplicated)
        omnipath = omnipath[~omnipath["canonical_key"].isin(signor_keys)].copy()
        funnel.append({"resource": "OmniPath", "step": "exclude_signor_strict_pair_overlap", "rows": int(len(omnipath))})
    omni_download_status.strict_rows = len(omnipath)
    statuses.append(omni_download_status)
    conflicts.append(omnipath_conflicts)
    funnel_rows.extend(funnel)

    collectri_novel = collectri.copy()
    if not trrust.empty and not collectri_novel.empty:
        trrust_keys = set(trrust["canonical_key"])
        collectri_novel = collectri_novel[~collectri_novel["canonical_key"].isin(trrust_keys)].copy()

    signor_tsv = resource_to_tsv(signor, coord_by_ensg, processed / "signor_strict.tsv")
    omnipath_tsv = resource_to_tsv(omnipath, coord_by_ensg, processed / "omnipath_strict.tsv")
    trrust_tsv = resource_to_tsv(trrust, coord_by_ensg, processed / "trrust_strict.tsv")
    collectri_tsv = resource_to_tsv(collectri, coord_by_ensg, processed / "collectri_strict.tsv")
    collectri_novel_tsv = resource_to_tsv(collectri_novel, coord_by_ensg, processed / "collectri_novel.tsv")

    conflict_df = pd.concat([c for c in conflicts if not c.empty], ignore_index=True, sort=False) if conflicts else pd.DataFrame()
    conflict_df.to_csv(processed / "external_conflicts.tsv", sep="\t", index=False)
    pd.DataFrame(funnel_rows).to_csv(processed / "filter_funnel.tsv", sep="\t", index=False)
    pd.DataFrame([s.to_dict() for s in statuses]).to_csv(processed / "resource_status.tsv", sep="\t", index=False)

    attrs = compute_gene_attributes(coords, Path(args.fasta), processed / "gene_attributes.tsv")
    known_positive = build_positive_universe(kegg, [signor_tsv, omnipath_tsv, trrust_tsv, collectri_tsv])
    pd.DataFrame({"canonical_key": sorted(known_positive)}).to_csv(processed / "known_positive_universe.tsv", sep="\t", index=False)

    glm_dir = processed / "glm_prior_tf_target"
    trrust_glm, trrust_glm_lt12 = build_glm_compatible_subset(
        trrust_tsv, coords, Path(args.jaspar_consensus), Path(args.fasta), glm_dir, "trrust", args.max_gene_body_length
    )
    collectri_glm, collectri_glm_lt12 = build_glm_compatible_subset(
        collectri_tsv, coords, Path(args.jaspar_consensus), Path(args.fasta), glm_dir, "collectri", args.max_gene_body_length
    )
    collectri_novel_glm, collectri_novel_glm_lt12 = build_glm_compatible_subset(
        collectri_novel_tsv, coords, Path(args.jaspar_consensus), Path(args.fasta), glm_dir, "collectri_novel", args.max_gene_body_length
    )

    rng = np.random.default_rng(args.seed)
    for name, df in [("signor", signor_tsv), ("omnipath", omnipath_tsv)]:
        for ratio in [1, 5]:
            pu = sample_unknowns_for(df, attrs, coord_by_ensg, known_positive, kegg_all, ratio, rng)
            pu.to_csv(pu_dir / f"{name}_pu_{ratio}x.tsv", sep="\t", index=False)

    glm_pu_dir = glm_dir / "pu"
    glm_pu_dir.mkdir(parents=True, exist_ok=True)
    glm_sets = [
        ("trrust_glm_lt12kb", trrust_glm_lt12),
        ("collectri_glm_lt12kb", collectri_glm_lt12),
    ]
    all_glm_targets = set()
    for name, df in glm_sets:
        allowed_targets = set(df["target_ensembl"].astype(str)) if not df.empty else set()
        all_glm_targets |= allowed_targets
        for ratio in [1, 5]:
            pu = sample_unknowns_for(
                df,
                attrs,
                coord_by_ensg,
                known_positive,
                kegg_all,
                ratio,
                rng,
                allowed_target_gene_ids=allowed_targets if allowed_targets else None,
            )
            pu = annotate_glm_inputs(
                pu,
                coords,
                Path(args.jaspar_consensus),
                Path(args.fasta),
                args.max_gene_body_length,
                include_target_sequence=False,
            )
            pu = pu[pu["target_sequence_lt_12kb"]].copy() if not pu.empty and "target_sequence_lt_12kb" in pu.columns else pu
            pu.to_csv(glm_pu_dir / f"{name}_pu_{ratio}x.tsv", sep="\t", index=False)
            if not pu.empty:
                all_glm_targets |= set(pu["target_ensembl"].astype(str))
    write_glm_target_sequence_table(
        all_glm_targets,
        coords,
        Path(args.fasta),
        glm_dir / "glm_target_sequences_lt12kb.tsv",
        args.max_gene_body_length,
    )

    summary = pd.DataFrame(
        [
            dataset_summary_row("KEGG Layer2 majority test", pd.read_csv("data/direct_benchmark/kegg_layer2_test_pairs.tsv", sep="\t") if Path("data/direct_benchmark/kegg_layer2_test_pairs.tsv").exists() else pd.DataFrame(), None),
            dataset_summary_row("SIGNOR-strict", signor_tsv, kegg),
            dataset_summary_row("OmniPath-strict", omnipath_tsv, kegg),
            dataset_summary_row("TRRUST-strict", trrust_tsv, kegg),
            dataset_summary_row("CollecTRI-strict", collectri_tsv, kegg),
            dataset_summary_row("CollecTRI-novel", collectri_novel_tsv, kegg),
            dataset_summary_row("TRRUST GLM-compatible", trrust_glm, kegg),
            dataset_summary_row("CollecTRI GLM-compatible", collectri_glm, kegg),
            dataset_summary_row("CollecTRI-novel GLM-compatible", collectri_novel_glm, kegg),
        ]
    )
    summary.loc[summary["dataset"].eq("KEGG Layer2 majority test"), "kegg_canonical_overlap_after_filter"] = np.nan
    summary.to_csv(processed / "dataset_summary.tsv", sep="\t", index=False)

    manifest = {
        "created_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "seed": args.seed,
        "window": WINDOW,
        "coords": args.coords,
        "coords_sha256": file_sha256(Path(args.coords)),
        "fasta": args.fasta,
        "kegg_embedding_dir": args.kegg_embedding_dir,
        "strict_rules": {
            "mapping": "unique GENCODE v48 protein_coding gene symbol only",
            "kegg_exclusion": "canonical unordered overlap with any KEGG train/val/test positive or negative excluded",
            "external_sign": "activation/stimulation or inhibition/repression only; pair-level sign conflicts excluded",
            "pu_matching": "same source, unknown target, target gene length decile and 8K GC decile; mappability not available",
        },
        "resource_status": [s.to_dict() for s in statuses],
        "outputs": {
            "processed_dir": str(processed),
            "pu_dir": str(pu_dir),
        },
    }
    (processed / "benchmark_manifest.json").write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    write_run_commands(processed / "run_external_benchmark_commands.md")

    print(json.dumps({"dataset_summary": summary.to_dict("records"), "statuses": [s.to_dict() for s in statuses]}, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
