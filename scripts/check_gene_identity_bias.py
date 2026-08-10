#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Diagnose gene identity shortcuts in the gene interaction direction task.

This script runs three lightweight diagnostics:
1. Source-only baseline on the existing train/val/test split.
2. Source-gene-holdout linear probes, using gene_a groups.
3. Partner-shuffle sensitivity for an existing multitask checkpoint.

The probes are intentionally simple linear heads over frozen Genos embeddings.
If a source-only probe performs well, the dataset itself contains strong
gene-role signal and the full model can exploit it as a shortcut.
"""
from __future__ import annotations

import argparse
import json
import random
import sys
from pathlib import Path
from typing import Dict, Iterable, List, Tuple

import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    matthews_corrcoef,
    roc_auc_score,
)
from sklearn.model_selection import GroupShuffleSplit
from torch.utils.data import DataLoader, TensorDataset


try:
    from train_gene_interaction import GeneInteractionMultiTask, sigmoid_np
except ImportError:
    sys.path.append(str(Path(__file__).resolve().parent))
    from train_gene_interaction import GeneInteractionMultiTask, sigmoid_np


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def load_split(path: str) -> Tuple[torch.Tensor, np.ndarray, List[Dict]]:
    data = torch.load(path, map_location="cpu", weights_only=False)
    x = torch.stack([d["embedding"].float() for d in data])
    y = np.array([int(d["label"]) for d in data], dtype=np.int64)
    meta = [
        {
            "pair_id": d.get("pair_id", ""),
            "gene_a": d.get("gene_a", ""),
            "gene_b": d.get("gene_b", ""),
            "gene_a_name": d.get("gene_a_name", ""),
            "gene_b_name": d.get("gene_b_name", ""),
            "label": int(d.get("label", 0)),
        }
        for d in data
    ]
    return x, y, meta


def direction_metrics(y_true: np.ndarray, prob: np.ndarray, threshold: float = 0.5) -> Dict[str, float]:
    pred = (prob >= threshold).astype(np.int64)
    try:
        auc = float(roc_auc_score(y_true, prob))
    except Exception:
        auc = 0.5
    return {
        "n": int(len(y_true)),
        "accuracy": float(accuracy_score(y_true, pred)),
        "auc": auc,
        "mcc": float(matthews_corrcoef(y_true, pred)) if len(np.unique(y_true)) > 1 else 0.0,
        "f1": float(f1_score(y_true, pred, zero_division=0)),
        "activation_recall": float(((pred == 1) & (y_true == 1)).sum() / max((y_true == 1).sum(), 1)),
        "inhibition_recall": float(((pred == 0) & (y_true == 0)).sum() / max((y_true == 0).sum(), 1)),
        "activation_ratio": float((y_true == 1).mean()),
        "pred_activation_ratio": float((pred == 1).mean()),
    }


class LinearProbe(nn.Module):
    def __init__(self, input_dim: int):
        super().__init__()
        self.linear = nn.Linear(input_dim, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.linear(x).squeeze(-1)


def standardize_from_train(
    x_train: torch.Tensor, xs: Iterable[torch.Tensor], eps: float = 1e-6
) -> Tuple[torch.Tensor, List[torch.Tensor], torch.Tensor, torch.Tensor]:
    mean = x_train.mean(dim=0)
    std = x_train.std(dim=0).clamp_min(eps)
    return (x_train - mean) / std, [(x - mean) / std for x in xs], mean, std


def train_linear_probe(
    x_train: torch.Tensor,
    y_train: np.ndarray,
    x_eval: Dict[str, torch.Tensor],
    y_eval: Dict[str, np.ndarray],
    *,
    device: str,
    epochs: int,
    batch_size: int,
    lr: float,
    weight_decay: float,
) -> Dict[str, Dict[str, float]]:
    x_train, eval_scaled, _, _ = standardize_from_train(x_train, [x_eval[k] for k in x_eval])
    x_eval_scaled = dict(zip(x_eval.keys(), eval_scaled))

    model = LinearProbe(x_train.shape[1]).to(device)
    y_train_t = torch.tensor(y_train.astype(np.float32))
    pos = float((y_train == 1).sum())
    neg = float((y_train == 0).sum())
    pos_weight = torch.tensor([neg / max(pos, 1.0)], device=device)
    loss_fn = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    loader = DataLoader(TensorDataset(x_train, y_train_t), batch_size=batch_size, shuffle=True)

    model.train()
    for _ in range(epochs):
        for xb, yb in loader:
            xb = xb.to(device, non_blocking=True)
            yb = yb.to(device, non_blocking=True)
            opt.zero_grad(set_to_none=True)
            loss = loss_fn(model(xb), yb)
            loss.backward()
            opt.step()

    out: Dict[str, Dict[str, float]] = {}
    model.eval()
    with torch.no_grad():
        for name, x in x_eval_scaled.items():
            probs = []
            for (xb,) in DataLoader(TensorDataset(x), batch_size=batch_size, shuffle=False):
                logits = model(xb.to(device, non_blocking=True))
                probs.append(torch.sigmoid(logits).cpu())
            prob = torch.cat(probs).numpy()
            out[name] = direction_metrics(y_eval[name], prob)
    return out


def select_positive(x: torch.Tensor, y: np.ndarray, meta: List[Dict]) -> Tuple[torch.Tensor, np.ndarray, List[Dict]]:
    mask = y >= 0
    idx = np.where(mask)[0]
    selected_meta = [meta[i] for i in idx] if meta else []
    return x[idx], y[idx].astype(np.int64), selected_meta


def source_only_existing_split(args, device: str) -> Dict:
    splits = {}
    for name, path in [("train", args.train_emb), ("val", args.val_emb), ("test", args.test_emb)]:
        x, y, meta = load_split(path)
        x, y, meta = select_positive(x, y, meta)
        splits[name] = (x[:, :4096], y, meta)

    return train_linear_probe(
        splits["train"][0],
        splits["train"][1],
        {"val": splits["val"][0], "test": splits["test"][0]},
        {"val": splits["val"][1], "test": splits["test"][1]},
        device=device,
        epochs=args.probe_epochs,
        batch_size=args.batch_size,
        lr=args.lr,
        weight_decay=args.weight_decay,
    )


def gene_holdout_probe(args, device: str) -> Dict:
    xs, ys, metas = [], [], []
    for path in [args.train_emb, args.val_emb, args.test_emb]:
        x, y, meta = load_split(path)
        x, y, meta = select_positive(x, y, meta)
        xs.append(x)
        ys.append(y)
        metas.extend(meta)
    x_all = torch.cat(xs, dim=0)
    y_all = np.concatenate(ys)
    groups = np.array([m["gene_a"] for m in metas])

    indices = np.arange(len(y_all))
    gss = GroupShuffleSplit(n_splits=1, test_size=args.holdout_test_size, random_state=args.seed)
    train_val_idx, test_idx = next(gss.split(indices, y_all, groups=groups))
    gss_val = GroupShuffleSplit(n_splits=1, test_size=args.holdout_val_size, random_state=args.seed + 1)
    train_idx_rel, val_idx_rel = next(gss_val.split(train_val_idx, y_all[train_val_idx], groups=groups[train_val_idx]))
    train_idx = train_val_idx[train_idx_rel]
    val_idx = train_val_idx[val_idx_rel]

    def group_info(idx: np.ndarray) -> Dict[str, int]:
        return {
            "pairs": int(len(idx)),
            "source_genes": int(len(set(groups[idx]))),
            "activation": int((y_all[idx] == 1).sum()),
            "inhibition": int((y_all[idx] == 0).sum()),
        }

    result = {
        "split": {
            "train": group_info(train_idx),
            "val": group_info(val_idx),
            "test": group_info(test_idx),
            "overlap_train_test_source_genes": int(len(set(groups[train_idx]) & set(groups[test_idx]))),
        }
    }

    eval_x = {"val": x_all[val_idx], "test": x_all[test_idx]}
    eval_y = {"val": y_all[val_idx], "test": y_all[test_idx]}
    result["pair_embedding_linear_probe"] = train_linear_probe(
        x_all[train_idx],
        y_all[train_idx],
        eval_x,
        eval_y,
        device=device,
        epochs=args.probe_epochs,
        batch_size=args.batch_size,
        lr=args.lr,
        weight_decay=args.weight_decay,
    )
    result["source_only_linear_probe"] = train_linear_probe(
        x_all[train_idx, :4096],
        y_all[train_idx],
        {"val": x_all[val_idx, :4096], "test": x_all[test_idx, :4096]},
        eval_y,
        device=device,
        epochs=args.probe_epochs,
        batch_size=args.batch_size,
        lr=args.lr,
        weight_decay=args.weight_decay,
    )
    return result


def predict_checkpoint_direction(
    model: nn.Module,
    x: torch.Tensor,
    mean: torch.Tensor,
    std: torch.Tensor,
    *,
    device: str,
    batch_size: int,
) -> np.ndarray:
    model.eval()
    probs = []
    with torch.no_grad():
        for (xb,) in DataLoader(TensorDataset(x), batch_size=batch_size, shuffle=False):
            xb = (xb.to(device, non_blocking=True) - mean) / std
            _, direction_logits = model(xb)
            probs.append(torch.sigmoid(direction_logits).cpu())
    return torch.cat(probs).numpy()


def partner_shuffle(args, device: str) -> Dict:
    x, y, _ = load_split(args.test_emb)
    x, y, _ = select_positive(x, y, [])
    norm = torch.load(args.norm_path, map_location=device, weights_only=False)
    mean = norm["mean"].to(device)
    std = norm["std"].clamp_min(1e-6).to(device)
    model = GeneInteractionMultiTask(hidden_dim=args.hidden_dim, dropout=args.dropout).to(device)
    model.load_state_dict(torch.load(args.checkpoint, map_location=device, weights_only=False))

    original = predict_checkpoint_direction(model, x, mean, std, device=device, batch_size=args.batch_size)
    original_metrics = direction_metrics(y, original)
    orig_pred = (original >= 0.5).astype(np.int64)

    rng = np.random.default_rng(args.seed)
    shuffle_rows = []
    source_shuffle_rows = []
    n = x.shape[0]
    for i in range(args.shuffle_repeats):
        perm = rng.permutation(n)

        partner_shuffled = x.clone()
        partner_shuffled[:, 4096:] = x[perm, 4096:]
        prob = predict_checkpoint_direction(model, partner_shuffled, mean, std, device=device, batch_size=args.batch_size)
        pred = (prob >= 0.5).astype(np.int64)
        shuffle_rows.append(
            {
                "repeat": i,
                "accuracy": direction_metrics(y, prob)["accuracy"],
                "auc": direction_metrics(y, prob)["auc"],
                "prob_correlation_with_original": float(np.corrcoef(original, prob)[0, 1]),
                "mean_abs_prob_delta": float(np.abs(original - prob).mean()),
                "prediction_flip_rate": float((pred != orig_pred).mean()),
            }
        )

        source_shuffled = x.clone()
        source_shuffled[:, :4096] = x[perm, :4096]
        source_prob = predict_checkpoint_direction(model, source_shuffled, mean, std, device=device, batch_size=args.batch_size)
        source_pred = (source_prob >= 0.5).astype(np.int64)
        source_shuffle_rows.append(
            {
                "repeat": i,
                "accuracy": direction_metrics(y, source_prob)["accuracy"],
                "auc": direction_metrics(y, source_prob)["auc"],
                "prob_correlation_with_original": float(np.corrcoef(original, source_prob)[0, 1]),
                "mean_abs_prob_delta": float(np.abs(original - source_prob).mean()),
                "prediction_flip_rate": float((source_pred != orig_pred).mean()),
            }
        )

    def aggregate(rows: List[Dict]) -> Dict[str, float]:
        keys = [k for k in rows[0] if k != "repeat"]
        return {f"{k}_mean": float(np.mean([r[k] for r in rows])) for k in keys} | {
            f"{k}_std": float(np.std([r[k] for r in rows])) for k in keys
        }

    return {
        "original": original_metrics,
        "partner_shuffle": {"repeats": shuffle_rows, "summary": aggregate(shuffle_rows)},
        "source_shuffle": {"repeats": source_shuffle_rows, "summary": aggregate(source_shuffle_rows)},
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train-emb", default="embedding/layer2_majority/train/embeddings_merged.pt")
    parser.add_argument("--val-emb", default="embedding/layer2_majority/val/embeddings_merged.pt")
    parser.add_argument("--test-emb", default="embedding/layer2_majority/test/embeddings_merged.pt")
    parser.add_argument("--checkpoint", default="outputs/layer2_majority_multitask_v2_alpha1_beta2/best_model.pt")
    parser.add_argument("--norm-path", default="outputs/layer2_majority_multitask_v2_alpha1_beta2/norm_params.pt")
    parser.add_argument("--output-dir", default="outputs/gene_identity_bias_check")
    parser.add_argument("--hidden-dim", type=int, default=2048)
    parser.add_argument("--dropout", type=float, default=0.3)
    parser.add_argument("--probe-epochs", type=int, default=15)
    parser.add_argument("--batch-size", type=int, default=512)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--holdout-test-size", type=float, default=0.2)
    parser.add_argument("--holdout-val-size", type=float, default=0.2)
    parser.add_argument("--shuffle-repeats", type=int, default=5)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()

    set_seed(args.seed)
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    results = {
        "config": vars(args),
        "source_only_existing_split": source_only_existing_split(args, args.device),
        "gene_a_holdout": gene_holdout_probe(args, args.device),
        "checkpoint_partner_shuffle": partner_shuffle(args, args.device),
    }

    out_json = out_dir / "gene_identity_bias_results.json"
    out_json.write_text(json.dumps(results, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(results, indent=2, ensure_ascii=False))
    print(f"\nSaved: {out_json}")


if __name__ == "__main__":
    main()
