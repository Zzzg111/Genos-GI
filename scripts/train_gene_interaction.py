#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Gene interaction multi-task MLP training.

Tasks:
- Head 1: interaction detection, label >= 0 vs label == -1
- Head 2: direction prediction on positive pairs, activation(1) vs inhibition(0)

WandB project: geneinteraction-v1
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import warnings
from typing import Dict, List, Tuple

warnings.filterwarnings("ignore")

import numpy as np

# Some embeddings were serialized with NumPy 2.x module names. This lets older
# environments unpickle them without changing the saved .pt files.
try:
    import numpy.core as _np_core

    sys.modules.setdefault("numpy._core", _np_core)
    if hasattr(_np_core, "multiarray"):
        sys.modules.setdefault("numpy._core.multiarray", _np_core.multiarray)
except Exception:
    pass

import pandas as pd
import torch
import torch.nn as nn
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    confusion_matrix,
    f1_score,
    matthews_corrcoef,
    precision_score,
    recall_score,
    roc_auc_score,
)
from torch.utils.data import DataLoader, TensorDataset


# ==============================================================================
# Model
# ==============================================================================
class GeneInteractionMultiTask(nn.Module):
    """Shared MLP with separate interaction and direction heads."""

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

        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.kaiming_normal_(m.weight, nonlinearity="relu")
                if m.bias is not None:
                    nn.init.zeros_(m.bias)

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        shared_feat = self.shared(x)
        interact_logits = self.interact_head(shared_feat).squeeze(-1)
        direction_logits = self.direction_head(shared_feat).squeeze(-1)
        return interact_logits, direction_logits


# ==============================================================================
# Data and labels
# ==============================================================================
def label_name(label: int) -> str:
    if label == 1:
        return "activation"
    if label == 0:
        return "inhibition"
    if label == -1:
        return "no_interaction"
    return f"unknown_{label}"


def load_split_embeddings(pt_path: str) -> Tuple[torch.Tensor, torch.Tensor, List[Dict]]:
    """Load one embedding split.

    Original labels:
    - -1: no_interaction
    -  0: inhibition
    -  1: activation
    """
    data = torch.load(pt_path, weights_only=False)
    embeddings = torch.stack([d["embedding"] for d in data])
    labels = torch.tensor([int(d["label"]) for d in data], dtype=torch.float32)
    metadata = []
    base_keys = {
        "embedding",
        "pair_id",
        "gene_a",
        "gene_b",
        "gene_a_name",
        "gene_b_name",
        "label",
        "idx",
    }
    for d in data:
        meta = {
            "pair_id": d.get("pair_id", ""),
            "gene_a": d.get("gene_a", ""),
            "gene_b": d.get("gene_b", ""),
            "gene_a_name": d.get("gene_a_name", ""),
            "gene_b_name": d.get("gene_b_name", ""),
            "label": int(d.get("label", 0)),
            "idx": int(d.get("idx", 0)),
        }
        for key, value in d.items():
            if key not in base_keys:
                meta[key] = value
        metadata.append(meta)
    return embeddings, labels, metadata


def class_counts(labels: torch.Tensor) -> Dict[str, int]:
    return {
        "activation": int((labels == 1).sum().item()),
        "inhibition": int((labels == 0).sum().item()),
        "no_interaction": int((labels == -1).sum().item()),
    }


def print_split_counts(name: str, labels: torch.Tensor) -> None:
    counts = class_counts(labels)
    print(
        f"   {name:<5}: {len(labels)} "
        f"(activation={counts['activation']}, "
        f"inhibition={counts['inhibition']}, "
        f"no_interaction={counts['no_interaction']})"
    )


# ==============================================================================
# Metrics
# ==============================================================================
def sigmoid_np(logits: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(logits, -500, 500)))


def safe_roc_auc(y_true: np.ndarray, y_score: np.ndarray) -> float:
    try:
        return float(roc_auc_score(y_true, y_score))
    except Exception:
        return 0.5


def safe_auc_pr(y_true: np.ndarray, y_score: np.ndarray) -> float:
    try:
        return float(average_precision_score(y_true, y_score))
    except Exception:
        return 0.5


def compute_metrics(
    interact_logits: np.ndarray,
    direction_logits: np.ndarray,
    labels: np.ndarray,
    threshold: float = 0.5,
) -> Dict[str, float]:
    """Compute interaction metrics from interact logits and direction metrics from direction logits."""
    labels_int = labels.astype(int)
    interact_probs = sigmoid_np(interact_logits)
    direction_probs = sigmoid_np(direction_logits)
    metrics: Dict[str, float] = {}

    # Interaction detection: positive pairs are activation/inhibition.
    binary_labels = (labels_int >= 0).astype(int)
    binary_preds = (interact_probs >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(binary_labels, binary_preds, labels=[0, 1]).ravel()

    metrics["interact_auc"] = safe_roc_auc(binary_labels, interact_probs)
    metrics["interact_auc_pr"] = safe_auc_pr(binary_labels, interact_probs)
    metrics["interact_mcc"] = float(matthews_corrcoef(binary_labels, binary_preds))
    metrics["interact_f1"] = float(f1_score(binary_labels, binary_preds, zero_division=0))
    metrics["interact_precision"] = float(precision_score(binary_labels, binary_preds, zero_division=0))
    metrics["interact_recall"] = float(recall_score(binary_labels, binary_preds, zero_division=0))
    metrics["interact_accuracy"] = float(accuracy_score(binary_labels, binary_preds))
    metrics["interact_specificity"] = float(tn / (tn + fp)) if (tn + fp) > 0 else 0.0
    metrics["interact_tn"] = int(tn)
    metrics["interact_fp"] = int(fp)
    metrics["interact_fn"] = int(fn)
    metrics["interact_tp"] = int(tp)
    metrics["overall_recall"] = metrics["interact_accuracy"]

    neg_mask = labels_int == -1
    pos_mask = labels_int >= 0
    if neg_mask.any():
        metrics["no_interaction_mean_prob"] = float(interact_probs[neg_mask].mean())
    if pos_mask.any():
        metrics["interaction_mean_prob"] = float(interact_probs[pos_mask].mean())
    if neg_mask.any() and pos_mask.any():
        metrics["interact_prob_separation"] = float(interact_probs[pos_mask].mean() - interact_probs[neg_mask].mean())

    # Direction prediction: only known positive pairs.
    if pos_mask.sum() > 0:
        dir_labels = labels_int[pos_mask]
        dir_probs = direction_probs[pos_mask]
        dir_preds = (dir_probs >= threshold).astype(int)
        dir_tn, dir_fp, dir_fn, dir_tp = confusion_matrix(dir_labels, dir_preds, labels=[0, 1]).ravel()

        metrics["dir_accuracy"] = float(accuracy_score(dir_labels, dir_preds))
        metrics["dir_auc"] = safe_roc_auc(dir_labels, dir_probs)
        metrics["dir_auc_pr"] = safe_auc_pr(dir_labels, dir_probs)
        metrics["dir_mcc"] = float(matthews_corrcoef(dir_labels, dir_preds))
        metrics["dir_f1"] = float(f1_score(dir_labels, dir_preds, zero_division=0))
        metrics["dir_act_recall"] = float(recall_score(dir_labels, dir_preds, pos_label=1, zero_division=0))
        metrics["dir_inh_recall"] = float(recall_score(dir_labels, dir_preds, pos_label=0, zero_division=0))
        metrics["dir_inh_as_inh"] = int(dir_tn)
        metrics["dir_inh_as_act"] = int(dir_fp)
        metrics["dir_act_as_inh"] = int(dir_fn)
        metrics["dir_act_as_act"] = int(dir_tp)

        act_mask = labels_int == 1
        inh_mask = labels_int == 0
        if act_mask.any():
            metrics["dir_activation_mean_prob"] = float(direction_probs[act_mask].mean())
        if inh_mask.any():
            metrics["dir_inhibition_mean_prob"] = float(direction_probs[inh_mask].mean())
        if act_mask.any() and inh_mask.any():
            metrics["dir_prob_separation"] = float(direction_probs[act_mask].mean() - direction_probs[inh_mask].mean())
    else:
        metrics["dir_accuracy"] = 0.0
        metrics["dir_auc"] = 0.5
        metrics["dir_auc_pr"] = 0.5
        metrics["dir_mcc"] = 0.0
        metrics["dir_f1"] = 0.0
        metrics["dir_act_recall"] = 0.0
        metrics["dir_inh_recall"] = 0.0

    return metrics


def format_metrics(m: Dict[str, float], prefix: str = "") -> str:
    p = f"{prefix} " if prefix else ""
    return "\n".join(
        [
            (
                f"  {p}[互作检测] MCC:{m.get('interact_mcc', 0):.4f}  "
                f"AUC:{m.get('interact_auc', 0):.4f}  "
                f"F1:{m.get('interact_f1', 0):.4f}  "
                f"Recall:{m.get('interact_recall', 0):.4f}  "
                f"Spec:{m.get('interact_specificity', 0):.4f}"
            ),
            (
                f"  {p}[方向预测] Acc:{m.get('dir_accuracy', 0):.4f}  "
                f"AUC:{m.get('dir_auc', 0):.4f}  "
                f"MCC:{m.get('dir_mcc', 0):.4f}  "
                f"act_recall:{m.get('dir_act_recall', 0):.4f}  "
                f"inh_recall:{m.get('dir_inh_recall', 0):.4f}"
            ),
        ]
    )


# ==============================================================================
# Shared training/evaluation helpers
# ==============================================================================
def normalize_splits(
    X_train: torch.Tensor,
    X_val: torch.Tensor,
    X_test: torch.Tensor,
    output_dir: str,
    resume: bool = False,
    norm_path: str | None = None,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    output_norm_path = os.path.join(output_dir, "norm_params.pt")
    source_norm_path = norm_path or output_norm_path

    if norm_path is not None or (resume and os.path.exists(source_norm_path)):
        print(f"  Loading norm params: {source_norm_path}")
        norm = torch.load(source_norm_path, weights_only=False)
        mean, std = norm["mean"], norm["std"]
        if source_norm_path != output_norm_path:
            torch.save({"mean": mean, "std": std}, output_norm_path)
    else:
        mean = X_train.mean(dim=0)
        std = X_train.std(dim=0) + 1e-8
        torch.save({"mean": mean, "std": std}, output_norm_path)

    return (X_train - mean) / std, (X_val - mean) / std, (X_test - mean) / std


def make_loaders(
    X_train: torch.Tensor,
    y_train: torch.Tensor,
    X_val: torch.Tensor,
    y_val: torch.Tensor,
    X_test: torch.Tensor,
    y_test: torch.Tensor,
    batch_size: int,
) -> Tuple[DataLoader, DataLoader, DataLoader, DataLoader]:
    y_train_binary = (y_train >= 0).float()
    y_val_binary = (y_val >= 0).float()
    y_test_binary = (y_test >= 0).float()

    train_ds = TensorDataset(X_train, y_train_binary, y_train)
    val_ds = TensorDataset(X_val, y_val_binary, y_val)
    test_ds = TensorDataset(X_test, y_test_binary, y_test)

    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, drop_last=False)
    train_eval_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=False)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False)
    test_loader = DataLoader(test_ds, batch_size=batch_size, shuffle=False)
    return train_loader, train_eval_loader, val_loader, test_loader


def evaluate_model(
    model: nn.Module,
    loader: DataLoader,
    device: torch.device,
    criterion_interact: nn.Module,
    criterion_direction: nn.Module,
    alpha: float,
    beta: float,
    threshold: float,
) -> Tuple[Dict[str, float], np.ndarray, np.ndarray, np.ndarray]:
    model.eval()
    interact_logits_list: List[np.ndarray] = []
    direction_logits_list: List[np.ndarray] = []
    labels_list: List[np.ndarray] = []
    losses: List[float] = []

    with torch.no_grad():
        for xb, yb_binary, yb_orig in loader:
            xb = xb.to(device)
            yb_binary = yb_binary.to(device)
            yb_orig = yb_orig.to(device)
            interact_logits, direction_logits = model(xb)

            loss_interact = criterion_interact(interact_logits, yb_binary)
            pos_mask = yb_orig >= 0
            if pos_mask.sum() > 0:
                direction_labels = (yb_orig[pos_mask] == 1).float()
                loss_direction = criterion_direction(direction_logits[pos_mask], direction_labels)
            else:
                loss_direction = torch.tensor(0.0, device=device)
            losses.append((alpha * loss_interact + beta * loss_direction).item())

            interact_logits_list.append(interact_logits.cpu().numpy())
            direction_logits_list.append(direction_logits.cpu().numpy())
            labels_list.append(yb_orig.cpu().numpy())

    interact_arr = np.concatenate(interact_logits_list)
    direction_arr = np.concatenate(direction_logits_list)
    labels_arr = np.concatenate(labels_list)
    metrics = compute_metrics(interact_arr, direction_arr, labels_arr, threshold)
    metrics["loss"] = float(np.mean(losses)) if losses else 0.0
    return metrics, interact_arr, direction_arr, labels_arr


def save_predictions(
    output_dir: str,
    split_name: str,
    interact_logits: np.ndarray,
    direction_logits: np.ndarray,
    labels: np.ndarray,
    metadata: List[Dict],
    threshold: float,
) -> None:
    interact_probs = sigmoid_np(interact_logits)
    direction_probs = sigmoid_np(direction_logits)
    pred_interact = (interact_probs >= threshold).astype(int)
    pred_direction = (direction_probs >= threshold).astype(int)

    rows = []
    for i, meta in enumerate(metadata):
        if pred_interact[i] == 0:
            pred_label = "no_interaction"
        else:
            pred_label = "activation" if pred_direction[i] == 1 else "inhibition"
        rows.append(
            {
                **meta,
                "interact_logit": float(interact_logits[i]),
                "direction_logit": float(direction_logits[i]),
                "interact_prob": float(interact_probs[i]),
                "direction_prob": float(direction_probs[i]),
                "pred_interact": int(pred_interact[i]),
                "pred_direction": int(pred_direction[i]),
                "pred_label": pred_label,
                "true_label": label_name(int(labels[i])),
            }
        )
    pd.DataFrame(rows).to_csv(os.path.join(output_dir, f"{split_name}_predictions.csv"), index=False)


def save_outputs(
    output_dir: str,
    results: Dict,
    split_outputs: Dict[str, Tuple[np.ndarray, np.ndarray, np.ndarray, List[Dict]]],
    threshold: float,
) -> None:
    with open(os.path.join(output_dir, "test_results.json"), "w") as f:
        json.dump(results, f, indent=2)

    for split_name, (interact_logits, direction_logits, labels, meta) in split_outputs.items():
        save_predictions(output_dir, split_name, interact_logits, direction_logits, labels, meta, threshold)


def load_all_splits(
    train_emb_path: str,
    val_emb_path: str,
    test_emb_path: str,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, List[Dict], List[Dict], List[Dict]]:
    print("\nLoading data...")
    X_train, y_train, meta_train = load_split_embeddings(train_emb_path)
    X_val, y_val, meta_val = load_split_embeddings(val_emb_path)
    X_test, y_test, meta_test = load_split_embeddings(test_emb_path)
    print_split_counts("Train", y_train)
    print_split_counts("Val", y_val)
    print_split_counts("Test", y_test)
    print(f"   Embedding dim: {X_train.shape[1]}")
    return X_train, y_train, X_val, y_val, X_test, y_test, meta_train, meta_val, meta_test


def build_config(
    train_emb_path: str,
    val_emb_path: str,
    test_emb_path: str,
    output_dir: str,
    input_dim: int,
    hidden_dim: int,
    dropout: float,
    epochs: int,
    lr: float,
    batch_size: int,
    weight_decay: float,
    scheduler_type: str,
    patience: int,
    threshold: float,
    alpha: float,
    beta: float,
    eval_version: str,
    device: torch.device,
    train_size: int,
    val_size: int,
    test_size: int,
    mode: str,
    checkpoint: str | None = None,
    norm_path: str | None = None,
    window_size_tag: str | None = None,
    window_policy: str | None = None,
    baseline_tag: str | None = None,
) -> Dict:
    config = {
        "mode": mode,
        "input_dim": input_dim,
        "hidden_dim": hidden_dim,
        "dropout": dropout,
        "lr": lr,
        "batch_size": batch_size,
        "weight_decay": weight_decay,
        "scheduler_type": scheduler_type,
        "epochs": epochs,
        "threshold": threshold,
        "patience": patience,
        "alpha": alpha,
        "beta": beta,
        "eval_version": eval_version,
        "device": str(device),
        "train_size": train_size,
        "val_size": val_size,
        "test_size": test_size,
        "pos_neg_ratio": "1:1 (balanced)",
        "train_emb": train_emb_path,
        "val_emb": val_emb_path,
        "test_emb": test_emb_path,
        "output_dir": output_dir,
        "checkpoint": checkpoint,
        "norm_path": norm_path,
    }
    if window_size_tag is not None:
        config["window_size_tag"] = window_size_tag
    if window_policy is not None:
        config["window_policy"] = window_policy
    if baseline_tag is not None:
        config["baseline_tag"] = baseline_tag
    return config


# ==============================================================================
# Training and eval-only entry points
# ==============================================================================
def train(
    train_emb_path: str,
    val_emb_path: str,
    test_emb_path: str,
    output_dir: str,
    hidden_dim: int = 2048,
    dropout: float = 0.3,
    epochs: int = 400,
    lr: float = 5e-4,
    batch_size: int = 128,
    weight_decay: float = 1e-3,
    scheduler_type: str = "fixed",
    patience: int = 20,
    threshold: float = 0.5,
    alpha: float = 1.0,
    beta: float = 3.0,
    eval_version: str = "v2_direction_head",
    device: str | None = None,
    use_wandb: bool = False,
    wandb_project: str = "geneinteraction-v1",
    wandb_run_name: str | None = None,
    wandb_entity: str | None = None,
    resume: bool = False,
    norm_path: str | None = None,
    window_size_tag: str | None = None,
    window_policy: str | None = None,
    baseline_tag: str | None = None,
) -> Dict:
    os.makedirs(output_dir, exist_ok=True)
    device_obj = torch.device(device) if device is not None else torch.device("cuda" if torch.cuda.is_available() else "cpu")

    X_train, y_train, X_val, y_val, X_test, y_test, meta_train, meta_val, meta_test = load_all_splits(
        train_emb_path, val_emb_path, test_emb_path
    )
    X_train, X_val, X_test = normalize_splits(X_train, X_val, X_test, output_dir, resume=resume, norm_path=norm_path)
    train_loader, train_eval_loader, val_loader, test_loader = make_loaders(
        X_train, y_train, X_val, y_val, X_test, y_test, batch_size
    )

    config = build_config(
        train_emb_path,
        val_emb_path,
        test_emb_path,
        output_dir,
        input_dim=X_train.shape[1],
        hidden_dim=hidden_dim,
        dropout=dropout,
        epochs=epochs,
        lr=lr,
        batch_size=batch_size,
        weight_decay=weight_decay,
        scheduler_type=scheduler_type,
        patience=patience,
        threshold=threshold,
        alpha=alpha,
        beta=beta,
        eval_version=eval_version,
        device=device_obj,
        train_size=len(X_train),
        val_size=len(X_val),
        test_size=len(X_test),
        mode="train",
        norm_path=norm_path,
        window_size_tag=window_size_tag,
        window_policy=window_policy,
        baseline_tag=baseline_tag,
    )

    if use_wandb:
        import wandb

        wandb.init(project=wandb_project, entity=wandb_entity, name=wandb_run_name, config=config)
        wandb.define_metric("epoch")
        wandb.define_metric("*", step_metric="epoch")

    print("\n" + "=" * 80)
    print("Gene Interaction Multi-task MLP Training")
    print(f"  Device: {device_obj}")
    print(f"  Hidden: {hidden_dim}, Dropout: {dropout}")
    print(f"  LR: {lr}, Batch: {batch_size}, WD: {weight_decay}")
    print(f"  Scheduler: {scheduler_type}, Epochs: {epochs}, Threshold: {threshold}")
    print(f"  Loss: alpha*L_interact + beta*L_direction = {alpha}*L_i + {beta}*L_d")
    print(f"  Eval version: {eval_version}")
    print("=" * 80)

    model = GeneInteractionMultiTask(input_dim=X_train.shape[1], hidden_dim=hidden_dim, dropout=dropout).to(device_obj)
    if resume:
        best_path = os.path.join(output_dir, "best_model.pt")
        if os.path.exists(best_path):
            print(f"  Resuming from: {best_path}")
            model.load_state_dict(torch.load(best_path, map_location=device_obj, weights_only=False))

    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    scheduler = None
    if scheduler_type == "plateau":
        scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode="max", factor=0.5, patience=patience // 2)

    criterion_interact = nn.BCEWithLogitsLoss()
    criterion_direction = nn.BCEWithLogitsLoss()
    best_val_interact_mcc = -1.0
    best_epoch = 0
    best_state = None
    epoch_history: List[Dict] = []

    for epoch in range(epochs):
        model.train()
        train_losses = []
        for xb, yb_binary, yb_orig in train_loader:
            xb = xb.to(device_obj)
            yb_binary = yb_binary.to(device_obj)
            yb_orig = yb_orig.to(device_obj)

            optimizer.zero_grad()
            interact_logits, direction_logits = model(xb)
            loss_interact = criterion_interact(interact_logits, yb_binary)

            pos_mask = yb_orig >= 0
            if pos_mask.sum() > 0:
                direction_labels = (yb_orig[pos_mask] == 1).float()
                loss_direction = criterion_direction(direction_logits[pos_mask], direction_labels)
            else:
                loss_direction = torch.tensor(0.0, device=device_obj)

            loss = alpha * loss_interact + beta * loss_direction
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            train_losses.append(loss.item())

        train_m, _, _, _ = evaluate_model(
            model, train_eval_loader, device_obj, criterion_interact, criterion_direction, alpha, beta, threshold
        )
        val_m, _, _, _ = evaluate_model(model, val_loader, device_obj, criterion_interact, criterion_direction, alpha, beta, threshold)
        test_m, _, _, _ = evaluate_model(model, test_loader, device_obj, criterion_interact, criterion_direction, alpha, beta, threshold)
        train_m["loss"] = float(np.mean(train_losses)) if train_losses else train_m["loss"]

        if scheduler is not None:
            scheduler.step(val_m["interact_mcc"])
        current_lr = optimizer.param_groups[0]["lr"]

        if use_wandb:
            import wandb

            wandb_log = {"epoch": epoch + 1, "lr": current_lr}
            wandb_log.update({f"train/{k}": v for k, v in train_m.items()})
            wandb_log.update({f"val/{k}": v for k, v in val_m.items()})
            wandb_log.update({f"test/{k}": v for k, v in test_m.items()})
            wandb.log(wandb_log)

        epoch_rec = {
            "epoch": epoch + 1,
            "train": train_m,
            "val": val_m,
            "test": test_m,
            "lr": current_lr,
        }
        epoch_history.append(epoch_rec)

        if val_m["interact_mcc"] > best_val_interact_mcc:
            best_val_interact_mcc = val_m["interact_mcc"]
            best_epoch = epoch + 1
            best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
            torch.save(best_state, os.path.join(output_dir, "best_model.pt"))

        if (epoch + 1) % 10 == 0 or epoch == 0:
            print(f"\n{'=' * 90}")
            print(f"  Epoch {epoch + 1:3d}/{epochs} | LR: {current_lr:.2e} | Best Val Interact-MCC: {best_val_interact_mcc:.4f}")
            print(f"{'=' * 90}")
            print(f"  [train] Loss:{train_m['loss']:.4f}")
            print(format_metrics(train_m, "[train]"))
            print(f"  [val]   Loss:{val_m['loss']:.4f}")
            print(format_metrics(val_m, "[val]  "))
            print(f"  [test]  Loss:{test_m['loss']:.4f}")
            print(format_metrics(test_m, "[test] "))
            print(f"{'=' * 90}")

    print(f"\nTraining done: {epochs} epochs (best val interact-MCC: {best_val_interact_mcc:.4f} @ epoch {best_epoch})")
    if best_state is not None:
        model.load_state_dict(best_state)

    final_train, train_interact, train_direction, train_labels = evaluate_model(
        model, train_eval_loader, device_obj, criterion_interact, criterion_direction, alpha, beta, threshold
    )
    final_val, val_interact, val_direction, val_labels = evaluate_model(
        model, val_loader, device_obj, criterion_interact, criterion_direction, alpha, beta, threshold
    )
    final_test, test_interact, test_direction, test_labels = evaluate_model(
        model, test_loader, device_obj, criterion_interact, criterion_direction, alpha, beta, threshold
    )

    print("\n" + "=" * 90)
    print("Final Test Results (Best Model by Val Interact-MCC)")
    print("=" * 90)
    print(format_metrics(final_test, "[test]"))
    print(f"  Loss: {final_test.get('loss', 'N/A')}")
    print("=" * 90)

    best_epoch_eval = next((rec for rec in epoch_history if rec["epoch"] == best_epoch), None)
    results = {
        "best_epoch": best_epoch,
        "best_val_interact_mcc": float(best_val_interact_mcc),
        "final_eval": {
            "test_metrics": final_test,
            "val_metrics": final_val,
            "train_metrics": final_train,
        },
        "best_epoch_eval": best_epoch_eval,
        "epoch_history": [
            {
                "epoch": rec["epoch"],
                "val_interact_mcc": rec["val"].get("interact_mcc"),
                "val_interact_auc": rec["val"].get("interact_auc"),
                "val_dir_mcc": rec["val"].get("dir_mcc"),
                "val_dir_auc": rec["val"].get("dir_auc"),
                "lr": rec["lr"],
            }
            for rec in epoch_history
        ],
        "config": config,
    }
    save_outputs(
        output_dir,
        results,
        {
            "test": (test_interact, test_direction, test_labels, meta_test),
            "val": (val_interact, val_direction, val_labels, meta_val),
            "train": (train_interact, train_direction, train_labels, meta_train),
        },
        threshold,
    )
    print(f"\nDone. Results saved to: {output_dir}")

    if use_wandb:
        import wandb

        final_log = {f"final_test/{k}": v for k, v in final_test.items()}
        final_log.update({f"final_val/{k}": v for k, v in final_val.items()})
        wandb.log(final_log)
        wandb.finish()

    return results


def eval_only(
    train_emb_path: str,
    val_emb_path: str,
    test_emb_path: str,
    output_dir: str,
    checkpoint: str,
    norm_path: str,
    hidden_dim: int = 2048,
    dropout: float = 0.3,
    batch_size: int = 128,
    threshold: float = 0.5,
    alpha: float = 1.0,
    beta: float = 3.0,
    eval_version: str = "v2_direction_head",
    device: str | None = None,
    window_size_tag: str | None = None,
    window_policy: str | None = None,
    baseline_tag: str | None = None,
) -> Dict:
    os.makedirs(output_dir, exist_ok=True)
    device_obj = torch.device(device) if device is not None else torch.device("cuda" if torch.cuda.is_available() else "cpu")

    X_train, y_train, X_val, y_val, X_test, y_test, meta_train, meta_val, meta_test = load_all_splits(
        train_emb_path, val_emb_path, test_emb_path
    )
    X_train, X_val, X_test = normalize_splits(X_train, X_val, X_test, output_dir, norm_path=norm_path)
    _, train_eval_loader, val_loader, test_loader = make_loaders(X_train, y_train, X_val, y_val, X_test, y_test, batch_size)

    config = build_config(
        train_emb_path,
        val_emb_path,
        test_emb_path,
        output_dir,
        input_dim=X_train.shape[1],
        hidden_dim=hidden_dim,
        dropout=dropout,
        epochs=0,
        lr=0.0,
        batch_size=batch_size,
        weight_decay=0.0,
        scheduler_type="fixed",
        patience=0,
        threshold=threshold,
        alpha=alpha,
        beta=beta,
        eval_version=eval_version,
        device=device_obj,
        train_size=len(X_train),
        val_size=len(X_val),
        test_size=len(X_test),
        mode="eval_only",
        checkpoint=checkpoint,
        norm_path=norm_path,
        window_size_tag=window_size_tag,
        window_policy=window_policy,
        baseline_tag=baseline_tag,
    )

    model = GeneInteractionMultiTask(input_dim=X_train.shape[1], hidden_dim=hidden_dim, dropout=dropout).to(device_obj)
    print(f"  Loading checkpoint: {checkpoint}")
    model.load_state_dict(torch.load(checkpoint, map_location=device_obj, weights_only=False))

    criterion_interact = nn.BCEWithLogitsLoss()
    criterion_direction = nn.BCEWithLogitsLoss()
    final_train, train_interact, train_direction, train_labels = evaluate_model(
        model, train_eval_loader, device_obj, criterion_interact, criterion_direction, alpha, beta, threshold
    )
    final_val, val_interact, val_direction, val_labels = evaluate_model(
        model, val_loader, device_obj, criterion_interact, criterion_direction, alpha, beta, threshold
    )
    final_test, test_interact, test_direction, test_labels = evaluate_model(
        model, test_loader, device_obj, criterion_interact, criterion_direction, alpha, beta, threshold
    )

    results = {
        "best_epoch": None,
        "best_val_interact_mcc": None,
        "final_eval": {
            "test_metrics": final_test,
            "val_metrics": final_val,
            "train_metrics": final_train,
        },
        "best_epoch_eval": None,
        "epoch_history": [],
        "config": config,
    }
    save_outputs(
        output_dir,
        results,
        {
            "test": (test_interact, test_direction, test_labels, meta_test),
            "val": (val_interact, val_direction, val_labels, meta_val),
            "train": (train_interact, train_direction, train_labels, meta_train),
        },
        threshold,
    )

    print("\n" + "=" * 90)
    print("Eval-only Test Results")
    print("=" * 90)
    print(format_metrics(final_test, "[test]"))
    print("=" * 90)
    print(f"\nDone. Results saved to: {output_dir}")
    return results


# ==============================================================================
# Main
# ==============================================================================
def main() -> None:
    parser = argparse.ArgumentParser(description="Gene Interaction Multi-task MLP Training")
    parser.add_argument("--train-emb", type=str, required=True)
    parser.add_argument("--val-emb", type=str, required=True)
    parser.add_argument("--test-emb", type=str, required=True)
    parser.add_argument("--output-dir", type=str, required=True)
    parser.add_argument("--hidden-dim", type=int, default=2048)
    parser.add_argument("--dropout", type=float, default=0.3)
    parser.add_argument("--epochs", type=int, default=400)
    parser.add_argument("--lr", type=float, default=5e-4)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--weight-decay", type=float, default=1e-3)
    parser.add_argument("--scheduler-type", type=str, default="fixed", choices=["plateau", "fixed"])
    parser.add_argument("--patience", type=int, default=20)
    parser.add_argument("--threshold", type=float, default=0.5)
    parser.add_argument("--alpha", type=float, default=1.0)
    parser.add_argument("--beta", type=float, default=3.0)
    parser.add_argument("--eval-version", type=str, default="v2_direction_head")
    parser.add_argument("--eval-only", action="store_true")
    parser.add_argument("--checkpoint", type=str, default=None)
    parser.add_argument("--norm-path", type=str, default=None)
    parser.add_argument("--device", type=str, default=None)
    parser.add_argument("--use-wandb", action="store_true")
    parser.add_argument("--wandb-project", type=str, default="geneinteraction-v1")
    parser.add_argument("--wandb-run-name", type=str, default=None)
    parser.add_argument("--wandb-entity", type=str, default=None)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--window-size-tag", type=str, default=None)
    parser.add_argument("--window-policy", type=str, default=None)
    parser.add_argument("--baseline-tag", type=str, default=None)
    args = parser.parse_args()

    if args.eval_only:
        if not args.checkpoint:
            parser.error("--eval-only requires --checkpoint")
        if not args.norm_path:
            parser.error("--eval-only requires --norm-path")
        eval_only(
            train_emb_path=args.train_emb,
            val_emb_path=args.val_emb,
            test_emb_path=args.test_emb,
            output_dir=args.output_dir,
            checkpoint=args.checkpoint,
            norm_path=args.norm_path,
            hidden_dim=args.hidden_dim,
            dropout=args.dropout,
            batch_size=args.batch_size,
            threshold=args.threshold,
            alpha=args.alpha,
            beta=args.beta,
            eval_version=args.eval_version,
            device=args.device,
            window_size_tag=args.window_size_tag,
            window_policy=args.window_policy,
            baseline_tag=args.baseline_tag,
        )
    else:
        train(
            train_emb_path=args.train_emb,
            val_emb_path=args.val_emb,
            test_emb_path=args.test_emb,
            output_dir=args.output_dir,
            hidden_dim=args.hidden_dim,
            dropout=args.dropout,
            epochs=args.epochs,
            lr=args.lr,
            batch_size=args.batch_size,
            weight_decay=args.weight_decay,
            scheduler_type=args.scheduler_type,
            patience=args.patience,
            threshold=args.threshold,
            alpha=args.alpha,
            beta=args.beta,
            eval_version=args.eval_version,
            device=args.device,
            use_wandb=args.use_wandb,
            wandb_project=args.wandb_project,
            wandb_run_name=args.wandb_run_name,
            wandb_entity=args.wandb_entity,
            resume=args.resume,
            norm_path=args.norm_path,
            window_size_tag=args.window_size_tag,
            window_policy=args.window_policy,
            baseline_tag=args.baseline_tag,
        )


if __name__ == "__main__":
    main()
