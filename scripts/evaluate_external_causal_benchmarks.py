#!/usr/bin/env python3
"""Evaluate Genos-GI external causal benchmark predictions."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import (
    average_precision_score,
    balanced_accuracy_score,
    f1_score,
    matthews_corrcoef,
    precision_score,
    recall_score,
    roc_auc_score,
)


SEED_DEFAULT = 20260804


def safe_auc(y_true: np.ndarray, y_score: np.ndarray) -> float:
    try:
        if len(np.unique(y_true)) < 2:
            return np.nan
        return float(roc_auc_score(y_true, y_score))
    except Exception:
        return np.nan


def safe_ap(y_true: np.ndarray, y_score: np.ndarray) -> float:
    try:
        if len(np.unique(y_true)) < 2:
            return np.nan
        return float(average_precision_score(y_true, y_score))
    except Exception:
        return np.nan


def direction_metrics(df: pd.DataFrame, threshold: float = 0.5) -> dict:
    valid = df[df["true_label"].isin(["activation", "inhibition"])].copy()
    y = valid["true_label"].map({"inhibition": 0, "activation": 1}).astype(int).to_numpy()
    score = pd.to_numeric(valid["direction_prob"], errors="coerce").to_numpy()
    pred = (score >= threshold).astype(int)
    return {
        "n_pairs": int(len(valid)),
        "activation": int((y == 1).sum()) if len(valid) else 0,
        "inhibition": int((y == 0).sum()) if len(valid) else 0,
        "direction_accuracy": float((pred == y).mean()) if len(valid) else np.nan,
        "balanced_accuracy": float(balanced_accuracy_score(y, pred)) if len(np.unique(y)) == 2 else np.nan,
        "roc_auc": safe_auc(y, score),
        "mcc": float(matthews_corrcoef(y, pred)) if len(valid) else np.nan,
        "f1": float(f1_score(y, pred, zero_division=0)) if len(valid) else np.nan,
        "activation_recall": float(recall_score(y, pred, pos_label=1, zero_division=0)) if len(valid) else np.nan,
        "inhibition_recall": float(recall_score(y, pred, pos_label=0, zero_division=0)) if len(valid) else np.nan,
        "threshold": threshold,
    }


def positive_only_recovery_metrics(df: pd.DataFrame, direction_threshold: float = 0.5, interact_threshold: float = 0.3) -> dict:
    valid = df[df["true_label"].isin(["activation", "inhibition"])].copy()
    y = valid["true_label"].map({"inhibition": 0, "activation": 1}).astype(int).to_numpy()
    score = pd.to_numeric(valid["direction_prob"], errors="coerce").to_numpy()
    pred_dir = (score >= direction_threshold).astype(int)
    correct_dir = pred_dir == y
    out = direction_metrics(valid, direction_threshold)
    out.update(
        {
            "interact_threshold": interact_threshold,
            "metric_semantics": "positive-only signed causal recovery; no true negative accuracy is computed",
        }
    )
    if "interact_prob" not in valid.columns or valid.empty:
        out.update(
            {
                "positive_interaction_recall": np.nan,
                "signed_positive_recovery": np.nan,
                "direction_accuracy_among_called_interactions": np.nan,
            }
        )
        return out
    interact_score = pd.to_numeric(valid["interact_prob"], errors="coerce").to_numpy()
    called_interaction = interact_score >= interact_threshold
    out.update(
        {
            "positive_interaction_recall": float(called_interaction.mean()) if len(valid) else np.nan,
            "signed_positive_recovery": float((called_interaction & correct_dir).mean()) if len(valid) else np.nan,
            "direction_accuracy_among_called_interactions": float(correct_dir[called_interaction].mean())
            if called_interaction.any()
            else np.nan,
        }
    )
    return out


def add_kegg_gene_universe_strata(df: pd.DataFrame, kegg_path: Path) -> pd.DataFrame:
    out = df.copy()
    if out.empty:
        out["kegg_gene_stratum"] = []
        return out
    if not kegg_path.exists():
        out["kegg_gene_stratum"] = "kegg_gene_universe_unavailable"
        return out
    kegg = pd.read_csv(kegg_path, sep="\t", dtype=str, low_memory=False)
    genes = set(kegg.get("source_ensembl", pd.Series(dtype=str)).dropna().astype(str))
    genes |= set(kegg.get("target_ensembl", pd.Series(dtype=str)).dropna().astype(str))
    src_in = out["source_ensembl"].astype(str).isin(genes)
    tgt_in = out["target_ensembl"].astype(str).isin(genes)
    out["kegg_gene_stratum"] = np.select(
        [src_in & tgt_in, src_in & ~tgt_in, ~src_in & tgt_in],
        [
            "both_genes_in_kegg_gene_universe",
            "source_gene_only_in_kegg_gene_universe",
            "target_gene_only_in_kegg_gene_universe",
        ],
        default="neither_gene_in_kegg_gene_universe",
    )
    return out


def pu_metrics(df: pd.DataFrame, threshold: float = 0.3) -> dict:
    valid = df[df["true_label"].isin(["activation", "inhibition", "unlabeled", "no_interaction"])].copy()
    y = valid["true_label"].isin(["activation", "inhibition"]).astype(int).to_numpy()
    score = pd.to_numeric(valid["interact_prob"], errors="coerce").to_numpy()
    pred = (score >= threshold).astype(int)
    p_count = int(y.sum())
    n = len(valid)
    order = np.argsort(-score)

    def recall_at(k: int) -> float:
        if p_count == 0 or k <= 0:
            return np.nan
        return float(y[order[: min(k, n)]].sum() / p_count)

    def enrichment_at(k: int) -> float:
        if k <= 0 or p_count == 0 or n == 0:
            return np.nan
        top = y[order[: min(k, n)]]
        precision_at = top.mean() if len(top) else np.nan
        base = p_count / n
        return float(precision_at / base) if base else np.nan

    top_p = max(1, p_count)
    top_10pct = max(1, int(round(0.10 * n)))
    return {
        "n_pairs": int(n),
        "positive_count": p_count,
        "unlabeled_count": int((y == 0).sum()),
        "roc_auc": safe_auc(y, score),
        "pr_auc": safe_ap(y, score),
        "mcc_fixed_threshold": float(matthews_corrcoef(y, pred)) if len(np.unique(y)) == 2 else np.nan,
        "f1_fixed_threshold": float(f1_score(y, pred, zero_division=0)) if len(np.unique(y)) == 2 else np.nan,
        "precision_fixed_threshold": float(precision_score(y, pred, zero_division=0)) if len(np.unique(y)) == 2 else np.nan,
        "recall_fixed_threshold": float(recall_score(y, pred, zero_division=0)) if len(np.unique(y)) == 2 else np.nan,
        "recall_at_P": recall_at(top_p),
        "enrichment_at_P": enrichment_at(top_p),
        "recall_at_10pct": recall_at(top_10pct),
        "enrichment_at_10pct": enrichment_at(top_10pct),
        "threshold": threshold,
    }


def bootstrap_ci(
    df: pd.DataFrame,
    metric_fn,
    metric_names: list[str],
    n_bootstrap: int,
    seed: int,
) -> list[dict]:
    if df.empty:
        return []
    rng = np.random.default_rng(seed)
    values = {name: [] for name in metric_names}
    idx = np.arange(len(df))
    for _ in range(n_bootstrap):
        sample_idx = rng.choice(idx, size=len(idx), replace=True)
        m = metric_fn(df.iloc[sample_idx].reset_index(drop=True))
        for name in metric_names:
            val = m.get(name, np.nan)
            if not pd.isna(val):
                values[name].append(float(val))
    rows = []
    for name, vals in values.items():
        if not vals:
            rows.append({"metric": name, "ci_low": np.nan, "ci_high": np.nan, "bootstrap_n": n_bootstrap})
        else:
            rows.append(
                {
                    "metric": name,
                    "ci_low": float(np.percentile(vals, 2.5)),
                    "ci_high": float(np.percentile(vals, 97.5)),
                    "bootstrap_n": n_bootstrap,
                }
            )
    return rows


def read_prediction(path: Path) -> pd.DataFrame:
    if not path.exists() or path.stat().st_size == 0:
        return pd.DataFrame()
    try:
        return pd.read_csv(path, dtype=str, low_memory=False)
    except pd.errors.EmptyDataError:
        return pd.DataFrame()


def write_metric_table(rows: list[dict], path: Path) -> pd.DataFrame:
    path.parent.mkdir(parents=True, exist_ok=True)
    df = pd.DataFrame(rows)
    df.to_csv(path, sep="\t", index=False)
    return df


def load_glm_prior_predictions(run_dir: Path) -> pd.DataFrame:
    for name in ["glm_prior_predictions.tsv", "glm_prior_predictions_smoke.tsv"]:
        path = run_dir / name
        if path.exists() and path.stat().st_size > 0:
            return pd.read_csv(path, sep="\t", dtype=str, low_memory=False)
    return pd.DataFrame()


def glm_fair_comparison(pred_dir: Path, glm_out_dir: Path, out_path: Path, threshold_genos: float, threshold_glm: float) -> pd.DataFrame:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    settings = [
        ("trrust_glm_lt12kb_pu_1x", "TRRUST GLM-compatible lt12kb PU 1x"),
        ("trrust_glm_lt12kb_pu_5x", "TRRUST GLM-compatible lt12kb PU 5x"),
        ("collectri_glm_lt12kb_pu_1x", "CollecTRI GLM-compatible lt12kb PU 1x"),
        ("collectri_glm_lt12kb_pu_5x", "CollecTRI GLM-compatible lt12kb PU 5x"),
    ]
    rows = []
    for key, label in settings:
        genos_path = pred_dir / f"{key}_genosgi_predictions.csv"
        genos = read_prediction(genos_path)
        if genos.empty:
            rows.append(
                {
                    "setting": label,
                    "model": "Genos-GI",
                    "status": "待补充",
                    "prediction_path": str(genos_path),
                    "note": "Genos-GI has not been scored on this GLM-compatible PU subset yet.",
                }
            )
        else:
            m = pu_metrics(genos, threshold_genos)
            m.update(
                {
                    "setting": label,
                    "model": "Genos-GI",
                    "status": "ok",
                    "prediction_path": str(genos_path),
                    "direction_evaluated": False,
                    "note": "Same TF-target-compatible PU pair table as GLM-Prior; interaction score only.",
                }
            )
            rows.append(m)

        glm_dir = glm_out_dir / key
        glm = load_glm_prior_predictions(glm_dir)
        if glm.empty:
            rows.append(
                {
                    "setting": label,
                    "model": "GLM-Prior BEELINE-human",
                    "status": "待补充",
                    "prediction_path": str(glm_dir / "glm_prior_predictions.tsv"),
                    "note": "GLM-Prior has not been scored on this external TF-target-compatible PU subset yet.",
                }
            )
        else:
            true_label = np.where(glm["true_interact"].astype(int).eq(1), "activation", "unlabeled")
            comparable = glm.copy()
            comparable["true_label"] = true_label
            comparable["interact_prob"] = pd.to_numeric(comparable["glm_prior_score"], errors="coerce")
            m = pu_metrics(comparable, threshold_glm)
            m.update(
                {
                    "setting": label,
                    "model": "GLM-Prior BEELINE-human",
                    "status": "ok",
                    "prediction_path": str(glm_dir / "glm_prior_predictions.tsv"),
                    "direction_evaluated": False,
                    "note": "Same TF-target-compatible PU pair table as Genos-GI; interaction score only.",
                }
            )
            rows.append(m)
    df = pd.DataFrame(rows)
    df.to_csv(out_path, sep="\t", index=False)
    return df


def coverage_summary(old_path: Path, out_path: Path) -> pd.DataFrame:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    if not old_path.exists():
        df = pd.DataFrame()
    else:
        df = pd.read_csv(old_path, sep="\t")
        df["analysis_type"] = "existing-knowledge coverage analysis"
        df["missing_semantics"] = "missing records are not treated as no_interaction"
    df.to_csv(out_path, sep="\t", index=False)
    return df


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate external benchmark predictions.")
    parser.add_argument("--prediction-dir", default="outputs/external_benchmark/predictions")
    parser.add_argument("--output-dir", default="outputs/external_benchmark")
    parser.add_argument("--bootstrap", type=int, default=1000)
    parser.add_argument("--seed", type=int, default=SEED_DEFAULT)
    parser.add_argument("--interact-threshold", type=float, default=0.3)
    parser.add_argument("--direction-threshold", type=float, default=0.5)
    parser.add_argument("--kegg-exclusion-pairs", default="data/external_benchmark/processed/kegg_exclusion_pairs.tsv")
    args = parser.parse_args()

    pred_dir = Path(args.prediction_dir)
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    direction_rows = []
    stratified_direction_rows = []
    recovery_rows = []
    ci_rows = []
    for resource in ["signor", "omnipath"]:
        path = pred_dir / f"{resource}_strict_predictions.csv"
        df = read_prediction(path)
        label = resource.upper() if resource == "signor" else "OmniPath"
        if df.empty:
            direction_rows.append(
                {
                    "resource": label,
                    "status": "not_run_or_empty",
                    "prediction_path": str(path),
                }
            )
            recovery_rows.append(
                {
                    "resource": label,
                    "kegg_gene_stratum": "overall",
                    "status": "not_run_or_empty",
                    "prediction_path": str(path),
                }
            )
            continue
        m = direction_metrics(df, args.direction_threshold)
        m.update({"resource": label, "status": "ok", "prediction_path": str(path)})
        direction_rows.append(m)
        rm = positive_only_recovery_metrics(df, args.direction_threshold, args.interact_threshold)
        rm.update(
            {
                "resource": label,
                "kegg_gene_stratum": "overall",
                "status": "ok",
                "prediction_path": str(path),
            }
        )
        recovery_rows.append(rm)
        stratified = add_kegg_gene_universe_strata(df, Path(args.kegg_exclusion_pairs))
        for stratum, sub in stratified.groupby("kegg_gene_stratum", dropna=False):
            sm = direction_metrics(sub, args.direction_threshold)
            sm.update(
                {
                    "resource": label,
                    "kegg_gene_stratum": stratum,
                    "status": "ok",
                    "prediction_path": str(path),
                }
            )
            stratified_direction_rows.append(sm)
            srm = positive_only_recovery_metrics(sub, args.direction_threshold, args.interact_threshold)
            srm.update(
                {
                    "resource": label,
                    "kegg_gene_stratum": stratum,
                    "status": "ok",
                    "prediction_path": str(path),
                }
            )
            recovery_rows.append(srm)
        for row in bootstrap_ci(
            df,
            lambda sample: direction_metrics(sample, args.direction_threshold),
            ["balanced_accuracy", "roc_auc", "mcc", "f1", "activation_recall", "inhibition_recall"],
            args.bootstrap,
            args.seed,
        ):
            row.update({"resource": m["resource"], "benchmark": "positive_only_direction"})
            ci_rows.append(row)

    direction_df = write_metric_table(direction_rows, out_dir / "external_direction_metrics.tsv")
    signor_df = direction_df[direction_df["resource"].eq("SIGNOR")].copy()
    omnipath_df = direction_df[direction_df["resource"].eq("OmniPath")].copy()
    signor_df.to_csv(out_dir / "signor_direction_metrics.tsv", sep="\t", index=False)
    omnipath_df.to_csv(out_dir / "omnipath_direction_metrics.tsv", sep="\t", index=False)
    write_metric_table(stratified_direction_rows, out_dir / "external_direction_metrics_by_kegg_gene_stratum.tsv")
    write_metric_table(recovery_rows, out_dir / "external_positive_only_recovery_metrics.tsv")

    pu_rows = []
    for resource in ["signor", "omnipath"]:
        for ratio in [1, 5]:
            path = pred_dir / f"{resource}_pu_{ratio}x_predictions.csv"
            df = read_prediction(path)
            label = resource.upper() if resource == "signor" else "OmniPath"
            if df.empty:
                pu_rows.append({"resource": label, "ratio": f"{ratio}:1 unlabeled:positive", "status": "not_run_or_empty", "prediction_path": str(path)})
                continue
            m = pu_metrics(df, args.interact_threshold)
            m.update({"resource": label, "ratio": f"{ratio}:1 unlabeled:positive", "status": "ok", "prediction_path": str(path), "evaluation_semantics": "positive-vs-unlabeled interaction evaluation"})
            pu_rows.append(m)
            for row in bootstrap_ci(
                df,
                lambda sample: pu_metrics(sample, args.interact_threshold),
                ["roc_auc", "pr_auc", "recall_at_P", "enrichment_at_P", "recall_at_10pct", "enrichment_at_10pct"],
                args.bootstrap,
                args.seed,
            ):
                row.update({"resource": label, "benchmark": f"pu_interaction_{ratio}x"})
                ci_rows.append(row)
    write_metric_table(pu_rows, out_dir / "pu_interaction_metrics.tsv")
    write_metric_table(ci_rows, out_dir / "bootstrap_ci.tsv")

    glm_fair_comparison(
        pred_dir,
        out_dir / "glm_prior_tf_target",
        out_dir / "glm_prior_tf_target" / "glm_prior_vs_genosgi_summary.tsv",
        args.interact_threshold,
        0.5,
    )
    coverage_summary(
        Path("outputs/direct_benchmark/database_benchmark_summary.tsv"),
        out_dir / "coverage_analysis.tsv",
    )

    manifest = {
        "status": "ok",
        "output_dir": str(out_dir),
        "bootstrap": args.bootstrap,
        "seed": args.seed,
        "direction_threshold": args.direction_threshold,
        "interact_threshold": args.interact_threshold,
        "notes": [
            "External database missing entries are never treated as true no_interaction.",
            "PU metrics use matched unlabeled controls and should not be called true database accuracy.",
            "GLM-Prior comparison is restricted to TRRUST/CollecTRI-compatible TF-target PU subsets and uses interaction scores only.",
        ],
    }
    (out_dir / "evaluation_manifest.json").write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps(manifest, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
