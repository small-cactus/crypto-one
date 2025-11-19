#!/usr/bin/env python3
"""
15-minute BUY model evaluation.

This script loads the 15m base feature bundle, runs the refreshed transformer,
and reports classification, ROI, quantile, setup, and risk metrics geared
towards the new multi-head architecture.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Dict, Tuple

import numpy as np
import pandas as pd
from scipy.special import expit
from scipy.stats import trim_mean
from sklearn.metrics import (
    average_precision_score,
    precision_recall_fscore_support,
    roc_auc_score,
)
import torch

from evaluation_core import Bundle, build_model, ensure_device, load_bundle, run_inference


def classification_metrics(probs: np.ndarray, labels: np.ndarray) -> Dict[str, float]:
    metrics: Dict[str, float] = {}
    metrics["roc_auc"] = float(roc_auc_score(labels, probs))
    metrics["pr_auc"] = float(average_precision_score(labels, probs))

    best = {"f1": -1.0, "threshold": 0.5}
    thresholds = np.linspace(0.05, 0.95, 19)
    for t in thresholds:
        pred = probs >= t
        precision, recall, f1, _ = precision_recall_fscore_support(
            labels, pred, average="binary", zero_division=0
        )
        if f1 > best["f1"]:
            best = {
                "f1": float(f1),
                "precision": float(precision),
                "recall": float(recall),
                "threshold": float(t),
                "accuracy": float((pred == labels).mean()),
            }
    metrics.update({f"best_{k}": v for k, v in best.items()})
    return metrics


def roi_metrics(expected_roi: np.ndarray, actual_roi: np.ndarray) -> Dict[str, float]:
    mask = np.isfinite(actual_roi)
    exp_roi = expected_roi[mask]
    act_roi = actual_roi[mask]
    if len(act_roi) == 0:
        return {"roi_corr": float("nan"), "roi_mae": float("nan")}

    corr = np.corrcoef(exp_roi, act_roi)[0, 1]
    mae = np.mean(np.abs(exp_roi - act_roi))

    buckets = {}
    for pct in (0.05, 0.1, 0.2, 0.3, 0.5):
        thresh = np.quantile(exp_roi, 1 - pct)
        mask_top = exp_roi >= thresh
        if mask_top.any():
            buckets[f"top_{int(pct*100)}pct_mean"] = float(act_roi[mask_top].mean())
            buckets[f"top_{int(pct*100)}pct_median"] = float(np.median(act_roi[mask_top]))
            buckets[f"top_{int(pct*100)}pct_count"] = int(mask_top.sum())

    return {
        "roi_corr": float(corr),
        "roi_mae": float(mae),
        "roi_mean": float(act_roi.mean()),
        "roi_median": float(np.median(act_roi)),
        **buckets,
    }


def quantile_metrics(
    pred_quantiles: np.ndarray,
    bundle: Bundle,
    metadata: pd.DataFrame,
    actual_roi: np.ndarray,
) -> Dict[str, float]:
    quant_levels = list(bundle.quantile_levels)
    if pred_quantiles.size == 0 or not quant_levels:
        return {}

    col_names = [f"risk_quantile_{int(round(q * 100)):02d}" for q in quant_levels]
    if not all(col in metadata.columns for col in col_names):
        return {}

    true_quant = metadata[col_names].to_numpy(dtype=np.float64)
    mae_per_level = np.mean(np.abs(pred_quantiles - true_quant), axis=0)
    bias_per_level = np.mean(pred_quantiles - true_quant, axis=0)

    coverage = {}
    for idx, level in enumerate(quant_levels):
        coverage_error = float((actual_roi <= pred_quantiles[:, idx]).mean() - level)
        coverage[f"coverage_error_{int(level*100):02d}"] = coverage_error

    metrics = {
        "quantile_mae": float(np.mean(np.abs(pred_quantiles - true_quant))),
    }
    for idx, level in enumerate(quant_levels):
        key = f"quantile_mae_{int(level*100):02d}"
        metrics[key] = float(mae_per_level[idx])
        metrics[f"quantile_bias_{int(level*100):02d}"] = float(bias_per_level[idx])
    metrics.update(coverage)
    return metrics


def setup_metrics(
    bundle: Bundle,
    metadata: pd.DataFrame,
    setup_bin_logits: np.ndarray | None,
    setup_cont_pred: np.ndarray | None,
) -> Dict[str, float]:
    metrics: Dict[str, float] = {}

    if setup_bin_logits is not None and bundle.bin_columns:
        true_bin = metadata[bundle.bin_columns].to_numpy(dtype=np.float64)
        pred_bin = (expit(setup_bin_logits) >= 0.5).astype(np.float64)
        metrics["setup_bin_accuracy"] = float((pred_bin == (true_bin > 0.5)).mean())

    if setup_cont_pred is not None and bundle.cont_columns:
        true_cont = metadata[bundle.cont_columns].to_numpy(dtype=np.float64)
        mae = np.mean(np.abs(setup_cont_pred - true_cont))
        med_abs = np.median(np.abs(setup_cont_pred - true_cont))
        metrics["setup_cont_mae"] = float(mae)
        metrics["setup_cont_med_abs"] = float(med_abs)
    return metrics


def risk_metrics(risk_logits: np.ndarray, actual_roi: np.ndarray) -> Dict[str, float]:
    risk_probs = expit(risk_logits)
    risk_labels = (actual_roi < 0).astype(np.int32)
    if risk_labels.sum() == 0 or risk_labels.sum() == len(risk_labels):
        return {}

    auc = roc_auc_score(risk_labels, risk_probs)
    best: Dict[str, float] = {}
    best_f1 = -1.0
    for t in np.linspace(0.1, 0.9, 17):
        pred = risk_probs >= t
        precision, recall, f1, _ = precision_recall_fscore_support(
            risk_labels, pred, average="binary", zero_division=0
        )
        if f1 > best_f1:
            best_f1 = float(f1)
            best = {
                "risk_threshold": float(t),
                "risk_precision": float(precision),
                "risk_recall": float(recall),
                "risk_f1": best_f1,
            }
    return {"risk_auc": float(auc), **best}


def evaluate(bundle: Bundle, device: torch.device, batch_size: int) -> Tuple[Dict[str, float], pd.DataFrame]:
    model = build_model(bundle, device)
    preds = run_inference(bundle.mode, model, bundle.X, bundle.A, device, batch_size=batch_size)

    metadata = bundle.metadata.copy()
    labels = metadata["should_enter_label"].astype(int).to_numpy()
    entry_probs = expit(preds["logits"])
    expected_roi = preds["expected_roi"]
    risk_logits = preds["risk_logit"]
    quantiles = preds.get("quantiles")
    setup_bin_logits = preds.get("setup_bin_logits")
    setup_cont_pred = preds.get("setup_cont")
    actual_roi = metadata["best_future_return_pct"].to_numpy(dtype=np.float64)

    metrics: Dict[str, float] = {}
    metrics.update(classification_metrics(entry_probs, labels))
    metrics.update(roi_metrics(expected_roi, actual_roi))

    if quantiles is not None:
        metrics.update(quantile_metrics(quantiles, bundle, metadata, actual_roi))

    metrics.update(setup_metrics(bundle, metadata, setup_bin_logits, setup_cont_pred))
    metrics.update(risk_metrics(risk_logits, actual_roi))

    # Calibration summary for the best F1 threshold
    best_t = metrics.get("best_threshold", 0.5)
    trade_mask = entry_probs >= best_t
    selected_roi = actual_roi[trade_mask]
    if selected_roi.size:
        trimmed = float(trim_mean(selected_roi, 0.1))
        metrics["operating_trades"] = int(selected_roi.size)
        metrics["operating_mean_roi"] = float(selected_roi.mean())
        metrics["operating_trimmed_mean_roi"] = trimmed
        metrics["operating_positive_rate"] = float((selected_roi > 0).mean())

    # Attach predictions to metadata for downstream analysis
    metadata = metadata.assign(
        entry_probability=entry_probs,
        expected_roi=expected_roi,
        risk_probability=expit(risk_logits),
    )
    if quantiles is not None:
        for idx, level in enumerate(bundle.quantile_levels):
            metadata[f"pred_quantile_{int(level*100):02d}"] = quantiles[:, idx]

    return metrics, metadata


def save_outputs(metrics: Dict[str, float], detailed: pd.DataFrame, path: Path) -> None:
    payload = {
        "summary": metrics,
        "rows": detailed.to_dict(orient="records"),
    }
    with path.open("w", encoding="utf-8") as fh:
        json.dump(payload, fh, indent=2, default=str)


def pretty_print(metrics: Dict[str, float]) -> None:
    print("\n=== BUY MODEL SUMMARY ===")
    print(f"ROC-AUC: {metrics['roc_auc']:.3f}")
    print(f"PR-AUC:  {metrics['pr_auc']:.3f}")
    print(
        f"Best F1 @ {metrics['best_threshold']:.2f} -> "
        f"F1 {metrics['best_f1']:.3f}, "
        f"Precision {metrics['best_precision']:.3f}, "
        f"Recall {metrics['best_recall']:.3f}"
    )
    print(f"ROI Corr: {metrics['roi_corr']:.3f} | ROI MAE: {metrics['roi_mae']:.3f}")
    top10 = metrics.get("top_10pct_mean")
    if top10 is not None:
        print(f"Top 10% expected ROI → actual mean {top10:.3f}% (baseline {metrics['roi_mean']:.3f}%)")
    quant_mae = metrics.get("quantile_mae")
    if quant_mae is not None:
        print(f"Quantile MAE: {quant_mae:.3f}")
    setup_acc = metrics.get("setup_bin_accuracy")
    if setup_acc is not None:
        print(f"Setup binary accuracy: {setup_acc:.3f}")
    risk_auc = metrics.get("risk_auc")
    if risk_auc is not None:
        print(f"Risk AUC: {risk_auc:.3f}")
    if "operating_trades" in metrics:
        print(
            f"Operating @ threshold {metrics['best_threshold']:.2f}: "
            f"{metrics['operating_trades']} trades | "
            f"mean ROI {metrics['operating_mean_roi']:.3f}% | "
            f"trimmed mean {metrics['operating_trimmed_mean_roi']:.3f}%"
        )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate 15m buy model.")
    parser.add_argument("--device", default=None, help="Torch device to use (default:auto)")
    parser.add_argument("--batch-size", type=int, default=256, help="Inference batch size")
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("buy_model_evaluation.json"),
        help="Path to write full evaluation payload",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    device = ensure_device(args.device)
    print(f"Using device: {device}")

    bundle = load_bundle("buy", variant="base")
    metrics, detailed = evaluate(bundle, device, args.batch_size)
    pretty_print(metrics)
    save_outputs(metrics, detailed, args.output)


if __name__ == "__main__":
    main()
