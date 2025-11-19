#!/usr/bin/env python3
"""
15-minute SELL/exit model evaluation.

Produces classification, ROI, quantile, setup, and risk diagnostics tailored to
the updated sell transformer.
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
    for t in np.linspace(0.1, 0.9, 17):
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


def roi_metrics(expected_roi: np.ndarray, exit_roi: np.ndarray) -> Dict[str, float]:
    mask = np.isfinite(exit_roi)
    exp_roi = expected_roi[mask]
    act_roi = exit_roi[mask]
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
    drawdown: np.ndarray,
) -> Dict[str, float]:
    levels = list(bundle.quantile_levels)
    if pred_quantiles.size == 0 or not levels:
        return {}

    cols = [f"drawdown_quantile_{int(round(q * 100)):02d}" for q in levels]
    if not all(col in metadata.columns for col in cols):
        return {}

    true_q = metadata[cols].to_numpy(dtype=np.float64)
    mae = np.mean(np.abs(pred_quantiles - true_q), axis=0)
    bias = np.mean(pred_quantiles - true_q, axis=0)

    metrics = {"quantile_mae": float(np.mean(np.abs(pred_quantiles - true_q)))}
    for idx, level in enumerate(levels):
        prefix = f"quantile_{int(level*100):02d}"
        metrics[f"{prefix}_mae"] = float(mae[idx])
        metrics[f"{prefix}_bias"] = float(bias[idx])

        coverage_error = float((drawdown <= pred_quantiles[:, idx]).mean() - level)
        metrics[f"{prefix}_coverage_error"] = coverage_error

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
        pred_bin = expit(setup_bin_logits) >= 0.5
        metrics["setup_bin_accuracy"] = float((pred_bin == (true_bin > 0.5)).mean())

    if setup_cont_pred is not None and bundle.cont_columns:
        true_cont = metadata[bundle.cont_columns].to_numpy(dtype=np.float64)
        mae = np.mean(np.abs(setup_cont_pred - true_cont))
        metrics["setup_cont_mae"] = float(mae)
    return metrics


def risk_metrics(risk_logits: np.ndarray, exit_roi: np.ndarray) -> Dict[str, float]:
    risk_probs = expit(risk_logits)
    loss_labels = (exit_roi < 0).astype(np.int32)
    if loss_labels.sum() == 0 or loss_labels.sum() == len(loss_labels):
        return {}
    auc = roc_auc_score(loss_labels, risk_probs)
    return {"risk_auc": float(auc)}


def evaluate(bundle: Bundle, device: torch.device, batch_size: int) -> Tuple[Dict[str, float], pd.DataFrame]:
    model = build_model(bundle, device)
    preds = run_inference(bundle.mode, model, bundle.X, bundle.A, device, batch_size=batch_size)

    metadata = bundle.metadata.copy()
    labels = metadata["should_exit_label"].astype(int).to_numpy()
    exit_probs = expit(preds["logits"])
    expected_roi = preds["expected_roi"]
    risk_logits = preds["risk_logit"]
    quantiles = preds.get("quantiles")
    setup_bin_logits = preds.get("setup_bin_logits")
    setup_cont_pred = preds.get("setup_cont")
    best_exit = metadata["best_exit_return_pct"].to_numpy(dtype=np.float64)
    drawdown = -metadata["worst_exit_return_pct"].to_numpy(dtype=np.float64)

    metrics: Dict[str, float] = {}
    metrics.update(classification_metrics(exit_probs, labels))
    metrics.update(roi_metrics(expected_roi, best_exit))
    if quantiles is not None:
        metrics.update(quantile_metrics(quantiles, bundle, metadata, drawdown))
    metrics.update(setup_metrics(bundle, metadata, setup_bin_logits, setup_cont_pred))
    metrics.update(risk_metrics(risk_logits, best_exit))

    best_t = metrics.get("best_threshold", 0.5)
    trade_mask = exit_probs >= best_t
    realized = best_exit.copy()
    realized[~metadata["should_exit_label"].to_numpy()] = metadata["fallback_exit_return_pct"].to_numpy()[~metadata["should_exit_label"].to_numpy()]
    realized -= 0.20  # fees (0.10% per side)
    pnl = realized[trade_mask]

    if pnl.size:
        metrics["operating_trades"] = int(pnl.size)
        metrics["operating_mean_roi"] = float(pnl.mean())
        metrics["operating_trimmed_mean_roi"] = float(trim_mean(pnl, 0.1))
        metrics["operating_positive_rate"] = float((pnl > 0).mean())

    metadata = metadata.assign(
        exit_probability=exit_probs,
        expected_exit_roi=expected_roi,
        risk_probability=expit(risk_logits),
    )
    if quantiles is not None:
        for idx, level in enumerate(bundle.quantile_levels):
            metadata[f"pred_drawdown_quantile_{int(level*100):02d}"] = quantiles[:, idx]

    return metrics, metadata


def save_outputs(metrics: Dict[str, float], detailed: pd.DataFrame, path: Path) -> None:
    payload = {"summary": metrics, "rows": detailed.to_dict(orient="records")}
    with path.open("w", encoding="utf-8") as fh:
        json.dump(payload, fh, indent=2, default=str)


def pretty_print(metrics: Dict[str, float]) -> None:
    print("\n=== SELL MODEL SUMMARY ===")
    print(f"ROC-AUC: {metrics['roc_auc']:.3f}")
    print(f"PR-AUC:  {metrics['pr_auc']:.3f}")
    print(
        f"Best F1 @ {metrics['best_threshold']:.2f} -> "
        f"F1 {metrics['best_f1']:.3f}, "
        f"Precision {metrics['best_precision']:.3f}, "
        f"Recall {metrics['best_recall']:.3f}"
    )
    print(f"Exit ROI corr: {metrics['roi_corr']:.3f} | MAE: {metrics['roi_mae']:.3f}")
    top10 = metrics.get("top_10pct_mean")
    if top10 is not None:
        print(f"Top 10% predicted exits → actual mean {top10:.3f}% (baseline {metrics['roi_mean']:.3f}%)")
    quant_mae = metrics.get("quantile_mae")
    if quant_mae is not None:
        print(f"Drawdown quantile MAE: {quant_mae:.3f}")
    setup_acc = metrics.get("setup_bin_accuracy")
    if setup_acc is not None:
        print(f"Setup binary accuracy: {setup_acc:.3f}")
    risk_auc = metrics.get("risk_auc")
    if risk_auc is not None:
        print(f"Risk AUC (loss detection): {risk_auc:.3f}")
    if "operating_trades" in metrics:
        print(
            f"Operating @ threshold {metrics['best_threshold']:.2f}: "
            f"{metrics['operating_trades']} exits | "
            f"mean ROI {metrics['operating_mean_roi']:.3f}% | "
            f"trimmed mean {metrics['operating_trimmed_mean_roi']:.3f}%"
        )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate 15m sell model.")
    parser.add_argument("--device", default=None, help="Torch device to use (default:auto)")
    parser.add_argument("--batch-size", type=int, default=256, help="Inference batch size")
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("sell_model_evaluation.json"),
        help="Path to write full evaluation payload",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    device = ensure_device(args.device)
    print(f"Using device: {device}")

    bundle = load_bundle("sell", variant="base")
    metrics, detailed = evaluate(bundle, device, args.batch_size)
    pretty_print(metrics)
    save_outputs(metrics, detailed, args.output)


if __name__ == "__main__":
    main()
