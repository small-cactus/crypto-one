#!/usr/bin/env python3
"""
Combined BUY + SELL evaluation for the 15m stack with full verbose reporting.

This version removes the pygame explorer and instead exports a candle-level
marker file that downstream visualisation tools (e.g. analyze.py) can use to
plot all buy/sell events directly on the raw candle stream.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
import random
import threading
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor, as_completed
from datetime import datetime, timedelta, timezone
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Dict, Iterable, List, Optional, Tuple
import time
from collections import deque
from itertools import product, combinations
from concurrent.futures import ThreadPoolExecutor, as_completed
import shutil
import multiprocessing as mp
import re

import numpy as np
import pandas as pd
import requests
import torch
from scipy.special import expit
from scipy.stats import skew, kurtosis, ks_2samp

import warnings

warnings.filterwarnings(
    "ignore",
    category=RuntimeWarning,
    message="invalid value encountered in log",
)
warnings.filterwarnings(
    "ignore",
    category=RuntimeWarning,
    message="divide by zero encountered in log",
)
warnings.filterwarnings(
    "ignore",
    category=FutureWarning,
    message="Series.view is deprecated",
)

from evaluation_core import (
    Bundle,
    build_model,
    ensure_device,
    load_bundle,
    run_inference,
    _append_setup_features,
)
from predictive_features import PredictiveFeatureGenerator

FEE_BPS_PER_SIDE = 0.10  # percent
HISTORY_MINUTES = 60

STACKED_MAX_HOLD_CANDLES = 60  # force exit after this many candles in stacked simulation

DEFAULT_MIN_WINDOW_RANGE_BPS = 5.0
DEFAULT_HOLD_MINUTES = 2
DEFAULT_BARRIER_BPS = 50
FULL_DATASET_CANDIDATES = [
    Path("SOLUSDT_15m_Aug-Sep_2025.csv"),
    Path("SOLUSDT_15m_full.parquet"),
    Path("SOLUSDT_15m.parquet"),
    Path("new_candles_15m.parquet"),
]
FEATURE_DUMP_DIR = Path("feature_dumps")

GRID_PARALLEL_MIN_COMBOS = 16
GRID_MAX_DEFAULT_WORKERS = 32

ADAPTIVE_SUMMARY_LOOKBACK = 1200
ADAPTIVE_SUMMARY_STEP = 240
ADAPTIVE_SUMMARY_MIN_TRADES = 25
ADAPTIVE_BUY_OFFSETS = (-0.02, -0.01, -0.005, 0.0, 0.005, 0.01)
ADAPTIVE_SELL_OFFSETS = (-0.05, -0.03, -0.02, -0.01, 0.0, 0.01, 0.02, 0.03)
ADAPTIVE_DRAWDOWN_PENALTY = 0.5
ADAPTIVE_PERIOD_GRID_DEFAULT = (
    (600, 120),
    (900, 180),
    (1200, 240),
    (1500, 300),
)

TAKE_PROFIT_PCT_GRID = [
    0.20,
    0.30,
    0.40,
    0.50,
    0.75,
    1.00,
    1.25,
    1.50,
    1.75,
    2.00,
    2.25,
    2.50,
    2.75,
    3.00,
]

STOP_LOSS_PCT_GRID = [
    0.0,
    0.25,
    0.50,
    0.75,
    1.00,
    1.50,
    2.00,
    3.00,
    4.00,
    5.00,
    6.00,
    7.00,
    8.00,
    9.00,
    10.00,
]

# Features observed as zero in the provided reference snippet; handy for targeted zero-out testing.
SNIPPET_ZERO_FEATURES = [
    "number_of_trades",
    "taker_buy_base_asset_volume",
    "taker_buy_quote_asset_volume",
    "setup_cont_vol_atr_50",
    "setup_cont_ema_dev_5",
    "setup_cont_ema_dev_10",
    "setup_cont_ema_dev_20",
    "setup_cont_mom_macd_hist",
    "setup_cont_pos_vs_bb_mid",
    "setup_cont_pos_vs_kelt_mid",
    "setup_cont_pos_vs_ema20",
]

EXPERIMENT_BUY_LOW_CONF_CUTOFF = 0.05
_EXPERIMENT_BUY_LOW_CONF_ACTIVE: Optional[float] = None

EXPERIMENT3_ENTRY_BLOCK = False  # When enabled, suppress buy entries if sell confidence already >= sell threshold.


def _set_experiment_buy_low_cutoff(value: Optional[float]) -> None:
    """Store a sanitized low-confidence buy cutoff for experiment mode."""
    global _EXPERIMENT_BUY_LOW_CONF_ACTIVE
    if value is None:
        _EXPERIMENT_BUY_LOW_CONF_ACTIVE = None
        return
    try:
        cutoff = float(value)
    except Exception:  # noqa: BLE001
        _EXPERIMENT_BUY_LOW_CONF_ACTIVE = None
        return
    if not np.isfinite(cutoff) or cutoff < 0.0:
        _EXPERIMENT_BUY_LOW_CONF_ACTIVE = None
        return
    _EXPERIMENT_BUY_LOW_CONF_ACTIVE = float(min(cutoff, 1.0))


def _resolve_buy_low_cutoff(override: Optional[float] = None) -> Optional[float]:
    if override is None:
        return _EXPERIMENT_BUY_LOW_CONF_ACTIVE
    try:
        cutoff = float(override)
    except Exception:  # noqa: BLE001
        return _EXPERIMENT_BUY_LOW_CONF_ACTIVE
    if not np.isfinite(cutoff) or cutoff < 0.0:
        return _EXPERIMENT_BUY_LOW_CONF_ACTIVE
    return float(min(cutoff, 1.0))


def _buy_signal_hit(score: float, threshold: float, *, extra_buy_below: Optional[float] = None) -> bool:
    cutoff = _resolve_buy_low_cutoff(extra_buy_below)
    if cutoff is not None and np.isfinite(score) and score <= cutoff:
        return True
    return bool(score >= threshold)


def _buy_signal_mask(
    scores: np.ndarray | Iterable[float],
    threshold: float,
    *,
    extra_buy_below: Optional[float] = None,
) -> np.ndarray:
    arr = np.asarray(scores, dtype=np.float64)
    preds = arr >= threshold
    cutoff = _resolve_buy_low_cutoff(extra_buy_below)
    if cutoff is not None:
        preds = preds | (arr <= cutoff)
    preds = preds & np.isfinite(arr)
    return preds

def _experiment_cutoff_candidates(scores: np.ndarray, buy_threshold: float) -> List[float]:
    finite = scores[np.isfinite(scores)]
    if finite.size == 0:
        return []
    quantiles = np.quantile(finite, np.linspace(0.0, 0.25, 8))
    absolute = list(np.linspace(0.10, 0.0, 21)) + [0.005, 0.015, 0.025, 0.035, 0.045, 0.055, 0.065, 0.075, 0.085, 0.095]
    candidates = sorted(
        {
            float(np.clip(val, 0.0, 1.0))
            for val in list(quantiles) + absolute
            if np.isfinite(val) and val <= 0.10 and val < buy_threshold
        }
    )
    return candidates


def _find_experiment_cutoff(
    pred_df: pd.DataFrame,
    buy_threshold: float,
    sell_threshold: float,
    *,
    simulate_fn: Optional[Callable[..., Tuple[pd.DataFrame, Any]]] = None,
    objective_fn: Optional[Callable[[Dict[str, Any]], float]] = None,
) -> Tuple[Optional[float], Optional[Dict[str, Any]]]:
    if simulate_fn is None:
        simulate_fn = _simulate_trades
    buy_scores = pd.to_numeric(pred_df.get("buy_confidence"), errors="coerce").to_numpy(dtype=np.float64, copy=False)
    candidates = _experiment_cutoff_candidates(buy_scores, buy_threshold)
    if not candidates:
        return None, None

    best_cutoff: Optional[float] = None
    best_summary: Optional[Dict[str, Any]] = None
    best_key: Optional[Tuple[float, float, int]] = None

    if objective_fn is None:
        def objective_fn(summary: Dict[str, Any]) -> float:
            return summary.get("total_profit", float("-inf"))

    for cutoff in candidates:
        trades, _ = simulate_fn(pred_df, buy_threshold, sell_threshold, extra_buy_below=cutoff)
        if trades.empty:
            continue
        summary = summarize_trades(trades)
        val = objective_fn(summary)
        total = summary.get("total_profit", float("-inf"))
        trades_count = summary.get("trades", 0)
        key = (val, total, trades_count)
        if best_key is None or key > best_key:
            best_key = key
            best_cutoff = cutoff
            best_summary = summary

    return best_cutoff, best_summary


def _objective_value(summary: Optional[Dict[str, Any]], objective: str) -> float:
    if summary is None:
        return float("-inf")
    if objective == "profit_factor":
        return float(summary.get("profit_factor", float("-inf")))
    if objective == "mean_roi":
        return float(summary.get("raw_mean", float("-inf")))
    if objective == "trades":
        return float(summary.get("trades", float("-inf")))
    return float(summary.get("total_profit", float("-inf")))

_GRID_SEARCH_WORKER_STATE: Dict[str, Any] = {}


def _grid_context() -> Tuple[mp.context.BaseContext, str]:
    available = set(mp.get_all_start_methods())
    if "fork" in available:
        return mp.get_context("fork"), "fork"
    if "forkserver" in available:
        return mp.get_context("forkserver"), "forkserver"
    return mp.get_context("spawn"), "spawn"

# =============== ANSI Colour Helpers ===============
RESET = "\033[0m"
BOLD = "\033[1m"
DIM = "\033[2m"
RED = "\033[31m"
GREEN = "\033[32m"
YELLOW = "\033[33m"
BLUE = "\033[34m"
MAGENTA = "\033[35m"
CYAN = "\033[36m"
GRAY = "\033[90m"


def c(text: str, colour: str) -> str:
    return f"{colour}{text}{RESET}"


PROGRESS_WIDTH = 24

METRIC_CONTEXT_EMITTED = False
_PREDICTIVE_DATASET = Path("SOLUSDT_15m_Aug-Sep_2025.csv")
if not _PREDICTIVE_DATASET.exists():
    fallback = Path(__file__).resolve().parent / "SOLUSDT_15m_Aug-Sep_2025.csv"
    if fallback.exists():
        _PREDICTIVE_DATASET = fallback

if _PREDICTIVE_DATASET.exists():
    _LIVE_PREDICTIVE_GENERATOR = PredictiveFeatureGenerator(
        min_days=3,
        min_samples=8,
        cache_size=8,
        dataset_path=str(_PREDICTIVE_DATASET),
        product_id="SOL-USD",
        allow_training=False,
    )
    _TRADING_PREDICTIVE_GENERATOR = PredictiveFeatureGenerator(
        min_days=3,
        min_samples=5,
        cache_size=8,
        dataset_path=str(_PREDICTIVE_DATASET),
        product_id="SOL-USD",
        allow_training=True,
    )
else:
    _LIVE_PREDICTIVE_GENERATOR = PredictiveFeatureGenerator(min_days=3, min_samples=8, cache_size=8)
    _TRADING_PREDICTIVE_GENERATOR = PredictiveFeatureGenerator(min_days=3, min_samples=5, cache_size=8)


class ProgressStage:
    def __init__(self, step: int, total: int, label: str):
        self.step = step
        self.total = total
        self.label = label
        self._last_len = 0
        self._ratio = 0.0
        self._detail = ""

    def _render(self, ratio: float, detail: Optional[str]) -> str:
        ratio = max(0.0, min(1.0, ratio))
        filled = int(round(PROGRESS_WIDTH * ratio))
        bar = "=" * filled + "-" * (PROGRESS_WIDTH - filled)
        line = f"[{bar}] {self.step}/{self.total} {self.label}"
        if detail:
            line += f" — {detail}"
        return line

    def _write(self, text: str, end: str) -> None:
        padding = max(0, self._last_len - len(text))
        sys.stdout.write("\r" + text + " " * padding + end)
        sys.stdout.flush()
        self._last_len = 0 if end == "\n" else len(text)

    def start(self, detail: str = "…") -> None:
        self._detail = detail
        self._ratio = 0.0
        self._write(self._render(self._ratio, self._detail), "")

    def end(self, detail: str) -> None:
        self._detail = detail
        self._ratio = 1.0
        self._write(self._render(self._ratio, self._detail), "\n")

    def update(
        self,
        *,
        ratio: Optional[float] = None,
        completed: Optional[int] = None,
        total: Optional[int] = None,
        detail: Optional[str] = None,
    ) -> None:
        if ratio is None and completed is not None and total:
            ratio = completed / total if total > 0 else 0.0
        if ratio is None:
            ratio = self._ratio
        self._ratio = max(0.0, min(1.0, ratio))
        if detail is not None:
            self._detail = detail
        self._write(self._render(self._ratio, self._detail), "")


def header(text: str) -> str:
    return c(f"\n{text}", BOLD + BLUE)


def format_number(value, suffix: str = "", invert: bool = False, precision: int = 3) -> str:
    if value is None or not np.isfinite(value):
        return c("nan", YELLOW)
    val = float(value)
    if invert:
        colour = GREEN if val < 0 else RED if val > 0 else YELLOW
    else:
        colour = GREEN if val > 0 else RED if val < 0 else YELLOW
    formatted = f"{val:.{precision}f}{suffix}"
    return c(formatted, colour)


def format_minutes(value: float) -> str:
    if not np.isfinite(value):
        return "n/a"
    hours = value / 60.0
    days = value / 1440.0
    if value < 120:
        return f"{value:.1f} min"
    return f"{value:.1f} min (~{hours:.1f} h / {days:.2f} d)"


def format_percent(value: float, *, precision: int = 1) -> str:
    if value is None or not np.isfinite(value):
        return c("nan", YELLOW)
    pct = value * 100.0
    if pct >= 60.0:
        colour = GREEN
    elif pct >= 30.0:
        colour = YELLOW
    else:
        colour = RED
    return c(f"{pct:.{precision}f}%", colour)


def format_timestamp(ts: Any) -> str:
    if isinstance(ts, pd.Timestamp):
        if ts.tzinfo is None:
            ts = ts.tz_localize("UTC")
        else:
            ts = ts.tz_convert("UTC")
        return ts.strftime("%Y-%m-%d %H:%M")
    return str(ts)


@dataclass
class Predictions:
    metadata: pd.DataFrame
    expected_roi: np.ndarray
    confidence: np.ndarray
    bundle: Bundle
    extras: Dict[str, np.ndarray]
    row_lookup: Dict[int, int]
    row_ids: np.ndarray


@dataclass(frozen=True)
class FeatureDescriptor:
    mode: str
    name: str
    index: int


def _extract_buy_labels(predictions: Predictions) -> Tuple[Optional[np.ndarray], Optional[str]]:
    """Return boolean array of buy targets aligned with predictions, plus reason if unavailable."""
    meta = predictions.bundle.metadata
    candidate_cols = [
        col
        for col in ("should_enter", "should_enter_label", "should_enter_bool")
        if col in meta.columns
    ]
    if not candidate_cols:
        return None, "metadata missing buy target column (should_enter_label/should_enter)"

    col = candidate_cols[0]
    series = meta[col]
    if series.dtype == bool:
        return series.fillna(False).to_numpy(dtype=bool), None

    numeric = pd.to_numeric(series, errors="coerce").fillna(0.0).to_numpy(dtype=np.float32)
    return numeric > 0.5, None


def _extract_sell_labels(predictions: Predictions) -> Tuple[Optional[np.ndarray], Optional[str]]:
    """Return boolean array of sell targets aligned with predictions, plus reason if unavailable."""
    meta = predictions.bundle.metadata
    candidate_cols = [
        col
        for col in ("should_exit_label", "should_exit", "should_exit_bool")
        if col in meta.columns
    ]
    if not candidate_cols:
        return None, "metadata missing sell target column (should_exit_label/should_exit)"

    col = candidate_cols[0]
    series = meta[col]
    if series.dtype == bool:
        return series.fillna(False).to_numpy(dtype=bool), None

    numeric = pd.to_numeric(series, errors="coerce").fillna(0.0).to_numpy(dtype=np.float32)
    return numeric > 0.5, None


def _compute_threshold_metrics_from_arrays(
    scores: np.ndarray,
    labels: Optional[np.ndarray],
    threshold: float,
    *,
    low_positive: Optional[float] = None,
) -> Optional[Dict[str, float]]:
    if scores is None:
        return None
    scores = np.asarray(scores, dtype=np.float32)
    mask = np.isfinite(scores)
    if not mask.any():
        return None
    scores = scores[mask]
    preds = scores >= threshold
    if low_positive is not None and np.isfinite(low_positive):
        preds = preds | (scores <= low_positive)
    if labels is None:
        return None
    labels = labels.astype(bool, copy=False)
    labels = labels[mask]
    if labels.size == 0:
        return None

    tp = float(np.sum(preds & labels))
    fp = float(np.sum(preds & ~labels))
    fn = float(np.sum(~preds & labels))
    tn = float(np.sum(~preds & ~labels))
    total = tp + fp + fn + tn
    if total == 0:
        return None

    precision = tp / (tp + fp) if (tp + fp) else float("nan")
    recall = tp / (tp + fn) if (tp + fn) else float("nan")
    specificity = tn / (tn + fp) if (tn + fp) else float("nan")
    accuracy = (tp + tn) / total
    f1 = (
        2 * precision * recall / (precision + recall)
        if np.isfinite(precision) and np.isfinite(recall) and (precision + recall)
        else float("nan")
    )
    base_rate = labels.mean()
    pred_rate = preds.mean()
    metrics = {
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "tn": tn,
        "precision": precision,
        "recall": recall,
        "specificity": specificity,
        "accuracy": accuracy,
        "f1": f1,
        "base_rate": base_rate,
        "pred_rate": pred_rate,
        "positive_count": float(labels.sum()),
        "negative_count": float((~labels).sum()),
        "sample_count": float(total),
    }
    try:
        brier = float(np.mean((scores - labels.astype(np.float32)) ** 2))
        metrics["brier"] = brier
        pos_scores = scores[labels]
        neg_scores = scores[~labels]
        if pos_scores.size and neg_scores.size:
            metrics["ks"] = float(ks_2samp(pos_scores, neg_scores).statistic)
        else:
            metrics["ks"] = float("nan")
    except Exception:  # noqa: BLE001
        metrics["brier"] = float("nan")
        metrics["ks"] = float("nan")
    return metrics


def _compute_variable_threshold_metrics(
    scores: np.ndarray,
    labels: Optional[np.ndarray],
    thresholds: np.ndarray,
    *,
    low_positive: Optional[float] = None,
) -> Optional[Dict[str, float]]:
    if labels is None:
        return None
    if scores.size == 0 or thresholds.size == 0:
        return None
    mask = np.isfinite(scores) & np.isfinite(thresholds)
    if not mask.any():
        return None
    scores = scores[mask]
    thresholds = thresholds[mask]
    labels = labels[mask]
    preds = scores >= thresholds
    if low_positive is not None and np.isfinite(low_positive):
        preds = preds | (scores <= low_positive)
    tp = float(np.sum(preds & labels))
    fp = float(np.sum(preds & ~labels))
    fn = float(np.sum(~preds & labels))
    tn = float(np.sum(~preds & ~labels))
    total = tp + fp + fn + tn
    if total == 0:
        return None
    precision = tp / (tp + fp) if (tp + fp) else 0.0
    recall = tp / (tp + fn) if (tp + fn) else 0.0
    specificity = tn / (tn + fp) if (tn + fp) else 0.0
    accuracy = (tp + tn) / total if total else 0.0
    f1 = (2 * precision * recall / (precision + recall)) if (precision + recall) else 0.0
    metrics = {
        "precision": precision,
        "recall": recall,
        "specificity": specificity,
        "accuracy": accuracy,
        "f1": f1,
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "tn": tn,
    }
    try:
        brier = float(np.mean((scores - labels.astype(np.float32)) ** 2))
        metrics["brier"] = brier
        pos_scores = scores[labels]
        neg_scores = scores[~labels]
        if pos_scores.size and neg_scores.size:
            metrics["ks"] = float(ks_2samp(pos_scores, neg_scores).statistic)
        else:
            metrics["ks"] = float("nan")
    except Exception:  # noqa: BLE001
        metrics["brier"] = float("nan")
        metrics["ks"] = float("nan")
    return metrics


def _compute_buy_threshold_metrics(predictions: Predictions, threshold: float) -> Optional[Dict[str, float]]:
    labels, _ = _extract_buy_labels(predictions)
    if labels is None:
        return None
    scores = predictions.confidence.astype(np.float32)
    low_cutoff = _resolve_buy_low_cutoff(None)
    return _compute_threshold_metrics_from_arrays(scores, labels, threshold, low_positive=low_cutoff)


def _compute_sell_threshold_metrics(predictions: Predictions, threshold: float) -> Optional[Dict[str, float]]:
    labels, _ = _extract_sell_labels(predictions)
    if labels is None:
        return None
    scores = predictions.confidence.astype(np.float32)
    return _compute_threshold_metrics_from_arrays(scores, labels, threshold)


def compute_adaptive_classification_metrics(
    report: Optional[Dict[str, Any]],
    buy_predictions: Predictions,
    sell_predictions: Predictions,
) -> Optional[Dict[str, Dict[str, float]]]:
    if not report:
        return None
    series = report.get("threshold_series")
    if not series:
        return None
    base_row_ids = series.get("base_row_id")
    buy_thr = series.get("buy")
    sell_thr = series.get("sell")
    if base_row_ids is None or buy_thr is None or sell_thr is None:
        return None
    lookup = {int(rid): idx for idx, rid in enumerate(base_row_ids)}

    def _threshold_array(pred: Predictions, arr: np.ndarray) -> np.ndarray:
        values = np.full(len(pred.row_ids), np.nan, dtype=np.float64)
        for idx, row_id in enumerate(pred.row_ids):
            pos = lookup.get(int(row_id))
            if pos is not None:
                values[idx] = arr[pos]
        return values

    buy_thresholds = _threshold_array(buy_predictions, buy_thr)
    sell_thresholds = _threshold_array(sell_predictions, sell_thr)
    buy_labels, _ = _extract_buy_labels(buy_predictions)
    sell_labels, _ = _extract_sell_labels(sell_predictions)
    low_cutoff = _resolve_buy_low_cutoff(None)
    metrics_buy = _compute_variable_threshold_metrics(
        buy_predictions.confidence,
        buy_labels,
        buy_thresholds,
        low_positive=low_cutoff,
    )
    metrics_sell = _compute_variable_threshold_metrics(sell_predictions.confidence, sell_labels, sell_thresholds)
    if metrics_buy is None and metrics_sell is None:
        return None
    return {"buy": metrics_buy or {}, "sell": metrics_sell or {}}


def _resolve_best_checkpoint(mode: str, best_choice: str = "auto") -> Path:
    """Locate the most recent training checkpoint for the requested mode."""
    search_roots = [Path(".")]
    if Path("models").is_dir():
        search_roots.append(Path("models"))
    if Path("artifacts").is_dir():
        search_roots.append(Path("artifacts"))

    patterns: List[str]
    if mode == "buy":
        patterns = ["best_model*.pt"]
        def _valid(path: Path) -> bool:
            stem = path.stem.lower()
            return "sell" not in stem and "1s" not in stem and "improved" not in stem
    else:
        patterns = ["best_model_sell*.pt", "best_by_prec_sell*.pt", "best_model_sell_exit*.pt", "best_model_sell_rl*.pt"]
        def _valid(path: Path) -> bool:
            stem = path.stem.lower()
            return "sell" in stem and "1s" not in stem

    candidates: List[Path] = []
    for root in search_roots:
        for pattern in patterns:
            candidates.extend([p for p in root.glob(pattern) if p.is_file()])

    candidates = [p for p in candidates if _valid(p)]
    if not candidates:
        return Path("best_model.pt" if mode == "buy" else "best_model_sell.pt")

    if mode == "sell" and best_choice in {"exit", "rl"}:
        prefer = "exit" if best_choice == "exit" else "rl"
        preferred = [p for p in candidates if prefer in p.stem.lower()]
        if preferred:
            return max(preferred, key=lambda p: p.stat().st_mtime)

    return max(candidates, key=lambda p: p.stat().st_mtime)


def _precision_to_dtype(tag: str) -> torch.dtype:
    tag = (tag or "fp32").lower()
    if tag in {"fp16", "half"}:
        return torch.float16
    if tag in {"fp64", "double"}:
        return torch.float64
    return torch.float32


def _apply_model_precision(model: torch.nn.Module, dtype: torch.dtype) -> torch.nn.Module:
    """Cast model to the requested dtype and keep precision metadata in sync."""
    model = model.to(dtype=dtype)
    # Keep model attributes aligned with the actual parameter dtype so forward() stays consistent.
    if hasattr(model, "model_dtype"):
        model.model_dtype = dtype
    if hasattr(model, "precision_tag"):
        tag_map = {torch.float16: "fp16", torch.float32: "fp32", torch.float64: "fp64"}
        model.precision_tag = tag_map.get(dtype, str(dtype))
    return model


def infer(
    mode: str,
    device: torch.device,
    batch_size: int,
    bundle_override: Optional[Bundle] = None,
    *,
    quiet: bool = False,
    log: Optional[Callable[[str], None]] = None,
    progress: Optional[Callable[[int, int], None]] = None,
    dtype: torch.dtype = torch.float32,
    sell_exit_weight: Optional[float] = None,
    sell_rl_weight: Optional[float] = None,
    checkpoint_override: Optional[Path] = None,
    experiment2_zero_missing: bool = False,
) -> Tuple[Predictions, Dict[str, Any], torch.nn.Module]:
    captured_logs: List[str] = []

    def _log(message: str) -> None:
        if quiet:
            captured_logs.append(message)
        if log is not None:
            log(message)
        elif not quiet:
            print(message)

    bundle = bundle_override or load_bundle(mode, variant="base")
    checkpoint = Path(checkpoint_override) if checkpoint_override is not None else _resolve_best_checkpoint(mode)
    _log(f"Checkpoint: {c(str(checkpoint), MAGENTA)}")
    callback = _log if (quiet or log is not None) else None
    model = build_model(
        bundle,
        device,
        checkpoint=checkpoint,
        quiet=quiet,
        log_callback=callback,
    )
    model = _apply_model_precision(model, dtype)
    layer_count = len(getattr(model, "layers", []))
    head_count = None
    if layer_count:
        first_layer = getattr(model.layers[0], "attn", None)
        if first_layer is not None:
            head_count = getattr(first_layer, "num_heads", None)
    _log(
        f"Architecture: hidden={getattr(model, 'hidden_dim', 'n/a')} | layers={layer_count} | heads={head_count if head_count is not None else 'n/a'}"
    )
    if experiment2_zero_missing:
        import feature_builder_15m_buy as fb_buy  # noqa: WPF001
        import feature_builder_15m_sell as fb_sell  # noqa: WPF001

        module = fb_buy if mode == "buy" else fb_sell
        missing_fields = [
            "number_of_trades",
            "taker_buy_base_asset_volume",
            "taker_buy_quote_asset_volume",
        ]
        _zero_missing_live_fields(bundle, module, missing_fields)
        zero_notes = _zero_missing_live_fields_report(bundle, module, missing_fields)
        print(f"Experiment2 enabled: zeroed missing live fields ({zero_notes})")

    inference_outputs = run_inference(
        mode,
        model,
        bundle.X,
        bundle.A,
        device,
        batch_size=batch_size,
        progress_fn=progress,
        dtype=dtype,
        sell_exit_weight=sell_exit_weight if mode == "sell" else None,
        sell_rl_weight=sell_rl_weight if mode == "sell" else None,
    )

    predictions = _build_predictions_from_bundle(bundle, inference_outputs)

    arch_summary = getattr(model, "_arch_summary", {})
    num_groups = arch_summary.get("num_groups") if isinstance(arch_summary, dict) else None

    model_info = {
        "checkpoint": checkpoint,
        "hidden_dim": getattr(model, "hidden_dim", None),
        "num_layers": layer_count,
        "num_heads": head_count,
        "num_groups": num_groups,
        "logs": captured_logs,
    }

    return predictions, model_info, model


def _build_predictions_from_bundle(bundle: Bundle, outputs: Dict[str, np.ndarray]) -> Predictions:
    base_row_ids = bundle.metadata["base_row_id"].to_numpy(dtype=np.int64)
    sort_index = np.argsort(base_row_ids)
    metadata = bundle.metadata.iloc[sort_index].reset_index(drop=True)
    X_sorted = bundle.X[sort_index]
    A_sorted = bundle.A[sort_index]

    expected_roi = outputs["expected_roi"][sort_index]
    logits = outputs["logits"][sort_index]
    confidence = expit(logits)

    extras: Dict[str, np.ndarray] = {}
    for key, value in outputs.items():
        if key in {"expected_roi", "logits"}:
            continue
        extras[key] = value[sort_index]

    row_ids = metadata["base_row_id"].astype(np.int64).to_numpy()
    row_lookup = {int(row_id): idx for idx, row_id in enumerate(row_ids)}

    sorted_bundle = Bundle(
        mode=bundle.mode,
        X=X_sorted,
        A=A_sorted,
        metadata=metadata,
        setup_info=bundle.setup_info,
    )

    return Predictions(
        metadata=metadata,
        expected_roi=expected_roi,
        confidence=confidence,
        bundle=sorted_bundle,
        extras=extras,
        row_lookup=row_lookup,
        row_ids=row_ids,
    )


def _predict_with_zeroed_features(
    base: Predictions,
    model: torch.nn.Module,
    zero_indices: Iterable[int],
    device: torch.device,
    batch_size: int,
    lock: Optional[threading.Lock] = None,
    dtype: torch.dtype = torch.float32,
) -> Predictions:
    indices = sorted(set(int(idx) for idx in zero_indices))
    if not indices:
        return base
    bundle = base.bundle
    X_zeroed = bundle.X.copy()
    X_zeroed[..., indices] = 0.0
    temp_bundle = Bundle(
        mode=bundle.mode,
        X=X_zeroed,
        A=bundle.A,
        metadata=bundle.metadata.copy(),
        setup_info=bundle.setup_info,
    )
    if lock is None:
        outputs = run_inference(
            bundle.mode,
            model,
            temp_bundle.X,
            temp_bundle.A,
            device,
            batch_size=batch_size,
            dtype=dtype,
        )
    else:
        with lock:
            outputs = run_inference(
                bundle.mode,
                model,
                temp_bundle.X,
                temp_bundle.A,
                device,
                batch_size=batch_size,
                dtype=dtype,
            )
    return _build_predictions_from_bundle(temp_bundle, outputs)


def _force_zero_features_by_name(
    mode: str,
    predictions: Predictions,
    model: Optional[torch.nn.Module],
    feature_names: Iterable[str],
    device: torch.device,
    batch_size: int,
    *,
    dtype: torch.dtype = torch.float32,
) -> Tuple[Predictions, List[str], List[str]]:
    """Zero specific feature columns by name and re-run inference.

    Returns updated predictions along with the lists of applied and missing feature names.
    """

    if model is None:
        return predictions, [], list(feature_names)

    available = _feature_names_for_mode(mode, predictions)
    name_to_idx = {name: idx for idx, name in enumerate(available)}
    indices: List[int] = []
    applied: List[str] = []
    missing: List[str] = []
    for name in feature_names:
        if name in name_to_idx:
            applied.append(name)
            indices.append(name_to_idx[name])
        else:
            missing.append(name)

    if not indices:
        return predictions, applied, missing

    updated = _predict_with_zeroed_features(
        predictions,
        model,
        indices,
        device,
        batch_size,
        dtype=dtype,
    )
    return updated, applied, missing


# ---------- Ranking recent SELL checkpoints ----------
def rank_sell_checkpoints(args: argparse.Namespace) -> Tuple[Optional[Path], Optional[Dict[str, Any]]]:
    device = ensure_device(args.device)
    precision_tag = args.precision
    if precision_tag == "auto":
        precision_tag = "fp16" if torch.cuda.is_available() else "fp32"
    dtype = _precision_to_dtype(precision_tag)

    pattern = "checkpoint_epoch_*.pt"
    all_ckpts = sorted(Path(".").glob(pattern), key=lambda p: p.stat().st_mtime, reverse=True)
    if not all_ckpts:
        print(c("⚠️ No checkpoint_epoch_*.pt files found to rank.", YELLOW))
        return None, None
    horizon = float(args.rank_window_hours)
    newest_mtime = all_ckpts[0].stat().st_mtime
    newest_dt = datetime.fromtimestamp(newest_mtime, tz=timezone.utc)
    newest_age_min = (datetime.now(timezone.utc) - newest_dt).total_seconds() / 60.0

    # First, apply the existing horizon filter.
    checkpoints_window = [p for p in all_ckpts if newest_mtime - p.stat().st_mtime <= horizon * 3600]
    if not checkpoints_window:
        checkpoints_window = all_ckpts[:1]

    # Then, keep only the contiguous block of checkpoints whose spacing from the newest run never exceeds 10 minutes.
    TEN_MINUTES = 10 * 60
    checkpoints_seq: List[Path] = []
    gap_stop: Optional[Tuple[Path, Path, float]] = None
    for ckpt in checkpoints_window:
        if not checkpoints_seq:
            checkpoints_seq.append(ckpt)
            continue
        gap = abs(checkpoints_seq[-1].stat().st_mtime - ckpt.stat().st_mtime)
        if gap <= TEN_MINUTES:
            checkpoints_seq.append(ckpt)
        else:
            gap_stop = (checkpoints_seq[-1], ckpt, gap)
            break
    if not checkpoints_seq:
        checkpoints_seq = [checkpoints_window[0]]

    checkpoints = checkpoints_seq

    print(header(f"Ranking {len(checkpoints)} SELL checkpoints (window {horizon}h, contiguous≤10m)"))
    print(f"  • Newest checkpoint {all_ckpts[0].name} at {newest_dt.isoformat()} (age {newest_age_min:.1f}m)")
    if gap_stop is not None:
        prev_ckpt, skipped_ckpt, gap_seconds = gap_stop
        print(
            f"  • Stopped after gap of {gap_seconds/60:.1f}m between {prev_ckpt.name} and {skipped_ckpt.name}; older checkpoints treated as prior run"
        )
        if len(checkpoints) < len(checkpoints_window):
            print(f"  • Skipped {len(checkpoints_window) - len(checkpoints)} older checkpoint(s) beyond the gap")
    elif len(checkpoints) < len(checkpoints_window):
        skipped = len(checkpoints_window) - len(checkpoints)
        print(f"  • Skipped {skipped} checkpoint(s) more than 10 minutes from newest")

    # Build features (same as normal run)
    import feature_builder_15m_buy as fb_buy  # noqa: WPF001
    import feature_builder_15m_sell as fb_sell  # noqa: WPF001

    raw_df, dataset_meta = load_full_dataset(args.data)
    rows_total = dataset_meta["rows"]
    pct = float(args.dataset_percent)
    rows_used = max(1, int(math.ceil(rows_total * pct / 100.0))) if pct < 100.0 else rows_total
    raw_df = raw_df.tail(rows_used).reset_index(drop=True)
    print(f"  • Using {rows_used:,}/{rows_total:,} rows ({pct:.1f}% slice)")

    total_steps = 3 + len(checkpoints) * 2
    stage = ProgressStage(1, total_steps, "Rank SELL checkpoints")
    stage.start("building BUY features")
    buy_bundle, _, _ = build_mode_bundle(raw_df, fb_buy, "buy", match_trading=bool(getattr(args, "experiment4", False)))
    stage.update(completed=1, total=stage.total, detail="building SELL features")
    sell_bundle, _, _ = build_mode_bundle(raw_df, fb_sell, "sell", match_trading=bool(getattr(args, "experiment4", False)))

    stage.update(completed=2, total=stage.total, detail="buy inference")
    buy_preds, _, _ = infer(
        "buy",
        device,
        args.batch_size,
        bundle_override=buy_bundle,
        dtype=dtype,
        quiet=True,
        experiment2_zero_missing=bool(getattr(args, "experiment2", False)),
    )

    # Phase 1: sell inference for all checkpoints (no grid yet)
    sell_outputs: List[Tuple[Path, Predictions]] = []
    grid_workers = _grid_worker_count(args)

    for idx, ckpt in enumerate(checkpoints, start=1):
        stage.update(completed=2 + idx * 1, total=stage.total, detail=f"[{idx}/{len(checkpoints)}] sell inference {ckpt.name}")
        sell_preds, _, _ = infer(
            "sell",
            device,
            args.batch_size,
            bundle_override=sell_bundle,
            dtype=dtype,
            sell_exit_weight=args.sell_exit_weight,
            sell_rl_weight=args.sell_rl_weight,
            checkpoint_override=ckpt,
            quiet=True,
            experiment2_zero_missing=bool(getattr(args, "experiment2", False)),
        )
        sell_outputs.append((ckpt, sell_preds))

    # Phase 2: grid search per checkpoint
    best_ckpt = None
    best_roi = -1e9
    best_record = None
    best_sell_preds = None
    hold_stats_lines: List[str] = []

    def _grid_eval(ckpt: Path, sell_preds: Predictions) -> Tuple[Path, float, Dict[str, Any], Optional[Predictions], str]:
        buy_aligned, sell_aligned = align_buy_sell(buy_preds, sell_preds)
        if buy_aligned.metadata.empty:
            return ckpt, float("-inf"), {}, None, "no aligned rows"
        pred_df = _prepare_prediction_frame(buy_aligned, sell_aligned)
        best, _ = grid_search(
            buy_aligned,
            sell_aligned,
            pred_df,
            use_absolute_levels=bool(args.unseen),
            max_workers=grid_workers,
            tp_weights=args.grid_sell_tp,
            hazard_weights=args.grid_sell_hazard,
            rl_weights=args.grid_sell_rl,
        )
        if not best:
            return ckpt, float("-inf"), {}, None, "grid failed"
        buy_thr = float(best.get("buy_threshold", 0.0))
        sell_thr = float(best.get("sell_threshold", 0.0))
        tp_w = best.get("tp_weight", float("nan"))
        hz_w = best.get("hazard_weight", float("nan"))
        rl_w = best.get("rl_weight", float("nan"))
        tp_w = None if not np.isfinite(tp_w) else float(tp_w)
        hz_w = None if not np.isfinite(hz_w) else float(hz_w)
        rl_w = None if not np.isfinite(rl_w) else float(rl_w)
        trade_df, _ = _simulate_trades(
            pred_df,
            buy_thr,
            sell_thr,
            tp_weight=tp_w,
            hazard_weight=hz_w,
            rl_weight=rl_w,
        )
        summary = summarize_trades(
            trade_df,
            buy_aligned=buy_aligned,
            buy_threshold=buy_thr,
            sell_aligned=sell_aligned,
            sell_threshold=sell_thr,
        )
        roi = float(best.get("total_roi", 0.0))
        avg_hold = summary.get("avg_hold_minutes", float("nan"))
        med_hold = summary.get("hold_median_minutes", float("nan"))
        p90_hold = summary.get("hold_p90_minutes", float("nan"))
        hold_line = f"{ckpt.name}: roi={roi:.4f} | hold mean={avg_hold:.1f}m median={med_hold:.1f}m p90={p90_hold:.1f}m"
        return ckpt, roi, best, sell_preds, hold_line

    hold_stats_lines: List[str] = []
    for idx, (ckpt, sell_preds) in enumerate(sell_outputs, start=1):
        stage.update(completed=2 + len(sell_outputs) + idx, total=stage.total, detail=f"[{idx}/{len(sell_outputs)}] grid {ckpt.name}")
        ckpt_out, roi, best, sp, line = _grid_eval(ckpt, sell_preds)
        hold_stats_lines.append(line)
        if roi > best_roi:
            best_roi = roi
            best_ckpt = ckpt_out
            best_record = best
            best_sell_preds = sp

    stage.end("ranking complete")
    for line in hold_stats_lines:
        print("  • " + line)

    if best_ckpt is None:
        print(c("⚠️ No valid checkpoints produced ROI results.", YELLOW))
        return None, None

    shutil.copy2(best_ckpt, Path("best_model_sell.pt"))
    print(c(f"\n🏁 Best SELL checkpoint: {best_ckpt.name} total_roi={best_roi:.4f}", GREEN))
    if best_record:
        print(f"  Buy thr {best_record.get('buy_threshold'):.4f} | Sell thr {best_record.get('sell_threshold'):.4f}")

    payload = None  # we rebuild in main; keeping simple
    return best_ckpt, payload


def _feature_names_for_mode(mode: str, predictions: Predictions) -> List[str]:
    try:
        if mode == "buy":
            import feature_builder_15m_buy as fb_module  # noqa: WPF001
        else:
            import feature_builder_15m_sell as fb_module  # noqa: WPF001
        base_names = list(getattr(fb_module, "NEW_KLINE_NUMERIC_COLUMNS", []))
    except Exception:  # noqa: BLE001
        base_names = []

    names: List[str] = []
    if base_names:
        names.extend(base_names)
    names.append("entry_indicator")
    cont_cols = predictions.bundle.setup_info.get("cont_columns") or []
    names.extend(cont_cols)

    feature_dim = int(predictions.bundle.X.shape[-1])
    if len(names) != feature_dim:
        names = [f"{mode}_feature_{i:02d}" for i in range(feature_dim)]
    return names


def _grid_worker_count(args: argparse.Namespace) -> int:
    if getattr(args, "grid_workers", None) is None or args.grid_workers == 0:
        return max(1, mp.cpu_count() // 2)
    return max(1, int(args.grid_workers))


def align_buy_sell(buy: Predictions, sell: Predictions) -> Tuple[Predictions, Predictions]:
    # If sell metadata carries linked_buy_row_id, align sells to those buys
    if "linked_buy_row_id" in sell.metadata.columns:
        sell_meta = sell.metadata
        buy_ids = list(buy.row_ids)
        sell_indices: List[int] = []
        buy_indices: List[int] = []
        for buy_id in buy_ids:
            matches = sell_meta.index[sell_meta["linked_buy_row_id"] == int(buy_id)].tolist()
            if matches:
                sell_indices.append(matches[0])
                buy_indices.append(buy.row_lookup[int(buy_id)])
        if sell_indices and buy_indices:
            def _subset_by_idx(pred: Predictions, idx_list: List[int]) -> Predictions:
                metadata = pred.metadata.iloc[idx_list].reset_index(drop=True)
                expected = pred.expected_roi[idx_list]
                conf = pred.confidence[idx_list]
                extras = {key: value[idx_list] for key, value in pred.extras.items()}
                subset_bundle = Bundle(
                    mode=pred.bundle.mode,
                    X=pred.bundle.X[idx_list],
                    A=pred.bundle.A[idx_list],
                    metadata=metadata,
                    setup_info=pred.bundle.setup_info,
                )
                row_ids = metadata["base_row_id"].to_numpy(dtype=np.int64)
                row_lookup = {int(row_id): pos for pos, row_id in enumerate(row_ids)}
                return Predictions(
                    metadata=metadata,
                    expected_roi=expected,
                    confidence=conf,
                    bundle=subset_bundle,
                    extras=extras,
                    row_lookup=row_lookup,
                    row_ids=row_ids,
                )

            return _subset_by_idx(buy, buy_indices), _subset_by_idx(sell, sell_indices)

    shared_ids = np.intersect1d(buy.row_ids, sell.row_ids, assume_unique=True)
    shared_ids.sort()

    def _subset(pred: Predictions, ids: np.ndarray) -> Predictions:
        idx = [pred.row_lookup[int(row_id)] for row_id in ids]
        metadata = pred.metadata.iloc[idx].reset_index(drop=True)
        expected = pred.expected_roi[idx]
        conf = pred.confidence[idx]
        extras = {key: value[idx] for key, value in pred.extras.items()}
        subset_bundle = Bundle(
            mode=pred.bundle.mode,
            X=pred.bundle.X[idx],
            A=pred.bundle.A[idx],
            metadata=metadata,
            setup_info=pred.bundle.setup_info,
        )
        row_ids = metadata["base_row_id"].to_numpy(dtype=np.int64)
        row_lookup = {int(row_id): pos for pos, row_id in enumerate(row_ids)}
        return Predictions(
            metadata=metadata,
            expected_roi=expected,
            confidence=conf,
            bundle=subset_bundle,
            extras=extras,
            row_lookup=row_lookup,
            row_ids=row_ids,
        )

    return _subset(buy, shared_ids), _subset(sell, shared_ids)


def subset_predictions(pred: Predictions, row_ids: Iterable[int]) -> Predictions:
    unique_ids: List[int] = []
    seen: set[int] = set()
    for rid in row_ids:
        rid_int = int(rid)
        if rid_int in pred.row_lookup and rid_int not in seen:
            seen.add(rid_int)
            unique_ids.append(rid_int)

    if not unique_ids:
        empty_metadata = pred.metadata.iloc[0:0].copy()
        empty_bundle = Bundle(
            mode=pred.bundle.mode,
            X=pred.bundle.X[:0],
            A=pred.bundle.A[:0],
            metadata=empty_metadata,
            setup_info=pred.bundle.setup_info,
        )
        empty_extras = {key: value[:0] for key, value in pred.extras.items()}
        return Predictions(
            metadata=empty_metadata,
            expected_roi=np.empty((0,), dtype=np.float32),
            confidence=np.empty((0,), dtype=np.float32),
            bundle=empty_bundle,
            extras=empty_extras,
            row_lookup={},
            row_ids=np.empty((0,), dtype=np.int64),
        )

    idx = [pred.row_lookup[int(rid)] for rid in unique_ids]
    metadata = pred.metadata.iloc[idx].reset_index(drop=True)
    expected = pred.expected_roi[idx]
    confidence = pred.confidence[idx]
    extras = {key: value[idx] for key, value in pred.extras.items()}
    subset_bundle = Bundle(
        mode=pred.bundle.mode,
        X=pred.bundle.X[idx],
        A=pred.bundle.A[idx],
        metadata=metadata,
        setup_info=pred.bundle.setup_info,
    )
    row_ids = metadata["base_row_id"].to_numpy(dtype=np.int64)
    row_lookup = {int(row_id): pos for pos, row_id in enumerate(row_ids)}
    return Predictions(
        metadata=metadata,
        expected_roi=expected,
        confidence=confidence,
        bundle=subset_bundle,
        extras=extras,
        row_lookup=row_lookup,
        row_ids=row_ids,
    )


def winsorize(arr: np.ndarray, pct: float = 1.0) -> np.ndarray:
    if arr.size == 0:
        return arr
    lo = np.percentile(arr, pct)
    hi = np.percentile(arr, 100 - pct)
    return np.clip(arr, lo, hi)


def trimmed(arr: np.ndarray, proportion: float = 0.1) -> float:
    if arr.size == 0:
        return float("nan")
    k = int(np.floor(arr.size * proportion))
    if k == 0:
        return float(arr.mean())
    arr_sorted = np.sort(arr)
    trimmed_arr = arr_sorted[k:-k] if arr.size - 2 * k > 0 else arr_sorted
    return float(trimmed_arr.mean()) if trimmed_arr.size else float(arr.mean())


def _confidence_stats(values: np.ndarray, quantiles: Iterable[float] | None = None) -> Dict[str, float]:
    finite = values[np.isfinite(values)]
    if finite.size == 0:
        return {}
    stats: Dict[str, float] = {
        "min": float(np.min(finite)),
        "max": float(np.max(finite)),
        "mean": float(np.mean(finite)),
        "median": float(np.quantile(finite, 0.5)),
    }
    if quantiles is None:
        quantiles = []
    for q in quantiles:
        try:
            stats[f"p{int(q * 1000):03d}"] = float(np.quantile(finite, q))
        except ValueError:
            continue
    return stats


def _validate_threshold(
    label: str,
    candidate: Optional[float],
    values: np.ndarray,
    source: str,
) -> Optional[float]:
    if candidate is None:
        return None
    if not np.isfinite(candidate):
        print(c(f"⚠️  {label} threshold from {source} is non-finite; ignoring.", YELLOW))
        return None
    finite = values[np.isfinite(values)]
    if finite.size == 0:
        return float(candidate)
    max_val = float(np.max(finite))
    min_val = float(np.min(finite))
    eps = 1e-6
    if candidate > max_val + eps:
        print(
            c(
                f"⚠️  {label} threshold {candidate:.4f} from {source} exceeds max confidence {max_val:.4f}; falling back.",
                YELLOW,
            )
        )
        return None
    if candidate < min_val - eps:
        print(
            c(
                f"⚠️  {label} threshold {candidate:.4f} from {source} is below min confidence {min_val:.4f}; falling back.",
                YELLOW,
            )
        )
        return None
    return float(candidate)


def _load_setup_info(mode: str) -> Dict[str, Any]:
    path = Path("setup_vector_info_buy.json") if mode == "buy" else Path("setup_vector_info_sell.json")
    if not path.exists():
        raise FileNotFoundError(f"Missing setup info file for mode '{mode}' at {path}")
    with path.open("r", encoding="utf-8") as fh:
        return json.load(fh)


def fetch_coinbase_candles(
    limit: int = 350,
    product: str = "SOL-USD",
    granularity: int = 900,
    timeout: int = 10,
) -> pd.DataFrame:
    if limit <= 0:
        raise ValueError("limit must be positive")

    end_time = datetime.now(timezone.utc)
    earliest_time = end_time - timedelta(seconds=granularity * limit)
    url = f"https://api.exchange.coinbase.com/products/{product}/candles"
    max_points = 300
    record_map: Dict[int, Dict[str, float]] = {}

    current_end = end_time
    while current_end > earliest_time and len(record_map) < limit + max_points:
        chunk_start = max(earliest_time, current_end - timedelta(seconds=granularity * max_points))
        params = {
            "granularity": granularity,
            "start": chunk_start.isoformat(),
            "end": current_end.isoformat(),
        }
        try:
            response = requests.get(url, params=params, timeout=timeout)
        except requests.RequestException as exc:  # noqa: B904
            raise RuntimeError(f"Failed to reach Coinbase candles endpoint: {exc}") from exc

        if response.status_code != 200:
            raise RuntimeError(f"Coinbase API returned {response.status_code}: {response.text}")

        payload = response.json()
        if not isinstance(payload, list):
            raise RuntimeError(f"Unexpected payload from Coinbase API: {payload}")

        if not payload:
            break

        payload.sort(key=lambda row: row[0])
        for raw in payload:
            if len(raw) < 6:
                continue
            epoch = int(raw[0])
            if epoch < int(earliest_time.timestamp()):
                continue
            ts = datetime.fromtimestamp(epoch, tz=timezone.utc)
            low, high, open_, close, volume = map(float, raw[1:6])
            quote_volume = close * volume
            record_map[epoch] = {
                "open_time": ts,
                "open": open_,
                "high": high,
                "low": low,
                "close": close,
                "volume": volume,
                "quote_asset_volume": quote_volume,
                "number_of_trades": 0.0,
                "taker_buy_base_asset_volume": 0.0,
                "taker_buy_quote_asset_volume": 0.0,
                "symbol": product,
            }

        if chunk_start == earliest_time:
            break
        current_end = chunk_start

    if not record_map:
        raise RuntimeError("Parsed Coinbase response produced zero usable candles.")

    epochs = sorted(record_map.keys())
    if len(epochs) > limit:
        epochs = epochs[-limit:]
    rows = [record_map[epoch] for epoch in epochs]

    df = pd.DataFrame(rows)
    df.sort_values("open_time", inplace=True)
    df.reset_index(drop=True, inplace=True)
    return df


def _bitfinex_symbol(product: str) -> str:
    base = product.replace("-", "").upper()
    return f"t{base}"


def fetch_bitfinex_candles(
    limit: int = 5000,
    product: str = "SOL-USD",
    granularity: int = 900,
    timeout: int = 10,
    extra: int = 800,
) -> pd.DataFrame:
    if granularity != 900:
        raise ValueError("Bitfinex helper currently supports only 15m (900s) granularity.")
    if limit > 10000:
        raise ValueError("Bitfinex limit capped at 10,000.")
    symbol = _bitfinex_symbol(product)
    url = f"https://api-pub.bitfinex.com/v2/candles/trade:15m:{symbol}/hist"
    # request a buffer to survive occasional missing bars; will trim later
    req_limit = min(10000, limit + extra)
    params = {"limit": req_limit, "sort": 1}
    try:
        resp = requests.get(url, params=params, timeout=timeout)
    except requests.RequestException as exc:  # noqa: B904
        raise RuntimeError(f"Failed to reach Bitfinex candles endpoint: {exc}") from exc
    if resp.status_code != 200:
        raise RuntimeError(f"Bitfinex API returned {resp.status_code}: {resp.text}")
    payload = resp.json()
    if not isinstance(payload, list):
        raise RuntimeError(f"Unexpected Bitfinex payload: {payload}")
    if not payload:
        raise RuntimeError("Bitfinex response contained no candles.")

    rows = []
    for raw in payload:
        if len(raw) < 6:
            continue
        mts, open_, close, high, low, volume = raw[:6]
        ts = datetime.fromtimestamp(mts / 1000, tz=timezone.utc)
        rows.append(
            {
                "open_time": ts,
                "open": float(open_),
                "high": float(high),
                "low": float(low),
                "close": float(close),
                "volume": float(volume),
                "quote_asset_volume": float(volume) * float(close),
                "number_of_trades": 0.0,
                "taker_buy_base_asset_volume": 0.0,
                "taker_buy_quote_asset_volume": 0.0,
                "symbol": product,
            }
        )
    if not rows:
        raise RuntimeError("Bitfinex payload contained no usable rows.")
    df = pd.DataFrame(rows)
    df.sort_values("open_time", inplace=True)
    df.reset_index(drop=True, inplace=True)

    epochs = df["open_time"].astype("int64") // 10**9
    diffs = epochs.diff().fillna(granularity).to_numpy()

    # Take the freshest `limit` rows; ensure last 60 are contiguous 15m
    if len(df) < limit:
        raise RuntimeError(f"Bitfinex returned only {len(df)} candles (need {limit}).")
    kept = df.tail(limit).reset_index(drop=True)
    epochs_kept = kept["open_time"].astype("int64") // 10**9
    tail_diffs = np.diff(epochs_kept.to_numpy())
    if len(tail_diffs) >= 60:
        tail_context = tail_diffs[-60:]
        if not np.all(tail_context == granularity):
            raise RuntimeError("Gaps detected within final 60-context window; aborting.")
    return kept


def _timestamp_to_base_row_id(ts: pd.Timestamp, granularity: int) -> int:
    if not isinstance(ts, pd.Timestamp):
        ts = pd.to_datetime(ts, utc=True)
    elif ts.tzinfo is None:
        ts = ts.tz_localize("UTC")
    else:
        ts = ts.tz_convert("UTC")
    return int(ts.value // (granularity * 1_000_000_000))


def _save_feature_artifacts(
    *,
    buy_bundle: Bundle,
    sell_bundle: Bundle,
    candles: Optional[pd.DataFrame],
    label: str,
    timestamp_str: Optional[str] = None,
    out_dir: Path = FEATURE_DUMP_DIR,
) -> List[Path]:
    """
    Persist feature tensors/metadata for later inspection.
    Files are timestamped to avoid overwrites.
    """
    out_dir.mkdir(parents=True, exist_ok=True)
    ts = timestamp_str or datetime.utcnow().strftime("%Y%m%d_%H%M%S")
    paths: List[Path] = []

    def _dump_bundle(bundle: Bundle, mode: str) -> None:
        npz_path = out_dir / f"{label}_{mode}_{ts}.npz"
        meta_path = out_dir / f"{label}_{mode}_metadata_{ts}.parquet"
        np.savez_compressed(npz_path, X=bundle.X, A=bundle.A)
        bundle.metadata.to_parquet(meta_path, index=False)
        paths.extend([npz_path, meta_path])

    _dump_bundle(buy_bundle, "buy")
    _dump_bundle(sell_bundle, "sell")

    if candles is not None:
        candle_path = out_dir / f"{label}_candles_{ts}.parquet"
        candles.to_parquet(candle_path, index=False)
        paths.append(candle_path)
    return paths


def _build_inference_bundle(
    module,
    candles: pd.DataFrame,
    granularity: int,
    mode: str,
    eval_window: Optional[int] = None,
    *,
    buy_candles: Optional[pd.DataFrame] = None,
    align_live_markers: bool = False,
    use_next_setup: bool = False,
) -> Bundle:
    start_time = time.time()
    hist = module.NEW_HISTORY_CANDLES
    if len(candles) < hist:
        raise RuntimeError(f"Need at least {hist} candles to build inference sequences for {mode}.")

    seq_list: List[np.ndarray] = []
    attn_list: List[np.ndarray] = []
    meta_rows: List[Dict[str, Any]] = []

    numeric_cols = module.NEW_KLINE_NUMERIC_COLUMNS
    recent = getattr(module, "RECENT_ATTENTION_CANDLES", 0)

    timestamps = pd.to_datetime(candles["timestamp"], utc=True)

    # Compute setup vectors once over the full history to match training-time
    # rolling state (ADX/OBV/RSI/etc) while still being usable live. We reuse
    # the current candle's setup row; optionally the next candle can be used
    # when available (use_next_setup=True) to mirror the training extractor
    # that attaches setup features from the entry bar immediately after the
    # history window.
    setup_bin_df: Optional[pd.DataFrame] = None
    setup_cont_df: Optional[pd.DataFrame] = None
    if hasattr(module, "compute_setup_vectors"):
        try:
            setup_bin_df, setup_cont_df = module.compute_setup_vectors(candles)
        except Exception as exc:  # noqa: BLE001
            print(c(f"⚠️  Failed to compute setup vectors for {mode} inference bundle: {exc}", YELLOW))
            setup_bin_df, setup_cont_df = None, None

    support_window = min(getattr(module, "STRUCT_SUPPORT_WINDOW", hist), len(candles))
    if eval_window is not None and eval_window > 0:
        eval_window = min(eval_window, len(candles))
        start_idx = max(hist - 1, len(candles) - eval_window)
    else:
        start_idx = max(hist - 1, support_window - 1)
    for idx in range(start_idx, len(candles)):
        window = candles.iloc[idx - hist + 1 : idx + 1]
        features = window[numeric_cols].to_numpy(np.float32)
        entry_indicator = np.zeros((hist, 1), dtype=np.float32)

        marker_idx: Optional[int] = None
        marker_ts: Optional[pd.Timestamp] = None
        linked_buy_row_id: Optional[int] = None

        if align_live_markers and mode == "sell" and buy_candles is not None and len(buy_candles) >= idx + 1:
            buy_window = buy_candles.iloc[idx - hist + 1 : idx + 1]
            buy_ts = pd.to_datetime(buy_window["timestamp"].iloc[-1], utc=True, errors="coerce")
            if pd.notna(buy_ts):
                ts_int = buy_ts.value
                ts_vals = timestamps.iloc[idx - hist + 1 : idx + 1].view("int64")
                matches = np.nonzero(ts_vals == ts_int)[0]
                if matches.size:
                    marker_idx = int(matches[-1])
                    marker_ts = buy_ts
                    linked_buy_row_id = _timestamp_to_base_row_id(buy_ts, granularity)

        if marker_idx is None:
            marker_idx = hist - 1
            marker_ts = timestamps.iloc[idx]

        entry_indicator[marker_idx, 0] = 1.0
        seq = np.concatenate([features, entry_indicator], axis=1)
        seq_list.append(seq)

        attn = np.full(hist, module.ATTN_BASE_WEIGHT, dtype=np.float32)
        if recent:
            attn[-recent:] = module.ATTN_RECENT_WEIGHT
        attn_list.append(attn)

        ts = timestamps.iloc[idx]
        meta: Dict[str, Any] = {
            "timestamp": ts,
            "mint": window["mint"].iloc[-1],
            "open_price": float(window.get("open_raw", window["open"]).iloc[-1]),
            "high_price": float(window.get("high_raw", window["high"]).iloc[-1]),
            "low_price": float(window.get("low_raw", window["low"]).iloc[-1]),
            "close_price": float(window.get("close_raw", window["close"]).iloc[-1]),
            "volume_raw": float(window.get("quote_asset_volume_raw", window["quote_asset_volume"]).iloc[-1]),
            "base_row_id": _timestamp_to_base_row_id(ts, granularity),
        }

        # Training-consistent: entry price is the current bar's close (after trimming in-progress bar).
        meta["entry_price"] = float(window.get("close_raw", window["close"]).iloc[-1])
        # Mark as an explicit entry price so inference trades are not filtered out.
        meta["entry_price_source"] = "entry_price"

        if marker_ts is not None:
            meta["entry_marker_ts"] = marker_ts
            meta["entry_marker_idx"] = marker_idx
        if align_live_markers and mode == "sell" and linked_buy_row_id is not None:
            meta["linked_buy_row_id"] = linked_buy_row_id

        if setup_bin_df is not None and setup_cont_df is not None:
            setup_idx = idx + 1 if (use_next_setup and idx + 1 < len(setup_cont_df)) else idx
            setup_idx = min(setup_idx, len(setup_cont_df) - 1)
            try:
                cont_row = setup_cont_df.iloc[setup_idx]
                for col in module.SETUP_CONT_BASE_COLS:
                    meta[f"setup_cont_{col}"] = float(cont_row[col])
                bin_row = setup_bin_df.iloc[setup_idx]
                for col in module.SETUP_BIN_BASE_COLS:
                    meta[f"setup_bin_{col}"] = float(bin_row[col])
            except Exception as exc:  # noqa: BLE001
                print(c(f"⚠️  Failed to attach setup vectors at idx {setup_idx} for {mode}: {exc}", YELLOW))

        meta_rows.append(meta)

    X = np.stack(seq_list).astype(np.float32)[:, :, np.newaxis, :]
    A = np.stack(attn_list).astype(np.float32)[:, :, np.newaxis]
    metadata = pd.DataFrame(meta_rows)
    horizon = getattr(module, "NEW_FUTURE_CANDLES", 60)
    step_minutes = 15
    for minutes in (step_minutes * k for k in range(1, horizon + 1)):
        metadata[f"return_{minutes}m"] = np.nan
    setup_info = _load_setup_info(mode)
    bundle = Bundle(mode=mode, X=X, A=A, metadata=metadata, setup_info=setup_info)
    _append_setup_features(bundle, setup_info)
    elapsed = time.time() - start_time
    print(f"    • {mode.upper()} inference bundle build time {elapsed:.2f}s")
    return bundle


def _zero_missing_live_fields(bundle: Bundle, module, fields: Iterable[str]) -> None:
    """
    Zero selected feature columns (and metadata) to mimic legacy Coinbase gaps.
    Applies only to the base dynamic stream; setup features are left intact.
    """
    base_cols = list(module.NEW_KLINE_NUMERIC_COLUMNS) + ["entry_indicator"]
    field_set = set(fields)
    for name in field_set:
        if name in bundle.metadata.columns:
            bundle.metadata[name] = 0.0
        try:
            idx = base_cols.index(name)
        except ValueError:
            continue
        bundle.X[..., idx] = 0.0


def _zero_missing_live_fields_report(bundle: Bundle, module, fields: Iterable[str]) -> str:
    base_cols = list(module.NEW_KLINE_NUMERIC_COLUMNS) + ["entry_indicator"]
    notes: List[str] = []
    for name in fields:
        frac_zero = None
        if name in base_cols:
            try:
                idx = base_cols.index(name)
                frac_zero = float(np.mean(np.isclose(bundle.X[..., idx], 0.0)))
            except Exception:
                frac_zero = None
        if frac_zero is not None:
            notes.append(f"{name}=zero_frac{frac_zero:.3f}")
        elif name in bundle.metadata.columns:
            notes.append(f"{name}=metadata_zeroed")
    return "; ".join(notes)


def _parse_us_date(value: str, *, end_of_day: bool) -> pd.Timestamp:
    raw = value.strip()
    formats = [
        "%m/%d/%Y %I:%M %p",
        "%m/%d/%Y %H:%M",
        "%m/%d/%y %I:%M %p",
        "%m/%d/%y %H:%M",
        "%m/%d/%Y",
        "%m/%d/%y",
    ]
    matched_fmt: Optional[str] = None
    parsed: Optional[datetime] = None
    for fmt in formats:
        try:
            parsed = datetime.strptime(raw, fmt)
            matched_fmt = fmt
            break
        except ValueError:
            continue
    if parsed is None or matched_fmt is None:
        raise ValueError(
            f"Could not parse '{value}' as a US-formatted date (expected MM/DD/YYYY or MM/DD/YYYY HH:MM)."
        )
    if "H" not in matched_fmt and "I" not in matched_fmt:
        if end_of_day:
            parsed = parsed.replace(hour=23, minute=59, second=59, microsecond=999_999)
        else:
            parsed = parsed.replace(hour=0, minute=0, second=0, microsecond=0)
    return pd.Timestamp(parsed, tz=timezone.utc)


def _parse_unseen_range_spec(raw: Optional[str], granularity: int) -> Optional[Tuple[pd.Timestamp, pd.Timestamp]]:
    if raw is None:
        return None
    text = str(raw).strip()
    if not text:
        return None
    splitter = None
    for delim in (" to ", " - ", "-"):
        if delim in text:
            splitter = delim
            break
    if splitter is None:
        raise ValueError(
            "Unseen range must be provided as 'start-end' in US format (e.g., 08/01/2024-08/05/2024)."
        )
    start_raw, end_raw = text.split(splitter, 1)
    start_ts = _parse_us_date(start_raw, end_of_day=False)
    end_ts = _parse_us_date(end_raw, end_of_day=True)
    if end_ts <= start_ts:
        raise ValueError("Unseen range end must be after the start.")
    start_ts = start_ts.floor(f"{granularity}s")
    end_ts = end_ts.ceil(f"{granularity}s")
    return start_ts, end_ts


def _fetch_binanceus_range(
    *,
    product: str,
    granularity: int,
    start_ts: pd.Timestamp,
    end_ts: pd.Timestamp,
    timeout: int = 10,
) -> pd.DataFrame:
    import trading  # noqa: WPF001

    if granularity != 900:
        raise ValueError("Binance.US fetch supports only 15m (900s) granularity.")
    start = pd.to_datetime(start_ts, utc=True)
    end = pd.to_datetime(end_ts, utc=True)
    if start >= end:
        raise ValueError("start_ts must be earlier than end_ts for Binance.US range fetch.")

    symbol = trading._binance_symbol(product)  # pylint: disable=protected-access
    interval = "15m"
    max_limit = 1500
    rows: List[Dict[str, Any]] = []

    current_start_ms = int(start.timestamp() * 1000)
    end_ms = int(end.timestamp() * 1000)
    step_ms = granularity * 1000

    while current_start_ms < end_ms:
        current_end_ms = min(end_ms, current_start_ms + step_ms * max_limit)
        params = {
            "symbol": symbol,
            "interval": interval,
            "startTime": current_start_ms,
            "endTime": current_end_ms,
            "limit": max_limit,
        }
        resp = requests.get("https://api.binance.us/api/v3/klines", params=params, timeout=timeout)
        if resp.status_code != 200:
            raise RuntimeError(f"Binance.US range fetch failed: {resp.status_code} {resp.text}")
        payload = resp.json()
        if not isinstance(payload, list):
            raise RuntimeError(f"Unexpected Binance.US payload for range fetch: {payload}")
        if not payload:
            current_start_ms = current_end_ms
            continue

        for raw in payload:
            if len(raw) < 11:
                continue
            open_time_ms = int(raw[0])
            close_time_ms = int(raw[6]) if len(raw) > 6 else open_time_ms + step_ms
            ts = datetime.fromtimestamp(open_time_ms / 1000, tz=timezone.utc)
            quote_volume = float(raw[7])
            rows.append(
                {
                    "open_time": ts,
                    "open": float(raw[1]),
                    "high": float(raw[2]),
                    "low": float(raw[3]),
                    "close": float(raw[4]),
                    "volume": float(raw[5]),
                    "quote_asset_volume": quote_volume,
                    "number_of_trades": float(raw[8]),
                    "taker_buy_base_asset_volume": float(raw[9]),
                    "taker_buy_quote_asset_volume": float(raw[10]),
                    "close_time": datetime.fromtimestamp(close_time_ms / 1000, tz=timezone.utc),
                    "symbol": product,
                }
            )

        last_open = int(payload[-1][0])
        current_start_ms = last_open + step_ms
        if len(payload) < max_limit and current_start_ms < current_end_ms:
            current_start_ms = current_end_ms

    if not rows:
        raise RuntimeError("Binance.US returned no candles for the requested range.")

    df = pd.DataFrame(rows)
    df.sort_values("open_time", inplace=True)
    df.reset_index(drop=True, inplace=True)
    return df


def _download_unseen_range_candles(
    product: str,
    granularity: int,
    support_window: int,
    start_ts: pd.Timestamp,
    end_ts: pd.Timestamp,
) -> pd.DataFrame:
    fetch_start = start_ts - timedelta(seconds=granularity * support_window)
    df = _fetch_binanceus_range(
        product=product,
        granularity=granularity,
        start_ts=fetch_start,
        end_ts=end_ts,
    )
    for col in (
        "quote_asset_volume",
        "number_of_trades",
        "taker_buy_base_asset_volume",
        "taker_buy_quote_asset_volume",
        "symbol",
    ):
        if col not in df.columns:
            df[col] = product if col == "symbol" else 0.0
    df = df[
        [
            "open_time",
            "open",
            "high",
            "low",
            "close",
            "volume",
            "quote_asset_volume",
            "number_of_trades",
            "taker_buy_base_asset_volume",
            "taker_buy_quote_asset_volume",
            "symbol",
        ]
    ].copy()
    df.sort_values("open_time", inplace=True)
    df.reset_index(drop=True, inplace=True)
    return df


def build_unseen_inference_bundles(
    limit: int = 350,
    product: str = "SOL-USD",
    granularity: int = 900,
    *,
    trim_latest: bool = False,
    experiment2_zero_missing: bool = False,
    match_trading: bool = False,
    date_range: Optional[Tuple[pd.Timestamp, pd.Timestamp]] = None,
    full_normalize: bool = False,
    raw_full_df: Optional[pd.DataFrame] = None,
) -> Tuple[Bundle, Bundle, pd.DataFrame]:
    support_window = 5000
    import feature_builder_15m_buy as fb_buy  # noqa: WPF001
    import feature_builder_15m_sell as fb_sell  # noqa: WPF001

    print(header("Unseen Inference Mode"))
    trim_buffer = 1 if trim_latest else 0
    eval_limit = limit
    if date_range is None:
        history_needed = support_window + eval_limit
        fetch_total = history_needed + max(1, trim_buffer)  # allow trimming the most recent bar
        print(
            f"  • Fetching {fetch_total} candles via live pipeline (Binance.US tail + Bitfinex backbone fallback) "
            f"for structural context and evaluation ({product}, {granularity}s)…"
        )
        import trading  # noqa: WPF001

        raw = trading.download_recent_candles(
            product=product,
            granularity=granularity,
            min_count=history_needed,
            padding=60,
            logger=None,
            offline_source=None,
            prefer_offline=False,
        )
        raw = raw.tail(fetch_total).reset_index(drop=True)
        if len(raw) < history_needed:
            raise RuntimeError(f"Downloaded only {len(raw)} candles; need {history_needed} for unseen inference.")
        raw["open_time"] = pd.to_datetime(raw["open_time"], utc=True)
    else:
        range_start, range_end = date_range
        print(
            f"  • Fetching Binance.US candles for {range_start.isoformat()} → {range_end.isoformat()} "
            f"with {support_window} bars of structural context ({product}, {granularity}s)…"
        )
        try:
            raw = _download_unseen_range_candles(
                product,
                granularity,
                support_window,
                range_start,
                range_end,
            )
            if raw.empty:
                raise RuntimeError("No candles downloaded for the requested unseen date range.")
            raw["open_time"] = pd.to_datetime(raw["open_time"], utc=True)
        except Exception as exc:  # noqa: BLE001
            print(c(f"⚠️  Binance.US range fetch failed ({exc}); attempting offline backfill.", YELLOW))
            offline_df, offline_meta = load_full_dataset(None)
            offline_df = offline_df.copy()
            offline_df["open_time"] = pd.to_datetime(offline_df["open_time"], utc=True, errors="coerce")
            window_start = range_start - timedelta(seconds=granularity * support_window)
            window_end = range_end + timedelta(seconds=granularity * trim_buffer)
            keep_cols = [
                "open_time",
                "open",
                "high",
                "low",
                "close",
                "volume",
                "quote_asset_volume",
                "number_of_trades",
                "taker_buy_base_asset_volume",
                "taker_buy_quote_asset_volume",
                "symbol",
            ]
            for col in keep_cols:
                if col not in offline_df.columns:
                    offline_df[col] = product if col == "symbol" else 0.0
            offline_df["symbol"] = offline_df["symbol"].fillna(product)
            raw = offline_df[
                (offline_df["open_time"] >= window_start)
                & (offline_df["open_time"] <= window_end)
            ][keep_cols].copy()
            if raw.empty:
                raise RuntimeError(
                    f"Offline dataset {offline_meta['path']} does not cover requested range "
                    f"{range_start} → {range_end} with support window."
                )
            print(
                c(
                    f"  • Using offline dataset {offline_meta['path'].name} for unseen range ({len(raw)} candles).",
                    CYAN,
                )
            )
        range_mask = (raw["open_time"] >= range_start) & (raw["open_time"] <= range_end)
        eval_limit = int(range_mask.sum())

        expected_eval = int((range_end - range_start).total_seconds() // granularity)
        if eval_limit < expected_eval:
            try:
                offline_df, offline_meta = load_full_dataset(None)
            except Exception:
                offline_df = None
            if offline_df is not None:
                offline_df = offline_df.copy()
                offline_df["open_time"] = pd.to_datetime(offline_df["open_time"], utc=True, errors="coerce")
                window_start = range_start - timedelta(seconds=granularity * support_window)
                window_end = range_end + timedelta(seconds=granularity * trim_buffer)
                keep_cols = [
                    "open_time",
                    "open",
                    "high",
                    "low",
                    "close",
                    "volume",
                    "quote_asset_volume",
                    "number_of_trades",
                    "taker_buy_base_asset_volume",
                    "taker_buy_quote_asset_volume",
                    "symbol",
                ]
                for col in keep_cols:
                    if col not in offline_df.columns:
                        offline_df[col] = product if col == "symbol" else 0.0
                offline_df["symbol"] = offline_df["symbol"].fillna(product)
                candidate = offline_df[
                    (offline_df["open_time"] >= window_start)
                    & (offline_df["open_time"] <= window_end)
                ][keep_cols].copy()
                candidate_range = (candidate["open_time"] >= range_start) & (candidate["open_time"] <= range_end)
                cand_eval = int(candidate_range.sum())
                if cand_eval >= expected_eval:
                    raw = candidate
                    eval_limit = expected_eval
                    print(
                        c(
                            f"  • Range coverage upgraded to expected {expected_eval} candles using offline dataset {offline_meta['path'].name}.",
                            CYAN,
                        )
                    )
                else:
                    print(
                        c(
                            f"⚠️  Offline backfill only covers {cand_eval}/{expected_eval} candles in requested range; continuing with {eval_limit}.",
                            YELLOW,
                        )
                    )

        if eval_limit <= 0:
            raise RuntimeError(
                f"No candles found inside the requested unseen range ({range_start} → {range_end})."
            )
        min_context = max(fb_buy.NEW_HISTORY_CANDLES, 1)
        support_effective = support_window
        history_needed = eval_limit + support_effective
        fetch_need = history_needed + trim_buffer

        # If Binance.US does not provide enough coverage, try to backfill with the local dataset before erroring out.
        if len(raw) < fetch_need or (len(raw) - eval_limit - trim_buffer) < support_window:
            try:
                offline_df, offline_meta = load_full_dataset(None)
            except Exception as exc:  # noqa: BLE001
                offline_df = None
                print(c(f"⚠️  Backfill failed; no offline dataset available ({exc})", YELLOW))

            if offline_df is not None:
                before_len = len(raw)
                offline_df = offline_df.copy()
                offline_df["open_time"] = pd.to_datetime(offline_df["open_time"], utc=True, errors="coerce")
                keep_cols = [
                    "open_time",
                    "open",
                    "high",
                    "low",
                    "close",
                    "volume",
                    "quote_asset_volume",
                    "number_of_trades",
                    "taker_buy_base_asset_volume",
                    "taker_buy_quote_asset_volume",
                    "symbol",
                ]
                for col in keep_cols:
                    if col not in offline_df.columns:
                        offline_df[col] = product if col == "symbol" else 0.0
                offline_df["symbol"] = offline_df["symbol"].fillna(product)

                combined = pd.concat(
                    [offline_df[keep_cols], raw[keep_cols]],
                    ignore_index=True,
                )
                combined = combined.dropna(subset=["open_time"])
                combined["open_time"] = pd.to_datetime(combined["open_time"], utc=True)
                combined.sort_values("open_time", inplace=True)
                combined = combined.drop_duplicates(subset=["open_time"], keep="last")

                # Keep only candles up to the requested end (plus trim buffer) and take the freshest window needed.
                end_ceiling = range_end + pd.Timedelta(seconds=granularity * trim_buffer)
                combined = combined[combined["open_time"] <= end_ceiling]
                if len(combined) >= fetch_need:
                    raw = combined.tail(fetch_need).reset_index(drop=True)
                    added = len(raw) - before_len
                    print(
                        c(
                            f"  • Backfilled unseen range with offline dataset {offline_meta['path'].name}; "
                            f"using {len(raw)} candles ({max(0, added)} added).",
                            CYAN,
                        )
                    )
                else:
                    print(
                        c(
                            f"⚠️  Offline backfill insufficient ({len(combined)} < {fetch_need}); "
                            "continuing with available history.",
                            YELLOW,
                        )
                    )

        support_possible = len(raw) - eval_limit - trim_buffer
        if support_possible < support_effective:
            raise RuntimeError(
                f"Downloaded only {len(raw)} candles; need at least {eval_limit + support_effective + trim_buffer} "
                f"to cover the requested range ({eval_limit} eval candles + {support_effective} context"
                f"{' +1 trim buffer' if trim_buffer else ''})."
            )
        if len(raw) < fetch_need:
            raise RuntimeError(
                f"Downloaded only {len(raw)} candles; need {fetch_need} to evaluate range "
                f"{range_start} → {range_end} with structural context (support {support_effective})."
            )
        raw = raw.tail(fetch_need).reset_index(drop=True)
    raw["open_time"] = pd.to_datetime(raw["open_time"], utc=True)
    epochs = raw["open_time"].astype("int64") // 10**9
    tail_diffs = np.diff(epochs.to_numpy())
    if len(tail_diffs) >= 60 and not np.all(tail_diffs[-60:] == granularity):
        raise RuntimeError("Gaps detected within final 60-context window after merge; aborting.")
    print(f"  • Downloaded history: {len(raw)} candles. Spans {(len(raw) * granularity) / 3600:.2f} hours.")

    # Align predictive feature generation with full-dataset evaluation: use the same training-capable generator
    # (no cached live artifacts) unless explicitly matching trading.py.
    predictive_gen = _TRADING_PREDICTIVE_GENERATOR if match_trading else None

    if full_normalize:
        if raw_full_df is None:
            raw_full_df, _ = load_full_dataset(None)
        raw_full_df = raw_full_df.copy()
        raw_full_df["open_time"] = pd.to_datetime(raw_full_df["open_time"], utc=True, errors="coerce")
        combined_raw = pd.concat([raw_full_df, raw], ignore_index=True)
        combined_raw = combined_raw.dropna(subset=["open_time"]).drop_duplicates(subset=["open_time"], keep="last")
        norm_start = time.time()
        print(
            "  • Full-normalize ON: computing normalization over combined dataset "
            f"{len(combined_raw):,} rows (base + unseen); applying to unseen tail for BUY/SELL."
        )

        def _normalize_with_full(module, base_raw: pd.DataFrame) -> pd.DataFrame:
            prepared = module.prepare_new_kline_dataframe(base_raw.copy(), predictive_generator=predictive_gen)
            normalized = module.normalize_new_kline_features(prepared)
            target_ts = pd.to_datetime(raw["open_time"], utc=True, errors="coerce")
            target_ts = pd.Index(target_ts.dropna().unique()).sort_values()
            normalized = normalized.drop_duplicates(subset=["timestamp"], keep="last")
            normalized_indexed = normalized.set_index("timestamp")
            subset = normalized_indexed.reindex(target_ts).reset_index()
            subset.rename(columns={"index": "timestamp"}, inplace=True)
            subset = subset.dropna(subset=["timestamp"])
            return subset

        buy_candles = _normalize_with_full(fb_buy, combined_raw)
        sell_candles = _normalize_with_full(fb_sell, combined_raw)
        print(f"  • Full-normalize applied in {time.time() - norm_start:.2f}s")
    else:
        buy_candles = fb_buy.prepare_new_kline_dataframe(
            raw.copy(),
            predictive_generator=predictive_gen,
        )
        buy_candles = fb_buy.normalize_new_kline_features(buy_candles)

        sell_candles = fb_sell.prepare_new_kline_dataframe(
            raw.copy(),
            predictive_generator=predictive_gen,
        )
        sell_candles = fb_sell.normalize_new_kline_features(sell_candles)

    # Optional: trim the in-progress candle (Coinbase supplies the current forming bar) for live-style unseen runs.
    if trim_latest:
        if len(buy_candles) > 0:
            buy_candles = buy_candles.iloc[:-1].reset_index(drop=True)
        if len(sell_candles) > 0:
            sell_candles = sell_candles.iloc[:-1].reset_index(drop=True)

    if len(buy_candles) > history_needed:
        buy_candles = buy_candles.tail(history_needed)
    if len(sell_candles) > history_needed:
        sell_candles = sell_candles.tail(history_needed)
    if len(buy_candles) < history_needed or len(sell_candles) < history_needed:
        raise RuntimeError(
            f"Need {history_needed} candles after trimming latest bar for unseen inference; have {len(buy_candles)}."
        )
    buy_candles = buy_candles.reset_index(drop=True)
    sell_candles = sell_candles.reset_index(drop=True)

    eval_window = eval_limit if (match_trading or date_range is not None) else fb_buy.NEW_HISTORY_CANDLES
    buy_bundle = _build_inference_bundle(
        fb_buy,
        buy_candles,
        granularity,
        "buy",
        eval_window=eval_window,
    )
    sell_bundle = _build_inference_bundle(
        fb_sell,
        sell_candles,
        granularity,
        "sell",
        eval_window=eval_window,
        buy_candles=buy_candles,
    )

    if experiment2_zero_missing:
        missing_fields = [
            "number_of_trades",
            "taker_buy_base_asset_volume",
            "taker_buy_quote_asset_volume",
        ]
        _zero_missing_live_fields(buy_bundle, fb_buy, missing_fields)
        _zero_missing_live_fields(sell_bundle, fb_sell, missing_fields)

    print(
        f"  • Generated inference sequences: buy {buy_bundle.X.shape[0]} | "
        f"sell {sell_bundle.X.shape[0]}"
    )
    return buy_bundle, sell_bundle, buy_candles.tail(eval_window).reset_index(drop=True)


# Backwards-compatible alias for older callers (e.g., trading.py import path)
def build_unseen_bundles(
    limit: int = 350,
    product: str = "SOL-USD",
    granularity: int = 900,
    *,
    experiment2_zero_missing: bool = False,
    match_trading: bool = False,
    date_range: Optional[Tuple[pd.Timestamp, pd.Timestamp]] = None,
    full_normalize: bool = False,
    raw_full_df: Optional[pd.DataFrame] = None,
) -> Tuple[Bundle, Bundle, pd.DataFrame]:
    return build_unseen_inference_bundles(
        limit=limit,
        product=product,
        granularity=granularity,
        experiment2_zero_missing=experiment2_zero_missing,
        match_trading=match_trading,
        date_range=date_range,
        full_normalize=full_normalize,
        raw_full_df=raw_full_df,
    )


def load_full_dataset(path: Optional[Path]) -> Tuple[pd.DataFrame, Dict[str, Any]]:
    candidates: List[Path] = []
    if path is not None:
        candidates.append(path.expanduser())
    for fallback in FULL_DATASET_CANDIDATES:
        fallback = fallback.expanduser()
        if fallback not in candidates:
            candidates.append(fallback)

    tried: List[str] = []
    for candidate in candidates:
        if not candidate.exists():
            tried.append(str(candidate))
            continue

        suffix = candidate.suffix.lower()
        if suffix in {".csv", ".txt"}:
            df = pd.read_csv(candidate)
        elif suffix in {".parquet", ".pq"}:
            df = pd.read_parquet(candidate)
        else:
            tried.append(f"{candidate} (unsupported extension)")
            continue

        raw_cols = [
            "open",
            "high",
            "low",
            "close",
            "volume",
            "quote_asset_volume",
            "number_of_trades",
            "taker_buy_base_asset_volume",
            "taker_buy_quote_asset_volume",
        ]
        has_raw = False
        for col in raw_cols:
            raw_col = f"{col}_raw"
            if raw_col in df.columns:
                has_raw = True
                df[col] = df[raw_col]

        if not has_raw:
            pass

        if "mint" not in df.columns:
            df["mint"] = "SOL-USD"

        if "open_time_iso" in df.columns:
            df["open_time"] = df["open_time_iso"]
        elif "open_time" in df.columns:
            numeric_open = pd.to_numeric(df["open_time"], errors="coerce")
            finite = numeric_open[np.isfinite(numeric_open)]
            if finite.size:
                magnitude = float(np.nanmax(np.abs(finite)))
                if magnitude > 1e14:
                    converted = pd.to_datetime(numeric_open, unit="us", utc=True)
                elif magnitude > 1e11:
                    converted = pd.to_datetime(numeric_open, unit="ms", utc=True)
                else:
                    converted = pd.to_datetime(numeric_open, unit="s", utc=True)
                df["open_time"] = converted.dt.strftime("%Y-%m-%d %H:%M:%S+00:00")

        meta = {
            "path": candidate,
            "rows": int(len(df)),
            "missing_raw": not has_raw,
        }
        return df, meta

    searched = ", ".join(tried) if tried else "no candidate paths located"
    raise FileNotFoundError(
        f"Unable to locate full dataset for feature rebuild. Checked: {searched}"
    )


def build_mode_bundle(
    raw_df: pd.DataFrame,
    module,
    mode: str,
    progress: Optional[Callable[[float, str], None]] = None,
    *,
    match_trading: bool = False,
    align_live_markers: bool = False,
    pre_candles: Optional[pd.DataFrame] = None,
) -> Tuple[Bundle, pd.DataFrame, Dict[str, Any]]:
    def _progress(ratio: float, detail: str) -> None:
        if progress is not None:
            progress(max(0.0, min(1.0, ratio)), detail)

    if pre_candles is None:
        start_time = time.time()
        _progress(0.05, "preparing candles")
        predictive_gen = _TRADING_PREDICTIVE_GENERATOR if match_trading else None
        candles = module.prepare_new_kline_dataframe(raw_df, predictive_generator=predictive_gen)
        _progress(0.25, "normalizing features")
        candles = module.normalize_new_kline_features(candles)
        prep_elapsed = time.time() - start_time
        print(f"    • {mode.upper()} feature prep/normalize time {prep_elapsed:.2f}s")
    else:
        candles = pre_candles.copy()
        _progress(0.25, "using pre-normalized candles")
    _progress(0.45, "extracting sequences")
    X, A, M = module.extract_sequences_from_new_kline(
        candles=candles,
        hist_candles=module.NEW_HISTORY_CANDLES,
        horizon_candles=module.NEW_FUTURE_CANDLES,
        min_window_range_bps=DEFAULT_MIN_WINDOW_RANGE_BPS,
        hold_minutes=DEFAULT_HOLD_MINUTES,
        bps=DEFAULT_BARRIER_BPS,
    )
    if len(M) == 0:
        raise RuntimeError(
            f"No sequences were extracted for {mode}. Ensure the dataset spans at least "
            f"{module.NEW_HISTORY_CANDLES + module.NEW_FUTURE_CANDLES} candles."
        )

    M = M.reset_index(drop=True)
    ts_series = pd.to_datetime(M["timestamp"], utc=True, errors="coerce")
    diffs = ts_series.diff().dt.total_seconds().dropna().to_numpy()
    granularity = int(np.median(diffs)) if diffs.size else 900
    if granularity <= 0:
        granularity = 900
    base_row_id = (ts_series.view("int64") // (granularity * 1_000_000_000)).astype(np.int64)
    M["base_row_id"] = base_row_id
    if align_live_markers:
        entry_idx = len(module.NEW_KLINE_NUMERIC_COLUMNS)
        entry_pos = X.shape[1] - 1 if X.shape[1] > 0 else 0
        X[:, :, 0, entry_idx] = 0.0
        X[:, entry_pos, 0, entry_idx] = 1.0
        M["entry_marker_ts"] = ts_series
        M["entry_marker_idx"] = entry_pos
        if mode == "sell":
            M["linked_buy_row_id"] = base_row_id
    M["is_augmented"] = 0
    if "timestamp" in M.columns:
        M["timestamp"] = pd.to_datetime(M["timestamp"], utc=True, errors="coerce")

    _progress(0.70, f"finalizing tensors ({len(M):,} seq)")
    setup_info = _load_setup_info(mode)
    bundle = Bundle(
        mode=mode,
        X=X.astype(np.float32, copy=False),
        A=A.astype(np.float32, copy=False),
        metadata=M,
        setup_info=setup_info,
    )
    _append_setup_features(bundle, setup_info)

    candles_out = candles.copy()
    if "timestamp" in candles_out.columns:
        candles_out["timestamp"] = pd.to_datetime(candles_out["timestamp"], utc=True, errors="coerce")

    meta = {
        "sequences": int(len(M)),
        "feature_dim": int(bundle.X.shape[-1]),
    }

    # sequence extraction timing
    # (prep timing logged above; this covers extraction + setup append)
    # No additional timer here to avoid double-counting.
    _progress(1.0, "complete")
    return bundle, candles_out, meta


def _apply_cli_threshold_overrides(
    args: argparse.Namespace,
    buy_values: np.ndarray,
    sell_values: np.ndarray,
    base_buy: float,
    base_sell: float,
    base_source: str,
) -> Tuple[float, float, str, bool]:
    buy_threshold = float(base_buy)
    sell_threshold = float(base_sell)
    overrides: List[str] = []

    if getattr(args, "buy_threshold", None) is not None:
        candidate = _validate_threshold("Buy", float(args.buy_threshold), buy_values, "CLI override")
        if candidate is not None:
            buy_threshold = candidate
            overrides.append("buy")
    if getattr(args, "sell_threshold", None) is not None:
        candidate = _validate_threshold("Sell", float(args.sell_threshold), sell_values, "CLI override")
        if candidate is not None:
            sell_threshold = candidate
            overrides.append("sell")

    if overrides:
        label = f"CLI override ({'/'.join(overrides)})"
        return buy_threshold, sell_threshold, label, True

    return buy_threshold, sell_threshold, base_source, False


def _resolve_thresholds(
    args: argparse.Namespace,
    buy: Predictions,
    sell: Predictions,
) -> Tuple[float, float, str]:
    buy_values = buy.confidence.astype(np.float32)
    sell_values = sell.confidence.astype(np.float32)
    default_buy = float(np.quantile(buy_values, 0.82))
    default_sell = float(np.quantile(sell_values, 0.90))
    default_source = "quantiles (buy conf 0.82, sell conf 0.90)"

    cli_buy, cli_sell, cli_source, cli_used = _apply_cli_threshold_overrides(
        args,
        buy_values,
        sell_values,
        default_buy,
        default_sell,
        default_source,
    )
    if cli_used:
        return cli_buy, cli_sell, cli_source

    def _attempt(b_val: Optional[float], s_val: Optional[float], source: str) -> Optional[Tuple[float, float, str]]:
        b_checked = _validate_threshold("Buy", b_val, buy_values, source)
        s_checked = _validate_threshold("Sell", s_val, sell_values, source)
        if b_checked is None or s_checked is None:
            return None
        return b_checked, s_checked, source

    # Attempt to reuse stored thresholds from evaluation JSON.
    output_path: Path = args.output
    if output_path.exists():
        try:
            with output_path.open("r", encoding="utf-8") as fh:
                payload = json.load(fh)
        except Exception as exc:  # noqa: BLE001
            print(c(f"⚠️  Failed to load thresholds from {output_path}: {exc}", YELLOW))
        else:
            source = f"{output_path.name}"
            thresholds = payload.get("thresholds") or {}
            best = payload.get("best") or {}
            buy_candidate = thresholds.get("buy", best.get("buy_threshold"))
            sell_candidate = thresholds.get("sell", best.get("sell_threshold"))
            attempt = _attempt(buy_candidate, sell_candidate, source)
            if attempt is not None:
                return attempt

    # Fallback to quantile defaults with clear messaging.
    print(
        c(
            "⚠️  Falling back to confidence quantiles for thresholds (buy=82nd percentile, sell=90th percentile).",
            YELLOW,
        )
    )
    return default_buy, default_sell, default_source


def _prepare_prediction_frame(
    buy: Predictions,
    sell: Predictions,
    *,
    progress_fn: Optional[Callable[[float, str], None]] = None,
) -> pd.DataFrame:
    total_steps = 5

    def _progress(step: int, detail: str) -> None:
        if progress_fn is None:
            return
        ratio = min(max(step / total_steps, 0.0), 1.0)
        progress_fn(ratio, detail)

    def _extract_price_series(meta: pd.DataFrame, preferred: List[str], fallback: List[str]) -> Tuple[pd.Series, bool]:
        for column in preferred + fallback:
            if column in meta:
                series = pd.to_numeric(meta[column], errors="coerce")
                if np.isfinite(series.to_numpy(dtype=np.float32)).any():
                    return series, True
        return pd.Series(np.nan, index=meta.index, dtype=np.float32), False

    buy_meta = buy.metadata
    sell_meta = sell.metadata
    length = len(buy_meta)
    if len(sell_meta) != length:
        raise ValueError("Buy/Sell metadata length mismatch; align_buy_sell must run first")
    if length == 0:
        return pd.DataFrame(
            columns=[
                "timestamp",
                "mint",
                "base_row_id",
                "entry_price_source",
                "entry_price",
                "exit_price_source",
                "exit_price",
                "exit_base_row_id",
                "buy_expected_roi",
                "buy_confidence",
                "sell_expected_roi",
                "sell_confidence",
                "sell_tp_confidence",
                "sell_hazard_confidence",
                "sell_combined_confidence",
            ]
        )

    step = 0
    _progress(step, "initialising frame")

    timestamps = pd.to_datetime(buy_meta["timestamp"].to_numpy(copy=False), utc=True, errors="coerce")
    mint_series = buy_meta.get("mint")
    if mint_series is not None:
        mint_values = mint_series.astype(str).to_numpy(dtype=object, copy=False)
    else:
        mint_values = np.full(length, "SOL-USD", dtype=object)

    if "base_row_id" in buy_meta:
        base_row_raw = pd.to_numeric(buy_meta["base_row_id"], errors="coerce").to_numpy(dtype=np.float64, copy=False)
    else:
        base_row_raw = np.full(length, np.nan, dtype=np.float64)
    fallback_ids = np.arange(length, dtype=np.float64)
    base_row_id = np.where(np.isfinite(base_row_raw), base_row_raw, fallback_ids).astype(np.int64, copy=False)

    step += 1
    _progress(step, "standardised metadata columns")

    entry_price_series, has_entry = _extract_price_series(buy_meta, ["entry_price"], ["close", "close_raw"])
    entry_price = entry_price_series.to_numpy(dtype=np.float64, copy=False)
    entry_price_source = np.full(length, "missing", dtype=object)
    if has_entry:
        entry_price_source[np.isfinite(entry_price)] = "entry_price"

    step += 1
    _progress(step, "mapped entry prices")

    exit_price_series, has_exit = _extract_price_series(sell_meta, ["entry_price"], ["close", "close_raw"])
    exit_price = exit_price_series.to_numpy(dtype=np.float64, copy=False)
    exit_price_source = np.full(length, "missing", dtype=object)
    if has_exit:
        exit_price_source[np.isfinite(exit_price)] = "sell_entry_price"

    if "base_row_id" in sell_meta:
        exit_base_raw = pd.to_numeric(sell_meta["base_row_id"], errors="coerce").to_numpy(dtype=np.float64, copy=False)
    else:
        exit_base_raw = np.full(length, np.nan, dtype=np.float64)
    exit_base_row_id = np.where(np.isfinite(exit_base_raw), exit_base_raw, base_row_id)

    step += 1
    _progress(step, "mapped exit prices")

    buy_expected_roi = np.asarray(buy.expected_roi, dtype=np.float32)
    buy_confidence = np.asarray(buy.confidence, dtype=np.float32)
    sell_expected_roi = np.asarray(sell.expected_roi, dtype=np.float32)
    sell_confidence = np.asarray(sell.confidence, dtype=np.float32)
    tp_confidence = None
    exit_confidence = None
    combined_confidence = None
    rl_confidence = None

    # High/low for peak ROI calculations; fallback to close if missing
    high_buy, _ = _extract_price_series(buy_meta, ["high", "high_raw", "high_price"], ["close", "close_raw"])
    low_buy, _ = _extract_price_series(buy_meta, ["low", "low_raw", "low_price"], ["close", "close_raw"])
    high_sell, _ = _extract_price_series(sell_meta, ["high", "high_raw", "high_price"], ["close", "close_raw"])
    low_sell, _ = _extract_price_series(sell_meta, ["low", "low_raw", "low_price"], ["close", "close_raw"])

    # Prefer sell-side highs/lows when available, otherwise fall back to buy-side values
    high_series = pd.Series(
        np.where(np.isfinite(high_sell.to_numpy(dtype=np.float64, copy=False)),
                 high_sell.to_numpy(dtype=np.float64, copy=False),
                 high_buy.to_numpy(dtype=np.float64, copy=False)),
        index=buy_meta.index
    )
    low_series = pd.Series(
        np.where(np.isfinite(low_sell.to_numpy(dtype=np.float64, copy=False)),
                 low_sell.to_numpy(dtype=np.float64, copy=False),
                 low_buy.to_numpy(dtype=np.float64, copy=False)),
        index=buy_meta.index
    )

    # Precomputed peak future ROI if available in metadata (fallback when highs/lows absent)
    peak_future_return = None
    if "max_future_return_pct" in sell_meta:
        peak_future_return = pd.to_numeric(sell_meta["max_future_return_pct"], errors="coerce")
    elif "max_future_return_pct" in buy_meta:
        peak_future_return = pd.to_numeric(buy_meta["max_future_return_pct"], errors="coerce")
    if peak_future_return is None:
        peak_future_return = pd.Series(np.nan, index=buy_meta.index, dtype=np.float32)

    if sell.extras:
        if "tp_prob" in sell.extras:
            tp_confidence = np.asarray(sell.extras["tp_prob"], dtype=np.float32).squeeze()
        if "hazard_prob" in sell.extras:
            exit_confidence = np.asarray(sell.extras["hazard_prob"], dtype=np.float32).squeeze()
        elif "hazard_probs" in sell.extras:
            hz = np.asarray(sell.extras["hazard_probs"], dtype=np.float32)
            if hz.ndim == 2 and hz.shape[1] >= 1:
                exit_confidence = (1.0 - hz[:, 0]).astype(np.float32)
        if "combined_prob" in sell.extras:
            combined_confidence = np.asarray(sell.extras["combined_prob"], dtype=np.float32).squeeze()
        if "rl_prob" in sell.extras:
            rl_confidence = np.asarray(sell.extras["rl_prob"], dtype=np.float32).squeeze()

    def _safe_conf(arr, fallback):
        if arr is None:
            return np.asarray(fallback, dtype=np.float32)
        if arr.shape != fallback.shape:
            return np.asarray(fallback, dtype=np.float32)
        return arr.astype(np.float32)

    tp_confidence = _safe_conf(tp_confidence, sell_confidence)
    exit_confidence = _safe_conf(exit_confidence, sell_confidence)
    combined_confidence = _safe_conf(combined_confidence, sell_confidence)
    rl_confidence = _safe_conf(rl_confidence, np.zeros_like(sell_confidence))

    data = {
        "timestamp": timestamps,
        "mint": pd.Series(mint_values),
        "base_row_id": pd.Series(base_row_id, dtype=np.int64),
        "entry_price_source": pd.Series(entry_price_source, dtype=object),
        "entry_price": pd.Series(entry_price, dtype=np.float64),
        "exit_price_source": pd.Series(exit_price_source, dtype=object),
        "exit_price": pd.Series(exit_price, dtype=np.float64),
        "exit_base_row_id": pd.Series(exit_base_row_id),
        "buy_expected_roi": pd.Series(buy_expected_roi),
        "buy_confidence": pd.Series(buy_confidence),
        "sell_expected_roi": pd.Series(sell_expected_roi),
        "sell_confidence": pd.Series(sell_confidence),
        "sell_tp_confidence": pd.Series(tp_confidence),
        "sell_hazard_confidence": pd.Series(exit_confidence),  # exit-soon prob
        "sell_combined_confidence": pd.Series(combined_confidence),
        "sell_rl_confidence": pd.Series(rl_confidence),
        "high": pd.Series(high_series.to_numpy(dtype=np.float64, copy=False)),
        "low": pd.Series(low_series.to_numpy(dtype=np.float64, copy=False)),
        "peak_future_return_pct": pd.Series(peak_future_return.to_numpy(dtype=np.float64, copy=False)),
    }

    step += 1
    _progress(step, "binding confidence/ROI columns")

    df = pd.DataFrame(data)
    df.sort_values("timestamp", inplace=True)
    df.reset_index(drop=True, inplace=True)
    _progress(total_steps, "sorting & finalising")
    return df


def run_unseen_inference(args: argparse.Namespace, device: torch.device, dtype: torch.dtype) -> None:
    buy_bundle, sell_bundle, candles = build_unseen_inference_bundles(
        limit=args.unseen_limit,
        product=args.unseen_product,
        granularity=args.unseen_granularity,
        experiment2_zero_missing=bool(getattr(args, "experiment2", False)),
        trim_latest=True,
        match_trading=bool(getattr(args, "experiment4", False)),
        date_range=args.unseen_range,
        full_normalize=bool(getattr(args, "full_normalize", False)),
    )

    if getattr(args, "save_features", False):
        saved_paths = _save_feature_artifacts(
            buy_bundle=buy_bundle,
            sell_bundle=sell_bundle,
            candles=candles,
            label="unseen_inference",
            timestamp_str=getattr(args, "_feature_dump_ts", None),
        )
        print("  • Saved feature artifacts:", ", ".join(str(p) for p in saved_paths))

    print("Running buy model inference…")
    buy_preds, _, _ = infer(
        "buy",
        device,
        args.batch_size,
        bundle_override=buy_bundle,
        dtype=dtype,
        experiment2_zero_missing=bool(getattr(args, "experiment2", False)),
    )

    print("Running sell model inference…")
    sell_preds, _, _ = infer(
        "sell",
        device,
        args.batch_size,
        bundle_override=sell_bundle,
        dtype=dtype,
        sell_exit_weight=args.sell_exit_weight,
        sell_rl_weight=args.sell_rl_weight,
        experiment2_zero_missing=bool(getattr(args, "experiment2", False)),
    )

    buy_aligned, sell_aligned = align_buy_sell(buy_preds, sell_preds)
    if buy_aligned.metadata.empty:
        print(c("⚠️  No aligned sequences available for inference.", YELLOW))
        return

    combined = _prepare_prediction_frame(buy_aligned, sell_aligned)

    workers = _grid_worker_count(args)
    best_record, grid = grid_search(
        buy_aligned,
        sell_aligned,
        combined,
        max_workers=workers,
        tp_weights=args.grid_sell_tp,
        hazard_weights=args.grid_sell_hazard,
        rl_weights=args.grid_sell_rl,
    )
    stacked_best, stacked_grid = grid_search(
        buy_aligned,
        sell_aligned,
        combined,
        simulate_fn=_simulate_trades_stacked,
        max_workers=workers,
        tp_weights=args.grid_sell_tp,
        hazard_weights=args.grid_sell_hazard,
        rl_weights=args.grid_sell_rl,
    )
    if best_record:
        buy_threshold = float(best_record["buy_threshold"])
        sell_threshold = float(best_record["sell_threshold"])
        threshold_source = "grid search (inference)"
        buy_threshold, sell_threshold, threshold_source, _ = _apply_cli_threshold_overrides(
            args,
            buy_aligned.confidence.astype(np.float32),
            sell_aligned.confidence.astype(np.float32),
            buy_threshold,
            sell_threshold,
            threshold_source,
        )
    else:
        buy_threshold, sell_threshold, threshold_source = _resolve_thresholds(args, buy_aligned, sell_aligned)

    buy_low_cutoff = _resolve_buy_low_cutoff(None)
    combined["buy_threshold_hit"] = _buy_signal_mask(
        combined["buy_confidence"].to_numpy(dtype=np.float64, copy=False),
        buy_threshold,
        extra_buy_below=buy_low_cutoff,
    )
    combined["sell_threshold_hit"] = combined["sell_confidence"] >= sell_threshold

    buy_hits_total = int(combined["buy_threshold_hit"].sum())
    sell_hits_total = int(combined["sell_threshold_hit"].sum())
    concurrent_hits = int((combined["buy_threshold_hit"] & combined["sell_threshold_hit"]).sum())
    buy_without_sell = int((combined["buy_threshold_hit"] & ~combined["sell_threshold_hit"]).sum())
    sell_only_signals = int((~combined["buy_threshold_hit"] & combined["sell_threshold_hit"]).sum())

    start_ts = combined["timestamp"].iloc[0]
    end_ts = combined["timestamp"].iloc[-1]

    print(header("Unseen Inference Preview"))
    print(
        f"  • Coverage: {start_ts} → {end_ts} "
        f"({len(combined)} candles; history window {buy_bundle.X.shape[1]} bars)"
    )
    buy_clause = f"buy conf≥{buy_threshold:.4f}"
    if buy_low_cutoff is not None:
        buy_clause += f" or conf≤{buy_low_cutoff:.2f}"
    print(
        "  • Thresholds: {buy_clause} | sell conf≥{sell_thr:.4f} (source: {source})".format(
            buy_clause=buy_clause,
            sell_thr=sell_threshold,
            source=threshold_source,
        )
    )
    print(
        "  • Signals this batch: buy hits {} | sell hits {} | buy hits w/ sell<thr {} | buy hits w/ sell≥thr {} | sell-only signals {}".format(
            buy_hits_total,
            sell_hits_total,
            buy_without_sell,
            concurrent_hits,
            sell_only_signals,
        )
    )

    latest = combined.tail(5)
    print(header("Recent Signals (latest first)"))
    for _, row in latest.iloc[::-1].iterrows():
        ts = row["timestamp"]
        if isinstance(ts, pd.Timestamp):
            if ts.tzinfo is None:
                ts = ts.tz_localize("UTC")
            else:
                ts = ts.tz_convert("UTC")
            ts_str = ts.strftime("%Y-%m-%d %H:%M")
        else:
            ts_str = str(ts)
        close_price = row.get("entry_price", float("nan"))
        buy_conf = row["buy_confidence"]
        sell_conf = row["sell_confidence"]
        buy_roi = row["buy_expected_roi"]
        sell_roi = row["sell_expected_roi"]
        buy_hit = bool(row["buy_threshold_hit"])
        sell_hit = bool(row["sell_threshold_hit"])
        low_hit = bool(
            buy_hit and buy_low_cutoff is not None and np.isfinite(buy_conf) and buy_conf <= buy_low_cutoff
        )
        if buy_hit:
            action = "enter (sell<thr)" if not sell_hit else "enter (sell≥thr)"
        elif sell_hit:
            action = "prepare exit"
        else:
            action = "hold"
        buy_flag = f"≤{buy_low_cutoff:.2f}" if low_hit else ("≥thr" if buy_hit else "<thr")
        print(
            "  • {ts} | close {close:.4f} | buy conf {b_conf:.3f} ({b_flag}) | buy ROI {b_roi:.4f} | "
            "sell conf {s_conf:.3f} ({s_flag}) | sell ROI {s_roi:.4f} | action {action}".format(
                ts=ts_str,
                close=close_price,
                b_conf=buy_conf,
                b_flag=buy_flag,
                b_roi=buy_roi,
                s_conf=sell_conf,
                s_flag="≥thr" if sell_hit else "<thr",
                s_roi=sell_roi,
                action=action,
            )
        )

    buy_hits_df = combined[combined["buy_threshold_hit"]].tail(5)
    if not buy_hits_df.empty:
        print(header("Recent Buy Hits"))
        for _, row in buy_hits_df.iloc[::-1].iterrows():
            ts = row["timestamp"]
            if isinstance(ts, pd.Timestamp):
                if ts.tzinfo is None:
                    ts = ts.tz_localize("UTC")
                else:
                    ts = ts.tz_convert("UTC")
                ts_str = ts.strftime("%Y-%m-%d %H:%M")
            else:
                ts_str = str(ts)
            action = "sell<thr" if not row["sell_threshold_hit"] else "sell≥thr"
            sell_conf = row["sell_confidence"]
            low_hit = bool(
                buy_low_cutoff is not None and np.isfinite(row["buy_confidence"]) and row["buy_confidence"] <= buy_low_cutoff
            )
            buy_flag = f"≤{buy_low_cutoff:.2f}" if low_hit else "≥thr"
            print(
                "  • {ts} | close {close:.4f} | buy conf {b_conf:.3f} ({b_flag}) | buy ROI {b_roi:.4f} | "
                "sell conf {s_conf:.3f} | sell ROI {s_roi:.4f} | status {action}".format(
                    ts=ts_str,
                    close=row.get("entry_price", float("nan")),
                    b_conf=row["buy_confidence"],
                    b_flag=buy_flag,
                    b_roi=row["buy_expected_roi"],
                    s_conf=sell_conf,
                    s_roi=row["sell_expected_roi"],
                    action=action,
                )
            )

    print(c("\n⚠️  Inference mode reports model scores only; no realised ROI is computed without future candles.", YELLOW))

    tp_w = best_record.get("tp_weight", float("nan")) if best_record else float("nan")
    hz_w = best_record.get("hazard_weight", float("nan")) if best_record else float("nan")
    rl_w = best_record.get("rl_weight", float("nan")) if best_record else float("nan")
    tp_w = None if not np.isfinite(tp_w) else float(tp_w)
    hz_w = None if not np.isfinite(hz_w) else float(hz_w)
    rl_w = None if not np.isfinite(rl_w) else float(rl_w)

    trade_df, open_trade = _simulate_trades(
        combined,
        buy_threshold,
        sell_threshold,
        tp_weight=tp_w,
        hazard_weight=hz_w,
        rl_weight=rl_w,
    )
    print(header("Inference Window Trade Summary"))
    if trade_df.empty:
        print("  ⚠️  No closed trades within the current inference window.")
    else:
        summary = summarize_trades(
            trade_df,
            buy_aligned=buy_aligned,
            buy_threshold=buy_threshold,
            sell_aligned=sell_aligned,
            sell_threshold=sell_threshold,
        )
        if "threshold_hits" in summary:
            open_hits = 1 if open_trade else 0
            suppressed = max(summary["threshold_hits"] - summary["trades"] - open_hits, 0)
            summary["threshold_open_hits"] = open_hits
            summary["threshold_closed_hits"] = summary["trades"]
            summary["threshold_suppressed_hits"] = suppressed
        print_summary(summary, buy_threshold, sell_threshold)
        if not grid.empty:
            print_top_table(grid, title="Threshold Grid Top Picks")
            print_recall_leader_summary(grid, title="Recall-Focused Threshold Leaders")
        if not stacked_grid.empty:
            print_top_table(stacked_grid, title="Stacked Grid Top Picks")
            print_recall_leader_summary(stacked_grid, title="Stacked Recall-Focused Leaders")

    if open_trade:
        ts_out = format_timestamp(open_trade["buy_timestamp"])
        print(
            "  • Open trade since {ts} | entry {price:.4f} | hold {hold:.1f} min | conf {conf:.3f} | buy ROI {roi:.4f}".format(
                ts=ts_out,
                price=open_trade["entry_price"],
                hold=open_trade["hold_minutes"],
                conf=open_trade["buy_confidence"],
                roi=open_trade["buy_expected_roi"],
            )
        )

    stacked_debug_events = [] if args.stacked_debug_log else None
    stacked_cutoff = _select_experiment_cutoff(
        stacked_buy_best,
        stacked_sell_best,
        objective="total_roi",
        simulate_fn=_simulate_trades_stacked,
    )
    stacked_buy_best = float(stacked_best.get("buy_threshold", buy_threshold)) if stacked_best else buy_threshold
    stacked_sell_best = float(stacked_best.get("sell_threshold", sell_threshold)) if stacked_best else sell_threshold
    stacked_df, stacked_open_trades = _simulate_trades_stacked(
        combined,
        stacked_buy_best,
        stacked_sell_best,
        extra_buy_below=stacked_cutoff,
        debug_events=stacked_debug_events,
    )
    if stacked_df.empty:
        print(header("Stacked Trade Summary (allowing concurrent positions)"))
        if stacked_open_trades:
            print(
                "  ⚠️  No stacked trades have closed yet; {} position(s) remain open.".format(
                    len(stacked_open_trades)
                )
            )
        else:
            print("  ⚠️  No stacked trades within the current inference window.")
    else:
        stacked_summary = summarize_trades(
            stacked_df,
            buy_aligned=buy_aligned,
            buy_threshold=stacked_buy_best,
            sell_aligned=sell_aligned,
            sell_threshold=stacked_sell_best,
        )
        stacked_summary["experiment_cutoff"] = stacked_cutoff
        print_summary(
            stacked_summary,
            stacked_buy_best,
            stacked_sell_best,
            title="Stacked Trade Summary (allowing concurrent positions)",
        )
        if stacked_best:
            print(
                "  • Grid-optimal stacked thresholds: buy {bt:.4f} | sell {st:.4f} (total ROI {roi:.3f}%, trades {trades:.0f})".format(
                    bt=stacked_buy_best,
                    st=stacked_sell_best,
                    roi=stacked_best.get("total_roi", float("nan")),
                    trades=stacked_best.get("trades", float("nan")),
                )
            )
    if stacked_open_trades:
        avg_open_hold = float(
            np.mean([trade["hold_minutes"] for trade in stacked_open_trades if np.isfinite(trade["hold_minutes"])])
        )
        print(
            "  • Open stacked positions: {} | avg hold {:.1f} minutes".format(
                len(stacked_open_trades),
                avg_open_hold if np.isfinite(avg_open_hold) else float("nan"),
            )
        )
        preview = sorted(stacked_open_trades, key=lambda t: t["buy_timestamp"])[:3]
        for trade in preview:
            ts_out = format_timestamp(trade["buy_timestamp"])
            print(
                "    - since {ts} | entry {price:.4f} | hold {hold:.1f} min | conf {conf:.3f}".format(
                    ts=ts_out,
                    price=trade["entry_price"],
                    hold=trade["hold_minutes"],
                    conf=trade["buy_confidence"],
                )
            )
        if len(stacked_open_trades) > len(preview):
            print(f"    … {len(stacked_open_trades) - len(preview)} additional open positions not shown")
        final_ts_str = format_timestamp(combined["timestamp"].iloc[-1])
        print(
            "    (No sell signal >= {thr:.4f} before dataset cutoff {cutoff} UTC, so these remain open.)".format(
                thr=stacked_sell_best,
                cutoff=final_ts_str,
            )
        )

    if stacked_debug_events is not None and args.stacked_debug_log:
        args.stacked_debug_log.parent.mkdir(parents=True, exist_ok=True)
        pd.DataFrame(stacked_debug_events).to_csv(args.stacked_debug_log, index=False)
        print(f"  • Stacked debug log written to {args.stacked_debug_log}")
        preview = sorted(stacked_open_trades, key=lambda t: t["buy_timestamp"])[:3]
        for trade in preview:
            ts_out = format_timestamp(trade["buy_timestamp"])
            print(
                "    - since {ts} | entry {price:.4f} | hold {hold:.1f} min | conf {conf:.3f}".format(
                    ts=ts_out,
                    price=trade["entry_price"],
                    hold=trade["hold_minutes"],
                    conf=trade["buy_confidence"],
                )
            )
        if len(stacked_open_trades) > len(preview):
            print(f"    … {len(stacked_open_trades) - len(preview)} additional open positions not shown")
        final_ts_str = format_timestamp(pred_df["timestamp"].iloc[-1])
        print(
            "    (No sell signal >= {thr:.4f} before dataset cutoff {cutoff} UTC, so these remain open.)".format(
                thr=sell_thresh,
                cutoff=final_ts_str,
            )
        )


def _simulate_trades(
    df: pd.DataFrame,
    buy_threshold: float,
    sell_threshold: float,
    tp_weight: Optional[float] = None,
    hazard_weight: Optional[float] = None,
    rl_weight: Optional[float] = None,
    extra_buy_below: Optional[float] = None,
) -> Tuple[pd.DataFrame, Optional[Dict[str, Any]]]:
    if df.empty:
        return pd.DataFrame(), None

    records: List[Dict[str, Any]] = []
    open_trade: Optional[Dict[str, Any]] = None
    entry: Optional[Dict[str, Any]] = None
    stats = {
        "raw_entries": 0,
        "entry_skipped_price": 0,
        "opened_entries": 0,
        "sell_candidates": 0,
        "exit_skipped_price": 0,
    }

    sorted_df = df.sort_values("timestamp").reset_index(drop=True)

    # Precompute price/time arrays for intra-trade stats (peak gap & equal-profit delay).
    price_primary = pd.to_numeric(sorted_df.get("entry_price"), errors="coerce").to_numpy(dtype=np.float64, copy=False)
    price_fallback = pd.to_numeric(sorted_df.get("exit_price"), errors="coerce").to_numpy(dtype=np.float64, copy=False)
    price_series = np.where(np.isfinite(price_primary), price_primary, price_fallback)
    high_series = pd.to_numeric(sorted_df.get("high"), errors="coerce").to_numpy(dtype=np.float64, copy=False)
    low_series = pd.to_numeric(sorted_df.get("low"), errors="coerce").to_numpy(dtype=np.float64, copy=False)
    peak_future_series = pd.to_numeric(sorted_df.get("peak_future_return_pct"), errors="coerce").to_numpy(dtype=np.float64, copy=False)
    debug_peak = os.environ.get("SELL_DEBUG_PEAK")
    if debug_peak and not hasattr(_simulate_trades, "_peak_debug_once"):
        finite = np.isfinite(peak_future_series)
        if finite.any():
            print(f"[debug] peak_future_return_pct finite={finite.sum()} mean={np.nanmean(peak_future_series):.3f} min={np.nanmin(peak_future_series):.3f} max={np.nanmax(peak_future_series):.3f}")
        else:
            print("[debug] peak_future_return_pct all NaN")
        _simulate_trades._peak_debug_once = True
    low_cutoff = _resolve_buy_low_cutoff(extra_buy_below)
    low_cutoff = _resolve_buy_low_cutoff(extra_buy_below)
    ts_series = pd.to_datetime(sorted_df["timestamp"], utc=True, errors="coerce")
    low_cutoff = _resolve_buy_low_cutoff(extra_buy_below)

    def _gap_and_delay(
        entry_idx: Optional[int],
        exit_idx: Optional[int],
        entry_price_val: float,
        exit_price_val: float,
        exit_ts: pd.Timestamp,
    ) -> Tuple[float, float]:
        """Return (peak_minus_exit_roi_pct, equal_profit_delay_min)."""
        if entry_idx is None or exit_idx is None:
            return float("nan"), float("nan")
        if not np.isfinite(entry_price_val):
            return float("nan"), float("nan")
        start = int(entry_idx)
        stop = int(exit_idx)
        if start < 0 or stop >= len(price_series) or stop < start:
            return float("nan"), float("nan")
        prices_slice = price_series[start : stop + 1]
        ts_slice = ts_series.iloc[start : stop + 1]
        mask = np.isfinite(prices_slice)
        if not mask.any():
            return float("nan"), float("nan")
        prices_slice = prices_slice[mask]
        ts_slice = ts_slice.iloc[np.flatnonzero(mask)]
        if prices_slice.size == 0:
            return float("nan"), float("nan")
        roi_slice = (prices_slice / entry_price_val - 1.0) * 100.0
        peak_idx_rel = int(np.nanargmax(roi_slice))
        peak_roi = float(np.nanmax(roi_slice))
        exit_roi = ((exit_price_val if np.isfinite(exit_price_val) else prices_slice[-1]) / entry_price_val - 1.0) * 100.0
        gap_val = peak_roi - exit_roi if np.isfinite(peak_roi) and np.isfinite(exit_roi) else float("nan")
        if np.isfinite(gap_val) and gap_val < 0:
            gap_val = 0.0
        peak_ts = ts_slice.iloc[peak_idx_rel] if 0 <= peak_idx_rel < len(ts_slice) else None
        delay_val = float("nan")
        if peak_ts is not None and isinstance(exit_ts, pd.Timestamp):
            delay_val = max((exit_ts - peak_ts).total_seconds() / 60.0, 0.0)
        return gap_val, delay_val

    window_len = 400

    def _peak_future_roi(entry_idx: int, entry_price_val: float) -> float:
        if entry_idx is None or not np.isfinite(entry_price_val):
            return float("nan")
        # Prefer precomputed peak future return if available (already percent)
        if entry_idx < len(peak_future_series):
            pre = peak_future_series[entry_idx]
            if np.isfinite(pre):
                return float(pre)

        start = int(entry_idx)
        stop = min(len(high_series), start + window_len + 1)
        window = high_series[start:stop]
        finite = window[np.isfinite(window)]
        if finite.size == 0:
            return float("nan")
        peak_price = float(np.nanmax(finite))
        if not np.isfinite(peak_price) or peak_price <= 0:
            return float("nan")
        return (peak_price / entry_price_val - 1.0) * 100.0

    for idx, row in sorted_df.iterrows():
        ts = row["timestamp"]
        if not isinstance(ts, pd.Timestamp):
            ts = pd.to_datetime(ts, utc=True)
        elif ts.tzinfo is None:
            ts = ts.tz_localize("UTC")
        else:
            ts = ts.tz_convert("UTC")

        entry_price = float(row.get("entry_price", float("nan")))
        entry_price_source = row.get("entry_price_source", "unknown")
        exit_price = float(row.get("exit_price", entry_price))
        exit_price_source = row.get("exit_price_source", "unknown")
        buy_score = float(row["buy_confidence"])
        sell_conf = float(row["sell_confidence"])
        sell_tp_conf = float(row.get("sell_tp_confidence", np.nan))
        sell_hz_conf = float(row.get("sell_hazard_confidence", np.nan))
        sell_comb_conf = float(row.get("sell_combined_confidence", np.nan))
        sell_rl_conf = float(row.get("sell_rl_confidence", np.nan))
        base_row_id = row.get("base_row_id")
        exit_base_row_id = row.get("exit_base_row_id", base_row_id)
        mint = row.get("mint", "SOL-USD")

        buy_signal = _buy_signal_hit(buy_score, buy_threshold, extra_buy_below=low_cutoff)
        low_hit = bool(np.isfinite(buy_score) and low_cutoff is not None and buy_score <= low_cutoff)
        if buy_signal:
            stats["raw_entries"] += 1
        if entry is None and buy_signal:
            if EXPERIMENT3_ENTRY_BLOCK and np.isfinite(sell_conf) and sell_conf >= sell_threshold:
                stats.setdefault("entry_blocked_sell", 0)
                stats["entry_blocked_sell"] += 1
                continue
            if not np.isfinite(entry_price):
                stats["entry_skipped_price"] += 1
                continue
            if entry_price_source != "entry_price":
                stats["entry_skipped_price"] += 1
                continue
            entry = {
                "timestamp": ts,
                "price": entry_price,
                "buy_conf": buy_score,
                "buy_roi": float(row["buy_expected_roi"]),
                "base_row_id": base_row_id,
                "mint": mint,
                "idx": idx,
                "entry_price_source": entry_price_source,
                "buy_experiment_hit": low_hit,
            }
            stats["opened_entries"] += 1
            continue

        # Recompute combined sell confidence if weights provided (exit vs RL)
        if tp_weight is not None or rl_weight is not None:
            ew = 1.0 if tp_weight is None else float(tp_weight)
            rw = 0.0 if rl_weight is None else float(rl_weight)
            denom = max(ew + rw, 1e-6)
            ew /= denom
            rw /= denom
            rl_conf = float(row.get("sell_rl_confidence", np.nan))

            parts: List[Tuple[float, float]] = []
            if np.isfinite(sell_hz_conf):
                parts.append((sell_hz_conf, ew))
            if np.isfinite(rl_conf):
                parts.append((rl_conf, rw))

            if parts:
                w_sum = sum(w for _, w in parts)
                if w_sum <= 0:
                    sell_comb_conf = sell_conf
                else:
                    sell_comb_conf = sum(v * w for v, w in parts) / w_sum
            else:
                sell_comb_conf = sell_conf
        else:
            # fall back to stored combined if present
            if not np.isfinite(sell_comb_conf):
                sell_comb_conf = sell_conf

        sell_allowed = entry is not None
        if sell_allowed and sell_comb_conf >= sell_threshold:
            stats["sell_candidates"] += 1
        elif not sell_allowed and sell_comb_conf >= sell_threshold:
            stats.setdefault("sell_blocked_no_position", 0)
            stats["sell_blocked_no_position"] += 1
        if sell_allowed and sell_comb_conf >= sell_threshold:
            if not np.isfinite(exit_price):
                stats["exit_skipped_price"] += 1
                continue
            if exit_price_source != "sell_entry_price":
                stats["exit_skipped_price"] += 1
                continue
            peak_roi = _peak_future_roi(entry.get("idx"), entry["price"])
            gap_pct, delay_min = _gap_and_delay(entry.get("idx"), idx, entry["price"], exit_price, ts)
            hold_minutes = max((ts - entry["timestamp"]).total_seconds() / 60.0, 0.0)
            raw_return = ((exit_price - entry["price"]) / entry["price"]) * 100.0 if entry["price"] else 0.0
            net_return = raw_return - 2 * FEE_BPS_PER_SIDE
            records.append(
                {
                    "buy_timestamp": entry["timestamp"],
                    "sell_timestamp": ts,
                    "entry_price": entry["price"],
                    "exit_price": exit_price,
                    "buy_confidence": entry["buy_conf"],
                    "sell_confidence": sell_conf,
                    "sell_tp_confidence": sell_tp_conf,
                    "sell_hazard_confidence": sell_hz_conf,
                    "sell_combined_confidence": sell_comb_conf,
                    "buy_expected_roi": entry["buy_roi"],
                    "sell_expected_roi": float(row["sell_expected_roi"]),
                    "net_return": net_return,
                    "peak_possible_roi": peak_roi,
                    "peak_minus_exit_roi_pct": gap_pct,
                    "sell_peak_minus_exit_roi_pct": gap_pct,
                    "equal_profit_delay_min": delay_min,
                    "sell_equal_profit_delay_min": delay_min,
                    "equal_profit_delay_minutes": delay_min,
                    "sell_stability_exit_minutes": hold_minutes,
                    "sell_fallback_exit_minutes": hold_minutes,
                    "exit_signal_fired": True,
                    "should_exit_label": True,
                    "entry_base_row_id": entry.get("base_row_id"),
                    "exit_base_row_id": exit_base_row_id,
                    "mint": mint,
                    "entry_index": entry.get("idx"),
                    "exit_index": idx,
                    "entry_price_source": entry.get("entry_price_source"),
                    "exit_price_source": exit_price_source,
                    "buy_experiment_hit": bool(entry.get("buy_experiment_hit", False)),
                }
            )
            entry = None

    if entry is not None:
        last_ts = sorted_df["timestamp"].iloc[-1]
        if not isinstance(last_ts, pd.Timestamp):
            last_ts = pd.to_datetime(last_ts, utc=True)
        elif last_ts.tzinfo is None:
            last_ts = last_ts.tz_localize("UTC")
        else:
            last_ts = last_ts.tz_convert("UTC")
        hold_minutes = max((last_ts - entry["timestamp"]).total_seconds() / 60.0, 0.0)
        open_trade = {
            "buy_timestamp": entry["timestamp"],
            "entry_price": entry["price"],
            "buy_confidence": entry["buy_conf"],
            "buy_expected_roi": entry["buy_roi"],
             "entry_base_row_id": entry.get("base_row_id"),
             "mint": entry.get("mint", "SOL-USD"),
            "hold_minutes": hold_minutes,
            "buy_experiment_hit": bool(entry.get("buy_experiment_hit", False)),
        }

    stats["completed_trades"] = len(records)
    trade_columns = [
        "buy_timestamp",
        "sell_timestamp",
        "entry_price",
        "exit_price",
        "buy_confidence",
        "sell_confidence",
        "sell_tp_confidence",
        "sell_hazard_confidence",
        "sell_combined_confidence",
        "buy_expected_roi",
        "sell_expected_roi",
        "net_return",
        "peak_possible_roi",
        "peak_minus_exit_roi_pct",
        "sell_peak_minus_exit_roi_pct",
        "equal_profit_delay_min",
        "sell_equal_profit_delay_min",
        "equal_profit_delay_minutes",
        "sell_stability_exit_minutes",
        "sell_fallback_exit_minutes",
        "exit_signal_fired",
        "should_exit_label",
        "entry_base_row_id",
        "exit_base_row_id",
        "mint",
        "entry_index",
        "exit_index",
        "entry_price_source",
        "exit_price_source",
        "buy_experiment_hit",
    ]
    trade_df = pd.DataFrame.from_records(records, columns=trade_columns)
    if trade_df.empty:
        trade_df = pd.DataFrame(columns=trade_columns)
    trade_df.attrs["debug_stats"] = stats
    return trade_df, open_trade


def _simulate_take_profit_trades(
    df: pd.DataFrame,
    buy_threshold: float,
    take_profit_pct: float,
    *,
    extra_buy_below: Optional[float] = None,
    stop_loss_pct: Optional[float] = None,
) -> Tuple[pd.DataFrame, Optional[Dict[str, Any]]]:
    """Simulate trades with no SELL model by exiting at a fixed take-profit percent.

    The take-profit fires the first time the candle high (fallback: exit/close price)
    reaches `entry_price * (1 + take_profit_pct/100)`. Any remaining open position is
    force-closed on the final candle so ROI is fully realised for reporting.
    """

    if df.empty:
        return pd.DataFrame(), None

    tp_pct = float(take_profit_pct)
    if not np.isfinite(tp_pct) or tp_pct <= 0.0:
        return pd.DataFrame(), None

    tp_mult = 1.0 + tp_pct / 100.0
    sl_mult = None
    if stop_loss_pct is not None and np.isfinite(stop_loss_pct) and stop_loss_pct > 0.0:
        sl_mult = 1.0 - float(stop_loss_pct) / 100.0
    records: List[Dict[str, Any]] = []
    stats = {
        "raw_entries": 0,
        "entry_skipped_price": 0,
        "opened_entries": 0,
        "take_profit_hits": 0,
        "stop_loss_hits": 0,
        "forced_closes": 0,
    }
    open_trade: Optional[Dict[str, Any]] = None

    sorted_df = df.sort_values("timestamp").reset_index(drop=True).copy()
    timestamps = pd.to_datetime(sorted_df["timestamp"], utc=True, errors="coerce")
    raw_entry_prices = sorted_df.get("entry_price")
    if raw_entry_prices is None:
        raw_entry_prices = pd.Series(np.nan, index=sorted_df.index)
    entry_prices = pd.to_numeric(raw_entry_prices, errors="coerce").to_numpy(dtype=np.float64, copy=False)

    entry_sources = sorted_df.get("entry_price_source")
    if entry_sources is None:
        entry_sources = pd.Series("missing", index=sorted_df.index)
    else:
        entry_sources = entry_sources.fillna("missing")

    raw_exit_prices = sorted_df.get("exit_price")
    if raw_exit_prices is None:
        raw_exit_prices = pd.Series(np.nan, index=sorted_df.index)
    exit_prices = pd.to_numeric(raw_exit_prices, errors="coerce").to_numpy(dtype=np.float64, copy=False)

    exit_sources = sorted_df.get("exit_price_source")
    if exit_sources is None:
        exit_sources = pd.Series("missing", index=sorted_df.index)
    else:
        exit_sources = exit_sources.fillna("missing")

    raw_high = sorted_df.get("high")
    if raw_high is None:
        raw_high = pd.Series(np.nan, index=sorted_df.index)
    high_series = pd.to_numeric(raw_high, errors="coerce").to_numpy(dtype=np.float64, copy=False)

    peak_future = pd.to_numeric(sorted_df.get("peak_future_return_pct", pd.Series(np.nan, index=sorted_df.index)), errors="coerce").to_numpy(dtype=np.float64, copy=False)
    base_row_ids = sorted_df.get("base_row_id")
    exit_base_row_ids = sorted_df.get("exit_base_row_id")

    mint_series = sorted_df.get("mint")
    if mint_series is None:
        mint_series = pd.Series("SOL-USD", index=sorted_df.index)
    else:
        mint_series = mint_series.fillna("SOL-USD")

    raw_buy_roi = sorted_df.get("buy_expected_roi")
    if raw_buy_roi is None:
        raw_buy_roi = pd.Series(np.nan, index=sorted_df.index)
    buy_roi_series = pd.to_numeric(raw_buy_roi, errors="coerce").to_numpy(dtype=np.float64, copy=False)

    raw_sell_exp_roi_series = sorted_df.get("sell_expected_roi")
    if raw_sell_exp_roi_series is None:
        raw_sell_exp_roi_series = pd.Series(np.nan, index=sorted_df.index)
    sell_exp_roi_series = pd.to_numeric(raw_sell_exp_roi_series, errors="coerce")

    def _make_record(
        entry: Dict[str, Any],
        exit_ts: pd.Timestamp,
        exit_price_val: float,
        hold_minutes: float,
        *,
        exit_price_source_val: str,
        exit_index: int,
        exit_base_row_id_val: Any,
        signal_fired: bool,
        forced_reason: Optional[str] = None,
    ) -> None:
        peak_roi = float("nan")
        if entry.get("idx") is not None and 0 <= entry["idx"] < len(peak_future):
            peak_val = peak_future[entry["idx"]]
            if np.isfinite(peak_val):
                peak_roi = float(peak_val)

        raw_return = ((exit_price_val - entry["price"]) / entry["price"]) * 100.0 if entry["price"] else 0.0
        net_return = raw_return - 2 * FEE_BPS_PER_SIDE
        record = {
            "buy_timestamp": entry["timestamp"],
            "sell_timestamp": exit_ts,
            "entry_price": entry["price"],
            "exit_price": exit_price_val,
            "buy_confidence": entry["buy_conf"],
            "sell_confidence": float("nan"),
            "sell_tp_confidence": float("nan"),
            "sell_hazard_confidence": float("nan"),
            "sell_combined_confidence": float("nan"),
            "buy_expected_roi": entry["buy_roi"],
            "sell_expected_roi": float(sell_exp_roi_series.iloc[exit_index]) if 0 <= exit_index < len(sell_exp_roi_series) else float("nan"),
            "net_return": net_return,
            "peak_possible_roi": peak_roi,
            "peak_minus_exit_roi_pct": peak_roi - raw_return if np.isfinite(peak_roi) and np.isfinite(raw_return) else float("nan"),
            "sell_peak_minus_exit_roi_pct": peak_roi - raw_return if np.isfinite(peak_roi) and np.isfinite(raw_return) else float("nan"),
            "equal_profit_delay_min": float("nan"),
            "sell_equal_profit_delay_min": float("nan"),
            "equal_profit_delay_minutes": float("nan"),
            "sell_stability_exit_minutes": hold_minutes,
            "sell_fallback_exit_minutes": hold_minutes,
            "exit_signal_fired": signal_fired,
            "should_exit_label": True,
            "entry_base_row_id": entry.get("base_row_id"),
            "exit_base_row_id": exit_base_row_id_val,
            "mint": entry.get("mint", "SOL-USD"),
            "entry_index": entry.get("idx"),
            "exit_index": exit_index,
            "entry_price_source": entry.get("entry_price_source"),
            "exit_price_source": exit_price_source_val,
            "buy_experiment_hit": bool(entry.get("buy_experiment_hit", False)),
            "take_profit_pct": tp_pct,
            "take_loss_pct": float(stop_loss_pct) if stop_loss_pct is not None else float("nan"),
        }
        if forced_reason:
            record["forced_exit"] = True
            record["forced_exit_reason"] = forced_reason
        records.append(record)

    for idx, row in sorted_df.iterrows():
        closed_this_bar = False
        ts = timestamps.iloc[idx]
        if not isinstance(ts, pd.Timestamp) or ts.tzinfo is None:
            ts = pd.to_datetime(ts, utc=True, errors="coerce")

        buy_score = float(row.get("buy_confidence", float("nan")))
        buy_signal = _buy_signal_hit(buy_score, buy_threshold, extra_buy_below=extra_buy_below)
        low_hit = bool(np.isfinite(buy_score) and extra_buy_below is not None and buy_score <= extra_buy_below)
        entry_price_val = entry_prices[idx] if idx < len(entry_prices) else float("nan")
        entry_price_source = entry_sources.iloc[idx] if isinstance(entry_sources, pd.Series) else "missing"
        exit_price_val = exit_prices[idx] if idx < len(exit_prices) else float("nan")
        exit_price_source = exit_sources.iloc[idx] if isinstance(exit_sources, pd.Series) else "missing"
        high_val = high_series[idx] if idx < len(high_series) else float("nan")
        exit_base_row_id_val = exit_base_row_ids.iloc[idx] if isinstance(exit_base_row_ids, pd.Series) else None
        base_row_id_val = base_row_ids.iloc[idx] if isinstance(base_row_ids, pd.Series) else None
        mint_val = mint_series.iloc[idx] if isinstance(mint_series, pd.Series) else "SOL-USD"
        buy_roi_val = buy_roi_series[idx] if idx < len(buy_roi_series) else float("nan")

        if open_trade is not None:
            target_price = open_trade["price"] * tp_mult
            stop_price = open_trade["price"] * sl_mult if sl_mult is not None else None

            price_high = high_val if np.isfinite(high_val) else exit_price_val
            price_low = float(row.get("low", float("nan")))
            if not np.isfinite(price_low):
                price_low = exit_price_val

            tp_hit = np.isfinite(price_high) and price_high >= target_price
            sl_hit = stop_price is not None and np.isfinite(price_low) and price_low <= stop_price

            # If both TP and SL would trigger on same bar, choose stop-loss (conservative ordering).
            exit_price_used = None
            exit_source = None
            hit_type = None
            if sl_hit:
                exit_price_used = stop_price
                exit_source = "stop_loss_low"
                hit_type = "stop"
            elif tp_hit:
                exit_price_used = target_price
                exit_source = "take_profit_high"
                hit_type = "tp"

            if exit_price_used is not None:
                if hit_type == "tp":
                    stats["take_profit_hits"] += 1
                else:
                    stats["stop_loss_hits"] += 1
                hold_minutes = max((ts - open_trade["timestamp"]).total_seconds() / 60.0, 0.0)
                _make_record(
                    open_trade,
                    exit_ts=ts,
                    exit_price_val=exit_price_used,
                    hold_minutes=hold_minutes,
                    exit_price_source_val=exit_source,
                    exit_index=idx,
                    exit_base_row_id_val=exit_base_row_id_val,
                    signal_fired=True,
                    forced_reason=None,
                )
                open_trade = None
                closed_this_bar = True
                # skip opening a new trade on the same candle

        if closed_this_bar:
            continue

        if open_trade is not None:
            continue

        if buy_signal:
            stats["raw_entries"] += 1
        if buy_signal:
            if not np.isfinite(entry_price_val):
                stats["entry_skipped_price"] += 1
                continue
            if entry_price_source != "entry_price":
                stats["entry_skipped_price"] += 1
                continue
            open_trade = {
                "timestamp": ts,
                "price": entry_price_val,
                "buy_conf": buy_score,
                "buy_roi": buy_roi_val,
                "base_row_id": base_row_id_val,
                "mint": mint_val,
                "idx": idx,
                "entry_price_source": entry_price_source,
                "buy_experiment_hit": low_hit,
            }
            stats["opened_entries"] += 1
            continue

    if open_trade is not None:
        last_ts = timestamps.iloc[-1]
        exit_val = exit_prices[-1] if len(exit_prices) else float("nan")
        if not np.isfinite(exit_val) and len(high_series):
            exit_val = high_series[-1]
        if not np.isfinite(exit_val):
            exit_val = float(open_trade.get("price", np.nan))
        hold_minutes = max((last_ts - open_trade["timestamp"]).total_seconds() / 60.0, 0.0)
        stats["forced_closes"] += 1
        _make_record(
            open_trade,
            exit_ts=last_ts,
            exit_price_val=exit_val,
            hold_minutes=hold_minutes,
            exit_price_source_val="forced_close",  # distinct from sell model
            exit_index=int(len(sorted_df) - 1),
            exit_base_row_id_val=(exit_base_row_ids.iloc[-1] if isinstance(exit_base_row_ids, pd.Series) else None),
            signal_fired=False,
            forced_reason="window_end_take_profit",
        )
        open_trade = None

    trade_columns = [
        "buy_timestamp",
        "sell_timestamp",
        "entry_price",
        "exit_price",
        "buy_confidence",
        "sell_confidence",
        "sell_tp_confidence",
        "sell_hazard_confidence",
        "sell_combined_confidence",
        "buy_expected_roi",
        "sell_expected_roi",
        "net_return",
        "peak_possible_roi",
        "peak_minus_exit_roi_pct",
        "sell_peak_minus_exit_roi_pct",
        "equal_profit_delay_min",
        "sell_equal_profit_delay_min",
        "equal_profit_delay_minutes",
        "sell_stability_exit_minutes",
        "sell_fallback_exit_minutes",
        "exit_signal_fired",
        "should_exit_label",
        "entry_base_row_id",
        "exit_base_row_id",
        "mint",
        "entry_index",
        "exit_index",
        "entry_price_source",
        "exit_price_source",
        "buy_experiment_hit",
        "take_profit_pct",
        "take_loss_pct",
    ]
    trade_df = pd.DataFrame.from_records(records, columns=trade_columns)
    if trade_df.empty:
        trade_df = pd.DataFrame(columns=trade_columns)
    trade_df.attrs["debug_stats"] = stats
    return trade_df, open_trade


def _simulate_trades_stacked(
    df: pd.DataFrame,
    buy_threshold: float,
    sell_threshold: float,
    tp_weight: Optional[float] = None,
    hazard_weight: Optional[float] = None,
    rl_weight: Optional[float] = None,
    extra_buy_below: Optional[float] = None,
    *,
    debug_events: Optional[List[Dict[str, Any]]] = None,
) -> Tuple[pd.DataFrame, List[Dict[str, Any]]]:
    """
    Variant of the simulator that allows opening additional positions even if existing
    ones are still active. Exits consume the oldest open position (FIFO).
    """
    if df.empty:
        return pd.DataFrame(), []

    records: List[Dict[str, Any]] = []
    open_entries: deque[Dict[str, Any]] = deque()
    stats = {
        "raw_entries": 0,
        "entry_skipped_price": 0,
        "opened_entries": 0,
        "sell_candidates": 0,
        "exit_skipped_price": 0,
    }

    sorted_df = df.sort_values("timestamp").reset_index(drop=True).copy()
    sorted_df["timestamp"] = pd.to_datetime(sorted_df["timestamp"], utc=True, errors="coerce")
    timestamps = sorted_df["timestamp"]

    price_primary = pd.to_numeric(sorted_df.get("entry_price"), errors="coerce").to_numpy(dtype=np.float64, copy=False)
    price_fallback = pd.to_numeric(sorted_df.get("exit_price"), errors="coerce").to_numpy(dtype=np.float64, copy=False)
    price_series = np.where(np.isfinite(price_primary), price_primary, price_fallback)
    low_cutoff = _resolve_buy_low_cutoff(extra_buy_below)

    def _gap_and_delay(
        entry_idx: Optional[int],
        exit_idx: Optional[int],
        entry_price_val: float,
        exit_price_val: float,
        exit_ts: pd.Timestamp,
    ) -> Tuple[float, float]:
        if entry_idx is None or exit_idx is None:
            return float("nan"), float("nan")
        if not np.isfinite(entry_price_val):
            return float("nan"), float("nan")
        start = int(entry_idx)
        stop = int(exit_idx)
        if start < 0 or stop >= len(price_series) or stop < start:
            return float("nan"), float("nan")
        prices_slice = price_series[start : stop + 1]
        ts_slice = timestamps.iloc[start : stop + 1]
        mask = np.isfinite(prices_slice)
        if not mask.any():
            return float("nan"), float("nan")
        prices_slice = prices_slice[mask]
        ts_slice = ts_slice.iloc[np.flatnonzero(mask)]
        if prices_slice.size == 0:
            return float("nan"), float("nan")
        roi_slice = (prices_slice / entry_price_val - 1.0) * 100.0
        peak_idx_rel = int(np.nanargmax(roi_slice))
        peak_roi = float(np.nanmax(roi_slice))
        exit_roi = ((exit_price_val if np.isfinite(exit_price_val) else prices_slice[-1]) / entry_price_val - 1.0) * 100.0
        gap_val = peak_roi - exit_roi if np.isfinite(peak_roi) and np.isfinite(exit_roi) else float("nan")
        if np.isfinite(gap_val) and gap_val < 0:
            gap_val = 0.0
        peak_ts = ts_slice.iloc[peak_idx_rel] if 0 <= peak_idx_rel < len(ts_slice) else None
        delay_val = float("nan")
        if peak_ts is not None and isinstance(exit_ts, pd.Timestamp):
            delay_val = max((exit_ts - peak_ts).total_seconds() / 60.0, 0.0)
        return gap_val, delay_val

    diffs = timestamps.diff().dropna()
    granularity_minutes = float("nan")
    if not diffs.empty:
        diff_minutes = diffs.dt.total_seconds() / 60.0
        granularity_minutes = float(np.nanmedian(diff_minutes))
    if not np.isfinite(granularity_minutes) or granularity_minutes <= 0.0:
        granularity_minutes = 15.0
    max_hold_minutes: Optional[float] = None
    if STACKED_MAX_HOLD_CANDLES and STACKED_MAX_HOLD_CANDLES > 0:
        max_hold_minutes = float(STACKED_MAX_HOLD_CANDLES * granularity_minutes)

    def finalize_exit(
        entry: Dict[str, Any],
        exit_ts: pd.Timestamp,
        exit_price: float,
        sell_conf_val: float,
        sell_tp_conf_val: float = float("nan"),
        sell_hz_conf_val: float = float("nan"),
        sell_comb_conf_val: float = float("nan"),
        sell_expected_roi_val: float = float("nan"),
        exit_price_source_val: str = "sell_entry_price",
        exit_base_row_id_val: Any = None,
        exit_index: int = -1,
        signal_fired: bool = False,
        forced_reason: Optional[str] = None,
    ) -> None:
        if not np.isfinite(exit_price):
            return
        if exit_price_source_val != "sell_entry_price":
            return
        hold_minutes = max((exit_ts - entry["timestamp"]).total_seconds() / 60.0, 0.0)
        if forced_reason == "max_hold" and max_hold_minutes is not None:
            hold_minutes = min(hold_minutes, max_hold_minutes)
        effective_exit_price = exit_price if np.isfinite(exit_price) else entry["price"]
        raw_return = (
            ((effective_exit_price - entry["price"]) / entry["price"]) * 100.0 if entry["price"] else 0.0
        )
        net_return = raw_return - 2 * FEE_BPS_PER_SIDE
        gap_pct, delay_min = _gap_and_delay(entry.get("idx"), exit_index, entry["price"], effective_exit_price, exit_ts)
        record = {
            "buy_timestamp": entry["timestamp"],
            "sell_timestamp": exit_ts,
            "entry_price": entry["price"],
            "exit_price": effective_exit_price,
            "buy_confidence": entry["buy_conf"],
            "sell_confidence": sell_conf_val,
            "sell_tp_confidence": sell_tp_conf_val,
            "sell_hazard_confidence": sell_hz_conf_val,
            "sell_combined_confidence": sell_comb_conf_val,
            "buy_expected_roi": entry["buy_roi"],
            "sell_expected_roi": sell_expected_roi_val,
            "net_return": net_return,
            "peak_minus_exit_roi_pct": gap_pct,
            "sell_peak_minus_exit_roi_pct": gap_pct,
            "equal_profit_delay_min": delay_min,
            "sell_equal_profit_delay_min": delay_min,
            "equal_profit_delay_minutes": delay_min,
            "sell_stability_exit_minutes": hold_minutes,
            "sell_fallback_exit_minutes": hold_minutes,
            "exit_signal_fired": signal_fired,
            "should_exit_label": True,
            "entry_base_row_id": entry.get("base_row_id"),
            "exit_base_row_id": exit_base_row_id_val,
            "mint": entry.get("mint", "SOL-USD"),
            "entry_index": entry.get("idx"),
            "exit_index": exit_index,
            "entry_price_source": entry.get("entry_price_source"),
            "exit_price_source": exit_price_source_val,
            "buy_experiment_hit": bool(entry.get("buy_experiment_hit", False)),
        }
        if forced_reason:
            record["forced_exit"] = True
            record["forced_exit_reason"] = forced_reason
        records.append(record)
        if debug_events is not None:
            event_name = "sell_close" if signal_fired else "forced_close"
            if forced_reason:
                event_name = f"{event_name}_{forced_reason}"
            debug_events.append(
                {
                    "event": event_name,
                    "entry_id": entry.get("entry_id"),
                    "timestamp": exit_ts.isoformat(),
                    "price": effective_exit_price,
                    "confidence": sell_conf_val,
                    "hold_minutes": hold_minutes,
                    "net_return": net_return,
                    "queue_size_after": len(open_entries),
                    "reason": forced_reason,
                }
            )

    entry_counter = 0
    for idx, row in sorted_df.iterrows():
        ts = row["timestamp"]
        if not isinstance(ts, pd.Timestamp) or ts.tzinfo is None:
            ts = pd.to_datetime(ts, utc=True, errors="coerce")
        if not isinstance(ts, pd.Timestamp):
            continue

        entry_price = float(row.get("entry_price", float("nan")))
        exit_price = float(row.get("exit_price", float("nan")))
        entry_price_source = row.get("entry_price_source", "unknown")
        exit_price_source = row.get("exit_price_source", "unknown")
        buy_score = float(row["buy_confidence"])
        sell_conf = float(row["sell_confidence"])
        base_row_id = row.get("base_row_id")
        exit_base_row_id = row.get("exit_base_row_id", base_row_id)
        mint = row.get("mint", "SOL-USD")
        low_hit = bool(np.isfinite(buy_score) and low_cutoff is not None and buy_score <= low_cutoff)

        if max_hold_minutes is not None and open_entries:
            while open_entries:
                oldest = open_entries[0]
                delta_minutes = (ts - oldest["timestamp"]).total_seconds() / 60.0
                if not np.isfinite(delta_minutes) or delta_minutes < max_hold_minutes:
                    break
                if not np.isfinite(exit_price) or exit_price_source != "sell_entry_price":
                    break
                oldest = open_entries.popleft()
                finalize_exit(
                    oldest,
                    exit_ts=ts,
                    exit_price=exit_price,
                    sell_conf_val=float("nan"),
                    sell_tp_conf_val=float("nan"),
                    sell_hz_conf_val=float("nan"),
                    sell_comb_conf_val=float("nan"),
                    sell_expected_roi_val=float("nan"),
                    exit_price_source_val=exit_price_source,
                    exit_base_row_id_val=exit_base_row_id,
                    exit_index=idx,
                    signal_fired=False,
                    forced_reason="max_hold",
                )

        buy_signal = _buy_signal_hit(buy_score, buy_threshold, extra_buy_below=low_cutoff)
        if buy_signal:
            stats["raw_entries"] += 1
        if buy_signal:
            if not np.isfinite(entry_price):
                stats["entry_skipped_price"] += 1
                continue
            if entry_price_source != "entry_price":
                stats["entry_skipped_price"] += 1
                continue
            entry_counter += 1
            open_entries.append(
                {
                    "timestamp": ts,
                    "price": entry_price,
                    "buy_conf": buy_score,
                    "buy_roi": float(row["buy_expected_roi"]),
                    "base_row_id": base_row_id,
                    "mint": mint,
                    "idx": idx,
                    "entry_id": entry_counter,
                    "entry_price_source": entry_price_source,
                    "buy_experiment_hit": low_hit,
                }
            )
            stats["opened_entries"] += 1
            if debug_events is not None:
                debug_events.append(
                    {
                        "event": "buy_open",
                        "entry_id": entry_counter,
                        "timestamp": ts.isoformat(),
                        "price": entry_price,
                        "confidence": buy_score,
                        "queue_size_after": len(open_entries),
                    }
                )
            continue

        sell_tp_conf = float(row.get("sell_tp_confidence", np.nan))
        sell_hz_conf = float(row.get("sell_hazard_confidence", np.nan))
        sell_comb_conf = float(row.get("sell_combined_confidence", np.nan))

        sell_conf_used = sell_conf
        sell_comb_val = sell_comb_conf
        if tp_weight is not None or hazard_weight is not None or rl_weight is not None:
            tw = 0.0 if tp_weight is None else float(tp_weight)
            hw = 0.0 if hazard_weight is None else float(hazard_weight)
            rw = 0.0 if rl_weight is None else float(rl_weight)
            denom = max(tw + hw + rw, 1e-6)
            tw /= denom
            hw /= denom
            rw /= denom

            parts: List[Tuple[float, float]] = []
            if np.isfinite(sell_tp_conf):
                parts.append((sell_tp_conf, tw))
            if np.isfinite(sell_hz_conf):
                parts.append((sell_hz_conf, hw))
            if rw > 0:
                if np.isfinite(sell_rl_conf):
                    parts.append((sell_rl_conf, rw))
                elif np.isfinite(sell_comb_conf):
                    parts.append((sell_comb_conf, rw))

            if parts:
                w_sum = sum(w for _, w in parts)
                if w_sum > 0:
                    sell_conf_used = sum(v * w for v, w in parts) / w_sum
                    sell_comb_val = sell_conf_used

        if not np.isfinite(sell_comb_val):
            sell_comb_val = sell_conf_used

        if sell_conf_used >= sell_threshold:
            stats["sell_candidates"] += 1
        if sell_conf_used >= sell_threshold and open_entries:
            entry = open_entries.popleft()
            if not np.isfinite(exit_price):
                stats["exit_skipped_price"] += 1
                open_entries.appendleft(entry)
                continue
            if exit_price_source != "sell_entry_price":
                stats["exit_skipped_price"] += 1
                open_entries.appendleft(entry)
                continue
            finalize_exit(
                entry,
                exit_ts=ts,
                exit_price=exit_price,
                sell_conf_val=sell_conf_used,
                sell_tp_conf_val=sell_tp_conf,
                sell_hz_conf_val=sell_hz_conf,
                sell_comb_conf_val=sell_comb_val,
                sell_expected_roi_val=float(row["sell_expected_roi"]),
                exit_price_source_val=exit_price_source,
                exit_base_row_id_val=exit_base_row_id,
                exit_index=idx,
                signal_fired=True,
            )
        elif sell_conf_used >= sell_threshold and not open_entries and debug_events is not None:
            debug_events.append(
                {
                    "event": "sell_without_open",
                    "timestamp": ts.isoformat(),
                    "price": exit_price,
                    "confidence": sell_conf_used,
                }
            )

    open_trades: List[Dict[str, Any]] = []
    if open_entries:
        # Force-close any remaining open entries on the final candle so RL/eval
        # always sees a realised trade (prevents zero-trade edge cases).
        last_row = sorted_df.iloc[-1]
        last_ts = last_row["timestamp"]
        last_exit_price = float(last_row.get("exit_price", float("nan")))
        if not np.isfinite(last_exit_price):
            # Fallback to last close then entry if exit price missing
            last_exit_price = float(last_row.get("close", float("nan")))
        if not np.isfinite(last_exit_price):
            last_exit_price = float(last_row.get("entry_price", float("nan")))
        if not np.isfinite(last_exit_price) and len(sorted_df) > 1:
            # final fallback: use previous candle close/entry if still NaN
            prev_row = sorted_df.iloc[-2]
            last_exit_price = float(prev_row.get("close", prev_row.get("entry_price", float("nan"))))

        # Force a valid exit source so finalize_exit accepts it
        last_exit_source = "sell_entry_price"
        sell_conf_val = float(last_row.get("sell_confidence", 0.0))
        sell_tp_conf_val = float(last_row.get("sell_tp_confidence", np.nan))
        sell_hz_conf_val = float(last_row.get("sell_hazard_confidence", np.nan))
        sell_comb_conf_val = float(last_row.get("sell_combined_confidence", sell_conf_val))
        sell_expected_roi_val = float(last_row.get("sell_expected_roi", np.nan))
        base_row_id_val = last_row.get("exit_base_row_id", last_row.get("base_row_id", np.nan))

        for entry in list(open_entries):
            exit_price = last_exit_price
            if not np.isfinite(exit_price):
                exit_price = float(entry.get("price", np.nan))
            finalize_exit(
                entry,
                exit_ts=last_ts,
                exit_price=exit_price,
                sell_conf_val=sell_conf_val,
                sell_tp_conf_val=sell_tp_conf_val,
                sell_hz_conf_val=sell_hz_conf_val,
                sell_comb_conf_val=sell_comb_conf_val,
                sell_expected_roi_val=sell_expected_roi_val,
                exit_price_source_val=last_exit_source,
                exit_base_row_id_val=base_row_id_val,
                exit_index=int(sorted_df.index[-1]),
                signal_fired=False,
                forced_reason="window_end",
            )
            if debug_events is not None:
                hold_minutes = max((last_ts - entry["timestamp"]).total_seconds() / 60.0, 0.0)
                debug_events.append(
                    {
                        "event": "forced_close_window_end",
                        "entry_id": entry.get("entry_id"),
                        "timestamp": last_ts.isoformat(),
                        "price": last_exit_price,
                        "confidence": sell_conf_val,
                        "hold_minutes": hold_minutes,
                        "queue_size_after": len(open_entries) - 1,
                        "reason": "dataset_end",
                    }
                )
        open_entries.clear()

    trade_df = pd.DataFrame.from_records(records)
    stats["completed_trades"] = len(records)
    trade_df.attrs["debug_stats"] = stats
    return trade_df, open_trades


def _adaptive_trade_stats(trade_df: pd.DataFrame) -> Dict[str, float]:
    if trade_df.empty or "net_return" not in trade_df:
        return {
            "trades": 0,
            "mean_roi": 0.0,
            "win_rate": 0.0,
            "profit_factor": 0.0,
            "max_drawdown": 0.0,
            "total_profit": 0.0,
        }
    net = trade_df["net_return"].to_numpy(dtype=np.float64)
    wins = float((net > 0).sum())
    losses = float((net <= 0).sum())
    pos_sum = float(net[net > 0].sum()) if wins else 0.0
    neg_sum = float(-net[net <= 0].sum()) if losses else 0.0
    profit_factor = pos_sum / neg_sum if neg_sum > 0 else float("inf")
    mean_roi = float(net.mean())
    win_rate = float(wins / len(net)) if len(net) else 0.0
    equity = np.cumprod(1.0 + net / 100.0)
    peak = np.maximum.accumulate(equity)
    if peak.size == 0:
        max_dd = 0.0
    else:
        drawdowns = (equity / peak) - 1.0
        max_dd = float(drawdowns.min() * 100.0)
    return {
        "trades": int(len(net)),
        "mean_roi": mean_roi,
        "win_rate": win_rate,
        "profit_factor": profit_factor,
        "max_drawdown": max_dd,
        "total_profit": float(net.sum()),
    }


def _aggregate_adaptive_segments(segments: List[Dict[str, Any]]) -> Dict[str, Any]:
    def _aggregate(key: str) -> Dict[str, float]:
        total_trades = 0
        weighted_mean = 0.0
        weighted_win = 0.0
        weighted_pf = 0.0
        max_dd = float("inf")
        total_profit = 0.0
        for seg in segments:
            stats = seg[key]
            trades = stats.get("trades", 0)
            if trades <= 0:
                continue
            total_trades += trades
            weighted_mean += stats.get("mean_roi", 0.0) * trades
            weighted_win += stats.get("win_rate", 0.0) * trades
            weighted_pf += stats.get("profit_factor", 0.0) * trades
            max_dd = min(max_dd, stats.get("max_drawdown", 0.0))
            total_profit += stats.get("total_profit", 0.0)
        if total_trades == 0:
            return {"trades": 0, "mean_roi": 0.0, "win_rate": 0.0, "profit_factor": 0.0, "max_drawdown": 0.0}
        return {
            "trades": total_trades,
            "mean_roi": weighted_mean / total_trades,
            "win_rate": weighted_win / total_trades,
            "profit_factor": weighted_pf / total_trades,
            "max_drawdown": max_dd,
            "total_profit": total_profit,
        }

    return {
        "adaptive": _aggregate("adaptive_stats"),
        "static": _aggregate("static_stats"),
    }


def _build_adaptive_combo_cache(
    df: pd.DataFrame,
    base_buy: float,
    base_sell: float,
) -> List[Dict[str, Any]]:
    center_buy = float(base_buy)
    center_sell = float(base_sell)
    buy_candidates = sorted({float(np.clip(center_buy + delta, 0.0, 1.0)) for delta in ADAPTIVE_BUY_OFFSETS})
    sell_candidates = sorted({float(np.clip(center_sell + delta, 0.0, 1.0)) for delta in ADAPTIVE_SELL_OFFSETS})
    combos: List[Dict[str, Any]] = []
    for buy_thr in buy_candidates:
        for sell_thr in sell_candidates:
            trades, _ = _simulate_trades(df, buy_thr, sell_thr)
            trades_sorted = trades.sort_values("buy_timestamp").reset_index(drop=True)
            ts = pd.to_datetime(trades_sorted.get("buy_timestamp"), utc=True, errors="coerce")
            if ts.empty:
                ts_ns = np.array([], dtype=np.int64)
            else:
                ts_ns = ts.view("int64")
            returns_series = trades_sorted.get("net_return", pd.Series([], dtype=float))
            returns = returns_series.to_numpy(dtype=np.float64, copy=False)
            combos.append(
                {
                    "buy": buy_thr,
                    "sell": sell_thr,
                    "trades": trades_sorted,
                    "timestamps": ts_ns,
                    "returns": returns,
                }
            )
    return combos


def compute_adaptive_threshold_summary(
    pred_df: pd.DataFrame,
    *,
    base_buy: float,
    base_sell: float,
    lookback: int,
    step: int,
    min_trades: int,
    progress_fn: Optional[Callable[[float, str], None]] = None,
    combos: Optional[List[Dict[str, Any]]] = None,
    sorted_df: Optional[pd.DataFrame] = None,
) -> Optional[Dict[str, Any]]:
    if pred_df.empty:
        return None
    if sorted_df is not None:
        df = sorted_df
    else:
        df = pred_df.sort_values("timestamp").reset_index(drop=True)
    if len(df) < lookback + step:
        return None
    segments: List[Dict[str, Any]] = []
    adaptive_trade_frames: List[pd.DataFrame] = []
    static_trade_frames: List[pd.DataFrame] = []
    timestamps = pd.to_datetime(df["timestamp"], utc=True)
    adaptive_buy_thresholds = np.full(len(df), np.nan, dtype=np.float64)
    adaptive_sell_thresholds = np.full(len(df), np.nan, dtype=np.float64)

    if combos is None:
        combos = _build_adaptive_combo_cache(df, base_buy, base_sell)

    total_iters = max(1, ((len(df) - lookback) // step))
    processed = 0
    start = lookback
    while start + step <= len(df):
        if progress_fn is not None:
            ratio = min(max(processed / total_iters, 0.0), 1.0)
            progress_fn(ratio, f"segment {processed + 1}/{total_iters}")
        calib = df.iloc[start - lookback : start]
        test = df.iloc[start : start + step]
        window_start = pd.to_datetime(test["timestamp"].iloc[0], utc=True)
        window_end = pd.to_datetime(test["timestamp"].iloc[-1], utc=True)
        start_ns = int(window_start.value)
        end_ns = int(window_end.value)
        best = None
        best_stats = None
        best_lo = best_hi = None
        best_combo = None
        for combo in combos:
            ts_ns = combo["timestamps"]
            if ts_ns.size == 0:
                continue
            lo = int(np.searchsorted(ts_ns, start_ns, side="left"))
            hi = int(np.searchsorted(ts_ns, end_ns, side="right"))
            if hi <= lo:
                continue
            returns = combo["returns"][lo:hi]
            stats = _adaptive_trade_stats(pd.DataFrame({"net_return": returns}))
            if stats["trades"] < min_trades:
                continue
            score = stats["total_profit"] - ADAPTIVE_DRAWDOWN_PENALTY * max(0.0, -stats["max_drawdown"])
            if best is None or score > best:
                best = score
                best_stats = stats
                best_lo, best_hi = lo, hi
                best_combo = combo
        if best_combo is None:
            processed += 1
            start += step
            continue
        adaptive_buy_thresholds[test.index] = best_combo["buy"]
        adaptive_sell_thresholds[test.index] = best_combo["sell"]
        window_trades = best_combo["trades"].iloc[best_lo:best_hi].copy()
        static_trades, _ = _simulate_trades(test, base_buy, base_sell)
        if not window_trades.empty:
            window_trades = window_trades.copy()
            window_trades["segment_index"] = len(segments)
            adaptive_trade_frames.append(window_trades)
            segment_summary = summarize_trades(window_trades)
        else:
            segment_summary = None
        if not static_trades.empty:
            static_trades = static_trades.copy()
            static_trades["segment_index"] = len(segments)
            static_trade_frames.append(static_trades)
        seg = {
            "segment_start": str(pd.to_datetime(test["timestamp"].iloc[0], utc=True)),
            "segment_end": str(pd.to_datetime(test["timestamp"].iloc[-1], utc=True)),
            "adaptive_buy_threshold": float(best_combo["buy"]),
            "adaptive_sell_threshold": float(best_combo["sell"]),
            "adaptive_stats": best_stats,
            "adaptive_summary": segment_summary,
            "static_stats": _adaptive_trade_stats(static_trades),
        }
        segments.append(seg)
        start += step
        processed += 1
    if progress_fn is not None:
        progress_fn(1.0, "segments complete")
    if not segments:
        return None
    aggregate = _aggregate_adaptive_segments(segments)
    adaptive_all = pd.concat(adaptive_trade_frames, ignore_index=True) if adaptive_trade_frames else None
    static_all = pd.concat(static_trade_frames, ignore_index=True) if static_trade_frames else None
    adaptive_summary = summarize_trades(adaptive_all) if adaptive_all is not None else None
    static_summary = summarize_trades(static_all) if static_all is not None else None
    threshold_range = {
        "buy": {},
        "sell": {},
    }
    for key, arr in (("buy", adaptive_buy_thresholds), ("sell", adaptive_sell_thresholds)):
        finite = arr[np.isfinite(arr)]
        if finite.size:
            threshold_range[key] = {
                "min": float(finite.min()),
                "max": float(finite.max()),
                "median": float(np.median(finite)),
            }
        else:
            threshold_range[key] = {"min": float("nan"), "max": float("nan"), "median": float("nan")}
    return {
        "config": {
            "lookback": int(lookback),
            "step": int(step),
            "min_trades": int(min_trades),
            "base_buy": float(base_buy),
            "base_sell": float(base_sell),
        },
        "segments": segments,
        "aggregate": aggregate,
        "adaptive_summary": adaptive_summary,
        "static_summary": static_summary,
        "adaptive_trades_df": adaptive_all,
        "static_trades_df": static_all,
        "threshold_range": threshold_range,
        "threshold_series": {
            "base_row_id": df.get("base_row_id", pd.Series(np.arange(len(df)))).to_numpy(dtype=np.int64, copy=False),
            "buy": adaptive_buy_thresholds,
            "sell": adaptive_sell_thresholds,
            "timestamp": timestamps.to_numpy(),
        },
    }


def run_adaptive_period_grid(
    pred_df: pd.DataFrame,
    *,
    base_buy: float,
    base_sell: float,
    period_grid: List[Tuple[int, int]],
    min_trades: int,
    progress_fn: Optional[Callable[[float, str], None]] = None,
) -> Tuple[Optional[Dict[str, Any]], List[Dict[str, Any]]]:
    if not period_grid:
        report = compute_adaptive_threshold_summary(
            pred_df,
            base_buy=base_buy,
            base_sell=base_sell,
            lookback=ADAPTIVE_SUMMARY_LOOKBACK,
            step=ADAPTIVE_SUMMARY_STEP,
            min_trades=min_trades,
            progress_fn=progress_fn,
        )
        return report, []
    sorted_df = pred_df.sort_values("timestamp").reset_index(drop=True)
    combos = _build_adaptive_combo_cache(sorted_df, base_buy, base_sell)
    total = len(period_grid)
    grid_results: List[Dict[str, Any]] = []
    best_report: Optional[Dict[str, Any]] = None
    best_profit = float("-inf")
    best_index = -1
    base_ratio = 0.05
    if progress_fn is not None:
        progress_fn(0.01, "precomputing adaptive cache")
    if progress_fn is not None:
        progress_fn(base_ratio, "candidate cache ready")

    for idx, (lookback, step) in enumerate(period_grid, start=1):
        if len(sorted_df) < lookback + step:
            grid_results.append(
                {
                    "lookback": lookback,
                    "step": step,
                    "status": "insufficient_data",
                    "trades": 0,
                    "total_profit": float("nan"),
                    "mean_roi": float("nan"),
                    "win_rate": float("nan"),
                    "profit_factor": float("nan"),
                    "max_drawdown": float("nan"),
                }
            )
            continue

        def _segment_progress(ratio: float, detail: str, *, idx=idx, lookback=lookback, step=step) -> None:
            if progress_fn is None:
                return
            scaled = base_ratio + (((idx - 1) + ratio) / total) * (1.0 - base_ratio)
            progress_fn(scaled, f"[{idx}/{total}] {lookback}×{step} {detail}")

        report = compute_adaptive_threshold_summary(
            pred_df,
            base_buy=base_buy,
            base_sell=base_sell,
            lookback=lookback,
            step=step,
            min_trades=min_trades,
            progress_fn=_segment_progress if progress_fn is not None else None,
            combos=combos,
            sorted_df=sorted_df,
        )
        summary = report.get("adaptive_summary") if report else None
        if summary:
            total_profit = float(summary.get("total_profit", float("nan")))
            entry_status = "ok"
        else:
            total_profit = float("-inf")
            entry_status = "no_trades"
        entry = {
            "lookback": lookback,
            "step": step,
            "status": entry_status,
            "trades": int(summary.get("trades", 0)) if summary else 0,
            "total_profit": float(summary.get("total_profit", float("nan"))) if summary else float("nan"),
            "mean_roi": float(summary.get("raw_mean", float("nan"))) if summary else float("nan"),
            "win_rate": float(summary.get("win_rate", float("nan"))) if summary else float("nan"),
            "profit_factor": float(summary.get("profit_factor", float("nan"))) if summary else float("nan"),
            "max_drawdown": float(summary.get("max_drawdown", float("nan"))) if summary else float("nan"),
        }
        grid_results.append(entry)
        if summary and total_profit > best_profit:
            best_profit = total_profit
            best_report = report
            best_index = len(grid_results) - 1

    if progress_fn is not None:
        progress_fn(1.0, "grid complete")

    if best_report is not None:
        best_report["period_grid_results"] = grid_results
        best_report["selected_period"] = {
            "lookback": best_report["config"].get("lookback"),
            "step": best_report["config"].get("step"),
            "grid_rank": best_index,
        }
    return best_report, grid_results


def print_adaptive_threshold_summary(
    report: Optional[Dict[str, Any]],
    *,
    base_buy: float,
    base_sell: float,
) -> None:
    if not report:
        print(header("Adaptive Trade Summary"))
        print("  ⚠️  Not enough candles to compute adaptive summary.")
        return
    adaptive_summary = report.get("adaptive_summary")
    static_summary = report.get("static_summary")
    if adaptive_summary:
        print_summary(
            adaptive_summary,
            None,
            None,
            title="Adaptive Trade Summary",
            threshold_label="Adaptive rolling thresholds (multi-level)",
        )
    else:
        print(header("Adaptive Trade Summary"))
        print("  ⚠️  Unable to compute adaptive summary statistics.")
    if static_summary:
        print_summary(
            static_summary,
            base_buy,
            base_sell,
            title="Static Control (fixed thresholds)",
        )
    config = report.get("config", {})
    segments = report.get("segments", [])
    aggregate = report.get("aggregate", {})
    print(
        "  • Rolling window {lookback} bars | step {step} bars | segments {seg}".format(
            lookback=config.get("lookback"),
            step=config.get("step"),
            seg=len(segments),
        )
    )
    adaptive = aggregate.get("adaptive", {})
    static = aggregate.get("static", {})
    print(
        "  • Adaptive mean {a:.3f}% vs static {s:.3f}% | win {aw:.1f}% vs {sw:.1f}%".format(
            a=adaptive.get("mean_roi", 0.0),
            s=static.get("mean_roi", 0.0),
            aw=adaptive.get("win_rate", 0.0) * 100.0,
            sw=static.get("win_rate", 0.0) * 100.0,
        )
    )
    print(
        "  • Adaptive PF {ap:.2f} | max DD {add:.2f}% vs static PF {sp:.2f} | DD {sdd:.2f}%".format(
            ap=adaptive.get("profit_factor", 0.0),
            add=adaptive.get("max_drawdown", 0.0),
            sp=static.get("profit_factor", 0.0),
            sdd=static.get("max_drawdown", 0.0),
        )
    )
    threshold_range = report.get("threshold_range") or {}
    if threshold_range:
        buy_range = threshold_range.get("buy", {})
        sell_range = threshold_range.get("sell", {})
        print(
            "  • Buy thresholds ranged {bmin:.4f} → {bmax:.4f} (median {bmed:.4f}) | "
            "Sell {smin:.4f} → {smax:.4f} (median {smed:.4f})".format(
                bmin=buy_range.get("min", float("nan")),
                bmax=buy_range.get("max", float("nan")),
                bmed=buy_range.get("median", float("nan")),
                smin=sell_range.get("min", float("nan")),
                smax=sell_range.get("max", float("nan")),
                smed=sell_range.get("median", float("nan")),
            )
        )
    grid_results = report.get("period_grid_results") or []
    if grid_results:
        selected = report.get("selected_period", {})
        selected_row = None
        for row in grid_results:
            if row.get("lookback") == selected.get("lookback") and row.get("step") == selected.get("step"):
                selected_row = row
                break
        if selected_row:
            print(
                "  • Update period winner: {lb}×{st} bars — total profit {tp:.3f}% | mean ROI {mr:.3f}% | trades {tr}".format(
                    lb=selected_row.get("lookback"),
                    st=selected_row.get("step"),
                    tp=selected_row.get("total_profit", float("nan")),
                    mr=selected_row.get("mean_roi", float("nan")),
                    tr=selected_row.get("trades", 0),
                )
            )
        leaderboard = sorted(
            (row for row in grid_results if row.get("status") == "ok"),
            key=lambda row: row.get("total_profit", float("-inf")),
            reverse=True,
        )
        if leaderboard:
            print("  • Adaptive period leaderboard:")
            for idx, row in enumerate(leaderboard[:3], start=1):
                print(
                    "    {idx}. {lb}×{st} — total profit {tp:.1f}% | mean ROI {mr:.3f}% | trades {tr}".format(
                        idx=idx,
                        lb=row.get("lookback"),
                        st=row.get("step"),
                        tp=row.get("total_profit", float("nan")),
                        mr=row.get("mean_roi", float("nan")),
                        tr=row.get("trades", 0),
                    )
                )
        skipped = [row for row in grid_results if row.get("status") != "ok"]
        if skipped:
            skip_preview = ", ".join(f"{row.get('lookback')}×{row.get('step')} ({row.get('status')})" for row in skipped[:3])
            suffix = "…" if len(skipped) > 3 else ""
            print(f"  • Skipped periods: {skip_preview}{suffix}")
    if adaptive_summary and static_summary:
        delta = adaptive_summary.get("total_profit", 0.0) - static_summary.get("total_profit", 0.0)
        print(
            "  • Total profit delta vs static: {delta:+.3f}%".format(delta=delta)
        )


def summarize_trades(
    df: pd.DataFrame,
    buy_aligned: Optional[Predictions] = None,
    buy_threshold: Optional[float] = None,
    *,
    sell_aligned: Optional[Predictions] = None,
    sell_threshold: Optional[float] = None,
) -> Dict[str, float]:
    df = df.sort_values("buy_timestamp").reset_index(drop=True)
    forced_mask = pd.Series(False, index=df.index, dtype=bool)
    if "forced_exit" in df.columns:
        forced_series = df["forced_exit"].astype("boolean", copy=False).fillna(False)
        forced_mask = forced_series.to_numpy(dtype=bool)
    forced_df = df.loc[forced_mask].copy()
    df = df.loc[~forced_mask].copy()

    forced_returns = forced_df.get("net_return")
    forced_net = float(np.nansum(pd.to_numeric(forced_returns, errors="coerce"))) if not forced_df.empty else 0.0
    forced_reason_counts: Dict[str, int] = {}
    if not forced_df.empty and "forced_exit_reason" in forced_df.columns:
        forced_reason_counts = {
            str(k): int(v)
            for k, v in (
                forced_df["forced_exit_reason"].fillna("unknown").astype(str).value_counts().items()
            )
        }

    returns = df["net_return"].to_numpy(dtype=np.float32)
    raw_mean = float(np.nanmean(returns)) if returns.size else float("nan")
    winsor = winsorize(returns, pct=1.0)
    winsor_mean = float(np.nanmean(winsor)) if winsor.size else float("nan")
    trimmed_mean_val = trimmed(returns, 0.10)
    median_val = float(np.nanmedian(returns)) if returns.size else float("nan")

    win_mask = returns > 0.0
    loss_mask = ~win_mask
    win_returns = returns[win_mask]
    loss_returns = returns[loss_mask]

    wins = win_returns.size
    losses = loss_returns.size

    total_profit = float(np.nansum(returns))
    compounded_raw = float((np.prod(1 + returns / 100.0) - 1) * 100) if returns.size else float("nan")
    compounded_winsor = float((np.prod(1 + winsor / 100.0) - 1) * 100) if winsor.size else float("nan")

    buy_conf_mean = float(df["buy_confidence"].mean()) if "buy_confidence" in df else float("nan")
    sell_conf_mean = float(df["sell_confidence"].mean()) if "sell_confidence" in df else float("nan")
    win_conf_mean = float(df.loc[win_mask, "buy_confidence"].mean()) if win_mask.any() else float("nan")
    loss_conf_mean = float(df.loc[loss_mask, "buy_confidence"].mean()) if loss_mask.any() else float("nan")

    buy_times = pd.to_datetime(df["buy_timestamp"], utc=True, errors="coerce")
    sell_times = pd.to_datetime(df.get("sell_timestamp"), utc=True, errors="coerce")
    time_deltas = (sell_times - buy_times).dt.total_seconds().to_numpy(dtype=np.float32)
    hold_minutes = time_deltas / 60.0
    hold_minutes = np.where(np.isfinite(hold_minutes), hold_minutes, np.nan)

    valid_buy = buy_times.dropna()
    valid_sell = sell_times.dropna()
    period_start = valid_buy.min() if not valid_buy.empty else None
    period_end_candidates = sell_times.dropna()
    if period_end_candidates.empty:
        period_end_candidates = buy_times.dropna()
    period_end = period_end_candidates.max() if not period_end_candidates.empty else None
    if valid_buy.empty or valid_sell.empty:
        horizon_minutes = float("nan")
    else:
        horizon_minutes = float((valid_sell.max() - valid_buy.min()).total_seconds() / 60.0)

    if hold_minutes.size:
        valid_hold_mask = np.isfinite(hold_minutes)
        avg_hold_minutes = float(np.mean(hold_minutes[valid_hold_mask])) if valid_hold_mask.any() else float("nan")
        median_hold_minutes = float(np.median(hold_minutes[valid_hold_mask])) if valid_hold_mask.any() else float("nan")
        p90_hold_minutes = float(np.percentile(hold_minutes[valid_hold_mask], 90)) if valid_hold_mask.any() else float("nan")

        win_hold_minutes = hold_minutes.copy()
        loss_hold_minutes = hold_minutes.copy()
        win_hold_minutes[~win_mask] = np.nan
        loss_hold_minutes[~loss_mask] = np.nan
        win_valid = np.isfinite(win_hold_minutes)
        loss_valid = np.isfinite(loss_hold_minutes)
        avg_win_hold_minutes = float(np.mean(win_hold_minutes[win_valid])) if win_valid.any() else float("nan")
        avg_loss_hold_minutes = float(np.mean(loss_hold_minutes[loss_valid])) if loss_valid.any() else float("nan")
    else:
        avg_hold_minutes = float("nan")
        median_hold_minutes = float("nan")
        p90_hold_minutes = float("nan")
        avg_win_hold_minutes = float("nan")
        avg_loss_hold_minutes = float("nan")

    equity_curve = np.cumprod(1 + returns / 100.0)
    cummax = np.maximum.accumulate(equity_curve) if equity_curve.size else np.array([])
    drawdown = equity_curve / cummax - 1.0 if equity_curve.size else np.array([])
    equity_max_drawdown = float(drawdown.min()) * 100.0 if drawdown.size else float("nan")
    drawdown_threshold = -0.8 if drawdown.size else float("nan")
    significant_drawdowns = 0
    if drawdown.size and np.isfinite(equity_max_drawdown):
        md_fraction = equity_max_drawdown / 100.0
        drawdown_threshold = 0.95 * md_fraction
        significant_drawdowns = int(np.sum(drawdown <= drawdown_threshold))

    single_trade_drawdown = float(np.nanmin(returns)) if returns.size else float("nan")

    avg_interval_minutes = float(np.nan)
    sell_sequence = pd.to_datetime(df["sell_timestamp"], utc=True, errors="coerce").dropna().sort_values()
    deltas = (sell_sequence.diff().dropna().dt.total_seconds().to_numpy(dtype=np.float32) / 60.0)
    if deltas.size:
        avg_interval_minutes = float(np.nanmean(deltas))

    target_trades = 0.0
    target_available = False
    labels: Optional[np.ndarray] = None
    classification_reason: Optional[str] = None
    if buy_aligned is not None:
        labels, classification_reason = _extract_buy_labels(buy_aligned)
        if labels is not None:
            target_trades = float(labels.sum())
            target_available = True

    hit_rate = float((returns > 0).mean()) if returns.size else float("nan")
    positive_sum = float(np.sum(win_returns)) if wins else 0.0
    negative_sum = float(np.sum(loss_returns)) if losses else 0.0
    profit_factor = float("nan")
    if losses and negative_sum < 0.0:
        denom = abs(negative_sum)
        profit_factor = positive_sum / denom if denom > 0 else float("nan")

    stress_returns = returns - 0.20
    stress_positive = stress_returns[stress_returns > 0.0]
    stress_negative = stress_returns[stress_returns < 0.0]
    stress_pos_sum = float(np.sum(stress_positive)) if stress_positive.size else 0.0
    stress_neg_sum = float(np.sum(stress_negative)) if stress_negative.size else 0.0
    stress_profit_factor = float("nan")
    if stress_negative.size and stress_neg_sum < 0.0:
        denom = abs(stress_neg_sum)
        stress_profit_factor = stress_pos_sum / denom if denom > 0 else float("nan")

    total_hold_minutes = float(np.nansum(hold_minutes)) if hold_minutes.size else float("nan")
    exposure_pct = float("nan")
    if np.isfinite(total_hold_minutes) and np.isfinite(horizon_minutes) and horizon_minutes > 0:
        exposure_pct = total_hold_minutes / horizon_minutes
        if exposure_pct > 1.0:
            exposure_pct = 1.0

    # Experiment-only slice (low-confidence buys)
    exp_mask_series = df.get("buy_experiment_hit")
    if exp_mask_series is None:
        exp_mask = pd.Series(False, index=df.index, dtype=bool)
    else:
        exp_mask = pd.Series(exp_mask_series, index=df.index).fillna(False).astype(bool)
    exp_df = df.loc[exp_mask].copy()
    exp_returns_series = pd.to_numeric(exp_df.get("net_return", pd.Series(dtype=float)), errors="coerce")
    exp_returns = exp_returns_series.to_numpy(dtype=np.float64, copy=False)
    exp_returns = exp_returns[np.isfinite(exp_returns)]
    exp_trades = int(len(exp_df))
    exp_total = float(np.nansum(exp_returns)) if exp_returns.size or exp_trades else 0.0
    exp_mean = float(np.nanmean(exp_returns)) if exp_returns.size else float("nan")
    exp_win_rate = float((exp_returns > 0).mean()) if exp_returns.size else float("nan")
    exp_pos_sum = float(np.nansum(exp_returns[exp_returns > 0])) if exp_returns.size else 0.0
    exp_neg_sum = float(np.nansum(exp_returns[exp_returns < 0])) if exp_returns.size else 0.0
    exp_pf = float("nan")
    if exp_returns.size:
        denom = abs(exp_neg_sum)
        if denom > 0:
            exp_pf = exp_pos_sum / denom
        elif exp_pos_sum > 0:
            exp_pf = float("inf")
        else:
            exp_pf = 0.0
    exp_mask_np = exp_mask.to_numpy(dtype=bool)
    exp_hold = hold_minutes[exp_mask_np] if hold_minutes.size == len(exp_mask_np) else np.array([], dtype=float)
    exp_hold = exp_hold[np.isfinite(exp_hold)]
    exp_avg_hold = float(np.nanmean(exp_hold)) if exp_hold.size else float("nan")
    exp_median_hold = float(np.nanmedian(exp_hold)) if exp_hold.size else float("nan")
    exp_p90_hold = float(np.nanpercentile(exp_hold, 90)) if exp_hold.size else float("nan")
    exp_win_mask = exp_mask_np & win_mask if hold_minutes.size == len(exp_mask_np) else np.array([], dtype=bool)
    exp_loss_mask = exp_mask_np & loss_mask if hold_minutes.size == len(exp_mask_np) else np.array([], dtype=bool)
    exp_avg_win_hold = float(np.nanmean(hold_minutes[exp_win_mask])) if exp_win_mask.size and exp_win_mask.any() else float("nan")
    exp_avg_loss_hold = float(np.nanmean(hold_minutes[exp_loss_mask])) if exp_loss_mask.size and exp_loss_mask.any() else float("nan")
    experiment_stats = {
        "trades": exp_trades,
        "total_profit": exp_total,
        "mean_roi": exp_mean,
        "median_roi": float(np.nanmedian(exp_returns)) if exp_returns.size else float("nan"),
        "winsor_mean": float(np.nanmean(winsorize(exp_returns, pct=1.0))) if exp_returns.size else float("nan"),
        "trimmed_mean": float(trimmed(exp_returns, 0.10)) if exp_returns.size else float("nan"),
        "win_rate": exp_win_rate,
        "profit_factor": exp_pf,
        "positive_rate": float((exp_returns > 0).mean()) if exp_returns.size else float("nan"),
        "avg_hold_minutes": exp_avg_hold,
        "median_hold_minutes": exp_median_hold,
        "p90_hold_minutes": exp_p90_hold,
        "avg_win_hold_minutes": exp_avg_win_hold,
        "avg_loss_hold_minutes": exp_avg_loss_hold,
    }

    boot_low = float("nan")
    boot_high = float("nan")
    if returns.size >= 2:
        rng = np.random.default_rng(42)
        samples = rng.choice(returns, size=(2000, returns.size), replace=True)
        boot_means = samples.mean(axis=1)
        boot_low, boot_high = (float(x) for x in np.percentile(boot_means, [2.5, 97.5]))
    elif returns.size == 1:
        boot_low = boot_high = float(returns[0])

    # ---------- Extended metrics ----------
    def _pct(arr: np.ndarray, q: float) -> float:
        arr = arr[np.isfinite(arr)]
        return float(np.percentile(arr, q)) if arr.size else float("nan")

    mean_roi_pct = raw_mean
    median_roi_pct = median_val
    win_rate = float(wins / returns.size) if returns.size else float("nan")
    num_trades = int(len(df))

    p95_hold_minutes = _pct(hold_minutes, 95) if hold_minutes.size else float("nan")
    max_hold_minutes_obs = float(np.nanmax(hold_minutes)) if hold_minutes.size else float("nan")
    win_hold = hold_minutes[win_mask] if hold_minutes.size else np.array([])
    avg_winner_duration = float(np.nanmean(win_hold)) if win_hold.size else float("nan")
    median_winner_duration = float(np.nanmedian(win_hold)) if win_hold.size else float("nan")
    p90_winner_duration = _pct(win_hold, 90) if win_hold.size else float("nan")
    p95_winner_duration = _pct(win_hold, 95) if win_hold.size else float("nan")
    max_winner_duration = float(np.nanmax(win_hold)) if win_hold.size else float("nan")

    def _series(name: str) -> Optional[np.ndarray]:
        if name in df:
            return pd.to_numeric(df[name], errors="coerce").to_numpy(dtype=np.float32)
        return None

    gap_series = _series("peak_minus_exit_roi_pct")
    if gap_series is None:
        gap_series = _series("sell_peak_minus_exit_roi_pct")
    eq_delay_series = None
    for candidate in (
        _series("equal_profit_delay_min"),
        _series("sell_equal_profit_delay_min"),
        _series("equal_profit_delay_minutes"),
    ):
        if candidate is not None:
            eq_delay_series = candidate
            break

    def _summ_stats(arr: Optional[np.ndarray], mask: Optional[np.ndarray] = None) -> Dict[str, float]:
        if arr is None:
            return {k: 0.0 for k in ["mean", "median", "p90", "p95", "p99", "max"]}
        if mask is not None:
            arr = arr[mask]
        arr = arr[np.isfinite(arr)]
        if not arr.size:
            return {k: 0.0 for k in ["mean", "median", "p90", "p95", "p99", "max"]}
        return {
            "mean": float(np.mean(arr)),
            "median": float(np.median(arr)),
            "p90": _pct(arr, 90),
            "p95": _pct(arr, 95),
            "p99": _pct(arr, 99),
            "max": float(np.max(arr)),
        }

    gap_win = _summ_stats(gap_series, mask=win_mask) if gap_series is not None else {k: float("nan") for k in ["mean","median","p90","p95","p99","max"]}
    delay_all = _summ_stats(eq_delay_series)
    delay_win = _summ_stats(eq_delay_series, mask=win_mask) if eq_delay_series is not None else {k: float("nan") for k in ["mean","median","p90","p95","p99","max"]}

    LONG_THRESH = 2000.0
    long_mask = (hold_minutes >= LONG_THRESH) & np.isfinite(hold_minutes) if hold_minutes.size else np.array([], dtype=bool)
    long_count = int(np.sum(long_mask)) if long_mask.size else 0
    long_share = float(long_count / num_trades) if num_trades else float("nan")
    long_durations = hold_minutes[long_mask] if long_mask.size else np.array([])
    long_delay = eq_delay_series[long_mask] if (eq_delay_series is not None and long_mask.size) else np.array([])
    long_gap = gap_series[long_mask] if (gap_series is not None and long_mask.size) else np.array([])

    def _safe_stat(arr, fn, default=0.0):
        arr = arr[np.isfinite(arr)]
        return fn(arr) if arr.size else default

    long_mean_dur = _safe_stat(long_durations, np.mean)
    long_median_dur = _safe_stat(long_durations, np.median)
    long_max_dur = _safe_stat(long_durations, np.max)
    long_mean_delay = _safe_stat(long_delay, np.mean)
    long_median_delay = _safe_stat(long_delay, np.median)
    long_max_delay = _safe_stat(long_delay, np.max)
    long_mean_gap = _safe_stat(long_gap, np.mean)
    long_median_gap = _safe_stat(long_gap, np.median)
    long_p90_gap = _safe_stat(long_gap, lambda a: _pct(a, 90))

    regret_peak_thr = 0.5
    regret_peak = gap_series + returns if gap_series is not None else None
    if regret_peak is not None:
        regret_mask = (regret_peak > regret_peak_thr) & (returns <= 0)
        regret_count = int(np.sum(regret_mask))
        regret_share = float(regret_count / num_trades) if num_trades else float("nan")
        regret_peak_vals = regret_peak[regret_mask]
        regret_exit_vals = returns[regret_mask]
        regret_delay = eq_delay_series[regret_mask] if eq_delay_series is not None else np.array([])
    else:
        regret_count = 0
        regret_share = float("nan")
        regret_peak_vals = np.array([])
        regret_exit_vals = np.array([])
        regret_delay = np.array([])
    regret_delay_p90 = _safe_stat(regret_delay, lambda a: _pct(a, 90))

    bad_gap_thr = 1.0
    bad_delay_thr = 240.0
    bad_mask = (gap_series >= bad_gap_thr) & (eq_delay_series >= bad_delay_thr) & win_mask if (gap_series is not None and eq_delay_series is not None) else np.array([], dtype=bool)
    bad_count = int(np.sum(bad_mask)) if bad_mask.size else 0
    bad_share = float(bad_count / max(1, wins)) if wins else float("nan")
    bad_gap_vals = gap_series[bad_mask] if bad_mask.size else np.array([])
    bad_delay_vals = eq_delay_series[bad_mask] if bad_mask.size else np.array([])

    sell_conf_series = pd.to_numeric(df["sell_confidence"], errors="coerce") if "sell_confidence" in df else pd.Series(dtype=float)
    def _frac_below(thr: float) -> float:
        if sell_conf_series.empty:
            return float("nan")
        return float((sell_conf_series < thr).mean())
    frac_below_050 = _frac_below(0.50)
    frac_below_055 = _frac_below(0.55)
    frac_below_060 = _frac_below(0.60)
    frac_below_070 = _frac_below(0.70)

    def _mean_median(series: pd.Series) -> Tuple[float, float]:
        if series.empty:
            return 0.0, 0.0
        arr = series.to_numpy(dtype=np.float32)
        arr = arr[np.isfinite(arr)]
        if not arr.size:
            return 0.0, 0.0
        return float(np.mean(arr)), float(np.median(arr))

    tp_conf = pd.to_numeric(df.get("sell_tp_confidence", pd.Series(dtype=float)), errors="coerce")
    exit_conf = pd.to_numeric(df.get("sell_hazard_confidence", pd.Series(dtype=float)), errors="coerce")  # exit-soon prob
    rl_conf_series = pd.to_numeric(df.get("sell_rl_confidence", pd.Series(dtype=float)), errors="coerce")
    comb_conf = pd.to_numeric(df.get("sell_combined_confidence", pd.Series(dtype=float)), errors="coerce")
    tp_mean, tp_median = _mean_median(tp_conf)
    exit_mean, exit_median = _mean_median(exit_conf)
    rl_mean, rl_median = _mean_median(rl_conf_series)
    comb_mean, comb_median = _mean_median(comb_conf)
    long_idx = pd.Series(long_mask, index=df.index).fillna(False) if hold_minutes.size == len(df) else pd.Series(False, index=df.index)
    tp_long_mean, tp_long_median = _mean_median(tp_conf[long_idx]) if not tp_conf.empty and long_idx.any() else (0.0, 0.0)
    exit_long_mean, exit_long_median = _mean_median(exit_conf[long_idx]) if not exit_conf.empty and long_idx.any() else (0.0, 0.0)
    rl_long_mean, rl_long_median = _mean_median(rl_conf_series[long_idx]) if not rl_conf_series.empty and long_idx.any() else (0.0, 0.0)
    comb_long_mean, comb_long_median = _mean_median(comb_conf[long_idx]) if not comb_conf.empty and long_idx.any() else (0.0, 0.0)

    summary = {
        "trades": int(len(df)),
        "raw_mean": raw_mean,
        "winsor_mean": winsor_mean,
        "trimmed_mean": trimmed_mean_val,
        "median": median_val,
        "positive_rate": float((returns > 0).mean()) if returns.size else float("nan"),
        "win_rate": float(wins / returns.size) if returns.size else float("nan"),
        "win_mean": float(win_returns.mean()) if wins else float("nan"),
        "loss_mean": float(loss_returns.mean()) if losses else float("nan"),
        "total_profit": total_profit,
        "compounded_raw": compounded_raw,
        "compounded_winsor": compounded_winsor,
        "max_drawdown": equity_max_drawdown,
        "equity_max_drawdown": equity_max_drawdown,
        "single_trade_drawdown": single_trade_drawdown,
        "buy_conf_mean": buy_conf_mean,
        "sell_conf_mean": sell_conf_mean,
        "win_conf_mean": win_conf_mean,
        "loss_conf_mean": loss_conf_mean,
        "wins": wins,
        "losses": losses,
        "skewness": float(skew(returns)) if returns.size else float("nan"),
        "kurtosis": float(kurtosis(returns)) if returns.size else float("nan"),
        "horizon_minutes": horizon_minutes,
        "avg_hold_minutes": avg_hold_minutes,
        "avg_hold_win_minutes": avg_win_hold_minutes,
        "avg_hold_loss_minutes": avg_loss_hold_minutes,
        "hold_median_minutes": median_hold_minutes,
        "hold_p90_minutes": p90_hold_minutes,
        "avg_interval_minutes": avg_interval_minutes,
        "target_trades": target_trades,
        "target_available": bool(target_available),
        "forced_trades": int(len(forced_df)),
        "forced_net_return": forced_net,
        "forced_reason_counts": forced_reason_counts,
        "drawdown_events_near_max": significant_drawdowns,
        "drawdown_threshold": float(drawdown_threshold * 100.0) if np.isfinite(drawdown_threshold) else float("nan"),
        "hit_rate": hit_rate,
        "profit_factor": profit_factor,
        "stress_profit_factor": stress_profit_factor,
        "exposure_pct": exposure_pct,
        "boot_mean_roi_low": boot_low,
        "boot_mean_roi_high": boot_high,
        "period_start": period_start,
        "period_end": period_end,

        "mean_roi_pct": mean_roi_pct,
        "median_roi_pct": median_roi_pct,
        "num_trades": num_trades,

        "avg_trade_duration_min": avg_hold_minutes,
        "median_trade_duration_min": median_hold_minutes,
        "p90_trade_duration_min": p90_hold_minutes,
        "p95_trade_duration_min": p95_hold_minutes,
        "max_trade_duration_min": max_hold_minutes_obs,
        "avg_winner_duration_min": avg_winner_duration,
        "median_winner_duration_min": median_winner_duration,
        "p90_winner_duration_min": p90_winner_duration,
        "p95_winner_duration_min": p95_winner_duration,
        "max_winner_duration_min": max_winner_duration,

        "mean_peak_minus_exit_roi_pct": gap_win.get("mean", float("nan")),
        "median_peak_minus_exit_roi_pct": gap_win.get("median", float("nan")),
        "p90_peak_minus_exit_roi_pct": gap_win.get("p90", float("nan")),
        "p95_peak_minus_exit_roi_pct": gap_win.get("p95", float("nan")),
        "p99_peak_minus_exit_roi_pct": gap_win.get("p99", float("nan")),
        "max_peak_minus_exit_roi_pct": gap_win.get("max", float("nan")),

        "mean_equal_profit_delay_min_all": delay_all.get("mean", float("nan")),
        "median_equal_profit_delay_min_all": delay_all.get("median", float("nan")),
        "p90_equal_profit_delay_min_all": delay_all.get("p90", float("nan")),
        "p95_equal_profit_delay_min_all": delay_all.get("p95", float("nan")),
        "p99_equal_profit_delay_min_all": delay_all.get("p99", float("nan")),
        "max_equal_profit_delay_min_all": delay_all.get("max", float("nan")),

        "mean_equal_profit_delay_min_winners": delay_win.get("mean", float("nan")),
        "median_equal_profit_delay_min_winners": delay_win.get("median", float("nan")),
        "p90_equal_profit_delay_min_winners": delay_win.get("p90", float("nan")),
        "p95_equal_profit_delay_min_winners": delay_win.get("p95", float("nan")),
        "p99_equal_profit_delay_min_winners": delay_win.get("p99", float("nan")),
        "max_equal_profit_delay_min_winners": delay_win.get("max", float("nan")),

        "num_long_trades": long_count,
        "share_long_trades": long_share,
        "mean_long_trade_duration_min": long_mean_dur,
        "median_long_trade_duration_min": long_median_dur,
        "max_long_trade_duration_min": long_max_dur,
        "mean_long_trade_equal_profit_delay_min": long_mean_delay,
        "median_long_trade_equal_profit_delay_min": long_median_delay,
        "max_long_trade_equal_profit_delay_min": long_max_delay,
        "mean_long_trade_peak_minus_exit_roi_pct": long_mean_gap,
        "median_long_trade_peak_minus_exit_roi_pct": long_median_gap,
        "p90_long_trade_peak_minus_exit_roi_pct": long_p90_gap,

        "num_regret_trades": regret_count,
        "share_regret_trades": regret_share,
        "mean_regret_peak_roi_pct": _safe_stat(regret_peak_vals, np.mean),
        "median_regret_peak_roi_pct": _safe_stat(regret_peak_vals, np.median),
        "mean_regret_exit_roi_pct": _safe_stat(regret_exit_vals, np.mean),
        "median_regret_exit_roi_pct": _safe_stat(regret_exit_vals, np.median),
        "mean_regret_delay_from_peak_to_exit_min": _safe_stat(regret_delay, np.mean),
        "median_regret_delay_from_peak_to_exit_min": _safe_stat(regret_delay, np.median),
        "p90_regret_delay_from_peak_to_exit_min": regret_delay_p90,

        "num_bad_offender_winners": bad_count,
        "share_bad_offender_winners": bad_share,
        "mean_bad_offender_gap_pct": _safe_stat(bad_gap_vals, np.mean),
        "median_bad_offender_gap_pct": _safe_stat(bad_gap_vals, np.median),
        "mean_bad_offender_equal_profit_delay_min": _safe_stat(bad_delay_vals, np.mean),
        "median_bad_offender_equal_profit_delay_min": _safe_stat(bad_delay_vals, np.median),
        "max_bad_offender_equal_profit_delay_min": _safe_stat(bad_delay_vals, np.max),

        "frac_trades_max_sell_conf_below_050": frac_below_050,
        "frac_trades_max_sell_conf_below_055": frac_below_055,
        "frac_trades_max_sell_conf_below_060": frac_below_060,
        "frac_trades_max_sell_conf_below_070": frac_below_070,

        "mean_sell_tp_conf_at_exit": tp_mean,
        "median_sell_tp_conf_at_exit": tp_median,
        "mean_sell_exit_conf_at_exit": exit_mean,
        "median_sell_exit_conf_at_exit": exit_median,
        "mean_sell_rl_conf_at_exit": rl_mean,
        "median_sell_rl_conf_at_exit": rl_median,
        "mean_sell_combined_conf_at_exit": comb_mean,
        "median_sell_combined_conf_at_exit": comb_median,
        "mean_sell_tp_conf_at_exit_long_trades": tp_long_mean,
        "median_sell_tp_conf_at_exit_long_trades": tp_long_median,
        "mean_sell_exit_conf_at_exit_long_trades": exit_long_mean,
        "median_sell_exit_conf_at_exit_long_trades": exit_long_median,
        "mean_sell_rl_conf_at_exit_long_trades": rl_long_mean,
        "median_sell_rl_conf_at_exit_long_trades": rl_long_median,
        "mean_sell_combined_conf_at_exit_long_trades": comb_long_mean,
        "median_sell_combined_conf_at_exit_long_trades": comb_long_median,
        "experiment_stats": experiment_stats,
    }
    if buy_aligned is not None and buy_threshold is not None:
        threshold_hits = int(
            np.sum(_buy_signal_mask(buy_aligned.confidence, buy_threshold))
        )
        summary["threshold_hits"] = threshold_hits
        metrics = _compute_buy_threshold_metrics(buy_aligned, buy_threshold)
        if metrics is not None:
            summary["classification_metrics"] = metrics
        elif classification_reason:
            summary["classification_unavailable"] = classification_reason
    elif classification_reason:
        summary["classification_unavailable"] = classification_reason

    if sell_aligned is not None and sell_threshold is not None:
        sell_metrics = _compute_sell_threshold_metrics(sell_aligned, sell_threshold)
        if sell_metrics is not None:
            summary["sell_classification_metrics"] = sell_metrics

    return summary


def _format_grid_failure(reason: str, b_thresh: float, s_thresh: float, stats: Dict[str, Any]) -> str:
    parts = [reason]
    entries = stats.get("raw_entries")
    opened = stats.get("opened_entries")
    sells = stats.get("sell_candidates")
    entry_skip = stats.get("entry_skipped_price")
    exit_skip = stats.get("exit_skipped_price")
    forced = stats.get("forced_exit")
    if entries is not None:
        parts.append(f"entries={entries}")
    if opened is not None:
        parts.append(f"opened={opened}")
    if sells is not None:
        parts.append(f"sell_hits={sells}")
    if entry_skip:
        parts.append(f"entry_skip={entry_skip}")
    if exit_skip:
        parts.append(f"exit_skip={exit_skip}")
    if forced:
        parts.append(f"forced={forced}")
    detail = ", ".join(parts)
    return c(f"    ↳ buy>={b_thresh:.4f}, sell>={s_thresh:.4f}: {detail}", YELLOW)


def _evaluate_grid_combo(
    buy_thresh: float,
    sell_quantile: float,
    *,
    pred_df: pd.DataFrame,
    simulate_fn: Callable[..., Tuple[pd.DataFrame, Any]],
    buy_scores: np.ndarray,
    sell_scores: np.ndarray,
    buy_labels: Optional[np.ndarray],
    sell_labels: Optional[np.ndarray],
    tp_weight: Optional[float] = None,
    hazard_weight: Optional[float] = None,
    rl_weight: Optional[float] = None,
) -> Tuple[Optional[Dict[str, float]], List[str]]:
    logs: List[str] = []
    # Compute blended sell scores for this weight pair (exit vs RL)
    sell_exit = pd.to_numeric(pred_df.get("sell_hazard_confidence"), errors="coerce").to_numpy(dtype=np.float32)
    sell_rl = pd.to_numeric(pred_df.get("sell_rl_confidence"), errors="coerce").to_numpy(dtype=np.float32)
    if tp_weight is None and rl_weight is None:
        blended = sell_exit
    else:
        ew = 1.0 if tp_weight is None else float(tp_weight)
        rw = 0.0 if rl_weight is None else float(rl_weight)
        denom = max(ew + rw, 1e-6)
        ew /= denom
        rw /= denom
        blended = ew * sell_exit + rw * sell_rl
        blended = np.where(np.isfinite(blended), sell_exit, blended)

    sell_thresh = float(np.quantile(blended, float(sell_quantile)))

    low_cutoff = _resolve_buy_low_cutoff(None)
    trades, _ = simulate_fn(
        pred_df,
        buy_thresh,
        sell_thresh,
        tp_weight=tp_weight,
        hazard_weight=hazard_weight,
        rl_weight=rl_weight,
    )
    raw_count = len(trades)
    debug_stats = trades.attrs.get("debug_stats", {}) if hasattr(trades, "attrs") else {}
    removed_forced = 0
    removed_nan = 0

    if trades.empty:
        logs.append(_format_grid_failure("no trades generated", buy_thresh, sell_thresh, debug_stats))
        return None, logs

    if "forced_exit" in trades.columns:
        forced_col = trades["forced_exit"].astype("boolean", copy=False)
        forced_mask = forced_col.fillna(False)
        removed_forced = int(forced_mask.sum())
        trades = trades.loc[~forced_mask.to_numpy(dtype=bool)].copy()
    if "net_return" in trades.columns:
        valid_roi = np.isfinite(pd.to_numeric(trades["net_return"], errors="coerce"))
        removed_nan = int((~valid_roi).sum())
        trades = trades[valid_roi]
    if trades.empty:
        desc: List[str] = []
        if raw_count:
            desc.append(f"raw={raw_count}")
        if removed_forced:
            desc.append(f"forced={removed_forced}")
            debug_stats["forced_exit"] = removed_forced
        if removed_nan:
            desc.append(f"nan_roi={removed_nan}")
        detail = ", ".join(desc) if desc else "filters removed all"
        logs.append(
            _format_grid_failure(
                f"no trades after filters ({detail})",
                buy_thresh,
                sell_thresh,
                debug_stats,
            )
        )
        return None, logs

    if "net_return" not in trades.columns:
        logs.append(
            _format_grid_failure("net_return column missing", buy_thresh, sell_thresh, debug_stats)
        )
        return None, logs

    returns = trades["net_return"].to_numpy(dtype=np.float32)
    if returns.size == 0:
        logs.append(_format_grid_failure("no ROI values after filtering", buy_thresh, sell_thresh, debug_stats))
        return None, logs

    total_roi = float(np.nansum(returns))
    trimmed_mean_roi = float(trimmed(returns, 0.10))
    median_roi = float(np.nanmedian(returns))
    positive_rate = float((returns > 0).mean())
    pos_sum = float(np.nansum(returns[returns > 0]))
    neg_sum = float(np.nansum(returns[returns < 0]))
    denom = abs(neg_sum)
    profit_factor = pos_sum / denom if denom > 0 else (float("inf") if pos_sum > 0 else 0.0)

    buy_metrics = _compute_threshold_metrics_from_arrays(
        buy_scores,
        buy_labels,
        buy_thresh,
        low_positive=low_cutoff,
    )
    sell_metrics = _compute_threshold_metrics_from_arrays(blended, sell_labels, sell_thresh)

    if "sell_stability_exit_minutes" in trades.columns:
        hold_series = pd.to_numeric(trades["sell_stability_exit_minutes"], errors="coerce")
        hold_valid = hold_series[np.isfinite(hold_series)]
        avg_hold_minutes = float(hold_valid.mean()) if not hold_valid.empty else float("nan")
        win_mask = trades["net_return"] > 0
        loss_mask = trades["net_return"] <= 0
        win_holds = pd.to_numeric(hold_series[win_mask], errors="coerce")
        win_holds = win_holds[np.isfinite(win_holds)]
        loss_holds = pd.to_numeric(hold_series[loss_mask], errors="coerce")
        loss_holds = loss_holds[np.isfinite(loss_holds)]
        avg_win_hold_minutes = float(win_holds.mean()) if not win_holds.empty else float("nan")
        avg_loss_hold_minutes = float(loss_holds.mean()) if not loss_holds.empty else float("nan")
    else:
        avg_hold_minutes = float("nan")
        avg_win_hold_minutes = float("nan")
        avg_loss_hold_minutes = float("nan")

    def _metric(metrics: Optional[Dict[str, float]], key: str, *, allow_zero: bool = True) -> float:
        if not metrics:
            return float("nan")
        val = metrics.get(key)
        if val is None:
            return float("nan")
        if not np.isfinite(val) and not (allow_zero and val == 0.0):
            return float("nan")
        return float(val)

    row = {
        "buy_quantile": float("nan"),
        "sell_quantile": float(sell_quantile),
        "buy_threshold": buy_thresh,
        "sell_threshold": sell_thresh,
        "tp_weight": float("nan") if tp_weight is None else float(tp_weight),
        "hazard_weight": float("nan") if hazard_weight is None else float(hazard_weight),
        "rl_weight": float("nan") if rl_weight is None else float(rl_weight),
        "trades": float(len(trades)),
        "total_roi": total_roi,
        "mean_roi": float(np.nanmean(returns)),
        "trimmed_mean_roi": trimmed_mean_roi,
        "median_roi": median_roi,
        "positive_rate": positive_rate,
        "profit_factor": profit_factor,
        "avg_hold_minutes": avg_hold_minutes,
        "avg_win_hold_minutes": avg_win_hold_minutes,
        "avg_loss_hold_minutes": avg_loss_hold_minutes,
    }
    row["buy_recall"] = _metric(buy_metrics, "recall")
    row["buy_precision"] = _metric(buy_metrics, "precision")
    row["buy_accuracy"] = _metric(buy_metrics, "accuracy")
    row["buy_specificity"] = _metric(buy_metrics, "specificity")
    row["buy_f1"] = _metric(buy_metrics, "f1")
    row["buy_base_rate"] = _metric(buy_metrics, "base_rate")
    row["buy_pred_rate"] = _metric(buy_metrics, "pred_rate")
    row["buy_brier"] = _metric(buy_metrics, "brier")
    row["buy_ks"] = _metric(buy_metrics, "ks")

    row["sell_recall"] = _metric(sell_metrics, "recall")
    row["sell_precision"] = _metric(sell_metrics, "precision")
    row["sell_accuracy"] = _metric(sell_metrics, "accuracy")
    row["sell_specificity"] = _metric(sell_metrics, "specificity")
    row["sell_f1"] = _metric(sell_metrics, "f1")
    row["sell_base_rate"] = _metric(sell_metrics, "base_rate")
    row["sell_pred_rate"] = _metric(sell_metrics, "pred_rate")

    buy_recall = row["buy_recall"]
    sell_recall = row["sell_recall"]
    buy_precision = row["buy_precision"]
    sell_precision = row["sell_precision"]
    buy_accuracy = row["buy_accuracy"]
    sell_accuracy = row["sell_accuracy"]
    buy_f1 = row["buy_f1"]
    sell_f1 = row["sell_f1"]

    row["balanced_recall"] = float(min(buy_recall, sell_recall)) if np.isfinite(buy_recall) and np.isfinite(sell_recall) else float("nan")
    row["balanced_precision"] = float(min(buy_precision, sell_precision)) if np.isfinite(buy_precision) and np.isfinite(sell_precision) else float("nan")
    row["balanced_accuracy"] = float(np.mean([buy_accuracy, sell_accuracy])) if np.isfinite(buy_accuracy) and np.isfinite(sell_accuracy) else float("nan")
    if np.isfinite(buy_f1) and np.isfinite(sell_f1) and buy_f1 >= 0 and sell_f1 >= 0:
        row["balanced_f1"] = float(math.sqrt(buy_f1 * sell_f1))
    else:
        row["balanced_f1"] = float("nan")

    return row, logs


def _grid_worker_init(
    pred_df: pd.DataFrame,
    buy_scores: np.ndarray,
    sell_scores: np.ndarray,
    buy_labels: Optional[np.ndarray],
    sell_labels: Optional[np.ndarray],
    simulate_fn: Callable[..., Tuple[pd.DataFrame, Any]],
    experiment_buy_below: Optional[float] = None,
) -> None:
    global _GRID_SEARCH_WORKER_STATE
    _set_experiment_buy_low_cutoff(experiment_buy_below)
    _GRID_SEARCH_WORKER_STATE = {
        "pred_df": pred_df,
        "buy_scores": buy_scores,
        "sell_scores": sell_scores,
        "buy_labels": buy_labels,
        "sell_labels": sell_labels,
        "simulate_fn": simulate_fn,
        "experiment_buy_below": experiment_buy_below,
    }


def _grid_worker_task(args: Tuple[int, float, float, Optional[float], Optional[float], Optional[float]]) -> Tuple[int, Optional[Dict[str, float]], List[str]]:
    idx, buy_thresh, sell_quantile, tp_w, hz_w, rl_w = args
    state = _GRID_SEARCH_WORKER_STATE
    _set_experiment_buy_low_cutoff(state.get("experiment_buy_below"))
    row, logs = _evaluate_grid_combo(
        buy_thresh,
        sell_quantile,
        pred_df=state["pred_df"],
        simulate_fn=state["simulate_fn"],
        buy_scores=state["buy_scores"],
        sell_scores=state["sell_scores"],
        buy_labels=state["buy_labels"],
        sell_labels=state["sell_labels"],
        tp_weight=tp_w,
        hazard_weight=hz_w,
        rl_weight=rl_w,
    )
    return idx, row, logs


def _df_to_records(df: pd.DataFrame) -> List[Dict[str, Any]]:
    if df is None or df.empty:
        return []
    out_records: List[Dict[str, Any]] = []
    for rec in df.to_dict(orient="records"):
        clean = {}
        for k, v in rec.items():
            if isinstance(v, pd.Timestamp):
                clean[k] = v.isoformat()
            elif isinstance(v, (np.floating, np.integer)):
                clean[k] = float(v)
            elif isinstance(v, (np.bool_, bool)):
                clean[k] = bool(v)
            else:
                clean[k] = v
        out_records.append(clean)
    return out_records


def _frame_with_features(
    frame: pd.DataFrame,
    buy_features: np.ndarray,
    sell_features: np.ndarray,
    buy_names: List[str],
    sell_names: List[str],
) -> List[Dict[str, Any]]:
    records: List[Dict[str, Any]] = []
    for i, rec in enumerate(frame.to_dict(orient="records")):
        clean: Dict[str, Any] = {}
        for k, v in rec.items():
            if isinstance(v, pd.Timestamp):
                clean[k] = v.isoformat()
            elif isinstance(v, (np.floating, np.integer)):
                clean[k] = float(v)
            elif isinstance(v, (np.bool_, bool)):
                clean[k] = bool(v)
            else:
                clean[k] = v
        if 0 <= i < buy_features.shape[0]:
            clean["buy_features"] = {n: float(v) for n, v in zip(buy_names, buy_features[i].tolist())}
        if 0 <= i < sell_features.shape[0]:
            clean["sell_features"] = {n: float(v) for n, v in zip(sell_names, sell_features[i].tolist())}
        records.append(clean)
    return records


def grid_search(
    buy: Predictions,
    sell: Predictions,
    pred_df: pd.DataFrame,
    buy_quantiles: Iterable[float] | None = None,
    sell_quantiles: Iterable[float] | None = None,
    progress_fn: Optional[Callable[[int, int], None]] = None,
    *,
    simulate_fn: Callable[..., Tuple[pd.DataFrame, Any]] = _simulate_trades,
    allow_relax: bool = True,
    use_absolute_levels: bool = False,
    max_workers: Optional[int] = None,
    tp_weights: Iterable[float] | None = None,
    hazard_weights: Iterable[float] | None = None,
    rl_weights: Iterable[float] | None = None,
    stacked: bool = False,
) -> Tuple[Dict[str, float], pd.DataFrame]:
    if buy_quantiles is None:
        buy_quantiles = np.linspace(0.80, 0.99, 10)
    if sell_quantiles is None:
        sell_quantiles = np.linspace(0.40, 0.99, 12)

    buy_quantiles = list(buy_quantiles)
    sell_quantiles = list(sell_quantiles)

    buy_conf = np.asarray(buy.confidence, dtype=np.float32)
    sell_conf = np.asarray(sell.confidence, dtype=np.float32)
    sell_tp_conf = np.asarray(sell.extras.get("tp_prob", np.zeros_like(sell_conf)), dtype=np.float32) if sell.extras else np.zeros_like(sell_conf)
    if sell.extras and "hazard_prob" in sell.extras:
        sell_hz_conf = np.asarray(sell.extras["hazard_prob"], dtype=np.float32)
    elif sell.extras and "hazard_probs" in sell.extras:
        hz = np.asarray(sell.extras["hazard_probs"], dtype=np.float32)
        if hz.ndim == 2 and hz.shape[1] >= 1:
            sell_hz_conf = (1.0 - hz[:, 0]).astype(np.float32)
        else:
            sell_hz_conf = np.zeros_like(sell_conf)
    else:
        sell_hz_conf = np.zeros_like(sell_conf)

    buy_labels, _ = _extract_buy_labels(buy)
    sell_labels, _ = _extract_sell_labels(sell)

    buy_thresholds = [float(np.quantile(buy_conf, float(q))) for q in buy_quantiles]
    if use_absolute_levels:
        fallback_buy_levels = [0.40, 0.50, 0.60, 0.70, 0.80, 0.85, 0.90]
        if buy_thresholds and min(buy_thresholds) > min(fallback_buy_levels):
            print(
                c(
                    f"ℹ️  Buy confidences tightly clustered (min quantile {min(buy_thresholds):.4f}); adding absolute thresholds down to {min(fallback_buy_levels):.2f}.",
                    CYAN,
                )
            )
        buy_thresholds = sorted({float(np.clip(val, 0.0, 1.0)) for val in (buy_thresholds + fallback_buy_levels)})

    # Combine threshold pairs and TP/Hazard/RL weights.
    # If no weights provided, we do NOT add defaults; the user or caller must supply them explicitly.
    def _ensure_list(seq: Iterable[float] | None) -> List[Optional[float]]:
        if seq is None:
            return []
        return list(seq)

    tp_weights = _ensure_list(tp_weights)
    hazard_weights = _ensure_list(hazard_weights)
    rl_weights = _ensure_list(rl_weights)

    if not tp_weights and not hazard_weights and not rl_weights:
        print(c("⚠️  No TP/Hazard/RL weight grid provided; skipping weight sweep.", YELLOW))
        tp_weights = [None]
        hazard_weights = [None]
        rl_weights = [None]
    else:
        tp_weights = tp_weights or [None]
        hazard_weights = hazard_weights or [None]
        rl_weights = rl_weights or [None]

    threshold_pairs: List[Tuple[int, float, float, Optional[float], Optional[float], Optional[float]]] = []
    idx = 0
    for buy_thresh, sell_q, tp_w, hz_w, rl_w in product(buy_thresholds, sell_quantiles, tp_weights, hazard_weights, rl_weights):
        threshold_pairs.append((idx, buy_thresh, float(sell_q), tp_w, hz_w, rl_w))
        idx += 1

    combo_count = len(threshold_pairs)
    total = max(1, combo_count)
    processed = 0
    rows: List[Dict[str, float]] = []

    def _emit_logs(messages: List[str]) -> None:
        for message in messages:
            print(message)

    desired_workers = max_workers
    if desired_workers is None or desired_workers == 0:
        cpu = os.cpu_count() or 1
        desired_workers = min(GRID_MAX_DEFAULT_WORKERS, cpu)
    desired_workers = max(1, int(desired_workers))
    if combo_count > 0:
        desired_workers = min(desired_workers, combo_count)

    use_parallel = desired_workers > 1 and combo_count >= GRID_PARALLEL_MIN_COMBOS

    parallel_error: Optional[BaseException] = None
    context, start_method = _grid_context()
    global _GRID_SEARCH_WORKER_STATE
    shared_state = {
        "pred_df": pred_df,
        "buy_scores": buy_conf,
        "sell_scores": sell_conf,
        "buy_labels": buy_labels,
        "sell_labels": sell_labels,
        "simulate_fn": simulate_fn,
        "experiment_buy_below": _EXPERIMENT_BUY_LOW_CONF_ACTIVE,
    }
    _GRID_SEARCH_WORKER_STATE = shared_state

    if use_parallel:
        try:
            initializer = None
            initargs: Tuple[Any, ...] = ()
            if start_method != "fork":
                initializer = _grid_worker_init
                initargs = (
                    pred_df,
                    buy_conf,
                    sell_conf,
                    buy_labels,
                    sell_labels,
                    simulate_fn,
                    _EXPERIMENT_BUY_LOW_CONF_ACTIVE,
                )
            with ProcessPoolExecutor(
                max_workers=desired_workers,
                mp_context=context,
                initializer=initializer,
                initargs=initargs,
            ) as executor:
                futures = [executor.submit(_grid_worker_task, pair) for pair in threshold_pairs]
                for future in as_completed(futures):
                    _, row, logs = future.result()
                    if row is not None:
                        rows.append(row)
                    _emit_logs(logs)
                    processed += 1
                    if progress_fn is not None:
                        progress_fn(processed, total)
        except Exception as exc:  # noqa: BLE001
            parallel_error = exc
            rows.clear()
            processed = 0
            print(c(f"⚠️  Parallel grid search failed ({exc}); retrying serial evaluation.", YELLOW))
            if progress_fn is not None:
                progress_fn(processed, total)

    if not use_parallel or parallel_error is not None:
        for idx, buy_thresh, sell_quantile, tp_w, hz_w, rl_w in threshold_pairs:
            row, logs = _evaluate_grid_combo(
                buy_thresh,
                sell_quantile,
                pred_df=pred_df,
                simulate_fn=simulate_fn,
                buy_scores=buy_conf,
                sell_scores=sell_conf,
                buy_labels=buy_labels,
                sell_labels=sell_labels,
                tp_weight=tp_w,
                hazard_weight=hz_w,
                rl_weight=rl_w,
            )
            if row is not None:
                rows.append(row)
            _emit_logs(logs)
            processed += 1
            if progress_fn is not None:
                progress_fn(processed, total)

    best_record: Optional[Dict[str, float]] = None
    for row in rows:
        if (
            best_record is None
            or row["total_roi"] > best_record["total_roi"]
            or (
                math.isclose(row["total_roi"], best_record["total_roi"], rel_tol=1e-9, abs_tol=1e-9)
                and row["trimmed_mean_roi"] > best_record["trimmed_mean_roi"]
            )
        ):
            best_record = row

    if not rows:
        if allow_relax:
            relaxed_buy = np.linspace(0.40, 0.95, 12)
            relaxed_sell = np.linspace(0.20, 0.90, 12)
            print(
                c(
                    "⚠️  No trades found with default quantiles; relaxing thresholds (buy ≥ 40th percentile, sell ≥ 20th).",
                    YELLOW,
                )
            )
            return grid_search(
                buy,
                sell,
                pred_df,
                relaxed_buy,
                relaxed_sell,
                progress_fn,
                simulate_fn=simulate_fn,
                allow_relax=False,
                use_absolute_levels=use_absolute_levels,
                max_workers=max_workers,
                tp_weights=tp_weights,
                hazard_weights=hazard_weights,
                rl_weights=rl_weights,
            )
        else:
            print(c("    ↳ Relaxed quantiles also produced zero trades across all combinations.", YELLOW))
        columns = [
            "buy_quantile",
            "sell_quantile",
            "buy_threshold",
            "sell_threshold",
            "trades",
            "total_roi",
            "mean_roi",
            "trimmed_mean_roi",
            "median_roi",
            "positive_rate",
            "avg_hold_minutes",
            "avg_win_hold_minutes",
            "avg_loss_hold_minutes",
            "buy_recall",
            "buy_precision",
            "buy_accuracy",
            "buy_specificity",
            "buy_f1",
            "buy_base_rate",
            "buy_pred_rate",
            "buy_brier",
            "buy_ks",
            "sell_recall",
            "sell_precision",
            "sell_accuracy",
            "sell_specificity",
            "sell_f1",
            "sell_base_rate",
            "sell_pred_rate",
            "balanced_recall",
            "balanced_precision",
            "balanced_accuracy",
            "balanced_f1",
        ]
        return {}, pd.DataFrame(columns=columns)

    grid_df = (
        pd.DataFrame(rows)
        .sort_values(["total_roi", "trimmed_mean_roi"], ascending=[False, False])
        .reset_index(drop=True)
    )
    if best_record is None and not grid_df.empty:
        best_record = grid_df.iloc[0].to_dict()
    best_record = best_record or {}
    return best_record, grid_df


def _build_buy_threshold_specs(
    buy_conf: np.ndarray,
    *,
    override: Optional[float] = None,
    use_absolute_levels: bool = False,
) -> List[Tuple[float, Optional[float]]]:
    specs: List[Tuple[float, Optional[float]]] = []
    if override is not None:
        validated = _validate_threshold("Buy", float(override), buy_conf, "CLI override")
        if validated is not None:
            return [(float(validated), None)]

    buy_quantiles = np.linspace(0.80, 0.99, 10)
    thresholds = [float(np.quantile(buy_conf, float(q))) for q in buy_quantiles]
    specs.extend((thr, float(q)) for thr, q in zip(thresholds, buy_quantiles))

    if use_absolute_levels:
        fallback_levels = [0.40, 0.50, 0.60, 0.70, 0.80, 0.85, 0.90]
        specs.extend((float(np.clip(level, 0.0, 1.0)), None) for level in fallback_levels)

    seen: set[float] = set()
    deduped: List[Tuple[float, Optional[float]]] = []
    for thr, quant in specs:
        key = round(thr, 6)
        if key in seen:
            continue
        seen.add(key)
        deduped.append((thr, quant))
    return deduped


def _take_profit_grid_search(
    pred_df: pd.DataFrame,
    *,
    buy_aligned: Predictions,
    buy_specs: List[Tuple[float, Optional[float]]],
    tp_candidates: List[float],
    sl_candidates: List[float],
    progress_fn: Optional[Callable[[int, int], None]] = None,
    extra_buy_below: Optional[float] = None,
) -> Tuple[Dict[str, Any], pd.DataFrame, pd.DataFrame]:
    if not tp_candidates or not buy_specs or not sl_candidates:
        return {}, pd.DataFrame(), pd.DataFrame()

    def _score(row: Dict[str, Any]) -> Tuple[float, float, float]:
        def _finite(val: float) -> float:
            return float(val) if np.isfinite(val) else float("-inf")

        return (
            _finite(row.get("total_roi", float("nan"))),
            _finite(row.get("profit_factor", float("nan"))),
            _finite(row.get("trimmed_mean_roi", float("nan"))),
        )

    grid_rows: List[Dict[str, Any]] = []
    best_row: Optional[Dict[str, Any]] = None
    best_trades = pd.DataFrame()
    best_score = (float("-inf"), float("-inf"), float("-inf"))

    total = max(1, len(buy_specs) * len(tp_candidates) * len(sl_candidates))
    processed = 0

    for buy_thr, buy_quant in buy_specs:
        for tp_pct in tp_candidates:
            for sl_pct in sl_candidates:
                sl_arg = None if sl_pct <= 0 else sl_pct
                trades, _ = _simulate_take_profit_trades(
                    pred_df,
                    buy_thr,
                    tp_pct,
                    extra_buy_below=extra_buy_below,
                    stop_loss_pct=sl_arg,
                )
                summary = summarize_trades(
                    trades,
                    buy_aligned=buy_aligned,
                    buy_threshold=buy_thr,
                    sell_aligned=None,
                    sell_threshold=None,
                )
                row = {
                    "buy_quantile": buy_quant,
                    "buy_threshold": float(buy_thr),
                    "take_profit_pct": float(tp_pct),
                    "take_loss_pct": float(sl_pct),
                    "trades": summary.get("trades", 0),
                    "total_roi": summary.get("total_profit", float("nan")),
                    "mean_roi": summary.get("raw_mean", float("nan")),
                    "winsor_mean_roi": summary.get("winsor_mean", float("nan")),
                    "trimmed_mean_roi": summary.get("trimmed_mean", float("nan")),
                    "median_roi": summary.get("median", float("nan")),
                    "win_rate": summary.get("win_rate", float("nan")),
                    "profit_factor": summary.get("profit_factor", float("nan")),
                    "avg_hold_minutes": summary.get("avg_hold_minutes", float("nan")),
                    "avg_win_hold_minutes": summary.get("avg_win_hold_minutes", float("nan")),
                    "avg_loss_hold_minutes": summary.get("avg_loss_hold_minutes", float("nan")),
                    "exposure_pct": summary.get("exposure_pct", float("nan")),
                }
                grid_rows.append(row)

                score = _score(row)
                if score > best_score:
                    best_score = score
                    best_row = row
                    best_trades = trades

                processed += 1
                if progress_fn is not None:
                    progress_fn(processed, total)

    grid_df = pd.DataFrame(grid_rows)
    if best_row is None:
        best_row = {}
    return best_row, grid_df, best_trades


def select_balanced_threshold(
    grid: pd.DataFrame,
    *,
    min_avg_win_hold_minutes: float = 100.0,
) -> Optional[Dict[str, Any]]:
    if grid.empty or "total_roi" not in grid.columns:
        return None

    df = grid.copy()
    if "avg_win_hold_minutes" not in df.columns:
        df = df.assign(avg_win_hold_minutes=np.nan)

    df = df.replace({np.inf: np.nan, -np.inf: np.nan})
    df = df[np.isfinite(df["total_roi"])]
    if df.empty:
        return None

    avg_win_hold = df["avg_win_hold_minutes"].fillna(-np.inf)
    target = df[avg_win_hold > min_avg_win_hold_minutes]
    if target.empty:
        return None

    ordered = target.sort_values(
        by=["total_roi", "avg_win_hold_minutes"],
        ascending=[False, False],
        kind="mergesort",
    )
    return ordered.iloc[0].to_dict()


def _winsor_mean_for_threshold(pred_df: pd.DataFrame, buy_threshold: float, sell_threshold: float) -> float:
    trades, _ = _simulate_trades(pred_df, buy_threshold, sell_threshold)
    if trades.empty:
        return float("nan")
    returns = trades["net_return"].to_numpy(dtype=np.float32)
    if returns.size == 0:
        return float("nan")
    winsor = winsorize(returns, pct=1.0)
    return float(np.nanmean(winsor)) if winsor.size else float("nan")


def _serialize_adaptive_report(report: Optional[Dict[str, Any]]) -> Optional[Dict[str, Any]]:
    if not report:
        return None
    payload = {
        "config": report.get("config"),
        "segments": report.get("segments"),
        "aggregate": report.get("aggregate"),
        "adaptive_summary": report.get("adaptive_summary"),
        "static_summary": report.get("static_summary"),
        "threshold_range": report.get("threshold_range"),
    }


def _format_comparison_line(
    label: str,
    adaptive_val: float,
    static_val: float,
    *,
    suffix: str = "%",
    higher_is_better: bool = True,
    penalty_high: Optional[float] = None,
    compare_fn: Optional[Callable[[float], float]] = None,
) -> Tuple[str, Optional[str]]:
    def _fmt(val: float) -> str:
        if suffix == "%":
            return f"{val:.3f}%" if np.isfinite(val) else "nan"
        return f"{val:.3f}" if np.isfinite(val) else "nan"

    def _to_float(val: Any) -> float:
        if val is None:
            return float("nan")
        try:
            return float(val)
        except Exception:  # noqa: BLE001
            return float("nan")

    adaptive_val = _to_float(adaptive_val)
    static_val = _to_float(static_val)
    adaptive_cmp = compare_fn(adaptive_val) if compare_fn and np.isfinite(adaptive_val) else adaptive_val
    static_cmp = compare_fn(static_val) if compare_fn and np.isfinite(static_val) else static_val

    if not np.isfinite(adaptive_val) and not np.isfinite(static_val):
        return f"  • {label}: insufficient data", None
    winner = None
    if np.isfinite(adaptive_cmp) and np.isfinite(static_cmp):
        if higher_is_better and adaptive_cmp > static_cmp:
            winner = "adaptive"
        elif not higher_is_better and adaptive_cmp < static_cmp:
            winner = "adaptive"
        elif adaptive_cmp == static_cmp:
            winner = None
        else:
            winner = "static"
    elif np.isfinite(adaptive_cmp):
        winner = "adaptive"
    elif np.isfinite(static_cmp):
        winner = "static"

    adapt_str = _fmt(adaptive_val)
    static_str = _fmt(static_val)
    adaptive_penalty = bool(penalty_high is not None and np.isfinite(adaptive_val) and adaptive_val > penalty_high)
    static_penalty = bool(penalty_high is not None and np.isfinite(static_val) and static_val > penalty_high)

    if adaptive_penalty:
        adapt_str = c(adapt_str, RED)
    elif winner == "adaptive":
        adapt_str = c(adapt_str, GREEN)
    elif winner == "static":
        adapt_str = c(adapt_str, RED)
    else:
        adapt_str = c(adapt_str, YELLOW)

    if static_penalty:
        static_str = c(static_str, RED)
    elif winner == "static":
        static_str = c(static_str, GREEN)
    elif winner == "adaptive":
        static_str = c(static_str, RED)
    else:
        static_str = c(static_str, YELLOW)

    if winner == "adaptive":
        verdict_str = c("adaptive", GREEN)
    elif winner == "static":
        verdict_str = c("static", YELLOW)
    else:
        verdict_str = c("tie", CYAN)
    line = f"  • {label}: Adaptive {adapt_str} vs Static {static_str} → {verdict_str}"
    return line, winner


def print_adaptive_vs_static_comparison(
    static_summary: Dict[str, float],
    adaptive_summary: Dict[str, float],
    adaptive_classification: Optional[Dict[str, Dict[str, float]]],
    static_classification: Optional[Dict[str, Dict[str, float]]],
    threshold_range: Optional[Dict[str, Dict[str, float]]],
    gating_results: Optional[List[Dict[str, Any]]] = None,
) -> None:
    print(header("Adaptive vs Static Comparison"))
    comparisons = [
        ("Total profit", adaptive_summary.get("total_profit", float("nan")), static_summary.get("total_profit", float("nan")), True, "%", None, None),
        ("Mean ROI", adaptive_summary.get("raw_mean", float("nan")), static_summary.get("raw_mean", float("nan")), True, "%", None, None),
        ("Median ROI", adaptive_summary.get("median", float("nan")), static_summary.get("median", float("nan")), True, "%", None, None),
        ("Win rate", adaptive_summary.get("win_rate", float("nan")) * 100.0, static_summary.get("win_rate", float("nan")) * 100.0, True, "%", None, None),
        ("Profit factor", adaptive_summary.get("profit_factor", float("nan")), static_summary.get("profit_factor", float("nan")), True, "", None, None),
        ("Stress profit factor", adaptive_summary.get("stress_profit_factor", float("nan")), static_summary.get("stress_profit_factor", float("nan")), True, "", None, None),
        ("Max drawdown", adaptive_summary.get("max_drawdown", float("nan")), static_summary.get("max_drawdown", float("nan")), False, "%", None, abs),
        ("Exposure", adaptive_summary.get("exposure_pct", float("nan")) * 100.0, static_summary.get("exposure_pct", float("nan")) * 100.0, True, "%", None, None),
        ("Trades", adaptive_summary.get("trades", float("nan")), static_summary.get("trades", float("nan")), True, "", None, None),
        ("Compounded ROI", adaptive_summary.get("compounded_raw", float("nan")), static_summary.get("compounded_raw", float("nan")), True, "%", None, None),
        ("Winsorized ROI", adaptive_summary.get("winsor_mean", float("nan")), static_summary.get("winsor_mean", float("nan")), True, "%", None, None),
        ("Trimmed ROI", adaptive_summary.get("trimmed_mean", float("nan")), static_summary.get("trimmed_mean", float("nan")), True, "%", None, None),
        ("Median hold", adaptive_summary.get("hold_median_minutes", float("nan")), static_summary.get("hold_median_minutes", float("nan")), True, " min", 700.0, None),
        ("Avg gap", adaptive_summary.get("avg_interval_minutes", float("nan")), static_summary.get("avg_interval_minutes", float("nan")), False, " min", None, None),
        ("Bootstrap CI width", adaptive_summary.get("boot_mean_roi_high", float("nan")) - adaptive_summary.get("boot_mean_roi_low", float("nan")), static_summary.get("boot_mean_roi_high", float("nan")) - static_summary.get("boot_mean_roi_low", float("nan")), False, "%", None, None),
    ]
    wins = {"adaptive": 0, "static": 0}
    win_labels = {"adaptive": [], "static": []}
    for label, adapt_val, static_val, higher, suff, penalty, cmp_fn in comparisons:
        line, winner = _format_comparison_line(
            label,
            adapt_val,
            static_val,
            suffix=suff,
            higher_is_better=higher,
            penalty_high=penalty,
            compare_fn=cmp_fn,
        )
        print(line)
        if winner in wins:
            wins[winner] += 1
            win_labels[winner].append(label)

    adaptive_buy_metrics = adaptive_classification.get("buy") if adaptive_classification else None
    adaptive_sell_metrics = adaptive_classification.get("sell") if adaptive_classification else None
    static_buy_metrics = static_classification.get("buy") if static_classification else None
    static_sell_metrics = static_classification.get("sell") if static_classification else None
    if adaptive_buy_metrics or static_buy_metrics:
        line, winner = _format_comparison_line(
            "Buy recall",
            (adaptive_buy_metrics or {}).get("recall", float("nan")) * 100.0,
            (static_buy_metrics or {}).get("recall", float("nan")) * 100.0,
            suffix="%",
        )
        print(line)
        if winner in wins:
            wins[winner] += 1
            win_labels[winner].append("Buy recall")
    if adaptive_sell_metrics or static_sell_metrics:
        line, winner = _format_comparison_line(
            "Sell recall",
            (adaptive_sell_metrics or {}).get("recall", float("nan")) * 100.0,
            (static_sell_metrics or {}).get("recall", float("nan")) * 100.0,
            suffix="%",
        )
        print(line)
        if winner in wins:
            wins[winner] += 1
            win_labels[winner].append("Sell recall")

    if threshold_range:
        buy_range = threshold_range.get("buy", {})
        sell_range = threshold_range.get("sell", {})
        print(
            "  • Adaptive threshold span: buy {bmin:.4f}→{bmax:.4f} (median {bmed:.4f}) | "
            "sell {smin:.4f}→{smax:.4f} (median {smed:.4f})".format(
                bmin=buy_range.get("min", float("nan")),
                bmax=buy_range.get("max", float("nan")),
                bmed=buy_range.get("median", float("nan")),
                smin=sell_range.get("min", float("nan")),
                smax=sell_range.get("max", float("nan")),
                smed=sell_range.get("median", float("nan")),
            )
        )

    if gating_results:
        print("  • Static gating checks:")
        for item in gating_results:
            label = item.get("name") or item.get("label", "criterion")
            status = item.get("status", "UNKNOWN").upper()
            color = GREEN if status == "PASS" else RED if status == "FAIL" else YELLOW
            detail = item.get("detail")
            detail_suffix = f" — {detail}" if detail else ""
            print(f"    - {label}: {c(status, color)}{detail_suffix}")

    adaptive_wins = wins.get("adaptive", 0)
    static_wins = wins.get("static", 0)
    if win_labels["adaptive"]:
        ordered = list(dict.fromkeys(win_labels["adaptive"]))
        print(
            "  • Adaptive better on: "
            + ", ".join(c(name, GREEN) for name in ordered)
        )
    if win_labels["static"]:
        ordered = list(dict.fromkeys(win_labels["static"]))
        print(
            "  • Static better on: "
            + ", ".join(c(name, YELLOW) for name in ordered)
        )

    if adaptive_wins > static_wins:
        verdict = c(
            f"Adaptive leads in {adaptive_wins} of {adaptive_wins + static_wins} tracked metrics.",
            GREEN,
        )
    elif static_wins > adaptive_wins:
        verdict = c(
            f"Static leads in {static_wins} of {adaptive_wins + static_wins} tracked metrics.",
            YELLOW,
        )
    else:
        verdict = c("Both approaches tie on the tracked metrics.", CYAN)
    print(f"  • {verdict}")


def run_feature_zero_scan(
    *,
    args: argparse.Namespace,
    device: torch.device,
    batch_size: int,
    buy_preds: Predictions,
    sell_preds: Predictions,
    buy_model: Optional[torch.nn.Module],
    sell_model: Optional[torch.nn.Module],
    buy_threshold: float,
    sell_threshold: float,
    base_summary: Dict[str, Any],
    progress_fn: Optional[Callable[[float, str], None]] = None,
    dtype: torch.dtype = torch.float32,
) -> Optional[Dict[str, Any]]:
    if buy_model is None or sell_model is None:
        print(c("⚠️  Feature zero scan requested but model references are unavailable.", YELLOW))
        return None

    base_buy, base_sell = align_buy_sell(buy_preds, sell_preds)
    feature_pool: List[FeatureDescriptor] = []
    for mode, pred in (("buy", base_buy), ("sell", base_sell)):
        names = _feature_names_for_mode(mode, pred)
        feature_pool.extend(FeatureDescriptor(mode=mode, name=name, index=idx) for idx, name in enumerate(names))

    if not feature_pool:
        print(c("⚠️  Unable to enumerate model features for zero scan.", YELLOW))
        return None

    requested = max(1, int(args.feature_zero_count)) if getattr(args, "feature_zero_count", None) is not None else 1
    sample_size = min(requested, len(feature_pool))
    mode = getattr(args, "feature_zero_mode", "individual")
    if mode == "powerset":
        rng = random.Random(getattr(args, "feature_zero_seed", 0))
        sampled = rng.sample(feature_pool, sample_size)
    else:
        sampled = feature_pool[:sample_size]
    if not sampled:
        print(c("⚠️  Feature zero scan could not sample any features.", YELLOW))
        return None

    combos: List[Tuple[FeatureDescriptor, ...]] = []
    if mode == "all":
        combos = [tuple(sampled)]
    elif mode == "individual":
        combos = [(feat,) for feat in sampled]
    else:
        max_combos = int(getattr(args, "feature_zero_max_combos", 2048))
        for r in range(1, len(sampled) + 1):
            for combo in combinations(sampled, r):
                combos.append(combo)
                if len(combos) >= max_combos:
                    break
            if len(combos) >= max_combos:
                break
        total_possible = sum(math.comb(len(sampled), r) for r in range(1, len(sampled) + 1))
        if len(combos) < total_possible:
            print(
                c(
                    f"⚠️  Powerset truncated at {len(combos):,} combos (limit {max_combos:,}); increase --feature-zero-max-combos for a deeper sweep.",
                    YELLOW,
                )
            )
    combo_total = len(combos)
    if combo_total == 0:
        print(c("⚠️  No feature combinations to evaluate.", YELLOW))
        return None

    local_stage: Optional[ProgressStage] = None

    def _progress(ratio: float, detail: str) -> None:
        if progress_fn is not None:
            progress_fn(ratio, detail)
        elif local_stage is not None:
            local_stage.update(ratio=max(0.0, min(1.0, ratio)), detail=detail)

    if progress_fn is None:
        local_stage = ProgressStage(1, 1, "Feature zero scan")
        local_stage.start(f"testing {combo_total} combos")

    base_total_profit = float(base_summary.get("total_profit", 0.0))
    base_trades = int(base_summary.get("trades", 0))
    base_win_rate = float(base_summary.get("win_rate", float("nan")))

    results: List[Dict[str, Any]] = []

    inference_lock = threading.Lock()

    def _evaluate_combo(combo: Tuple[FeatureDescriptor, ...]) -> Dict[str, Any]:
        zero_buy = [feat.index for feat in combo if feat.mode == "buy"]
        zero_sell = [feat.index for feat in combo if feat.mode == "sell"]
        combo_label = [f"{feat.mode[0].upper()}:{feat.name}" for feat in combo]
        try:
            buy_variant = _predict_with_zeroed_features(
                base_buy,
                buy_model,
                zero_buy,
                device,
                batch_size,
                inference_lock,
                dtype,
            ) if zero_buy else base_buy
            sell_variant = _predict_with_zeroed_features(
                base_sell,
                sell_model,
                zero_sell,
                device,
                batch_size,
                inference_lock,
                dtype,
            ) if zero_sell else base_sell
            aligned_buy, aligned_sell = align_buy_sell(buy_variant, sell_variant)
            combo_pred_df = _prepare_prediction_frame(aligned_buy, aligned_sell)
            combo_trades, _ = _simulate_trades(combo_pred_df, buy_threshold, sell_threshold)
            combo_summary = summarize_trades(
                combo_trades,
                buy_aligned=aligned_buy,
                buy_threshold=buy_threshold,
                sell_aligned=aligned_sell,
                sell_threshold=sell_threshold,
            )
            total_profit = float(combo_summary.get("total_profit", float("nan")))
            trades = int(combo_summary.get("trades", len(combo_trades)))
            win_rate = float(combo_summary.get("win_rate", float("nan")))
            delta = float(total_profit - base_total_profit) if np.isfinite(total_profit) else float("nan")
            return {
                "features": [
                    {
                        "mode": feat.mode,
                        "name": feat.name,
                        "index": feat.index,
                    }
                    for feat in combo
                ],
                "combo_labels": combo_label,
                "total_profit": total_profit,
                "delta": delta,
                "trades": trades,
                "win_rate": win_rate,
                "summary": combo_summary,
            }
        except Exception as exc:  # noqa: BLE001
            return {
                "features": [
                    {
                        "mode": feat.mode,
                        "name": feat.name,
                        "index": feat.index,
                    }
                    for feat in combo
                ],
                "combo_labels": combo_label,
                "error": str(exc),
                "total_profit": float("nan"),
                "delta": float("nan"),
                "trades": 0,
                "win_rate": float("nan"),
                "summary": None,
            }

    worker_count = max(1, int(getattr(args, "feature_zero_workers", 1)))
    if worker_count == 1 or combo_total == 1:
        for idx, combo in enumerate(combos, start=1):
            results.append(_evaluate_combo(combo))
            _progress(idx / combo_total, f"combo {idx}/{combo_total}")
    else:
        progress_lock = threading.Lock()
        completed = 0

        def _task(item: Tuple[int, Tuple[FeatureDescriptor, ...]]) -> Dict[str, Any]:
            nonlocal completed
            idx, combo = item
            result = _evaluate_combo(combo)
            with progress_lock:
                completed += 1
                _progress(completed / combo_total, f"combo {completed}/{combo_total}")
            return result

        iterable = list(enumerate(combos, start=1))
        with ThreadPoolExecutor(max_workers=worker_count) as executor:
            for result in executor.map(_task, iterable):
                results.append(result)

    if local_stage is not None:
        local_stage.end("complete")

    print(header("Feature Zero Scan"))
    base_rate_str = f"{base_win_rate * 100:.2f}%" if np.isfinite(base_win_rate) else "nan"
    print(
        f"  • Baseline total profit {base_total_profit:.3f}% across {base_trades} trades (win rate {base_rate_str})."
    )
    sample_labels = ", ".join(f"{feat.mode[0].upper()}:{feat.name}" for feat in sampled)
    print(f"  • Sampled features ({sample_size}/{len(feature_pool)} dims, seed {getattr(args, 'feature_zero_seed', 0)}): {sample_labels}")
    print(f"  • Evaluated {combo_total} zero-out combinations.")

    valid_results = [r for r in results if "error" not in r and np.isfinite(r.get("delta", float("nan")))]
    if valid_results:
        worst = sorted(valid_results, key=lambda r: r["delta"])[: min(5, len(valid_results))]
        best = sorted(valid_results, key=lambda r: r["delta"], reverse=True)[: min(5, len(valid_results))]
        print("    Worst drops:")
        for row in worst:
            print(
                "      - Δ{delta:+.3f}pp | total {total:.3f}% | trades {trades} | {labels}".format(
                    delta=row["delta"],
                    total=row["total_profit"],
                    trades=row["trades"],
                    labels=", ".join(row["combo_labels"]),
                )
            )
        print("    Best improvements:")
        for row in best:
            print(
                "      - Δ{delta:+.3f}pp | total {total:.3f}% | trades {trades} | {labels}".format(
                    delta=row["delta"],
                    total=row["total_profit"],
                    trades=row["trades"],
                    labels=", ".join(row["combo_labels"]),
                )
            )
        improving = [r for r in valid_results if r.get("delta", float("nan")) > 0 and r.get("summary")]
        if improving:
            print(header("Feature Removal Trade Summaries"))
            for row in improving:
                title = "Removed {} (Δ{:+.3f}pp)".format(
                    ", ".join(row["combo_labels"]),
                    row["delta"],
                )
                print_summary(row["summary"], buy_threshold, sell_threshold, title=title)
    error_count = len([r for r in results if "error" in r])
    if error_count:
        print(c(f"  • {error_count} combinations encountered errors; see JSON report for details.", YELLOW))

    serialized_sample = [
        {"mode": feat.mode, "name": feat.name, "index": feat.index}
        for feat in sampled
    ]
    report = {
        "baseline_total_profit": base_total_profit,
        "baseline_trades": base_trades,
        "baseline_win_rate": base_win_rate,
        "sampled_features": serialized_sample,
        "results": results,
        "combination_count": combo_total,
    }
    return report


def evaluate_threshold_stability(pred_df: pd.DataFrame, buy_threshold: float, sell_threshold: float) -> bool:
    base_mean = _winsor_mean_for_threshold(pred_df, buy_threshold, sell_threshold)
    if not np.isfinite(base_mean) or base_mean == 0.0:
        return False
    base_sign = np.sign(base_mean)
    for delta in (-0.02, 0.02):
        alt_buy = float(np.clip(buy_threshold + delta, 0.0, 1.0))
        alt_mean = _winsor_mean_for_threshold(pred_df, alt_buy, sell_threshold)
        if not np.isfinite(alt_mean) or np.sign(alt_mean) != base_sign:
            return False
    for delta in (-0.02, 0.02):
        alt_sell = float(np.clip(sell_threshold + delta, 0.0, 1.0))
        alt_mean = _winsor_mean_for_threshold(pred_df, buy_threshold, alt_sell)
        if not np.isfinite(alt_mean) or np.sign(alt_mean) != base_sign:
            return False
    return True


def evaluate_adaptive_gating(
    report: Optional[Dict[str, Any]],
    adaptive_classification: Optional[Dict[str, Dict[str, float]]],
) -> List[Dict[str, Any]]:
    if not report:
        return []
    segments = report.get("segments") or []
    summaries = [seg.get("adaptive_summary") for seg in segments if seg.get("adaptive_summary")]
    if not summaries:
        return []

    def _collect(key: str) -> np.ndarray:
        values: List[float] = []
        for summary in summaries:
            val = summary.get(key) if summary else None
            if val is None:
                continue
            try:
                val = float(val)
            except Exception:  # noqa: BLE001
                continue
            if math.isfinite(val):
                values.append(val)
        return np.array(values, dtype=np.float64)

    checks: List[Dict[str, Any]] = []

    def add_check(
        name: str,
        value: Optional[float],
        threshold: float,
        comparator: Callable[[float, float], bool],
        formatter: Callable[[float], str],
    ) -> None:
        if value is None or not math.isfinite(value):
            checks.append({"name": name, "status": "INFO", "detail": "insufficient data"})
            return
        status = "PASS" if comparator(value, threshold) else "FAIL"
        detail = f"value {formatter(value)} vs target {formatter(threshold)}"
        checks.append({"name": name, "status": status, "detail": detail})

    winsor_vals = _collect("winsor_mean")
    median_winsor = float(np.median(winsor_vals)) if winsor_vals.size else None
    add_check(
        "Median winsor mean ROI ≥ 0.30%",
        median_winsor,
        0.30,
        lambda v, t: v >= t,
        lambda v: format_number(v, suffix="%"),
    )

    pf_vals = _collect("profit_factor")
    median_pf = float(np.median(pf_vals)) if pf_vals.size else None
    add_check(
        "Median profit factor ≥ 1.30",
        median_pf,
        1.30,
        lambda v, t: v >= t,
        lambda v: format_number(v, precision=2),
    )

    worst_pf = float(np.min(pf_vals)) if pf_vals.size else None
    add_check(
        "Worst-slice profit factor ≥ 1.10",
        worst_pf,
        1.10,
        lambda v, t: v >= t,
        lambda v: format_number(v, precision=2),
    )

    dd_vals = _collect("max_drawdown")
    worst_dd = float(np.min(dd_vals)) if dd_vals.size else None
    add_check(
        "Worst-slice max drawdown ≥ -25%",
        worst_dd,
        -25.0,
        lambda v, t: v >= t,
        lambda v: format_number(v, suffix="%"),
    )

    buy_metrics = adaptive_classification.get("buy") if adaptive_classification else None
    sell_metrics = adaptive_classification.get("sell") if adaptive_classification else None
    buy_recall = (buy_metrics or {}).get("recall")
    sell_recall = (sell_metrics or {}).get("recall")
    add_check(
        "Median buy recall ≥ 25%",
        buy_recall,
        0.25,
        lambda v, t: v >= t,
        lambda v: format_percent(v),
    )
    add_check(
        "Median sell recall ≥ 25%",
        sell_recall,
        0.25,
        lambda v, t: v >= t,
        lambda v: format_percent(v),
    )

    buy_brier = (buy_metrics or {}).get("brier")
    add_check(
        "Median buy Brier ≤ 0.21",
        buy_brier,
        0.21,
        lambda v, t: v <= t,
        lambda v: format_number(v, precision=4),
    )

    buy_ks = (buy_metrics or {}).get("ks")
    add_check(
        "Median buy KS ≥ 0.45",
        buy_ks,
        0.45,
        lambda v, t: v >= t,
        lambda v: format_number(v, precision=3),
    )

    checks.append(
        {
            "name": "Threshold sensitivity stable (±0.02)",
            "status": "INFO",
            "detail": "not evaluated for adaptive schedule",
        }
    )
    checks.append(
        {
            "name": "Sell F1 improving vs prior run",
            "status": "INFO",
            "detail": "requires comparison to prior adaptive evaluation",
        }
    )
    return checks


def _print_gating_checks(title: str, checks: List[Dict[str, Any]]) -> None:
    if not checks:
        return
    print(header(title))
    for item in checks:
        name = item.get("name", "criterion")
        status = item.get("status", "INFO").upper()
        detail = item.get("detail")
        color = GREEN if status == "PASS" else RED if status == "FAIL" else YELLOW
        detail_str = f" (" + detail + ")" if detail else ""
        print(f"  • {name}: {c(status, color)}{detail_str}")


def aggregate_walk_forward_results(results: List[Dict[str, Any]]) -> Dict[str, float]:
    if not results:
        return {}

    def _collect(fn) -> np.ndarray:
        values: List[float] = []
        for res in results:
            try:
                val = fn(res)
            except Exception:  # noqa: BLE001
                val = float("nan")
            if val is None:
                continue
            if isinstance(val, pd.Series):
                continue
            try:
                val_float = float(val)
            except Exception:  # noqa: BLE001
                continue
            if math.isfinite(val_float):
                values.append(val_float)
        return np.array(values, dtype=np.float32)

    winsor_vals = _collect(lambda r: r.get("winsor_mean"))
    profit_vals = _collect(lambda r: r.get("profit_factor"))
    stress_vals = _collect(lambda r: r.get("stress_profit_factor"))
    drawdown_vals = _collect(lambda r: r.get("max_drawdown"))
    exposure_vals = _collect(lambda r: r.get("exposure_pct"))
    buy_recall_vals = _collect(lambda r: r.get("classification_metrics", {}).get("recall"))
    buy_precision_vals = _collect(lambda r: r.get("classification_metrics", {}).get("precision"))
    buy_f1_vals = _collect(lambda r: r.get("classification_metrics", {}).get("f1"))
    buy_brier_vals = _collect(lambda r: r.get("classification_metrics", {}).get("brier"))
    buy_ks_vals = _collect(lambda r: r.get("classification_metrics", {}).get("ks"))
    sell_recall_vals = _collect(lambda r: r.get("sell_classification_metrics", {}).get("recall"))
    sell_f1_vals = _collect(lambda r: r.get("sell_classification_metrics", {}).get("f1"))

    def _median(arr: np.ndarray) -> float:
        return float(np.median(arr)) if arr.size else float("nan")

    def _percentile(arr: np.ndarray, q: float) -> float:
        return float(np.percentile(arr, q)) if arr.size else float("nan")

    aggregates = {
        "slice_count": len(results),
        "median_winsor_mean": _median(winsor_vals),
        "median_profit_factor": _median(profit_vals),
        "median_stress_profit_factor": _median(stress_vals),
        "median_max_drawdown": _median(drawdown_vals),
        "median_exposure": _median(exposure_vals),
        "p10_winsor_mean": _percentile(winsor_vals, 10.0),
        "p90_winsor_mean": _percentile(winsor_vals, 90.0),
        "p10_profit_factor": _percentile(profit_vals, 10.0),
        "p90_profit_factor": _percentile(profit_vals, 90.0),
        "worst_profit_factor": float(np.min(profit_vals)) if profit_vals.size else float("nan"),
        "worst_max_drawdown": float(np.min(drawdown_vals)) if drawdown_vals.size else float("nan"),
        "median_buy_recall": _median(buy_recall_vals),
        "median_buy_precision": _median(buy_precision_vals),
        "median_buy_f1": _median(buy_f1_vals),
        "median_buy_brier": _median(buy_brier_vals),
        "median_buy_ks": _median(buy_ks_vals),
        "median_sell_recall": _median(sell_recall_vals),
        "median_sell_f1": _median(sell_f1_vals),
        "threshold_stability_pass": all(r.get("threshold_stable", False) for r in results),
    }

    return aggregates


def evaluate_walk_forward_gating(aggregates: Dict[str, float], results: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    checks: List[Dict[str, Any]] = []

    def _format_percent(value: float) -> str:
        return format_percent(value) if value is not None else "n/a"

    def _format_number_pct(value: float) -> str:
        return format_number(value, suffix="%")

    def _format_pf(value: float) -> str:
        return format_number(value, precision=2)

    def add_check(name: str, value: float, threshold: float, comparator: Callable[[float, float], bool], formatter: Callable[[float], str]) -> None:
        if value is None or not math.isfinite(value):
            checks.append({"name": name, "status": "FAIL", "detail": "value n/a"})
            return
        passed = comparator(value, threshold)
        status = "PASS" if passed else "FAIL"
        detail = f"value {formatter(value)} vs target {formatter(threshold)}"
        checks.append({"name": name, "status": status, "detail": detail})

    median_winsor = aggregates.get("median_winsor_mean")
    if median_winsor is not None:
        add_check("Median winsor mean ROI ≥ 0.30%", median_winsor, 0.30, lambda v, t: v >= t, _format_number_pct)

    median_pf = aggregates.get("median_profit_factor")
    if median_pf is not None:
        add_check("Median profit factor ≥ 1.30", median_pf, 1.30, lambda v, t: v >= t, _format_pf)

    worst_pf = aggregates.get("worst_profit_factor")
    if worst_pf is not None:
        add_check("Worst-slice profit factor ≥ 1.10", worst_pf, 1.10, lambda v, t: v >= t, _format_pf)

    worst_dd = aggregates.get("worst_max_drawdown")
    if worst_dd is not None:
        add_check("Worst-slice max drawdown ≥ -25%", worst_dd, -25.0, lambda v, t: v >= t, _format_number_pct)

    median_buy_recall = aggregates.get("median_buy_recall")
    if median_buy_recall is not None:
        add_check("Median buy recall ≥ 25%", median_buy_recall, 0.25, lambda v, t: v >= t, _format_percent)

    median_sell_recall = aggregates.get("median_sell_recall")
    if median_sell_recall is not None:
        add_check("Median sell recall ≥ 25%", median_sell_recall, 0.25, lambda v, t: v >= t, _format_percent)

    median_brier = aggregates.get("median_buy_brier")
    if median_brier is not None:
        add_check("Median buy Brier ≤ 0.21", median_brier, 0.21, lambda v, t: v <= t, lambda v: format_number(v, precision=4))

    median_ks = aggregates.get("median_buy_ks")
    if median_ks is not None:
        add_check("Median buy KS ≥ 0.45", median_ks, 0.45, lambda v, t: v >= t, lambda v: format_number(v, precision=3))

    stability_pass = aggregates.get("threshold_stability_pass")
    if stability_pass is not None:
        status = "PASS" if stability_pass else "FAIL"
        detail = "stable" if stability_pass else "unstable"
        checks.append({"name": "Threshold sensitivity stable (±0.02)", "status": status, "detail": detail})

    checks.append({
        "name": "Sell F1 improving vs prior run",
        "status": "INFO",
        "detail": "requires comparison to prior evaluation",
    })

    return checks


def print_walk_forward_report(
    results: List[Dict[str, Any]],
    aggregates: Dict[str, float],
    gating_checks: List[Dict[str, Any]],
) -> None:
    print(header("Walk-Forward Report"))
    if not results:
        print("  ⚠️  Not enough slices to compute walk-forward evaluation (need ≥2 periods).")
        return

    for res in results:
        train_label = res.get("walk_forward_train_period", "?")
        test_label = res.get("walk_forward_test_period", "?")
        buy_thr = res.get("buy_threshold_used", float("nan"))
        sell_thr = res.get("sell_threshold_used", float("nan"))
        print(f"  • Slice {test_label} (train {train_label})")
        print(
            "    - Thresholds: buy {bt:.4f} | sell {st:.4f}".format(
                bt=buy_thr,
                st=sell_thr,
            )
        )
        print(
            "    - Trades {trades} | winsor mean {winsor} | profit factor {pf} | stress PF {spf} | max DD {dd} | exposure {exp}".format(
                trades=res.get("trades", 0),
                winsor=format_number(res.get("winsor_mean", float("nan")), suffix="%"),
                pf=format_number(res.get("profit_factor", float("nan")), precision=2),
                spf=format_number(res.get("stress_profit_factor", float("nan")), precision=2),
                dd=format_number(res.get("max_drawdown", float("nan")), suffix="%", invert=True),
                exp=format_percent(res.get("exposure_pct", float("nan"))),
            )
        )
        buy_metrics = res.get("classification_metrics") or {}
        sell_metrics = res.get("sell_classification_metrics") or {}
        if buy_metrics:
            prec = buy_metrics.get("precision")
            rec = buy_metrics.get("recall")
            f1 = buy_metrics.get("f1")
            acc = buy_metrics.get("accuracy")
            brier = buy_metrics.get("brier")
            ks = buy_metrics.get("ks")
            print(
                "    - Buy metrics: precision {prec:.1f}% | recall {rec:.1f}% | F1 {f1:.1f}% | accuracy {acc:.1f}% | Brier {brier:.4f} | KS {ks:.3f}".format(
                    prec=prec * 100.0 if prec is not None else float("nan"),
                    rec=rec * 100.0 if rec is not None else float("nan"),
                    f1=f1 * 100.0 if f1 is not None else float("nan"),
                    acc=acc * 100.0 if acc is not None else float("nan"),
                    brier=brier if brier is not None else float("nan"),
                    ks=ks if ks is not None else float("nan"),
                )
            )
        if sell_metrics:
            sprec = sell_metrics.get("precision")
            srec = sell_metrics.get("recall")
            sf1 = sell_metrics.get("f1")
            sacc = sell_metrics.get("accuracy")
            print(
                "    - Sell metrics: precision {prec:.1f}% | recall {rec:.1f}% | F1 {f1:.1f}% | accuracy {acc:.1f}%".format(
                    prec=sprec * 100.0 if sprec is not None else float("nan"),
                    rec=srec * 100.0 if srec is not None else float("nan"),
                    f1=sf1 * 100.0 if sf1 is not None else float("nan"),
                    acc=sacc * 100.0 if sacc is not None else float("nan"),
                )
            )
        stability = res.get("threshold_stable")
        stability_str = "stable" if stability else "⚠️ unstable"
        print(f"    - Threshold sensitivity: {stability_str}")

    if aggregates:
        print(header("Walk-Forward Aggregates"))
        print(
            "  • Median winsor mean ROI: {val}".format(
                val=format_number(aggregates.get("median_winsor_mean", float("nan")), suffix="%"),
            )
        )
        print(
            "  • Median profit factor: {val}".format(
                val=format_number(aggregates.get("median_profit_factor", float("nan")), precision=2),
            )
        )
        print(
            "  • Median stress profit factor (+0.20% fees): {val}".format(
                val=format_number(aggregates.get("median_stress_profit_factor", float("nan")), precision=2),
            )
        )
        print(
            "  • Median exposure: {val}".format(
                val=format_percent(aggregates.get("median_exposure", float("nan"))),
            )
        )
        print(
            "  • P10/P90 winsor mean ROI: {p10} → {p90}".format(
                p10=format_number(aggregates.get("p10_winsor_mean", float("nan")), suffix="%"),
                p90=format_number(aggregates.get("p90_winsor_mean", float("nan")), suffix="%"),
            )
        )
        print(
            "  • P10/P90 profit factor: {p10} → {p90}".format(
                p10=format_number(aggregates.get("p10_profit_factor", float("nan")), precision=2),
                p90=format_number(aggregates.get("p90_profit_factor", float("nan")), precision=2),
            )
        )
        print(
            "  • Worst-slice profit factor: {val}".format(
                val=format_number(aggregates.get("worst_profit_factor", float("nan")), precision=2),
            )
        )
        print(
            "  • Worst-slice max drawdown: {val}".format(
                val=format_number(aggregates.get("worst_max_drawdown", float("nan")), suffix="%", invert=True),
            )
        )
        print(
            "  • Median buy recall: {val}".format(
                val=format_percent(aggregates.get("median_buy_recall", float("nan"))),
            )
        )
        print(
            "  • Median sell recall: {val}".format(
                val=format_percent(aggregates.get("median_sell_recall", float("nan"))),
            )
        )
        print(
            "  • Median buy Brier: {val}".format(
                val=format_number(aggregates.get("median_buy_brier", float("nan")), precision=4),
            )
        )
        print(
            "  • Median buy KS: {val}".format(
                val=format_number(aggregates.get("median_buy_ks", float("nan")), precision=3),
            )
        )
        stability_pass = aggregates.get("threshold_stability_pass")
        print(
            "  • Threshold stability across slices: {status}".format(
                status="stable" if stability_pass else "⚠️ unstable",
            )
        )

    if gating_checks:
        print(header("Walk-Forward Gating Checks"))
        for check in gating_checks:
            status = check.get("status", "INFO")
            detail = check.get("detail", "")
            print(f"  • {status} {check['name']} ({detail})")


def conduct_walk_forward(
    pred_df: pd.DataFrame,
    buy_aligned: Predictions,
    sell_aligned: Predictions,
    *,
    freq: str = "M",
    max_workers: Optional[int] = None,
    exit_weights: Optional[List[float]] = None,
    rl_weights: Optional[List[float]] = None,
) -> Tuple[List[Dict[str, Any]], Dict[str, float], List[Dict[str, Any]]]:
    if pred_df.empty:
        return [], {}, []

    df = pred_df.copy()
    timestamps = pd.to_datetime(df["timestamp"], utc=True)
    df["timestamp"] = timestamps
    df["period"] = timestamps.dt.tz_convert("UTC").dt.tz_localize(None).dt.to_period(freq)
    periods = sorted(df["period"].unique())
    results: List[Dict[str, Any]] = []

    for idx in range(len(periods) - 1):
        train_period = periods[idx]
        test_period = periods[idx + 1]

        train_mask = df["period"] == train_period
        test_mask = df["period"] == test_period
        if not train_mask.any() or not test_mask.any():
            continue

        train_pred_df = df.loc[train_mask].reset_index(drop=True)
        test_pred_df = df.loc[test_mask].reset_index(drop=True)

        train_ids = train_pred_df["base_row_id"].to_numpy(dtype=np.int64)
        test_ids = test_pred_df["base_row_id"].to_numpy(dtype=np.int64)

        train_buy = subset_predictions(buy_aligned, train_ids)
        train_sell = subset_predictions(sell_aligned, train_ids)

        train_best, _ = grid_search(
            train_buy,
            train_sell,
            train_pred_df,
            max_workers=max_workers,
            tp_weights=exit_weights,
            hazard_weights=[None],
            rl_weights=rl_weights,
        )
        if not train_best:
            continue

        buy_thr = float(train_best["buy_threshold"])
        sell_thr = float(train_best["sell_threshold"])
        tp_w = train_best.get("tp_weight", float("nan"))
        rl_w = train_best.get("rl_weight", float("nan"))
        tp_w = None if not np.isfinite(tp_w) else float(tp_w)
        rl_w = None if not np.isfinite(rl_w) else float(rl_w)

        test_buy = subset_predictions(buy_aligned, test_ids)
        test_sell = subset_predictions(sell_aligned, test_ids)

        trades, open_trade = _simulate_trades(
            test_pred_df,
            buy_thr,
            sell_thr,
            tp_weight=tp_w,
            hazard_weight=None,
            rl_weight=rl_w,
        )
        summary = summarize_trades(
            trades,
            buy_aligned=test_buy,
            buy_threshold=buy_thr,
            sell_aligned=test_sell,
            sell_threshold=sell_thr,
        )
        if test_pred_df["timestamp"].notna().any():
            summary["period_start"] = pd.to_datetime(test_pred_df["timestamp"].min(), utc=True)
            summary["period_end"] = pd.to_datetime(test_pred_df["timestamp"].max(), utc=True)
        summary["walk_forward_train_period"] = str(train_period)
        summary["walk_forward_test_period"] = str(test_period)
        summary["buy_threshold_used"] = buy_thr
        summary["sell_threshold_used"] = sell_thr
        summary["train_rows"] = int(train_pred_df.shape[0])
        summary["test_rows"] = int(test_pred_df.shape[0])
        summary["open_trades_remaining"] = bool(open_trade)
        summary["threshold_stable"] = evaluate_threshold_stability(test_pred_df, buy_thr, sell_thr)
        summary["train_best_total_roi"] = float(train_best.get("total_roi", float("nan")))
        results.append(summary)

    aggregates = aggregate_walk_forward_results(results)
    gating_checks = evaluate_walk_forward_gating(aggregates, results)
    return results, aggregates, gating_checks


def print_adaptive_walk_forward_report(
    report: Optional[Dict[str, Any]],
    gating_checks: Optional[List[Dict[str, Any]]] = None,
) -> None:
    print(header("Adaptive Walk-Forward Report"))
    trades_df = None if report is None else report.get("adaptive_trades_df")
    thresholds = None if report is None else report.get("threshold_series")
    if gating_checks:
        _print_gating_checks("Adaptive Walk-Forward Gating", gating_checks)
    if (trades_df is None or trades_df.empty) and report is not None:
        segments = report.get("segments") or []
        if not segments:
            print("  ⚠️  Adaptive evaluation produced no trades for period breakdown.")
            return
        for seg in segments:
            stats = seg.get("adaptive_stats") or {}
            print(
                "  • {start} → {end} | buy {buy:.4f} | sell {sell:.4f} | mean {mean:.3f}% | trades {trades}".format(
                    start=seg.get("segment_start"),
                    end=seg.get("segment_end"),
                    buy=seg.get("adaptive_buy_threshold", float("nan")),
                    sell=seg.get("adaptive_sell_threshold", float("nan")),
                    mean=stats.get("mean_roi", float("nan")),
                    trades=stats.get("trades", 0),
                )
            )
        return
    if thresholds is None or trades_df is None or trades_df.empty:
        print("  ⚠️  Adaptive evaluation produced no trades for period breakdown.")
        return
    trades = trades_df.copy()
    trades["buy_timestamp"] = pd.to_datetime(trades["buy_timestamp"], utc=True)
    trades["period"] = trades["buy_timestamp"].dt.tz_convert("UTC").dt.tz_localize(None).dt.to_period("M")
    schedule = pd.DataFrame(
        {
            "timestamp": pd.to_datetime(thresholds.get("timestamp"), utc=True),
            "buy_threshold": thresholds.get("buy"),
            "sell_threshold": thresholds.get("sell"),
        }
    ).dropna(subset=["timestamp"])
    if schedule.empty:
        print("  ⚠️  Adaptive threshold schedule missing timestamps; cannot build walk-forward report.")
        return
    schedule["period"] = schedule["timestamp"].dt.tz_convert("UTC").dt.tz_localize(None).dt.to_period("M")
    periods = sorted(trades["period"].dropna().unique())
    if not periods:
        print("  ⚠️  No completed adaptive trades with timestamps.")
        return
    for period in periods:
        period_trades = trades[trades["period"] == period]
        if period_trades.empty:
            continue
        summary = summarize_trades(period_trades)
        print_summary(
            summary,
            None,
            None,
            title=f"Adaptive Slice {period}",
            threshold_label="dynamic thresholds in-window",
        )
        slice_schedule = schedule[schedule["period"] == period]
        if not slice_schedule.empty:
            bmin = float(np.nanmin(slice_schedule["buy_threshold"]))
            bmax = float(np.nanmax(slice_schedule["buy_threshold"]))
            smin = float(np.nanmin(slice_schedule["sell_threshold"]))
            smax = float(np.nanmax(slice_schedule["sell_threshold"]))
            print(
                "     ↳ Threshold range: buy {bmin:.4f} → {bmax:.4f} | sell {smin:.4f} → {smax:.4f}".format(
                    bmin=bmin,
                    bmax=bmax,
                    smin=smin,
                    smax=smax,
                )
            )


def print_summary(
    summary: Dict[str, float],
    buy_threshold: Optional[float],
    sell_threshold: Optional[float],
    *,
    title: str = "Trade Summary",
    threshold_label: Optional[str] = None,
) -> None:
    print(header(title))
    trades_line = "  • Trades: {trades}".format(trades=summary["trades"])
    if threshold_label:
        print(f"  • {threshold_label}")
        print(trades_line)
    else:
        if buy_threshold is not None and sell_threshold is not None:
            low_cutoff = _resolve_buy_low_cutoff(None)
            buy_clause = f"Buy threshold {buy_threshold:.4f} (conf)"
            if low_cutoff is not None:
                buy_clause += f" or <= {low_cutoff:.2f}"
            print(
                f"{trades_line} | {buy_clause} | "
                f"Sell threshold {sell_threshold:.4f} (conf)"
            )
        else:
            print(trades_line)
    forced_trades = summary.get("forced_trades", 0)
    if forced_trades:
        forced_net = format_number(summary.get("forced_net_return", float("nan")), suffix="%")
        reason_counts = summary.get("forced_reason_counts", {}) or {}
        reason_str = ", ".join(f"{k}:{v}" for k, v in sorted(reason_counts.items())) if reason_counts else "unspecified"
        print(
            "  • Forced closes excluded from ROI: {count} | net {net} | reasons {reasons}".format(
                count=forced_trades,
                net=forced_net,
                reasons=reason_str,
            )
        )
    print(
        "  • ROI: mean {raw} | winsor {winsor} | trimmed {trimmed} | median {median}".format(
            raw=format_number(summary["raw_mean"], suffix="%"),
            winsor=format_number(summary["winsor_mean"], suffix="%"),
            trimmed=format_number(summary["trimmed_mean"], suffix="%"),
            median=format_number(summary["median"], suffix="%"),
        )
    )
    print(
        "  • Positive rate {pos:.1%} | Win rate {win:.1%}".format(
            pos=summary.get("positive_rate", float("nan")),
            win=summary.get("win_rate", float("nan")),
        )
    )
    experiment_cutoff = summary.get("experiment_cutoff", _resolve_buy_low_cutoff(None))
    if experiment_cutoff is not None:
        exp_stats = summary.get("experiment_stats") or {}
        line = (
            "  • Experiment buy gating (conf <= {cutoff:.2f} or >= grid): trades {trades} | total ROI {total} | "
            "mean {mean} / winsor {winsor} / trim {trimmed} | median {median} | pos {pos} | win {win} | PF {pf}"
        ).format(
            cutoff=experiment_cutoff,
            trades=exp_stats.get("trades", 0),
            total=format_number(exp_stats.get("total_profit", float("nan")), suffix="%"),
            mean=format_number(exp_stats.get("mean_roi", float("nan")), suffix="%"),
            winsor=format_number(exp_stats.get("winsor_mean", float("nan")), suffix="%"),
            trimmed=format_number(exp_stats.get("trimmed_mean", float("nan")), suffix="%"),
            median=format_number(exp_stats.get("median_roi", float("nan")), suffix="%"),
            pos=format_percent(exp_stats.get("positive_rate", float("nan"))),
            win=format_percent(exp_stats.get("win_rate", float("nan"))),
            pf=format_number(exp_stats.get("profit_factor", float("nan")), precision=2),
        )
        hold_line = (
            "    Hold stats: avg {avg_hold:.1f}m | median {med_hold:.1f}m | p90 {p90_hold:.1f}m | "
            "avg win {avg_win:.1f}m | avg loss {avg_loss:.1f}m"
        ).format(
            avg_hold=float(exp_stats.get("avg_hold_minutes", float("nan"))),
            med_hold=float(exp_stats.get("median_hold_minutes", float("nan"))),
            p90_hold=float(exp_stats.get("p90_hold_minutes", float("nan"))),
            avg_win=float(exp_stats.get("avg_win_hold_minutes", float("nan"))),
            avg_loss=float(exp_stats.get("avg_loss_hold_minutes", float("nan"))),
        )
        print(c(line, MAGENTA))
        print(c(hold_line, MAGENTA))
    hit_rate = summary.get("hit_rate", float("nan"))
    profit_factor = summary.get("profit_factor", float("nan"))
    stress_pf = summary.get("stress_profit_factor", float("nan"))
    exposure_pct = summary.get("exposure_pct", float("nan"))
    print(
        "  • Deployment metrics: hit rate {hit} | profit factor {pf} | stress PF {spf} | exposure {exp}".format(
            hit=format_percent(hit_rate),
            pf=format_number(profit_factor, precision=2),
            spf=format_number(stress_pf, precision=2),
            exp=format_percent(exposure_pct),
        )
    )
    boot_low = summary.get("boot_mean_roi_low", float("nan"))
    boot_high = summary.get("boot_mean_roi_high", float("nan"))
    if np.isfinite(boot_low) and np.isfinite(boot_high):
        print(
            "  • ROI bootstrap 95% CI: {low} → {high}".format(
                low=format_number(boot_low, suffix="%"),
                high=format_number(boot_high, suffix="%"),
            )
        )
    print(
        "  • Confidence: buy μ {b} | sell μ {s} | win μ {w} | loss μ {l}".format(
            b=format_number(summary["buy_conf_mean"], precision=3),
            s=format_number(summary["sell_conf_mean"], precision=3),
            w=format_number(summary["win_conf_mean"], precision=3),
            l=format_number(summary["loss_conf_mean"], precision=3, invert=True),
        )
    )

    period_start = summary.get("period_start")
    period_end = summary.get("period_end")
    period_label = None
    if isinstance(period_start, pd.Timestamp) or isinstance(period_end, pd.Timestamp):
        start_str = format_timestamp(period_start) if isinstance(period_start, pd.Timestamp) else "?"
        end_str = format_timestamp(period_end) if isinstance(period_end, pd.Timestamp) else "?"
        period_label = f"{start_str} → {end_str}"

    if period_label:
        print(f"  • Walk-forward slice: {period_label}")

    winsor_str = format_number(summary.get("winsor_mean", float("nan")), suffix="%")
    pf_str = format_number(summary.get("profit_factor", float("nan")), precision=2)
    stress_pf_str = format_number(summary.get("stress_profit_factor", float("nan")), precision=2)
    max_dd_str = format_number(summary.get("max_drawdown", float("nan")), suffix="%", invert=True)
    exposure_str = format_percent(summary.get("exposure_pct", float("nan")))
    print(
        "  • WF metrics: winsor mean {winsor} | profit factor {pf} | stress PF (+0.20%) {spf} | max DD {dd} | exposure {exp}".format(
            winsor=winsor_str,
            pf=pf_str,
            spf=stress_pf_str,
            dd=max_dd_str,
            exp=exposure_str,
        )
    )

    print(
        "  • Totals: profit {profit} | compounded {comp} | wins {wins} | losses {losses}".format(
            profit=format_number(summary["total_profit"], suffix="%"),
            comp=format_number(summary["compounded_raw"], suffix="%"),
            wins=summary["wins"],
            losses=summary["losses"],
        )
    )
    print(
        "  • Risk: max drawdown {dd} | skew {sk:.2f} | kurtosis {ku:.2f}".format(
            dd=format_number(summary["max_drawdown"], suffix="%", invert=True),
            sk=summary.get("skewness", float("nan")),
            ku=summary.get("kurtosis", float("nan")),
        )
    )
    drawdown_events = summary.get("drawdown_events_near_max", 0)
    drawdown_threshold = summary.get("drawdown_threshold", float("nan"))
    if drawdown_events:
        print(
            "    ↳ {events} equity dips breached {thr:.2f}% drawdown (within 5% of max)".format(
                events=drawdown_events,
                thr=drawdown_threshold if np.isfinite(drawdown_threshold) else float("nan"),
            )
        )
    horizon = summary.get("horizon_minutes", float("nan"))
    if np.isfinite(horizon):
        print(f"  • Coverage horizon: {format_minutes(horizon)}")

    avg_hold = summary.get("avg_hold_minutes", float("nan"))
    avg_win_hold = summary.get("avg_hold_win_minutes", float("nan"))
    avg_loss_hold = summary.get("avg_hold_loss_minutes", float("nan"))
    median_hold = summary.get("hold_median_minutes", float("nan"))
    p90_hold = summary.get("hold_p90_minutes", float("nan"))
    if np.isfinite(avg_hold):
        parts = [
            f"mean {format_minutes(avg_hold)}",
            f"median {format_minutes(median_hold)}" if np.isfinite(median_hold) else None,
            f"p90 {format_minutes(p90_hold)}" if np.isfinite(p90_hold) else None,
        ]
        parts = [p for p in parts if p]
        print("  • Hold distribution: " + " | ".join(parts))
    if np.isfinite(avg_win_hold):
        print(f"  • Avg win hold: {format_minutes(avg_win_hold)}")
    if np.isfinite(avg_loss_hold):
        print(f"  • Avg loss hold: {format_minutes(avg_loss_hold)}")
    avg_gap = summary.get("avg_interval_minutes", float("nan"))
    if np.isfinite(avg_gap):
        print(f"  • Avg gap between trades: {format_minutes(avg_gap)}")

    def _fmt(name: str, suffix: str = "%") -> str:
        val = summary.get(name, float("nan"))
        if val is None or not np.isfinite(val):
            return "n/a"
        return format_number(val, suffix=suffix)

    if "mean_peak_minus_exit_roi_pct" in summary:
        print(
            "  • Peak→Exit gap (winners): mean {m} | median {md} | p90 {p90} | p95 {p95} | p99 {p99} | max {mx}".format(
                m=_fmt("mean_peak_minus_exit_roi_pct"),
                md=_fmt("median_peak_minus_exit_roi_pct"),
                p90=_fmt("p90_peak_minus_exit_roi_pct"),
                p95=_fmt("p95_peak_minus_exit_roi_pct"),
                p99=_fmt("p99_peak_minus_exit_roi_pct"),
                mx=_fmt("max_peak_minus_exit_roi_pct"),
            )
        )
    if "mean_equal_profit_delay_min_all" in summary:
        print(
            "  • Equal-profit delay (all): mean {m} | median {md} | p90 {p90} | p95 {p95} | p99 {p99} | max {mx}".format(
                m=format_minutes(summary.get("mean_equal_profit_delay_min_all", float("nan"))),
                md=format_minutes(summary.get("median_equal_profit_delay_min_all", float("nan"))),
                p90=format_minutes(summary.get("p90_equal_profit_delay_min_all", float("nan"))),
                p95=format_minutes(summary.get("p95_equal_profit_delay_min_all", float("nan"))),
                p99=format_minutes(summary.get("p99_equal_profit_delay_min_all", float("nan"))),
                mx=format_minutes(summary.get("max_equal_profit_delay_min_all", float("nan"))),
            )
        )
    if "mean_equal_profit_delay_min_winners" in summary:
        print(
            "  • Equal-profit delay (winners): mean {m} | median {md} | p90 {p90} | p95 {p95} | p99 {p99} | max {mx}".format(
                m=format_minutes(summary.get("mean_equal_profit_delay_min_winners", float("nan"))),
                md=format_minutes(summary.get("median_equal_profit_delay_min_winners", float("nan"))),
                p90=format_minutes(summary.get("p90_equal_profit_delay_min_winners", float("nan"))),
                p95=format_minutes(summary.get("p95_equal_profit_delay_min_winners", float("nan"))),
                p99=format_minutes(summary.get("p99_equal_profit_delay_min_winners", float("nan"))),
                mx=format_minutes(summary.get("max_equal_profit_delay_min_winners", float("nan"))),
            )
        )
    if "num_long_trades" in summary:
        print(
            "  • Long trades (≥2000m): count {n} ({share:.2%}) | mean dur {m} | median {md} | max {mx}".format(
                n=summary.get("num_long_trades", 0),
                share=summary.get("share_long_trades", float("nan")),
                m=format_minutes(summary.get("mean_long_trade_duration_min", float("nan"))),
                md=format_minutes(summary.get("median_long_trade_duration_min", float("nan"))),
                mx=format_minutes(summary.get("max_long_trade_duration_min", float("nan"))),
            )
        )
        print(
            "    ↳ Equal-profit delay mean {m} | median {md} | max {mx} | gap mean {g} | median {gmd} | p90 {gp90}".format(
                m=format_minutes(summary.get("mean_long_trade_equal_profit_delay_min", float("nan"))),
                md=format_minutes(summary.get("median_long_trade_equal_profit_delay_min", float("nan"))),
                mx=format_minutes(summary.get("max_long_trade_equal_profit_delay_min", float("nan"))),
                g=_fmt("mean_long_trade_peak_minus_exit_roi_pct"),
                gmd=_fmt("median_long_trade_peak_minus_exit_roi_pct"),
                gp90=_fmt("p90_long_trade_peak_minus_exit_roi_pct"),
            )
        )
    if "num_regret_trades" in summary:
        print(
            "  • Regret trades (peak>0.5%, exit≤0): count {n} ({share:.2%}) | peak mean {pm} | exit mean {em} | delay p90 {d}".format(
                n=summary.get("num_regret_trades", 0),
                share=summary.get("share_regret_trades", float("nan")),
                pm=_fmt("mean_regret_peak_roi_pct"),
                em=_fmt("mean_regret_exit_roi_pct"),
                d=format_minutes(summary.get("p90_regret_delay_from_peak_to_exit_min", float("nan"))),
            )
        )
    if "num_bad_offender_winners" in summary:
        print(
            "  • Bad-offender winners (gap≥1%, delay≥240m): count {n} ({share:.2%}) | gap mean {gm} | delay mean {dm} | max delay {dmax}".format(
                n=summary.get("num_bad_offender_winners", 0),
                share=summary.get("share_bad_offender_winners", float("nan")),
                gm=_fmt("mean_bad_offender_gap_pct"),
                dm=format_minutes(summary.get("mean_bad_offender_equal_profit_delay_min", float("nan"))),
                dmax=format_minutes(summary.get("max_bad_offender_equal_profit_delay_min", float("nan"))),
            )
        )
    if "mean_sell_exit_conf_at_exit" in summary:
        print(
            "  • Exit confidences: Exit μ {ex} | RL μ {rl} | Combined μ {cb}".format(
                ex=_fmt("mean_sell_exit_conf_at_exit", suffix=""),
                rl=_fmt("mean_sell_rl_conf_at_exit", suffix=""),
                cb=_fmt("mean_sell_combined_conf_at_exit", suffix=""),
            )
        )
    if "mean_sell_exit_conf_at_exit_long_trades" in summary:
        print(
            "    ↳ Long trades: Exit μ {ex} | RL μ {rl} | Combined μ {cb}".format(
                ex=_fmt("mean_sell_exit_conf_at_exit_long_trades", suffix=""),
                rl=_fmt("mean_sell_rl_conf_at_exit_long_trades", suffix=""),
                cb=_fmt("mean_sell_combined_conf_at_exit_long_trades", suffix=""),
            )
        )
    if summary.get("target_available"):
        target_trades = summary.get("target_trades", 0.0)
        coverage = (summary["trades"] / target_trades * 100.0) if target_trades else float("nan")
        coverage_str = f"{coverage:.1f}%" if np.isfinite(coverage) else "n/a"
        print(
            f"  • Target buy signals: {int(target_trades):,} (coverage {coverage_str})"
        )
    if "threshold_hits" in summary:
        closed_hits = summary.get("threshold_closed_hits", summary["trades"])
        open_hits = summary.get("threshold_open_hits", 0)
        suppressed = summary.get("threshold_suppressed_hits", summary.get("threshold_hits", 0) - closed_hits - open_hits)
        print(
            "  • Threshold hit breakdown: closed {closed} | still-open {open} | suppressed {supp}".format(
                closed=closed_hits,
                open=open_hits,
                supp=suppressed if suppressed is not None else 0,
            )
        )
    metrics = summary.get("classification_metrics")
    if metrics:
        sample_total = int(metrics.get("sample_count", 0))
        positives = int(metrics.get("positive_count", 0))
        predicted_pos = int(metrics.get("tp", 0) + metrics.get("fp", 0))
        base_rate = metrics.get("base_rate")
        pred_rate = metrics.get("pred_rate")
        precision = metrics.get("precision")
        recall = metrics.get("recall")
        accuracy = metrics.get("accuracy")
        specificity = metrics.get("specificity")
        f1 = metrics.get("f1")
        base_pct = base_rate * 100.0 if base_rate is not None else float("nan")
        pred_pct = pred_rate * 100.0 if pred_rate is not None else float("nan")
        prec_pct = precision * 100.0 if precision is not None else float("nan")
        rec_pct = recall * 100.0 if recall is not None else float("nan")
        acc_pct = accuracy * 100.0 if accuracy is not None else float("nan")
        spec_pct = specificity * 100.0 if specificity is not None else float("nan")
        f1_pct = f1 * 100.0 if f1 is not None else float("nan")
        print(
            "  • Label coverage: {pos:,}/{tot:,} positives ({base:.1f}%) | model flagged {pred:,} raw buys ({pred_pct:.1f}%) at threshold {thr:.4f}".format(
                pos=positives,
                tot=sample_total,
                base=base_pct,
                pred=predicted_pos,
                pred_pct=pred_pct,
                thr=buy_threshold,
            )
        )
        suppressed = summary.get("threshold_suppressed_hits", 0)
        print(
            "    ↳ After filtering overlapping positions, {closed} executed trades remain; {supp:,} signals were skipped while already in position.".format(
                closed=summary["trades"],
                supp=suppressed,
            )
        )
        print(
            f"  • Buy metrics: precision {prec_pct:.1f}% | recall {rec_pct:.1f}% | F1 {f1_pct:.1f}% | accuracy {acc_pct:.1f}% | specificity {spec_pct:.1f}%"
        )
        brier = metrics.get("brier")
        ks = metrics.get("ks")
        if brier is not None or ks is not None:
            brier_str = f"{brier:.4f}" if brier is not None and np.isfinite(brier) else "nan"
            ks_str = f"{ks:.3f}" if ks is not None and np.isfinite(ks) else "nan"
            print(f"    ↳ Calibration: Brier {brier_str} | KS {ks_str}")
        print(
            f"    ↳ Confusion matrix: TP {int(metrics.get('tp', 0))}, FP {int(metrics.get('fp', 0))}, "
            f"FN {int(metrics.get('fn', 0))}, TN {int(metrics.get('tn', 0))}"
        )
    elif summary.get("classification_unavailable"):
        print(f"  • Buy label stats: {summary['classification_unavailable']} (metrics unavailable)")

    sell_metrics = summary.get("sell_classification_metrics")
    if sell_metrics:
        sell_prec = sell_metrics.get("precision")
        sell_rec = sell_metrics.get("recall")
        sell_f1 = sell_metrics.get("f1")
        sell_acc = sell_metrics.get("accuracy")
        prec_pct = sell_prec * 100.0 if sell_prec is not None else float("nan")
        rec_pct = sell_rec * 100.0 if sell_rec is not None else float("nan")
        f1_pct = sell_f1 * 100.0 if sell_f1 is not None else float("nan")
        acc_pct = sell_acc * 100.0 if sell_acc is not None else float("nan")
        print(
            f"  • Sell classification: precision {prec_pct:.1f}% | recall {rec_pct:.1f}% | F1 {f1_pct:.1f}% | accuracy {acc_pct:.1f}%"
        )

    threshold_hits = summary.get("threshold_hits")
    if threshold_hits is not None:
        open_hits = summary.get("threshold_open_hits", 0)
        suppressed_hits = summary.get("threshold_suppressed_hits", 0)
        closed_hits = summary.get("threshold_closed_hits", summary.get("trades", 0))
        print(
            "  • Buy threshold hits: {hits:,} (closed trades {closed:,} | open/pending {open:,} | "
            "ignored while already in position {suppressed:,})".format(
                hits=threshold_hits,
                closed=closed_hits,
                open=open_hits,
                suppressed=suppressed_hits,
            )
        )


def print_top_table(grid: pd.DataFrame, top_n: int = 10, *, title: str = "Threshold Grid Top Picks") -> None:
    if grid.empty:
        print(header(title))
        print("  ⚠️ No grid combinations produced trades.")
        return

    print(header(title))
    hdr = " Rank  BuyQ   SellQ  BuyT   SellT  Trades  TotalROI  MeanROI  TrimROI  PosRate"
    print(GRAY + hdr + RESET)
    print(GRAY + "-" * len(hdr) + RESET)
    for idx, row in grid.head(top_n).iterrows():
        print(
            f"{idx+1:>5}  {row['buy_quantile']:.3f}  {row['sell_quantile']:.3f}  "
            f"{row['buy_threshold']:.3f}  {row['sell_threshold']:.3f}  "
            f"{int(row['trades']):>6}  "
            f"{format_number(row['total_roi'], suffix='%')}  "
            f"{format_number(row['mean_roi'], suffix='%')}   "
            f"{format_number(row['trimmed_mean_roi'], suffix='%')}   "
            f"{format_number(row['positive_rate']*100, suffix='%', precision=1)}"
        )
    top_strings = [
        (
            f"B{row['buy_quantile']:.2f}/S{row['sell_quantile']:.2f}"
            f"→total {row['total_roi']:.3f}% (trim {row['trimmed_mean_roi']:.3f}%, trades {int(row['trades'])})"
        )
        for _, row in grid.head(5).iterrows()
    ]
    if top_strings:
        print("  • Threshold sensitivity top combos: " + "; ".join(top_strings))


def print_recall_leader_summary(grid: pd.DataFrame, *, title: str = "Metric-Focused Threshold Leaders") -> None:
    if grid.empty:
        return

    categories: List[Tuple[str, str]] = [
        ("Highest buy recall", "buy_recall"),
        ("Highest buy precision", "buy_precision"),
        ("Highest buy accuracy", "buy_accuracy"),
        ("Highest buy F1", "buy_f1"),
        ("Highest sell recall", "sell_recall"),
        ("Highest sell precision", "sell_precision"),
        ("Highest sell accuracy", "sell_accuracy"),
        ("Highest sell F1", "sell_f1"),
        ("Best balanced recall (min buy/sell)", "balanced_recall"),
        ("Best balanced precision (min buy/sell)", "balanced_precision"),
        ("Best balanced accuracy (avg buy/sell)", "balanced_accuracy"),
        ("Best balanced F1 (geom mean)", "balanced_f1"),
    ]

    metric_labels = {
        "buy_recall": "Buy recall",
        "buy_precision": "Buy precision",
        "buy_accuracy": "Buy accuracy",
        "buy_f1": "Buy F1",
        "sell_recall": "Sell recall",
        "sell_precision": "Sell precision",
        "sell_accuracy": "Sell accuracy",
        "sell_f1": "Sell F1",
        "balanced_recall": "Balanced recall",
        "balanced_precision": "Balanced precision",
        "balanced_accuracy": "Balanced accuracy",
        "balanced_f1": "Balanced F1",
    }

    def _select_leader(metric_col: str) -> Optional[pd.Series]:
        if metric_col not in grid.columns:
            return None
        subset = grid[np.isfinite(grid[metric_col])]
        if subset.empty:
            return None
        best_val = subset[metric_col].max()
        tol = max(1e-9, abs(best_val) * 1e-6)
        top = subset[np.abs(subset[metric_col] - best_val) <= tol]
        top = top.sort_values(["total_roi", "trimmed_mean_roi"], ascending=[False, False])
        return top.iloc[0]

    def _fmt(value: float) -> str:
        return format_percent(value) if np.isfinite(value) else c("nan", YELLOW)

    printed_any = False
    for label, metric_col in categories:
        row = _select_leader(metric_col)
        if row is None:
            continue
        if not printed_any:
            print(header(title))
            printed_any = True
        metric_value = row.get(metric_col, float("nan"))
        metric_label = metric_labels.get(metric_col, metric_col.replace("_", " ").title())
        trades = int(round(row.get("trades", 0)))
        win_rate = row.get("positive_rate", float("nan"))
        print(f"  • {label}")
        print(
            "    - Thresholds: buy {bt:.4f} | sell {st:.4f} | {metric_label}: {metric_val}".format(
                bt=float(row["buy_threshold"]),
                st=float(row["sell_threshold"]),
                metric_label=metric_label,
                metric_val=_fmt(metric_value),
            )
        )
        print(
            "    - Trades {trades} | total ROI {total} | mean ROI {mean} | trimmed ROI {trim} | win rate {win}".format(
                trades=trades,
                total=format_number(float(row["total_roi"]), suffix="%"),
                mean=format_number(float(row["mean_roi"]), suffix="%"),
                trim=format_number(float(row["trimmed_mean_roi"]), suffix="%"),
                win=_fmt(win_rate),
            )
        )
        buy_metrics = [
            f"recall {_fmt(row.get('buy_recall', float('nan')))}",
            f"precision {_fmt(row.get('buy_precision', float('nan')))}",
            f"accuracy {_fmt(row.get('buy_accuracy', float('nan')))}",
            f"specificity {_fmt(row.get('buy_specificity', float('nan')))}",
            f"F1 {_fmt(row.get('buy_f1', float('nan')))}",
            f"flagged {_fmt(row.get('buy_pred_rate', float('nan')))}",
            f"base {_fmt(row.get('buy_base_rate', float('nan')))}",
        ]
        print("    - Buy metrics: " + " | ".join(buy_metrics))
        sell_metrics = [
            f"recall {_fmt(row.get('sell_recall', float('nan')))}",
            f"precision {_fmt(row.get('sell_precision', float('nan')))}",
            f"accuracy {_fmt(row.get('sell_accuracy', float('nan')))}",
            f"specificity {_fmt(row.get('sell_specificity', float('nan')))}",
            f"F1 {_fmt(row.get('sell_f1', float('nan')))}",
            f"flagged {_fmt(row.get('sell_pred_rate', float('nan')))}",
            f"base {_fmt(row.get('sell_base_rate', float('nan')))}",
        ]
        print("    - Sell metrics: " + " | ".join(sell_metrics))

    if printed_any:
        _print_metric_context()


def _print_metric_context() -> None:
    global METRIC_CONTEXT_EMITTED
    if METRIC_CONTEXT_EMITTED:
        return
    METRIC_CONTEXT_EMITTED = True
    print(header("Metric Context"))
    print(
        "  • Buy recall: share of historical `should_enter` labels captured at the chosen buy threshold; higher recall means fewer missed entry setups."
    )
    print(
        "  • Buy precision: proportion of threshold-triggered buys that align with `should_enter`; higher precision means fewer false entry alerts."
    )
    print(
        "  • Buy accuracy: fraction of all evaluated sequences correctly classified (hits plus correct rejections); combines recall and specificity."
    )
    print(
        "  • Buy specificity: share of negative `should_enter` labels the model correctly filters out, limiting overtrading."
    )
    print(
        "  • Buy F1: harmonic mean of precision and recall, rewarding balanced detection of true entries without excessive false alarms."
    )
    print(
        "  • Buy flagged/base rates: flagged rate is the fraction of sequences the threshold would trade; base rate is the prevalence of `should_enter` labels—comparing them shows if the strategy is aggressive or selective."
    )
    print(
        "  • Sell metrics mirror the buy definitions but operate on `should_exit_label`, measuring how well exits capture profitable giveback windows."
    )
    print(
        "  • Balanced metrics combine buy and sell statistics (min, average, geometric mean) to surface thresholds that keep entry and exit skill aligned for deployment."
    )


def load_candles() -> pd.DataFrame:
    path = Path("new_candles_15m.parquet")
    if not path.exists():
        raise FileNotFoundError("new_candles_15m.parquet not found; cannot draw candle charts.")
    df = pd.read_parquet(path)
    df["timestamp"] = pd.to_datetime(df["timestamp"], utc=True)
    return df


def extract_candles_slice(candles: pd.DataFrame, mint: str, end_time: pd.Timestamp, minutes_span: int) -> pd.DataFrame:
    start_time = end_time - pd.Timedelta(minutes=minutes_span)
    subset = candles[
        (candles["mint"] == mint)
        & (candles["timestamp"] >= start_time)
        & (candles["timestamp"] <= end_time)
    ].copy()
    subset.sort_values("timestamp", inplace=True)
    return subset


def plot_trade_overlay(
    trade: pd.Series,
    candles: pd.DataFrame,
    filename: Path,
    window_back: int = HISTORY_MINUTES,
    window_forward: int = 360,
) -> None:
    import matplotlib.pyplot as plt

    mint = trade.get("mint", "SOL-USD")
    buy_time = pd.to_datetime(trade["buy_timestamp"], utc=True)
    exit_time = pd.to_datetime(trade.get("sell_timestamp", buy_time), utc=True)
    hold_minutes = trade.get("sell_stability_exit_minutes", float("nan"))
    if not isinstance(hold_minutes, (int, float)) or not np.isfinite(hold_minutes) or hold_minutes <= 0.0:
        hold_minutes = max((exit_time - buy_time).total_seconds() / 60.0, 0.0)
    exit_minutes = int(round(hold_minutes))

    forward_padding_minutes = max(exit_minutes, window_forward)
    window_minutes = window_back + forward_padding_minutes
    price_slice = extract_candles_slice(candles, mint, exit_time, window_minutes)
    if price_slice.empty:
        return

    price_slice = price_slice.set_index("timestamp")
    price_cols = ["open_raw", "high_raw", "low_raw", "close_raw"]
    df_prices = price_slice[price_cols]

    entry_price = float(trade.get("entry_price", np.nan))
    if np.isnan(entry_price):
        entry_price = float(df_prices.iloc[0]["open_raw"])
    exit_price = float(trade.get("exit_price", entry_price))

    plt.figure(figsize=(12, 6))
    plt.plot(df_prices.index, df_prices["close_raw"], color="black", label="Close")
    plt.scatter([buy_time], [entry_price], color="green", marker="^", s=150, label="Buy")
    plt.scatter([exit_time], [exit_price], color="red", marker="v", s=150, label="Sell")
    plt.fill_between(df_prices.index, df_prices["low_raw"], df_prices["high_raw"], color="gray", alpha=0.2)
    plt.title(f"{mint} | Trade #{trade.name} | Buy {buy_time} → Exit {exit_minutes}m")
    plt.xlabel("Timestamp")
    plt.ylabel("Price (raw)")
    plt.legend()
    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(filename, dpi=160)
    plt.close()


def generate_trade_charts(
    trade_df: pd.DataFrame,
    charts: int,
    candles_override: Optional[pd.DataFrame] = None,
) -> Tuple[int, List[str]]:
    if trade_df.empty or charts <= 0:
        return 0, []
    output_dir = Path("trade_overlays")
    output_dir.mkdir(exist_ok=True)
    candles = candles_override if candles_override is not None else load_candles()
    saved_paths: List[str] = []
    for idx, trade in trade_df.head(charts).iterrows():
        filename = output_dir / f"trade_overlay_{idx}.png"
        try:
            plot_trade_overlay(trade, candles, filename)
            saved_paths.append(str(filename))
        except Exception as exc:  # noqa: BLE001
            print(c(f"⚠️  Failed to create chart for trade {idx}: {exc}", YELLOW))
    return len(saved_paths), saved_paths


def export_trade_markers(pred_df: pd.DataFrame, trade_df: pd.DataFrame, output_path: Path) -> Optional[Path]:
    if trade_df.empty:
        return None

    meta_lookup = {
        (row.mint, row.timestamp): int(row.base_row_id)
        for row in pred_df[["mint", "timestamp", "base_row_id"]].itertuples(index=False)
        if not math.isnan(row.base_row_id)
    }

    marker_rows: List[Dict[str, Any]] = []
    missing_exit = 0

    for trade_index, trade in enumerate(trade_df.reset_index(drop=True).itertuples()):
        buy_ts = pd.to_datetime(trade.buy_timestamp, utc=True)
        sell_ts = pd.to_datetime(trade.sell_timestamp, utc=True)
        mint = getattr(trade, "mint", "SOL-USD")

        entry_row_id = getattr(trade, "entry_base_row_id", np.nan)
        if math.isnan(entry_row_id):
            entry_row_id = meta_lookup.get((mint, buy_ts))
        if entry_row_id is None:
            continue
        marker_rows.append(
            {
                "trade_index": trade_index,
                "marker_type": "buy",
                "base_row_id": entry_row_id,
                "mint": mint,
                "timestamp": buy_ts,
                "net_return": float(trade.net_return),
                "expected_roi": float(trade.buy_expected_roi),
                "confidence": float(trade.buy_confidence),
            }
        )

        exit_row_id = getattr(trade, "exit_base_row_id", np.nan)
        if math.isnan(exit_row_id):
            exit_row_id = meta_lookup.get((mint, sell_ts))
        if exit_row_id is None:
            missing_exit += 1
        hold_minutes = getattr(trade, "sell_stability_exit_minutes", float("nan"))
        if not isinstance(hold_minutes, (int, float)) or not np.isfinite(hold_minutes) or hold_minutes <= 0.0:
            hold_minutes = max((sell_ts - buy_ts).total_seconds() / 60.0, 0.0)
        marker_rows.append(
            {
                "trade_index": trade_index,
                "marker_type": "sell",
                "base_row_id": exit_row_id if exit_row_id is not None else np.nan,
                "mint": mint,
                "timestamp": sell_ts,
                "net_return": float(trade.net_return),
                "expected_roi": float(trade.sell_expected_roi),
                "confidence": float(trade.sell_confidence),
                "exit_minutes": float(hold_minutes),
                "exit_mode": "sell_threshold",
            }
        )

    if not marker_rows:
        return None

    marker_df = pd.DataFrame(marker_rows)
    marker_df.sort_values(["timestamp", "marker_type"], inplace=True)
    marker_df.to_parquet(output_path, index=False)

    if missing_exit:
        print(c(f"⚠️  Missing dataset candle id for {missing_exit} sell markers.", YELLOW))

    return output_path


def _parse_period_grid_spec(spec: Optional[str]) -> List[Tuple[int, int]]:
    if spec is None:
        return list(ADAPTIVE_PERIOD_GRID_DEFAULT)
    cleaned = spec.strip()
    if not cleaned:
        return []
    lowered = cleaned.lower()
    if lowered in {"off", "none", "disable", "disabled"}:
        return []
    if lowered in {"auto", "default"}:
        return list(ADAPTIVE_PERIOD_GRID_DEFAULT)
    tokens = re.split(r"[,\s]+", cleaned)
    combos: List[Tuple[int, int]] = []
    for token in tokens:
        if not token:
            continue
        if "x" in token:
            parts = token.split("x")
        elif ":" in token:
            parts = token.split(":")
        elif "/" in token:
            parts = token.split("/")
        else:
            parts = [token]
        if len(parts) == 1:
            lookback = int(parts[0])
            step = max(1, lookback // 4)
        elif len(parts) == 2:
            lookback = int(parts[0])
            step = int(parts[1])
        else:
            raise ValueError(f"Invalid adaptive period spec '{token}'")
        if lookback <= 0 or step <= 0:
            raise ValueError(f"Adaptive period values must be positive (got {token})")
        if lookback < step:
            raise ValueError(f"Lookback must be >= step (got {token})")
        combos.append((lookback, step))
    return combos


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Combined 15m buy+sell evaluation.")
    parser.add_argument("--device", default=None, help="Torch device (default:auto)")
    parser.add_argument(
        "--precision",
        type=str,
        choices=["fp16", "fp32", "fp64", "auto"],
        default="fp32",
        help="Computation precision for model inference (default: fp32 for stability).",
    )
    parser.add_argument("--batch-size", type=int, default=128, help="Inference batch size (default: 128)")
    parser.add_argument(
        "--dataset-percent",
        type=float,
        default=100.0,
        help="Percentage of the newest candles to evaluate (default: 100).",
    )
    parser.add_argument(
        "--data",
        type=Path,
        default=None,
        help="Path to the raw 15m dataset (CSV/Parquet). Defaults to SOLUSDT_15m_Aug-Sep_2025.csv if present.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("buy_sell_combined_evaluation.json"),
        help="Where to store metrics + sweep table",
    )
    parser.add_argument(
        "--buy-threshold",
        type=float,
        default=None,
        help="Manually override the buy confidence threshold (0-1 range).",
    )
    parser.add_argument(
        "--sell-threshold",
        type=float,
        default=None,
        help="Manually override the sell confidence threshold (0-1 range).",
    )
    parser.add_argument(
        "--experiment",
        type=int,
        choices=[0, 1],
        default=0,
        help="When set to 1, also enter buys when confidence is <= 0.05 (sell logic unchanged).",
    )
    parser.add_argument(
        "--experiment3",
        action="store_true",
        help="Apply live-style entry guard: block new buys if sell confidence is already above the sell threshold.",
    )
    parser.add_argument(
        "--experiment4",
        action="store_true",
        help="Match trading.py inference: trading-style predictive features and sell entry markers aligned to buy timestamps.",
    )
    # Preferred spelling (alias) for take-profit-only experiment
    parser.add_argument(
        "--experiment5",
        dest="experiement5",
        nargs="?",
        const=float("nan"),
        type=float,
        default=None,
        help=(
            "Disable the SELL model and exit buys at a fixed take-profit percent. "
            "Provide a percent (e.g., 1.5) or omit to grid search for the best take-profit."
        ),
    )
    parser.add_argument(
        "--experiement5",
        nargs="?",
        const=float("nan"),
        type=float,
        default=None,
        help=(
            "Disable the SELL model and exit buys at a fixed take-profit percent. "
            "Provide a percent (e.g., 1.5) or omit to grid search for the best take-profit."
        ),
    )
    parser.add_argument(
        "--take-loss-pct",
        type=float,
        default=None,
        help="Optional stop-loss percent for experiment5 take-profit mode (e.g., 0.8 = exit if price drops 0.8% from entry).",
    )
    parser.add_argument(
        "--sell-exit-weight",
        type=float,
        default=None,
        help="Blend weight for the main SELL exit head (exit_soon_prob). Overrides legacy tp/hazard weights.",
    )
    parser.add_argument(
        "--sell-rl-weight",
        type=float,
        default=0.0,
        help="Blend weight for the RL/combined SELL head in confidence (default: 0.0). Single value.",
    )
    parser.add_argument(
        "--sell-best-choice",
        type=str,
        choices=["auto", "exit", "rl"],
        default="auto",
        help="Which SELL checkpoint to load when not provided: auto (mtime), exit, or rl.",
    )
    parser.add_argument(
        "--sell-tp-weight",
        type=float,
        default=None,
        help="(Deprecated) Legacy TP weight; if provided and exit weight not set, it will be treated as exit weight.",
    )
    parser.add_argument(
        "--sell-hazard-weight",
        type=float,
        default=None,
        help="(Deprecated) Legacy hazard weight; if provided and exit weight not set, it will be added to exit weight.",
    )
    parser.add_argument(
        "--grid-sell-exit-weights",
        type=str,
        default="",
        help="Optional: comma-separated EXIT weights to sweep (default auto grid 0,0.25,0.5,0.75,1 if unset).",
    )
    parser.add_argument(
        "--grid-sell-tp-weights",
        type=str,
        default="",
        help=argparse.SUPPRESS,
    )
    parser.add_argument(
        "--grid-sell-hazard-weights",
        type=str,
        default="",
        help=argparse.SUPPRESS,
    )
    parser.add_argument(
        "--grid-sell-rl-weights",
        type=str,
        default="",
        help="Optional: comma-separated RL/combined weights to sweep (default: none; 0 uses base blend).",
    )
    parser.add_argument(
        "--rank-sell-checkpoints",
        action="store_true",
        help="Evaluate recent sell checkpoints, pick best by total ROI, copy to best_model_sell.pt, and continue with that model.",
    )
    parser.add_argument(
        "--rank-window-hours",
        type=float,
        default=24.0,
        help="Window (hours) from newest checkpoint to include in ranking (default: 24h).",
    )
    parser.add_argument(
        "--rank-workers",
        type=int,
        default=1,
        help="Concurrent sell checkpoint evaluations (default: 1; CUDA force=1).",
    )
    parser.add_argument("--chart-count", type=int, default=5, help="How many trade overlays to render.")
    parser.add_argument(
        "--open-images",
        action="store_true",
        help="Open generated trade overlay images with the default image viewer.",
    )
    parser.add_argument(
        "--feature-zero-scan",
        action="store_true",
        help="Sample random features and evaluate every zeroed combination to gauge feature importance.",
    )
    parser.add_argument(
        "--feature-zero-count",
        type=int,
        default=4,
        help="Number of features to sample before enumerating zero-out combinations (default: 4).",
    )
    parser.add_argument(
        "--feature-zero-seed",
        type=int,
        default=0,
        help="Random seed for the feature zero scan sampler (default: 0).",
    )
    parser.add_argument(
        "--feature-zero-workers",
        type=int,
        default=1,
        help="Parallel workers for the feature zero scan (default: 1 = serial).",
    )
    parser.add_argument(
        "--feature-zero-mode",
        type=str,
        choices=["powerset", "all", "individual"],
        default="individual",
        help="Combination strategy for feature zero scan (default individual = zero one feature at a time).",
    )
    parser.add_argument(
        "--feature-zero-max-combos",
        type=int,
        default=2048,
        help="Hard cap on number of feature-zero combos to evaluate when using powerset mode (default: 2048).",
    )
    parser.add_argument(
        "--zero-snippet-features",
        action="store_true",
        help=(
            "Force to zero the subset of features that were zero in the reference snippet "
            "(e.g. taker volumes, ATR50, MACD hist, BB/Kelt offsets) before evaluation."
        ),
    )
    parser.add_argument(
        "--markers-path",
        type=Path,
        default=Path("trade_markers.parquet"),
        help="Base path for candle-level buy/sell markers (also writes *_pf.parquet and *_balanced.parquet when available).",
    )
    parser.add_argument(
        "--stacked-debug-log",
        type=Path,
        default=None,
        help="Optional CSV file to record every stacked buy/sell activation for debugging.",
    )
    parser.add_argument(
        "--unseen",
        action="store_true",
        help="Fetch the latest ~350 SOL-USD 15m candles (Coinbase) for evaluation, using 5,000 Bitfinex candles for structural features.",
    )
    parser.add_argument(
        "--unseen-inference",
        action="store_true",
        help="Fetch the latest ~350 Coinbase candles for inference, using 5,000 Bitfinex candles for structural features.",
    )
    parser.add_argument(
        "--unseen-limit",
        type=int,
        default=350,
        help="Number of candles to fetch for unseen eval window (default: 350). Requires 5,000 extra candles for context.",
    )
    parser.add_argument(
        "--unseen-product",
        type=str,
        default="SOL-USD",
        help="Coinbase product id to fetch in unseen modes.",
    )
    parser.add_argument(
        "--unseen-granularity",
        type=int,
        default=900,
        help="Candle granularity in seconds for unseen modes (default: 900 = 15 minutes).",
    )
    parser.add_argument(
        "--unseen-range",
        type=str,
        default=None,
        help=(
            "Optional US-formatted date range for unseen modes, e.g. "
            "'08/01/2024-08/05/2024' or '08/01/2024 12:00-08/02/2024 18:00'. "
            "When omitted, the latest candles are used."
        ),
    )
    parser.add_argument(
        "--experiment2",
        action="store_true",
        help="Zero out Coinbase-missing fields (number_of_trades, taker_buy_* ) after building live bundles.",
    )
    parser.add_argument(
        "--grid-workers",
        type=int,
        default=0,
        help="Worker processes for threshold grid search (0=auto, 1=serial).",
    )
    parser.add_argument(
        "--save-features",
        action="store_true",
        help="Persist built feature tensors/metadata to timestamped files for debugging.",
    )
    parser.add_argument(
        "--full-normalize",
        action="store_true",
        help="Normalize using the full available dataset (plus unseen tails) and then evaluate on the requested slice.",
    )
    parser.add_argument(
        "--adaptive-summary-lookback",
        type=int,
        default=ADAPTIVE_SUMMARY_LOOKBACK,
        help=(
            "Closed candles used for the rolling adaptive threshold summary "
            f"(default: {ADAPTIVE_SUMMARY_LOOKBACK})."
        ),
    )
    parser.add_argument(
        "--adaptive-summary-step",
        type=int,
        default=ADAPTIVE_SUMMARY_STEP,
        help=(
            "Closed candles between adaptive summary recalibrations "
            f"(default: {ADAPTIVE_SUMMARY_STEP})."
        ),
    )
    parser.add_argument(
        "--adaptive-summary-min-trades",
        type=int,
        default=ADAPTIVE_SUMMARY_MIN_TRADES,
        help="Minimum trades required in each lookback window for the adaptive summary (default: 25).",
    )
    parser.add_argument(
        "--adaptive-period-grid",
        type=str,
        default="auto",
        help=(
            "Comma/space separated list of lookback:step pairs (in closed candles) to evaluate "
            "for adaptive threshold refresh. Use 'auto' for defaults or 'off' to disable the grid "
            "and fall back to --adaptive-summary-lookback/--adaptive-summary-step."
        ),
    )
    parser.add_argument(
        "--trade-output",
        type=Path,
        default=Path(__file__).resolve().parent / "trade_output.json",
        help="Write machine-readable results (JSON/JSON.gz) with trades, candles, thresholds, and metrics.",
    )
    args = parser.parse_args()
    # Parse optional TP/Hazard weight sweeps
    def _parse_weights(raw: str) -> Optional[List[float]]:
        if not raw:
            return None
        parts = [p.strip() for p in raw.split(",") if p.strip()]
        out: List[float] = []
        for p in parts:
            try:
                out.append(float(p))
            except ValueError:
                continue
        return out or None

    args.grid_sell_exit_weights = _parse_weights(getattr(args, "grid_sell_exit_weights", ""))
    args.grid_sell_tp_weights = _parse_weights(getattr(args, "grid_sell_tp_weights", ""))  # legacy
    args.grid_sell_hazard_weights = _parse_weights(getattr(args, "grid_sell_hazard_weights", ""))  # legacy
    args.grid_sell_rl_weights = _parse_weights(getattr(args, "grid_sell_rl_weights", ""))
    if not (0.0 < args.dataset_percent <= 100.0):
        parser.error("--dataset-percent must be in the (0, 100] range.")
    if args.unseen and args.unseen_inference:
        parser.error("--unseen and --unseen-inference are mutually exclusive.")
    if args.unseen_limit <= 0:
        parser.error("--unseen-limit must be positive.")
    try:
        args.unseen_range = _parse_unseen_range_spec(args.unseen_range, args.unseen_granularity)
    except ValueError as exc:  # noqa: BLE001
        parser.error(str(exc))
    if args.unseen_range and not (args.unseen or args.unseen_inference):
        parser.error("--unseen-range requires --unseen or --unseen-inference.")
    if args.grid_workers < 0:
        parser.error("--grid-workers must be >= 0")
    args.grid_workers = None if args.grid_workers == 0 else args.grid_workers
    if args.feature_zero_count <= 0:
        parser.error("--feature-zero-count must be positive.")
    if args.feature_zero_workers <= 0:
        parser.error("--feature-zero-workers must be positive.")
    if args.feature_zero_max_combos <= 0:
        parser.error("--feature-zero-max-combos must be positive.")
    if args.experiement5 is not None and np.isfinite(args.experiement5) and args.experiement5 <= 0:
        parser.error("--experiement5 take-profit percent must be positive when provided.")
    if args.take_loss_pct is not None and args.take_loss_pct <= 0:
        parser.error("--take-loss-pct must be positive when provided.")

    # Resolve single vs grid weight sources for SELL confidence blending
    def _resolve_weight_grid(single: Optional[float], grid: Optional[List[float]]) -> Optional[List[float]]:
        if grid:
            return grid
        if single is None:
            return None
        return [single]

    # Resolve exit weight (prefers new flag, otherwise sums legacy tp+hazard)
    if args.sell_exit_weight is None:
        legacy_sum = 0.0
        if args.sell_tp_weight is not None:
            legacy_sum += float(args.sell_tp_weight)
        if args.sell_hazard_weight is not None:
            legacy_sum += float(args.sell_hazard_weight)
        args.sell_exit_weight = legacy_sum if legacy_sum > 0 else None

    args.grid_sell_tp = _resolve_weight_grid(args.sell_exit_weight, args.grid_sell_exit_weights or args.grid_sell_tp_weights)
    args.grid_sell_hazard = [None]  # no hazard weighting in new architecture
    args.grid_sell_rl = _resolve_weight_grid(getattr(args, "sell_rl_weight", None), getattr(args, "grid_sell_rl_weights", None))
    if args.grid_sell_tp is None:
        args.grid_sell_tp = [0.0, 0.25, 0.5, 0.75, 1.0]
    if args.grid_sell_rl is None:
        args.grid_sell_rl = [0.0, args.sell_rl_weight] if args.sell_rl_weight is not None else [0.0]
    try:
        args.adaptive_period_grid = _parse_period_grid_spec(args.adaptive_period_grid)
    except ValueError as exc:  # noqa: BLE001
        parser.error(str(exc))
    if args.adaptive_period_grid:
        default_pair = (args.adaptive_summary_lookback, args.adaptive_summary_step)
        if default_pair not in args.adaptive_period_grid:
            args.adaptive_period_grid.append(default_pair)
    return args


def main() -> None:
    args = parse_args()
    run_timestamp = datetime.utcnow().strftime("%Y%m%d_%H%M%S")

    # Resolve default SELL checkpoint based on requested best-choice
    if not getattr(args, "sell_checkpoint_override", None):
        args.sell_checkpoint_override = _resolve_best_checkpoint("sell", best_choice=getattr(args, "sell_best_choice", "auto"))
    setattr(args, "_feature_dump_ts", run_timestamp)
    global EXPERIMENT3_ENTRY_BLOCK
    EXPERIMENT3_ENTRY_BLOCK = bool(getattr(args, "experiment3", False))
    experiment_requested = getattr(args, "experiment", 0) == 1
    experiment_buy_below = EXPERIMENT_BUY_LOW_CONF_CUTOFF if experiment_requested else None
    _set_experiment_buy_low_cutoff(experiment_buy_below)
    experiment4 = bool(getattr(args, "experiment4", False))
    experiment5_arg = getattr(args, "experiement5", None)
    experiment5_active = experiment5_arg is not None
    experiment5_auto_tp = experiment5_active and not np.isfinite(experiment5_arg)
    experiment5_tp_value: Optional[float] = None if experiment5_auto_tp else (
        float(experiment5_arg) if experiment5_active else None
    )
    device = ensure_device(args.device)
    print(c(f"Device → {device}", CYAN))
    if EXPERIMENT3_ENTRY_BLOCK:
        print(c("Experiment3 enabled: buy entries blocked when sell confidence already meets the exit threshold.", MAGENTA))
    if experiment_buy_below is not None:
        print(
            c(
                f"Experiment mode enabled: buy entries fire when confidence <= {experiment_buy_below:.2f} or >= grid threshold.",
                MAGENTA,
            )
        )
    if experiment4:
        print(c("Experiment4 enabled: trading.py-style predictive features and sell entry alignment.", MAGENTA))
    if experiment5_active:
        if experiment5_auto_tp:
            print(c("Experiement5 enabled: SELL model ignored; grid-searching take-profit percent for buy-only exits.", MAGENTA))
        else:
            print(
                c(
                    f"Experiement5 enabled: SELL model ignored; exits fire once price reaches +{experiment5_tp_value:.3f}% from entry.",
                    MAGENTA,
                )
            )

    candles_override: Optional[pd.DataFrame] = None
    adaptive_report: Optional[Dict[str, Any]] = None
    buy_model_ref: Optional[torch.nn.Module] = None
    sell_model_ref: Optional[torch.nn.Module] = None
    feature_zero_report: Optional[Dict[str, Any]] = None
    forced_zero_features: Optional[Dict[str, Any]] = None
    precision_dtype = _precision_to_dtype(getattr(args, "precision", "fp32"))

    if args.rank_sell_checkpoints:
        best_ckpt, _ = rank_sell_checkpoints(args)
        if best_ckpt is None:
            return
        args.sell_checkpoint_override = best_ckpt
        print(c(f"Continuing full evaluation using ranked best checkpoint {best_ckpt}", GREEN))

    if args.unseen_inference:
        run_unseen_inference(args, device, precision_dtype)
        return

    if args.unseen:
        if args.dataset_percent < 100.0:
            print(c("⚠️  --dataset-percent is ignored in --unseen mode; using full download.", YELLOW))
        total_steps = 5
        if args.feature_zero_scan:
            total_steps += 1
        stage_idx = 1
        stage = ProgressStage(stage_idx, total_steps, "Download unseen candles")
        stage.start("fetching from Coinbase")
        buy_bundle_override, sell_bundle_override, candles_override = build_unseen_inference_bundles(
            limit=args.unseen_limit,
            product=args.unseen_product,
            granularity=args.unseen_granularity,
            experiment2_zero_missing=bool(getattr(args, "experiment2", False)),
            trim_latest=True,
            match_trading=bool(getattr(args, "experiment4", False)),
            date_range=args.unseen_range,
            full_normalize=bool(getattr(args, "full_normalize", False)),
            raw_full_df=raw_df_full if 'raw_df_full' in locals() else None,
        )
        stage.end(
            f"buy {buy_bundle_override.X.shape[0]:,} | sell {sell_bundle_override.X.shape[0]:,} sequences"
        )

        if getattr(args, "save_features", False):
            saved_paths = _save_feature_artifacts(
                buy_bundle=buy_bundle_override,
                sell_bundle=sell_bundle_override,
                candles=candles_override,
                label="unseen",
                timestamp_str=getattr(args, "_feature_dump_ts", None),
            )
            print("    • Saved feature artifacts:", ", ".join(str(p) for p in saved_paths))

        stage_idx += 1
        stage = ProgressStage(stage_idx, total_steps, "Buy inference")
        stage.start("queuing batches")
        buy_preds, buy_model_info, buy_model_ref = infer(
            "buy",
            device,
            args.batch_size,
            bundle_override=buy_bundle_override,
            quiet=True,
            progress=lambda done, total: stage.update(
                completed=done,
                total=total,
                detail=f"{done:,}/{total:,} rows",
            ),
            dtype=precision_dtype,
            experiment2_zero_missing=bool(getattr(args, "experiment2", False)),
        )
        stage.end(
            f"{len(buy_preds.metadata):,} rows • hidden {buy_model_info['hidden_dim']}×{buy_model_info['num_layers']}L"
        )
        for line in buy_model_info["logs"]:
            if line.strip().startswith("⚠️"):
                print(f"    {line}")

        stage_idx += 1
        stage = ProgressStage(stage_idx, total_steps, "Sell inference")
        stage.start("queuing batches")
        sell_preds, sell_model_info, sell_model_ref = infer(
            "sell",
            device,
            args.batch_size,
            bundle_override=sell_bundle_override,
            quiet=True,
            progress=lambda done, total: stage.update(
                completed=done,
                total=total,
                detail=f"{done:,}/{total:,} rows",
            ),
            dtype=precision_dtype,
            sell_exit_weight=args.sell_exit_weight,
            sell_rl_weight=args.sell_rl_weight,
            experiment2_zero_missing=bool(getattr(args, "experiment2", False)),
        )
        stage.end(
            f"{len(sell_preds.metadata):,} rows • hidden {sell_model_info['hidden_dim']}×{sell_model_info['num_layers']}L"
        )
        for line in sell_model_info["logs"]:
            if line.strip().startswith("⚠️"):
                print(f"    {line}")
        stage_idx += 1
    else:
        import feature_builder_15m_buy as fb_buy  # noqa: WPF001
        import feature_builder_15m_sell as fb_sell  # noqa: WPF001

        total_steps = 7
        if args.feature_zero_scan:
            total_steps += 1
        stage_idx = 1

        print(header("Full Dataset Evaluation"))
        stage = ProgressStage(stage_idx, total_steps, "Load dataset")
        stage.start("reading file")
        raw_df_full, dataset_meta = load_full_dataset(args.data)
        rows_total = dataset_meta["rows"]
        percent_slice = float(args.dataset_percent)
        rows_used = rows_total
        detail = f"{rows_total:,} rows • {dataset_meta['path'].name}"
        if dataset_meta["missing_raw"]:
            detail += " (raw columns inferred)"
            stage.update(ratio=0.6, detail="inferring raw columns")
        else:
            stage.update(ratio=0.6, detail="validating columns")
        raw_df = raw_df_full
        if percent_slice < 100.0:
            rows_used = max(1, int(math.ceil(rows_total * (percent_slice / 100.0))))
            rows_used = min(rows_used, rows_total)
            if rows_used < rows_total:
                raw_df = raw_df.tail(rows_used).reset_index(drop=True)
                stage.update(
                    ratio=0.8,
                    detail=f"subset last {rows_used:,}/{rows_total:,} rows ({percent_slice:.1f}%)",
                )
        else:
            stage.update(ratio=0.8, detail="using full dataset")
        dataset_meta["rows_used"] = rows_used
        dataset_meta["percent_used"] = percent_slice
        detail = f"{rows_used:,}/{rows_total:,} rows • {dataset_meta['path'].name}"
        if dataset_meta["missing_raw"]:
            detail += " (raw columns inferred)"
        stage.end(detail)
        if dataset_meta["missing_raw"]:
            print(c("    ⚠️  Dataset lacked *_raw columns; using provided OHLC values as-is.", YELLOW))
        if rows_used < rows_total:
            print(
                c(
                    f"    ℹ️  Evaluating last {rows_used:,} rows ({percent_slice:.1f}% of dataset).",
                    CYAN,
                )
            )
        if "should_enter_label" in raw_df.columns:
            target_pos = int(pd.to_numeric(raw_df["should_enter_label"], errors="coerce").fillna(0.0).gt(0).sum())
            target_pct = (target_pos / rows_used * 100.0) if rows_used else float("nan")
            print(
                c(
                    f"    ℹ️  Target buy signals in window: {target_pos:,} ({target_pct:.1f}% of rows)",
                    CYAN,
                )
            )

        stage_idx += 1
        stage = ProgressStage(stage_idx, total_steps, "Build BUY bundle")
        stage.start("preparing features")
        pre_buy_candles = None
        if getattr(args, "full_normalize", False):
            norm_start = time.time()
            predictive_gen = _TRADING_PREDICTIVE_GENERATOR if experiment4 else None
            full_prepared = fb_buy.prepare_new_kline_dataframe(raw_df_full.copy(), predictive_generator=predictive_gen)
            full_norm = fb_buy.normalize_new_kline_features(full_prepared)
            pre_buy_candles = full_norm.tail(rows_used).reset_index(drop=True)
            print(
                "    • Full-normalize BUY: stats computed on full dataset "
                f"({len(full_norm):,} rows); evaluating last {rows_used:,} rows "
                f"in {time.time() - norm_start:.2f}s"
            )
        buy_bundle_override, buy_candles, buy_meta = build_mode_bundle(
            raw_df if pre_buy_candles is None else raw_df_full,
            fb_buy,
            "buy",
            progress=lambda ratio, detail: stage.update(ratio=ratio, detail=detail),
            match_trading=experiment4,
            pre_candles=pre_buy_candles,
        )
        candles_override = buy_candles
        stage.end(f"{buy_meta['sequences']:,} seq • {buy_meta['feature_dim']} feats")

        stage_idx += 1
        stage = ProgressStage(stage_idx, total_steps, "Build SELL bundle")
        stage.start("preparing features")
        pre_sell_candles = None
        if getattr(args, "full_normalize", False):
            norm_start = time.time()
            predictive_gen = _TRADING_PREDICTIVE_GENERATOR if experiment4 else None
            full_prepared = fb_sell.prepare_new_kline_dataframe(raw_df_full.copy(), predictive_generator=predictive_gen)
            full_norm = fb_sell.normalize_new_kline_features(full_prepared)
            pre_sell_candles = full_norm.tail(rows_used).reset_index(drop=True)
            print(
                "    • Full-normalize SELL: stats computed on full dataset "
                f"({len(full_norm):,} rows); evaluating last {rows_used:,} rows "
                f"in {time.time() - norm_start:.2f}s"
            )
        sell_bundle_override, _, sell_meta = build_mode_bundle(
            raw_df if pre_sell_candles is None else raw_df_full,
            fb_sell,
            "sell",
            progress=lambda ratio, detail: stage.update(ratio=ratio, detail=detail),
            match_trading=experiment4,
            pre_candles=pre_sell_candles,
        )
        stage.end(f"{sell_meta['sequences']:,} seq • {sell_meta['feature_dim']} feats")

        if getattr(args, "save_features", False):
            saved_paths = _save_feature_artifacts(
                buy_bundle=buy_bundle_override,
                sell_bundle=sell_bundle_override,
                candles=candles_override,
                label="dataset",
                timestamp_str=getattr(args, "_feature_dump_ts", None),
            )
            print("    • Saved feature artifacts:", ", ".join(str(p) for p in saved_paths))

        stage_idx += 1
        stage = ProgressStage(stage_idx, total_steps, "Buy inference")
        stage.start("queuing batches")
        buy_preds, buy_model_info, buy_model_ref = infer(
            "buy",
            device,
            args.batch_size,
            bundle_override=buy_bundle_override,
            quiet=True,
            progress=lambda done, total: stage.update(
                completed=done,
                total=total,
                detail=f"{done:,}/{total:,} rows",
            ),
            dtype=precision_dtype,
            experiment2_zero_missing=bool(getattr(args, "experiment2", False)),
        )
        stage.end(
            f"{len(buy_preds.metadata):,} rows • hidden {buy_model_info['hidden_dim']}×{buy_model_info['num_layers']}L"
        )
        for line in buy_model_info["logs"]:
            if line.strip().startswith("⚠️"):
                print(f"    {line}")

        stage_idx += 1
        stage = ProgressStage(stage_idx, total_steps, "Sell inference")
        stage.start("queuing batches")
        sell_preds, sell_model_info, sell_model_ref = infer(
            "sell",
            device,
            args.batch_size,
            bundle_override=sell_bundle_override,
            quiet=True,
            progress=lambda done, total: stage.update(
                completed=done,
                total=total,
                detail=f"{done:,}/{total:,} rows",
            ),
            dtype=precision_dtype,
            sell_exit_weight=args.sell_exit_weight,
            sell_rl_weight=args.sell_rl_weight,
            experiment2_zero_missing=bool(getattr(args, "experiment2", False)),
        )
        stage.end(
            f"{len(sell_preds.metadata):,} rows • hidden {sell_model_info['hidden_dim']}×{sell_model_info['num_layers']}L"
        )
        for line in sell_model_info["logs"]:
            if line.strip().startswith("⚠️"):
                print(f"    {line}")
        stage_idx += 1

    if args.zero_snippet_features:
        print(header("Snippet Zero Override"))
        buy_preds, applied_buy_zeroes, missing_buy_zeroes = _force_zero_features_by_name(
            "buy",
            buy_preds,
            buy_model_ref,
            SNIPPET_ZERO_FEATURES,
            device,
            args.batch_size,
            dtype=precision_dtype,
        )
        sell_preds, applied_sell_zeroes, missing_sell_zeroes = _force_zero_features_by_name(
            "sell",
            sell_preds,
            sell_model_ref,
            SNIPPET_ZERO_FEATURES,
            device,
            args.batch_size,
            dtype=precision_dtype,
        )
        forced_zero_features = {
            "requested": SNIPPET_ZERO_FEATURES,
            "applied": {"buy": applied_buy_zeroes, "sell": applied_sell_zeroes},
            "missing": {"buy": missing_buy_zeroes, "sell": missing_sell_zeroes},
        }
        print(
            "  • Buy zeroed: "
            + (", ".join(applied_buy_zeroes) if applied_buy_zeroes else "none")
        )
        print(
            "  • Sell zeroed: "
            + (", ".join(applied_sell_zeroes) if applied_sell_zeroes else "none")
        )
        if missing_buy_zeroes or missing_sell_zeroes:
            print(
                c(
                    "  • Missing features: buy [" + ", ".join(missing_buy_zeroes or []) + "] | "
                    "sell [" + ", ".join(missing_sell_zeroes or []) + "]",
                    YELLOW,
                )
            )

    stage_label = "Take-profit sweep" if experiment5_active else "Grid search & thresholds"
    stage = ProgressStage(stage_idx, total_steps, stage_label)
    stage.start("aligning predictions")
    buy_aligned, sell_aligned = align_buy_sell(buy_preds, sell_preds)

    FRAME_START = 0.15
    FRAME_SPAN = 0.15
    GRID_START = FRAME_START + FRAME_SPAN  # 0.30
    GRID_SPAN = 0.40
    STACKED_START = GRID_START + GRID_SPAN  # 0.70
    STACKED_SPAN = 0.25

    def _frame_progress(progress: float, detail: str) -> None:
        stage.update(
            ratio=FRAME_START + FRAME_SPAN * progress,
            detail=f"building prediction frame — {detail}",
        )

    pred_df = _prepare_prediction_frame(buy_aligned, sell_aligned, progress_fn=_frame_progress)
    use_abs_thresholds = bool(args.unseen)
    workers = _grid_worker_count(args)

    if experiment5_active:
        def _tp_progress(done: int, total: int) -> None:
            pct = done / total if total else 0.0
            detail = f"take-profit grid {done:,}/{total:,} combos"
            stage.update(ratio=GRID_START + GRID_SPAN * pct, detail=detail)

        buy_conf_arr = buy_aligned.confidence.astype(np.float32)
        buy_specs = _build_buy_threshold_specs(
            buy_conf_arr,
            override=getattr(args, "buy_threshold", None),
            use_absolute_levels=use_abs_thresholds,
        )
        tp_candidates = TAKE_PROFIT_PCT_GRID if (experiment5_auto_tp or experiment5_tp_value is None) else [experiment5_tp_value]
        sl_candidates = STOP_LOSS_PCT_GRID
        if getattr(args, "take_loss_pct", None) is not None:
            sl_candidates = [float(getattr(args, "take_loss_pct"))]

        best_tp, tp_grid, tp_trades = _take_profit_grid_search(
            pred_df,
            buy_aligned=buy_aligned,
            buy_specs=buy_specs,
            tp_candidates=tp_candidates,
            sl_candidates=sl_candidates,
            progress_fn=_tp_progress,
            extra_buy_below=_resolve_buy_low_cutoff(None),
        )
        stage.end(f"{len(tp_trades):,} trades (take-profit sweep)")

        if not best_tp:
            print("\n⚠️  Take-profit sweep produced no trades.")
            return

        buy_thresh = float(best_tp.get("buy_threshold", float("nan")))
        tp_pct = float(best_tp.get("take_profit_pct", float("nan")))
        summary = summarize_trades(
            tp_trades,
            buy_aligned=buy_aligned,
            buy_threshold=buy_thresh,
            sell_aligned=None,
            sell_threshold=None,
        )
        summary["take_profit_pct"] = tp_pct
        summary["take_loss_pct"] = float(best_tp.get("take_loss_pct", getattr(args, "take_loss_pct", float("nan")))) if best_tp else getattr(args, "take_loss_pct", None)
        min_trade = float(tp_trades["net_return"].min()) if not tp_trades.empty else float("nan")
        max_trade = float(tp_trades["net_return"].max()) if not tp_trades.empty else float("nan")
        # In take-profit mode, treat max drawdown as the worst single-trade ROI (user expectation),
        # while preserving equity drawdown separately for reference.
        if np.isfinite(min_trade):
            summary["equity_max_drawdown"] = summary.get("max_drawdown", float("nan"))
            summary["max_drawdown"] = min_trade
        summary["single_trade_drawdown"] = min_trade
        summary["worst_trade_roi"] = min_trade
        summary["best_trade_roi"] = max_trade
        label_parts = ["SELL model disabled; exits at take-profit"]
        if getattr(args, "take_loss_pct", None):
            label_parts.append(f"stop-loss {getattr(args, 'take_loss_pct'):.3f}%")
        print_summary(
            summary,
            buy_thresh,
            None,
            title="Take-Profit Trade Summary",
            threshold_label="; ".join(label_parts),
        )
        if np.isfinite(min_trade):
            print(
                "  • Per-trade ROI range: worst {worst:.3f}% | best {best:.3f}%".format(
                    worst=min_trade,
                    best=max_trade,
                )
            )
        print(
            "  • Take-profit target: {tp:.3f}% | stop-loss: {sl} | combinations evaluated: {combos:,}".format(
                tp=tp_pct,
                sl=(f"{summary.get('take_loss_pct'):.3f}%" if summary.get("take_loss_pct") is not None and np.isfinite(summary.get("take_loss_pct")) else "none"),
                combos=len(tp_grid),
            )
        )
        if not tp_grid.empty:
            top_tp = tp_grid.sort_values(
                ["total_roi", "profit_factor", "trimmed_mean_roi"],
                ascending=[False, False, False],
            ).head(5)
            print(header("Top Take-Profit Combos"))
            for _, row in top_tp.iterrows():
                quant = row.get("buy_quantile")
                quant_label = f"p{int(float(quant) * 100):02d}" if isinstance(quant, (float, np.floating)) and np.isfinite(quant) else "abs"
                print(
                    "  • buy {bt:.4f} ({ql}) | tp {tp:.2f}% | sl {sl} | trades {tr:d} | total {tot} | PF {pf}".format(
                        bt=row.get("buy_threshold", float("nan")),
                        ql=quant_label,
                        tp=row.get("take_profit_pct", float("nan")),
                        sl=(f"{row.get('take_loss_pct'):.2f}%" if np.isfinite(row.get("take_loss_pct", np.nan)) else "none"),
                        tr=int(row.get("trades", 0)),
                        tot=format_number(row.get("total_roi", float("nan")), suffix="%"),
                        pf=format_number(row.get("profit_factor", float("nan")), precision=2),
                    )
                )

        if args.trade_output:
            output_path = Path(args.trade_output)
            payload: Dict[str, Any] = {
                "mode": "experiement5_take_profit",
                "thresholds": {
                    "buy": buy_thresh,
                    "sell": None,
                    "take_profit_pct": tp_pct,
                    "take_loss_pct": getattr(args, "take_loss_pct", None),
                    "source": "tp_grid_auto" if (experiment5_auto_tp or experiment5_tp_value is None) else "tp_fixed",
                },
                "summary": summary,
                "grid_best": best_tp,
                "grid": tp_grid.to_dict(orient="records") if isinstance(tp_grid, pd.DataFrame) else None,
                "trades": _df_to_records(tp_trades),
                "candles": _df_to_records(pred_df),
            }
            try:
                if str(output_path).endswith(".gz"):
                    import gzip

                    with gzip.open(output_path, "wt", encoding="utf-8") as f:
                        json.dump(payload, f, default=str)
                else:
                    with open(output_path, "w", encoding="utf-8") as f:
                        json.dump(payload, f, ensure_ascii=False, default=str)
                print(f"\nSaved take-profit trade output to {output_path}")
            except Exception as exc:  # noqa: BLE001
                print(c(f"⚠️ Failed to write take-profit output to {output_path}: {exc}", YELLOW))

        return

    def _grid_progress(done: int, total: int) -> None:
        pct = done / total if total else 0.0
        detail = f"grid {done:,}/{total:,} combos"
        stage.update(ratio=GRID_START + GRID_SPAN * pct, detail=detail)

    best, grid = grid_search(
        buy_aligned,
        sell_aligned,
        pred_df,
        progress_fn=_grid_progress,
        use_absolute_levels=use_abs_thresholds,
        max_workers=workers,
        tp_weights=args.grid_sell_tp,
        hazard_weights=args.grid_sell_hazard,
        rl_weights=args.grid_sell_rl,
    )

    experiment_cutoff_cache: Dict[Tuple[float, float, str], Optional[float]] = {}
    def _select_experiment_cutoff(
        buy_thr: float,
        sell_thr: float,
        *,
        objective: str = "total_roi",
        simulate_fn: Callable[..., Tuple[pd.DataFrame, Any]] = _simulate_trades,
    ) -> Optional[float]:
        if not experiment_requested:
            return None
        key = (float(buy_thr), float(sell_thr), objective)
        if key in experiment_cutoff_cache:
            return experiment_cutoff_cache[key]

        # Baseline performance without experiment
        baseline_trades, _ = simulate_fn(pred_df, float(buy_thr), float(sell_thr))
        baseline_summary = summarize_trades(baseline_trades)
        baseline_value = _objective_value(baseline_summary, objective)

        cutoff, cutoff_summary = _find_experiment_cutoff(
            pred_df,
            float(buy_thr),
            float(sell_thr),
            simulate_fn=simulate_fn,
            objective_fn=lambda s: _objective_value(s, objective),
        )
        if cutoff is None or cutoff_summary is None:
            experiment_cutoff_cache[key] = None
            return None

        cutoff_value = _objective_value(cutoff_summary, objective)
        if not (np.isfinite(cutoff_value) and cutoff_value > baseline_value):
            experiment_cutoff_cache[key] = None
            return None

        experiment_cutoff_cache[key] = cutoff
        return cutoff

    experiment_cutoff = _resolve_buy_low_cutoff(None)
    pf_best: Optional[Dict[str, Any]] = None
    pf_low_best: Optional[Dict[str, Any]] = None
    pf_grid: Optional[pd.DataFrame] = None
    if isinstance(grid, pd.DataFrame) and not grid.empty and "profit_factor" in grid.columns:
        pf_grid = grid.replace([np.inf, -np.inf], np.nan)
        pf_grid = pf_grid[np.isfinite(pf_grid["profit_factor"])]
        if not pf_grid.empty:
            max_total_roi = float(np.nanmax(pf_grid["total_roi"]))
            roi_floor = 0.70 * max_total_roi
            pf_grid = pf_grid[pf_grid["total_roi"] >= roi_floor]
            if not pf_grid.empty:
                pf_best = pf_grid.sort_values(
                    ["profit_factor", "total_roi"],
                    ascending=[False, False],
                ).iloc[0].to_dict()
        if experiment_cutoff is not None:
            pf_grid_low = pf_grid[pf_grid["buy_threshold"] <= experiment_cutoff]
            if not pf_grid_low.empty:
                pf_low_best = pf_grid_low.sort_values(
                    ["profit_factor", "total_roi"],
                    ascending=[False, False],
                ).iloc[0].to_dict()

    stage.update(ratio=STACKED_START, detail="stacked grid search")

    def _stacked_progress(done: int, total: int) -> None:
        pct = done / total if total else 0.0
        detail = f"stacked grid {done:,}/{total:,} combos"
        stage.update(ratio=STACKED_START + STACKED_SPAN * pct, detail=detail)

    stacked_best, stacked_grid = grid_search(
        buy_aligned,
        sell_aligned,
        pred_df,
        simulate_fn=_simulate_trades_stacked,
        progress_fn=_stacked_progress,
        use_absolute_levels=use_abs_thresholds,
        max_workers=workers,
        tp_weights=args.grid_sell_tp,
        hazard_weights=args.grid_sell_hazard,
        rl_weights=args.grid_sell_rl,
    )

    min_balanced_avg_win_hold = 100.0
    balanced_best = select_balanced_threshold(
        grid,
        min_avg_win_hold_minutes=min_balanced_avg_win_hold,
    )

    stage.end("grid search complete")

    def _to_python_scalars(record: Optional[Dict[str, Any]]) -> Optional[Dict[str, Any]]:
        if record is None:
            return None
        converted: Dict[str, Any] = {}
        for key, value in record.items():
            if isinstance(value, (np.floating, np.integer)):
                converted[key] = float(value)
            else:
                converted[key] = value
        return converted

    balanced_best = _to_python_scalars(balanced_best)

    if not best:
        stage.end("no valid combinations")
        print("\n⚠️ Grid search produced no valid trade combinations.")
        return

    best = dict(best)
    grid_best_buy = float(best["buy_threshold"])
    grid_best_sell = float(best["sell_threshold"])
    grid_best_total = float(best.get("total_roi", 0.0))
    grid_best_tp = best.get("tp_weight", float("nan"))
    grid_best_hz = best.get("hazard_weight", float("nan"))
    grid_best_rl = best.get("rl_weight", float("nan"))
    sel_tp_weight = None if not np.isfinite(grid_best_tp) else float(grid_best_tp)
    sel_hz_weight = None if not np.isfinite(grid_best_hz) else float(grid_best_hz)
    sel_rl_weight = None if not np.isfinite(grid_best_rl) else float(grid_best_rl)
    threshold_source = "grid search best (total ROI)"

    stage.update(ratio=0.95, detail="selecting thresholds")
    buy_thresh, sell_thresh, threshold_source, cli_used = _apply_cli_threshold_overrides(
        args,
        buy_aligned.confidence.astype(np.float32),
        sell_aligned.confidence.astype(np.float32),
        grid_best_buy,
        grid_best_sell,
        threshold_source,
    )

    if experiment_requested:
        exp_cutoff = _select_experiment_cutoff(buy_thresh, sell_thresh)
        if exp_cutoff is not None:
            _set_experiment_buy_low_cutoff(exp_cutoff)
            experiment_cutoff = exp_cutoff
            print(
                c(
                    f"  • Experiment low-confidence cutoff auto-selected at {exp_cutoff:.4f} (max ROI sweep on low scores).",
                    MAGENTA,
                )
            )
        else:
            _set_experiment_buy_low_cutoff(experiment_buy_below)
            experiment_cutoff = experiment_buy_below
            print(c("  • Experiment cutoff fallback in use.", MAGENTA))
        if pf_grid is not None and experiment_cutoff is not None:
            pf_grid_low = pf_grid[pf_grid["buy_threshold"] <= experiment_cutoff]
            if not pf_grid_low.empty:
                pf_low_best = pf_grid_low.sort_values(
                    ["profit_factor", "total_roi"],
                    ascending=[False, False],
                ).iloc[0].to_dict()

    stage_idx += 1
    stage = ProgressStage(stage_idx, total_steps, "Adaptive schedule replay")
    stage.start("initialising")

    def _adaptive_progress(ratio: float, detail: str) -> None:
        stage.update(ratio=ratio, detail=detail)

    if args.adaptive_period_grid:
        adaptive_report, adaptive_grid_rows = run_adaptive_period_grid(
            pred_df,
            base_buy=buy_thresh,
            base_sell=sell_thresh,
            period_grid=args.adaptive_period_grid,
            min_trades=args.adaptive_summary_min_trades,
            progress_fn=_adaptive_progress,
        )
        if adaptive_report and adaptive_grid_rows:
            adaptive_report.setdefault("period_grid_results", adaptive_grid_rows)
    else:
        adaptive_report = compute_adaptive_threshold_summary(
            pred_df,
            base_buy=buy_thresh,
            base_sell=sell_thresh,
            lookback=args.adaptive_summary_lookback,
            step=args.adaptive_summary_step,
            min_trades=args.adaptive_summary_min_trades,
            progress_fn=_adaptive_progress,
        )

    status_detail = "complete" if adaptive_report else "skipped"
    stage.update(ratio=0.95, detail=status_detail)
    stage.update(ratio=0.98, detail="simulating trades")
    sim_with_weights = lambda df, b, s, extra_buy_below=None: _simulate_trades(
        df,
        b,
        s,
        tp_weight=sel_tp_weight,
        hazard_weight=sel_hz_weight,
        rl_weight=sel_rl_weight,
        extra_buy_below=extra_buy_below,
    )

    main_cutoff = _select_experiment_cutoff(buy_thresh, sell_thresh, objective="total_roi", simulate_fn=sim_with_weights)
    trade_df, open_trade = _simulate_trades(
        pred_df,
        buy_thresh,
        sell_thresh,
        tp_weight=sel_tp_weight,
        hazard_weight=sel_hz_weight,
        rl_weight=sel_rl_weight,
        extra_buy_below=main_cutoff,
    )
    if experiment_requested:
        _set_experiment_buy_low_cutoff(main_cutoff)
    stage.end(f"{len(trade_df):,} trades")
    stage_idx += 1

    if trade_df.empty:
        print("\n⚠️ No trades triggered with the selected thresholds.")
        return

    summary = summarize_trades(
        trade_df,
        buy_aligned=buy_aligned,
        buy_threshold=buy_thresh,
        sell_aligned=sell_aligned,
        sell_threshold=sell_thresh,
    )
    summary["experiment_cutoff"] = main_cutoff
    if "threshold_hits" in summary:
        open_hits = 1 if open_trade else 0
        suppressed = max(summary["threshold_hits"] - summary["trades"] - open_hits, 0)
        summary["threshold_open_hits"] = open_hits
        summary["threshold_closed_hits"] = summary["trades"]
        summary["threshold_suppressed_hits"] = suppressed
    print_summary(summary, buy_thresh, sell_thresh)

    if experiment4 and not args.unseen and not args.unseen_inference:
        print(header("Experiment4 Variant Impact"))
        variant_specs = [
            ("baseline", True, False, "Trading predictive, sell alignment off (default)"),
            ("align_only", True, True, "Trading predictive + sell alignment"),
            ("no_trading_pred", False, False, "Disable trading predictive; sell alignment off"),
            ("align_only_no_trading", False, True, "Disable trading predictive; sell alignment on"),
        ]
        variant_results: List[Dict[str, Any]] = []

        for key, match_trading_flag, align_flag, desc in variant_specs:
            try:
                buy_bundle_v, _, _ = build_mode_bundle(
                    raw_df,
                    fb_buy,
                    "buy",
                    match_trading=match_trading_flag,
                    align_live_markers=align_flag,
                )
                sell_bundle_v, _, _ = build_mode_bundle(
                    raw_df,
                    fb_sell,
                    "sell",
                    match_trading=match_trading_flag,
                    align_live_markers=align_flag,
                )
                buy_preds_v, _, _ = infer(
                    "buy",
                    device,
                    args.batch_size,
                    bundle_override=buy_bundle_v,
                    quiet=True,
                    dtype=precision_dtype,
                    experiment2_zero_missing=bool(getattr(args, "experiment2", False)),
                )
                sell_preds_v, _, _ = infer(
                    "sell",
                    device,
                    args.batch_size,
                    bundle_override=sell_bundle_v,
                    quiet=True,
                    dtype=precision_dtype,
                    sell_exit_weight=args.sell_exit_weight,
                    sell_rl_weight=args.sell_rl_weight,
                    experiment2_zero_missing=bool(getattr(args, "experiment2", False)),
                )
                buy_aligned_v, sell_aligned_v = align_buy_sell(buy_preds_v, sell_preds_v)
                pred_df_v = _prepare_prediction_frame(buy_aligned_v, sell_aligned_v)
                best_v, grid_v = grid_search(
                    buy_aligned_v,
                    sell_aligned_v,
                    pred_df_v,
                    max_workers=workers,
                    tp_weights=args.grid_sell_tp,
                    hazard_weights=args.grid_sell_hazard,
                    rl_weights=args.grid_sell_rl,
                )
                if not best_v:
                    variant_results.append({"key": key, "desc": desc, "error": "grid empty"})
                    continue
                buy_thr_v = float(best_v["buy_threshold"])
                sell_thr_v = float(best_v["sell_threshold"])
                tp_v = best_v.get("tp_weight", float("nan"))
                hz_v = best_v.get("hazard_weight", float("nan"))
                rl_v = best_v.get("rl_weight", float("nan"))
                tp_v = None if not np.isfinite(tp_v) else float(tp_v)
                hz_v = None if not np.isfinite(hz_v) else float(hz_v)
                rl_v = None if not np.isfinite(rl_v) else float(rl_v)
                trades_v, _ = _simulate_trades(
                    pred_df_v,
                    buy_thr_v,
                    sell_thr_v,
                    tp_weight=tp_v,
                    hazard_weight=hz_v,
                    rl_weight=rl_v,
                )
                summary_v = summarize_trades(
                    trades_v,
                    buy_aligned=buy_aligned_v,
                    buy_threshold=buy_thr_v,
                    sell_aligned=sell_aligned_v,
                    sell_threshold=sell_thr_v,
                )
                variant_results.append(
                    {
                        "key": key,
                        "desc": desc,
                        "total_profit": float(summary_v.get("total_profit", float("nan"))),
                        "trades": int(summary_v.get("trades", len(trades_v))),
                    }
                )
            except Exception as exc:  # noqa: BLE001
                variant_results.append({"key": key, "desc": desc, "error": str(exc)})

        baseline_profit = next(
            (v.get("total_profit") for v in variant_results if v.get("key") == "baseline" and "total_profit" in v),
            None,
        )
        for v in variant_results:
            if baseline_profit is None or "total_profit" not in v:
                v["delta_vs_baseline"] = float("nan")
            else:
                v["delta_vs_baseline"] = float(v["total_profit"] - baseline_profit)

        def _sort_key(rec: Dict[str, Any]) -> float:
            delta = rec.get("delta_vs_baseline")
            if delta is None or not np.isfinite(delta):
                return float("inf")
            return delta

        ranked = sorted(variant_results, key=_sort_key)
        for rec in ranked:
            if "error" in rec:
                print(f"  • {rec['desc']}: error={rec['error']}")
                continue
            delta = rec.get("delta_vs_baseline", float("nan"))
            delta_str = f"{delta:+.3f}%" if np.isfinite(delta) else "n/a"
            print(
                f"  • {rec['desc']}: total_profit={rec.get('total_profit', float('nan')):.3f}% "
                f"| trades={rec.get('trades', 0)} | Δ vs baseline {delta_str}"
            )
        worst = next((rec for rec in ranked if "total_profit" in rec), None)
        if worst and baseline_profit is not None and np.isfinite(baseline_profit):
            drop = baseline_profit - worst.get("total_profit", float("nan"))
            if np.isfinite(drop):
                print(
                    f"  → Largest reduction: {worst.get('desc')} (drop {drop:.3f}% vs baseline {baseline_profit:.3f}%)"
                )

    # Profit-factor-optimal thresholds (from grid)
    pf_df: Optional[pd.DataFrame] = None
    pf_low_df: Optional[pd.DataFrame] = None
    pf_low_summary = None
    if pf_best is not None:
        pf_buy = float(pf_best.get("buy_threshold", buy_thresh))
        pf_sell = float(pf_best.get("sell_threshold", sell_thresh))
        pf_cutoff = _select_experiment_cutoff(pf_buy, pf_sell, objective="profit_factor")
        pf_df, pf_open = _simulate_trades(pred_df, pf_buy, pf_sell, extra_buy_below=pf_cutoff)
        if pf_df.empty:
            print(header("Profit Factor-Optimal Trade Summary"))
            print("  ⚠️ Profit-factor grid winner produced no completed trades in this window.")
        else:
            pf_summary = summarize_trades(
                pf_df,
                buy_aligned=buy_aligned,
                buy_threshold=pf_buy,
                sell_aligned=sell_aligned,
                sell_threshold=pf_sell,
            )
            pf_summary["experiment_cutoff"] = pf_cutoff
            print_summary(pf_summary, pf_buy, pf_sell, title="Profit Factor-Optimal Trade Summary")
            if pf_open:
                pf_ts = format_timestamp(pf_open["buy_timestamp"])
                print(
                    "  • Open trade pending since {ts} | entry {price:.4f} | hold {hold:.1f} min".format(
                        ts=pf_ts,
                        price=pf_open["entry_price"],
                        hold=pf_open["hold_minutes"],
                    )
                )
    else:
        pf_summary = None

    if pf_low_best is not None:
        pf_low_buy = float(pf_low_best.get("buy_threshold", buy_thresh))
        pf_low_sell = float(pf_low_best.get("sell_threshold", sell_thresh))
        pf_low_cutoff = _select_experiment_cutoff(pf_low_buy, pf_low_sell, objective="profit_factor")
        pf_low_df, pf_low_open = _simulate_trades(pred_df, pf_low_buy, pf_low_sell, extra_buy_below=pf_low_cutoff)
        if pf_low_df.empty:
            print(header("Profit Factor-Optimal (Low Buy Threshold)"))
            print("  ⚠️ Profit-factor low-threshold winner produced no completed trades in this window.")
        else:
            pf_low_summary = summarize_trades(
                pf_low_df,
                buy_aligned=buy_aligned,
                buy_threshold=pf_low_buy,
                sell_aligned=sell_aligned,
                sell_threshold=pf_low_sell,
            )
            pf_low_summary["experiment_cutoff"] = pf_low_cutoff
            print_summary(
                pf_low_summary,
                pf_low_buy,
                pf_low_sell,
                title="Profit Factor-Optimal (Low Buy Threshold)",
            )
            if pf_low_open:
                pf_low_ts = format_timestamp(pf_low_open["buy_timestamp"])
                print(
                    "  • Open trade pending since {ts} | entry {price:.4f} | hold {hold:.1f} min".format(
                        ts=pf_low_ts,
                        price=pf_low_open["entry_price"],
                        hold=pf_low_open["hold_minutes"],
                    )
                )

    # If explicit CLI thresholds were provided, always show their trade summary
    # even when the operating thresholds come from grid search.
    cli_buy_arg = getattr(args, "buy_threshold", None)
    cli_sell_arg = getattr(args, "sell_threshold", None)
    if cli_buy_arg is not None and cli_sell_arg is not None:
        try:
            cli_buy = float(cli_buy_arg)
            cli_sell = float(cli_sell_arg)
        except Exception:  # noqa: BLE001
            cli_buy = cli_sell = None
        if cli_buy is not None and cli_sell is not None:
            cli_buy = float(np.clip(cli_buy, 0.0, 1.0))
            cli_sell = float(np.clip(cli_sell, 0.0, 1.0))
            if not (np.isclose(cli_buy, buy_thresh) and np.isclose(cli_sell, sell_thresh)):
                cli_cutoff = _select_experiment_cutoff(cli_buy, cli_sell, objective="total_roi")
                cli_trade_df, cli_open = _simulate_trades(pred_df, cli_buy, cli_sell, extra_buy_below=cli_cutoff)
                cli_summary = summarize_trades(
                    cli_trade_df,
                    buy_aligned=buy_aligned,
                    buy_threshold=cli_buy,
                    sell_aligned=sell_aligned,
                    sell_threshold=cli_sell,
                )
                cli_summary["experiment_cutoff"] = cli_cutoff
                print_summary(
                    cli_summary,
                    cli_buy,
                    cli_sell,
                    title="CLI Trade Summary (explicit thresholds)",
                )
                if cli_open:
                    cli_ts = format_timestamp(cli_open["buy_timestamp"])
                    print(
                        "  • Open trade pending since {ts} | entry {price:.4f} | hold {hold:.1f} min".format(
                            ts=cli_ts,
                            price=cli_open["entry_price"],
                            hold=cli_open["hold_minutes"],
                        )
                    )

    balanced_summary: Optional[Dict[str, Any]] = None
    balanced_trade_df: Optional[pd.DataFrame] = None
    balanced_buy_thresh = None
    balanced_sell_thresh = None
    if balanced_best is not None:
        balanced_buy_thresh = float(balanced_best.get("buy_threshold", grid_best_buy))
        balanced_sell_thresh = float(balanced_best.get("sell_threshold", grid_best_sell))
        balanced_cutoff = _select_experiment_cutoff(balanced_buy_thresh, balanced_sell_thresh, objective="total_roi")
        balanced_trade_df, _ = _simulate_trades(
            pred_df,
            balanced_buy_thresh,
            balanced_sell_thresh,
            extra_buy_below=balanced_cutoff,
        )
        if balanced_trade_df.empty:
            print(header("Balanced Trade Summary"))
            print("  ⚠️ Balanced thresholds produced no completed trades in the evaluation window.")
        else:
            balanced_summary = summarize_trades(
                balanced_trade_df,
                buy_aligned=buy_aligned,
                buy_threshold=balanced_buy_thresh,
                sell_aligned=sell_aligned,
                sell_threshold=balanced_sell_thresh,
            )
            balanced_summary["experiment_cutoff"] = balanced_cutoff
            print_summary(balanced_summary, balanced_buy_thresh, balanced_sell_thresh, title="Balanced Trade Summary")
    else:
        print(header("Balanced Trade Summary"))
        print(
            "  ⚠️ No trade combinations met the average win hold > {:.0f} min requirement.".format(
                min_balanced_avg_win_hold
            )
        )

    if args.feature_zero_scan:
        stage_idx += 1
        stage = ProgressStage(stage_idx, total_steps, "Feature zero scan")
        stage.start("sampling features")

        def _feature_zero_progress(ratio: float, detail: str) -> None:
            stage.update(ratio=ratio, detail=detail)

        feature_zero_report = run_feature_zero_scan(
            args=args,
            device=device,
            batch_size=args.batch_size,
            buy_preds=buy_aligned,
            sell_preds=sell_aligned,
            buy_model=buy_model_ref,
            sell_model=sell_model_ref,
            buy_threshold=buy_thresh,
            sell_threshold=sell_thresh,
            base_summary=summary,
            progress_fn=_feature_zero_progress,
            dtype=precision_dtype,
        )
        stage.end("complete")

    print_adaptive_threshold_summary(
        adaptive_report,
        base_buy=buy_thresh,
        base_sell=sell_thresh,
    )

    stacked_debug_events = [] if args.stacked_debug_log else None
    stacked_buy_best = float(stacked_best.get("buy_threshold", buy_thresh)) if stacked_best else buy_thresh
    stacked_sell_best = float(stacked_best.get("sell_threshold", sell_thresh)) if stacked_best else sell_thresh
    stacked_cutoff = _select_experiment_cutoff(stacked_buy_best, stacked_sell_best)
    stacked_df, stacked_open_trades = _simulate_trades_stacked(
        pred_df,
        stacked_buy_best,
        stacked_sell_best,
        extra_buy_below=stacked_cutoff,
        debug_events=stacked_debug_events,
    )
    if stacked_df.empty:
        print(header("Stacked Trade Summary (allowing concurrent positions)"))
        if stacked_open_trades:
            print(
                "  ⚠️  No stacked trades have closed yet; {} position(s) remain open.".format(
                    len(stacked_open_trades)
                )
            )
        else:
            print("  ⚠️  No stacked trades within the current evaluation window.")
    else:
        stacked_summary = summarize_trades(
            stacked_df,
            buy_aligned=buy_aligned,
            buy_threshold=stacked_buy_best,
            sell_aligned=sell_aligned,
            sell_threshold=stacked_sell_best,
        )
        print_summary(
            stacked_summary,
            stacked_buy_best,
            stacked_sell_best,
            title="Stacked Trade Summary (allowing concurrent positions)",
        )
        if stacked_best:
            print(
                "  • Grid-optimal stacked thresholds: buy {bt:.4f} | sell {st:.4f} (total ROI {roi:.3f}%, trades {trades:.0f})".format(
                    bt=stacked_buy_best,
                    st=stacked_sell_best,
                    roi=stacked_best.get("total_roi", float("nan")),
                    trades=stacked_best.get("trades", float("nan")),
                )
            )
    if stacked_open_trades:
        avg_open_hold = float(
            np.mean([trade["hold_minutes"] for trade in stacked_open_trades if np.isfinite(trade["hold_minutes"])])
        )
        print(
            "  • Open stacked positions: {} | avg hold {:.1f} minutes".format(
                len(stacked_open_trades),
                avg_open_hold if np.isfinite(avg_open_hold) else float("nan"),
            )
        )
        preview = sorted(stacked_open_trades, key=lambda t: t["buy_timestamp"])[:3]
        for trade in preview:
            ts_out = format_timestamp(trade["buy_timestamp"])
            print(
                "    - since {ts} | entry {price:.4f} | hold {hold:.1f} min | conf {conf:.3f}".format(
                    ts=ts_out,
                    price=trade["entry_price"],
                    hold=trade["hold_minutes"],
                    conf=trade["buy_confidence"],
                )
            )
        if len(stacked_open_trades) > len(preview):
            print(f"    … {len(stacked_open_trades) - len(preview)} additional open positions not shown")
        final_ts_str = format_timestamp(pred_df["timestamp"].iloc[-1])
        print(
            "    (No sell signal >= {thr:.4f} before dataset cutoff {cutoff} UTC, so these remain open.)".format(
                thr=stacked_sell_best,
                cutoff=final_ts_str,
            )
        )

    if stacked_debug_events is not None and args.stacked_debug_log:
        args.stacked_debug_log.parent.mkdir(parents=True, exist_ok=True)
        pd.DataFrame(stacked_debug_events).to_csv(args.stacked_debug_log, index=False)
        print(f"Stacked debug log written to {args.stacked_debug_log}")

    # Optional machine-readable export
    if args.trade_output:
        output_path = Path(args.trade_output)
        payload: Dict[str, Any] = {
            "thresholds": {
                "buy": buy_thresh,
                "sell": sell_thresh,
                "source": threshold_source,
            },
            "summary": summary,
            "profit_factor_optimal": pf_summary,
            "grid_best": best,
            "grid_profit_factor_best": pf_best,
            "trades": _df_to_records(trade_df),
            "candles": _df_to_records(pred_df),
        }
        try:
            if str(output_path).endswith(".gz"):
                import gzip

                with gzip.open(output_path, "wt", encoding="utf-8") as f:
                    json.dump(payload, f)
            else:
                with open(output_path, "w", encoding="utf-8") as f:
                    json.dump(payload, f, ensure_ascii=False)
            print(f"\nSaved trade output to {output_path}")
        except Exception as exc:  # noqa: BLE001
            print(c(f"⚠️ Failed to write trade output to {output_path}: {exc}", YELLOW))

    print_top_table(grid, title="Threshold Grid Top Picks")
    print_recall_leader_summary(grid, title="Recall-Focused Threshold Leaders")
    print_top_table(stacked_grid, title="Stacked Grid Top Picks")
    print_recall_leader_summary(stacked_grid, title="Stacked Recall-Focused Leaders")

    adaptive_classification = compute_adaptive_classification_metrics(adaptive_report, buy_aligned, sell_aligned)
    adaptive_gating = evaluate_adaptive_gating(adaptive_report, adaptive_classification)
    static_classification = {
        "buy": _compute_buy_threshold_metrics(buy_aligned, buy_thresh),
        "sell": _compute_sell_threshold_metrics(sell_aligned, sell_thresh),
    }
    if adaptive_classification:
        print(header("Adaptive Classification Metrics"))
        buy_metrics = adaptive_classification.get("buy") or {}
        sell_metrics = adaptive_classification.get("sell") or {}
        if buy_metrics:
            print(
                "  • Buy: recall {rec:.1f}% | precision {prec:.1f}% | F1 {f1:.1f}% | accuracy {acc:.1f}%".format(
                    rec=buy_metrics.get("recall", 0.0) * 100.0,
                    prec=buy_metrics.get("precision", 0.0) * 100.0,
                    f1=buy_metrics.get("f1", 0.0) * 100.0,
                    acc=buy_metrics.get("accuracy", 0.0) * 100.0,
                )
            )
        if sell_metrics:
            print(
                "  • Sell: recall {rec:.1f}% | precision {prec:.1f}% | F1 {f1:.1f}% | accuracy {acc:.1f}%".format(
                    rec=sell_metrics.get("recall", 0.0) * 100.0,
                    prec=sell_metrics.get("precision", 0.0) * 100.0,
                    f1=sell_metrics.get("f1", 0.0) * 100.0,
                    acc=sell_metrics.get("accuracy", 0.0) * 100.0,
                )
            )

    walk_results, walk_aggregates, walk_gating = conduct_walk_forward(
        pred_df,
        buy_aligned,
        sell_aligned,
        max_workers=args.grid_workers,
        exit_weights=args.grid_sell_tp,
        rl_weights=args.grid_sell_rl,
    )
    print_walk_forward_report(walk_results, walk_aggregates, walk_gating)
    print_adaptive_walk_forward_report(adaptive_report, adaptive_gating)

    def _print_alt_summary(row: pd.Series, title: str) -> None:
        if row.empty:
            return
        b_val = float(row["buy_threshold"])
        s_val = float(row["sell_threshold"])
        if np.isclose(b_val, buy_thresh) and np.isclose(s_val, sell_thresh):
            return
        alt_cutoff = _select_experiment_cutoff(
            b_val,
            s_val,
            objective="mean_roi" if title == "Top Mean ROI Threshold" else "trades",
        )
        trades_alt, _ = _simulate_trades(pred_df, b_val, s_val, extra_buy_below=alt_cutoff)
        if trades_alt.empty:
            return
        alt_summary = summarize_trades(
            trades_alt,
            buy_aligned=buy_aligned,
            buy_threshold=b_val,
            sell_aligned=sell_aligned,
            sell_threshold=s_val,
        )
        alt_summary["experiment_cutoff"] = alt_cutoff
        if "threshold_hits" in alt_summary:
            alt_summary["threshold_open_hits"] = 0
            alt_summary["threshold_closed_hits"] = alt_summary["trades"]
            suppressed = max(alt_summary["threshold_hits"] - alt_summary["trades"], 0)
            alt_summary["threshold_suppressed_hits"] = suppressed
        print_summary(alt_summary, b_val, s_val, title=title)

    if not grid.empty and np.isfinite(grid["mean_roi"]).any():
        top_mean_row = grid.loc[grid["mean_roi"].idxmax()]
        _print_alt_summary(top_mean_row, "Top Mean ROI Threshold")
    if not grid.empty and np.isfinite(grid["trades"]).any():
        top_count_row = grid.loc[grid["trades"].idxmax()]
        _print_alt_summary(top_count_row, "Top Trade Count Threshold")
    best_record = grid.iloc[0]
    print(header("Comparison to grid search range"))
    print(
        f"  Best in range: Buy={best_record['buy_quantile']:.2f}, Sell={best_record['sell_quantile']:.2f} "
        f"(total ROI {format_number(best_record['total_roi'], suffix='%')} | trimmed {format_number(best_record['trimmed_mean_roi'], suffix='%')})"
    )
    thresholds_match_grid = np.isclose(buy_thresh, grid_best_buy, atol=1e-6) and np.isclose(
        sell_thresh, grid_best_sell, atol=1e-6
    )
    if thresholds_match_grid:
        print(
            "  Operating thresholds identical to grid optimum; consider exploring nearby quantiles "
            "if deployment constraints differ."
        )
    else:
        print(
            f"  Operating thresholds from {threshold_source}; "
            f"grid optimum remains Buy={grid_best_buy:.3f}, Sell={grid_best_sell:.3f} "
            f"(total ROI {format_number(grid_best_total, suffix='%')})."
        )

    if adaptive_report and adaptive_report.get("adaptive_summary"):
        print_adaptive_vs_static_comparison(
            summary,
            adaptive_report["adaptive_summary"],
            adaptive_classification,
            static_classification,
            adaptive_report.get("threshold_range"),
            gating_results=walk_gating,
        )

    if open_trade:
        ts_out = format_timestamp(open_trade["buy_timestamp"])
        print(
            "  • Open trade pending since {ts} | entry {price:.4f} | hold {hold:.1f} min".format(
                ts=ts_out,
                price=open_trade["entry_price"],
                hold=open_trade["hold_minutes"],
            )
        )

    # Optional machine-readable export with per-candle features + outputs
    if args.trade_output:
        output_path = Path(args.trade_output)
        try:
            buy_feat_names = _feature_names_for_mode("buy", buy_aligned)
            sell_feat_names = _feature_names_for_mode("sell", sell_aligned)
            buy_feat = buy_aligned.bundle.X[:, -1, 0, :]
            sell_feat = sell_aligned.bundle.X[:, -1, 0, :]
            frames = _frame_with_features(
                pred_df,
                buy_feat,
                sell_feat,
                buy_feat_names,
                sell_feat_names,
            )
            payload_export: Dict[str, Any] = {
                "thresholds": {
                    "buy": buy_thresh,
                    "sell": sell_thresh,
                    "source": threshold_source,
                },
                "best": {
                    "total_roi": best,
                    "profit_factor_filtered": pf_best,
                    "profit_factor_low_threshold": pf_low_best,
                },
                "summaries": {
                    "operating": summary,
                    "profit_factor_optimal": pf_summary,
                    "profit_factor_low_threshold": pf_low_summary,
                    "stacked": stacked_summary if "stacked_summary" in locals() else None,
                    "balanced": balanced_summary if "balanced_summary" in locals() else None,
                },
                "trades": _df_to_records(trade_df),
                "frames": frames,
            }
            if str(output_path).endswith(".gz"):
                import gzip

                with gzip.open(output_path, "wt", encoding="utf-8") as f:
                    json.dump(payload_export, f, default=str)
            else:
                with open(output_path, "w", encoding="utf-8") as f:
                    json.dump(payload_export, f, ensure_ascii=False, default=str)
            print(f"\nSaved trade output to {output_path}")
        except Exception as exc:  # noqa: BLE001
            print(c(f"⚠️ Failed to write trade output to {output_path}: {exc}", YELLOW))

    def _marker_variant_path(base: Path, suffix: str) -> Path:
        suffix_clean = suffix.strip("_")
        return base if not suffix_clean else base.with_name(f"{base.stem}_{suffix_clean}{base.suffix}")

    marker_exports: Dict[str, Optional[Path]] = {}
    marker_exports["operating"] = export_trade_markers(pred_df, trade_df, args.markers_path)
    if pf_df is not None and not pf_df.empty:
        marker_exports["profit_factor"] = export_trade_markers(
            pred_df,
            pf_df,
            _marker_variant_path(args.markers_path, "pf"),
        )
    if balanced_trade_df is not None and not balanced_trade_df.empty:
        marker_exports["balanced"] = export_trade_markers(
            pred_df,
            balanced_trade_df,
            _marker_variant_path(args.markers_path, "balanced"),
        )

    marker_paths = {key: path for key, path in marker_exports.items() if path is not None}
    marker_path = marker_paths.get("operating")
    if marker_paths:
        print(header("Marker Export"))
        for label, path in marker_paths.items():
            print(f"  • {label}: {c(str(path), CYAN)}")

    chart_count, chart_paths = generate_trade_charts(trade_df, args.chart_count, candles_override=candles_override)
    if chart_count:
        print(header("Chart Overlays"))
        for path in chart_paths:
            print(f"  • {c(path, CYAN)}")
        if args.open_images:
            try:
                from PIL import Image
            except ImportError:
                print(c("⚠️  Pillow not installed; cannot auto-open images.", YELLOW))
            else:
                for path in chart_paths:
                    try:
                        Image.open(path).show()
                    except Exception as exc:  # noqa: BLE001
                        print(c(f"⚠️  Failed to open {path}: {exc}", YELLOW))

    print(header("Metric clarifications"))
    clarifications = [
        "score = risk-adjusted composite of base return, win edge, stability, alpha, and exposure factors.",
        "parallel ROI assumes equal capital deployed per trade; compounded ROI applies sequential reinvestment.",
        "break-even win rate uses observed gross gain/loss and round-trip fees.",
        "profit factor = total positive return / |total negative return|.",
        "winsorized/trimmed values smooth extreme outliers before reporting.",
        "hold metrics measure 15-minute candles between entry and exit.",
    ]
    for line in clarifications:
        print("  • " + line)

    confidence_summary = {
        "buy": _confidence_stats(buy_aligned.confidence, quantiles=[0.82, 0.90, 0.95]),
        "sell": _confidence_stats(sell_aligned.confidence, quantiles=[0.82, 0.90, 0.95]),
    }
    default_thresholds = {
        "values": {
            "buy": float(np.quantile(buy_aligned.confidence, 0.82)),
            "sell": float(np.quantile(sell_aligned.confidence, 0.90)),
        },
        "quantiles": {"buy": 0.82, "sell": 0.90},
    }

    payload = {
        "best": best,
        "summary": summary,
        "grid": grid.to_dict(orient="records"),
        "charts": chart_paths,
        "markers_path": str(marker_path) if marker_path else None,
        "marker_paths": {key: str(path) for key, path in marker_paths.items()},
        "thresholds": {
            "buy": buy_thresh,
            "sell": sell_thresh,
            "source": threshold_source,
        },
        "balanced": (
            {
                "thresholds": {
                    "buy": balanced_buy_thresh,
                    "sell": balanced_sell_thresh,
                },
                "summary": balanced_summary,
                "grid_entry": balanced_best,
            }
            if balanced_buy_thresh is not None and balanced_sell_thresh is not None
            else None
        ),
        "confidence_summary": confidence_summary,
        "defaults": default_thresholds,
        "adaptive_summary": _serialize_adaptive_report(adaptive_report),
        "feature_zero_scan": feature_zero_report,
        "forced_zero_features": forced_zero_features,
    }
    with args.output.open("w", encoding="utf-8") as fh:
        json.dump(payload, fh, indent=2, default=str)


if __name__ == "__main__":
    main()
