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
import sys
from datetime import datetime, timedelta, timezone
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Dict, Iterable, List, Optional, Tuple
from collections import deque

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

    numeric = pd.to_numeric(series, errors="coerce").fillna(0.0).to_numpy(dtype=np.float64)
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

    numeric = pd.to_numeric(series, errors="coerce").fillna(0.0).to_numpy(dtype=np.float64)
    return numeric > 0.5, None


def _compute_buy_threshold_metrics(predictions: Predictions, threshold: float) -> Optional[Dict[str, float]]:
    labels, reason = _extract_buy_labels(predictions)
    if labels is None:
        return None

    scores = predictions.confidence.astype(np.float64)
    mask = np.isfinite(scores)
    if not mask.any():
        return None

    labels = labels[mask]
    scores = scores[mask]
    preds = scores >= threshold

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
    brier = float(np.mean((scores - labels.astype(np.float64)) ** 2))
    try:
        pos_scores = scores[labels]
        neg_scores = scores[~labels]
        ks_stat = float(ks_2samp(pos_scores, neg_scores).statistic) if pos_scores.size and neg_scores.size else float("nan")
    except Exception:  # noqa: BLE001
        ks_stat = float("nan")

    return {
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
        "brier": brier,
        "ks": ks_stat,
    }


def _compute_sell_threshold_metrics(predictions: Predictions, threshold: float) -> Optional[Dict[str, float]]:
    labels, reason = _extract_sell_labels(predictions)
    if labels is None:
        return None

    scores = predictions.confidence.astype(np.float64)
    mask = np.isfinite(scores)
    if not mask.any():
        return None

    labels = labels[mask]
    scores = scores[mask]
    preds = scores >= threshold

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

    return {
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


def _resolve_best_checkpoint(mode: str) -> Path:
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
        patterns = ["best_model_sell*.pt", "best_by_prec_sell*.pt"]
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

    return max(candidates, key=lambda p: p.stat().st_mtime)


def infer(
    mode: str,
    device: torch.device,
    batch_size: int,
    bundle_override: Optional[Bundle] = None,
    *,
    quiet: bool = False,
    log: Optional[Callable[[str], None]] = None,
    progress: Optional[Callable[[int, int], None]] = None,
) -> Tuple[Predictions, Dict[str, Any]]:
    captured_logs: List[str] = []

    def _log(message: str) -> None:
        if quiet:
            captured_logs.append(message)
        if log is not None:
            log(message)
        elif not quiet:
            print(message)

    bundle = bundle_override or load_bundle(mode, variant="base")
    checkpoint = _resolve_best_checkpoint(mode)
    _log(f"Checkpoint: {checkpoint}")
    callback = _log if (quiet or log is not None) else None
    model = build_model(
        bundle,
        device,
        checkpoint=checkpoint,
        quiet=quiet,
        log_callback=callback,
    )
    layer_count = len(getattr(model, "layers", []))
    head_count = None
    if layer_count:
        first_layer = getattr(model.layers[0], "attn", None)
        if first_layer is not None:
            head_count = getattr(first_layer, "num_heads", None)
    _log(
        f"Architecture: hidden={getattr(model, 'hidden_dim', 'n/a')} | layers={layer_count} | heads={head_count if head_count is not None else 'n/a'}"
    )
    preds = run_inference(
        mode,
        model,
        bundle.X,
        bundle.A,
        device,
        batch_size=batch_size,
        progress_fn=progress,
    )

    base_row_ids = bundle.metadata["base_row_id"].to_numpy(dtype=np.int64)
    sort_index = np.argsort(base_row_ids)

    metadata = bundle.metadata.iloc[sort_index].reset_index(drop=True)
    bundle.metadata = metadata
    bundle.X = bundle.X[sort_index]
    bundle.A = bundle.A[sort_index]

    row_ids = metadata["base_row_id"].to_numpy(dtype=np.int64)
    expected_roi = preds["expected_roi"][sort_index]
    logits = preds["logits"][sort_index]
    confidence = expit(logits)

    extras: Dict[str, np.ndarray] = {}
    for key, value in preds.items():
        if key in {"expected_roi", "logits"}:
            continue
        extras[key] = value[sort_index]

    row_lookup = {int(row_id): idx for idx, row_id in enumerate(row_ids)}

    predictions = Predictions(
        metadata=metadata,
        expected_roi=expected_roi,
        confidence=confidence,
        bundle=bundle,
        extras=extras,
        row_lookup=row_lookup,
        row_ids=row_ids,
    )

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

    return predictions, model_info


def align_buy_sell(buy: Predictions, sell: Predictions) -> Tuple[Predictions, Predictions]:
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


def _timestamp_to_base_row_id(ts: pd.Timestamp, granularity: int) -> int:
    if not isinstance(ts, pd.Timestamp):
        ts = pd.to_datetime(ts, utc=True)
    elif ts.tzinfo is None:
        ts = ts.tz_localize("UTC")
    else:
        ts = ts.tz_convert("UTC")
    return int(ts.value // (granularity * 1_000_000_000))


def _build_inference_bundle(
    module,
    candles: pd.DataFrame,
    granularity: int,
    mode: str,
) -> Bundle:
    hist = module.NEW_HISTORY_CANDLES
    if len(candles) < hist:
        raise RuntimeError(f"Need at least {hist} candles to build inference sequences for {mode}.")

    seq_list: List[np.ndarray] = []
    attn_list: List[np.ndarray] = []
    meta_rows: List[Dict[str, Any]] = []

    numeric_cols = module.NEW_KLINE_NUMERIC_COLUMNS
    recent = getattr(module, "RECENT_ATTENTION_CANDLES", 0)

    for idx in range(hist - 1, len(candles)):
        window = candles.iloc[idx - hist + 1 : idx + 1]
        features = window[numeric_cols].to_numpy(np.float64)
        entry_indicator = np.zeros((hist, 1), dtype=np.float64)
        entry_indicator[-1, 0] = 1.0
        seq = np.concatenate([features, entry_indicator], axis=1)
        seq_list.append(seq)

        attn = np.full(hist, module.ATTN_BASE_WEIGHT, dtype=np.float64)
        if recent:
            attn[-recent:] = module.ATTN_RECENT_WEIGHT
        attn_list.append(attn)

        ts = window["timestamp"].iloc[-1]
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

        if hasattr(module, "compute_setup_vectors"):
            try:
                setup_bin_df, setup_cont_df = module.compute_setup_vectors(window)
                if not setup_cont_df.empty:
                    cont_last = setup_cont_df.iloc[-1]
                    for col in module.SETUP_CONT_BASE_COLS:
                        meta[f"setup_cont_{col}"] = float(cont_last[col])
                if not setup_bin_df.empty:
                    bin_last = setup_bin_df.iloc[-1]
                    for col in module.SETUP_BIN_BASE_COLS:
                        meta[f"setup_bin_{col}"] = float(bin_last[col])
            except Exception as exc:  # noqa: BLE001
                print(c(f"⚠️  Failed to compute setup vectors for {mode} inference window: {exc}", YELLOW))

        meta_rows.append(meta)

    X = np.stack(seq_list).astype(np.float64)[:, :, np.newaxis, :]
    A = np.stack(attn_list).astype(np.float64)[:, :, np.newaxis]
    metadata = pd.DataFrame(meta_rows)
    horizon = getattr(module, "NEW_FUTURE_CANDLES", 60)
    step_minutes = 15
    for minutes in (step_minutes * k for k in range(1, horizon + 1)):
        metadata[f"return_{minutes}m"] = np.nan
    setup_info = _load_setup_info(mode)
    bundle = Bundle(mode=mode, X=X, A=A, metadata=metadata, setup_info=setup_info)
    _append_setup_features(bundle, setup_info)
    return bundle


def build_unseen_inference_bundles(
    limit: int = 350,
    product: str = "SOL-USD",
    granularity: int = 900,
) -> Tuple[Bundle, Bundle, pd.DataFrame]:
    print(header("Unseen Inference Mode"))
    print(f"  • Fetching {limit} candles from Coinbase ({product}, {granularity}s granularity)…")
    raw = fetch_coinbase_candles(limit=limit, product=product, granularity=granularity)
    print(f"  • Retrieved {len(raw)} raw candles spanning {(len(raw) * granularity) / 3600:.2f} hours.")

    import feature_builder_15m_buy as fb_buy  # noqa: WPF001
    import feature_builder_15m_sell as fb_sell  # noqa: WPF001

    candles = fb_buy.prepare_new_kline_dataframe(raw)
    candles = fb_buy.normalize_new_kline_features(candles)

    buy_bundle = _build_inference_bundle(fb_buy, candles, granularity, "buy")
    sell_bundle = _build_inference_bundle(fb_sell, candles, granularity, "sell")

    print(
        f"  • Generated inference sequences: buy {buy_bundle.X.shape[0]} | "
        f"sell {sell_bundle.X.shape[0]}"
    )
    return buy_bundle, sell_bundle, candles


# Backwards-compatible alias for older callers (e.g., trading.py import path)
def build_unseen_bundles(
    limit: int = 350,
    product: str = "SOL-USD",
    granularity: int = 900,
) -> Tuple[Bundle, Bundle, pd.DataFrame]:
    return build_unseen_inference_bundles(limit=limit, product=product, granularity=granularity)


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
) -> Tuple[Bundle, pd.DataFrame, Dict[str, Any]]:
    def _progress(ratio: float, detail: str) -> None:
        if progress is not None:
            progress(max(0.0, min(1.0, ratio)), detail)

    _progress(0.05, "preparing candles")
    candles = module.prepare_new_kline_dataframe(raw_df)
    _progress(0.25, "normalizing features")
    candles = module.normalize_new_kline_features(candles)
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
    M["base_row_id"] = np.arange(len(M), dtype=np.int64)
    M["is_augmented"] = 0
    if "timestamp" in M.columns:
        M["timestamp"] = pd.to_datetime(M["timestamp"], utc=True, errors="coerce")

    _progress(0.70, f"finalizing tensors ({len(M):,} seq)")
    setup_info = _load_setup_info(mode)
    bundle = Bundle(
        mode=mode,
        X=X.astype(np.float64, copy=False),
        A=A.astype(np.float64, copy=False),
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
    buy_values = buy.confidence.astype(np.float64)
    sell_values = sell.confidence.astype(np.float64)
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
) -> pd.DataFrame:
    df = buy.metadata.copy().reset_index(drop=True)
    df["timestamp"] = pd.to_datetime(df["timestamp"], utc=True)
    if "entry_price" in df:
        entry_price_series = pd.to_numeric(df["entry_price"], errors="coerce")
    else:
        entry_price_series = pd.Series(np.nan, index=df.index, dtype=np.float64)
    entry_price_source = np.full(len(entry_price_series), "missing", dtype=object)
    entry_valid = np.isfinite(entry_price_series.to_numpy(dtype=np.float64))
    entry_price_source[entry_valid] = "entry_price"
    df["entry_price_source"] = entry_price_source
    df["entry_price"] = entry_price_series
    if "mint" in df:
        df["mint"] = df["mint"].astype(str)
    else:
        df["mint"] = "SOL-USD"
    if "base_row_id" in df:
        df["base_row_id"] = pd.to_numeric(df["base_row_id"], errors="coerce")
    else:
        df["base_row_id"] = np.arange(len(df), dtype=np.int64)

    sell_meta = sell.metadata.reset_index(drop=True)
    if "entry_price" in sell_meta:
        exit_price_series = pd.to_numeric(sell_meta["entry_price"], errors="coerce")
    else:
        exit_price_series = pd.Series(np.nan, index=sell_meta.index, dtype=np.float64)
    exit_price_source = np.full(len(exit_price_series), "missing", dtype=object)
    exit_valid = np.isfinite(exit_price_series.to_numpy(dtype=np.float64))
    exit_price_source[exit_valid] = "sell_entry_price"
    df["exit_price_source"] = exit_price_source

    if "base_row_id" in sell_meta:
        exit_base_row_id = pd.to_numeric(sell_meta["base_row_id"], errors="coerce")
    else:
        exit_base_row_id = pd.Series(np.nan, index=sell_meta.index, dtype=np.float64)

    df["exit_price"] = exit_price_series
    df["exit_base_row_id"] = exit_base_row_id.fillna(df["base_row_id"])

    df["buy_expected_roi"] = buy.expected_roi
    df["buy_confidence"] = buy.confidence
    df["sell_expected_roi"] = sell.expected_roi
    df["sell_confidence"] = sell.confidence
    df.sort_values("timestamp", inplace=True)
    df.reset_index(drop=True, inplace=True)
    return df


def run_unseen_inference(args: argparse.Namespace, device: torch.device) -> None:
    buy_bundle, sell_bundle, candles = build_unseen_inference_bundles(
        limit=args.unseen_limit,
        product=args.unseen_product,
        granularity=args.unseen_granularity,
    )

    print("Running buy model inference…")
    buy_preds, _ = infer("buy", device, args.batch_size, bundle_override=buy_bundle)

    print("Running sell model inference…")
    sell_preds, _ = infer("sell", device, args.batch_size, bundle_override=sell_bundle)

    buy_aligned, sell_aligned = align_buy_sell(buy_preds, sell_preds)
    if buy_aligned.metadata.empty:
        print(c("⚠️  No aligned sequences available for inference.", YELLOW))
        return

    combined = _prepare_prediction_frame(buy_aligned, sell_aligned)

    best_record, grid = grid_search(buy_aligned, sell_aligned, combined)
    stacked_best, stacked_grid = grid_search(
        buy_aligned,
        sell_aligned,
        combined,
        simulate_fn=_simulate_trades_stacked,
    )
    if best_record:
        buy_threshold = float(best_record["buy_threshold"])
        sell_threshold = float(best_record["sell_threshold"])
        threshold_source = "grid search (inference)"
        buy_threshold, sell_threshold, threshold_source, _ = _apply_cli_threshold_overrides(
            args,
            buy_aligned.confidence.astype(np.float64),
            sell_aligned.confidence.astype(np.float64),
            buy_threshold,
            sell_threshold,
            threshold_source,
        )
    else:
        buy_threshold, sell_threshold, threshold_source = _resolve_thresholds(args, buy_aligned, sell_aligned)

    combined["buy_threshold_hit"] = combined["buy_confidence"] >= buy_threshold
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
    print(
        "  • Thresholds: buy conf≥{:.4f} | sell conf≥{:.4f} (source: {})".format(
            buy_threshold, sell_threshold, threshold_source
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
        if buy_hit:
            action = "enter (sell<thr)" if not sell_hit else "enter (sell≥thr)"
        elif sell_hit:
            action = "prepare exit"
        else:
            action = "hold"
        print(
            "  • {ts} | close {close:.4f} | buy conf {b_conf:.3f} ({b_flag}) | buy ROI {b_roi:.4f} | "
            "sell conf {s_conf:.3f} ({s_flag}) | sell ROI {s_roi:.4f} | action {action}".format(
                ts=ts_str,
                close=close_price,
                b_conf=buy_conf,
                b_flag="≥thr" if buy_hit else "<thr",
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
            print(
                "  • {ts} | close {close:.4f} | buy conf {b_conf:.3f} | buy ROI {b_roi:.4f} | "
                "sell conf {s_conf:.3f} | sell ROI {s_roi:.4f} | status {action}".format(
                    ts=ts_str,
                    close=row.get("entry_price", float("nan")),
                    b_conf=row["buy_confidence"],
                    b_roi=row["buy_expected_roi"],
                    s_conf=sell_conf,
                    s_roi=row["sell_expected_roi"],
                    action=action,
                )
            )

    print(c("\n⚠️  Inference mode reports model scores only; no realised ROI is computed without future candles.", YELLOW))

    trade_df, open_trade = _simulate_trades(combined, buy_threshold, sell_threshold)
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
    stacked_buy_best = float(stacked_best.get("buy_threshold", buy_threshold)) if stacked_best else buy_threshold
    stacked_sell_best = float(stacked_best.get("sell_threshold", sell_threshold)) if stacked_best else sell_threshold
    stacked_df, stacked_open_trades = _simulate_trades_stacked(
        combined,
        stacked_buy_best,
        stacked_sell_best,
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
) -> Tuple[pd.DataFrame, Optional[Dict[str, Any]]]:
    if df.empty:
        return pd.DataFrame(), None

    records: List[Dict[str, Any]] = []
    open_trade: Optional[Dict[str, Any]] = None
    entry: Optional[Dict[str, Any]] = None

    sorted_df = df.sort_values("timestamp").reset_index(drop=True)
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
        base_row_id = row.get("base_row_id")
        exit_base_row_id = row.get("exit_base_row_id", base_row_id)
        mint = row.get("mint", "SOL-USD")

        if entry is None and buy_score >= buy_threshold:
            if not np.isfinite(entry_price):
                continue
            if entry_price_source != "entry_price":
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
            }
            continue

        if entry is not None and sell_conf >= sell_threshold:
            if not np.isfinite(exit_price):
                continue
            if exit_price_source != "sell_entry_price":
                continue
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
                    "buy_expected_roi": entry["buy_roi"],
                    "sell_expected_roi": float(row["sell_expected_roi"]),
                    "net_return": net_return,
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
        }

    trade_df = pd.DataFrame.from_records(records)
    return trade_df, open_trade


def _simulate_trades_stacked(
    df: pd.DataFrame,
    buy_threshold: float,
    sell_threshold: float,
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

    sorted_df = df.sort_values("timestamp").reset_index(drop=True).copy()
    sorted_df["timestamp"] = pd.to_datetime(sorted_df["timestamp"], utc=True, errors="coerce")
    timestamps = sorted_df["timestamp"]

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
        sell_expected_roi_val: float,
        exit_price_source_val: str,
        exit_base_row_id_val: Any,
        exit_index: int,
        signal_fired: bool,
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
        record = {
            "buy_timestamp": entry["timestamp"],
            "sell_timestamp": exit_ts,
            "entry_price": entry["price"],
            "exit_price": effective_exit_price,
            "buy_confidence": entry["buy_conf"],
            "sell_confidence": sell_conf_val,
            "buy_expected_roi": entry["buy_roi"],
            "sell_expected_roi": sell_expected_roi_val,
            "net_return": net_return,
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
                    sell_expected_roi_val=float("nan"),
                    exit_price_source_val=exit_price_source,
                    exit_base_row_id_val=exit_base_row_id,
                    exit_index=idx,
                    signal_fired=False,
                    forced_reason="max_hold",
                )

        if buy_score >= buy_threshold:
            if not np.isfinite(entry_price):
                continue
            if entry_price_source != "entry_price":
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
                }
            )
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

        if sell_conf >= sell_threshold and open_entries:
            entry = open_entries.popleft()
            if not np.isfinite(exit_price):
                open_entries.appendleft(entry)
                continue
            if exit_price_source != "sell_entry_price":
                open_entries.appendleft(entry)
                continue
            finalize_exit(
                entry,
                exit_ts=ts,
                exit_price=exit_price,
                sell_conf_val=sell_conf,
                sell_expected_roi_val=float(row["sell_expected_roi"]),
                exit_price_source_val=exit_price_source,
                exit_base_row_id_val=exit_base_row_id,
                exit_index=idx,
                signal_fired=True,
            )
        elif sell_conf >= sell_threshold and not open_entries and debug_events is not None:
            debug_events.append(
                {
                    "event": "sell_without_open",
                    "timestamp": ts.isoformat(),
                    "price": exit_price,
                    "confidence": sell_conf,
                }
            )

    open_trades: List[Dict[str, Any]] = []
    if open_entries:
        last_row = sorted_df.iloc[-1]
        last_ts = last_row["timestamp"]
        for entry in list(open_entries):
            hold_minutes = max((last_ts - entry["timestamp"]).total_seconds() / 60.0, 0.0)
            open_trades.append(
                {
                    "buy_timestamp": entry["timestamp"],
                    "entry_price": entry["price"],
                    "buy_confidence": entry["buy_conf"],
                    "buy_expected_roi": entry["buy_roi"],
                    "entry_base_row_id": entry.get("base_row_id"),
                    "mint": entry.get("mint", "SOL-USD"),
                    "hold_minutes": hold_minutes,
                    "entry_price_source": entry.get("entry_price_source"),
                }
            )
            if debug_events is not None:
                debug_events.append(
                    {
                        "event": "open_position_carry",
                        "entry_id": entry.get("entry_id"),
                        "timestamp": last_ts.isoformat(),
                        "price": entry["price"],
                        "confidence": entry["buy_conf"],
                        "hold_minutes": hold_minutes,
                        "queue_size_after": len(open_entries),
                        "reason": "dataset_end",
                    }
                )
        open_entries.clear()

    trade_df = pd.DataFrame.from_records(records)
    return trade_df, open_trades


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

    returns = df["net_return"].to_numpy(dtype=np.float64)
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
    time_deltas = (sell_times - buy_times).dt.total_seconds().to_numpy(dtype=np.float64)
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
    max_drawdown = float(drawdown.min()) * 100.0 if drawdown.size else float("nan")
    drawdown_threshold = -0.8 if drawdown.size else float("nan")
    significant_drawdowns = 0
    if drawdown.size and np.isfinite(max_drawdown):
        md_fraction = max_drawdown / 100.0
        drawdown_threshold = 0.95 * md_fraction
        significant_drawdowns = int(np.sum(drawdown <= drawdown_threshold))

    avg_interval_minutes = float(np.nan)
    sell_sequence = pd.to_datetime(df["sell_timestamp"], utc=True, errors="coerce").dropna().sort_values()
    deltas = (sell_sequence.diff().dropna().dt.total_seconds().to_numpy(dtype=np.float64) / 60.0)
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

    boot_low = float("nan")
    boot_high = float("nan")
    if returns.size >= 2:
        rng = np.random.default_rng(42)
        samples = rng.choice(returns, size=(2000, returns.size), replace=True)
        boot_means = samples.mean(axis=1)
        boot_low, boot_high = (float(x) for x in np.percentile(boot_means, [2.5, 97.5]))
    elif returns.size == 1:
        boot_low = boot_high = float(returns[0])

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
        "max_drawdown": max_drawdown,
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
    }
    if buy_aligned is not None and buy_threshold is not None:
        threshold_hits = int(np.sum(np.asarray(buy_aligned.confidence >= buy_threshold)))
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


def grid_search(
    buy: Predictions,
    sell: Predictions,
    pred_df: pd.DataFrame,
    buy_quantiles: Iterable[float] | None = None,
    sell_quantiles: Iterable[float] | None = None,
    progress_fn: Optional[Callable[[int, int], None]] = None,
    *,
    simulate_fn: Callable[[pd.DataFrame, float, float], Tuple[pd.DataFrame, Any]] = _simulate_trades,
) -> Tuple[Dict[str, float], pd.DataFrame]:
    if buy_quantiles is None:
        buy_quantiles = np.linspace(0.80, 0.99, 10)
    if sell_quantiles is None:
        sell_quantiles = np.linspace(0.40, 0.99, 12)

    buy_quantiles = list(buy_quantiles)
    sell_quantiles = list(sell_quantiles)
    total = max(1, len(buy_quantiles) * len(sell_quantiles))
    processed = 0

    rows: List[Dict[str, float]] = []
    best_record: Optional[Dict[str, float]] = None

    for bq in buy_quantiles:
        buy_thresh = float(np.quantile(buy.confidence, float(bq)))
        for sq in sell_quantiles:
            sell_thresh = float(np.quantile(sell.confidence, float(sq)))
            trades, _ = simulate_fn(pred_df, buy_thresh, sell_thresh)
            if trades.empty:
                processed += 1
                if progress_fn is not None:
                    progress_fn(processed, total)
                continue

            if "forced_exit" in trades.columns:
                forced_col = trades["forced_exit"].astype("boolean", copy=False)
                forced_mask = forced_col.fillna(False)
                trades = trades.loc[~forced_mask.to_numpy(dtype=bool)].copy()
            if "net_return" in trades.columns:
                trades = trades[np.isfinite(pd.to_numeric(trades["net_return"], errors="coerce"))]
            if "entry_price_source" in trades.columns:
                trades = trades[trades["entry_price_source"] == "entry_price"]
            if "exit_price_source" in trades.columns:
                trades = trades[trades["exit_price_source"] == "sell_entry_price"]
            if trades.empty:
                processed += 1
                if progress_fn is not None:
                    progress_fn(processed, total)
                continue

            returns = trades["net_return"].to_numpy(dtype=np.float64)
            total_roi = float(np.sum(returns))
            trimmed_mean_roi = trimmed(returns, 0.10)
            buy_metrics = _compute_buy_threshold_metrics(buy, buy_thresh)
            sell_metrics = _compute_sell_threshold_metrics(sell, sell_thresh)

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
                "buy_quantile": float(bq),
                "sell_quantile": float(sq),
                "buy_threshold": buy_thresh,
                "sell_threshold": sell_thresh,
                "trades": float(len(trades)),
                "total_roi": total_roi,
                "mean_roi": float(np.mean(returns)),
                "trimmed_mean_roi": float(trimmed_mean_roi),
                "median_roi": float(np.median(returns)),
                "positive_rate": float((returns > 0).mean()),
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

            if np.isfinite(buy_recall) and np.isfinite(sell_recall):
                row["balanced_recall"] = float(min(buy_recall, sell_recall))
            else:
                row["balanced_recall"] = float("nan")
            if np.isfinite(buy_precision) and np.isfinite(sell_precision):
                row["balanced_precision"] = float(min(buy_precision, sell_precision))
            else:
                row["balanced_precision"] = float("nan")
            if np.isfinite(buy_accuracy) and np.isfinite(sell_accuracy):
                row["balanced_accuracy"] = float(np.mean([buy_accuracy, sell_accuracy]))
            else:
                row["balanced_accuracy"] = float("nan")
            if np.isfinite(buy_f1) and np.isfinite(sell_f1) and buy_f1 >= 0 and sell_f1 >= 0:
                row["balanced_f1"] = float(math.sqrt(buy_f1 * sell_f1))
            else:
                row["balanced_f1"] = float("nan")

            rows.append(row)
            if (
                best_record is None
                or row["total_roi"] > best_record["total_roi"]
                or (
                    math.isclose(row["total_roi"], best_record["total_roi"], rel_tol=1e-9, abs_tol=1e-9)
                    and row["trimmed_mean_roi"] > best_record["trimmed_mean_roi"]
                )
            ):
                best_record = row

            processed += 1
            if progress_fn is not None:
                progress_fn(processed, total)

    if not rows:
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


def print_summary(
    summary: Dict[str, float],
    buy_threshold: float,
    sell_threshold: float,
    *,
    title: str = "Trade Summary",
) -> None:
    print(header(title))
    print(
        "  • Trades: {trades} | Buy threshold {bt:.4f} (conf) | Sell threshold {st:.4f} (conf)".format(
            trades=summary["trades"], bt=buy_threshold, st=sell_threshold
        )
    )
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


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Combined 15m buy+sell evaluation.")
    parser.add_argument("--device", default=None, help="Torch device (default:auto)")
    parser.add_argument("--batch-size", type=int, default=256, help="Inference batch size")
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
    parser.add_argument("--chart-count", type=int, default=5, help="How many trade overlays to render.")
    parser.add_argument(
        "--open-images",
        action="store_true",
        help="Open generated trade overlay images with the default image viewer.",
    )
    parser.add_argument(
        "--markers-path",
        type=Path,
        default=Path("trade_markers.parquet"),
        help="Where to save candle-level buy/sell markers for downstream visualisation.",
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
        help="Fetch the latest Coinbase SOL-USD candles (350x15m) and evaluate them as unseen data.",
    )
    parser.add_argument(
        "--unseen-inference",
        action="store_true",
        help="Fetch the latest Coinbase candles and run inference without requiring future candles.",
    )
    parser.add_argument(
        "--unseen-limit",
        type=int,
        default=350,
        help="Number of candles to fetch for unseen modes (default: 350).",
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
    args = parser.parse_args()
    if not (0.0 < args.dataset_percent <= 100.0):
        parser.error("--dataset-percent must be in the (0, 100] range.")
    if args.unseen and args.unseen_inference:
        parser.error("--unseen and --unseen-inference are mutually exclusive.")
    if args.unseen_limit <= 0:
        parser.error("--unseen-limit must be positive.")
    return args


def main() -> None:
    args = parse_args()
    device = ensure_device(args.device)
    print(c(f"Device → {device}", CYAN))

    candles_override: Optional[pd.DataFrame] = None

    if args.unseen_inference:
        run_unseen_inference(args, device)
        return

    if args.unseen:
        if args.dataset_percent < 100.0:
            print(c("⚠️  --dataset-percent is ignored in --unseen mode; using full download.", YELLOW))
        total_steps = 4
        stage_idx = 1
        stage = ProgressStage(stage_idx, total_steps, "Download unseen candles")
        stage.start("fetching from Coinbase")
        buy_bundle_override, sell_bundle_override, candles_override = build_unseen_inference_bundles(
            limit=args.unseen_limit,
            product=args.unseen_product,
            granularity=args.unseen_granularity,
        )
        stage.end(
            f"buy {buy_bundle_override.X.shape[0]:,} | sell {sell_bundle_override.X.shape[0]:,} sequences"
        )

        stage_idx += 1
        stage = ProgressStage(stage_idx, total_steps, "Buy inference")
        stage.start("queuing batches")
        buy_preds, buy_model_info = infer(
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
        sell_preds, sell_model_info = infer(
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

        total_steps = 6
        stage_idx = 1

        print(header("Full Dataset Evaluation"))
        stage = ProgressStage(stage_idx, total_steps, "Load dataset")
        stage.start("reading file")
        raw_df, dataset_meta = load_full_dataset(args.data)
        rows_total = dataset_meta["rows"]
        percent_slice = float(args.dataset_percent)
        rows_used = rows_total
        detail = f"{rows_total:,} rows • {dataset_meta['path'].name}"
        if dataset_meta["missing_raw"]:
            detail += " (raw columns inferred)"
            stage.update(ratio=0.6, detail="inferring raw columns")
        else:
            stage.update(ratio=0.6, detail="validating columns")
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
        buy_bundle_override, buy_candles, buy_meta = build_mode_bundle(
            raw_df,
            fb_buy,
            "buy",
            progress=lambda ratio, detail: stage.update(ratio=ratio, detail=detail),
        )
        candles_override = buy_candles
        stage.end(f"{buy_meta['sequences']:,} seq • {buy_meta['feature_dim']} feats")

        stage_idx += 1
        stage = ProgressStage(stage_idx, total_steps, "Build SELL bundle")
        stage.start("preparing features")
        sell_bundle_override, _, sell_meta = build_mode_bundle(
            raw_df,
            fb_sell,
            "sell",
            progress=lambda ratio, detail: stage.update(ratio=ratio, detail=detail),
        )
        stage.end(f"{sell_meta['sequences']:,} seq • {sell_meta['feature_dim']} feats")

        stage_idx += 1
        stage = ProgressStage(stage_idx, total_steps, "Buy inference")
        stage.start("queuing batches")
        buy_preds, buy_model_info = infer(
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
        sell_preds, sell_model_info = infer(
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
        )
        stage.end(
            f"{len(sell_preds.metadata):,} rows • hidden {sell_model_info['hidden_dim']}×{sell_model_info['num_layers']}L"
        )
        for line in sell_model_info["logs"]:
            if line.strip().startswith("⚠️"):
                print(f"    {line}")
        stage_idx += 1

    stage = ProgressStage(stage_idx, total_steps, "Grid search & thresholds")
    stage.start("aligning predictions")
    buy_aligned, sell_aligned = align_buy_sell(buy_preds, sell_preds)
    stage.update(ratio=0.2, detail="building prediction frame")
    pred_df = _prepare_prediction_frame(buy_aligned, sell_aligned)

    def _grid_progress(done: int, total: int) -> None:
        pct = done / total if total else 0.0
        detail = f"grid {done:,}/{total:,} combos"
        stage.update(ratio=0.2 + 0.4 * pct, detail=detail)

    best, grid = grid_search(
        buy_aligned,
        sell_aligned,
        pred_df,
        progress_fn=_grid_progress,
    )

    stage.update(ratio=0.6, detail="stacked grid search")

    def _stacked_progress(done: int, total: int) -> None:
        pct = done / total if total else 0.0
        detail = f"stacked grid {done:,}/{total:,} combos"
        stage.update(ratio=0.6 + 0.3 * pct, detail=detail)

    stacked_best, stacked_grid = grid_search(
        buy_aligned,
        sell_aligned,
        pred_df,
        simulate_fn=_simulate_trades_stacked,
        progress_fn=_stacked_progress,
    )

    if not best:
        stage.end("no valid combinations")
        print("\n⚠️ Grid search produced no valid trade combinations.")
        return

    best = dict(best)
    grid_best_buy = float(best["buy_threshold"])
    grid_best_sell = float(best["sell_threshold"])
    grid_best_total = float(best.get("total_roi", 0.0))
    threshold_source = "grid search best (total ROI)"

    stage.update(ratio=1.0, detail="selecting thresholds")
    buy_thresh, sell_thresh, threshold_source, cli_used = _apply_cli_threshold_overrides(
        args,
        buy_aligned.confidence.astype(np.float64),
        sell_aligned.confidence.astype(np.float64),
        grid_best_buy,
        grid_best_sell,
        threshold_source,
    )

    stage.update(ratio=1.0, detail="simulating trades")
    stage.update(ratio=0.96, detail="simulating trades")
    trade_df, open_trade = _simulate_trades(pred_df, buy_thresh, sell_thresh)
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
    if "threshold_hits" in summary:
        open_hits = 1 if open_trade else 0
        suppressed = max(summary["threshold_hits"] - summary["trades"] - open_hits, 0)
        summary["threshold_open_hits"] = open_hits
        summary["threshold_closed_hits"] = summary["trades"]
        summary["threshold_suppressed_hits"] = suppressed
    print_summary(summary, buy_thresh, sell_thresh)

    stacked_debug_events = [] if args.stacked_debug_log else None
    stacked_buy_best = float(stacked_best.get("buy_threshold", buy_thresh)) if stacked_best else buy_thresh
    stacked_sell_best = float(stacked_best.get("sell_threshold", sell_thresh)) if stacked_best else sell_thresh
    stacked_df, stacked_open_trades = _simulate_trades_stacked(
        pred_df,
        stacked_buy_best,
        stacked_sell_best,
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

    print_top_table(grid, title="Threshold Grid Top Picks")
    print_recall_leader_summary(grid, title="Recall-Focused Threshold Leaders")
    print_top_table(stacked_grid, title="Stacked Grid Top Picks")
    print_recall_leader_summary(stacked_grid, title="Stacked Recall-Focused Leaders")

    def _print_alt_summary(row: pd.Series, title: str) -> None:
        if row.empty:
            return
        b_val = float(row["buy_threshold"])
        s_val = float(row["sell_threshold"])
        if np.isclose(b_val, buy_thresh) and np.isclose(s_val, sell_thresh):
            return
        trades_alt, _ = _simulate_trades(pred_df, b_val, s_val)
        if trades_alt.empty:
            return
        alt_summary = summarize_trades(
            trades_alt,
            buy_aligned=buy_aligned,
            buy_threshold=b_val,
            sell_aligned=sell_aligned,
            sell_threshold=s_val,
        )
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

    if open_trade:
        ts_out = format_timestamp(open_trade["buy_timestamp"])
        print(
            "  • Open trade pending since {ts} | entry {price:.4f} | hold {hold:.1f} min".format(
                ts=ts_out,
                price=open_trade["entry_price"],
                hold=open_trade["hold_minutes"],
            )
        )

    marker_path = export_trade_markers(pred_df, trade_df, args.markers_path)
    if marker_path:
        print(header("Marker Export"))
        print(f"  • {c(str(marker_path), CYAN)}")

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
        "thresholds": {
            "buy": buy_thresh,
            "sell": sell_thresh,
            "source": threshold_source,
        },
        "confidence_summary": confidence_summary,
        "defaults": default_thresholds,
    }
    with args.output.open("w", encoding="utf-8") as fh:
        json.dump(payload, fh, indent=2, default=str)


if __name__ == "__main__":
    main()
