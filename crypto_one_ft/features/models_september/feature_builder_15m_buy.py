#!/usr/bin/env python3
"""
15-minute BUY feature builder with setup-vector and risk targets.

Outputs:
- X_base.npy / attention_base.npy / metadata_base.parquet (deduplicated natural distribution)
- X.npy / attention.npy / metadata.parquet (augmented/balanced training set)
- setup_vector_info_buy.json (column definitions for auxiliary targets)

Tensor shapes:
    X: [N, minutes, 1, features]
    A: [N, minutes, 1]

All model inputs remain candle-only. Auxiliary targets are derived from analyze.engineer_features
and stored as metadata columns (prefixed with setup_bin_/setup_cont_).
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
from bisect import bisect_left, bisect_right
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

from augmentation_config import ACTIVE_CONFIG
from predictive_features import PREDICTIVE_COLUMNS, PredictiveFeatureGenerator

DOCS_CANDIDATES = [
    Path.home() / "Documents",
    Path("/home/server/Documents"),
    Path("/home/sol/Documents"),
]
for cand in DOCS_CANDIDATES:
    if cand.exists():
        path_str = str(cand)
        if path_str not in sys.path:
            sys.path.append(path_str)

try:
    from analyze import engineer_features, fetch_coinbase_history  # type: ignore
except ImportError as exc:  # pragma: no cover - hard failure if missing
    raise ImportError(
        "Unable to import engineer_features from analyze.py. "
        "Ensure /home/<user>/Documents/analyze.py is present."
    ) from exc


# ---------------------------------------------------------------------------
# Dataset detection & normalization helpers (adapted from legacy builder)
# ---------------------------------------------------------------------------

NEW_KLINE_REQUIRED_COLUMNS = {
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
}

BASE_KLINE_NUMERIC_COLUMNS = [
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

NEW_KLINE_NUMERIC_COLUMNS = (
    BASE_KLINE_NUMERIC_COLUMNS
    + [
        "recent_low_distance_pct",
        "recent_low_age",
        "support_dist_pct",
        "resistance_dist_pct",
        "linfit_close_60",
        "dir_vol_ratio_60",
    ]
    + list(PREDICTIVE_COLUMNS)
)

NEW_HISTORY_CANDLES = 60          # 15 hours of context @ 15m
NEW_FUTURE_CANDLES = 60           # 15 hours forward
RECENT_ATTENTION_CANDLES = 5
ATTN_BASE_WEIGHT = 0.2
ATTN_RECENT_WEIGHT = 1.0
ROI_FLOOR_ABS_PRICE = 1e-4
BUY_MIN_PROFIT_PCT = 1.0          # require at least 1% forward profit for a positive buy label
STRUCT_LOW_LOOKBACK = 96          # 24 hours of 15m candles
STRUCT_SUPPORT_WINDOW = 5000      # structural support/resistance lookback (15m * 5000 ≈ 52 days)
STRUCT_SUPPORT_LEFT_BARS = 3      # pivot-left for recent highs/lows (matches Pine script)
STRUCT_SUPPORT_RIGHT_BARS = 3     # pivot-right for recent highs/lows (matches Pine script)
STRUCT_SUPPORT_CLUSTER_BARS = 30  # merge pivots that are within this many bars
STRUCT_SUPPORT_MAX_LEVELS = 20    # max levels to retain per side
STRUCT_SUPPORT_MAX_PCT = 0.10     # only consider levels within ±10% of current close
LINFIT_WINDOW = 60

# Multi-timeframe aggregation specs (expressed in 15m bars)
TIMEFRAME_SPECS = [
    ("15m", 1),
    ("1h", 4),
    ("2h", 8),
    ("3h", 12),
    ("4h", 16),
]
BAR_SECONDS = 900

# Setup-vector columns sourced from engineer_features
SETUP_BIN_BASE_COLS = [
    "pat_doji",
    "pat_hammer",
    "pat_shooting_star",
    "pat_bullish_engulf",
    "pat_bearish_engulf",
    "pat_inside",
    "pat_outside",
    "setup_breakout_up_20",
    "setup_breakout_dn_20",
    "setup_sfp_up_20",
    "setup_sfp_dn_20",
]

REMOVED_SETUP_FEATURES = {"mom_macd_hist"}

SETUP_CONT_BASE_COLS = [
    "cndl_body_pct_of_range",
    "cndl_upper_wick_pct",
    "cndl_lower_wick_pct",
    "cndl_direction",
    "ret_log_1",
    "ret_log_3",
    "ret_log_6",
    "ret_log_12",
    "ret_log_24",
    "ret_log_48",
    "vol_tr",
    "vol_atr_14",
    "vol_atr_50",
    "ema_dev_5",
    "ema_dev_10",
    "ema_dev_20",
    "ema_dev_50",
    "bb_z_20",
    "don_pos_20",
    "mom_rsi_14",
    "mom_stoch_k_14",
    "mom_stoch_d_3",
    "mom_wr_14",
    "mom_macd",
    "mom_macd_signal",
    "mom_macd_hist",
    "trend_plus_di",
    "trend_minus_di",
    "trend_adx",
    "vol_obv",
    "vol_mfi_14",
    "vol_garman_klass_20",
    "vol_realized_20",
    "ha_dir",
    "pos_vs_bb_mid",
    "pos_vs_kelt_mid",
    "pos_vs_ema20",
    "time_mod_sin",
    "time_mod_cos",
    "time_dow_sin",
    "time_dow_cos",
]


def _ensure_predictive_columns(df: pd.DataFrame) -> pd.DataFrame:
    for col in PREDICTIVE_COLUMNS:
        if col not in df.columns:
            df[col] = 0.0
    cols = list(PREDICTIVE_COLUMNS)
    df[cols] = df[cols].fillna(0.0).astype(np.float32)
    return df


def _attach_predictive_features(
    df: pd.DataFrame,
    enable_predictive: bool = True,
    predictive_generator: Optional[PredictiveFeatureGenerator] = None,
) -> pd.DataFrame:
    if not enable_predictive:
        return _ensure_predictive_columns(df)

    # Fast path: if predictive cols already exist (e.g., cached dataset), just
    # clean/ensure dtype without regenerating or joining, which also avoids
    # pandas duplicate-column errors.
    if all(col in df.columns for col in PREDICTIVE_COLUMNS):
        return _ensure_predictive_columns(df)

    # Avoid overlapping columns by dropping any stale predictive fields before
    # generation/merge.
    base = df.drop(columns=[c for c in PREDICTIVE_COLUMNS if c in df.columns], errors="ignore")
    generator = predictive_generator or PredictiveFeatureGenerator()
    enriched, _ = generator.generate(base)
    return _ensure_predictive_columns(enriched)


def detect_dataset_format(df: pd.DataFrame) -> str:
    return "new_15m" if NEW_KLINE_REQUIRED_COLUMNS.issubset(set(df.columns)) else "legacy"


def _ensure_numeric(series: pd.Series) -> pd.Series:
    return pd.to_numeric(series, errors="coerce")


def prepare_new_kline_dataframe(
    df: pd.DataFrame,
    *,
    enable_predictive: bool = True,
    predictive_generator: Optional[PredictiveFeatureGenerator] = None,
) -> pd.DataFrame:
    d = df.copy()

    # Fast path: already-prepared dataset (timestamp + engineered/predictive cols present)
    fast_cols = {
        "timestamp",
        "recent_low_distance_pct",
        "recent_low_age",
        "support_dist_pct",
        "resistance_dist_pct",
        "linfit_close_60",
        "dir_vol_ratio_60",
        *PREDICTIVE_COLUMNS,
    }
    if fast_cols.issubset(set(d.columns)):
        d["timestamp"] = pd.to_datetime(d["timestamp"], utc=True, errors="coerce")
        d = d.sort_values("timestamp").reset_index(drop=True)
        d["timestamp_sec"] = (d["timestamp"].view("int64") // 1_000_000_000).astype(np.int64)
        if "mint" not in d.columns:
            d["mint"] = d.get("symbol", "GLOBAL_SOL")
        for col in BASE_KLINE_NUMERIC_COLUMNS:
            if f"{col}_raw" not in d.columns and col in d.columns:
                numeric = _ensure_numeric(d[col]).astype(np.float32)
                d[f"{col}_raw"] = numeric.to_numpy(copy=True)
        return _ensure_predictive_columns(d)

    if "open_time" not in d.columns:
        raise RuntimeError("new dataset must include 'open_time'")

    d["timestamp"] = pd.to_datetime(d["open_time"], utc=True)
    d = d.sort_values("timestamp").reset_index(drop=True)
    d["timestamp_sec"] = (d["timestamp"].view("int64") // 1_000_000_000).astype(np.int64)

    if "symbol" in d.columns:
        d["mint"] = d["symbol"].astype(str)
    else:
        d["mint"] = "GLOBAL_SOL"

    for col in BASE_KLINE_NUMERIC_COLUMNS:
        numeric = _ensure_numeric(d[col]).astype(np.float32)
        d[col] = numeric
        d[f"{col}_raw"] = numeric.to_numpy(copy=True)

    # Attempt to backfill true USD prices using Coinbase history so downstream ROI uses real prices
    try:
        start_ts = pd.to_datetime(d["open_time"].iloc[0], utc=True)
        end_ts = pd.to_datetime(d["open_time"].iloc[-1], utc=True) + pd.Timedelta(minutes=15)
        raw_history = fetch_coinbase_history("SOL-USD", start_ts, end_ts, granularity=900)
        raw_history = raw_history.set_index("timestamp")
        aligned = raw_history.reindex(pd.to_datetime(d["timestamp"], utc=True))
        for col in ("open", "high", "low", "close", "volume"):
            if col in raw_history.columns:
                values = aligned[col].to_numpy(dtype=np.float32)
                if np.count_nonzero(np.isfinite(values)):
                    d[f"{col}_raw"] = values
    except Exception as exc:  # noqa: BLE001
        log(f"⚠️  Failed to backfill raw Coinbase prices: {exc}")

    # Skip costly recomputation if columns already present (e.g., precomputed dataset)
    if not {"recent_low_distance_pct", "recent_low_age"}.issubset(d.columns):
        add_recent_low_features(d)
    if not {"support_dist_pct", "resistance_dist_pct"}.issubset(d.columns):
        add_support_resistance_features(d)
    if not {"linfit_close_60", "dir_vol_ratio_60"}.issubset(d.columns):
        add_trend_and_volatility_features(d)
    for extra in (
        "recent_low_distance_pct",
        "recent_low_age",
        "support_dist_pct",
        "resistance_dist_pct",
        "linfit_close_60",
        "dir_vol_ratio_60",
    ):
        if extra in d.columns:
            d[f"{extra}_raw"] = d[extra].to_numpy(copy=True)
    d = _attach_predictive_features(
        d,
        enable_predictive=enable_predictive,
        predictive_generator=predictive_generator,
    )
    for col in PREDICTIVE_COLUMNS:
        raw_col = f"{col}_raw"
        if raw_col not in d.columns:
            d[raw_col] = d[col].to_numpy(copy=True)
    return d


def normalize_new_kline_features(candles: pd.DataFrame) -> pd.DataFrame:
    """
    Robust MAD-based normalization with wider clipping range to preserve extremes.
    """
    candles = candles.copy()
    CLIP = 30.0  # widen from the previous ±10 range
    for col in NEW_KLINE_NUMERIC_COLUMNS:
        values = candles[col].astype(np.float32).values
        if np.all(np.isnan(values)):
            candles[col] = 0.0
            continue

        series = values.copy()
        if col in {
            "volume",
            "quote_asset_volume",
            "taker_buy_base_asset_volume",
            "taker_buy_quote_asset_volume",
            "number_of_trades",
        }:
            series = np.log1p(np.clip(series, a_min=0.0, a_max=None))

        finite = series[np.isfinite(series)]
        if finite.size == 0:
            candles[col] = 0.0
            continue

        med = np.nanmedian(finite)
        mad = np.nanmedian(np.abs(finite - med))
        scale = max(1.4826 * mad, 1e-6)
        norm = (series - med) / scale
        candles[col] = np.clip(np.nan_to_num(norm, nan=0.0, posinf=0.0, neginf=0.0), -CLIP, CLIP)

    return candles


def _aggregate_timeframe(raw_df: pd.DataFrame, bars_per_bucket: int) -> pd.DataFrame:
    """
    Downsample 15m raw OHLCV to larger timeframes using aligned buckets.
    """
    if "open_time" not in raw_df.columns:
        raise KeyError("raw_df must include open_time for aggregation")

    df = raw_df.copy()
    ts = pd.to_datetime(df["open_time"], utc=True)
    bucket_seconds = BAR_SECONDS * bars_per_bucket
    bucket_id = (ts.view("int64") // 1_000_000_000) // bucket_seconds
    df["bucket_id"] = bucket_id

    agg_dict = {
        "open_time": ("open_time", "min"),
        "open": ("open", "first"),
        "high": ("high", "max"),
        "low": ("low", "min"),
        "close": ("close", "last"),
        "volume": ("volume", "sum"),
        "quote_asset_volume": ("quote_asset_volume", "sum"),
        "number_of_trades": ("number_of_trades", "sum"),
        "taker_buy_base_asset_volume": ("taker_buy_base_asset_volume", "sum"),
        "taker_buy_quote_asset_volume": ("taker_buy_quote_asset_volume", "sum"),
    }
    if "symbol" in df.columns:
        agg_dict["symbol"] = ("symbol", "first")

    agg = df.groupby("bucket_id").agg(**agg_dict).reset_index(drop=True)
    agg["open_time"] = pd.to_datetime(agg["open_time"], utc=True)
    return agg


def _align_scale_features(
    base_ts: pd.Series,
    scale_df: pd.DataFrame,
    feature_cols: Sequence[str],
    bars_per_bucket: int,
) -> np.ndarray:
    """Align aggregated timeframe rows back onto each 15m bar."""
    bucket_seconds = BAR_SECONDS * bars_per_bucket
    base_bucket = (base_ts.view("int64") // 1_000_000_000) // bucket_seconds

    scale_df = scale_df.copy()
    scale_df["bucket_id"] = (scale_df["timestamp"].view("int64") // 1_000_000_000) // bucket_seconds
    scale_map = scale_df.set_index("bucket_id")[list(feature_cols)]

    aligned = scale_map.reindex(base_bucket).to_numpy(np.float32)
    aligned = np.nan_to_num(aligned, nan=0.0, posinf=0.0, neginf=0.0)
    return aligned


def build_multiscale_feature_tensor(
    base_candles: pd.DataFrame,
    raw_df: pd.DataFrame,
    predictive_generator: Optional[PredictiveFeatureGenerator],
) -> Tuple[np.ndarray, List[str]]:
    """
    Construct per-timeframe normalized features aligned to every 15m bar.
    Returns:
        feature_tensor: [T, S, F]
        scale_order: labels for S
    """
    feature_cols = list(NEW_KLINE_NUMERIC_COLUMNS)
    scale_order = [name for name, _ in TIMEFRAME_SPECS]

    aligned_features: Dict[str, np.ndarray] = {}
    aligned_features["15m"] = base_candles[feature_cols].to_numpy(np.float32)
    base_ts = base_candles["timestamp"]

    for name, bars in TIMEFRAME_SPECS[1:]:
        agg_raw = _aggregate_timeframe(raw_df, bars)
        agg_prepared = prepare_new_kline_dataframe(agg_raw, predictive_generator=predictive_generator)
        agg_normalized = normalize_new_kline_features(agg_prepared)
        aligned_features[name] = _align_scale_features(base_ts, agg_normalized, feature_cols, bars)

    feature_tensor = np.stack([aligned_features[name] for name in scale_order], axis=1)
    return feature_tensor.astype(np.float32), scale_order


# ---------------------------------------------------------------------------
# Utilities
# ---------------------------------------------------------------------------

def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def add_recent_low_features(candles: pd.DataFrame, lookback: int = STRUCT_LOW_LOOKBACK) -> None:
    n = len(candles)
    if n == 0:
        candles["recent_low_distance_pct"] = np.zeros(0, dtype=np.float32)
        candles["recent_low_age"] = np.zeros(0, dtype=np.float32)
        candles["recent_low_price_raw"] = np.zeros(0, dtype=np.float32)
        return

    low_raw = candles.get("low_raw")
    close_raw = candles.get("close_raw")
    if low_raw is None or close_raw is None:
        raise KeyError("low_raw/close_raw columns are required before computing recent lows")

    lows = low_raw.to_numpy(dtype=np.float32)
    closes = close_raw.to_numpy(dtype=np.float32)
    struct_price = np.zeros(n, dtype=np.float32)
    age = np.zeros(n, dtype=np.float32)

    last_low_idx = 0
    last_low_price = lows[0]
    struct_price[0] = last_low_price
    age[0] = 0.0

    for i in range(1, n):
        window_start = max(0, i - lookback)
        if last_low_idx < window_start:
            window = lows[window_start:i]
            if window.size == 0:
                last_low_idx = i - 1
                last_low_price = lows[last_low_idx]
            else:
                rel_idx = int(np.argmin(window))
                last_low_idx = window_start + rel_idx
                last_low_price = lows[last_low_idx]

        prev_idx = i - 1
        if prev_idx >= 0 and lows[prev_idx] <= last_low_price:
            last_low_idx = prev_idx
            last_low_price = lows[last_low_idx]

        struct_price[i] = last_low_price
        age[i] = float(i - last_low_idx)

    distance_pct = np.zeros(n, dtype=np.float32)
    valid = struct_price > 1e-9
    distance_pct[valid] = (closes[valid] - struct_price[valid]) / struct_price[valid] * 100.0
    distance_pct[~valid] = 0.0

    candles["recent_low_distance_pct"] = np.clip(distance_pct, -50.0, 300.0)
    candles["recent_low_age"] = age
    candles["recent_low_price_raw"] = struct_price


def add_support_resistance_features(
    candles: pd.DataFrame,
    *,
    lookback: int = STRUCT_SUPPORT_WINDOW,
    left_bars: int = STRUCT_SUPPORT_LEFT_BARS,
    right_bars: int = STRUCT_SUPPORT_RIGHT_BARS,
    cluster_bars: int = STRUCT_SUPPORT_CLUSTER_BARS,
    max_levels: int = STRUCT_SUPPORT_MAX_LEVELS,
    max_pct: float = STRUCT_SUPPORT_MAX_PCT,
) -> None:
    """TradingView-style pivot clustering for recent highs/lows (see provided Pine script)."""
    n = len(candles)
    if n == 0:
        candles["support_dist_pct"] = np.zeros(0, dtype=np.float32)
        candles["resistance_dist_pct"] = np.zeros(0, dtype=np.float32)
        candles["support_price_raw"] = np.zeros(0, dtype=np.float32)
        candles["resistance_price_raw"] = np.zeros(0, dtype=np.float32)
        return

    lows = candles.get("low_raw")
    highs = candles.get("high_raw")
    closes = candles.get("close_raw")
    if lows is None or highs is None or closes is None:
        raise KeyError("low_raw, high_raw, close_raw required for support/resistance features")

    high_vals = highs.to_numpy(dtype=np.float32)
    low_vals = lows.to_numpy(dtype=np.float32)
    close_vals = closes.to_numpy(dtype=np.float32)

    def _pivot_series(values: np.ndarray, is_high: bool) -> np.ndarray:
        pivots = np.full_like(values, np.nan, dtype=np.float32)
        if len(values) == 0:
            return pivots
        for idx in range(left_bars, len(values) - right_bars):
            window = values[idx - left_bars : idx + right_bars + 1]
            if not np.all(np.isfinite(window)):
                continue
            center = values[idx]
            left_slice = window[:left_bars]
            right_slice = window[left_bars + 1 :]
            if is_high:
                if center > np.max(left_slice) and center > np.max(right_slice) and center >= np.max(window):
                    pivots[idx] = center
            else:
                if center < np.min(left_slice) and center < np.min(right_slice) and center <= np.min(window):
                    pivots[idx] = center
        return pivots

    pivot_high = _pivot_series(high_vals, is_high=True)
    pivot_low = _pivot_series(low_vals, is_high=False)

    pivot_high_idx = np.where(np.isfinite(pivot_high))[0]
    pivot_high_px = pivot_high[pivot_high_idx]
    pivot_low_idx = np.where(np.isfinite(pivot_low))[0]
    pivot_low_px = pivot_low[pivot_low_idx]

    support_dist = np.zeros(n, dtype=np.float32)
    resistance_dist = np.zeros(n, dtype=np.float32)
    support_price = np.zeros(n, dtype=np.float32)
    resistance_price = np.zeros(n, dtype=np.float32)

    for bar_idx in range(n):
        close_price = float(close_vals[bar_idx])
        if not np.isfinite(close_price) or close_price <= 0:
            continue

        max_offset = min(lookback - 1, max(0, bar_idx - 1))
        window_start = max(0, bar_idx - max_offset)

        hi_lo = bisect_left(pivot_high_idx, window_start)
        hi_hi = bisect_right(pivot_high_idx, bar_idx)
        lo_lo = bisect_left(pivot_low_idx, window_start)
        lo_hi = bisect_right(pivot_low_idx, bar_idx)

        kept_hi_idx: List[int] = []
        kept_hi_px: List[float] = []
        kept_lo_idx: List[int] = []
        kept_lo_px: List[float] = []
        found_high = 0
        found_low = 0

        hi_ptr = hi_hi - 1
        lo_ptr = lo_hi - 1
        max_allowed = close_price * (1.0 + max_pct)
        min_allowed = close_price * (1.0 - max_pct)

        while hi_ptr >= hi_lo or lo_ptr >= lo_lo:
            next_high_idx = pivot_high_idx[hi_ptr] if hi_ptr >= hi_lo else -1
            next_low_idx = pivot_low_idx[lo_ptr] if lo_ptr >= lo_lo else -1
            next_idx = max(next_high_idx, next_low_idx)
            if next_idx < 0:
                break

            if next_high_idx == next_idx:
                price = float(pivot_high_px[hi_ptr])
                if price > close_price and price <= max_allowed and found_high < max_levels:
                    merged = False
                    for j, existing_idx in enumerate(kept_hi_idx):
                        if abs(next_high_idx - existing_idx) <= cluster_bars:
                            merged = True
                            if price > kept_hi_px[j]:
                                kept_hi_idx[j] = next_high_idx
                                kept_hi_px[j] = price
                            break
                    if not merged:
                        kept_hi_idx.append(next_high_idx)
                        kept_hi_px.append(price)
                    found_high += 1
                hi_ptr -= 1

            if next_low_idx == next_idx:
                price = float(pivot_low_px[lo_ptr])
                if price < close_price and price >= min_allowed and found_low < max_levels:
                    merged = False
                    for j, existing_idx in enumerate(kept_lo_idx):
                        if abs(next_low_idx - existing_idx) <= cluster_bars:
                            merged = True
                            if price < kept_lo_px[j]:
                                kept_lo_idx[j] = next_low_idx
                                kept_lo_px[j] = price
                            break
                    if not merged:
                        kept_lo_idx.append(next_low_idx)
                        kept_lo_px.append(price)
                    found_low += 1
                lo_ptr -= 1

            if found_high >= max_levels and found_low >= max_levels:
                break

        if kept_lo_px:
            diffs = np.abs(np.array(kept_lo_px, dtype=np.float32) - close_price)
            best_idx = int(np.argmin(diffs))
            best_price = float(kept_lo_px[best_idx])
            support_price[bar_idx] = best_price
            support_dist[bar_idx] = (best_price - close_price) / close_price * 100.0

        if kept_hi_px:
            diffs = np.abs(np.array(kept_hi_px, dtype=np.float32) - close_price)
            best_idx = int(np.argmin(diffs))
            best_price = float(kept_hi_px[best_idx])
            resistance_price[bar_idx] = best_price
            resistance_dist[bar_idx] = (best_price - close_price) / close_price * 100.0

    candles["support_dist_pct"] = support_dist
    candles["resistance_dist_pct"] = resistance_dist
    candles["support_price_raw"] = support_price
    candles["resistance_price_raw"] = resistance_price


def add_trend_and_volatility_features(candles: pd.DataFrame, window: int = LINFIT_WINDOW) -> None:
    n = len(candles)
    if n == 0:
        candles["linfit_close_60"] = np.zeros(0, dtype=np.float32)
        candles["dir_vol_ratio_60"] = np.zeros(0, dtype=np.float32)
        candles["linfit_close_60_raw"] = np.zeros(0, dtype=np.float32)
        candles["dir_vol_ratio_60_raw"] = np.zeros(0, dtype=np.float32)
        return

    closes = candles.get("close_raw")
    if closes is None:
        raise KeyError("close_raw column required for trend features")
    close_vals = closes.to_numpy(dtype=np.float32)
    linfit = np.full(n, np.nan, dtype=np.float32)
    ratio = np.zeros(n, dtype=np.float32)

    for i in range(n):
        start = max(0, i - window + 1)
        window_closes = close_vals[start : i + 1]
        w_len = len(window_closes)
        if w_len < 2:
            continue
        x = np.arange(w_len, dtype=np.float32)
        x_mean = float(x.mean())
        y_mean = float(window_closes.mean())
        denom = float(np.sum((x - x_mean) ** 2))
        if denom <= 1e-8:
            continue
        slope = float(np.sum((x - x_mean) * (window_closes - y_mean))) / denom
        intercept = y_mean - slope * x_mean
        linfit[i] = slope * x[-1] + intercept

        net_move = abs(window_closes[-1] - window_closes[0])
        total_move = np.sum(np.abs(np.diff(window_closes)))
        ratio[i] = float(net_move / total_move) if total_move > 1e-6 else 0.0

    candles["linfit_close_60"] = np.nan_to_num(linfit, nan=0.0)
    candles["dir_vol_ratio_60"] = np.clip(ratio, 0.0, 1.0)
    candles["linfit_close_60_raw"] = candles["linfit_close_60"].to_numpy(dtype=np.float32)
    candles["dir_vol_ratio_60_raw"] = candles["dir_vol_ratio_60"].to_numpy(dtype=np.float32)


def event_time_labels(close: np.ndarray, hist: int, horizon: int, hold: int, bps: int) -> np.ndarray:
    from numpy.lib.stride_tricks import sliding_window_view

    T, H = len(close), int(horizon)
    if T < hist + H:
        return np.zeros((0,), dtype=np.int16)

    Nw = T - hist - H + 1
    u = np.arange(hist - 1, hist - 1 + Nw)
    p0 = close[u]
    barrier = p0 * (1.0 + bps / 10_000.0)

    FutAll = sliding_window_view(close[1:], H, axis=0)
    Fut = FutAll[u]
    above = (Fut >= barrier[:, None]).astype(np.int8)

    if hold <= 1:
        idx = np.argmax(above, axis=1)
        any_true = above.any(axis=1)
        y = (idx + 1).astype(np.int16)
        y[~any_true] = 0
        return y

    kernel = np.ones(hold, dtype=np.int8)
    conv = np.apply_along_axis(lambda r: np.convolve(r, kernel, mode="valid"), 1, above)
    start_idx = np.argmax(conv == hold, axis=1)
    any_true = (conv == hold).any(axis=1)
    y = np.zeros(Nw, dtype=np.int16)
    y[any_true] = (start_idx[any_true] + 1).astype(np.int16)
    return y


def compute_setup_vectors(candles: pd.DataFrame) -> Tuple[pd.DataFrame, pd.DataFrame]:
    base_df = candles[["timestamp", "open", "high", "low", "close", "volume_raw" if "volume_raw" in candles.columns else "volume"]].copy()
    base_df = base_df.rename(columns={"volume_raw": "volume"})
    features = engineer_features(base_df)
    for removed in REMOVED_SETUP_FEATURES:
        features[removed] = 0.0

    missing_bin = [c for c in SETUP_BIN_BASE_COLS if c not in features.columns]
    missing_cont = [c for c in SETUP_CONT_BASE_COLS if c not in features.columns]
    if missing_bin or missing_cont:
        raise KeyError(f"Missing setup columns: bin={missing_bin}, cont={missing_cont}")

    setup_bin = features[SETUP_BIN_BASE_COLS].copy().fillna(0.0).astype(np.float32)
    setup_cont = features[SETUP_CONT_BASE_COLS].copy().fillna(0.0).astype(np.float32)
    return setup_bin, setup_cont


def compute_quantiles_and_barrier(
    future_returns: np.ndarray,
    minutes_ahead: List[int],
    profit_threshold: float,
) -> Dict[str, float]:
    record: Dict[str, float] = {}
    if future_returns.size == 0:
        for k in ["q05", "q25", "q50", "q75", "cvar05", "barrier_outcome", "barrier_hit_minutes"]:
            record[k] = 0.0
        return record

    quantiles = np.quantile(future_returns, [0.05, 0.25, 0.5, 0.75])
    for key, val in zip(["q05", "q25", "q50", "q75"], quantiles):
        record[key] = float(val)

    lower_mask = future_returns <= quantiles[0]
    if np.any(lower_mask):
        record["cvar05"] = float(future_returns[lower_mask].mean())
    else:
        record["cvar05"] = float(quantiles[0])

    upper_idx = next((i for i, r in enumerate(future_returns) if r >= profit_threshold), None)
    lower_idx = next((i for i, r in enumerate(future_returns) if r <= -profit_threshold), None)

    if upper_idx is None and lower_idx is None:
        record["barrier_outcome"] = 0.0
        record["barrier_hit_minutes"] = float(minutes_ahead[-1])
    elif lower_idx is None or (upper_idx is not None and upper_idx <= lower_idx):
        record["barrier_outcome"] = 1.0
        record["barrier_hit_minutes"] = float(minutes_ahead[upper_idx])
    else:
        record["barrier_outcome"] = 2.0
        record["barrier_hit_minutes"] = float(minutes_ahead[lower_idx])

    return record


def apply_data_augmentation(
    X: np.ndarray,
    A: np.ndarray,
    M: pd.DataFrame,
    roi_col: str,
    config=ACTIVE_CONFIG,
    enable: bool = True,
    F: Optional[np.ndarray] = None,
) -> Tuple[np.ndarray, np.ndarray, Optional[np.ndarray], pd.DataFrame]:
    if not enable or len(M) == 0:
        log("Skipping augmentation (disabled or empty dataset)")
        return X, A, F, M

    rng = np.random.default_rng(42)
    roi_values = np.clip(M[roi_col].values.astype(np.float32), config.ROI_CLIP_MIN, config.ROI_CLIP_MAX)
    labels = (roi_values > config.PROFITABLE_THRESHOLD).astype(np.float32)

    pos_idx = np.where(labels > 0.5)[0]
    neg_idx = np.where(labels <= 0.5)[0]
    if len(pos_idx) == 0 or len(neg_idx) == 0:
        log("Cannot balance dataset (missing positive or negative samples)")
        return X, A, F, M

    target_total = int(math.ceil(len(M) * config.AUGMENTATION_FACTOR))
    target_pos = int(round(target_total * config.TARGET_POSITIVE_RATIO))
    target_neg = target_total - target_pos

    add_pos = max(0, target_pos - len(pos_idx))
    add_neg = max(0, target_neg - len(neg_idx))

    if add_pos == 0 and add_neg == 0:
        log("Dataset already meets targeted balance; no augmentation performed")
        return X, A, F, M

    log(f"Augmenting dataset: need {add_pos} positives, {add_neg} negatives")

    aug_indices: List[int] = []
    if add_pos:
        aug_indices.extend(rng.choice(pos_idx, size=add_pos, replace=True).tolist())
    if add_neg:
        aug_indices.extend(rng.choice(neg_idx, size=add_neg, replace=True).tolist())

    if not aug_indices:
        log("No augmented samples selected after planning step")
        return X, A, F, M

    noise_scale = config.FEATURE_NOISE_STD / 100.0
    aug_X: List[np.ndarray] = []
    aug_A: List[np.ndarray] = []
    aug_F: List[np.ndarray] = [] if F is not None else []
    aug_meta: List[pd.Series] = []

    for idx in aug_indices:
        x_aug = X[idx].copy()
        if noise_scale > 0:
            noise = rng.normal(loc=0.0, scale=noise_scale, size=x_aug.shape)
            x_aug = x_aug + x_aug * noise

        meta = M.iloc[idx].copy()
        delta = rng.choice(
            config.POSITIVE_AUGMENT_LEVELS if labels[idx] > 0.5 else config.NEGATIVE_AUGMENT_LEVELS
        )
        meta[roi_col] = float(np.clip(meta[roi_col] + delta, config.ROI_CLIP_MIN, config.ROI_CLIP_MAX))
        meta["is_augmented"] = 1

        aug_X.append(x_aug)
        aug_A.append(A[idx].copy())
        if F is not None:
            aug_F.append(F[idx].copy())
        aug_meta.append(meta)

    if not aug_X:
        log("No augmented tensors generated; returning original data")
        return X, A, F, M

    X_new = np.concatenate([X, np.stack(aug_X)], axis=0)
    A_new = np.concatenate([A, np.stack(aug_A)], axis=0)
    if F is not None and aug_F:
        F_new = np.concatenate([F, np.stack(aug_F)], axis=0)
    else:
        F_new = F
    M_new = pd.concat([M, pd.DataFrame(aug_meta)], ignore_index=True)

    log(f"Augmented dataset size: {len(M)} -> {len(M_new)}")
    return X_new, A_new, F_new, M_new


# ---------------------------------------------------------------------------
# Parallel helpers
# ---------------------------------------------------------------------------

def _extract_buy_chunk(
    start: int,
    end: int,
    hist: int,
    horizon: int,
    min_window_range_bps: float,
    feature_tensor: np.ndarray,
    close_raw: np.ndarray,
    volume_raw: np.ndarray,
    hazard: np.ndarray,
    horizon_minutes_list: List[int],
    profit_threshold: float,
    setup_bin_arr: np.ndarray,
    setup_cont_arr: np.ndarray,
    mints: np.ndarray,
    timestamps: np.ndarray,
) -> Tuple[List[np.ndarray], List[np.ndarray], List[np.ndarray], List[Dict[str, object]]]:
    loc_X: List[np.ndarray] = []
    loc_A: List[np.ndarray] = []
    loc_F: List[np.ndarray] = []
    loc_meta: List[Dict[str, object]] = []

    for seq_start in range(start, end):
        seq_end = seq_start + hist
        future_end = seq_end + horizon

        if seq_end < STRUCT_SUPPORT_WINDOW:
            continue

        seq_features = feature_tensor[seq_start:seq_end]  # [hist, S, F]
        seq_prices = close_raw[seq_start:seq_end]
        future_prices = close_raw[seq_end:future_end]
        future_volume = volume_raw[seq_end:future_end]

        mean_price = np.mean(seq_prices) if np.any(seq_prices) else 1.0
        price_range = np.max(seq_prices) - np.min(seq_prices)
        range_bps = (price_range / mean_price) * 10000 if mean_price > 0 else 0.0
        if range_bps < min_window_range_bps:
            continue

        current_price = seq_prices[-1]
        if not np.isfinite(current_price) or current_price <= 0:
            continue

        n_scales = seq_features.shape[1]
        entry_indicator = np.zeros((hist, n_scales, 1), dtype=np.float32)
        entry_indicator[-1, 0, 0] = 1.0  # only 15m token gets entry flag
        seq_tensor = np.concatenate([seq_features, entry_indicator], axis=2)

        attn = np.full(hist, ATTN_BASE_WEIGHT, dtype=np.float32)
        attn[-RECENT_ATTENTION_CANDLES:] = ATTN_RECENT_WEIGHT

        future_returns_np = np.empty(horizon, dtype=np.float32)
        for idx, future_price in enumerate(future_prices, start=1):
            if not np.isfinite(future_price) or future_price <= 0 or current_price <= 0:
                ret = 0.0
            else:
                denom = max(abs(current_price), ROI_FLOOR_ABS_PRICE)
                ret = (future_price - current_price) / denom * 100.0
            future_returns_np[idx - 1] = float(np.clip(ret, ACTIVE_CONFIG.ROI_CLIP_MIN, ACTIVE_CONFIG.ROI_CLIP_MAX))

        returns_dict = {f"return_{horizon_minutes_list[i]}m": float(future_returns_np[i]) for i in range(horizon)}

        short_slice = future_returns_np[:12]
        med_slice = future_returns_np[:24]
        hour_slice = future_returns_np[:4]

        short_max = float(short_slice.max()) if short_slice.size else 0.0
        short_arg = int(short_slice.argmax()) + 1 if short_slice.size else 0
        med_max = float(med_slice.max()) if med_slice.size else 0.0
        med_arg = int(med_slice.argmax()) + 1 if med_slice.size else 0
        full_max = float(future_returns_np.max()) if future_returns_np.size else 0.0
        full_arg = int(future_returns_np.argmax()) + 1 if future_returns_np.size else 0
        min_return_60m = float(hour_slice.min()) if hour_slice.size else 0.0

        rolling_min = np.min(seq_prices)
        rolling_max = np.max(seq_prices)
        range_span = max(rolling_max - rolling_min, 1e-9)
        dip_relative = (current_price - rolling_min) / range_span
        rolling_mean = np.mean(seq_prices)
        rolling_std = np.std(seq_prices)
        dip_z = (current_price - rolling_mean) / max(rolling_std, 1e-6)
        trough_index = int(np.argmin(seq_prices))
        trough_minutes_behind = hist - 1 - trough_index

        dip_condition_met = (dip_relative <= 0.35) or (dip_z <= 1.0)
        peak_condition_met = dip_relative >= 0.65
        rebound_condition_met = short_max >= BUY_MIN_PROFIT_PCT
        profit_condition_met = full_max >= BUY_MIN_PROFIT_PCT

        momentum_condition_met = profit_condition_met and (
            (not dip_condition_met and peak_condition_met) or (not rebound_condition_met)
        )

        should_enter = bool(
            (dip_condition_met and rebound_condition_met and profit_condition_met)
            or momentum_condition_met
        )
        trough_safe_label = bool(
            (trough_minutes_behind <= 1)
            and (min_return_60m > -0.3)
            and profit_condition_met
        )
        if should_enter:
            negative_reason = "dip_rebound" if (dip_condition_met and rebound_condition_met) else "momentum"
        elif not profit_condition_met:
            negative_reason = "insufficient_profit"
        elif not dip_condition_met and peak_condition_met:
            negative_reason = "peak"
        elif not dip_condition_met:
            negative_reason = "no_dip"
        elif not rebound_condition_met:
            negative_reason = "no_rebound"
        else:
            negative_reason = "other"

        hazard_idx = int(hazard[seq_start]) if seq_start < len(hazard) else 0

        quant_risk = compute_quantiles_and_barrier(future_returns_np, horizon_minutes_list, profit_threshold)

        setup_idx = max(seq_end - 1, 0)
        setup_bin_target = setup_bin_arr[setup_idx]
        setup_cont_target = setup_cont_arr[setup_idx]

        meta: Dict[str, object] = {
            "mint": mints[seq_end - 1],
            "timestamp": timestamps[seq_end - 1],
            "liquidity": float(volume_raw[seq_end - 1]),
            "hazard_event_index_30m": hazard_idx,
            "hazard_event_index_window": hazard_idx,
            "entry_price": float(current_price),
            "dip_relative_position": float(dip_relative),
            "dip_zscore": float(dip_z),
            "trough_minutes_behind": int(trough_minutes_behind),
            "should_enter_label": should_enter,
            "trough_safe_label": trough_safe_label,
            "negative_reason": negative_reason,
            "best_future_return_pct": float(short_max),
            "best_future_minutes": int(horizon_minutes_list[short_arg - 1]) if short_arg > 0 else 0,
            "max_future_return_pct": float(full_max),
            "max_future_minutes": int(horizon_minutes_list[full_arg - 1]) if full_arg > 0 else 0,
            "max_return_360m": float(med_max),
            "max_return_360m_minutes": int(horizon_minutes_list[med_arg - 1]) if med_arg > 0 else 0,
            "min_return_60m": float(min_return_60m),
            "window_future_candles": int(len(future_prices)),
            "future_volume_sum": float(np.nansum(future_volume)),
            "setup_target_horizon": 1,
        }

        meta.update(returns_dict)
        meta["risk_quantile_05"] = quant_risk["q05"]
        meta["risk_quantile_25"] = quant_risk["q25"]
        meta["risk_quantile_50"] = quant_risk["q50"]
        meta["risk_quantile_75"] = quant_risk["q75"]
        meta["risk_cvar_05"] = quant_risk["cvar05"]
        meta["barrier_outcome"] = quant_risk["barrier_outcome"]
        meta["barrier_hit_minutes"] = quant_risk["barrier_hit_minutes"]

        for col_name, value in zip(SETUP_BIN_BASE_COLS, setup_bin_target):
            meta[f"setup_bin_{col_name}"] = float(value)
        for col_name, value in zip(SETUP_CONT_BASE_COLS, setup_cont_target):
            meta[f"setup_cont_{col_name}"] = float(value)

        loc_X.append(seq_tensor)
        loc_A.append(attn)
        loc_F.append(feature_tensor[seq_end:future_end])
        loc_meta.append(meta)

    return loc_X, loc_A, loc_F, loc_meta


# ---------------------------------------------------------------------------
# Sequence extraction
# ---------------------------------------------------------------------------

def extract_sequences_from_new_kline(
    candles: pd.DataFrame,
    hist_candles: int,
    horizon_candles: int,
    min_window_range_bps: float,
    hold_minutes: int,
    bps: int,
    *,
    feature_tensor: Optional[np.ndarray] = None,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, pd.DataFrame]:
    hist = max(hist_candles, NEW_HISTORY_CANDLES)
    horizon = max(horizon_candles, NEW_FUTURE_CANDLES)
    min_total = hist + horizon
    n_scales_default = len(TIMEFRAME_SPECS)

    if len(candles) < min_total:
        return (
            np.zeros((0, hist, n_scales_default, len(NEW_KLINE_NUMERIC_COLUMNS) + 1), dtype=np.float32),
            np.zeros((0, hist, 1), dtype=np.float32),
            np.zeros((0, horizon, n_scales_default, len(NEW_KLINE_NUMERIC_COLUMNS)), dtype=np.float32),
            pd.DataFrame(),
        )

    if feature_tensor is None:
        feature_tensor = candles[NEW_KLINE_NUMERIC_COLUMNS].to_numpy(np.float32)[:, None, :]
    n_scales = feature_tensor.shape[1]

    close_raw = candles["close_raw"].astype(np.float32).values
    volume_raw = candles.get("quote_asset_volume_raw", candles["quote_asset_volume"]).astype(np.float32).values

    setup_bin_df, setup_cont_df = compute_setup_vectors(candles)
    setup_bin_arr = setup_bin_df.to_numpy(dtype=np.float32)
    setup_cont_arr = setup_cont_df.to_numpy(dtype=np.float32)
    hazard = event_time_labels(close_raw, hist, horizon, hold_minutes, bps)

    step_minutes = 15
    horizon_minutes_list = [step_minutes * k for k in range(1, horizon + 1)]

    total_sequences = len(candles) - min_total + 1
    X_list: List[np.ndarray] = []
    A_list: List[np.ndarray] = []
    F_list: List[np.ndarray] = []
    meta_records: List[Dict[str, object]] = []

    profit_threshold = ACTIVE_CONFIG.PROFITABLE_THRESHOLD

    import multiprocessing as mp

    env_workers = int(os.getenv("FB_EXTRACT_WORKERS", "0") or 0)
    num_workers = max(1, min(mp.cpu_count(), env_workers)) if env_workers > 0 else max(1, mp.cpu_count())
    env_chunk = int(os.getenv("FB_EXTRACT_CHUNK", "0") or 0)
    chunk_size = env_chunk if env_chunk > 0 else max(200, total_sequences // (num_workers * 4))
    ranges: List[Tuple[int, int]] = []
    start_idx = 0
    while start_idx < total_sequences:
        end_idx = min(total_sequences, start_idx + chunk_size)
        ranges.append((start_idx, end_idx))
        start_idx = end_idx

    mints = candles["mint"].to_numpy()
    timestamps = candles["timestamp"].to_numpy()

    if num_workers > 1 and len(ranges) > 1:
        with mp.get_context("fork").Pool(processes=num_workers) as pool:
            args_iter = (
                (start, end, hist, horizon, min_window_range_bps, feature_tensor, close_raw, volume_raw, hazard,
                 horizon_minutes_list, profit_threshold, setup_bin_arr, setup_cont_arr, mints, timestamps)
                for start, end in ranges
            )
            for loc_X, loc_A, loc_F, loc_meta in pool.starmap(_extract_buy_chunk, args_iter):
                X_list.extend(loc_X)
                A_list.extend(loc_A)
                F_list.extend(loc_F)
                meta_records.extend(loc_meta)
    else:
        loc_X, loc_A, loc_F, loc_meta = _extract_buy_chunk(
            0,
            total_sequences,
            hist,
            horizon,
            min_window_range_bps,
            feature_tensor,
            close_raw,
            volume_raw,
            hazard,
            horizon_minutes_list,
            profit_threshold,
            setup_bin_arr,
            setup_cont_arr,
            mints,
            timestamps,
        )
        X_list.extend(loc_X)
        A_list.extend(loc_A)
        F_list.extend(loc_F)
        meta_records.extend(loc_meta)

    if not X_list:
        return (
            np.zeros((0, hist, n_scales, len(NEW_KLINE_NUMERIC_COLUMNS) + 1), dtype=np.float32),
            np.zeros((0, hist, 1), dtype=np.float32),
            np.zeros((0, horizon, n_scales, len(NEW_KLINE_NUMERIC_COLUMNS)), dtype=np.float32),
            pd.DataFrame(),
        )

    X = np.stack(X_list).astype(np.float32)
    F = np.stack(F_list).astype(np.float32)
    A = np.stack(A_list).astype(np.float32)[:, :, None]
    M = pd.DataFrame(meta_records)
    return X, A, F, M


# ---------------------------------------------------------------------------
# CLI and main
# ---------------------------------------------------------------------------

def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="15-minute BUY feature builder")
    ap.add_argument("--src", type=str, required=True, help="Path to 15m CSV/Parquet data")
    ap.add_argument("--out", type=str, default=".", help="Output directory")
    ap.add_argument("--hist", type=int, default=NEW_HISTORY_CANDLES, help="History length (candles)")
    ap.add_argument("--horizon", type=int, default=NEW_FUTURE_CANDLES, help="Future horizon (candles)")
    ap.add_argument("--min-window-range-bps", type=float, default=5.0, help="Minimum in-window price range (bps)")
    ap.add_argument("--hold", type=int, default=2, help="Consecutive candles over barrier for hazard label")
    ap.add_argument("--bps", type=int, default=50, help="Barrier in basis points for hazard label")
    ap.add_argument("--augment", action="store_true", help="Force enable balanced augmentation")
    ap.add_argument("--no-augment", action="store_true", help="Disable augmentation")
    return ap.parse_args()


def main() -> None:
    args = parse_args()
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    src = Path(args.src)
    if not src.exists():
        raise FileNotFoundError(f"Source file not found: {src}")

    predictive_gen = PredictiveFeatureGenerator(dataset_path=str(src), product_id="SOL-USD")

    log("Loading 15-minute candles...")
    if src.suffix.lower() == ".parquet":
        raw_df = pd.read_parquet(src)
    else:
        try:
            raw_df = pd.read_parquet(src)
        except Exception:
            raw_df = pd.read_csv(src)

    dataset_kind = detect_dataset_format(raw_df)
    if dataset_kind != "new_15m":
        raise RuntimeError("This builder expects the new 15-minute aggregated dataset format.")

    candles = prepare_new_kline_dataframe(raw_df, predictive_generator=predictive_gen)
    log(f"Loaded {len(candles):,} 15m rows")
    candles = normalize_new_kline_features(candles)
    candles.to_parquet(out_dir / "new_candles_15m.parquet", index=False)

    feature_tensor, scale_order = build_multiscale_feature_tensor(candles, raw_df, predictive_gen)
    log(f"Multiscale features built with scales={scale_order}; tensor shape={feature_tensor.shape}")

    X, A, F, M = extract_sequences_from_new_kline(
        candles=candles,
        hist_candles=args.hist,
        horizon_candles=args.horizon,
        min_window_range_bps=args.min_window_range_bps,
        hold_minutes=args.hold,
        bps=args.bps,
        feature_tensor=feature_tensor,
    )

    if len(M) == 0:
        log("No sequences extracted; exiting")
        return

    M = M.reset_index(drop=True)
    M["base_row_id"] = np.arange(len(M), dtype=np.int64)
    M["is_augmented"] = 0

    roi_col = "best_future_return_pct"
    enable_aug = args.augment or (not args.no_augment and len(M) > 0)

    X_base, A_base, F_base, M_base = X, A, F, M.copy()
    if enable_aug:
        log("Applying balanced augmentation...")
        X_aug, A_aug, F_aug, M_aug = apply_data_augmentation(
            X_base, A_base, M_base, roi_col, ACTIVE_CONFIG, True, F=F_base
        )
    else:
        log("Augmentation disabled")
        X_aug, A_aug, F_aug, M_aug = X_base, A_base, F_base, M_base

    np.save(out_dir / "sequence_features_15m_buy_base.npy", X_base)
    np.save(out_dir / "attention_weights_15m_buy_base.npy", A_base)
    np.save(out_dir / "sequence_future_15m_buy_base.npy", F_base)
    M_base.to_parquet(out_dir / "sequence_metadata_15m_buy_base.parquet", index=False)

    np.save(out_dir / "sequence_features_15m_buy.npy", X_aug)
    np.save(out_dir / "attention_weights_15m_buy.npy", A_aug)
    np.save(out_dir / "sequence_future_15m_buy.npy", F_aug)
    M_aug.to_parquet(out_dir / "sequence_metadata_15m_buy.parquet", index=False)

    setup_info = {
        "mode": "buy",
        "target": "setup_next_candle",
        "horizon_candles": 1,
        "bin_columns": [f"setup_bin_{c}" for c in SETUP_BIN_BASE_COLS],
        "bin_source_columns": SETUP_BIN_BASE_COLS,
        "cont_columns": [f"setup_cont_{c}" for c in SETUP_CONT_BASE_COLS],
        "cont_source_columns": SETUP_CONT_BASE_COLS,
        "quantile_levels": [0.05, 0.25, 0.5, 0.75],
        "barrier_outcome_values": {"0": "none", "1": "take_profit", "2": "stop_loss"},
    }
    with open(out_dir / "setup_vector_info_buy.json", "w", encoding="utf-8") as fh:
        json.dump(setup_info, fh, indent=2)

    log(f"Saved base dataset: X{X_base.shape}, A{A_base.shape}, F{F_base.shape}, M={len(M_base)}")
    log(f"Saved augmented dataset: X{X_aug.shape}, A{A_aug.shape}, F{F_aug.shape}, M={len(M_aug)}")
    log("Feature building complete.")


if __name__ == "__main__":
    main()
