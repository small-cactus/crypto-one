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
import sys
import time
from pathlib import Path
from typing import Callable, Dict, List, Optional, Sequence, Tuple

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
STRUCT_LOW_LOOKBACK = 96          # 24 hours of 15m candles
STRUCT_SUPPORT_WINDOW = 5000      # structural support/resistance lookback (15m * 5000 ≈ 52 days)
LINFIT_WINDOW = 60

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
    generator = predictive_generator or PredictiveFeatureGenerator()
    enriched, _ = generator.generate(df)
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

    add_recent_low_features(d)
    add_support_resistance_features(d)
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
    candles = candles.copy()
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
        candles[col] = np.clip(np.nan_to_num(norm, nan=0.0, posinf=0.0, neginf=0.0), -10.0, 10.0)

    return candles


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


def _compress_extrema(
    values: np.ndarray,
    spacing: int,
    merge_pct: float,
    is_low: bool,
) -> Tuple[List[int], List[float]]:
    """Return chronologically compressed extrema respecting spacing and merge rules."""
    idxs: List[int] = []
    vals: List[float] = []
    comp: Callable[[float, float], bool] = (lambda a, b: a < b) if is_low else (lambda a, b: a > b)

    for i, v in enumerate(values):
        if not np.isfinite(v):
            continue
        if not idxs:
            idxs.append(i)
            vals.append(float(v))
            continue
        if i - idxs[-1] < spacing:
            if comp(float(v), vals[-1]):
                idxs[-1] = i
                vals[-1] = float(v)
        else:
            idxs.append(i)
            vals.append(float(v))

    merged_idx: List[int] = []
    merged_val: List[float] = []
    for i, v in zip(idxs, vals):
        if not merged_idx:
            merged_idx.append(i)
            merged_val.append(v)
            continue
        prev_v = merged_val[-1]
        if abs(v - prev_v) <= merge_pct * prev_v:
            if comp(v, prev_v):
                merged_idx[-1] = i
                merged_val[-1] = v
        else:
            merged_idx.append(i)
            merged_val.append(v)
    return merged_idx, merged_val


def _nearest_level_distance(
    close_price: float,
    start_idx: int,
    end_idx: int,
    extrema_idx: List[int],
    extrema_val: List[float],
    price_tolerance: float,
    is_low: bool,
) -> Tuple[float, float]:
    """Return (distance_pct, anchor_price) for nearest qualifying level, or (0, 0) if none."""
    if close_price <= 0 or not extrema_idx:
        return 0.0, 0.0
    import bisect

    lo = bisect.bisect_left(extrema_idx, start_idx)
    hi = bisect.bisect_right(extrema_idx, end_idx)
    if lo >= hi:
        return 0.0, 0.0

    lower_bound = close_price * (1 - price_tolerance)
    upper_bound = close_price * (1 + price_tolerance)

    best_dist = float("inf")
    best_price = 0.0
    for idx, price in zip(extrema_idx[lo:hi], extrema_val[lo:hi]):
        if not np.isfinite(price):
            continue
        if price < lower_bound or price > upper_bound:
            continue
        dist = abs(price - close_price) / close_price
        if dist < best_dist:
            best_dist = dist
            best_price = price

    if best_price == 0.0:
        return 0.0, 0.0
    signed_dist_pct = (best_price - close_price) / close_price * 100.0
    return float(np.clip(signed_dist_pct, -50.0, 300.0)), float(best_price)


def add_support_resistance_features(
    candles: pd.DataFrame,
    *,
    lookback: int = STRUCT_SUPPORT_WINDOW,
    spacing: int = 30,
    merge_pct: float = 0.01,
    price_tolerance: float = 0.15,
) -> None:
    """
    Compute nearest support (lowest low) and resistance (highest high) distances
    for each candle using the preceding `lookback` window.
    """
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

    low_vals = lows.to_numpy(dtype=np.float32)
    high_vals = highs.to_numpy(dtype=np.float32)
    close_vals = closes.to_numpy(dtype=np.float32)

    low_idx, low_ext = _compress_extrema(low_vals, spacing=spacing, merge_pct=merge_pct, is_low=True)
    high_idx, high_ext = _compress_extrema(high_vals, spacing=spacing, merge_pct=merge_pct, is_low=False)

    support_dist = np.zeros(n, dtype=np.float32)
    resistance_dist = np.zeros(n, dtype=np.float32)
    support_price = np.zeros(n, dtype=np.float32)
    resistance_price = np.zeros(n, dtype=np.float32)

    for i in range(n):
        start = max(0, i - lookback + 1)
        end = i
        close_price = float(close_vals[i])
        supp_d, supp_p = _nearest_level_distance(
            close_price, start, end, low_idx, low_ext, price_tolerance, is_low=True
        )
        res_d, res_p = _nearest_level_distance(
            close_price, start, end, high_idx, high_ext, price_tolerance, is_low=False
        )
        support_dist[i] = supp_d
        resistance_dist[i] = res_d
        support_price[i] = supp_p
        resistance_price[i] = res_p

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
) -> Tuple[np.ndarray, np.ndarray, pd.DataFrame]:
    if not enable or len(M) == 0:
        log("Skipping augmentation (disabled or empty dataset)")
        return X, A, M

    rng = np.random.default_rng(42)
    roi_values = np.clip(M[roi_col].values.astype(np.float32), config.ROI_CLIP_MIN, config.ROI_CLIP_MAX)
    labels = (roi_values > config.PROFITABLE_THRESHOLD).astype(np.float32)

    pos_idx = np.where(labels > 0.5)[0]
    neg_idx = np.where(labels <= 0.5)[0]
    if len(pos_idx) == 0 or len(neg_idx) == 0:
        log("Cannot balance dataset (missing positive or negative samples)")
        return X, A, M

    target_total = int(math.ceil(len(M) * config.AUGMENTATION_FACTOR))
    target_pos = int(round(target_total * config.TARGET_POSITIVE_RATIO))
    target_neg = target_total - target_pos

    add_pos = max(0, target_pos - len(pos_idx))
    add_neg = max(0, target_neg - len(neg_idx))

    if add_pos == 0 and add_neg == 0:
        log("Dataset already meets targeted balance; no augmentation performed")
        return X, A, M

    log(f"Augmenting dataset: need {add_pos} positives, {add_neg} negatives")

    aug_indices: List[int] = []
    if add_pos:
        aug_indices.extend(rng.choice(pos_idx, size=add_pos, replace=True).tolist())
    if add_neg:
        aug_indices.extend(rng.choice(neg_idx, size=add_neg, replace=True).tolist())

    if not aug_indices:
        log("No augmented samples selected after planning step")
        return X, A, M

    noise_scale = config.FEATURE_NOISE_STD / 100.0
    aug_X = []
    aug_A = []
    aug_meta = []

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
        aug_meta.append(meta)

    if not aug_X:
        log("No augmented tensors generated; returning original data")
        return X, A, M

    X_new = np.concatenate([X, np.stack(aug_X)], axis=0)
    A_new = np.concatenate([A, np.stack(aug_A)], axis=0)
    M_new = pd.concat([M, pd.DataFrame(aug_meta)], ignore_index=True)

    log(f"Augmented dataset size: {len(M)} -> {len(M_new)}")
    return X_new, A_new, M_new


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
) -> Tuple[np.ndarray, np.ndarray, pd.DataFrame]:
    hist = max(hist_candles, NEW_HISTORY_CANDLES)
    horizon = max(horizon_candles, NEW_FUTURE_CANDLES)
    min_total = hist + horizon

    if len(candles) < min_total:
        return (
            np.zeros((0, hist, 1, len(NEW_KLINE_NUMERIC_COLUMNS) + 1), dtype=np.float32),
            np.zeros((0, hist, 1), dtype=np.float32),
            pd.DataFrame(),
        )

    base_features = candles[NEW_KLINE_NUMERIC_COLUMNS].to_numpy(np.float32)
    close_raw = candles["close_raw"].astype(np.float32).values
    volume_raw = candles.get("quote_asset_volume_raw", candles["quote_asset_volume"]).astype(np.float32).values

    setup_bin_df, setup_cont_df = compute_setup_vectors(candles)
    hazard = event_time_labels(close_raw, hist, horizon, hold_minutes, bps)

    step_minutes = 15
    horizon_minutes_list = [step_minutes * k for k in range(1, horizon + 1)]

    total_sequences = len(candles) - min_total + 1
    X_list: List[np.ndarray] = []
    A_list: List[np.ndarray] = []
    meta_records: List[Dict[str, object]] = []

    profit_threshold = ACTIVE_CONFIG.PROFITABLE_THRESHOLD

    for seq_start in range(total_sequences):
        seq_end = seq_start + hist
        future_end = seq_end + horizon

        # Enforce structural support/resistance lookback availability.
        if seq_end < STRUCT_SUPPORT_WINDOW:
            continue

        seq_features = base_features[seq_start:seq_end]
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

        entry_indicator = np.zeros((hist, 1), dtype=np.float32)
        entry_indicator[-1, 0] = 1.0
        seq_tensor = np.concatenate([seq_features, entry_indicator], axis=1)

        attn = np.full(hist, ATTN_BASE_WEIGHT, dtype=np.float32)
        attn[-RECENT_ATTENTION_CANDLES:] = ATTN_RECENT_WEIGHT

        future_returns: List[float] = []
        returns_dict: Dict[str, float] = {}
        for idx, future_price in enumerate(future_prices, start=1):
            if not np.isfinite(future_price) or future_price <= 0 or current_price <= 0:
                ret = 0.0
            else:
                denom = max(abs(current_price), ROI_FLOOR_ABS_PRICE)
                ret = (future_price - current_price) / denom * 100.0
            ret = float(np.clip(ret, ACTIVE_CONFIG.ROI_CLIP_MIN, ACTIVE_CONFIG.ROI_CLIP_MAX))
            minutes_ahead = horizon_minutes_list[idx - 1]
            returns_dict[f"return_{minutes_ahead}m"] = ret
            future_returns.append(ret)

        future_returns_np = np.array(future_returns, dtype=np.float32)
        short_slice = future_returns_np[:12] if future_returns_np.size else np.zeros(0, dtype=np.float32)
        med_slice = future_returns_np[:24] if future_returns_np.size else np.zeros(0, dtype=np.float32)
        hour_slice = future_returns_np[:4] if future_returns_np.size else np.zeros(0, dtype=np.float32)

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
        rebound_condition_met = short_max >= 0.25

        should_enter = bool(dip_condition_met and rebound_condition_met)
        trough_safe_label = bool((trough_minutes_behind <= 1) and (min_return_60m > -0.3) and (short_max > 0.5))
        if should_enter:
            negative_reason = "dip_rebound"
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

        setup_bin_target = setup_bin_df.iloc[seq_end].to_numpy(dtype=np.float32)
        setup_cont_target = setup_cont_df.iloc[seq_end].to_numpy(dtype=np.float32)

        meta: Dict[str, object] = {
            "mint": candles["mint"].iloc[seq_end - 1],
            "timestamp": candles["timestamp"].iloc[seq_end - 1],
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

        X_list.append(seq_tensor)
        A_list.append(attn)
        meta_records.append(meta)

    if not X_list:
        return (
            np.zeros((0, hist, 1, len(NEW_KLINE_NUMERIC_COLUMNS) + 1), dtype=np.float32),
            np.zeros((0, hist, 1), dtype=np.float32),
            pd.DataFrame(),
        )

    X = np.stack(X_list).astype(np.float32)[:, :, None, :]
    A = np.stack(A_list).astype(np.float32)[:, :, None]
    M = pd.DataFrame(meta_records)
    return X, A, M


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

    X, A, M = extract_sequences_from_new_kline(
        candles=candles,
        hist_candles=args.hist,
        horizon_candles=args.horizon,
        min_window_range_bps=args.min_window_range_bps,
        hold_minutes=args.hold,
        bps=args.bps,
    )

    if len(M) == 0:
        log("No sequences extracted; exiting")
        return

    M = M.reset_index(drop=True)
    M["base_row_id"] = np.arange(len(M), dtype=np.int64)
    M["is_augmented"] = 0

    roi_col = "best_future_return_pct"
    enable_aug = args.augment or (not args.no_augment and len(M) > 0)

    X_base, A_base, M_base = X, A, M.copy()
    if enable_aug:
        log("Applying balanced augmentation...")
        X_aug, A_aug, M_aug = apply_data_augmentation(X_base, A_base, M_base, roi_col, ACTIVE_CONFIG, True)
    else:
        log("Augmentation disabled")
        X_aug, A_aug, M_aug = X_base, A_base, M_base

    np.save(out_dir / "sequence_features_15m_buy_base.npy", X_base)
    np.save(out_dir / "attention_weights_15m_buy_base.npy", A_base)
    M_base.to_parquet(out_dir / "sequence_metadata_15m_buy_base.parquet", index=False)

    np.save(out_dir / "sequence_features_15m_buy.npy", X_aug)
    np.save(out_dir / "attention_weights_15m_buy.npy", A_aug)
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

    log(f"Saved base dataset: X{X_base.shape}, A{A_base.shape}, M={len(M_base)}")
    log(f"Saved augmented dataset: X{X_aug.shape}, A{A_aug.shape}, M={len(M_aug)}")
    log("Feature building complete.")


if __name__ == "__main__":
    main()
