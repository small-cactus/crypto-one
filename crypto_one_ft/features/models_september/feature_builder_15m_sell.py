#!/usr/bin/env python3
"""
15-minute SELL/exit feature builder with setup-vector and risk targets.
Exit labeling is drawdown-based:
  - Hazard label = time-to-drawdown breach (<= -bps) with optional hold.
  - should_exit_label = 1 if any forward return <= -PROFITABLE_THRESHOLD within horizon.
Aux outputs include drawdown quantiles and first-stable-exit after drop.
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
from typing import Dict, List, Optional, Tuple, Sequence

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
except ImportError as exc:
    raise ImportError(
        "Unable to import engineer_features from analyze.py. "
        "Ensure /home/<user>/Documents/analyze.py is available."
    ) from exc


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

NEW_HISTORY_CANDLES = 60
NEW_FUTURE_CANDLES = 60
RECENT_ATTENTION_CANDLES = 5
ATTN_BASE_WEIGHT = 0.2
ATTN_RECENT_WEIGHT = 1.0
ROI_FLOOR_ABS_PRICE = 1e-4
STRUCT_LOW_LOOKBACK = 96
STRUCT_SUPPORT_WINDOW = 5000
STRUCT_SUPPORT_LEFT_BARS = 3
STRUCT_SUPPORT_RIGHT_BARS = 3
STRUCT_SUPPORT_CLUSTER_BARS = 30
STRUCT_SUPPORT_MAX_LEVELS = 20
STRUCT_SUPPORT_MAX_PCT = 0.10
LINFIT_WINDOW = 60
BUY_META_PATH = Path("sequence_metadata_15m_buy_base.parquet")

# Multi-timeframe aggregation specs (expressed in 15m bars)
TIMEFRAME_SPECS = [
    ("15m", 1),
    ("1h", 4),
    ("2h", 8),
    ("3h", 12),
    ("4h", 16),
]
BAR_SECONDS = 900

# Resistance-aware bonus shaping
RESIST_NEAR_TOL_PCT = 1.0    # within 1% of nearest resistance counts as "near" (spec requirement)
RESIST_BREAK_TOL_PCT = 1.0   # resistance considered unbreached if future highs stay within +1%
RESIST_EXIT_BONUS_PCT = 0.25 # bonus (percentage points) added to exit ROI target when conditions met
RESIST_LOOKAHEAD_LIMIT = 30  # only consider the next 30 closed candles when checking resistance breach
NO_HIGHER_EPS_PCT = 0.05     # tolerance when deciding "no higher price in next 10 bars" (pct)

# Exit heuristics
EXIT_MIN_RETURN_PCT = 0.10            # trigger for stability search (percent)
EXIT_STABILITY_STEPS = 12             # lookahead bars to confirm "no bounce"
EXIT_STABILITY_EPSILON = 0.0005       # ~5 bps wiggle tolerance
EXIT_TIME_STOP_STEPS = 24             # fallback if no stability found

# Swing-based profit-taking (aims for >=1% moves, avoids churn)
SWING_PROFIT_FLOOR_PCT = 1.2          # must see at least this peak before exiting
SWING_GIVEBACK_PCT = 0.2              # exit when giveback from peak >= this
SWING_FLAT_BARS = 3                   # bars without new high to allow half-giveback exit
SWING_MIN_REALIZED_PCT = 1.0          # require realized at exit to be >= this

# Take‑profit target shaping (Option A)
TP_ALPHA_PROFIT = 1.0
TP_BETA_REGRET = 0.001
TP_GAMMA_TIME = 0.0005
TP_TAU = 1.0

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
SELL_NEUTRAL_FEATURES = {"vol_atr_50"}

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

    if all(col in df.columns for col in PREDICTIVE_COLUMNS):
        return _ensure_predictive_columns(df)

    base = df.drop(columns=[c for c in PREDICTIVE_COLUMNS if c in df.columns], errors="ignore")
    generator = predictive_generator or PredictiveFeatureGenerator()
    enriched, _ = generator.generate(base)
    return _ensure_predictive_columns(enriched)


def _equal_profit_delay(roi_path: List[float], start_idx: int, bar_minutes: int) -> float:
    """Minutes until the same ROI reappears at or above the current level."""
    cur = roi_path[start_idx]
    for j in range(start_idx + 1, len(roi_path)):
        if roi_path[j] >= cur - 1e-9:
            return float((j - start_idx) * bar_minutes)
    return float((len(roi_path) - start_idx) * bar_minutes)


def compute_take_profit_scores(
    roi_path: List[float],
    bar_minutes: int = 15,
    alpha: float = TP_ALPHA_PROFIT,
    beta: float = TP_BETA_REGRET,
    gamma: float = TP_GAMMA_TIME,
    tau: float = TP_TAU,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Compute per-step soft take-profit targets:
      - roi_path: list of forward ROIs (percent) per future candle
      - returns (scores, probabilities) where probabilities are softmax over scores
    """
    if not roi_path:
        return np.zeros(0, dtype=np.float32), np.zeros(0, dtype=np.float32)

    scores: List[float] = []
    for k, roi_k in enumerate(roi_path):
        regret = _equal_profit_delay(roi_path, k, bar_minutes)
        time_term = (k + 1) * bar_minutes  # k starts at 0 => first future candle = 1 step
        score = alpha * roi_k - beta * regret - gamma * time_term
        scores.append(score)

    scores_np = np.asarray(scores, dtype=np.float32)
    scores_np = scores_np - np.max(scores_np)  # stability
    probs = np.exp(scores_np / max(tau, 1e-6))
    denom = probs.sum()
    if denom <= 0:
        probs = np.full_like(probs, fill_value=1.0 / len(probs))
    else:
        probs = probs / denom
    return scores_np, probs.astype(np.float32)


def detect_dataset_format(df: pd.DataFrame) -> str:
    return "new_15m" if NEW_KLINE_REQUIRED_COLUMNS.issubset(set(df.columns)) else "legacy"


def _ensure_numeric(series: pd.Series) -> pd.Series:
    return pd.to_numeric(series, errors="coerce")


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
    """Compute support/resistance via clustered pivots (matches provided Pine script)."""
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


def prepare_new_kline_dataframe(
    df: pd.DataFrame,
    *,
    enable_predictive: bool = True,
    predictive_generator: Optional[PredictiveFeatureGenerator] = None,
) -> pd.DataFrame:
    d = df.copy()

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
                numeric = _ensure_numeric(d[col]).astype(np.float32)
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

    # Try to backfill OHLCV_raw from Coinbase for better intraday fidelity.
    try:
        start_ts = pd.to_datetime(d["open_time"].iloc[0], utc=True)
        end_ts = pd.to_datetime(d["open_time"].iloc[-1], utc=True) + pd.Timedelta(minutes=15)
        raw_history = fetch_coinbase_history("SOL-USD", start_ts, end_ts, granularity=900)
        raw_history = raw_history.set_index("timestamp")
        aligned = raw_history.reindex(pd.to_datetime(d["timestamp"], utc=True))
        for col in ("open", "high", "low", "close", "volume"):
            if col in aligned.columns:
                values = aligned[col].to_numpy(dtype=np.float32)
                if np.count_nonzero(np.isfinite(values)):
                    d[f"{col}_raw"] = values
    except Exception as exc:  # noqa: BLE001
        log(f"⚠️  Failed to backfill raw Coinbase prices: {exc}")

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


def _aggregate_timeframe(raw_df: pd.DataFrame, bars_per_bucket: int) -> pd.DataFrame:
    """
    Downsample 15m raw OHLCV to a larger timeframe by simple OHLCV aggregation.
    Maintains start-aligned buckets so that each aggregated candle spans an
    integer number of 15m bars and shares the same temporal grid as the 15m data.
    """
    df = raw_df.copy()
    if "open_time" not in df.columns:
        raise KeyError("raw_df must include open_time for aggregation")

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
    """Map aggregated timeframe rows back to each 15m bar by shared bucket_id."""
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
    Build per-timeframe normalized features aligned to every 15m row.
    Returns:
        feature_tensor: [T, S, F] where S=len(TIMEFRAME_SPECS), F=len(NEW_KLINE_NUMERIC_COLUMNS)
        scale_order: list of timeframe labels matching S dimension order
    """
    feature_cols = list(NEW_KLINE_NUMERIC_COLUMNS)
    scale_order = [name for name, _ in TIMEFRAME_SPECS]

    aligned_features: Dict[str, np.ndarray] = {}
    # Base 15m already prepared/normalized
    aligned_features["15m"] = base_candles[feature_cols].to_numpy(np.float32)
    base_ts = base_candles["timestamp"]

    for name, bars in TIMEFRAME_SPECS[1:]:
        agg_raw = _aggregate_timeframe(raw_df, bars)
        agg_prepared = prepare_new_kline_dataframe(agg_raw, predictive_generator=predictive_generator)
        agg_normalized = normalize_new_kline_features(agg_prepared)
        aligned_features[name] = _align_scale_features(base_ts, agg_normalized, feature_cols, bars)

    feature_tensor = np.stack([aligned_features[name] for name in scale_order], axis=1)
    return feature_tensor.astype(np.float32), scale_order


def event_time_labels_drawdown(close: np.ndarray, hist: int, horizon: int, hold: int, bps: int) -> np.ndarray:
    """
    Time to first drawdown breach of size `bps` (<= -bps), requiring `hold` consecutive bars.
    Returns classes in [0..H], where 0=censor (no breach in window), 1..H=index of first breach minute.
    """
    from numpy.lib.stride_tricks import sliding_window_view

    T, H = len(close), int(horizon)
    if T < hist + H:
        return np.zeros((0,), dtype=np.int16)

    Nw = T - hist - H + 1
    u = np.arange(hist - 1, hist - 1 + Nw)
    p0 = close[u]
    barrier = p0 * (1.0 - bps / 10_000.0)

    FutAll = sliding_window_view(close[1:], H, axis=0)  # shape [T-1-H+1, H]
    Fut = FutAll[u]
    below = (Fut <= barrier[:, None]).astype(np.int8)

    if hold <= 1:
        idx = np.argmax(below, axis=1)
        any_true = below.any(axis=1)
        y = (idx + 1).astype(np.int16)
        y[~any_true] = 0
        return y

    kernel = np.ones(hold, dtype=np.int8)
    conv = np.apply_along_axis(lambda r: np.convolve(r, kernel, mode="valid"), 1, below)
    start_idx = np.argmax(conv == hold, axis=1)
    any_true = (conv == hold).any(axis=1)
    y = np.zeros(Nw, dtype=np.int16)
    y[any_true] = (start_idx[any_true] + 1).astype(np.int16)
    return y


def compute_setup_vectors(candles: pd.DataFrame) -> Tuple[pd.DataFrame, pd.DataFrame]:
    base_df = candles[
        ["timestamp", "open", "high", "low", "close", "volume_raw" if "volume_raw" in candles.columns else "volume"]
    ].copy()
    base_df = base_df.rename(columns={"volume_raw": "volume"})
    features = engineer_features(base_df)
    for removed in REMOVED_SETUP_FEATURES:
        features[removed] = 0.0
    for column in SELL_NEUTRAL_FEATURES:
        features[column] = 0.0

    missing_bin = [c for c in SETUP_BIN_BASE_COLS if c not in features.columns]
    missing_cont = [c for c in SETUP_CONT_BASE_COLS if c not in features.columns]
    if missing_bin or missing_cont:
        raise KeyError(f"Missing setup columns: bin={missing_bin}, cont={missing_cont}")

    setup_bin = features[SETUP_BIN_BASE_COLS].copy().fillna(0.0).astype(np.float32)
    setup_cont = features[SETUP_CONT_BASE_COLS].copy().fillna(0.0).astype(np.float32)
    return setup_bin, setup_cont


def compute_drawdown_stats(drawdowns: np.ndarray, minutes_ahead: List[int], threshold: float) -> Dict[str, float]:
    """
    drawdowns = -forward_returns (percent). threshold in percent, positive.
    barrier_outcome: 0=none, 1=drawdown_breach, 2=relief_rally (>= threshold positive return).
    """
    record: Dict[str, float] = {}
    if drawdowns.size == 0:
        for k in ["q05", "q25", "q50", "q75", "cvar05", "barrier_outcome", "barrier_hit_minutes"]:
            record[k] = 0.0
        return record

    quantiles = np.quantile(drawdowns, [0.05, 0.25, 0.5, 0.75])
    for key, val in zip(["q05", "q25", "q50", "q75"], quantiles):
        record[key] = float(val)

    lower_mask = drawdowns >= quantiles[0]
    record["cvar05"] = float(drawdowns[lower_mask].mean()) if np.any(lower_mask) else float(quantiles[0])

    breach_idx = next((i for i, r in enumerate(drawdowns) if r >= threshold), None)
    relief_idx = next((i for i, r in enumerate(drawdowns) if r <= -threshold), None)

    if breach_idx is None and relief_idx is None:
        record["barrier_outcome"] = 0.0
        record["barrier_hit_minutes"] = float(minutes_ahead[-1])
    elif breach_idx is not None and (relief_idx is None or breach_idx <= relief_idx):
        record["barrier_outcome"] = 1.0
        record["barrier_hit_minutes"] = float(minutes_ahead[breach_idx])
    else:
        record["barrier_outcome"] = 2.0
        record["barrier_hit_minutes"] = float(minutes_ahead[relief_idx])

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
    """
    Balanced oversampling by should_exit_label. Does not perturb ROI targets for exits.
    """
    if not enable or len(M) == 0:
        log("Skipping augmentation (disabled or empty dataset)")
        return X, A, None, M

    rng = np.random.default_rng(24)

    if "should_exit_label" in M.columns:
        labels = M["should_exit_label"].astype(np.float32).values
    else:
        thr = float(config.PROFITABLE_THRESHOLD)
        roi_values = np.clip(M[roi_col].values.astype(np.float32), config.ROI_CLIP_MIN, config.ROI_CLIP_MAX)
        labels = (roi_values <= -thr).astype(np.float32)  # drawdown-positive = 1

    pos_idx = np.where(labels > 0.5)[0]
    neg_idx = np.where(labels <= 0.5)[0]
    if len(pos_idx) == 0 or len(neg_idx) == 0:
        log("Cannot balance dataset (need both positive and negative samples)")
        return X, A, None, M

    target_total = int(math.ceil(len(M) * config.AUGMENTATION_FACTOR))
    target_pos = int(round(target_total * config.TARGET_POSITIVE_RATIO))
    target_neg = target_total - target_pos

    add_pos = max(0, target_pos - len(pos_idx))
    add_neg = max(0, target_neg - len(neg_idx))

    if add_pos == 0 and add_neg == 0:
        log("Dataset already balanced; no augmentation performed")
        return X, A, None, M

    aug_indices: List[int] = []
    if add_pos:
        aug_indices.extend(rng.choice(pos_idx, size=add_pos, replace=True).tolist())
    if add_neg:
        aug_indices.extend(rng.choice(neg_idx, size=add_neg, replace=True).tolist())

    noise_scale = config.FEATURE_NOISE_STD / 100.0
    aug_X, aug_A, aug_meta = [], [], []
    aug_F: List[np.ndarray] = []

    for idx in aug_indices:
        x_aug = X[idx].copy()
        if noise_scale > 0:
            noise = rng.normal(loc=0.0, scale=noise_scale, size=x_aug.shape)
            x_aug = x_aug + x_aug * noise

        meta = M.iloc[idx].copy()
        meta["is_augmented"] = 1  # do not fudge ROI for exit targets

        aug_X.append(x_aug)
        aug_A.append(A[idx].copy())
        aug_F.append(F[idx].copy() if F is not None else None)
        aug_meta.append(meta)

    if not aug_X:
        log("No augmented rows created after sampling")
        return X, A, F, M

    X_new = np.concatenate([X, np.stack(aug_X)], axis=0)
    A_new = np.concatenate([A, np.stack(aug_A)], axis=0)
    if F is not None:
        valid_aug_f = [f for f in aug_F if f is not None]
        F_new = np.concatenate([F, np.stack(valid_aug_f)], axis=0) if valid_aug_f else F
    else:
        F_new = None
    M_new = pd.concat([M, pd.DataFrame(aug_meta)], ignore_index=True)
    log(f"Augmented dataset size: {len(M)} -> {len(M_new)}")
    return X_new, A_new, F_new, M_new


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
    n_scales = len(TIMEFRAME_SPECS)

    if len(candles) < min_total:
        return (
            np.zeros((0, hist, n_scales, len(NEW_KLINE_NUMERIC_COLUMNS) + 1), dtype=np.float32),
            np.zeros((0, hist, 1), dtype=np.float32),
            np.zeros((0, horizon, n_scales, len(NEW_KLINE_NUMERIC_COLUMNS)), dtype=np.float32),
            pd.DataFrame(),
        )

    if feature_tensor is None:
        base_features = candles[NEW_KLINE_NUMERIC_COLUMNS].to_numpy(np.float32)
        feature_tensor = base_features[:, None, :]
    n_scales = feature_tensor.shape[1]

    close_raw = candles["close_raw"].astype(np.float32).values
    volume_raw = candles.get("quote_asset_volume_raw", candles["quote_asset_volume"]).astype(np.float32).values
    high_raw = candles.get("high_raw", candles["high"]).astype(np.float32).values

    setup_bin_df, setup_cont_df = compute_setup_vectors(candles)

    # For live-aligned inputs, do not embed historical buy markers (live data
    # cannot supply them). Keep entry_indicator at the current bar.
    buy_meta: Optional[pd.DataFrame] = None
    ts_values = candles["timestamp"].to_numpy()

    # Drawdown hazard: time to drop of bps
    hazard = event_time_labels_drawdown(close_raw, hist, horizon, hold_minutes, bps)

    step_minutes = 15
    horizon_minutes_list = [step_minutes * k for k in range(1, horizon + 1)]
    total_sequences = len(candles) - min_total + 1

    X_list: List[np.ndarray] = []
    F_list: List[np.ndarray] = []
    A_list: List[np.ndarray] = []
    meta_records: List[Dict[str, object]] = []

    thr_pct = float(ACTIVE_CONFIG.PROFITABLE_THRESHOLD)  # magnitude in percent

    for seq_start in range(total_sequences):
        seq_end = seq_start + hist
        future_end = seq_end + horizon
        cur_ts = candles["timestamp"].iloc[seq_end - 1]

        if seq_end < STRUCT_SUPPORT_WINDOW:
            continue

        seq_features = feature_tensor[seq_start:seq_end]  # [hist, S, F]
        seq_prices = close_raw[seq_start:seq_end]
        future_prices = close_raw[seq_end:future_end]
        future_highs = high_raw[seq_end:future_end]
        future_volume = volume_raw[seq_end:future_end]

        mean_price = np.mean(seq_prices) if np.any(seq_prices) else 1.0
        price_range = np.max(seq_prices) - np.min(seq_prices)
        range_bps = (price_range / mean_price) * 10000 if mean_price > 0 else 0.0
        if range_bps < min_window_range_bps:
            continue

        current_price = seq_prices[-1]
        if not np.isfinite(current_price) or current_price <= 0:
            continue

        # Token for "entry just happened"
        entry_indicator = np.zeros((hist, 1), dtype=np.float32)

        linked_buy_row = -1
        linked_buy_ts = pd.NaT
        linked_buy_price = np.nan
        buy_to_sell_return = 0.0
        buy_to_sell_minutes = 0
        # Entry indicator only on the 15m token (index 0) at current bar
        entry_indicator = np.zeros((hist, n_scales, 1), dtype=np.float32)
        entry_indicator[-1, 0, 0] = 1.0

        seq_tensor = np.concatenate([seq_features, entry_indicator], axis=2)  # [hist, S, F+1]
        future_features = feature_tensor[seq_end:future_end]  # [horizon, S, F]

        # Simple recency attention prior
        attn = np.full(hist, ATTN_BASE_WEIGHT, dtype=np.float32)
        attn[-RECENT_ATTENTION_CANDLES:] = ATTN_RECENT_WEIGHT

        future_returns: List[float] = []
        returns_dict: Dict[str, float] = {}
        worst_return = np.inf  # most negative
        worst_step = 0
        first10_returns: List[float] = []

        stability_step = None
        stability_return = 0.0

        # iterate forward path
        for idx, future_price in enumerate(future_prices, start=1):
            if not np.isfinite(future_price) or future_price <= 0 or current_price <= 0:
                ret = 0.0
            else:
                denom = max(abs(current_price), ROI_FLOOR_ABS_PRICE)
                ret = (future_price - current_price) / denom * 100.0  # percent
            ret = float(np.clip(ret, ACTIVE_CONFIG.ROI_CLIP_MIN, ACTIVE_CONFIG.ROI_CLIP_MAX))
            minutes_ahead = horizon_minutes_list[idx - 1]
            returns_dict[f"return_{minutes_ahead}m"] = ret
            future_returns.append(ret)
            if idx <= 10:
                first10_returns.append(ret)

            if ret < worst_return:
                worst_return = ret
                worst_step = idx

            # Exit "stability": first drop of at least EXIT_MIN_RETURN_PCT with no bounce afterwards
            if stability_step is None and ret <= -EXIT_MIN_RETURN_PCT:
                future_window = future_prices[idx : idx + EXIT_STABILITY_STEPS]
                future_high = np.max(future_window) if future_window.size else future_price
                if future_high <= future_price * (1 + EXIT_STABILITY_EPSILON):
                    stability_step = idx
                    stability_return = ret

        future_returns_np = np.array(future_returns, dtype=np.float32) if future_returns else np.zeros(0, dtype=np.float32)

        # Take-profit scoring (price path only)
        tp_scores, tp_probs = compute_take_profit_scores(future_returns, bar_minutes=step_minutes)
        if tp_probs.size > 0:
            tp_best_idx = int(np.argmax(tp_probs))
            tp_best_minutes = int((tp_best_idx + 1) * step_minutes)
            tp_best_return = float(future_returns[tp_best_idx])
            tp_best_delay = float(_equal_profit_delay(future_returns, tp_best_idx, step_minutes))
            tp_entropy = float(-(tp_probs * np.log(tp_probs + 1e-9)).sum())
        else:
            tp_best_idx = 0
            tp_best_minutes = 0
            tp_best_return = 0.0
            tp_best_delay = 0.0
            tp_entropy = 0.0

        # Fallback stability: time stop
        if stability_step is None:
            fallback_step = min(EXIT_TIME_STOP_STEPS, len(future_prices))
            if fallback_step > 0:
                price = future_prices[fallback_step - 1]
                stability_return = (price - current_price) / max(abs(current_price), ROI_FLOOR_ABS_PRICE) * 100.0
                stability_step = fallback_step
            else:
                stability_step = 0
                stability_return = 0.0
            stability_fallback = True
        else:
            stability_fallback = False

        # Swing-based profit-taking exit (>=1.2% peak, exit on 0.2% giveback or flatline)
        swing_peak_return = -np.inf
        swing_peak_idx = -1
        swing_exit_idx = None
        swing_exit_return = 0.0
        swing_exit_minutes = 0
        denom_price = max(abs(current_price), ROI_FLOOR_ABS_PRICE)

        for idx, (high_px, close_px) in enumerate(zip(future_highs, future_prices)):
            if not np.isfinite(high_px) or high_px <= 0 or denom_price <= 0:
                hi_ret = 0.0
            else:
                hi_ret = (high_px - current_price) / denom_price * 100.0
            if hi_ret > swing_peak_return:
                swing_peak_return = hi_ret
                swing_peak_idx = idx

            if swing_peak_return >= SWING_PROFIT_FLOOR_PCT:
                realized_ret = (
                    (close_px - current_price) / denom_price * 100.0
                    if np.isfinite(close_px) and close_px > 0
                    else 0.0
                )
                giveback = swing_peak_return - realized_ret
                no_new_high = (idx - swing_peak_idx) >= SWING_FLAT_BARS
                exit_trigger = (giveback >= SWING_GIVEBACK_PCT) or (
                    giveback >= SWING_GIVEBACK_PCT * 0.5 and no_new_high
                )
                if exit_trigger:
                    swing_exit_idx = idx
                    swing_exit_return = float(
                        np.clip(realized_ret, ACTIVE_CONFIG.ROI_CLIP_MIN, ACTIVE_CONFIG.ROI_CLIP_MAX)
                    )
                    swing_exit_minutes = (
                        int(horizon_minutes_list[idx]) if idx < len(horizon_minutes_list) else int((idx + 1) * step_minutes)
                    )
                    break

        if swing_exit_idx is None:
            last_idx = len(future_prices) - 1
            if last_idx >= 0:
                realized_ret = (
                    (future_prices[last_idx] - current_price) / denom_price * 100.0
                    if np.isfinite(future_prices[last_idx]) and future_prices[last_idx] > 0
                    else 0.0
                )
                swing_exit_return = float(
                    np.clip(realized_ret, ACTIVE_CONFIG.ROI_CLIP_MIN, ACTIVE_CONFIG.ROI_CLIP_MAX)
                )
                swing_exit_minutes = (
                    int(horizon_minutes_list[last_idx])
                    if last_idx < len(horizon_minutes_list)
                    else int((last_idx + 1) * step_minutes)
                )
            else:
                swing_exit_return = 0.0
                swing_exit_minutes = 0

        if not np.isfinite(swing_peak_return):
            swing_peak_return = 0.0
        swing_peak_return = float(np.clip(swing_peak_return, ACTIVE_CONFIG.ROI_CLIP_MIN, ACTIVE_CONFIG.ROI_CLIP_MAX))
        swing_capture_ratio = float(swing_exit_return / swing_peak_return) if swing_peak_return > 1e-6 else 0.0
        swing_should_exit = bool(
            swing_peak_return >= SWING_PROFIT_FLOOR_PCT and swing_exit_return >= SWING_MIN_REALIZED_PCT
        )

        # ROI from linked buy (if present) to swing exit
        if linked_buy_row >= 0 and np.isfinite(linked_buy_price):
            exit_price = current_price * (1 + swing_exit_return / 100.0)
            buy_to_sell_return = float(
                (exit_price - linked_buy_price) / max(abs(linked_buy_price), ROI_FLOOR_ABS_PRICE) * 100.0
            )
            delta_minutes = int(round((cur_ts - linked_buy_ts).total_seconds() / 60.0)) if pd.notna(linked_buy_ts) else 0
            buy_to_sell_minutes = max(0, delta_minutes + int(swing_exit_minutes))
        else:
            buy_to_sell_return = float(swing_exit_return)
            buy_to_sell_minutes = int(swing_exit_minutes)

        # Time to FIRST drawdown breach at magnitude thr_pct
        breach_idx = next((i for i, r in enumerate(future_returns, start=1) if r <= -thr_pct), 0)
        should_exit = breach_idx > 0

        # Minutes bookkeeping
        if worst_step and worst_step <= len(horizon_minutes_list):
            worst_minutes = int(horizon_minutes_list[worst_step - 1])
        else:
            worst_minutes = int(worst_step * step_minutes)

        if stability_step and stability_step <= len(horizon_minutes_list):
            stability_minutes = int(horizon_minutes_list[stability_step - 1])
        else:
            stability_minutes = int(stability_step * step_minutes)

        # Hazard only active if label positive (keeps censoring consistent)
        hazard_idx = int(hazard[seq_start]) if seq_start < len(hazard) else 0
        if not should_exit:
            hazard_idx = 0

        # Drawdown stats (positive numbers = percent drop magnitude)
        drawdowns = -future_returns_np
        drawdown_stats = compute_drawdown_stats(drawdowns, horizon_minutes_list, thr_pct)

        if first10_returns:
            max_ret_10 = float(np.max(first10_returns))
            min_ret_10 = float(np.min(first10_returns))
        else:
            max_ret_10 = 0.0
            min_ret_10 = 0.0
        no_higher_10 = bool(max_ret_10 <= NO_HIGHER_EPS_PCT)

        # Setup vectors at prediction time (t = seq_end)
        # Align with live inference: use current bar's setup row, not the next.
        setup_idx = max(seq_end - 1, 0)
        setup_bin_target = setup_bin_df.iloc[setup_idx].to_numpy(dtype=np.float32)
        setup_cont_target = setup_cont_df.iloc[setup_idx].to_numpy(dtype=np.float32)

        # Resistance-aware bonus: reward exits taken near the nearest resistance when that level is not breached later.
        res_price = float(candles.get("resistance_price_raw", pd.Series(dtype=np.float32)).iloc[seq_end - 1])
        res_gap_pct = (
            abs(res_price - current_price) / max(abs(current_price), ROI_FLOOR_ABS_PRICE) * 100.0
            if res_price > 0
            else np.nan
        )
        lookahead_slice = future_prices[:RESIST_LOOKAHEAD_LIMIT] if future_prices.size else future_prices
        future_high = float(np.max(lookahead_slice) if lookahead_slice.size else current_price)
        resistance_not_breached = bool(
            res_price > 0 and future_high <= res_price * (1 + RESIST_BREAK_TOL_PCT / 100.0)
        )
        resistance_near = bool(res_price > 0 and np.isfinite(res_gap_pct) and res_gap_pct <= RESIST_NEAR_TOL_PCT)
        resistance_bonus_pct = RESIST_EXIT_BONUS_PCT if (resistance_near and resistance_not_breached) else 0.0
        adjusted_exit_return = float(worst_return if np.isfinite(worst_return) else 0.0) + resistance_bonus_pct

        meta: Dict[str, object] = {
            "mint": candles["mint"].iloc[seq_end - 1],
            "timestamp": candles["timestamp"].iloc[seq_end - 1],
            "liquidity": float(volume_raw[seq_end - 1]),
            "hazard_event_index_30m": hazard_idx,
            "hazard_event_index_window": hazard_idx,
            "entry_price": float(current_price),
            "linked_buy_row_id": int(linked_buy_row),
            "linked_buy_timestamp": cur_ts if pd.notna(cur_ts) else pd.NaT,
            "linked_buy_price": float(linked_buy_price) if np.isfinite(linked_buy_price) else np.nan,

            # Exit targets (negative is bad for a long)
            "best_exit_return_pct": adjusted_exit_return,  # most negative forward return + bonus when near unbreached resistance
            "best_exit_minutes": int(worst_minutes) if worst_step > 0 else 0,

            "worst_exit_return_pct": float(worst_return if np.isfinite(worst_return) else 0.0),  # alias (raw)
            "min_future_return_pct": float(worst_return if np.isfinite(worst_return) else 0.0),

            "window_future_candles": int(len(future_prices)),
            "max_future_return_pct": float(np.max(future_returns_np) if future_returns_np.size else 0.0),

            # Use swing-based profit-taking as primary exit label; keep drawdown separately
            "should_exit_label": bool(swing_should_exit),
            "drawdown_should_exit_label": bool(should_exit),
            "swing_should_exit_label": bool(swing_should_exit),
            "swing_exit_return_pct": float(swing_exit_return),
            "swing_exit_minutes": int(swing_exit_minutes),
            "swing_peak_return_pct": float(swing_peak_return),
            "swing_capture_ratio": float(swing_capture_ratio),
            "buy_to_sell_return_pct": float(buy_to_sell_return),
            "buy_to_sell_minutes": int(buy_to_sell_minutes),

            "stability_exit_minutes": int(stability_minutes),
            "stability_exit_return_pct": float(stability_return),
            "stability_exit_fallback": bool(stability_fallback),
            "fallback_exit_minutes": int(stability_minutes) if stability_fallback else 0,
            "fallback_exit_return_pct": float(stability_return) if stability_fallback else 0.0,

            "future_volume_sum": float(np.nansum(future_volume)),
            "setup_target_horizon": 1,

            # Take-profit annotations (for Option A head)
            "tp_best_exit_minutes": int(tp_best_minutes),
            "tp_best_exit_return_pct": float(tp_best_return),
            "tp_best_equal_profit_delay_min": float(tp_best_delay),
            "tp_target_entropy": float(tp_entropy),
        }

        for key, value in returns_dict.items():
            meta[key] = value

        meta["drawdown_quantile_05"] = drawdown_stats["q05"]
        meta["drawdown_quantile_25"] = drawdown_stats["q25"]
        meta["drawdown_quantile_50"] = drawdown_stats["q50"]
        meta["drawdown_quantile_75"] = drawdown_stats["q75"]
        meta["drawdown_cvar_05"] = drawdown_stats["cvar05"]
        meta["drawdown_barrier_outcome"] = drawdown_stats["barrier_outcome"]
        meta["drawdown_barrier_hit_minutes"] = drawdown_stats["barrier_hit_minutes"]
        meta["resistance_exit_bonus_pct"] = float(resistance_bonus_pct)
        meta["resistance_gap_pct"] = float(res_gap_pct) if np.isfinite(res_gap_pct) else np.nan
        meta["resistance_not_breached"] = bool(resistance_not_breached)
        meta["resistance_price_snapshot"] = float(res_price)
        meta["future_max_return_10m"] = max_ret_10
        meta["future_min_return_10m"] = min_ret_10
        meta["no_higher_10"] = bool(no_higher_10)

        for col_name, value in zip(SETUP_BIN_BASE_COLS, setup_bin_target):
            meta[f"setup_bin_{col_name}"] = float(value)
        for col_name, value in zip(SETUP_CONT_BASE_COLS, setup_cont_target):
            meta[f"setup_cont_{col_name}"] = float(value)

        X_list.append(seq_tensor)
        F_list.append(future_features)
        A_list.append(attn)
        meta_records.append(meta)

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


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="15-minute SELL feature builder")
    ap.add_argument("--src", type=str, required=True, help="Path to 15m CSV/Parquet data")
    ap.add_argument("--out", type=str, default=".", help="Output directory")
    ap.add_argument("--hist", type=int, default=NEW_HISTORY_CANDLES, help="History length (candles)")
    ap.add_argument("--horizon", type=int, default=NEW_FUTURE_CANDLES, help="Future horizon (candles)")
    ap.add_argument("--min-window-range-bps", type=float, default=5.0, help="Minimum in-window range (bps)")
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

    log("Loading 15-minute candles (sell)...")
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
    candles.to_parquet(out_dir / "new_candles_15m_sell.parquet", index=False)

    # Build multiscale feature tensor and attach for extraction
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

    # Use buy-to-sell ROI if present; else swing-based ROI; fallback to stability.
    if "buy_to_sell_return_pct" in M.columns:
        roi_col = "buy_to_sell_return_pct"
    elif "swing_exit_return_pct" in M.columns:
        roi_col = "swing_exit_return_pct"
    else:
        roi_col = "stability_exit_return_pct"
    enable_aug = args.augment or (not args.no_augment and len(M) > 0)

    X_base, A_base, F_base, M_base = X, A, F, M.copy()
    if enable_aug:
        log("Applying balanced augmentation for sell dataset (label-driven)...")
        X_aug, A_aug, F_aug, M_aug = apply_data_augmentation(
            X_base, A_base, M_base, roi_col, ACTIVE_CONFIG, True, F=F_base
        )
    else:
        log("Augmentation disabled")
        X_aug, A_aug, F_aug, M_aug = X_base, A_base, F_base, M_base

    np.save(out_dir / "sequence_features_15m_sell_base.npy", X_base)
    np.save(out_dir / "attention_weights_15m_sell_base.npy", A_base)
    np.save(out_dir / "sequence_future_15m_sell_base.npy", F_base)
    M_base.to_parquet(out_dir / "sequence_metadata_15m_sell_base.parquet", index=False)

    np.save(out_dir / "sequence_features_15m_sell.npy", X_aug)
    np.save(out_dir / "attention_weights_15m_sell.npy", A_aug)
    np.save(out_dir / "sequence_future_15m_sell.npy", F_aug)
    M_aug.to_parquet(out_dir / "sequence_metadata_15m_sell.parquet", index=False)

    setup_info = {
        "mode": "sell",
        "target": "setup_next_candle",
        "horizon_candles": 1,
        "bin_columns": [f"setup_bin_{c}" for c in SETUP_BIN_BASE_COLS],
        "bin_source_columns": SETUP_BIN_BASE_COLS,
        "cont_columns": [f"setup_cont_{c}" for c in SETUP_CONT_BASE_COLS],
        "cont_source_columns": SETUP_CONT_BASE_COLS,
        "drawdown_quantile_levels": [0.05, 0.25, 0.5, 0.75],
        "drawdown_barrier_outcome_values": {"0": "none", "1": "drawdown_breach", "2": "relief_rally"},
    }
    with open(out_dir / "setup_vector_info_sell.json", "w", encoding="utf-8") as fh:
        json.dump(setup_info, fh, indent=2)

    log(f"Saved base sell dataset: X{X_base.shape}, A{A_base.shape}, F{F_base.shape}, M={len(M_base)}")
    log(f"Saved augmented sell dataset: X{X_aug.shape}, A{A_aug.shape}, F{F_aug.shape}, M={len(M_aug)}")
    log("Sell feature building complete.")


if __name__ == "__main__":
    main()
