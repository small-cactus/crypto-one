#!/usr/bin/env python3
"""
1-Second Resolution Feature Builder for Hierarchical Learning.

Creates sequences where each minute contains 60 seconds of individual data points
instead of aggregated OHLCV candles. This allows the model to see micro-movements
within the context of minute-level patterns.

Output Shape: [N, minutes, 60, features_per_second]
Example: 30-minute sequence = [N, 30, 60, 5] where:
- N = number of sequences  
- 30 = minutes per sequence
- 60 = seconds per minute
- 5 = features per second (price, volume_rate, trade_intensity, buy_pressure, liquidity)

Key Changes from Original:
1. Interpolate raw ~3s tick data to exact 1-second intervals
2. Keep all 60 seconds of data per minute (no aggregation)
3. Each minute becomes a "super-candle" with 60 individual data points
4. Features per second: price, volume_rate, trade_intensity, buy_pressure, liquidity
5. Maintains temporal structure with minute boundaries preserved

Usage:
python3 feature_builder_1s_candles.py --src dataset_september/token_metrics.parquet --out . --hist 30
"""

import argparse
import math
import time
from pathlib import Path
from typing import Dict, List, Tuple
import warnings
warnings.filterwarnings('ignore')

import numpy as np
import pandas as pd
from scipy.interpolate import interp1d
from numpy.lib.stride_tricks import sliding_window_view

# Import augmentation config
from augmentation_config import ACTIVE_CONFIG


# --------- New format detection (15-minute klines) ---------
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

NEW_KLINE_NUMERIC_COLUMNS = [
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

# Window configuration for 15-minute aggregated dataset
NEW_HISTORY_CANDLES = 60          # 60 × 15m = 15 hours of context
NEW_FUTURE_CANDLES = 60           # Evaluate outcomes across the next 60 candles
RECENT_ATTENTION_CANDLES = 5      # Heavier attention on the most recent 5 candles
ATTN_BASE_WEIGHT = 0.2
ATTN_RECENT_WEIGHT = 1.0
ROI_FLOOR_ABS_PRICE = 1e-4        # Prevent ROI explosions when price magnitude ~0

# Dip / rebound heuristics for the 15-minute dataset
ENTRY_DIP_MAX_REL_POSITION = 0.35        # Require entry to be within the bottom 35% of trailing range
ENTRY_DIP_MAX_Z = 1.0                    # Or within 1 std above rolling mean
ENTRY_PEAK_MIN_REL_POSITION = 0.65       # Treat entries above 65% of range as peak-style negatives
REB_OUT_MIN_RETURN_PCT = 0.25            # Minimum short-horizon rebound (in percent) to consider positive
REB_SHORT_HORIZON_STEPS = 12             # 12 × 15m = 3 hours
REB_MED_HORIZON_STEPS = 24               # 6 hours for secondary diagnostics
STABILITY_EPSILON = 0.0005               # 5 bps tolerance when checking future highs (used for labels)


def detect_dataset_format(df: pd.DataFrame) -> str:
    """Return 'new_15m' if dataset matches the new aggregated kline format."""
    cols = set(df.columns)
    return "new_15m" if NEW_KLINE_REQUIRED_COLUMNS.issubset(cols) else "legacy_1s"


def _ensure_numeric(series: pd.Series) -> pd.Series:
    return pd.to_numeric(series, errors="coerce")


def prepare_new_kline_dataframe(df: pd.DataFrame) -> pd.DataFrame:
    """Prepare 15-minute aggregated klines with numeric columns only."""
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

    for col in NEW_KLINE_NUMERIC_COLUMNS:
        d[col] = _ensure_numeric(d[col]).astype(np.float64)
        d[f"{col}_raw"] = d[col]

    return d


def normalize_new_kline_features(candles: pd.DataFrame) -> pd.DataFrame:
    candles = candles.copy()
    numeric_cols = list(NEW_KLINE_NUMERIC_COLUMNS)
    for col in numeric_cols:
        values = candles[col].astype(np.float64).values
        if np.all(np.isnan(values)):
            candles[col] = 0.0
            continue

        series = values.copy()
        if col in {"volume", "quote_asset_volume", "taker_buy_base_asset_volume", "taker_buy_quote_asset_volume", "number_of_trades"}:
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


def extract_sequences_from_new_kline(
    candles: pd.DataFrame,
    hist_candles: int,
    horizon_candles: int,
    min_window_range_bps: float,
    hold_minutes: int,
    bps: int,
) -> Tuple[np.ndarray, np.ndarray, pd.DataFrame]:
    """
    Build rolling 60-candle (15m) windows with a 60-candle prediction horizon.
    Returns include per-step outcomes every 15 minutes plus aggregated best-return metadata.
    """
    base_feature_columns = [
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
    total_features = len(base_feature_columns) + 1  # +1 for entry indicator channel

    if len(candles) < hist_candles:
        return (
            np.zeros((0, hist_candles, total_features), dtype=np.float64),
            np.zeros((0, hist_candles), dtype=np.float64),
            pd.DataFrame(columns=["mint", "timestamp", "hazard_event_index_30m"]),
        )

    # Ensure deterministic 15-minute step size even if there are copy anomalies
    if len(candles) >= 2:
        delta_minutes = (candles["timestamp"].iloc[1] - candles["timestamp"].iloc[0]).total_seconds() / 60.0
        step_minutes = max(1.0, delta_minutes)
    else:
        step_minutes = 15.0

    hist_candles = max(hist_candles, NEW_HISTORY_CANDLES)
    horizon_steps = max(horizon_candles, NEW_FUTURE_CANDLES)
    min_total_candles = hist_candles + horizon_steps

    if len(candles) < min_total_candles:
        return (
            np.zeros((0, hist_candles, total_features), dtype=np.float64),
            np.zeros((0, hist_candles), dtype=np.float64),
            pd.DataFrame(columns=["mint", "timestamp", "hazard_event_index_30m"]),
        )

    feature_columns = list(base_feature_columns)
    price_series = candles.get("close_raw", candles["close"]).astype(np.float64).values

    total_sequences = len(candles) - min_total_candles + 1
    if total_sequences <= 0:
        return (
            np.zeros((0, hist_candles, total_features), dtype=np.float64),
            np.zeros((0, hist_candles), dtype=np.float64),
            pd.DataFrame(columns=["mint", "timestamp", "hazard_event_index_30m"]),
        )

    horizon_minutes_list = [int(step_minutes * k) for k in range(1, horizon_steps + 1)]
    profit_threshold = ACTIVE_CONFIG.PROFITABLE_THRESHOLD

    X_list: List[np.ndarray] = []
    A_list: List[np.ndarray] = []
    meta_records: List[Dict[str, float]] = []

    for seq_start in range(total_sequences):
        seq_end = seq_start + hist_candles
        future_end = seq_end + horizon_steps

        seq_slice = candles.iloc[seq_start:seq_end]
        future_slice = candles.iloc[seq_end:future_end]

        window_prices = price_series[seq_start:seq_end]
        mean_price = np.mean(window_prices) if np.any(window_prices) else 1.0
        price_range = np.max(window_prices) - np.min(window_prices)
        range_bps = (price_range / mean_price) * 10000 if mean_price > 0 else 0.0
        if range_bps < min_window_range_bps:
            continue

        # Build feature tensor and heuristic attention (emphasize last 5 candles)
        seq_features = seq_slice[feature_columns].to_numpy(dtype=np.float64)
        entry_indicator = np.zeros((hist_candles, 1), dtype=np.float64)
        entry_indicator[-1, 0] = 1.0
        seq_features = np.concatenate([seq_features, entry_indicator], axis=1)
        F_plus = seq_features.shape[1]
        seq_attention = np.full(hist_candles, ATTN_BASE_WEIGHT, dtype=np.float64)
        seq_attention[-RECENT_ATTENTION_CANDLES:] = ATTN_RECENT_WEIGHT

        current_price = window_prices[-1] if len(window_prices) else 0.0
        if not np.isfinite(current_price) or current_price <= 0:
            continue

        # Characterise where the entry sits relative to recent history
        rolling_min = np.min(window_prices)
        rolling_max = np.max(window_prices)
        range_span = max(rolling_max - rolling_min, 1e-9)
        dip_relative = (current_price - rolling_min) / range_span
        rolling_mean = np.mean(window_prices)
        rolling_std = np.std(window_prices)
        dip_z = (current_price - rolling_mean) / max(rolling_std, 1e-6)
        trough_index = int(np.argmin(window_prices))
        trough_minutes_behind = hist_candles - 1 - trough_index

        returns: Dict[str, float] = {}
        future_prices = future_slice.get("close_raw", future_slice["close"]).astype(np.float64).values

        future_returns: List[float] = []
        for step_idx, future_price in enumerate(future_prices, start=1):
            if not np.isfinite(future_price) or future_price <= 0:
                ret = 0.0
            else:
                denom = max(abs(current_price), ROI_FLOOR_ABS_PRICE)
                ret = (future_price - current_price) / denom * 100.0
            ret = float(np.clip(ret, ACTIVE_CONFIG.ROI_CLIP_MIN, ACTIVE_CONFIG.ROI_CLIP_MAX))
            minutes_ahead = horizon_minutes_list[step_idx - 1]
            returns[f"return_{minutes_ahead}m"] = ret
            future_returns.append(ret)

        if future_returns:
            future_returns_np = np.array(future_returns, dtype=np.float64)
        else:
            future_returns_np = np.zeros(0, dtype=np.float64)

        short_slice = future_returns_np[:REB_SHORT_HORIZON_STEPS] if future_returns_np.size else np.zeros(0)
        med_slice = future_returns_np[:REB_MED_HORIZON_STEPS] if future_returns_np.size else np.zeros(0)

        short_max = float(short_slice.max()) if short_slice.size else 0.0
        short_arg = int(short_slice.argmax()) + 1 if short_slice.size else 0
        med_max = float(med_slice.max()) if med_slice.size else 0.0
        med_arg = int(med_slice.argmax()) + 1 if med_slice.size else 0
        full_max = float(future_returns_np.max()) if future_returns_np.size else 0.0
        full_arg = int(future_returns_np.argmax()) + 1 if future_returns_np.size else 0

        # Apply dip + rebound screening
        dip_condition_met = (
            (dip_relative <= ENTRY_DIP_MAX_REL_POSITION) or
            (dip_z <= ENTRY_DIP_MAX_Z)
        )
        peak_condition_met = dip_relative >= ENTRY_PEAK_MIN_REL_POSITION
        rebound_condition_met = short_max >= REB_OUT_MIN_RETURN_PCT

        should_enter_label = dip_condition_met and rebound_condition_met
        hazard_index = short_arg if should_enter_label else 0

        if should_enter_label:
            negative_reason = "dip_rebound"
        elif not dip_condition_met and peak_condition_met:
            negative_reason = "peak"
        elif not dip_condition_met:
            negative_reason = "no_dip"
        elif not rebound_condition_met:
            negative_reason = "no_rebound"
        else:
            negative_reason = "other"

        X_list.append(seq_features)
        A_list.append(seq_attention)
        meta = {
            "mint": seq_slice["mint"].iloc[-1],
            "timestamp": seq_slice["timestamp"].iloc[-1],
            "entry_price": float(current_price),
            "hazard_event_index_30m": int(hazard_index),  # legacy name retained for compatibility
            "hazard_event_index_window": int(hazard_index),
            "best_future_return_pct": float(short_max),
            "best_future_minutes": int(horizon_minutes_list[short_arg - 1]) if short_arg > 0 else 0,
            "max_future_return_pct": float(full_max),
            "max_future_minutes": int(horizon_minutes_list[full_arg - 1]) if full_arg > 0 else 0,
            "max_return_360m": float(med_max),
            "max_return_360m_minutes": int(horizon_minutes_list[med_arg - 1]) if med_arg > 0 else 0,
            "window_future_candles": int(len(future_slice)),
            "dip_relative_position": float(dip_relative),
            "dip_zscore": float(dip_z),
            "trough_minutes_behind": int(trough_minutes_behind),
            "dip_condition_met": bool(dip_condition_met),
            "rebound_condition_met": bool(rebound_condition_met),
            "peak_condition_met": bool(peak_condition_met),
            "should_enter_label": bool(should_enter_label),
            "negative_reason": negative_reason,
        }
        meta.update(returns)
        meta_records.append(meta)

    if not X_list:
        return (
            np.zeros((0, hist_candles, total_features), dtype=np.float64),
            np.zeros((0, hist_candles), dtype=np.float64),
            pd.DataFrame(columns=["mint", "timestamp", "hazard_event_index_30m"]),
        )

    X = np.stack(X_list)
    A = np.stack(A_list)
    M = pd.DataFrame(meta_records)
    return X, A, M


# ---------------- CLI ----------------
def parse_args():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", type=str, required=True, help="token_metrics parquet or csv")
    ap.add_argument("--out", type=str, default=".", help="output directory")
    ap.add_argument("--hist", type=int, default=NEW_HISTORY_CANDLES,
                    help="history length in candles (15m each for new dataset)")
    ap.add_argument("--horizon", type=int, default=NEW_FUTURE_CANDLES,
                    help="prediction horizon in candles (15m each for new dataset)")
    
    # Liquidity screen
    ap.add_argument("--liquidity-min", type=float, default=200.0)
    ap.add_argument("--liquidity-max", type=float, default=6000.0)
    
    # Quality filters
    ap.add_argument("--min-active-ratio", type=float, default=0.7,
                    help="Fraction of minutes that must have data")
    ap.add_argument("--min-window-range-bps", type=float, default=5.0,
                    help="Minimum price range within window (basis points)")
    
    # Event-time label parameters
    ap.add_argument("--hold", type=int, default=2, help="consecutive minutes over barrier for an event")
    ap.add_argument("--bps", type=int, default=50, help="profit barrier in basis points")
    
    # Exclude mints by regex
    ap.add_argument("--exclude-mint-re", type=str, default="",
                    help="regex for mints to drop; default '' disables filtering")

    # Data augmentation parameters
    ap.add_argument("--augment", action="store_true", help="Enable 50/50 balanced data augmentation")
    ap.add_argument("--no-augment", action="store_true", help="Disable data augmentation")

    ap.add_argument("--reuse-candles", action="store_true")
    ap.add_argument("--rebuild-candles", action="store_true")
    return ap.parse_args()


def log(msg: str):
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


# -------------- Robust z --------------
def robust_z(x: np.ndarray) -> np.ndarray:
    x = x.astype(np.float64)
    med = np.nanmedian(x)
    mad = np.nanmedian(np.abs(x - med))
    scale = 1.4826 * (mad if mad > 0 else (np.nanstd(x) + 1e-12))
    return (x - med) / (scale + 1e-12)


# -------------- Event-time labels --------------
def event_time_labels(close: np.ndarray, hist: int, horizon: int, hold: int, bps: int) -> np.ndarray:
    """
    Event-time labels: hazard index for when price crosses barrier.
    
    Args:
        close: price series
        hist: history window size
        horizon: future horizon to consider  
        hold: consecutive periods to hold over barrier
        bps: profit barrier in basis points
        
    Returns:
        Event time index array (0 = no event, 1+ = event at time index)
    """
    T, H = len(close), int(horizon)
    if T < hist + H: return np.zeros((0,), dtype=np.int16)
    Nw = T - hist - H + 1
    u = np.arange(hist - 1, hist - 1 + Nw)
    p0 = close[u]
    barrier = p0 * (1.0 + bps / 10_000.0)

    FutAll = sliding_window_view(close[1:], H, axis=0)   # [T-H, H]
    Fut = FutAll[u]                                      # [Nw, H]
    above = (Fut >= barrier[:, None]).astype(np.int8)

    if hold <= 1:
        idx = np.argmax(above, axis=1)
        any_true = above.any(axis=1)
        y = (idx + 1).astype(np.int16)
        y[~any_true] = 0
        return y

    kernel = np.ones(hold, dtype=np.int8)
    conv = np.apply_along_axis(lambda r: np.convolve(r, kernel, mode="valid"), 1, above)  # [Nw, H-hold+1]
    start_idx = np.argmax(conv == hold, axis=1)
    any_true = (conv == hold).any(axis=1)
    y = np.zeros(Nw, dtype=np.int16)
    y[any_true] = (start_idx[any_true] + 1).astype(np.int16)
    return y


# -------------- Columns --------------
def list_numeric_feature_columns(df: pd.DataFrame) -> List[str]:
    drop = {"mint", "timestamp"}
    return [c for c in df.columns if c not in drop and pd.api.types.is_numeric_dtype(df[c])]


# -------------- Time utilities --------------
def detect_ts_unit(ts: pd.Series) -> str:
    s = pd.Series(ts.dropna()).astype("int64")
    if s.empty:
        return "s"
    m = float(s.median())
    if m > 1e17: return "ns"
    if m > 1e14: return "us"
    if m > 1e11: return "ms"
    return "s"


def to_epoch_seconds(ts: pd.Series) -> pd.Series:
    unit = detect_ts_unit(ts)
    scale = {"ns": 1e9, "us": 1e6, "ms": 1e3, "s": 1.0}[unit]
    return (ts.astype(np.float64) / scale).astype(np.int64)


# -------------- 1-Second Interpolation --------------
def interpolate_to_1s_grid(df: pd.DataFrame) -> pd.DataFrame:
    """
    Interpolate raw ~3s tick data to exact 1-second intervals using ALL available numeric features.
    
    Args:
        df: DataFrame with timestamp_sec and all available numeric features
        
    Returns:
        DataFrame with 1-second resolution data for all features
    """
    if len(df) < 2:
        # Return empty dataframe with timestamp_sec column
        return pd.DataFrame(columns=['timestamp_sec'])
    
    # Sort by time
    df_sorted = df.sort_values('timestamp_sec').reset_index(drop=True)
    
    # Create 1-second grid
    start_time = df_sorted['timestamp_sec'].iloc[0]
    end_time = df_sorted['timestamp_sec'].iloc[-1]
    time_grid = np.arange(start_time, end_time + 1, 1, dtype=np.int64)
    n_seconds = len(time_grid)
    
    # Get all numeric feature columns to interpolate
    numeric_cols = list_numeric_feature_columns(df_sorted)
    # Remove timestamp_sec as it's handled separately
    numeric_cols = [c for c in numeric_cols if c != 'timestamp_sec']
    
    # Initialize result dictionary
    result_data = {'timestamp_sec': time_grid}
    
    # Get timestamp array for interpolation
    timestamps = df_sorted['timestamp_sec'].values
    
    # Interpolate all numeric features
    for col in numeric_cols:
        if col not in df_sorted.columns:
            # Default value for missing columns
            if 'price' in col.lower() or 'mid' in col.lower():
                result_data[col] = np.full(n_seconds, 1.0, dtype=np.float64)
            elif 'liquidity' in col.lower() or 'tvl' in col.lower():
                result_data[col] = np.full(n_seconds, 1000.0, dtype=np.float64)
            else:
                result_data[col] = np.zeros(n_seconds, dtype=np.float64)
            continue
            
        values = df_sorted[col].values
        
        # Handle different interpolation strategies based on feature type
        if len(np.unique(timestamps)) > 1:
            try:
                # For price-like features, use linear interpolation
                if any(keyword in col.lower() for keyword in ['price', 'mid', 'vwap', 'liquidity', 'tvl', 'slip']):
                    f_interp = interp1d(timestamps, values, kind='linear', bounds_error=False, fill_value='extrapolate')
                    result_data[col] = f_interp(time_grid).astype(np.float64)
                
                # For volume-like features, distribute across intervals
                elif any(keyword in col.lower() for keyword in ['vol', 'swap', 'count', 'trade']):
                    interpolated = np.zeros(n_seconds, dtype=np.float64)
                    for i in range(len(timestamps) - 1):
                        start_idx = np.searchsorted(time_grid, timestamps[i], side='left')
                        end_idx = np.searchsorted(time_grid, timestamps[i+1], side='right')
                        
                        if end_idx > start_idx and values[i] > 0:
                            # Distribute volume evenly across the time interval
                            interval_rate = values[i] / (end_idx - start_idx)
                            interpolated[start_idx:end_idx] = interval_rate
                    result_data[col] = interpolated
                
                # For other features, use nearest neighbor or forward fill
                else:
                    # Forward fill approach
                    interpolated = np.zeros(n_seconds, dtype=np.float64)
                    for i, timestamp_sec in enumerate(time_grid):
                        # Find the most recent value
                        mask = timestamps <= timestamp_sec
                        if mask.any():
                            last_idx = np.where(mask)[0][-1]
                            interpolated[i] = values[last_idx]
                        elif len(values) > 0:
                            interpolated[i] = values[0]  # Use first value if none before
                    result_data[col] = interpolated
                    
            except Exception as e:
                # Fallback to constant value on interpolation failure
                if len(values) > 0:
                    result_data[col] = np.full(n_seconds, values[0], dtype=np.float64)
                else:
                    result_data[col] = np.zeros(n_seconds, dtype=np.float64)
        else:
            # Only one timestamp, use constant values
            if len(values) > 0:
                result_data[col] = np.full(n_seconds, values[0], dtype=np.float64)
            else:
                result_data[col] = np.zeros(n_seconds, dtype=np.float64)
    
    # Create output DataFrame
    result = pd.DataFrame(result_data)
    
    return result


# -------------- Build 1-Second Candles --------------  
def build_1s_candles(df: pd.DataFrame, liq_min: float, liq_max: float, exclude_re: str) -> pd.DataFrame:
    """
    Build 1-second resolution candles instead of 1-minute aggregated candles.
    
    Returns DataFrame with columns:
    - mint, timestamp_sec, price, volume_rate, trade_intensity, buy_pressure, liquidity
    """
    d = df.copy()
    
    # Mint column
    if "mint" not in d.columns:
        for alt in ["token", "symbol", "pair", "mint_address"]:
            if alt in d.columns:
                d = d.rename(columns={alt: "mint"})
                break
    if "mint" not in d.columns:
        raise RuntimeError("missing 'mint' column")

    # Timestamp handling
    if "timestamp" not in d.columns:
        if "time" in d.columns:
            d["timestamp"] = d["time"]
        elif "ts" in d.columns:
            d["timestamp"] = d["ts"]
        else:
            raise RuntimeError("missing 'timestamp', 'time', or 'ts' column")

    # Time window filter (same 6-hour window)
    log("Step 1: Applying time window filter...")
    log(f"Input dataset: {len(d)} rows")
    start_time = pd.Timestamp('2025-09-08 12:00:00')
    end_time = pd.Timestamp('2025-09-08 18:00:00')
    log(f"Filtering to time window: {start_time} to {end_time}")
    time_mask = (d['timestamp'] >= start_time) & (d['timestamp'] <= end_time)
    d = d[time_mask].copy()
    log(f"After time filter: {len(d)} rows ({len(d)/7878610*100:.1f}% of original)")
    
    # Liquidity filter
    log("Step 2: Applying liquidity filter...")
    if "liquidity" not in d.columns:
        if "tvl_sol" in d.columns:
            d["liquidity"] = d["tvl_sol"]
        elif "active_liq_sol_1pct" in d.columns:
            d["liquidity"] = d["active_liq_sol_1pct"]
        else:
            d["liquidity"] = 1000.0  # Default reasonable liquidity
            
    if d["liquidity"].notna().any():
        d = d[(d["liquidity"] >= liq_min) & (d["liquidity"] <= liq_max)]
    log(f"After liquidity filter: {len(d)} rows")

    # Process timestamp to seconds
    log("Step 3: Processing timestamps...")
    if pd.api.types.is_datetime64_any_dtype(d["timestamp"]):
        d["timestamp_sec"] = d["timestamp"].astype('datetime64[s]').astype(np.int64)
    elif d["timestamp"].dtype.kind in "iu":
        unit = detect_ts_unit(d["timestamp"])
        if unit in ("ms", "us", "ns"):
            d["timestamp_sec"] = to_epoch_seconds(d["timestamp"])
        else:
            d["timestamp_sec"] = d["timestamp"].astype(np.int64)
    else:
        d["timestamp_sec"] = pd.to_numeric(d["timestamp"], errors="coerce").fillna(0).astype(np.int64)

    # Price column
    if "price" not in d.columns:
        for alt in ["mid_price_sol", "close", "last_price", "mid"]:
            if alt in d.columns:
                d = d.rename(columns={alt: "price"})
                break
    if "price" not in d.columns:
        raise RuntimeError("missing 'price' column")

    # Handle mint addresses
    if d["mint"].dtype == object and len(d) > 0 and isinstance(d["mint"].iloc[0], bytes):
        log(f"Decoding {len(d)} mint addresses from bytes...")
        unique_mints = d["mint"].unique()
        mint_map = {old: old.decode('utf-8').rstrip('\x00') for old in unique_mints}
        d["mint"] = d["mint"].map(mint_map)
        log(f"Found {d['mint'].nunique()} unique mints")
    else:
        d["mint"] = d["mint"].astype(str)

    # Name-based exclude
    if exclude_re:
        d = d[~d["mint"].str.contains(exclude_re, regex=True, na=False)]
    
    # Add missing columns with defaults
    for col in ["volume", "buyers_total", "sellers_total"]:
        if col not in d.columns:
            if col == "volume" and "vol_sol_1s" in d.columns:
                d["volume"] = d["vol_sol_1s"]
            elif col == "buyers_total" and "vol_buy_sol_1s" in d.columns:
                d["buyers_total"] = d["vol_buy_sol_1s"]
            elif col == "sellers_total" and "vol_sell_sol_1s" in d.columns:
                d["sellers_total"] = d["vol_sell_sol_1s"]
            else:
                d[col] = 0.0

    # Filter for complete mints
    log("Step 4: Checking data completeness per mint...")
    complete_mints = []
    
    for mint in d['mint'].unique():
        mint_data = d[d['mint'] == mint].copy()
        
        # Check time span and data density
        time_span = mint_data['timestamp_sec'].max() - mint_data['timestamp_sec'].min()
        data_points = len(mint_data)
        
        # Require at least 30 minutes of data and reasonable density
        min_duration = 30 * 60  # 30 minutes in seconds
        min_density = 0.1  # At least 1 data point per 10 seconds on average
        
        if (time_span >= min_duration and 
            data_points >= time_span * min_density and 
            data_points >= 100):  # Minimum absolute number of points
            
            complete_mints.append(mint)
            if len(complete_mints) <= 10:
                log(f"  {mint[:20]}... {data_points} points over {time_span/60:.1f} minutes")
    
    log(f"Found {len(complete_mints)} mints with sufficient data")
    d = d[d["mint"].isin(complete_mints)]
    log(f"Final filtered dataset: {len(d)} rows from {d['mint'].nunique()} mints")

    # Interpolate each mint to 1-second resolution
    log("Step 5: Interpolating to 1-second resolution...")
    all_1s_data = []
    
    for mint in d['mint'].unique():
        mint_data = d[d['mint'] == mint].copy()
        
        # Interpolate to 1-second grid
        mint_1s = interpolate_to_1s_grid(mint_data)
        mint_1s['mint'] = mint
        
        all_1s_data.append(mint_1s)
        
        if len(all_1s_data) <= 5:  # Log first few
            log(f"  {mint[:20]}... {len(mint_data)} ticks → {len(mint_1s)} seconds")
    
    # Combine all mints
    candles_1s = pd.concat(all_1s_data, ignore_index=True)
    log(f"Created {len(candles_1s)} 1-second candles from {candles_1s['mint'].nunique()} mints")
    
    # Apply comprehensive feature normalization BEFORE sequence extraction
    log("Step 6: Applying comprehensive feature normalization...")
    
    # Get all numeric feature columns (exclude mint and timestamp_sec)
    numeric_cols = list_numeric_feature_columns(candles_1s)
    if 'timestamp_sec' in numeric_cols:
        numeric_cols.remove('timestamp_sec')
        
    # Features that need log transform (strictly positive, highly skewed)
    log_transform_features = [
        col for col in numeric_cols 
        if any(keyword in col.lower() for keyword in ['vol', 'swap', 'count', 'trade', 'buyers', 'sellers', 'liquidity', 'tvl'])
    ]
    
    # Features that need regular robust scaling (ratios, percentages, returns)
    regular_scaling_features = [
        col for col in numeric_cols 
        if col not in log_transform_features
    ]
    
    log(f"Normalizing {len(numeric_cols)} numeric features: {len(log_transform_features)} with log transform, {len(regular_scaling_features)} with regular scaling")
    
    # Apply log transform + robust scaling to volume/count features
    for col in log_transform_features:
        if col in candles_1s.columns:
            values = candles_1s[col].values
            log(f"  Normalizing {col} (log+robust): [{values.min():.2e}, {values.max():.2e}]")
            
            # Log transform for positive skewed features
            log_values = np.log1p(np.maximum(values, 0))
            
            if (log_values > 0).any():
                # More aggressive clipping to handle extreme outliers
                p0_5, p99_5 = np.percentile(log_values[log_values > 0], [0.5, 99.5])
                clipped = np.clip(log_values, p0_5, p99_5)
                median = np.median(clipped[clipped > 0]) if (clipped > 0).any() else 0
                mad = np.median(np.abs(clipped - median))
                scale = max(1.4826 * mad, 1e-3)
                normalized = (clipped - median) / scale
                # Final safety clipping to prevent extreme values
                normalized = np.clip(normalized, -10.0, 10.0)
                candles_1s[col] = normalized
                log(f"    After log+robust: [{normalized.min():.4f}, {normalized.max():.4f}]")
            else:
                # All zeros case
                candles_1s[col] = log_values
                log(f"    All zeros case")
    
    # Apply regular robust scaling to ratio/percentage features
    for col in regular_scaling_features:
        if col in candles_1s.columns:
            values = candles_1s[col].values
            log(f"  Normalizing {col} (robust): [{values.min():.4f}, {values.max():.4f}]")
            
            if len(values) > 0:
                # More aggressive clipping for ratio and percentage features
                p0_5, p99_5 = np.percentile(values, [0.5, 99.5])
                clipped = np.clip(values, p0_5, p99_5)
                median = np.median(clipped)
                mad = np.median(np.abs(clipped - median))
                scale = max(1.4826 * mad, 1e-3)
                normalized = (clipped - median) / scale
                # Final safety clipping to prevent extreme values
                normalized = np.clip(normalized, -10.0, 10.0)
                candles_1s[col] = normalized
                log(f"    After robust: [{normalized.min():.4f}, {normalized.max():.4f}]")
    
    # Verify no extremely large values remain after normalization
    numeric_cols_final = list_numeric_feature_columns(candles_1s)
    if 'timestamp_sec' in numeric_cols_final:
        numeric_cols_final.remove('timestamp_sec')
        
    max_values = candles_1s[numeric_cols_final].max()
    abs_max_values = candles_1s[numeric_cols_final].abs().max()
    if (abs_max_values > 10.0).any():
        large_cols = abs_max_values[abs_max_values > 10.0].index.tolist()
        log(f"WARNING: Features with absolute values > 10 after normalization: {large_cols}")
        log(f"WARNING: Max absolute values: {abs_max_values[abs_max_values > 10.0].to_dict()}")
    else:
        log(f"SUCCESS: All features properly normalized, max absolute value: {abs_max_values.max():.2f}")
    
    log(f"Feature normalization complete. Dataset shape: {candles_1s.shape}")
    
    # Reorder columns (mint and timestamp_sec first, then all features)
    feature_cols = [c for c in candles_1s.columns if c not in ['mint', 'timestamp_sec']]
    candles_1s = candles_1s[['mint', 'timestamp_sec'] + feature_cols]
    
    return candles_1s


# -------------- Extract 1-Second Sequences --------------
def extract_1s_sequences(candles_1s: pd.DataFrame, hist_minutes: int, horizon_minutes: int,
                        min_active_ratio: float, min_window_range_bps: float, hold: int, bps: int) -> Tuple[np.ndarray, np.ndarray, pd.DataFrame]:
    """
    Extract sequences with shape [N, minutes, 60, features_per_second] using ALL available numeric features.
    
    Args:
        candles_1s: DataFrame with 1-second resolution data and normalized features
        hist_minutes: Number of minutes of history per sequence
        horizon_minutes: Number of minutes for future returns
        min_active_ratio: Minimum fraction of minutes with data
        min_window_range_bps: Minimum price range in basis points
        hold: consecutive minutes over barrier for an event
        bps: profit barrier in basis points
        
    Returns:
        X: Features [N, minutes, 60, features_per_second] with ALL normalized features
        A: Attention weights [N, minutes, 60] (simplified - uniform within minutes)
        M: Metadata DataFrame with hazard_event_index_30m column
    """
    # Use all available numeric feature columns (exclude mint and timestamp_sec)
    feature_columns = list_numeric_feature_columns(candles_1s)
    if 'timestamp_sec' in feature_columns:
        feature_columns.remove('timestamp_sec')
    
    F = len(feature_columns)
    log(f"Using {F} features for sequence extraction: {feature_columns[:10]}{'...' if F > 10 else ''}")  # Show first 10
    X_list, A_list, M_list = [], [], []
    
    log(f"Extracting 1-second sequences from {candles_1s['mint'].nunique()} mints...")
    
    for mint, mint_data in candles_1s.groupby('mint'):
        mint_data = mint_data.sort_values('timestamp_sec').reset_index(drop=True)
        
        # Check if this mint has valid price data
        if 'price' in mint_data.columns:
            valid_price_data = mint_data[mint_data['price'] > 0]
            if len(valid_price_data) < 60:  # Need at least 1 minute of valid price data
                log(f"  {mint}: Skipping - only {len(valid_price_data)} seconds of valid price data")
                continue
            # Use only rows with valid prices
            mint_data = valid_price_data
        
        # Group by minute boundaries
        mint_data['minute_bin'] = (mint_data['timestamp_sec'] // 60) * 60
        minutes = mint_data.groupby('minute_bin')
        
        # Get sorted minute bins
        minute_bins = sorted(mint_data['minute_bin'].unique())
        
        if len(minute_bins) < hist_minutes + horizon_minutes:
            continue
            
        log(f"  {mint}: Processing {len(minute_bins)} minutes")
        
        # Create minute-level arrays for each feature
        minute_arrays = {}
        minute_timestamps = []
        minute_liquidity = []
        minute_complete = []
        
        for minute_bin in minute_bins:
            minute_group = mint_data[mint_data['minute_bin'] == minute_bin].copy()
            
            # Create 60-second array for this minute
            minute_start = minute_bin
            seconds_in_minute = np.arange(minute_start, minute_start + 60, 1)
            
            # Initialize arrays for this minute
            minute_features = np.zeros((60, F), dtype=np.float64)
            
            # Fill in available data
            for i, timestamp_sec in enumerate(seconds_in_minute):
                matching = minute_group[minute_group['timestamp_sec'] == timestamp_sec]
                
                if len(matching) > 0:
                    # Use actual data
                    for j, col in enumerate(feature_columns):
                        if col in matching.columns:
                            minute_features[i, j] = matching[col].iloc[0]
                        else:
                            minute_features[i, j] = 0.0  # Default for missing columns
                else:
                    # Forward fill from previous second in this minute
                    if i > 0:
                        minute_features[i, :] = minute_features[i-1, :]
                    else:
                        # Use first available value in this minute
                        if len(minute_group) > 0:
                            for j, col in enumerate(feature_columns):
                                if col in minute_group.columns:
                                    minute_features[i, j] = minute_group[col].iloc[0]
                                else:
                                    minute_features[i, j] = 0.0  # Default for missing columns
            
            # Store minute data
            minute_arrays[minute_bin] = minute_features
            minute_timestamps.append(minute_bin)
            minute_liquidity.append(minute_group['liquidity'].mean() if len(minute_group) > 0 else 1000.0)
            
            # Check if minute has sufficient data (at least 10% of seconds with real data)
            real_data_ratio = len(minute_group) / 60.0
            minute_complete.append(real_data_ratio >= 0.1)
        
        # Calculate hazard event index for this token
        # Find price column and create minute-level price series
        price_col_idx = None
        for idx, col in enumerate(feature_columns):
            if any(keyword in col.lower() for keyword in ['price', 'mid']):
                price_col_idx = idx
                break
        
        if price_col_idx is not None:
            # Create minute-level price series (use last price of each minute)
            minute_prices = []
            for minute_bin in minute_bins:
                minute_features = minute_arrays[minute_bin]
                last_price = minute_features[-1, price_col_idx]  # Last second of minute
                minute_prices.append(last_price if last_price > 0 else 1.0)
            minute_prices = np.array(minute_prices, dtype=np.float64)
            
            # Calculate hazard event index
            hazard_labels = event_time_labels(minute_prices, hist_minutes, horizon_minutes, hold, bps)
        else:
            # No price column found, set all hazard labels to 0
            n_sequences = len(minute_bins) - hist_minutes - horizon_minutes + 1
            hazard_labels = np.zeros(max(0, n_sequences), dtype=np.int16)
        
        # Extract sequences
        n_sequences = len(minute_bins) - hist_minutes - horizon_minutes + 1
        
        for seq_start in range(n_sequences):
            seq_minutes = minute_bins[seq_start:seq_start + hist_minutes]
            
            # Check completeness
            complete_count = sum(minute_complete[seq_start:seq_start + hist_minutes])
            if complete_count < hist_minutes * min_active_ratio:
                continue
                
            # Build sequence features [hist_minutes, 60, F]
            seq_features = np.zeros((hist_minutes, 60, F), dtype=np.float64)
            seq_attention = np.ones((hist_minutes, 60), dtype=np.float64)  # Uniform attention for now
            
            for i, minute_bin in enumerate(seq_minutes):
                seq_features[i, :, :] = minute_arrays[minute_bin]
                
            # Price range check - find price column index
            price_col_idx = None
            for idx, col in enumerate(feature_columns):
                if any(keyword in col.lower() for keyword in ['price', 'mid']):
                    price_col_idx = idx
                    break
            
            if price_col_idx is not None:
                all_prices = seq_features[:, :, price_col_idx].flatten()
                price_range = np.max(all_prices) - np.min(all_prices)
                mean_price = np.mean(all_prices[all_prices > 0]) if (all_prices > 0).any() else 1.0
                if mean_price > 0:
                    range_bps = (price_range / mean_price) * 10000
                    if range_bps < min_window_range_bps:
                        continue
            
            # Calculate future returns using price column if available
            returns = {}
            if price_col_idx is not None:
                end_minute_idx = seq_start + hist_minutes - 1
                current_price = minute_arrays[minute_bins[end_minute_idx]][-1, price_col_idx]  # Last price of sequence
                
                for horizon in [1, 5, 10, 15, 25]:
                    future_idx = end_minute_idx + horizon
                    if future_idx < len(minute_bins):
                        future_price = minute_arrays[minute_bins[future_idx]][0, price_col_idx]  # First price of future minute
                        ret = (future_price - current_price) / current_price * 100.0 if current_price > 0 else 0.0
                        returns[f'return_{horizon}m'] = ret
                    else:
                        returns[f'return_{horizon}m'] = 0.0
            else:
                # No price column found, set returns to 0
                for horizon in [1, 5, 10, 15, 25]:
                    returns[f'return_{horizon}m'] = 0.0
            
            # Get hazard event index for this sequence
            hazard_index = hazard_labels[seq_start] if seq_start < len(hazard_labels) else 0
            
            # Store sequence
            X_list.append(seq_features)
            A_list.append(seq_attention)
            
            M_list.append(pd.DataFrame([{
                'mint': mint,
                'timestamp': minute_bins[end_minute_idx],
                'liquidity': minute_liquidity[end_minute_idx],
                'hazard_event_index_30m': hazard_index,
                **returns
            }]))
    
    if len(X_list) == 0:
        log("No sequences extracted")
        return (
            np.zeros((0, hist_minutes, 60, F), dtype=np.float64),
            np.zeros((0, hist_minutes, 60), dtype=np.float64),
            pd.DataFrame(columns=['mint', 'timestamp', 'liquidity', 'hazard_event_index_30m'] + [f'return_{h}m' for h in [1,5,10,15,25]])
        )
    
    X = np.array(X_list, dtype=np.float64)  # [N, minutes, 60, F]
    A = np.array(A_list, dtype=np.float64)  # [N, minutes, 60]  
    M = pd.concat(M_list, ignore_index=True)
    
    # PRESERVE 4D HIERARCHICAL STRUCTURE - DO NOT AGGREGATE
    # The transformer model is specifically designed for [N, minutes, 60_seconds, features] structure
    log(f"Preserving 4D hierarchical structure for proper micro-movement learning...")
    log(f"4D structure shape: X{X.shape}, A{A.shape}")
    
    # Keep the full 4D structure as the main output
    # No aggregation - the model needs to see all 60 seconds per minute
    
    log(f"Extracted {len(X)} sequences with shape {X.shape}")
    log(f"Features per second: {F} features (showing first 10): {feature_columns[:10]}{'...' if F > 10 else ''}")
    log(f"Sequences from {M['mint'].nunique()} mints")
    
    return X, A, M


# -------------- Data Augmentation (moved from train_model.py) --------------
def apply_data_augmentation(X: np.ndarray, A: np.ndarray, M: pd.DataFrame, 
                          config=ACTIVE_CONFIG, enable_augmentation: bool = True) -> Tuple[np.ndarray, np.ndarray, pd.DataFrame]:
    """
    Apply 50/50 balanced data augmentation after labels are calculated.
    
    Args:
        X: Features [N, minutes, 60, features]
        A: Attention weights [N, minutes, 60]
        M: Metadata DataFrame with return columns
        config: Augmentation configuration class
        enable_augmentation: Whether to apply augmentation
        
    Returns:
        Augmented X, A, M with balanced 50/50 positive/negative ratio
    """
    if not enable_augmentation or len(M) == 0:
        log("Data augmentation disabled or no data to augment")
        return X, A, M
        
    log("🔄 Applying balanced 50/50 data augmentation after label calculation...")
    M = M.copy()
    if "base_row_id" not in M.columns:
        M["base_row_id"] = np.arange(len(M), dtype=np.int64)
    M["is_augmented"] = 0
    
    # Calculate binary labels from best-window return if available, otherwise fall back to first horizon
    if 'best_future_return_pct' in M.columns:
        roi_col = 'best_future_return_pct'
    else:
        return_cols = sorted([c for c in M.columns if c.startswith('return_')])
        if not return_cols:
            log("WARNING: No return_* column found, skipping augmentation")
            return X, A, M
        roi_col = return_cols[0]
    roi_values = M[roi_col].values
    
    # Clean extreme values using config parameters
    actual_roi = np.clip(roi_values, config.ROI_CLIP_MIN, config.ROI_CLIP_MAX)
    
    # Create binary "should enter" targets using config threshold
    profitable_threshold = config.PROFITABLE_THRESHOLD
    should_enter = (actual_roi > profitable_threshold).astype(np.float64)
    
    # Store original counts
    original_positive_count = int(should_enter.sum())
    original_negative_count = len(should_enter) - original_positive_count
    original_total_count = len(should_enter)
    original_positive_rate = original_positive_count / original_total_count
    
    log(f"Original dataset: {original_positive_count} pos, {original_negative_count} neg ({original_positive_rate*100:.1f}% positive)")
    
    # Find positive and negative example indices
    positive_indices = np.where(should_enter > 0)[0]
    negative_indices = np.where(should_enter == 0)[0]
    
    # Calculate target dataset size and composition using config
    target_total_size = int(original_total_count * config.AUGMENTATION_FACTOR)
    target_positive_count = int(target_total_size * config.TARGET_POSITIVE_RATIO)
    target_negative_count = int(target_total_size * config.TARGET_NEGATIVE_RATIO)
    
    # Use index-only oversampling to prevent label conflicts
    positive_augmented_needed = max(0, target_positive_count - original_positive_count)
    negative_augmented_needed = max(0, target_negative_count - original_negative_count)
    
    log(f"Target dataset size: {target_total_size} total")
    log(f"Need {positive_augmented_needed} additional positive examples")
    log(f"Need {negative_augmented_needed} additional negative examples")
    
    # Index-only oversampling (prevents label conflicts)
    aug_indices = []
    
    if positive_augmented_needed > 0 and len(positive_indices) > 0:
        log(f"🟢 Oversampling {positive_augmented_needed} positive examples (index-only)...")
        aug_indices += list(np.random.choice(positive_indices, size=positive_augmented_needed, replace=True))
        
    if negative_augmented_needed > 0 and len(negative_indices) > 0:
        log(f"🔴 Oversampling {negative_augmented_needed} negative examples (index-only)...")
        aug_indices += list(np.random.choice(negative_indices, size=negative_augmented_needed, replace=True))
    
    # Apply oversampling with consistent noise modulation for true 50/50
    if aug_indices:
        aug_indices = np.asarray(aug_indices, dtype=int)
        log(f"📈 Adding {len(aug_indices)} oversampled examples with consistent noise for 50/50 balance...")
        
        # Add consistent noise to ALL augmented samples to prevent memorization
        X_aug = X[aug_indices].copy()
        A_aug = A[aug_indices].copy()
        
        # Apply consistent noise modulation to break exact duplicates
        noise_scale = config.FEATURE_NOISE_STD if getattr(config, "FEATURE_NOISE_STD", 0.0) > 0 else 0.001
        log(f"  Applying {noise_scale*100:.3f}% feature noise to all augmented samples")
        
        # Add same percentage noise to all features to maintain relationships
        for i in range(len(X_aug)):
            # Apply multiplicative noise (preserves zero values)
            noise_factor = 1.0 + np.random.normal(0, noise_scale, size=X_aug[i].shape)
            X_aug[i] = X_aug[i] * noise_factor
            
            # Apply smaller attention noise
            att_noise_factor = 1.0 + np.random.normal(0, config.ATTENTION_NOISE_STD, size=A_aug[i].shape)
            A_aug[i] = A_aug[i] * att_noise_factor
            A_aug[i] = np.clip(A_aug[i], 0.01, 10.0)  # Keep attention in valid range
        
        # Concatenate noisy augmented data (no label changes)
        X_final = np.concatenate([X, X_aug], axis=0)
        A_final = np.concatenate([A, A_aug], axis=0)
        augmented_meta = M.iloc[aug_indices].copy()
        augmented_meta["is_augmented"] = 1
        M_final = pd.concat([M, augmented_meta], ignore_index=True)
        
        total_augmented_count = len(aug_indices)
        log(f"  ✓ Added {total_augmented_count} noisy samples maintaining exact 50/50 ratio")
        
        # Verify final distribution
        final_roi = M_final[roi_col].values
        final_actual_roi = np.clip(final_roi, config.ROI_CLIP_MIN, config.ROI_CLIP_MAX)
        final_should_enter = (final_actual_roi > profitable_threshold).astype(np.float64)
        final_positive_count = int(final_should_enter.sum())
        final_negative_count = len(final_should_enter) - final_positive_count
        final_positive_rate = final_positive_count / len(final_should_enter)
        
        log(f"Final augmented dataset: {final_positive_count} pos, {final_negative_count} neg ({final_positive_rate*100:.1f}% positive)")
        log(f"Dataset size: {len(M)} → {len(M_final)} ({len(M_final)/len(M):.1f}x larger)")
        
        return X_final, A_final, M_final
    else:
        log("No augmentation needed - dataset already balanced")
        return X, A, M


# -------------- Main --------------
def main():
    args = parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    # Load data
    log("Loading token metrics...")
    src = Path(args.src)
    if src.suffix.lower() == ".parquet":
        ticks = pd.read_parquet(src)
    else:
        try:
            ticks = pd.read_parquet(src)
        except:
            ticks = pd.read_csv(src)

    dataset_kind = detect_dataset_format(ticks)

    if dataset_kind == "new_15m":
        log("Detected new 15-minute aggregated dataset (new format)")
        candles_15m = prepare_new_kline_dataframe(ticks)
        log(f"Raw 15m candles: {len(candles_15m):,} rows")
        if len(candles_15m) == 0:
            log("No rows available in new dataset")
        candles_15m = normalize_new_kline_features(candles_15m)

        candles_path = out / "new_candles_15m.parquet"
        candles_15m.to_parquet(candles_path, index=False)
        log("Saved new_candles_15m.parquet")

        X, A, M = extract_sequences_from_new_kline(
            candles=candles_15m,
            hist_candles=args.hist,
            horizon_candles=args.horizon,
            min_window_range_bps=args.min_window_range_bps,
            hold_minutes=args.hold,
            bps=args.bps,
        )

        if len(M) > 0:
            M = M.copy()
            M["base_row_id"] = np.arange(len(M), dtype=np.int64)
            base_rows = M.drop_duplicates(subset=["mint", "timestamp"], keep="first")
            base_indices = base_rows["base_row_id"].to_numpy(dtype=np.int64)
            X_base = X[base_indices]
            A_base = A[base_indices]
            M_base = base_rows.reset_index(drop=True)
            if "is_augmented" not in M_base.columns:
                M_base["is_augmented"] = 0
        else:
            X_base, A_base, M_base = X, A, M

        enable_augmentation = args.augment or (not args.no_augment and len(M_base) > 0)
        if enable_augmentation:
            log("Applying 50/50 balanced data augmentation (new format)...")
            X_aug, A_aug, M_aug = apply_data_augmentation(
                X_base, A_base, M_base, ACTIVE_CONFIG, enable_augmentation=True
            )
        else:
            log("Skipping data augmentation (disabled or no data)")
            X_aug, A_aug, M_aug = X_base, A_base, M_base

        np.save(out / "new_sequence_features_1s_base.npy", X_base)
        np.save(out / "new_attention_weights_1s_base.npy", A_base)
        M_base.to_parquet(out / "new_sequence_metadata_1s_base.parquet", index=False)

        np.save(out / "new_sequence_features_1s.npy", X_aug)
        np.save(out / "new_attention_weights_1s.npy", A_aug)
        M_aug.to_parquet(out / "new_sequence_metadata_1s.parquet", index=False)

        log(f"Saved new sequences (base): X{X_base.shape}")
        log(f"Saved new sequences (augmented): X{X_aug.shape}")
        if len(M_base) > 0:
            log(f"Sequences from {M_base['mint'].nunique()} instruments")
        log("DONE - New 15-minute sequences ready for training")
        return

    # Build 1-second candles
    candles_path = out / "candles_1s.parquet"
    rebuild = args.rebuild_candles or (not args.reuse_candles) or (not candles_path.exists())
    
    if rebuild:
        log("Building 1-second resolution candles...")
        candles_1s = build_1s_candles(
            ticks, 
            args.liquidity_min, 
            args.liquidity_max, 
            args.exclude_mint_re
        )
        log(f"1s candles: {len(candles_1s):,} rows from {candles_1s['mint'].nunique():,} mints")
        candles_1s.to_parquet(candles_path, index=False)
        log("Saved candles_1s.parquet")
    else:
        log("Reusing candles_1s.parquet")
        candles_1s = pd.read_parquet(candles_path)

    # Extract sequences
    log("Extracting 1-second sequences...")
    X, A, M = extract_1s_sequences(
        candles_1s=candles_1s,
        hist_minutes=args.hist,
        horizon_minutes=args.horizon,
        min_active_ratio=args.min_active_ratio,
        min_window_range_bps=args.min_window_range_bps,
        hold=args.hold,
        bps=args.bps
    )

    # Apply data augmentation after labels are calculated
    enable_augmentation = args.augment or (not args.no_augment and len(M) > 0)
    if enable_augmentation:
        log("Applying 50/50 balanced data augmentation...")
        X, A, M = apply_data_augmentation(X, A, M, ACTIVE_CONFIG, enable_augmentation=True)
    else:
        log("Skipping data augmentation (disabled or no data)")

    # Save outputs
    np.save(out / "sequence_features_1s.npy", X)  # [N, minutes, 60_seconds, features] - hierarchical 4D structure
    np.save(out / "attention_weights_1s.npy", A)  # [N, minutes, 60_seconds] - hierarchical 4D attention
    M.to_parquet(out / "sequence_metadata_1s.parquet", index=False)

    log(f"Saved 1s sequences: X{X.shape} (N, minutes, 60_seconds, features)")
    log(f"Hierarchical shape per sequence: {X.shape[1]} minutes × {X.shape[2]} seconds × {X.shape[3]} features")
    
    if len(M) > 0:
        log(f"Sequences from {M['mint'].nunique()} mints:")
        for mint, count in M['mint'].value_counts().head(10).items():
            log(f"  {mint}: {count} sequences")
    
    log("DONE - Hierarchical 1-second sequences ready for training")
    log("Shape: [N_sequences, N_minutes, 60_seconds, N_features] - PRESERVED 4D hierarchical structure")
    log(f"Features per second: {X.shape[3]} normalized features from token_metrics (all available numeric columns)")


if __name__ == "__main__":
    main()
