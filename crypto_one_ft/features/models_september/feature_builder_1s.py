#!/usr/bin/env python3
"""
1-SECOND GRANULARITY streaming feature builder for transformer training.

Key changes from 1-minute candle approach:
• Creates interpolated 1-second sequences instead of aggregating to 1-minute candles
• Each minute contains exactly 60 data points at 1-second intervals
• Maintains full float64 precision throughout for financial accuracy
• Uses linear interpolation and forward-fill for missing seconds
• Outputs sequences of shape [N, T*60, F] where T is minutes and F is features

Each 1-second data point contains:
    - price: Interpolated price at that second
    - volume_rate: Volume distributed across the second
    - trade_intensity: Trades per second rate
    - buy_sell_imbalance: Net buying vs selling pressure
    - liquidity: Forward-filled liquidity value

Outputs:
    sequences_1s.npy           [N, T*60, F]  1-second granularity sequences
    attention_weights_1s.npy   [N, T*60]     1-second attention weights
    sequence_metadata.parquet               Metadata for each sequence
"""

import argparse
import math
import time
from pathlib import Path
from typing import List, Tuple, Dict
from collections import defaultdict

import numpy as np
import pandas as pd
from scipy.interpolate import interp1d
from scipy import stats


# ---------------- CLI ----------------
def parse_args():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", type=str, required=True, help="token_metrics parquet or csv")
    ap.add_argument("--out", type=str, default=".", help="output directory")
    ap.add_argument("--hist", type=int, default=30, help="history length (minutes)")
    ap.add_argument("--horizon", type=int, default=30, help="future horizon (minutes)")
    ap.add_argument("--hold", type=int, default=2, help="consecutive minutes over barrier for an event")
    ap.add_argument("--bps", type=int, default=50, help="profit barrier in basis points")

    # Liquidity screen (tick-level; applied if liquidity present)
    ap.add_argument("--liquidity-min", type=float, default=0.0)
    ap.add_argument("--liquidity-max", type=float, default=1e12)

    # Activity / quality
    ap.add_argument("--active-policy", type=str, default="all",
                    choices=["all", "either", "real-only", "volume-only"],
                    help="'all'=(vol>0 or trade>0 or price-move); 'volume-only'=(vol>0); others are looser")
    ap.add_argument("--min-active-ratio", type=float, default=0.7,
                    help="Fraction of minutes in a sequence that must be active (e.g. 0.7 => ≥21/30)")
    ap.add_argument("--min-window-range-bps", type=float, default=5.0)
    ap.add_argument("--min-unique-prices", type=int, default=5)
    ap.add_argument("--ret-z", type=float, default=12.0)
    ap.add_argument("--vol-z", type=float, default=12.0)
    ap.add_argument("--bsr-z", type=float, default=12.0)

    # Exclude obvious scams/pumps by name (DISABLED by default now)
    ap.add_argument("--exclude-mint-re", type=str, default="",
                    help="regex for mints to drop; default '' disables name-based filtering")

    ap.add_argument("--reuse-sequences", action="store_true")
    ap.add_argument("--rebuild-sequences", action="store_true")
    return ap.parse_args()


def log(msg: str):
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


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


# -------------- Robust z --------------
def robust_z(x: np.ndarray) -> np.ndarray:
    x = x.astype(np.float64)
    med = np.nanmedian(x)
    mad = np.nanmedian(np.abs(x - med))
    scale = 1.4826 * (mad if mad > 0 else (np.nanstd(x) + 1e-12))
    return (x - med) / (scale + 1e-12)


# -------------- Interpolation utilities --------------
def interpolate_price_series(timestamps: np.ndarray, prices: np.ndarray, 
                           target_timestamps: np.ndarray) -> np.ndarray:
    """
    Interpolate prices to 1-second intervals using linear interpolation.
    For gaps > 5 seconds, use forward fill to avoid unrealistic interpolation.
    """
    if len(timestamps) == 0 or len(prices) == 0:
        return np.full(len(target_timestamps), np.nan, dtype=np.float64)
    
    # Remove any NaN prices
    valid_mask = ~np.isnan(prices)
    if not valid_mask.any():
        return np.full(len(target_timestamps), np.nan, dtype=np.float64)
    
    clean_times = timestamps[valid_mask]
    clean_prices = prices[valid_mask]
    
    # Sort by timestamp
    sort_idx = np.argsort(clean_times)
    clean_times = clean_times[sort_idx]
    clean_prices = clean_prices[sort_idx]
    
    # Remove duplicates (keep last price for each timestamp)
    unique_times, unique_idx = np.unique(clean_times, return_index=True)
    clean_times = unique_times
    clean_prices = clean_prices[unique_idx]
    
    if len(clean_times) < 2:
        # Only one data point - forward fill
        return np.full(len(target_timestamps), clean_prices[0] if len(clean_prices) > 0 else np.nan, 
                      dtype=np.float64)
    
    # Create interpolation function
    interp_func = interp1d(clean_times, clean_prices, kind='linear', 
                          bounds_error=False, fill_value='extrapolate')
    
    # Interpolate to target timestamps
    interpolated = interp_func(target_timestamps)
    
    # Handle large gaps (>5 seconds) with forward fill instead of interpolation
    for i in range(1, len(clean_times)):
        gap_start = clean_times[i-1]
        gap_end = clean_times[i]
        if gap_end - gap_start > 5:  # Gap larger than 5 seconds
            # Find target timestamps in this gap
            gap_mask = (target_timestamps > gap_start) & (target_timestamps < gap_end)
            if gap_mask.any():
                # Use forward fill (previous price) instead of interpolation
                interpolated[gap_mask] = clean_prices[i-1]
    
    return interpolated.astype(np.float64)


def distribute_volume_across_seconds(timestamps: np.ndarray, volumes: np.ndarray, 
                                   target_timestamps: np.ndarray) -> np.ndarray:
    """
    Distribute minute-level volume across 1-second intervals.
    Assumes volume is reported per minute and distributes evenly across seconds.
    """
    if len(timestamps) == 0 or len(volumes) == 0:
        return np.zeros(len(target_timestamps), dtype=np.float64)
    
    result = np.zeros(len(target_timestamps), dtype=np.float64)
    
    # Group target timestamps by minute
    target_minutes = target_timestamps // 60 * 60
    minute_bins = np.unique(target_minutes)
    
    for minute_bin in minute_bins:
        # Find volume data for this minute
        minute_mask = (timestamps >= minute_bin) & (timestamps < minute_bin + 60)
        if minute_mask.any():
            minute_volume = np.nansum(volumes[minute_mask])
            
            # Find target timestamps in this minute
            target_mask = target_minutes == minute_bin
            seconds_in_minute = target_mask.sum()
            
            if seconds_in_minute > 0:
                # Distribute volume evenly across seconds in this minute
                volume_per_second = minute_volume / 60.0  # Distribute across all 60 seconds
                result[target_mask] = volume_per_second
    
    return result


def calculate_trade_intensity(timestamps: np.ndarray, trade_counts: np.ndarray, 
                            target_timestamps: np.ndarray) -> np.ndarray:
    """
    Calculate trade intensity (trades per second) for 1-second intervals.
    """
    if len(timestamps) == 0 or len(trade_counts) == 0:
        return np.zeros(len(target_timestamps), dtype=np.float64)
    
    result = np.zeros(len(target_timestamps), dtype=np.float64)
    
    # Group target timestamps by minute
    target_minutes = target_timestamps // 60 * 60
    minute_bins = np.unique(target_minutes)
    
    for minute_bin in minute_bins:
        # Find trade count data for this minute
        minute_mask = (timestamps >= minute_bin) & (timestamps < minute_bin + 60)
        if minute_mask.any():
            minute_trades = np.nansum(trade_counts[minute_mask])
            
            # Find target timestamps in this minute
            target_mask = target_minutes == minute_bin
            
            if target_mask.any():
                # Distribute trades evenly across seconds in this minute
                trades_per_second = minute_trades / 60.0
                result[target_mask] = trades_per_second
    
    return result


def calculate_buy_sell_imbalance(timestamps: np.ndarray, buyers: np.ndarray, 
                               sellers: np.ndarray, target_timestamps: np.ndarray) -> np.ndarray:
    """
    Calculate buy-sell imbalance for 1-second intervals.
    Returns (buyers - sellers) / (buyers + sellers + epsilon) normalized to [-1, 1]
    """
    if len(timestamps) == 0:
        return np.zeros(len(target_timestamps), dtype=np.float64)
    
    result = np.zeros(len(target_timestamps), dtype=np.float64)
    
    # Group target timestamps by minute
    target_minutes = target_timestamps // 60 * 60
    minute_bins = np.unique(target_minutes)
    
    for minute_bin in minute_bins:
        # Find buyer/seller data for this minute
        minute_mask = (timestamps >= minute_bin) & (timestamps < minute_bin + 60)
        if minute_mask.any():
            minute_buyers = np.nanmean(buyers[minute_mask]) if len(buyers) > 0 else 0
            minute_sellers = np.nanmean(sellers[minute_mask]) if len(sellers) > 0 else 0
            
            # Calculate imbalance
            total = minute_buyers + minute_sellers + 1e-12
            imbalance = (minute_buyers - minute_sellers) / total
            
            # Find target timestamps in this minute
            target_mask = target_minutes == minute_bin
            result[target_mask] = imbalance
    
    return result


def forward_fill_liquidity(timestamps: np.ndarray, liquidity: np.ndarray, 
                          target_timestamps: np.ndarray) -> np.ndarray:
    """
    Forward fill liquidity values to 1-second intervals.
    """
    if len(timestamps) == 0 or len(liquidity) == 0:
        return np.full(len(target_timestamps), np.nan, dtype=np.float64)
    
    # Remove NaN values
    valid_mask = ~np.isnan(liquidity)
    if not valid_mask.any():
        return np.full(len(target_timestamps), np.nan, dtype=np.float64)
    
    clean_times = timestamps[valid_mask]
    clean_liq = liquidity[valid_mask]
    
    # Sort by timestamp
    sort_idx = np.argsort(clean_times)
    clean_times = clean_times[sort_idx]
    clean_liq = clean_liq[sort_idx]
    
    # Forward fill
    result = np.full(len(target_timestamps), np.nan, dtype=np.float64)
    
    for i, target_time in enumerate(target_timestamps):
        # Find the most recent liquidity value
        past_mask = clean_times <= target_time
        if past_mask.any():
            last_idx = np.where(past_mask)[0][-1]
            result[i] = clean_liq[last_idx]
    
    return result


# -------------- 1-second sequence builder --------------
def build_1s_sequences(df: pd.DataFrame, liq_min: float, liq_max: float, 
                      exclude_re: str) -> pd.DataFrame:
    """
    Build 1-second granularity sequences from raw tick data.
    Each minute will contain exactly 60 data points at 1-second intervals.
    """
    d = df.copy()
    
    # Process mint column
    if "mint" not in d.columns:
        for alt in ["token", "symbol", "pair", "mint_address"]:
            if alt in d.columns:
                d = d.rename(columns={alt: "mint"})
                break
    if "mint" not in d.columns:
        raise RuntimeError("missing 'mint' column")

    # Process timestamp
    if "timestamp" not in d.columns:
        if "time" in d.columns:
            d["timestamp"] = d["time"]
        elif "ts" in d.columns:
            d["timestamp"] = d["ts"]
        else:
            raise RuntimeError("missing 'timestamp', 'time', or 'ts' column")

    # Apply time window filter first (most selective)
    log("Step 1: Applying time window filter...")
    log(f"Input dataset: {len(d)} rows")
    start_time = pd.Timestamp('2025-09-08 12:00:00')
    end_time = pd.Timestamp('2025-09-08 18:00:00')
    log(f"Filtering to time window: {start_time} to {end_time}")
    time_mask = (d['timestamp'] >= start_time) & (d['timestamp'] <= end_time)
    d = d[time_mask].copy()
    log(f"After time filter: {len(d)} rows")
    
    # Liquidity filter
    log("Step 2: Applying liquidity filter...")
    if "liquidity" not in d.columns:
        if "tvl_sol" in d.columns:
            d["liquidity"] = d["tvl_sol"]
        elif "active_liq_sol_1pct" in d.columns:
            d["liquidity"] = d["active_liq_sol_1pct"]
        else:
            d["liquidity"] = np.nan
    if d["liquidity"].notna().any():
        d = d[(d["liquidity"] >= liq_min) & (d["liquidity"] <= liq_max)]
    log(f"After liquidity filter: {len(d)} rows")

    # Process columns
    log("Step 3: Processing columns...")
    
    # Normalize timestamps to seconds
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

    # Process price column
    if "price" not in d.columns:
        for alt in ["mid_price_sol", "close", "last_price", "mid"]:
            if alt in d.columns:
                d = d.rename(columns={alt: "price"})
                break
    if "price" not in d.columns:
        raise RuntimeError("missing 'price' or equivalent close column")

    # Handle mint decoding if needed
    if d["mint"].dtype == object and len(d) > 0 and isinstance(d["mint"].iloc[0], bytes):
        log(f"Decoding {len(d)} mint addresses from bytes...")
        unique_mints = d["mint"].unique()
        mint_map = {old: old.decode('utf-8').rstrip('\x00') for old in unique_mints}
        d["mint"] = d["mint"].map(mint_map)
    else:
        d["mint"] = d["mint"].astype(str)

    # Name-based exclusion
    if exclude_re:
        d = d[~d["mint"].str.contains(exclude_re, regex=True, na=False)]
    
    # Process volume and trade data columns
    log("Step 4: Processing volume and trade columns...")
    
    # Volume mapping
    if "volume" not in d.columns:
        if "vol_sol_1s" in d.columns:
            d["volume"] = d["vol_sol_1s"]
        elif "vol_sol" in d.columns:
            d["volume"] = d["vol_sol"]
        else:
            d["volume"] = np.nan
    
    # Buy/sell volume mapping
    if "buyers_total" not in d.columns and "vol_buy_sol_1s" in d.columns:
        d["buyers_total"] = d["vol_buy_sol_1s"]
    if "sellers_total" not in d.columns and "vol_sell_sol_1s" in d.columns:
        d["sellers_total"] = d["vol_sell_sol_1s"]
    
    # Trade count mapping
    if "swap_count" not in d.columns:
        if "swap_count_1s" in d.columns:
            d["swap_count"] = d["swap_count_1s"]
        elif "trades_count" in d.columns:
            d["swap_count"] = d["trades_count"]
        else:
            d["swap_count"] = np.nan
    
    # Ensure all expected columns exist
    for col in ["buyers_total", "sellers_total", "volume", "swap_count"]:
        if col not in d.columns:
            d[col] = np.nan

    # Check minute-by-minute completeness 
    log("Step 5: Checking completeness for sequence creation...")
    
    complete_mints = []
    d['minute'] = d['timestamp'].dt.floor('1min')
    
    for mint in d['mint'].unique():
        mint_data = d[d['mint'] == mint]
        
        # Find time range for this mint
        mint_start = mint_data['timestamp'].min()
        mint_end = mint_data['timestamp'].max()
        
        # Generate expected minutes
        expected_minutes = pd.date_range(
            start=mint_start.floor('1min'),
            end=mint_end.floor('1min'), 
            freq='1min'
        )
        
        # Check actual coverage
        actual_minutes = set(mint_data['minute'].unique())
        expected_minutes_set = set(expected_minutes)
        
        completeness = len(actual_minutes) / len(expected_minutes_set) if len(expected_minutes_set) > 0 else 0
        
        # Require 80% completeness and at least 60 minutes for meaningful sequences
        if completeness >= 0.80 and len(expected_minutes_set) >= 60:
            complete_mints.append(mint)
            if len(complete_mints) <= 10:  # Show first 10
                log(f"  {mint[:20]}... {completeness:.1%} complete ({len(actual_minutes)}/{len(expected_minutes_set)} minutes)")
    
    log(f"Found {len(complete_mints)} mints with 80%+ minute completeness")
    
    # Filter to complete mints only
    d = d[d["mint"].isin(complete_mints)]
    log(f"Final dataset: {len(d)} rows from {d['mint'].nunique()} mints")
    
    if len(d) == 0:
        log("No data remaining after filters")
        return pd.DataFrame()

    # Build 1-second sequences for each mint
    log("Step 6: Building 1-second sequences...")
    
    sequences_list = []
    
    for mint, mint_data in d.groupby('mint'):
        mint_data = mint_data.sort_values('timestamp_sec').reset_index(drop=True)
        
        # Find the time range
        start_time = mint_data['timestamp_sec'].min()
        end_time = mint_data['timestamp_sec'].max()
        
        # Create 1-second timestamp grid
        start_minute = (start_time // 60) * 60  # Round down to minute boundary
        end_minute = ((end_time // 60) + 1) * 60  # Round up to minute boundary
        
        # Generate 1-second timestamps
        second_timestamps = np.arange(start_minute, end_minute, 1, dtype=np.int64)
        
        log(f"  Processing {mint}: {len(mint_data)} data points -> {len(second_timestamps)} 1-second intervals")
        
        # Extract raw data arrays
        raw_timestamps = mint_data['timestamp_sec'].values
        raw_prices = mint_data['price'].values
        raw_volumes = mint_data['volume'].fillna(0).values
        raw_trades = mint_data['swap_count'].fillna(0).values
        raw_buyers = mint_data['buyers_total'].fillna(0).values
        raw_sellers = mint_data['sellers_total'].fillna(0).values
        raw_liquidity = mint_data['liquidity'].values
        
        # Create 1-second sequences
        price_1s = interpolate_price_series(raw_timestamps, raw_prices, second_timestamps)
        volume_rate_1s = distribute_volume_across_seconds(raw_timestamps, raw_volumes, second_timestamps)
        trade_intensity_1s = calculate_trade_intensity(raw_timestamps, raw_trades, second_timestamps)
        buy_sell_imbalance_1s = calculate_buy_sell_imbalance(raw_timestamps, raw_buyers, raw_sellers, second_timestamps)
        liquidity_1s = forward_fill_liquidity(raw_timestamps, raw_liquidity, second_timestamps)
        
        # Create sequence dataframe
        mint_sequences = pd.DataFrame({
            'mint': mint,
            'timestamp_sec': second_timestamps,
            'price': price_1s,
            'volume_rate': volume_rate_1s,
            'trade_intensity': trade_intensity_1s,
            'buy_sell_imbalance': buy_sell_imbalance_1s,
            'liquidity': liquidity_1s,
        })
        
        sequences_list.append(mint_sequences)
    
    if not sequences_list:
        return pd.DataFrame()
    
    # Combine all sequences
    all_sequences = pd.concat(sequences_list, ignore_index=True)
    
    log(f"Built 1-second sequences: {len(all_sequences)} data points from {all_sequences['mint'].nunique()} mints")
    
    return all_sequences


# -------------- Attention calculation for 1-second data --------------
def calculate_1s_attention_weights(sequences: pd.DataFrame, window_minutes: int = 30) -> Dict[str, np.ndarray]:
    """
    Calculate attention weights for 1-second sequences.
    Focus on price movements, volume spikes, and imbalance changes.
    """
    attention_by_mint = {}
    
    for mint, mint_data in sequences.groupby('mint'):
        mint_data = mint_data.sort_values('timestamp_sec').reset_index(drop=True)
        
        if len(mint_data) < window_minutes * 60:  # Need at least window_minutes worth of data
            continue
            
        prices = mint_data['price'].values
        volumes = mint_data['volume_rate'].values
        trades = mint_data['trade_intensity'].values
        imbalances = mint_data['buy_sell_imbalance'].values
        
        # Calculate second-to-second changes
        price_changes = np.abs(np.diff(prices, prepend=prices[0]))
        volume_changes = np.abs(np.diff(volumes, prepend=volumes[0]))
        trade_changes = np.abs(np.diff(trades, prepend=trades[0]))
        imbalance_changes = np.abs(np.diff(imbalances, prepend=imbalances[0]))
        
        # Normalize each component
        def robust_normalize(x):
            if len(x) == 0 or np.all(np.isnan(x)):
                return np.zeros_like(x)
            valid_x = x[~np.isnan(x)]
            if len(valid_x) == 0:
                return np.zeros_like(x)
            med = np.median(valid_x)
            mad = np.median(np.abs(valid_x - med))
            scale = 1.4826 * mad if mad > 0 else np.std(valid_x) + 1e-12
            return (x - med) / (scale + 1e-12)
        
        norm_price_changes = robust_normalize(price_changes)
        norm_volume_changes = robust_normalize(volume_changes)
        norm_trade_changes = robust_normalize(trade_changes)
        norm_imbalance_changes = robust_normalize(imbalance_changes)
        
        # Combine into attention score
        attention_scores = np.sqrt(
            norm_price_changes**2 + 
            norm_volume_changes**2 + 
            norm_trade_changes**2 + 
            norm_imbalance_changes**2
        )
        
        # Normalize to [0, 1]
        if attention_scores.max() > 0:
            attention_scores = attention_scores / attention_scores.max()
        
        attention_by_mint[mint] = attention_scores.astype(np.float64)
    
    return attention_by_mint


# -------------- Window extraction for 1-second sequences --------------
def extract_1s_windows(
    sequences: pd.DataFrame,
    hist: int, horizon: int, hold: int, bps: int,
    active_policy: str,
    min_active_ratio: float,
    min_window_range_bps: float,
    min_unique_prices: int,
    ret_z_max: float, vol_z_max: float, bsr_z_max: float
) -> Tuple[np.ndarray, np.ndarray, pd.DataFrame]:
    """
    Extract overlapping windows from 1-second sequences.
    Each window contains hist*60 seconds of data.
    """
    if len(sequences) == 0:
        return (
            np.zeros((0, hist*60, 5), np.float64),
            np.zeros((0, hist*60), np.float64),
            pd.DataFrame(columns=["mint","timestamp","liquidity","hazard_event_index_30m",
                                  "return_1m","return_5m","return_10m","return_15m","return_25m",
                                  "actual_roi_10m","should_enter","entry_quality"])
        )
    
    X_list, A_list, M_list = [], [], []
    
    log(f"Extracting 1-second windows from {sequences['mint'].nunique()} mints...")
    
    # Calculate attention weights
    attention_weights = calculate_1s_attention_weights(sequences, hist)
    
    for mint, mint_data in sequences.groupby('mint'):
        mint_data = mint_data.sort_values('timestamp_sec').reset_index(drop=True)
        
        T_seconds = len(mint_data)  # Total seconds of data
        window_size_seconds = hist * 60  # Window size in seconds
        horizon_seconds = horizon * 60  # Horizon in seconds
        
        if T_seconds < window_size_seconds + horizon_seconds:
            continue
            
        log(f"  {mint}: Processing {T_seconds} seconds of data")
        
        # Extract feature arrays - MAINTAIN FULL PRECISION
        timestamps = mint_data['timestamp_sec'].values
        prices = mint_data['price'].values
        volumes = mint_data['volume_rate'].values
        trades = mint_data['trade_intensity'].values
        imbalances = mint_data['buy_sell_imbalance'].values
        liquidity = mint_data['liquidity'].values
        
        # Remove any NaN values by forward filling
        prices = pd.Series(prices).fillna(method='ffill').fillna(method='bfill').values
        volumes = np.nan_to_num(volumes, nan=0.0)
        trades = np.nan_to_num(trades, nan=0.0)
        imbalances = np.nan_to_num(imbalances, nan=0.0)
        liquidity = pd.Series(liquidity).fillna(method='ffill').fillna(method='bfill').values
        
        # Create sliding windows
        num_windows = T_seconds - window_size_seconds - horizon_seconds + 1
        if num_windows <= 0:
            continue
            
        log(f"  {mint}: Creating {num_windows} overlapping windows")
        
        valid_windows = []
        window_features = []
        window_attention = []
        window_metadata = []
        
        for w in range(0, num_windows, 60):  # Slide by 1 minute (60 seconds) for efficiency
            start_idx = w
            end_idx = w + window_size_seconds
            
            if end_idx + horizon_seconds > T_seconds:
                break
                
            # Extract window data
            window_prices = prices[start_idx:end_idx]
            window_volumes = volumes[start_idx:end_idx]
            window_trades = trades[start_idx:end_idx]
            window_imbalances = imbalances[start_idx:end_idx]
            window_liquidity = liquidity[start_idx:end_idx]
            window_timestamps = timestamps[start_idx:end_idx]
            
            # Quality checks
            # 1. Price range check
            if len(window_prices) > 0 and not np.all(np.isnan(window_prices)):
                price_range_pct = (np.nanmax(window_prices) - np.nanmin(window_prices)) / np.nanmax(window_prices) * 10000
                if price_range_pct < min_window_range_bps:
                    continue
                
                # 2. Unique prices check
                unique_prices = len(np.unique(window_prices[~np.isnan(window_prices)]))
                if unique_prices < min_unique_prices:
                    continue
            else:
                continue
            
            # 3. Activity check (by minute)
            activity_by_minute = []
            for m in range(hist):
                minute_start = m * 60
                minute_end = (m + 1) * 60
                minute_volumes = window_volumes[minute_start:minute_end]
                minute_trades = window_trades[minute_start:minute_end]
                minute_prices = window_prices[minute_start:minute_end]
                
                # Check if minute is active
                has_volume = np.sum(minute_volumes) > 0
                has_trades = np.sum(minute_trades) > 0
                has_price_movement = len(np.unique(minute_prices[~np.isnan(minute_prices)])) > 1
                
                if active_policy == "volume-only":
                    is_active = has_volume
                elif active_policy == "either":
                    is_active = has_volume or has_trades or has_price_movement
                else:  # "all"
                    is_active = has_volume or has_trades or has_price_movement
                    
                activity_by_minute.append(is_active)
            
            active_ratio = sum(activity_by_minute) / len(activity_by_minute)
            if active_ratio < min_active_ratio:
                continue
            
            # 4. Outlier check
            returns_1s = np.diff(np.log(np.clip(window_prices, 1e-12, None)), prepend=np.log(np.clip(window_prices[0], 1e-12, None)))
            volume_log = np.log1p(window_volumes)
            
            ret_z = robust_z(returns_1s)
            vol_z = robust_z(volume_log)
            imb_z = robust_z(window_imbalances)
            
            if np.max(np.abs(ret_z)) > ret_z_max or np.max(vol_z) > vol_z_max or np.max(np.abs(imb_z)) > bsr_z_max:
                continue
            
            # Create features matrix [window_size_seconds, 5]
            features = np.column_stack([
                window_prices,
                window_volumes,
                window_trades,
                window_imbalances,
                window_liquidity
            ]).astype(np.float64)
            
            # Get attention weights for this window
            if mint in attention_weights:
                mint_attention = attention_weights[mint]
                if len(mint_attention) >= end_idx:
                    window_attn = mint_attention[start_idx:end_idx]
                else:
                    window_attn = np.ones(window_size_seconds, dtype=np.float64)
            else:
                window_attn = np.ones(window_size_seconds, dtype=np.float64)
            
            # Calculate future returns for labeling
            future_start_idx = end_idx - 1  # End of window
            p0 = prices[future_start_idx]
            
            returns = {}
            for horizon_minutes in [1, 5, 10, 15, 25]:
                future_idx = future_start_idx + horizon_minutes * 60  # Convert minutes to seconds
                if future_idx < len(prices):
                    future_price = prices[future_idx]
                    ret = (future_price - p0) / np.clip(p0, 1e-12, None) * 100.0
                    returns[horizon_minutes] = ret
                else:
                    returns[horizon_minutes] = 0.0
            
            # Hazard event calculation (simplified for 1-second data)
            hazard_event = 0
            barrier_price = p0 * (1.0 + bps / 10_000.0)
            for t in range(1, min(horizon * 60, len(prices) - future_start_idx)):  # Check each second
                if prices[future_start_idx + t] >= barrier_price:
                    hazard_event = t // 60 + 1  # Convert back to minutes
                    break
            
            # ROI-based targets
            roi_10m = returns.get(10, 0.0)
            actual_roi_10m = np.clip(roi_10m, -50.0, 100.0)
            should_enter = 1.0 if actual_roi_10m > 2.0 else 0.0  # Binary entry signal
            
            window_features.append(features)
            window_attention.append(window_attn)
            window_metadata.append({
                'mint': mint,
                'timestamp': timestamps[end_idx-1],  # End timestamp of window
                'liquidity': np.nanmean(window_liquidity),
                'hazard_event_index_30m': hazard_event,
                'return_1m': returns.get(1, 0.0),
                'return_5m': returns.get(5, 0.0),
                'return_10m': returns.get(10, 0.0),
                'return_15m': returns.get(15, 0.0),
                'return_25m': returns.get(25, 0.0),
                'actual_roi_10m': actual_roi_10m,
                'should_enter': should_enter,
                'entry_quality': should_enter,  # Simplified for now
            })
        
        if window_features:
            log(f"  {mint}: Kept {len(window_features)} valid windows")
            X_list.extend(window_features)
            A_list.extend(window_attention)
            M_list.extend(window_metadata)
        else:
            log(f"  {mint}: No valid windows found")
    
    if not X_list:
        return (
            np.zeros((0, hist*60, 5), np.float64),
            np.zeros((0, hist*60), np.float64),
            pd.DataFrame(columns=["mint","timestamp","liquidity","hazard_event_index_30m",
                                  "return_1m","return_5m","return_10m","return_15m","return_25m",
                                  "actual_roi_10m","should_enter","entry_quality"])
        )
    
    # Convert to numpy arrays with full precision
    X = np.array(X_list, dtype=np.float64)  # [N, T*60, 5]
    A = np.array(A_list, dtype=np.float64)  # [N, T*60]
    M = pd.DataFrame(M_list)
    
    log(f"Final results: {X.shape[0]} sequences of {X.shape[1]} seconds each with {X.shape[2]} features")
    
    return X, A, M


# -------------- Main --------------
def main():
    args = parse_args()
    out = Path(args.out); out.mkdir(parents=True, exist_ok=True)

    # Load data
    log("Loading token metrics parquet/csv...")
    src = Path(args.src)
    if src.suffix.lower() == ".parquet":
        ticks = pd.read_parquet(src)
    else:
        try:
            ticks = pd.read_parquet(src)
        except:
            ticks = pd.read_csv(src)

    # Build 1-second sequences
    sequences_path = out / "sequences_1s.parquet"
    rebuild = args.rebuild_sequences or (not args.reuse_sequences) or (not sequences_path.exists())
    
    if rebuild:
        log("Building 1-second sequences...")
        sequences = build_1s_sequences(ticks, args.liquidity_min, args.liquidity_max, args.exclude_mint_re)
        if len(sequences) > 0:
            log(f"Sequences: {len(sequences):,} 1-second data points across {sequences['mint'].nunique():,} mints")
            sequences.to_parquet(sequences_path, index=False)
            log("Saved sequences_1s.parquet")
        else:
            log("No sequences generated - check filters")
            return
    else:
        log("Reusing sequences_1s.parquet")
        sequences = pd.read_parquet(sequences_path)

    # Extract windows
    log("Extracting 1-second training windows...")
    X, A, M = extract_1s_windows(
        sequences=sequences,
        hist=int(args.hist),
        horizon=int(args.horizon),
        hold=int(args.hold),
        bps=int(args.bps),
        active_policy=args.active_policy,
        min_active_ratio=float(args.min_active_ratio),
        min_window_range_bps=float(args.min_window_range_bps),
        min_unique_prices=int(args.min_unique_prices),
        ret_z_max=float(args.ret_z),
        vol_z_max=float(args.vol_z),
        bsr_z_max=float(args.bsr_z),
    )

    # Save with full precision
    np.save(out / "sequences_1s.npy", X)  # [N, T*60, F] - 1-second sequences
    np.save(out / "attention_weights_1s.npy", A)  # [N, T*60] - 1-second attention
    M.to_parquet(out / "sequence_metadata_1s.parquet", index=False)

    log(f"Saved 1-second sequences: X{X.shape} (N,T*60,F), A{A.shape}, meta={len(M)}")
    
    if len(M):
        uniq = M["mint"].value_counts()
        log(f"Windows across {M['mint'].nunique()} mints (top 10):")
        for k, v in uniq.head(10).items():
            log(f"  {k}: {v}")

        H = int(args.horizon)
        cnt = np.bincount(M["hazard_event_index_30m"].astype(np.int64).values, minlength=H+1)
        nonzero = ", ".join(f"{i}:{cnt[i]}" for i in range(len(cnt)) if cnt[i] > 0)
        log(f"Hazard class counts (0..{H}): {nonzero}")

    log("DONE.")
    log(f"IMPORTANT: X is [N, T*60, F] where T={args.hist} minutes, each containing 60 1-second data points.")


if __name__ == "__main__":
    main()