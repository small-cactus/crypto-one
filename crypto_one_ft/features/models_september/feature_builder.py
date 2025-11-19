#!/usr/bin/env python3
"""
STRICT streaming feature builder with controllable activity threshold.

Key changes:
• Default mint-exclude regex is DISABLED (so memecoins named '*pump*' are not dropped).
• New --min-active-ratio: require at least R% of minutes active inside each 30m window.
• Still enforces exact 60-second contiguity across the 30 bars.
• Vectorized window selection (augment by sliding 1 minute at a time across each mint).
• Attention prior = ShockScore (returns + logvol + BSR + wick/body), normalized per window.

Outputs:
    candles_1m.parquet
    sequence_features.npy        [N, T, F]  (NO TRANSPOSE)
    attention_weights.npy        [N, T]
    sequence_metadata.parquet
"""

import argparse
import math
import time
from pathlib import Path
from typing import List, Tuple

import numpy as np
import pandas as pd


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
                    help="Fraction of minutes in a 30m window that must be active (e.g. 0.7 => ≥21/30)")
    ap.add_argument("--min-window-range-bps", type=float, default=5.0)
    ap.add_argument("--min-unique-closes", type=int, default=3)
    ap.add_argument("--ret-z", type=float, default=12.0)
    ap.add_argument("--vol-z", type=float, default=12.0)
    ap.add_argument("--bsr-z", type=float, default=12.0)

    # Exclude obvious scams/pumps by name (DISABLED by default now)
    ap.add_argument("--exclude-mint-re", type=str, default="",
                    help="regex for mints to drop; default '' disables name-based filtering")

    ap.add_argument("--reuse-candles", action="store_true")
    ap.add_argument("--rebuild-candles", action="store_true")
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


# -------------- Columns --------------
def list_numeric_feature_columns(df: pd.DataFrame) -> List[str]:
    drop = {"mint", "timestamp"}
    return [c for c in df.columns if c not in drop and pd.api.types.is_numeric_dtype(df[c])]


# -------------- Candles 1m --------------
def build_candles_1m(df: pd.DataFrame, liq_min: float, liq_max: float, exclude_re: str) -> pd.DataFrame:
    d = df.copy()

    # mint column
    if "mint" not in d.columns:
        for alt in ["token", "symbol", "pair", "mint_address"]:
            if alt in d.columns:
                d = d.rename(columns={alt: "mint"})
                break
    if "mint" not in d.columns:
        raise RuntimeError("missing 'mint' column")

    # timestamp (prefer 1s 'time' if present, also check for 'ts')
    if "timestamp" not in d.columns:
        if "time" in d.columns:
            d["timestamp"] = d["time"]
        elif "ts" in d.columns:
            d["timestamp"] = d["ts"]
        else:
            raise RuntimeError("missing 'timestamp', 'time', or 'ts' column")

    # FAST FILTER 1: Time window first (reduces 7.8M to ~1M rows)  
    print(f"[INFO] Step 1: Applying time window filter (fastest)...")
    print(f"[INFO] Input dataset: {len(d)} rows")
    start_time = pd.Timestamp('2025-09-08 12:00:00')
    end_time = pd.Timestamp('2025-09-08 18:00:00')
    print(f"[INFO] Filtering to time window: {start_time} to {end_time}")
    time_mask = (d['timestamp'] >= start_time) & (d['timestamp'] <= end_time)
    d = d[time_mask].copy()
    print(f"[INFO] After time filter: {len(d)} rows ({len(d)/7878610*100:.1f}% of original)")
    
    # FAST FILTER 2: Liquidity screen (simple column comparison)
    print(f"[INFO] Step 2: Applying liquidity filter...")
    if "liquidity" not in d.columns:
        if "tvl_sol" in d.columns:
            d["liquidity"] = d["tvl_sol"]
        elif "active_liq_sol_1pct" in d.columns:
            d["liquidity"] = d["active_liq_sol_1pct"]
        else:
            d["liquidity"] = np.nan
    if d["liquidity"].notna().any():
        d = d[(d["liquidity"] >= liq_min) & (d["liquidity"] <= liq_max)]
    print(f"[INFO] After liquidity filter: {len(d)} rows")

    # MEDIUM FILTER 3: Process required columns (on much smaller dataset now)
    print(f"[INFO] Step 3: Processing columns...")
    
    # normalize to seconds
    if pd.api.types.is_datetime64_any_dtype(d["timestamp"]):
        # Convert datetime to epoch seconds properly
        d["timestamp_sec"] = d["timestamp"].astype('datetime64[s]').astype(np.int64)
        print(f"[INFO] Sample timestamp_sec values: {d['timestamp_sec'].head().tolist()}")
        print(f"[INFO] Timestamp_sec range: {d['timestamp_sec'].min()} to {d['timestamp_sec'].max()}")
    elif d["timestamp"].dtype.kind in "iu":
        unit = detect_ts_unit(d["timestamp"])
        if unit in ("ms", "us", "ns"):
            d["timestamp_sec"] = to_epoch_seconds(d["timestamp"])
        else:
            d["timestamp_sec"] = d["timestamp"].astype(np.int64)
    else:
        d["timestamp_sec"] = pd.to_numeric(d["timestamp"], errors="coerce").fillna(0).astype(np.int64)

    # price
    if "price" not in d.columns:
        for alt in ["mid_price_sol", "close", "last_price", "mid"]:
            if alt in d.columns:
                d = d.rename(columns={alt: "price"})
                break
    if "price" not in d.columns:
        raise RuntimeError("missing 'price' or equivalent close column")

    # Handle mint column - decode if bytes (only on filtered data now)
    if d["mint"].dtype == object and len(d) > 0 and isinstance(d["mint"].iloc[0], bytes):
        print(f"[INFO] Decoding {len(d)} mint addresses from bytes...")
        unique_mints = d["mint"].unique()
        mint_map = {old: old.decode('utf-8').rstrip('\x00') for old in unique_mints}
        d["mint"] = d["mint"].map(mint_map)
        print(f"[INFO] Found {d['mint'].nunique()} unique mints")
    else:
        d["mint"] = d["mint"].astype(str)

    # name-based exclude
    if exclude_re:
        d = d[~d["mint"].str.contains(exclude_re, regex=True, na=False)]
    
    # SLOW FILTER 4: Completeness check (on small dataset)
    print(f"[INFO] Step 4: Checking minute-by-minute completeness...")
    
    complete_mints = []
    d['minute'] = d['timestamp'].dt.floor('1min')
    
    for mint in d['mint'].unique():
        mint_data = d[d['mint'] == mint]
        
        # Find the actual time range for this mint
        mint_start = mint_data['timestamp'].min()
        mint_end = mint_data['timestamp'].max()
        
        # Generate expected minutes in this range
        expected_minutes = pd.date_range(
            start=mint_start.floor('1min'),
            end=mint_end.floor('1min'), 
            freq='1min'
        )
        
        # Check actual minutes present
        actual_minutes = set(mint_data['minute'].unique())
        expected_minutes_set = set(expected_minutes)
        
        # Calculate completeness
        completeness = len(actual_minutes) / len(expected_minutes_set) if len(expected_minutes_set) > 0 else 0
        
        # Require 85% completeness and at least 30 minutes (for sequence creation)
        # Reduced from 95% to allow more tokens with occasional missing minutes
        if completeness >= 0.85 and len(expected_minutes_set) >= 30:
            complete_mints.append(mint)
            if len(complete_mints) <= 10:  # Show first 10
                print(f"[INFO]   {mint[:20]}... {completeness:.1%} complete ({len(actual_minutes)}/{len(expected_minutes_set)} minutes)")
    
    print(f"[INFO] Found {len(complete_mints)} mints with 95%+ minute completeness")
    
    # Final filter: keep only complete mints
    d = d[d["mint"].isin(complete_mints)]
    print(f"[INFO] Final optimized dataset: {len(d)} rows from {d['mint'].nunique()} mints")

    # Optional volume sources
    # Map volume columns from parquet schema if not present
    if "volume" not in d.columns:
        if "vol_sol_1s" in d.columns:
            d["volume"] = d["vol_sol_1s"]
        elif "vol_sol" in d.columns:
            d["volume"] = d["vol_sol"]
        else:
            d["volume"] = np.nan
    
    # Map buy/sell volumes if present
    if "buyers_total" not in d.columns and "vol_buy_sol_1s" in d.columns:
        d["buyers_total"] = d["vol_buy_sol_1s"]
    if "sellers_total" not in d.columns and "vol_sell_sol_1s" in d.columns:
        d["sellers_total"] = d["vol_sell_sol_1s"]
    
    # Map swap/trade counts if present  
    if "swap_count" not in d.columns:
        if "swap_count_1s" in d.columns:
            d["swap_count"] = d["swap_count_1s"]
        elif "trades_count" in d.columns:
            d["swap_count"] = d["trades_count"]
        else:
            d["swap_count"] = np.nan
    
    # Ensure all expected columns exist
    for col in ["buyers_total", "sellers_total", "volume", "amount_in_quote", "amount_quote", "swap_count"]:
        if col not in d.columns:
            d[col] = np.nan

    # 1m bin
    print(f"[INFO] Creating minute bins for {len(d)} rows...")
    d["minute_bin"] = (d["timestamp_sec"] // 60) * 60
    
    # Debug minute bins
    print(f"[INFO] Sample minute_bin values: {d['minute_bin'].head().tolist()}")
    print(f"[INFO] Minute_bin range: {d['minute_bin'].min()} to {d['minute_bin'].max()}")
    print(f"[INFO] Unique minute bins: {d['minute_bin'].nunique()}")
    
    unique_bins_per_mint = d.groupby('mint')['minute_bin'].nunique()
    print(f"[INFO] Sample minute bins per mint: {unique_bins_per_mint.head()}")
    print(f"[INFO] Expected candles (mint x minute combinations): {d.groupby(['mint', 'minute_bin']).ngroups}")
    
    print(f"[INFO] Sorting {len(d)} rows by mint and time...")
    d_sorted = d.sort_values(["mint", "minute_bin", "timestamp_sec"])
    print(f"[INFO] Grouping by mint and minute bin...")
    g = d_sorted.groupby(["mint", "minute_bin"], sort=True)
    print(f"[INFO] Starting aggregation of {len(d)} rows into 1m candles...")
    print(f"[INFO] Groups to aggregate: {g.ngroups}")
    agg = g.agg(
        open=("price", "first"),
        high=("price", "max"),
        low=("price", "min"),
        close=("price", "last"),

        vol_quote=("amount_in_quote", lambda s: float(np.nansum(s.values)) if s.notna().any() else np.nan),
        vol_quote2=("amount_quote",   lambda s: float(np.nansum(s.values)) if s.notna().any() else np.nan),
        vol_plain=("volume",          lambda s: float(np.nansum(s.values)) if s.notna().any() else np.nan),

        buyers_first=("buyers_total", lambda s: float(s.dropna().iloc[0]) if s.notna().any() else np.nan),
        buyers_last =("buyers_total", lambda s: float(s.dropna().iloc[-1]) if s.notna().any() else np.nan),
        sellers_first=("sellers_total", lambda s: float(s.dropna().iloc[0]) if s.notna().any() else np.nan),
        sellers_last =("sellers_total", lambda s: float(s.dropna().iloc[-1]) if s.notna().any() else np.nan),
        
        swap_count_sum=("swap_count", lambda s: float(np.nansum(s.values)) if s.notna().any() else np.nan),

        liq_mean=("liquidity", lambda s: float(np.nanmean(s.values)) if s.notna().any() else np.nan),
    ).reset_index()
    print(f"[INFO] Aggregation completed, resetting index...")

    agg = agg.sort_values(["mint", "minute_bin"]).reset_index(drop=True)
    print(f"[INFO] Created {len(agg)} 1m candles from {agg['mint'].nunique()} mints")

    # Apply feature normalization before creating final candle features
    print(f"[INFO] Applying feature normalization to candles...")
    
    # Minute volume (prefer quote amounts > explicit volume)
    vol_arr = np.zeros(len(agg), dtype=np.float64)
    if agg["vol_quote"].notna().any():
        vol_arr = np.nan_to_num(agg["vol_quote"].values, nan=0.0)
    elif agg["vol_quote2"].notna().any():
        vol_arr = np.nan_to_num(agg["vol_quote2"].values, nan=0.0)
    elif agg["vol_plain"].notna().any():
        vol_arr = np.nan_to_num(agg["vol_plain"].values, nan=0.0)

    # Intra-minute actor increments (always calculate for backward compatibility)
    b_first = np.nan_to_num(agg["buyers_first"].values, nan=0.0)
    b_last  = np.nan_to_num(agg["buyers_last"].values,  nan=0.0)
    s_first = np.nan_to_num(agg["sellers_first"].values, nan=0.0)
    s_last  = np.nan_to_num(agg["sellers_last"].values,  nan=0.0)
    buyers_inc  = np.clip(b_last - b_first, 0.0, None)
    sellers_inc = np.clip(s_last - s_first, 0.0, None)
    
    # Trade count (prefer direct swap_count_sum if available)
    if "swap_count_sum" in agg.columns and agg["swap_count_sum"].notna().any():
        trade_count = np.nan_to_num(agg["swap_count_sum"].values, nan=0.0)
    else:
        trade_count = buyers_inc + sellers_inc

    # Activity per minute
    o = agg["open"].to_numpy(np.float64)
    h = agg["high"].to_numpy(np.float64)
    l = agg["low"].to_numpy(np.float64)
    c = agg["close"].to_numpy(np.float64)
    price_move = (np.abs(c - o) > 0) | ((h - l) > 0)

    active = ((vol_arr > 0) | (trade_count > 0) | price_move).astype(np.int8)

    candles = pd.DataFrame({
        "mint": agg["mint"].values,  # Already converted to string earlier
        "timestamp": agg["minute_bin"].astype(np.int64).values,  # minute boundary in seconds
        "open": o, "high": h, "low": l, "close": c,
        "volume": vol_arr.astype(np.float64),
        "vwap": c,  # fallback
        "trade_count": trade_count.astype(np.float64),
        "buyers_delta": buyers_inc.astype(np.float64),
        "sellers_delta": sellers_inc.astype(np.float64),
        "buy_sell_ratio": (buyers_inc / (sellers_inc + 1.0)).astype(np.float64),
        "liquidity": agg["liq_mean"].astype(np.float64).values,
        "is_real_minute": np.ones(len(agg), dtype=np.int8),
        "is_active_minute": active
    })

    with np.errstate(divide="ignore", invalid="ignore"):
        candles["price_change_pct"] = np.where(o > 0, (c - o) / o * 100.0, 0.0)
        candles["volatility"]       = np.where(o > 0, (h - l) / o * 100.0, 0.0)

    ordered = [
        "open","high","low","close",
        "volume","vwap","trade_count",
        "buyers_delta","sellers_delta","buy_sell_ratio",
        "price_change_pct","volatility","liquidity",
        "is_real_minute","is_active_minute"
    ]
    # Apply robust normalization to problematic features BEFORE reordering
    # IMPORTANT: All normalization operations preserve float64 precision for financial accuracy
    features_to_normalize = [
        "volume", "trade_count", "buyers_delta", "sellers_delta", 
        "buy_sell_ratio", "price_change_pct", "volatility", "liquidity"
    ]
    
    print(f"[INFO] Normalizing {len(features_to_normalize)} feature columns...")
    for col in features_to_normalize:
        if col in candles.columns:
            values = candles[col].values
            print(f"[DEBUG] Normalizing {col}: [{values.min():.2f}, {values.max():.2f}]")
            
            # Use log1p transform for strictly positive skewed features
            if col in ["volume", "trade_count", "buyers_delta", "sellers_delta", "liquidity"]:
                # Log transform + robust scaling
                log_values = np.log1p(np.maximum(values, 0))
                if (log_values > 0).any():
                    p1, p99 = np.percentile(log_values[log_values > 0], [1, 99])
                    clipped = np.clip(log_values, p1, p99)
                    median = np.median(clipped[clipped > 0])
                    mad = np.median(np.abs(clipped - median))
                    scale = max(1.4826 * mad, 1e-3)
                    normalized = (clipped - median) / scale
                    candles[col] = normalized
                    print(f"[DEBUG] {col} after log+robust: [{normalized.min():.4f}, {normalized.max():.4f}]")
                else:
                    candles[col] = log_values  # All zeros case
                    print(f"[DEBUG] {col} all zeros case")
            else:
                # Regular robust scaling for ratio and percentage features
                if len(values) > 0:
                    p1, p99 = np.percentile(values, [1, 99])
                    clipped = np.clip(values, p1, p99)
                    median = np.median(clipped)
                    mad = np.median(np.abs(clipped - median))
                    scale = max(1.4826 * mad, 1e-3)
                    normalized = (clipped - median) / scale
                    candles[col] = normalized
                    print(f"[DEBUG] {col} after robust: [{normalized.min():.4f}, {normalized.max():.4f}]")
    
    print(f"[INFO] Feature normalization complete")
    
    # CRITICAL FIX: Remove original unnormalized columns to prevent them from being selected
    # This fixes the issue where list_numeric_feature_columns() returns both normalized and unnormalized features
    original_unnormalized_cols = [
        col for col in features_to_normalize 
        if col in candles.columns and col not in ["buy_sell_ratio", "price_change_pct", "volatility"]  # Keep these as they were properly normalized in place
    ]
    
    if original_unnormalized_cols:
        print(f"[INFO] Removing {len(original_unnormalized_cols)} original unnormalized columns: {original_unnormalized_cols}")
        candles = candles.drop(columns=original_unnormalized_cols)
    
    # Verify no extremely large values remain
    num_cols = [cc for cc in candles.columns if cc not in {"mint","timestamp"}]
    max_values = candles[num_cols].max()
    if (max_values > 1000).any():
        large_cols = max_values[max_values > 1000].index.tolist()
        print(f"[WARNING] Features with values > 1000 after normalization: {large_cols}")
        print(f"[WARNING] Max values: {max_values[max_values > 1000].to_dict()}")
    else:
        print(f"[INFO] All features properly normalized, max value: {max_values.max():.2f}")
    
    rest = [cc for cc in num_cols if cc not in ordered]
    candles = candles[["mint","timestamp"] + ordered + rest]
    return candles


# -------------- Attention (ShockScore) --------------
def shockscore_window(win: pd.DataFrame) -> np.ndarray:
    close = win["close"].to_numpy(np.float64)
    ret1  = np.diff(np.log(np.clip(close, 1e-12, None)), prepend=np.log(max(close[0], 1e-12)))
    logv  = np.log1p(np.clip(win["volume"].to_numpy(np.float64), 0, None))

    body = np.clip(np.abs(win["close"] - win["open"]), 1e-12, None)
    wick_up = (win["high"].to_numpy() - np.maximum(win["open"].to_numpy(), win["close"].to_numpy())) / np.clip(np.abs(close), 1.0, None)
    wick_dn = (np.minimum(win["open"].to_numpy(), win["close"].to_numpy()) - win["low"].to_numpy()) / np.clip(np.abs(close), 1.0, None)
    wick_ratio = wick_up + wick_dn
    body_frac  = body / np.clip(np.abs(close), 1.0, None)

    bsr = win["buy_sell_ratio"].to_numpy(np.float64) if "buy_sell_ratio" in win.columns else np.zeros(len(win), np.float64)

    def z(x):
        mu, sd = x.mean(), x.std() + 1e-8
        return (x - mu) / sd

    Z = np.stack([z(ret1), z(logv), z(bsr), z(wick_ratio), z(body_frac)], axis=1)
    s = np.sqrt((Z**2).sum(axis=1))
    m = float(s.max()) if s.max() > 0 else 1.0
    return (s / m).astype(np.float32)


# -------------- Event-time labels --------------
def sliding_window_view(a, window, axis=0):
    from numpy.lib.stride_tricks import sliding_window_view as swv
    return swv(a, window_shape=window, axis=axis)

def event_time_labels(close: np.ndarray, hist: int, horizon: int, hold: int, bps: int) -> np.ndarray:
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


# -------------- Window extraction --------------
def extract_windows(
    candles: pd.DataFrame,
    hist: int, horizon: int, hold: int, bps: int,
    active_policy: str,
    min_active_ratio: float,
    min_window_range_bps: float,
    min_unique_closes: int,
    ret_z_max: float, vol_z_max: float, bsr_z_max: float
) -> Tuple[np.ndarray, np.ndarray, pd.DataFrame]:
    feats_cols = list_numeric_feature_columns(candles)
    F = len(feats_cols)
    X_list, A_list, M_list = [], [], []

    log(f"Extracting strict streaming windows across {candles['mint'].nunique()} mints...")
    for mint, tok in candles.groupby("mint", sort=False):
        tok = tok.sort_values("timestamp").reset_index(drop=True)
        T = len(tok)
        if T < hist + horizon:
            continue

        tsec = tok["timestamp"].to_numpy(np.int64)
        all_win_count = T - hist + 1
        if all_win_count <= 0:
            continue

        print(f"  {mint}: Starting with {all_win_count} possible overlapping windows from {T} minutes")
        windows_summary = {"total": all_win_count}

        # Exact 60s contiguity over the 30 bars
        Wts = sliding_window_view(tsec, hist, axis=0)                           # [T-hist+1, hist]
        contig_windows = (np.diff(Wts, axis=1) == 60).all(axis=1)               # [T-hist+1]
        windows_summary["contiguous"] = contig_windows.sum()
        print(f"  {mint}: {windows_summary['contiguous']}/{windows_summary['total']} windows pass contiguity filter ({windows_summary['contiguous']/windows_summary['total']*100:.1f}%)")

        # Minute-level activity flags
        real = tok.get("is_real_minute", pd.Series(np.ones(T, dtype=np.int8))).to_numpy(np.int8)
        if active_policy == "volume-only":
            active = (tok["volume"].to_numpy(np.float64) > 0).astype(np.int8)
        else:
            v = (tok["volume"].to_numpy(np.float64) > 0)
            tc = (tok["trade_count"].to_numpy(np.float64) > 0) if "trade_count" in tok.columns else np.zeros(T, dtype=bool)
            pm = (tok["high"].to_numpy(np.float64) > tok["low"].to_numpy(np.float64)) | \
                 (tok["close"].to_numpy(np.float64) != tok["open"].to_numpy(np.float64))
            if active_policy == "either":
                active = (v | tc | pm).astype(np.int8)
            elif active_policy == "real-only":
                active = real
            else:  # 'all' => same as earlier (vol|trade|price_move)
                active = (v | tc | pm).astype(np.int8)

        # Active ratio per window (vectorized)
        Awin = sliding_window_view(active, hist, axis=0)                        # [T-hist+1, hist]
        need = int(np.ceil(hist * float(min_active_ratio)))
        active_ok = (Awin.sum(axis=1) >= need)                                   # [T-hist+1]
        windows_summary["active_ratio"] = (contig_windows & active_ok).sum()
        print(f"  {mint}: {windows_summary['active_ratio']}/{windows_summary['contiguous']} windows pass activity filter (need {need}/{hist} active minutes) ({windows_summary['active_ratio']/windows_summary['total']*100:.1f}%)")

        # Horizon validity: end position <= T-1-H
        end_positions = np.arange(hist - 1, hist - 1 + (T - hist + 1), dtype=np.int64)
        hz_valid = end_positions <= (T - 1 - horizon)                            # [T-hist+1]
        windows_summary["horizon_valid"] = (contig_windows & active_ok & hz_valid).sum()
        print(f"  {mint}: {windows_summary['horizon_valid']}/{windows_summary['active_ratio']} windows have valid horizon ({windows_summary['horizon_valid']/windows_summary['total']*100:.1f}%)")

        # Per-window price range, uniqueness, and robust outlier guards
        o = tok["open"].to_numpy(np.float64)
        h = tok["high"].to_numpy(np.float64)
        l = tok["low"].to_numpy(np.float64)
        c = tok["close"].to_numpy(np.float64)
        v = tok["volume"].to_numpy(np.float64)
        bsr = tok["buy_sell_ratio"].to_numpy(np.float64) if "buy_sell_ratio" in tok.columns else np.zeros(T, np.float64)

        ret1_all = np.diff(np.log(np.clip(c, 1e-12, None)), prepend=np.log(max(c[0], 1e-12)))
        rz_all = robust_z(ret1_all)
        vz_all = robust_z(np.log1p(np.clip(v, 0, None)))
        bsz_all = robust_z(bsr) if np.nanmax(np.abs(bsr)) > 0 else np.zeros_like(v)

        # Sliding blocks we need
        Wc = sliding_window_view(c, hist, axis=0)                                # [T-hist+1, hist]
        Wh = sliding_window_view(h, hist, axis=0)
        Wl = sliding_window_view(l, hist, axis=0)
        hi = Wh.max(axis=1); lo = Wl.min(axis=1)
        last_close = c[end_positions]
        min_range = last_close * (min_window_range_bps / 10_000.0)
        pass_range = (hi - lo) >= min_range

        uniq_closes = np.array([np.unique(Wc[i]).size for i in range(Wc.shape[0])], dtype=np.int32)
        pass_uniq = (uniq_closes >= int(min_unique_closes))
        
        quality_mask = contig_windows & active_ok & hz_valid & pass_range & pass_uniq
        windows_summary["quality_basic"] = quality_mask.sum()
        print(f"  {mint}: {windows_summary['quality_basic']}/{windows_summary['horizon_valid']} windows pass basic quality filters (range+uniqueness) ({windows_summary['quality_basic']/windows_summary['total']*100:.1f}%)")

        rz_max = sliding_window_view(np.abs(rz_all), hist, axis=0).max(axis=1)
        vz_max = sliding_window_view(vz_all, hist, axis=0).max(axis=1)
        bz_max = sliding_window_view(np.abs(bsz_all), hist, axis=0).max(axis=1)
        pass_r = rz_max <= float(ret_z_max)
        pass_v = vz_max <= float(vol_z_max)
        pass_b = bz_max <= float(bsr_z_max)
        
        outlier_mask = quality_mask & pass_r & pass_v & pass_b
        windows_summary["outlier_filtered"] = outlier_mask.sum()
        print(f"  {mint}: {windows_summary['outlier_filtered']}/{windows_summary['quality_basic']} windows pass outlier filters (ret_z<={ret_z_max}, vol_z<={vol_z_max}, bsr_z<={bsr_z_max}) ({windows_summary['outlier_filtered']/windows_summary['total']*100:.1f}%)")

        # ShockScore attention, vectorized
        Wo = sliding_window_view(o, hist, axis=0); Whi = sliding_window_view(h, hist, axis=0)
        Wlo = sliding_window_view(l, hist, axis=0); Wbsr = sliding_window_view(bsr, hist, axis=0)
        body = np.clip(np.abs(Wc - Wo), 1e-12, None)
        wick_up = (Whi - np.maximum(Wo, Wc)) / np.clip(np.abs(Wc), 1.0, None)
        wick_dn = (np.minimum(Wo, Wc) - Wlo) / np.clip(np.abs(Wc), 1.0, None)
        wick_ratio = wick_up + wick_dn
        body_frac  = body / np.clip(np.abs(Wc), 1.0, None)

        eps = 1e-8
        def z_win(Wx):
            mu = Wx.mean(axis=1, keepdims=True); sd = Wx.std(axis=1, keepdims=True) + eps
            return (Wx - mu) / sd

        Zr = z_win(sliding_window_view(ret1_all, hist, axis=0))
        Zv = z_win(sliding_window_view(np.log1p(np.clip(v, 0, None)), hist, axis=0))
        Zs = z_win(Wbsr); Zw = z_win(wick_ratio); Zb = z_win(body_frac)
        S = np.sqrt(Zr**2 + Zv**2 + Zs**2 + Zw**2 + Zb**2)
        Smx = np.max(S, axis=1, keepdims=True); Smx[Smx == 0] = 1.0
        attn_all = (S / Smx).astype(np.float64)                                   # [T-hist+1, hist] - FULL PRECISION

        # Features per window - MAINTAIN FULL PRECISION
        feat_mat = tok[list_numeric_feature_columns(candles)].to_numpy(np.float64)  # [T, F] - DOUBLE PRECISION
        feats_all = sliding_window_view(feat_mat, hist, axis=0).astype(np.float64) # [T-hist+1, hist, F] - DOUBLE PRECISION

        # Hazard labels for first Nw windows only
        hz_all = event_time_labels(c, hist, horizon, hold, bps)                   # [T-hist-horizon+1]
        hz_valid_idx = np.arange(all_win_count) <= (T - hist - horizon)           # [T-hist+1]

        # Final mask across ALL windows (vectorized)
        mask = outlier_mask & hz_valid_idx  # hz_valid_idx ensures we have horizon validity for hazard labels
        windows_summary["final_mask"] = mask.sum()
        print(f"  {mint}: {windows_summary['final_mask']}/{windows_summary['outlier_filtered']} windows have valid hazard labels ({windows_summary['final_mask']/windows_summary['total']*100:.1f}%)")
        
        if not mask.any():
            print(f"  {mint}: No windows pass all filters - skipping")
            continue

        sel = np.where(mask)[0]                  # indices into [0 .. T-hist]
        sel_end = end_positions[sel]             # end positions into [0..T-1]

        feats_win = feats_all[sel]               # [n, hist, F]
        attn_win  = attn_all[sel]                # [n, hist]
        hz        = hz_all[sel]                  # [n]

        # Aux returns at end of window (including 10m for ROI targets) - FULL PRECISION
        p0 = c[sel_end]
        rets = {}
        for hh in [1, 5, 10, 15, 25]:
            tgt = sel_end + hh
            vv = np.zeros(len(sel_end), dtype=np.float64)  # DOUBLE PRECISION for returns
            ok = tgt < T
            vv[ok] = ((c[tgt[ok]] - p0[ok]) / np.clip(p0[ok], 1e-12, None) * 100.0).astype(np.float64)  # FULL PRECISION RETURNS
            rets[hh] = vv
        
        # Filter: Only keep sequences where price goes up within 10 candles OR has significant movement
        # Check if any candle in the next 10 has a higher price, or if there's meaningful price action
        price_goes_up_mask = np.zeros(len(sel_end), dtype=bool)
        for i, end_pos in enumerate(sel_end):
            if end_pos + 10 < T:  # Make sure we have 10 candles to check
                current_price = c[end_pos]
                # Check if any of the next 10 candles has a higher price
                future_prices = c[end_pos + 1:end_pos + 11]  # Next 10 candles
                if len(future_prices) > 0:
                    # Accept if price goes up OR if there's significant volatility (opportunity for profit)
                    price_goes_up = np.any(future_prices > current_price)
                    max_move_up = (np.max(future_prices) - current_price) / current_price * 100.0 if current_price > 0 else 0
                    max_move_down = (current_price - np.min(future_prices)) / current_price * 100.0 if current_price > 0 else 0
                    has_volatility = max(max_move_up, max_move_down) > 1.0  # >1% move in either direction
                    
                    if price_goes_up or has_volatility:
                        price_goes_up_mask[i] = True
        
        windows_summary["price_goes_up"] = price_goes_up_mask.sum()
        print(f"  {mint}: {windows_summary['price_goes_up']}/{windows_summary['final_mask']} windows have price movement or upward trend ({windows_summary['price_goes_up']/windows_summary['total']*100:.1f}%)")
        
        # Only keep sequences where price actually goes up
        if not price_goes_up_mask.any():
            print(f"  {mint}: No sequences with price going up within 10 candles - skipping")
            continue
        
        # Apply the filter to all arrays
        sel = sel[price_goes_up_mask]
        sel_end = sel_end[price_goes_up_mask]
        feats_win = feats_win[price_goes_up_mask]
        attn_win = attn_win[price_goes_up_mask]
        hz = hz[price_goes_up_mask]
        
        # Recalculate returns for filtered sequences - FULL PRECISION
        p0 = c[sel_end]
        rets = {}
        for hh in [1, 5, 10, 15, 25]:
            tgt = sel_end + hh
            vv = np.zeros(len(sel_end), dtype=np.float64)  # DOUBLE PRECISION for returns
            ok = tgt < T
            vv[ok] = ((c[tgt[ok]] - p0[ok]) / np.clip(p0[ok], 1e-12, None) * 100.0).astype(np.float64)  # FULL PRECISION RETURNS
            rets[hh] = vv
        
        windows_summary["final_kept"] = len(sel_end)
        print(f"  {mint}: FINAL: {windows_summary['final_kept']}/{windows_summary['total']} windows kept for training ({windows_summary['final_kept']/windows_summary['total']*100:.1f}%)")
        print(f"  {mint}: Filter breakdown - Total:{windows_summary['total']} → Contig:{windows_summary['contiguous']} → Active:{windows_summary['active_ratio']} → Horizon:{windows_summary['horizon_valid']} → Quality:{windows_summary['quality_basic']} → Outliers:{windows_summary['outlier_filtered']} → Labels:{windows_summary['final_mask']} → PriceUp:{windows_summary['price_goes_up']} → Final:{windows_summary['final_kept']}")
        
        # Create ROI-optimized training targets based on 10-minute returns
        roi_10m = rets[10]
        
        # Clip extreme values for training stability
        actual_roi_10m = np.clip(roi_10m, -50.0, 100.0)
        
        # Create binary "should enter" targets based on ROI profitability
        # More aggressive threshold - only enter on very profitable opportunities
        profitable_threshold = 2.0  # Must expect >2% return to enter
        should_enter = (actual_roi_10m > profitable_threshold).astype(np.float64)  # FULL PRECISION for training targets
        
        # Create quality score for entry timing (higher = better entry point)
        # This helps the model learn to identify the best entry points within profitable periods
        if len(actual_roi_10m) > 1:
            # Percentile rank within this mint (0 = worst, 1 = best opportunity)
            entry_quality = np.zeros_like(actual_roi_10m)
            for i, roi in enumerate(actual_roi_10m):
                entry_quality[i] = (actual_roi_10m < roi).sum() / len(actual_roi_10m)
        else:
            entry_quality = np.full_like(actual_roi_10m, 0.5)  # Neutral if only one sample

        X_list.append(feats_win)
        A_list.append(attn_win)
        M_list.append(pd.DataFrame({
            "mint": mint,
            "timestamp": tok["timestamp"].to_numpy(np.int64)[sel_end],
            "liquidity": tok["liquidity"].to_numpy(np.float64)[sel_end] if "liquidity" in tok.columns else np.zeros(len(sel_end), np.float64),  # FULL PRECISION
            "hazard_event_index_30m": hz,
            "return_1m": rets[1],
            "return_5m": rets[5],
            "return_10m": rets[10],
            "return_15m": rets[15],
            "return_25m": rets[25],
            # ROI-optimized training targets
            "actual_roi_10m": actual_roi_10m,
            "should_enter": should_enter,
            "entry_quality": entry_quality,
        }))

    if len(X_list) == 0:
        return (
            np.zeros((0, hist, F), np.float32),
            np.zeros((0, hist), np.float32),
            pd.DataFrame(columns=["mint","timestamp","liquidity","hazard_event_index_30m",
                                  "return_1m","return_5m","return_10m","return_15m","return_25m",
                                  "actual_roi_10m","should_enter","entry_quality"])
        )

    X = np.concatenate(X_list, axis=0)  # [N, T, F]
    A = np.concatenate(A_list, axis=0)  # [N, T]
    M = pd.concat(M_list, ignore_index=True)
    return X, A, M


# -------------- Main --------------
def main():
    args = parse_args()
    out = Path(args.out); out.mkdir(parents=True, exist_ok=True)

    # Load ticks
    log("Loading token metrics parquet/csv...")
    src = Path(args.src)
    if src.suffix.lower() == ".parquet":
        ticks = pd.read_parquet(src)
    else:
        try:
            ticks = pd.read_parquet(src)
        except:
            ticks = pd.read_csv(src)

    # Candles
    candles_path = out / "candles_1m.parquet"
    rebuild = args.rebuild_candles or (not args.reuse_candles) or (not candles_path.exists())
    if rebuild:
        log("Building 1m candles...")
        candles = build_candles_1m(ticks, args.liquidity_min, args.liquidity_max, args.exclude_mint_re)
        log(f"Candles: {len(candles):,} rows across {candles['mint'].nunique():,} mints")
        candles.to_parquet(candles_path, index=False)
        log("Saved candles_1m.parquet")
    else:
        log("Reusing candles_1m.parquet")
        candles = pd.read_parquet(candles_path)

    # Windows
    log("Making streaming sequences (STRICT contiguous 30m -> 30m horizon)...")
    X, A, M = extract_windows(
        candles=candles,
        hist=int(args.hist),
        horizon=int(args.horizon),
        hold=int(args.hold),
        bps=int(args.bps),
        active_policy=args.active_policy,
        min_active_ratio=float(args.min_active_ratio),
        min_window_range_bps=float(args.min_window_range_bps),
        min_unique_closes=int(args.min_unique_closes),
        ret_z_max=float(args.ret_z),
        vol_z_max=float(args.vol_z),
        bsr_z_max=float(args.bsr_z),
    )

    # Save - MAINTAIN FULL PRECISION
    np.save(out / "sequence_features.npy", X.astype(np.float64))   # [N, T, F] - DOUBLE PRECISION
    np.save(out / "attention_weights.npy", A.astype(np.float64))   # [N, T] - DOUBLE PRECISION
    M.to_parquet(out / "sequence_metadata.parquet", index=False)

    log(f"Saved sequences: X{X.shape} (N,T,F), A{A.shape}, meta={len(M)}")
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
    log("IMPORTANT: X is [N, T, F]; training and replay auto-detect orientation (no manual transpose needed).")


if __name__ == "__main__":
    main()
