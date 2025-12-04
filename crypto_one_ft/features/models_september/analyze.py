# ML-friendly feature engineering and charting for candlestick data (SOLUSDT 15m)
# (Same code I executed to produce the artifacts you downloaded.)

import os
import json
import math
from bisect import bisect_left, bisect_right
from datetime import datetime, timedelta, timezone
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple
import numpy as np
import pandas as pd
import matplotlib
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
from matplotlib.lines import Line2D
import requests

matplotlib.rcParams["figure.dpi"] = 150  # decent on-screen resolution


def debug(msg: str) -> None:
    print(f"[analyze] {msg}")

TRADE_COLORS = [
    "#8dd3c7",
    "#ffffb3",
    "#bebada",
    "#fb8072",
    "#80b1d3",
    "#fdb462",
    "#b3de69",
    "#fccde5",
    "#bc80bd",
    "#ccebc5",
]


def trade_color(index: int | None) -> str:
    if index is None:
        return TRADE_COLORS[0]
    return TRADE_COLORS[index % len(TRADE_COLORS)]

def robust_read_csv(path):
    debug(f"Loading CSV data from {path}")
    df = pd.read_csv(path)
    rename_map = {}
    lower_cols = {c.lower().strip(): c for c in df.columns}
    for key in ["timestamp", "time", "date", "datetime", "open time", "opentime"]:
        if key in lower_cols:
            rename_map[lower_cols[key]] = "timestamp"
            break
    for target, candidates in [("open", ["open","o","op"]),
                               ("high", ["high","h","hi"]),
                               ("low",  ["low","l","lo"]),
                               ("close",["close","c","cl"])]:
        for c in candidates:
            if c in lower_cols:
                rename_map[lower_cols[c]] = target
                break
    for c in ["volume","vol","quote_volume","quotevol","v"]:
        if c in lower_cols:
            rename_map[lower_cols[c]] = "volume"
            break
    df = df.rename(columns=rename_map)
    if "timestamp" not in df.columns:
        if df.index.dtype.kind in "iuf":
            df = df.reset_index().rename(columns={"index":"timestamp"})
        else:
            raise ValueError("No timestamp column found.")
    def parse_ts(x):
        try:
            if isinstance(x, (int, float, np.integer, np.floating)):
                if x > 10_000_000_000:  # ms
                    return pd.to_datetime(int(x), unit="ms", utc=True)
                else:  # s
                    return pd.to_datetime(int(x), unit="s", utc=True)
            return pd.to_datetime(x, utc=True)
        except Exception:
            return pd.NaT
    df["timestamp"] = df["timestamp"].apply(parse_ts)
    df = df.dropna(subset=["timestamp"]).sort_values("timestamp").reset_index(drop=True)
    for r in ["open","high","low","close"]:
        if r not in df.columns:
            raise ValueError(f"Missing required column: {r}")
    if "volume" not in df.columns:
        df["volume"] = np.nan
    return df[["timestamp","open","high","low","close","volume"]]


def load_price_data() -> pd.DataFrame:
    parquet_path = Path("new_candles_15m.parquet")
    if parquet_path.exists():
        debug(f"Loading price data from {parquet_path}")
        df = pd.read_parquet(parquet_path)
        rename_map = {
            "open_raw": "open",
            "high_raw": "high",
            "low_raw": "low",
            "close_raw": "close",
            "volume_raw": "volume",
        }
        for src, dst in rename_map.items():
            if src in df.columns:
                df[dst] = df[src]
        base_cols = ["timestamp", "open", "high", "low", "close", "volume", "mint"]
        extra_cols = [
            col
            for col in [
                "recent_low_price_raw",
                "recent_low_distance_pct",
                "recent_low_age",
                "linfit_close_60_raw",
                "dir_vol_ratio_60_raw",
                "support_price_raw",
                "resistance_price_raw",
                "support_dist_pct",
                "resistance_dist_pct",
            ]
            if col in df.columns
        ]
        df = df[base_cols + extra_cols].copy()
        df["timestamp"] = pd.to_datetime(df["timestamp"], utc=True)
        return df.sort_values("timestamp").reset_index(drop=True)

    csv_path = Path("SOLUSDT_15m_Aug-Sep_2025.csv")
    if csv_path.exists():
        df = robust_read_csv(csv_path)
        df["mint"] = "GLOBAL_SOL"
        return df

    raise FileNotFoundError(
        "Neither new_candles_15m.parquet nor SOLUSDT_15m_Aug-Sep_2025.csv found; please supply price data."
    )


def load_markers(path: Path) -> pd.DataFrame:
    if path is None or not path.exists():
        return pd.DataFrame()
    debug(f"Loading trade markers from {path}")
    df = pd.read_parquet(path)
    if "timestamp" not in df.columns:
        debug("Marker file missing 'timestamp' column; ignoring markers")
        return pd.DataFrame()
    df = df.copy()
    df["timestamp"] = pd.to_datetime(df["timestamp"], utc=True)
    df["marker_type"] = df["marker_type"].str.lower()
    if "trade_index" in df.columns:
        df["trade_index"] = df["trade_index"].astype(int)
    else:
        debug("Marker file missing 'trade_index' column; ignoring markers")
        df = pd.DataFrame()
    return df


COINBASE_PRODUCT_DEFAULT = "SOL-USD"
COINBASE_PRODUCT_ALIASES: Dict[str, str] = {
    "GLOBAL_SOL": COINBASE_PRODUCT_DEFAULT,
    "SOL-USD": COINBASE_PRODUCT_DEFAULT,
}
COINBASE_GRANULARITY = 900  # 15-minute candles
COINBASE_CHUNK_LIMIT = 300
COINBASE_PADDING_CANDLES = 96  # 96 * 15m = 24 hours of context


def _resolve_coinbase_product(product: Optional[str]) -> Tuple[str, str]:
    """Return (alias, api_product) ensuring we respect known Coinbase aliases."""
    alias = ""
    if product is not None:
        alias = str(product).strip()
    if not alias:
        alias = COINBASE_PRODUCT_DEFAULT
    key = alias.upper()
    api_product = COINBASE_PRODUCT_ALIASES.get(key, alias)
    return alias, api_product


def _as_utc_datetime(value: Any) -> datetime:
    ts = pd.Timestamp(value)
    if ts.tzinfo is None:
        ts = ts.tz_localize("UTC")
    else:
        ts = ts.tz_convert("UTC")
    return ts.to_pydatetime()


def fetch_coinbase_history(
    product: str,
    start_ts: Any,
    end_ts: Any,
    granularity: int = COINBASE_GRANULARITY,
    timeout: int = 10,
) -> pd.DataFrame:
    alias, api_product = _resolve_coinbase_product(product)
    start_dt = _as_utc_datetime(start_ts)
    end_dt = _as_utc_datetime(end_ts)
    if start_dt >= end_dt:
        raise ValueError("start_ts must be earlier than end_ts for Coinbase download")

    max_span = timedelta(seconds=granularity * COINBASE_CHUNK_LIMIT)
    url = f"https://api.exchange.coinbase.com/products/{api_product}/candles"
    record_map: Dict[int, Dict[str, Any]] = {}

    current_start = start_dt
    while current_start < end_dt:
        current_end = min(end_dt, current_start + max_span)
        if current_end <= current_start:
            current_end = current_start + timedelta(seconds=granularity)
            if current_end > end_dt:
                current_end = end_dt
        params = {
            "granularity": granularity,
            "start": current_start.isoformat(),
            "end": current_end.isoformat(),
        }
        resp = requests.get(url, params=params, timeout=timeout)
        if resp.status_code != 200:
            raise RuntimeError(
                f"Coinbase API returned {resp.status_code} for {alias} (resolved {api_product}) "
                f"{current_start.isoformat()}→{current_end.isoformat()}: {resp.text}"
            )
        payload = resp.json()
        if not isinstance(payload, list):
            raise RuntimeError(f"Unexpected payload from Coinbase for {product}: {payload}")
        if not payload:
            current_start = current_end
            continue
        payload.sort(key=lambda row: row[0])
        for row in payload:
            if len(row) < 6:
                continue
            epoch = int(row[0])
            candle_ts = datetime.fromtimestamp(epoch, tz=timezone.utc)
            if candle_ts < start_dt or candle_ts > end_dt:
                continue
            low, high, open_, close, volume = map(float, row[1:6])
            record_map[epoch] = {
                "timestamp": candle_ts,
                "open": open_,
                "high": high,
                "low": low,
                "close": close,
                "volume": volume,
            }
        current_start = current_end

    if not record_map:
        raise RuntimeError(
            f"Coinbase returned no candles for {alias} during {start_dt.isoformat()}→{end_dt.isoformat()}"
        )

    rows = [record_map[epoch] for epoch in sorted(record_map.keys())]
    df = pd.DataFrame(rows)
    df["mint"] = alias
    return df


def ensure_price_covers_markers(
    price_df: pd.DataFrame,
    markers_df: pd.DataFrame,
    granularity: int = COINBASE_GRANULARITY,
) -> pd.DataFrame:
    if markers_df.empty:
        return price_df

    base = price_df.copy()
    base["timestamp"] = pd.to_datetime(base["timestamp"], utc=True)
    if "mint" not in base.columns:
        base["mint"] = COINBASE_PRODUCT_DEFAULT

    markers = markers_df.copy()
    markers["timestamp"] = pd.to_datetime(markers["timestamp"], utc=True)
    padding = pd.Timedelta(seconds=granularity * COINBASE_PADDING_CANDLES)

    frames: List[pd.DataFrame] = [base]
    available_min = base["timestamp"].min() if not base.empty else None
    available_max = base["timestamp"].max() if not base.empty else None

    for mint in markers["mint"].dropna().unique():
        product = str(mint) if isinstance(mint, str) and mint else COINBASE_PRODUCT_DEFAULT
        subset = markers[markers["mint"] == mint]
        need_start = subset["timestamp"].min() - padding
        need_end = subset["timestamp"].max() + padding

        has_coverage = False
        if available_min is not None and available_max is not None:
            if available_min <= need_start and available_max >= need_end:
                has_coverage = True

        existing = base[base["mint"] == product]
        if not existing.empty:
            existing_min = existing["timestamp"].min()
            existing_max = existing["timestamp"].max()
            if existing_min <= need_start and existing_max >= need_end:
                has_coverage = True

        if has_coverage:
            continue

        debug(
            f"Extending price data for {product}: requesting Coinbase candles "
            f"{need_start.isoformat()} → {need_end.isoformat()}"
        )
        fetched = fetch_coinbase_history(product, need_start, need_end, granularity=granularity)
        frames.append(fetched)

    combined = pd.concat(frames, ignore_index=True)
    combined = (
        combined.sort_values(["timestamp", "mint"])
        .drop_duplicates(subset=["timestamp", "mint"])
        .reset_index(drop=True)
    )
    return combined

def true_range(high, low, prev_close):
    a = high - low
    b = (high - prev_close).abs()
    c = (low - prev_close).abs()
    return pd.concat([a, b, c], axis=1).max(axis=1)

def ema(series, span):
    return series.ewm(span=span, adjust=False).mean()

def rsi(close, length=14):
    delta = close.diff()
    gain = delta.clip(lower=0)
    loss = -delta.clip(upper=0)
    avg_gain = ema(gain, length)
    avg_loss = ema(loss, length)
    rs = avg_gain / (avg_loss.replace(0, np.nan))
    return 100 - (100 / (1 + rs))

def stoch_osc(high, low, close, k=14, d=3):
    lowest = low.rolling(k, min_periods=1).min()
    highest = high.rolling(k, min_periods=1).max()
    k_percent = 100 * (close - lowest) / (highest - lowest).replace(0, np.nan)
    d_percent = k_percent.rolling(d, min_periods=1).mean()
    return k_percent, d_percent

def williams_r(high, low, close, length=14):
    highest = high.rolling(length, min_periods=1).max()
    lowest = low.rolling(length, min_periods=1).min()
    return -100 * (highest - close) / (highest - lowest).replace(0, np.nan)

def macd(close, fast=12, slow=26, signal=9):
    fast_ema = ema(close, fast)
    slow_ema = ema(close, slow)
    macd_line = fast_ema - slow_ema
    signal_line = ema(macd_line, signal)
    hist = macd_line - signal_line
    return macd_line, signal_line, hist

def adx(high, low, close, length=14):
    up_move = high.diff()
    down_move = -low.diff()
    plus_dm = np.where((up_move > down_move) & (up_move > 0), up_move, 0.0)
    minus_dm = np.where((down_move > up_move) & (down_move > 0), down_move, 0.0)
    plus_dm = pd.Series(plus_dm, index=high.index)
    minus_dm = pd.Series(minus_dm, index=high.index)
    tr = true_range(high, low, close.shift(1).fillna(close))
    atr = ema(tr, length)
    plus_di = 100 * ema(plus_dm, length) / atr.replace(0, np.nan)
    minus_di = 100 * ema(minus_dm, length) / atr.replace(0, np.nan)
    dx = (100 * (plus_di - minus_di).abs() / (plus_di + minus_di).replace(0, np.nan))
    return plus_di, minus_di, ema(dx, length)

def obv(close, volume):
    direction = np.sign(close.diff().fillna(0))
    return (direction * volume.fillna(0)).cumsum()

def mfi(high, low, close, volume, length=14):
    tp = (high + low + close) / 3.0
    rmf = tp * volume.fillna(0)
    pos_flow = np.where(tp > tp.shift(1), rmf, 0.0)
    neg_flow = np.where(tp < tp.shift(1), rmf, 0.0)
    pos_flow = pd.Series(pos_flow, index=close.index).rolling(length).sum()
    neg_flow = pd.Series(neg_flow, index=close.index).rolling(length).sum()
    mfr = pos_flow / neg_flow.replace(0, np.nan)
    return 100 - (100 / (1 + mfr))

def garman_klass_vol(ohlc, window=20):
    log_ho = np.log(ohlc["high"] / ohlc["open"]).replace([np.inf, -np.inf], np.nan)
    log_lo = np.log(ohlc["low"] / ohlc["open"]).replace([np.inf, -np.inf], np.nan)
    log_co = np.log(ohlc["close"] / ohlc["open"]).replace([np.inf, -np.inf], np.nan)
    rs = 0.5 * (log_ho - log_lo) ** 2 - (2 * np.log(2) - 1) * (log_co) ** 2
    return rs.rolling(window).sum().pow(0.5)

def heikin_ashi(df):
    ha_close = (df["open"] + df["high"] + df["low"] + df["close"]) / 4.0
    ha_open = ha_close.copy()
    ha_open.iloc[0] = (df["open"].iloc[0] + df["close"].iloc[0]) / 2.0
    for i in range(1, len(df)):
        ha_open.iloc[i] = (ha_open.iloc[i-1] + ha_close.iloc[i-1]) / 2.0
    ha_high = pd.concat([df["high"], ha_open, ha_close], axis=1).max(axis=1)
    ha_low = pd.concat([df["low"], ha_open, ha_close], axis=1).min(axis=1)
    return pd.DataFrame({"ha_open":ha_open, "ha_high":ha_high, "ha_low":ha_low, "ha_close":ha_close}, index=df.index)

def bollinger_bands(series, window=20, num_std=2.0):
    ma = series.rolling(window).mean()
    sd = series.rolling(window).std()
    upper = ma + num_std * sd
    lower = ma - num_std * sd
    z = (series - ma) / sd.replace(0, np.nan)
    return upper, ma, lower, z

def donchian_channels(high, low, window=20):
    upper = high.rolling(window).max()
    lower = low.rolling(window).min()
    return upper, (upper + lower) / 2.0, lower

def keltner_channels(close, tr, ema_len=20, mult=2.0):
    mid = ema(close, ema_len)
    atr = ema(tr, ema_len)
    return mid + mult * atr, mid, mid - mult * atr

def candle_components(df):
    o, h, l, c = df["open"], df["high"], df["low"], df["close"]
    body = (c - o).abs()
    rng = (h - l).replace(0, np.nan)
    upper_wick = (h - np.maximum(o, c))
    lower_wick = (np.minimum(o, c) - l)
    body_pct_of_range = (body / rng).fillna(0.0)
    upper_wick_pct = (upper_wick / rng).fillna(0.0)
    lower_wick_pct = (lower_wick / rng).fillna(0.0)
    direction = np.sign(c - o).fillna(0.0)
    return body, rng, upper_wick, lower_wick, body_pct_of_range, upper_wick_pct, lower_wick_pct, direction

def pattern_flags(df):
    o, h, l, c = df["open"], df["high"], df["low"], df["close"]
    body = (c - o).abs()
    rng = (h - l).replace(0, np.nan)
    prev_o, prev_c, prev_h, prev_l = o.shift(1), c.shift(1), h.shift(1), l.shift(1)
    prev_body = (prev_c - prev_o).abs()
    doji = (body / rng) < 0.1
    upper_wick = (h - np.maximum(o, c))
    lower_wick = (np.minimum(o, c) - l)
    hammer = (lower_wick > 2 * body) & (upper_wick <= body)
    shooting_star = (upper_wick > 2 * body) & (lower_wick <= body)
    bullish_engulf = (c > o) & (prev_c < prev_o) & (c >= prev_o) & (o <= prev_c)
    bearish_engulf = (c < o) & (prev_c > prev_o) & (c <= prev_o) & (o >= prev_c)
    inside = (h <= prev_h) & (l >= prev_l)
    outside = (h >= prev_h) & (l <= prev_l)
    return pd.DataFrame({
        "pat_doji": doji.astype(int),
        "pat_hammer": hammer.astype(int),
        "pat_shooting_star": shooting_star.astype(int),
        "pat_bullish_engulf": bullish_engulf.astype(int),
        "pat_bearish_engulf": bearish_engulf.astype(int),
        "pat_inside": inside.astype(int),
        "pat_outside": outside.astype(int),
    }, index=df.index)

def swing_breakouts(df, lookback=20):
    prior_max = df["high"].shift(1).rolling(lookback).max()
    prior_min = df["low"].shift(1).rolling(lookback).min()
    up = (df["close"] > prior_max).astype(int)
    down = (df["close"] < prior_min).astype(int)
    return up, down, prior_max, prior_min

def swing_failure_pattern(df, lookback=20):
    prior_max = df["high"].shift(1).rolling(lookback).max()
    prior_min = df["low"].shift(1).rolling(lookback).min()
    up_sfp = ((df["high"] > prior_max) & (df["close"] < prior_max)).astype(int)
    down_sfp = ((df["low"] < prior_min) & (df["close"] > prior_min)).astype(int)
    return up_sfp, down_sfp

def time_cyc_features(ts):
    dt = pd.to_datetime(ts, utc=True)
    minute_of_day = dt.dt.hour * 60 + dt.dt.minute
    minute_of_day_sin = np.sin(2 * np.pi * minute_of_day / (24 * 60))
    minute_of_day_cos = np.cos(2 * np.pi * minute_of_day / (24 * 60))
    dow = dt.dt.dayofweek
    dow_sin = np.sin(2 * np.pi * dow / 7.0)
    dow_cos = np.cos(2 * np.pi * dow / 7.0)
    return pd.DataFrame({
        "time_minute_of_day": minute_of_day,
        "time_dow": dow,
        "time_mod_sin": minute_of_day_sin,
        "time_mod_cos": minute_of_day_cos,
        "time_dow_sin": dow_sin,
        "time_dow_cos": dow_cos,
        "time_hour": dt.dt.hour.astype(int),
    })


def compute_filtered_sr_levels(
    high: np.ndarray,
    low: np.ndarray,
    close: np.ndarray,
    *,
    target_idx: Optional[int] = None,
    lookback: int = 5000,
    left_bars: int = 3,
    right_bars: int = 3,
    cluster_bars: int = 30,
    max_levels: int = 20,
    max_pct: float = 0.10,
) -> List[Dict[str, float]]:
    """Replicate the provided Pine pivot script to obtain clustered highs/lows near the last bar."""
    high_arr = np.asarray(high, dtype=np.float64)
    low_arr = np.asarray(low, dtype=np.float64)
    close_arr = np.asarray(close, dtype=np.float64)
    n = len(high_arr)
    if n == 0:
        return []
    if target_idx is None:
        target_idx = n - 1
    if target_idx < 0 or target_idx >= n:
        return []

    pivot_high = np.full(n, np.nan, dtype=np.float64)
    pivot_low = np.full(n, np.nan, dtype=np.float64)
    for idx in range(left_bars, n - right_bars):
        if np.all(np.isfinite(high_arr[idx - left_bars : idx + right_bars + 1])):
            center = high_arr[idx]
            left_slice = high_arr[idx - left_bars : idx]
            right_slice = high_arr[idx + 1 : idx + right_bars + 1]
            if center > left_slice.max() and center > right_slice.max():
                pivot_high[idx] = center
        if np.all(np.isfinite(low_arr[idx - left_bars : idx + right_bars + 1])):
            center = low_arr[idx]
            left_slice = low_arr[idx - left_bars : idx]
            right_slice = low_arr[idx + 1 : idx + right_bars + 1]
            if center < left_slice.min() and center < right_slice.min():
                pivot_low[idx] = center

    pivot_high_idx = np.where(np.isfinite(pivot_high))[0]
    pivot_high_px = pivot_high[pivot_high_idx]
    pivot_low_idx = np.where(np.isfinite(pivot_low))[0]
    pivot_low_px = pivot_low[pivot_low_idx]

    close_price = float(close_arr[target_idx])
    if not math.isfinite(close_price) or close_price <= 0:
        return []

    max_offset = min(lookback - 1, max(0, target_idx - 1))
    window_start = max(0, target_idx - max_offset)
    hi_lo = bisect_left(pivot_high_idx, window_start)
    hi_hi = bisect_right(pivot_high_idx, target_idx)
    lo_lo = bisect_left(pivot_low_idx, window_start)
    lo_hi = bisect_right(pivot_low_idx, target_idx)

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

    levels: List[Dict[str, float]] = []
    for idx, price in zip(kept_hi_idx, kept_hi_px):
        levels.append({"start_idx": int(idx), "price": float(price), "side": "res"})
    for idx, price in zip(kept_lo_idx, kept_lo_px):
        levels.append({"start_idx": int(idx), "price": float(price), "side": "sup"})
    return sorted(levels, key=lambda x: x["start_idx"])

def engineer_features(df, cfg=None):
    if cfg is None:
        cfg = {}
    ema_windows = cfg.get("ema_windows", [5, 10, 20, 50])
    roc_windows = cfg.get("roc_windows", [1, 3, 6, 12, 24, 48])
    atr_windows = cfg.get("atr_windows", [14, 50])
    bb_window = cfg.get("bb_window", 20)
    don_window = cfg.get("donchian_window", 20)
    kel_mult = cfg.get("keltner_mult", 2.0)
    adx_len = cfg.get("adx_len", 14)

    feat = pd.DataFrame(index=df.index)
    meta = {}

    body, rng, uw, lw, body_pct, uw_pct, lw_pct, direction = candle_components(df)
    feat["price_close"] = df["close"]
    feat["price_open"] = df["open"]
    feat["price_high"] = df["high"]
    feat["price_low"] = df["low"]
    feat["vol_volume"] = df["volume"].fillna(0.0)
    feat["cndl_body"] = body
    feat["cndl_range"] = rng
    feat["cndl_upper_wick"] = uw
    feat["cndl_lower_wick"] = lw
    feat["cndl_body_pct_of_range"] = body_pct
    feat["cndl_upper_wick_pct"] = uw_pct
    feat["cndl_lower_wick_pct"] = lw_pct
    feat["cndl_direction"] = direction

    for w in roc_windows:
        feat[f"ret_log_{w}"] = np.log(df["close"] / df["close"].shift(w))

    tr = true_range(df["high"], df["low"], df["close"].shift(1).fillna(df["close"]))
    feat["vol_tr"] = tr
    for w in atr_windows:
        feat[f"vol_atr_{w}"] = ema(tr, w)

    for w in ema_windows:
        ema_w = ema(df["close"], w)
        feat[f"ema_{w}"] = ema_w
        feat[f"ema_dev_{w}"] = (df["close"] - ema_w) / ema_w.replace(0, np.nan)

    bb_u, bb_m, bb_l, z = bollinger_bands(df["close"], window=bb_window, num_std=2.0)
    feat[f"bb_mid_{bb_window}"] = bb_m
    feat[f"bb_up_{bb_window}"] = bb_u
    feat[f"bb_lo_{bb_window}"] = bb_l
    feat[f"bb_z_{bb_window}"] = z

    d_u, d_m, d_l = donchian_channels(df["high"], df["low"], don_window)
    feat[f"don_up_{don_window}"] = d_u
    feat[f"don_mid_{don_window}"] = d_m
    feat[f"don_lo_{don_window}"] = d_l
    feat[f"don_pos_{don_window}"] = (df["close"] - d_l) / (d_u - d_l).replace(0, np.nan)

    kel_u, kel_m, kel_l = keltner_channels(df["close"], tr, ema_len=20, mult=kel_mult)
    feat["kel_mid_20"] = kel_m
    feat["kel_up_20"] = kel_u
    feat["kel_lo_20"] = kel_l

    feat["mom_rsi_14"] = rsi(df["close"], 14)
    k_perc, d_perc = stoch_osc(df["high"], df["low"], df["close"], k=14, d=3)
    feat["mom_stoch_k_14"] = k_perc
    feat["mom_stoch_d_3"] = d_perc
    feat["mom_wr_14"] = williams_r(df["high"], df["low"], df["close"], 14)
    macd_line, macd_sig, macd_hist = macd(df["close"])
    feat["mom_macd"] = macd_line
    feat["mom_macd_signal"] = macd_sig
    feat["mom_macd_hist"] = macd_hist

    pdi, mdi, adx_val = adx(df["high"], df["low"], df["close"], length=adx_len)
    feat["trend_plus_di"] = pdi
    feat["trend_minus_di"] = mdi
    feat["trend_adx"] = adx_val

    has_volume = df["volume"].notna().any()
    if has_volume:
        feat["vol_sma_20"] = df["volume"].rolling(20).mean()
        feat["vol_z_20"] = (df["volume"] - feat["vol_sma_20"]) / df["volume"].rolling(20).std().replace(0, np.nan)
        feat["vol_obv"] = obv(df["close"], df["volume"])
        try:
            feat["vol_mfi_14"] = mfi(df["high"], df["low"], df["close"], df["volume"], 14)
        except Exception:
            feat["vol_mfi_14"] = np.nan
    else:
        feat["vol_sma_20"] = np.nan
        feat["vol_z_20"] = np.nan
        feat["vol_obv"] = np.nan
        feat["vol_mfi_14"] = np.nan

    gv = garman_klass_vol(df[["open","high","low","close"]], window=20)
    feat["vol_garman_klass_20"] = gv
    feat["vol_realized_20"] = df["close"].pct_change().rolling(20).std()

    feat = pd.concat([feat, pattern_flags(df)], axis=1)

    up_bo, dn_bo, prior_max, prior_min = swing_breakouts(df, lookback=don_window)
    feat[f"setup_breakout_up_{don_window}"] = up_bo
    feat[f"setup_breakout_dn_{don_window}"] = dn_bo
    feat[f"setup_breakout_ref_hi_{don_window}"] = prior_max
    feat[f"setup_breakout_ref_lo_{don_window}"] = prior_min

    up_sfp, dn_sfp = swing_failure_pattern(df, lookback=don_window)
    feat[f"setup_sfp_up_{don_window}"] = up_sfp
    feat[f"setup_sfp_dn_{don_window}"] = dn_sfp

    ha = heikin_ashi(df)
    feat = pd.concat([feat, ha], axis=1)
    feat["ha_dir"] = np.sign(ha["ha_close"] - ha["ha_open"]).fillna(0.0)

    feat["pos_vs_bb_mid"] = (df["close"] - bb_m) / bb_m.replace(0, np.nan)
    feat["pos_vs_kelt_mid"] = (df["close"] - kel_m) / kel_m.replace(0, np.nan)
    feat["pos_vs_ema20"] = (df["close"] - feat["ema_20"]) / feat["ema_20"].replace(0, np.nan)

    feat = pd.concat([feat, time_cyc_features(df["timestamp"])], axis=1)

    for k in [1, 4, 12, 48]:
        feat[f"target_fwd_logret_{k}"] = np.log(df["close"].shift(-k) / df["close"])
    feat = feat.replace([np.inf, -np.inf], np.nan)
    return feat

def plot_candles(ax, ts, o, h, l, c, width=0.6):
    x = np.arange(len(ts))
    ax.vlines(x, l, h, linewidth=1, color="#4d4d4d", alpha=0.65)
    for i in range(len(ts)):
        rect_y = min(o[i], c[i])
        rect_h = abs(c[i] - o[i])
        color = "#2ca02c" if c[i] >= o[i] else "#d62728"
        rect = Rectangle(
            (x[i] - width / 2.0, rect_y),
            width,
            rect_h if rect_h > 0 else 1e-9,
            linewidth=0.5,
            edgecolor="#1f1f1f",
            facecolor=color,
            alpha=0.9,
        )
        ax.add_patch(rect)
    ax.set_xlim(-1, len(ts))
    ax.set_xticks(x[::max(1, len(ts)//6)])
    ax.set_xticklabels([pd.to_datetime(t).strftime("%m-%d %H:%M") for t in ts[::max(1, len(ts)//6)]])
    ax.set_xlabel("Time (UTC)")
    ax.set_ylabel("Price")
    ax.grid(alpha=0.2, linestyle="--", linewidth=0.5)

def ensure_dir(path):
    if not os.path.exists(path):
        os.makedirs(path, exist_ok=True)

@dataclass
class BarRecord:
    timestamp: object
    open: float
    high: float
    low: float
    close: float
    volume: float
    ema20: float
    ema50: float
    bb_up: float
    bb_mid: float
    bb_lo: float
    don_up: float
    don_lo: float
    breakout_up: int
    breakout_dn: int
    sfp_up: int
    sfp_dn: int
    trend_adx: float
    trend_plus_di: float
    trend_minus_di: float
    rsi: float
    macd: float
    macd_signal: float
    macd_hist: float
    obv: float
    recent_low_price: float = math.nan
    recent_low_distance_pct: float = math.nan
    recent_low_age: float = math.nan
    support_price: float = math.nan
    resistance_price: float = math.nan
    support_dist_pct: float = math.nan
    resistance_dist_pct: float = math.nan
    linfit_close_60: float = math.nan
    dir_vol_ratio_60: float = math.nan
    markers: List[Tuple[int, str]] = field(default_factory=list)

class FeatureChart:
    def __init__(
        self,
        records,
        legend_lines,
        trade_segments=None,
        trade_index_list=None,
        sr_levels=None,
        view_sets=None,
    ):
        self.legend_lines = list(legend_lines or [])
        self.view_sets = view_sets or []
        self.view_total = max(1, len(self.view_sets) or 1)
        self.current_view_idx = 0
        self.view_name = ""
        base_records = records or []
        base_segments = trade_segments or []
        base_sr_levels = sr_levels or []
        base_trade_indices = list(trade_index_list) if trade_index_list else None
        if self.view_sets:
            base = self.view_sets[self.current_view_idx]
            base_records = base.get("records", base_records)
            base_segments = base.get("trade_segments", base_segments)
            base_sr_levels = base.get("sr_levels", base_sr_levels)
            base_trade_indices = base.get("trade_index_list") or base.get("trade_indices") or base_trade_indices
            self.view_name = base.get("name", f"view{self.current_view_idx + 1}")
        if not self.view_name:
            self.view_name = "default"
        self.mode = "candles"
        self.w, self.h = 1680, 1040
        self.left, self.right = 70, 70
        self.top = 60
        self.bottom_margin = 170
        self.volume_height = 140
        self.price_bottom = self.h - self.bottom_margin - self.volume_height
        self.volume_top = self.price_bottom + 30
        self.volume_bottom = self.volume_top + self.volume_height
        self.idx0 = 0
        self.bars = 0
        self.dragging = False
        self.drag_start_px = 0
        self.drag_start_idx0 = 0
        self.font = None
        self.small = None
        self.legend_font = None
        self.help_font = None
        self.single_trade_mode = False
        self.show_overlay = True
        self.overlay_fields = [
            {"field": "ema20", "color": (31, 119, 180), "label": "EMA20", "mode": "price"},
            {"field": "ema50", "color": (255, 127, 14), "label": "EMA50", "mode": "price"},
            {"field": "bb_up", "color": (148, 103, 189), "label": "Bollinger Upper", "mode": "price"},
            {"field": "bb_mid", "color": (197, 176, 213), "label": "Bollinger Middle", "mode": "price"},
            {"field": "bb_lo", "color": (127, 127, 127), "label": "Bollinger Lower", "mode": "price"},
            {"field": "don_up", "color": (140, 86, 75), "label": "Donchian Upper", "mode": "price"},
            {"field": "don_lo", "color": (188, 189, 34), "label": "Donchian Lower", "mode": "price"},
            {"field": "linfit_close_60", "color": (255, 255, 255), "label": "Linear Fit 60", "mode": "price"},
            {"field": "dir_vol_ratio_60", "color": (0, 200, 200), "label": "Dir Vol Ratio 60", "mode": "ratio"},
        ]
        self.overlay_active = {item["field"]: True for item in self.overlay_fields}
        self.overlay_key_map: Dict[str, str] = {}
        for idx, item in enumerate(self.overlay_fields, start=1):
            key = str(idx)
            self.overlay_key_map[key] = item["field"]
            self.legend_lines.append(f"{key}: toggle {item['label']}")
        self.legend_lines.append("LL markers: blue=buy low, orange=sell low")
        self.legend_lines.append("Support/Res markers: teal=nearest support, magenta=nearest resistance")
        self.legend_lines.append("SR lines: dashed blue = clustered highs, dashed purple = clustered lows")
        if self.view_sets:
            self.legend_lines.append("M: cycle marker sets")
        self.show_low_markers = True
        self.show_sr_markers = True
        self.show_sr_lines = True
        self._apply_view_state(base_records, base_segments, base_trade_indices, base_sr_levels)

    def _current_trade_index(self) -> Optional[int]:
        if not self.trade_indices:
            return None
        self.current_trade_ptr %= len(self.trade_indices)
        return self.trade_indices[self.current_trade_ptr]

    def _compute_trade_indices(self, records, trade_segments) -> List[int]:
        segment_indices = {seg.get("trade_index") for seg in trade_segments if seg.get("trade_index") is not None}
        marker_indices = {
            trade_idx
            for rec in records
            for trade_idx, _ in rec.markers
            if trade_idx is not None
        }
        return sorted((segment_indices | marker_indices))

    def _apply_view_state(self, records, trade_segments, trade_index_list, sr_levels) -> None:
        self.records = records or []
        self.trade_segments = trade_segments or []
        self.sr_levels = sr_levels or []
        if trade_index_list:
            self.trade_indices = list(trade_index_list)
        else:
            self.trade_indices = self._compute_trade_indices(self.records, self.trade_segments)
        span = len(self.records)
        self.bars = min(260, max(60, span)) if span else 0
        self.idx0 = max(0, span - self.bars)
        self.current_trade_ptr = 0

    def _caption_text(self) -> str:
        suffix = f" [{self.view_name}]" if self.view_name else ""
        return f"Feature Chart Explorer - {self.mode}{suffix}"

    def _switch_view(self, delta: int) -> None:
        if not self.view_sets:
            return
        self.current_view_idx = (self.current_view_idx + delta) % len(self.view_sets)
        view = self.view_sets[self.current_view_idx]
        self.view_name = view.get("name", f"view{self.current_view_idx + 1}")
        records = view.get("records", [])
        trade_segments = view.get("trade_segments", [])
        sr_levels = view.get("sr_levels", [])
        trade_indices = view.get("trade_index_list") or view.get("trade_indices")
        self._apply_view_state(records, trade_segments, trade_indices, sr_levels)

    def _compute_sr_levels(self, i0: int, i1: int):
        if not self.sr_levels:
            return []
        return [lvl for lvl in self.sr_levels if lvl.get("start_idx", 0) < i1]

    def _nudge_trade(self, delta: int) -> None:
        if not self.trade_indices:
            return
        self.current_trade_ptr = (self.current_trade_ptr + delta) % len(self.trade_indices)
        self._center_on_trade()

    def _center_on_trade(self) -> None:
        trade_idx = self._current_trade_index()
        if trade_idx is None:
            return
        segment = next(
            (
                seg
                for seg in self.trade_segments
                if seg.get("trade_index") == trade_idx
            ),
            None,
        )
        if segment is None:
            return
        start_idx = segment.get("start_idx")
        end_idx = segment.get("end_idx")
        if start_idx is None or end_idx is None:
            return
        center = (start_idx + end_idx) // 2
        span = max(1, self.bars)
        self.idx0 = max(0, min(center - span // 2, len(self.records) - span))

    def run(self):
        import pygame

        pygame.init()
        try:
            screen = pygame.display.set_mode((self.w, self.h), pygame.RESIZABLE)
        except pygame.error as exc:
            pygame.quit()
            raise RuntimeError(f"Unable to initialise pygame display: {exc}") from exc

        pygame.display.set_caption(self._caption_text())
        self.font = pygame.font.SysFont("consolas,menlo,monospace", 18)
        self.small = pygame.font.SysFont("consolas,menlo,monospace", 14)
        self.legend_font = pygame.font.Font(None, 20)
        self.help_font = pygame.font.Font(None, 18)
        clock = pygame.time.Clock()
        help_base = "Scroll: zoom  |  Drag: pan  |  Left/Right: pan or cycle trade  |  L: line/candles  |  S: single trade  |  O: all overlays  |  1-9: toggle overlays  |  Z: toggle lows  |  X: toggle support/resistance  |  R: reset  |  Esc: quit"

        running = True
        while running:
            help_text = help_base
            if self.view_total > 1:
                help_text += f"  |  Set {self.current_view_idx + 1}/{self.view_total}: {self.view_name or 'default'} (M to cycle)"
            for ev in pygame.event.get():
                if ev.type == pygame.QUIT:
                    running = False
                elif ev.type == pygame.KEYDOWN:
                    if ev.key == pygame.K_ESCAPE:
                        running = False
                    elif ev.key == pygame.K_LEFT:
                        if self.single_trade_mode and self.trade_indices:
                            self._nudge_trade(-1)
                        else:
                            self.idx0 = max(0, self.idx0 - max(5, self.bars // 10))
                    elif ev.key == pygame.K_RIGHT:
                        if self.single_trade_mode and self.trade_indices:
                            self._nudge_trade(1)
                        else:
                            self.idx0 = min(max(0, len(self.records) - 1), self.idx0 + max(5, self.bars // 10))
                    elif ev.key == pygame.K_l:
                        self.mode = "line" if self.mode == "candles" else "candles"
                        pygame.display.set_caption(self._caption_text())
                    elif ev.key == pygame.K_s:
                        if self.trade_indices:
                            self.single_trade_mode = not self.single_trade_mode
                            if self.single_trade_mode:
                                self.current_trade_ptr = min(self.current_trade_ptr, len(self.trade_indices) - 1)
                                self._center_on_trade()
                        else:
                            self.single_trade_mode = False
                    elif ev.key == pygame.K_o:
                        self.show_overlay = not self.show_overlay
                    elif ev.unicode and ev.unicode in self.overlay_key_map:
                        field = self.overlay_key_map[ev.unicode]
                        self.overlay_active[field] = not self.overlay_active.get(field, True)
                    elif ev.key == pygame.K_r:
                        self.idx0 = max(0, len(self.records) - self.bars)
                        self.bars = min(220, max(40, len(self.records)))
                    elif ev.key == pygame.K_z:
                        self.show_low_markers = not self.show_low_markers
                    elif ev.key == pygame.K_x:
                        self.show_sr_markers = not self.show_sr_markers
                    elif ev.key == pygame.K_m and len(self.view_sets) > 1:
                        self._switch_view(1)
                        pygame.display.set_caption(self._caption_text())
                elif ev.type == pygame.MOUSEBUTTONDOWN:
                    if ev.button == 1:
                        self.dragging = True
                        self.drag_start_px = ev.pos[0]
                        self.drag_start_idx0 = self.idx0
                    elif ev.button == 4:
                        self._zoom(ev.pos[0], 0.8)
                    elif ev.button == 5:
                        self._zoom(ev.pos[0], 1.0 / 0.8)
                elif ev.type == pygame.MOUSEBUTTONUP:
                    if ev.button == 1:
                        self.dragging = False
                elif ev.type == pygame.MOUSEMOTION and self.dragging:
                    self._pan_with_mouse(ev.pos[0])

            screen.fill((12, 12, 16))
            i0, i1 = self.visible_slice()
            lo, hi = self.price_range(i0, i1)
            self.draw_grid_axes(screen, i0, i1, lo, hi)
            if self.mode == "candles":
                self.draw_candles(screen, i0, i1, lo, hi)
            else:
                self.draw_close_line(screen, i0, i1, lo, hi)
            self.draw_indicator_overlays(screen, i0, i1, lo, hi)
            self.draw_markers(screen, i0, i1, lo, hi)
            self.draw_volume_panel(screen, i0, i1)
            self.draw_crosshair(screen, i0, i1, lo, hi, pygame.mouse.get_pos())
            self.draw_legend_box(screen)
            self.draw_header_footer(screen, i0, i1, help_text)

            pygame.display.flip()
            clock.tick(60)

        pygame.quit()

    def visible_slice(self):
        i0 = max(0, min(self.idx0, len(self.records) - 1))
        i1 = min(len(self.records), i0 + self.bars)
        if i0 == i1:
            i0 = max(0, i1 - 1)
        return i0, i1

    def price_range(self, i0, i1):
        lo = math.inf
        hi = -math.inf
        for rec in self.records[i0:i1]:
            lo = min(lo, rec.low)
            hi = max(hi, rec.high)
        if self.show_overlay:
            for rec in self.records[i0:i1]:
                for item in self.overlay_fields:
                    if item.get("mode", "price") == "ratio":
                        continue
                    field = item["field"]
                    if not self.overlay_active.get(field, True):
                        continue
                    val = getattr(rec, field)
                    if val is not None and math.isfinite(val):
                        lo = min(lo, val)
                        hi = max(hi, val)
        if not math.isfinite(lo) or not math.isfinite(hi):
            lo, hi = 0.0, 1.0
        if hi - lo < 1e-6:
            hi += 1.0
            lo -= 1.0
        pad = (hi - lo) * 0.05
        return lo - pad, hi + pad

    def draw_grid_axes(self, surf, i0, i1, lo, hi):
        import pygame

        grid_color = (40, 40, 50)
        width = self.w - self.left - self.right
        height = self.price_bottom - self.top
        for k in range(6):
            y = self.top + height * k / 5.0
            pygame.draw.line(surf, grid_color, (self.left, y), (self.w - self.right, y), 1)

        step = max(1, (i1 - i0) // 8)
        for idx in range(i0, i1, step):
            x = self._px_from_index(idx, i0, i1)
            lbl = self.records[idx].timestamp.strftime("%Y-%m-%d\n%H:%M")
            self._blit_center(surf, self.small, lbl, (x, self.price_bottom + 12), (180, 180, 200))
            pygame.draw.line(surf, grid_color, (x, self.top), (x, self.price_bottom), 1)

        for k in range(6):
            p = lo + (hi - lo) * k / 5.0
            y = self._py_from_price(p, lo, hi)
            text = f"{p:.4f}"
            self._blit_left(surf, self.small, text, (self.w - self.right + 8, y - 8), (200, 200, 220))

        pygame.draw.rect(surf, (70, 70, 90), (self.left, self.top, width, height), 1)

    def draw_candles(self, surf, i0, i1, lo, hi):
        import pygame

        width = max(1, int((self.w - self.left - self.right) / max(1, (i1 - i0)) * 0.7))
        # Persistent dashed SR lines computed with pivot clustering (similar to Pine example)
        if self.show_sr_lines:
            levels = self._compute_sr_levels(i0, i1)
            x_end = self.w - self.right
            for level in levels:
                y = self._py_from_price(level["price"], lo, hi)
                color = (70, 120, 255) if level["side"] == "res" else (170, 110, 240)
                x0 = self._px_from_index(level["start_idx"], i0, i1)
                for dash_x in np.arange(x0, x_end, 10):
                    pygame.draw.line(
                        surf,
                        color,
                        (dash_x, y),
                        (min(dash_x + 5, x_end), y),
                        width=2,
                    )

        for idx in range(i0, i1):
            rec = self.records[idx]
            if not all(math.isfinite(val) for val in (rec.open, rec.close, rec.high, rec.low)):
                continue
            x = int(self._px_from_index(idx, i0, i1))
            y_o = int(self._py_from_price(rec.open, lo, hi))
            y_c = int(self._py_from_price(rec.close, lo, hi))
            y_h = int(self._py_from_price(rec.high, lo, hi))
            y_l = int(self._py_from_price(rec.low, lo, hi))
            col = (40, 200, 120) if rec.close >= rec.open else (220, 70, 80)
            pygame.draw.line(surf, col, (x, y_h), (x, y_l), 1)
            y1, y2 = sorted((y_o, y_c))
            if y2 - y1 < 1:
                pygame.draw.line(surf, col, (x - width // 2, y1), (x + width // 2, y1), 2)
            else:
                pygame.draw.rect(surf, col, (x - width // 2, y1, width, y2 - y1))

    def draw_close_line(self, surf, i0, i1, lo, hi):
        import pygame

        pts = []
        for idx in range(i0, i1):
            rec = self.records[idx]
            if not math.isfinite(rec.close):
                if len(pts) >= 2:
                    pygame.draw.lines(surf, (120, 200, 255), False, pts, 2)
                pts = []
                continue
            pts.append((self._px_from_index(idx, i0, i1), self._py_from_price(rec.close, lo, hi)))
        if len(pts) >= 2:
            pygame.draw.lines(surf, (120, 200, 255), False, pts, 2)

    def draw_indicator_overlays(self, surf, i0, i1, lo, hi):
        if not self.show_overlay:
            return
        for item in self.overlay_fields:
            field = item["field"]
            color = item["color"]
            if not self.overlay_active.get(field, True):
                continue
            raw_values = [getattr(rec, field) for rec in self.records]
            if item.get("mode", "price") == "ratio":
                span = hi - lo if math.isfinite(hi - lo) and hi > lo else 1.0
                scaled = []
                for val in raw_values:
                    if val is None:
                        scaled.append(math.nan)
                        continue
                    try:
                        v = float(val)
                    except (TypeError, ValueError):
                        scaled.append(math.nan)
                        continue
                    if not math.isfinite(v):
                        scaled.append(math.nan)
                        continue
                    scaled.append(lo + v * span)
                values = scaled
            else:
                values = raw_values
            self._draw_indicator_line(surf, values, i0, i1, lo, hi, color, 1)

    def draw_markers(self, surf, i0, i1, lo, hi):
        import pygame

        current_trade = self._current_trade_index() if self.single_trade_mode else None
        allowed_trades = {current_trade} if current_trade is not None else None

        if self.single_trade_mode and current_trade is not None:
            highlight = next(
                (
                    seg
                    for seg in self.trade_segments
                    if seg.get("trade_index") == current_trade
                ),
                None,
            )
            span_indices: Optional[Tuple[int, int]] = None
            if highlight is not None:
                start_idx = highlight.get("start_idx")
                end_idx = highlight.get("end_idx")
                if start_idx is not None and end_idx is not None:
                    span_indices = (start_idx, end_idx)
            if span_indices is None:
                indices = [
                    idx
                    for idx, rec in enumerate(self.records)
                    if any(trade_idx == current_trade for trade_idx, _ in rec.markers)
                ]
                if indices:
                    span_indices = (min(indices), max(indices))
            if span_indices is not None:
                start_idx, end_idx = span_indices
                if end_idx >= i0 and start_idx < i1:
                    left_px = self._px_from_index(max(start_idx, i0), i0, i1)
                    right_px = self._px_from_index(min(end_idx, i1 - 1), i0, i1)
                    width = max(2, int(right_px - left_px))
                    height = int(self.price_bottom - self.top)
                    overlay = pygame.Surface((width, height), pygame.SRCALPHA)
                    overlay.fill((70, 160, 210, 50))
                    surf.blit(overlay, (int(left_px), int(self.top)))

        span = hi - lo if math.isfinite(hi - lo) else 1.0
        base_offset = span * 0.01 if span > 0 else 0.01
        for seg in self.trade_segments:
            trade_idx = seg.get("trade_index")
            if allowed_trades is not None and trade_idx not in allowed_trades:
                continue
            start_idx = seg.get("start_idx")
            end_idx = seg.get("end_idx")
            if start_idx is None or end_idx is None:
                continue
            if end_idx < i0 or start_idx >= i1:
                continue
            offset_level = seg.get("offset_level", 0)
            offset_price = offset_level * base_offset
            color = pygame.Color(seg.get("color", "#8dd3c7"))
            start_clamped = max(start_idx, i0)
            end_clamped = min(end_idx, i1 - 1)
            x1 = self._px_from_index(start_clamped, i0, i1)
            x2 = self._px_from_index(end_clamped, i0, i1)
            y1 = self._py_from_price(seg.get("start_price", lo) + offset_price, lo, hi)
            y2 = self._py_from_price(seg.get("end_price", lo) + offset_price, lo, hi)
            pygame.draw.line(surf, color, (int(x1), int(y1)), (int(x2), int(y2)), 2)

        for idx in range(i0, i1):
            rec = self.records[idx]
            x = self._px_from_index(idx, i0, i1)
            close_y = self._py_from_price(rec.close, lo, hi)
            high_y = self._py_from_price(rec.high, lo, hi)
            low_y = self._py_from_price(rec.low, lo, hi)
            radius = 6
            if self.show_overlay and rec.breakout_up:
                pygame.draw.circle(surf, (44, 160, 44), (int(x), int(close_y)), radius)
                pygame.draw.circle(surf, (15, 41, 16), (int(x), int(close_y)), radius, 1)
            if self.show_overlay and rec.breakout_dn:
                pygame.draw.circle(surf, (214, 39, 40), (int(x), int(close_y)), radius)
                pygame.draw.circle(surf, (57, 17, 17), (int(x), int(close_y)), radius, 1)
            if self.show_overlay and rec.sfp_up:
                pts = [
                    (int(x), int(high_y) - 12),
                    (int(x) - 8, int(high_y)),
                    (int(x) + 8, int(high_y)),
                ]
                pygame.draw.polygon(surf, (23, 190, 207), pts)
                pygame.draw.polygon(surf, (11, 58, 64), pts, 1)
        if self.show_overlay and rec.sfp_dn:
            pts = [
                (int(x), int(low_y) + 12),
                (int(x) - 8, int(low_y)),
                (int(x) + 8, int(low_y)),
            ]
            pygame.draw.polygon(surf, (255, 152, 150), pts)
            pygame.draw.polygon(surf, (87, 33, 31), pts, 1)
        buy_markers = [m for m in rec.markers if m[1] == "buy" and (allowed_trades is None or m[0] in allowed_trades)]
        sell_markers = [m for m in rec.markers if m[1] == "sell" and (allowed_trades is None or m[0] in allowed_trades)]
        if buy_markers:
            pts = [
                (int(x), int(low_y) + 22),
                (int(x) - 7, int(low_y) + 4),
                (int(x) + 7, int(low_y) + 4),
            ]
            pygame.draw.polygon(surf, (60, 200, 120), pts)
            pygame.draw.polygon(surf, (18, 60, 36), pts, 1)
            if self.show_low_markers and math.isfinite(rec.recent_low_price):
                low_ref_y = self._py_from_price(rec.recent_low_price, lo, hi)
                self._draw_low_marker(surf, x, low_ref_y, (40, 120, 255), "LL")
            if self.show_sr_markers:
                if math.isfinite(rec.support_price):
                    supp_y = self._py_from_price(rec.support_price, lo, hi)
                    self._draw_sr_marker(surf, x, supp_y, (10, 190, 190), "SUP")
                if math.isfinite(rec.resistance_price):
                    res_y = self._py_from_price(rec.resistance_price, lo, hi)
                    self._draw_sr_marker(surf, x, res_y, (220, 120, 220), "RES")
        if sell_markers:
            pts = [
                (int(x), int(high_y) - 22),
                (int(x) - 7, int(high_y) - 4),
                (int(x) + 7, int(high_y) - 4),
            ]
            pygame.draw.polygon(surf, (220, 90, 90), pts)
            pygame.draw.polygon(surf, (70, 28, 28), pts, 1)
            if self.show_low_markers and math.isfinite(rec.recent_low_price):
                low_ref_y = self._py_from_price(rec.recent_low_price, lo, hi)
                self._draw_low_marker(surf, x, low_ref_y, (240, 140, 60), "LL")
            if self.show_sr_markers:
                if math.isfinite(rec.support_price):
                    supp_y = self._py_from_price(rec.support_price, lo, hi)
                    self._draw_sr_marker(surf, x, supp_y, (10, 190, 190), "SUP")
                if math.isfinite(rec.resistance_price):
                    res_y = self._py_from_price(rec.resistance_price, lo, hi)
                    self._draw_sr_marker(surf, x, res_y, (220, 120, 220), "RES")

    def draw_volume_panel(self, surf, i0, i1):
        import pygame

        if not self.show_overlay:
            return
        area_left = self.left
        area_right = self.w - self.right
        bg_rect = pygame.Rect(
            area_left,
            self.volume_top,
            area_right - area_left,
            self.volume_bottom - self.volume_top,
        )
        pygame.draw.rect(surf, (15, 15, 20), bg_rect)
        pygame.draw.rect(surf, (60, 60, 80), bg_rect, 1)

        max_vol = 0.0
        volumes = []
        for rec in self.records[i0:i1]:
            vol = rec.volume if math.isfinite(rec.volume) else 0.0
            volumes.append(vol)
            max_vol = max(max_vol, vol)
        max_vol = max_vol or 1.0

        width = max(1, int((self.w - self.left - self.right) / max(1, (i1 - i0)) * 0.6))
        for offset, vol in enumerate(volumes):
            idx = i0 + offset
            x = int(self._px_from_index(idx, i0, i1))
            bar_h = int((vol / max_vol) * (self.volume_bottom - self.volume_top - 10))
            pygame.draw.rect(
                surf,
                (127, 127, 127),
                (x - width // 2, self.volume_bottom - bar_h, width, bar_h),
            )
        label = f"Volume (max={max_vol:.2f})"
        self._blit_left(surf, self.small, label, (self.left + 4, self.volume_top + 4), (190, 190, 210))

    def draw_crosshair(self, surf, i0, i1, lo, hi, mouse):
        import pygame

        mx, my = mouse
        if not (self.left <= mx <= self.w - self.right and self.top <= my <= self.price_bottom):
            return
        n = max(1, i1 - i0 - 1)
        rel = (mx - self.left) / max(1, (self.w - self.left - self.right))
        idx = i0 + int(round(rel * n))
        idx = max(i0, min(i1 - 1, idx))
        rec = self.records[idx]
        if not math.isfinite(rec.close):
            return
        x = int(self._px_from_index(idx, i0, i1))
        y = int(self._py_from_price(rec.close, lo, hi))

        pygame.draw.line(surf, (160, 160, 180), (x, self.top), (x, self.price_bottom), 1)
        pygame.draw.line(surf, (160, 160, 180), (self.left, y), (self.w - self.right, y), 1)

        info = "\n".join([
            rec.timestamp.strftime("%Y-%m-%d %H:%M UTC"),
            f"O {rec.open:.4f}  H {rec.high:.4f}",
            f"L {rec.low:.4f}  C {rec.close:.4f}",
            f"EMA20 {self._fmt(rec.ema20)}  EMA50 {self._fmt(rec.ema50)}",
            f"BB Up {self._fmt(rec.bb_up)}  BB Lo {self._fmt(rec.bb_lo)}",
            f"+DI {self._fmt(rec.trend_plus_di)}  -DI {self._fmt(rec.trend_minus_di)}  ADX {self._fmt(rec.trend_adx)}",
            f"RSI {self._fmt(rec.rsi)}  MACD {self._fmt(rec.macd)}  Sig {self._fmt(rec.macd_signal)}",
            f"Hist {self._fmt(rec.macd_hist)}  OBV {self._fmt(rec.obv)}",
            f"Breakout up {rec.breakout_up}  Breakout down {rec.breakout_dn}",
            f"SFP up {rec.sfp_up}  SFP down {rec.sfp_dn}",
            f"Support {self._fmt(rec.support_price)} ({self._fmt(rec.support_dist_pct)}%)  "
            f"Resistance {self._fmt(rec.resistance_price)} ({self._fmt(rec.resistance_dist_pct)}%)",
        ])
        box_x = self.left + 280
        box_y = self.volume_bottom + 20
        self._blit_box(surf, self.small, info, (box_x, box_y))

    def _draw_low_marker(self, surf, x, y, color, label):
        import pygame

        x = int(x)
        y = int(y)
        width = 26
        pygame.draw.line(surf, color, (x - width, y), (x + width, y), 3)
        pygame.draw.circle(surf, color, (x, y), 6, 2)
        pygame.draw.circle(surf, color, (x, y), 3)
        text = self.small.render(label, True, color)
        surf.blit(text, (x + 10, y - 12))

    def _draw_sr_marker(self, surf, x, y, color, label):
        import pygame

        x = int(x)
        y = int(y)
        width = 30
        pygame.draw.line(surf, color, (x - width, y), (x + width, y), 2)
        pygame.draw.circle(surf, color, (x, y), 5, 1)
        text = self.small.render(label, True, color)
        surf.blit(text, (x + 8, y - 10))

    def draw_legend_box(self, surf):
        if not self.legend_lines:
            return
        padding = 8
        line_height = self.legend_font.get_height() + 2
        text_lines = [f"- {line}" for line in self.legend_lines]
        max_width = max(self.legend_font.size(line)[0] for line in text_lines) if text_lines else 0
        box_w = max_width + padding * 2
        box_h = line_height * len(text_lines) + padding * 2
        x = self.left + 10
        y = self.volume_bottom + 20
        import pygame
        rect = pygame.Rect(x, y, box_w, box_h)
        pygame.draw.rect(surf, (20, 24, 32), rect)
        pygame.draw.rect(surf, (90, 90, 120), rect, 1)
        for i, line in enumerate(text_lines):
            text_surface = self.legend_font.render(line, True, (210, 210, 220))
            surf.blit(text_surface, (x + padding, y + padding + i * line_height))

    def draw_header_footer(self, surf, i0, i1, help_text):
        left_ts = self.records[i0].timestamp.strftime("%Y-%m-%d %H:%M")
        right_ts = self.records[i1 - 1].timestamp.strftime("%Y-%m-%d %H:%M")
        overlays_state = "ON" if self.show_overlay else "OFF"
        if self.single_trade_mode and self.trade_indices:
            trade_idx = self._current_trade_index()
            trade_info = f"Single trade: {trade_idx} ({self.current_trade_ptr + 1}/{len(self.trade_indices)})"
        elif self.trade_indices:
            trade_info = f"Trades tracked: {len(self.trade_indices)}"
        else:
            trade_info = "Trades tracked: 0"
        view_info = f"Set:{self.view_name or 'default'} ({self.current_view_idx + 1}/{self.view_total})"
        header = (
            f"Feature Chart Explorer  [{self.mode}]  {view_info}  Bars:{self.bars}  Range:{left_ts} -> {right_ts}  "
            f"Overlays:{overlays_state}  {trade_info}"
        )
        self._blit_left(surf, self.font, header, (10, 10), (235, 235, 245))
        self._blit_left(surf, self.help_font, help_text, (self.left, self.h - 36), (180, 180, 200))

    def _draw_indicator_line(self, surf, values, i0, i1, lo, hi, color, width):
        import pygame

        pts = []
        for idx in range(i0, i1):
            val = values[idx]
            if val is None or not math.isfinite(val):
                if len(pts) >= 2:
                    pygame.draw.lines(surf, color, False, pts, width)
                pts = []
                continue
            pts.append((self._px_from_index(idx, i0, i1), self._py_from_price(val, lo, hi)))
        if len(pts) >= 2:
            pygame.draw.lines(surf, color, False, pts, width)

    def _px_from_index(self, idx, i0, i1):
        n = max(1, i1 - i0 - 1)
        return self.left + (idx - i0) * (self.w - self.left - self.right) / n

    def _py_from_price(self, price, lo, hi):
        area = self.price_bottom - self.top
        if hi == lo:
            return self.top + area / 2
        return self.top + (hi - price) * area / (hi - lo)

    def _pan_with_mouse(self, x_pos):
        if not self.dragging:
            return
        px_per_bar = (self.w - self.left - self.right) / max(1, self.bars)
        shift = int(round(-(x_pos - self.drag_start_px) / max(1e-6, px_per_bar)))
        new_idx0 = self.drag_start_idx0 + shift
        self.idx0 = max(0, min(new_idx0, max(0, len(self.records) - self.bars)))

    def _zoom(self, anchor_x, factor):
        old_bars = self.bars
        self.bars = int(max(20, min(len(self.records), self.bars * factor)))
        i0, i1 = self.visible_slice()
        rel = (anchor_x - self.left) / max(1, (self.w - self.left - self.right))
        span = max(1, i1 - i0)
        center = self.idx0 + int(rel * span)
        self.idx0 = max(0, min(center - self.bars // 2, max(0, len(self.records) - self.bars)))

    def _fmt(self, value):
        return f"{value:.4f}" if value is not None and math.isfinite(value) else "-"

    def _blit_center(self, surf, font, text, pos, color):
        import pygame

        lines = text.split("\n")
        for i, ln in enumerate(lines):
            rendered = font.render(ln, True, color)
            rect = rendered.get_rect(center=(pos[0], pos[1] + i * 14))
            surf.blit(rendered, rect)

    def _blit_left(self, surf, font, text, pos, color):
        rendered = font.render(text, True, color)
        surf.blit(rendered, pos)

    def _blit_box(self, surf, font, text, pos):
        import pygame

        lines = text.split("\n")
        w = max(font.size(ln)[0] for ln in lines) + 14
        h = len(lines) * 16 + 10
        x, y = pos
        if x + w > self.w - self.right:
            x = self.w - self.right - w
        max_y = self.h - 10
        if y + h > max_y:
            y = max_y - h
        rect = pygame.Rect(x, y, w, h)
        pygame.draw.rect(surf, (20, 22, 30), rect)
        pygame.draw.rect(surf, (90, 90, 120), rect, 1)
        for i, ln in enumerate(lines):
            rendered = font.render(ln, True, (230, 230, 240))
            surf.blit(rendered, (x + 7, y + 5 + i * 16))

def build_chart_entries(art_dir, corr_target_col):
    return [
        {
            "title": "Price with Overlays",
            "path": os.path.join(art_dir, "chart_price_overlays.png"),
            "legend": [
                "Candles show sentiment: green when close>=open, red when close<open (with wicks).",
                "Blue/Orange lines: EMA 20 & EMA 50 trend followers.",
                "Purple trio: Bollinger Bands (20, +/- 2 sigma) envelope.",
                "Brown/Yellow dashed lines: Donchian 20-channel highs/lows.",
                "Green dots / Red dots: breakout up/down vs prior 20-bar range.",
                "Cyan up-triangle / Pink down-triangle: swing failure up/down.",
                "Teal buy ▲ / Crimson sell ▼ markers sourced from trade_markers.parquet.",
            ],
        },
        {
            "title": "Volume",
            "path": os.path.join(art_dir, "chart_volume.png"),
            "legend": ["Grey bars: raw traded volume for each bar."],
        },
        {
            "title": "RSI (14)",
            "path": os.path.join(art_dir, "chart_rsi.png"),
            "legend": [
                "Blue line: RSI(14) momentum oscillator.",
                "Green dashed: oversold threshold at 30.",
                "Red dashed: overbought threshold at 70.",
            ],
        },
        {
            "title": "MACD",
            "path": os.path.join(art_dir, "chart_macd.png"),
            "legend": [
                "Blue line: MACD (12-26).",
                "Orange line: Signal (9).",
                "Cyan bars: MACD histogram relative to zero line.",
            ],
        },
        {
            "title": "ADX (+DI / -DI)",
            "path": os.path.join(art_dir, "chart_adx.png"),
            "legend": [
                "Purple line: ADX strength.",
                "Green line: +DI direction.",
                "Red line: -DI direction.",
            ],
        },
        {
            "title": "On-Balance Volume",
            "path": os.path.join(art_dir, "chart_obv.png"),
            "legend": ["Blue line: running OBV accumulation."],
        },
        {
            "title": f"Correlations vs {corr_target_col}",
            "path": os.path.join(art_dir, "chart_corr_vs_fwd_ret12.png"),
            "legend": [
                "Green bars: positive correlation with forward log return.",
                "Red bars: negative correlation with forward log return.",
                "Dashed vertical: zero correlation reference.",
            ],
        },
    ]

def launch_pygame_viewer(price_df, feature_df, legend_lines, marker_df=None, marker_views=None):
    if os.environ.get("ANALYZE_SKIP_PYGAME") == "1":
        print("Skipping interactive viewer because ANALYZE_SKIP_PYGAME=1.")
        return
    try:
        import pygame  # noqa: F401
    except ImportError:
        print("pygame is required for the interactive viewer. Install via 'pip install pygame'.")
        return

    headless = False
    if os.name != "nt":
        display = os.environ.get("DISPLAY")
        wayland = os.environ.get("WAYLAND_DISPLAY")
        sdl_driver = os.environ.get("SDL_VIDEODRIVER")
        headless = (not display and not wayland and sdl_driver != "dummy")
    if headless:
        print("Skipping interactive viewer because no graphical display was detected.")
        return

    view_defs = marker_views if marker_views else [
        {
            "name": "default",
            "price_df": price_df,
            "feature_df": feature_df,
            "marker_df": marker_df,
        }
    ]

    def to_float(val):
        try:
            fval = float(val)
            if math.isfinite(fval):
                return fval
        except (TypeError, ValueError):
            pass
        return math.nan

    def to_flag(val):
        try:
            return 1 if int(val) else 0
        except (TypeError, ValueError):
            return 0

    def build_view(view_def: Dict[str, Any]) -> Optional[Dict[str, Any]]:
        p_df = view_def.get("price_df")
        f_df = view_def.get("feature_df")
        m_df = view_def.get("marker_df")
        name = view_def.get("name", "default")
        if p_df is None or f_df is None or p_df.empty or f_df.empty:
            return None
        p_df = p_df.reset_index(drop=True)
        f_df = f_df.reset_index(drop=True)
        try:
            sr_levels = compute_filtered_sr_levels(
                p_df["high"].to_numpy(),
                p_df["low"].to_numpy(),
                p_df["close"].to_numpy(),
            )
            debug(f"Computed {len(sr_levels)} clustered SR levels for viewer ({name})")
        except Exception as exc:  # noqa: BLE001
            debug(f"Failed to compute SR levels for {name}: {exc}")
            sr_levels = []

        marker_entries: Dict[object, List[Any]] = {}
        trade_index_list: List[int] = []
        if m_df is not None and not m_df.empty:
            markers = m_df.copy()
            trade_index_list = sorted(markers["trade_index"].astype(int).unique().tolist())
            for row in markers.itertuples():
                ts = row.timestamp.to_pydatetime()
                marker_entries.setdefault(ts, []).append(row)
            debug(f"Viewer initialised with {len(p_df)} candles and {len(trade_index_list)} trades ({name})")

        records: List[BarRecord] = []
        trade_points: Dict[int, Dict[str, Tuple[int, float]]] = {}

        for idx in range(min(len(p_df), len(f_df))):
            base = p_df.iloc[idx]
            feat = f_df.iloc[idx]
            ts = base["timestamp"]
            if isinstance(ts, pd.Timestamp):
                ts = ts.to_pydatetime()
            else:
                ts = pd.to_datetime(ts, utc=True).to_pydatetime()
            entries = marker_entries.get(ts, [])
            marker_list = [(entry.trade_index, entry.marker_type) for entry in entries]
            records.append(BarRecord(
                timestamp=ts,
                open=to_float(base.get("open")),
                high=to_float(base.get("high")),
                low=to_float(base.get("low")),
                close=to_float(base.get("close")),
                volume=to_float(base.get("volume")),
                ema20=to_float(feat.get("ema_20")),
                ema50=to_float(feat.get("ema_50")),
                bb_up=to_float(feat.get("bb_up_20")),
                bb_mid=to_float(feat.get("bb_mid_20")),
                bb_lo=to_float(feat.get("bb_lo_20")),
                don_up=to_float(feat.get("don_up_20")),
                don_lo=to_float(feat.get("don_lo_20")),
                breakout_up=to_flag(feat.get("setup_breakout_up_20")),
                breakout_dn=to_flag(feat.get("setup_breakout_dn_20")),
                sfp_up=to_flag(feat.get("setup_sfp_up_20")),
                sfp_dn=to_flag(feat.get("setup_sfp_dn_20")),
                trend_adx=to_float(feat.get("trend_adx")),
                trend_plus_di=to_float(feat.get("trend_plus_di")),
                trend_minus_di=to_float(feat.get("trend_minus_di")),
                rsi=to_float(feat.get("mom_rsi_14")),
                macd=to_float(feat.get("mom_macd")),
                macd_signal=to_float(feat.get("mom_macd_signal")),
                macd_hist=to_float(feat.get("mom_macd_hist")),
                obv=to_float(feat.get("vol_obv")),
                recent_low_price=to_float(base.get("recent_low_price_raw")),
                recent_low_distance_pct=to_float(base.get("recent_low_distance_pct")),
                recent_low_age=to_float(base.get("recent_low_age")),
                support_price=to_float(base.get("support_price_raw")),
                resistance_price=to_float(base.get("resistance_price_raw")),
                support_dist_pct=to_float(base.get("support_dist_pct")),
                resistance_dist_pct=to_float(base.get("resistance_dist_pct")),
                linfit_close_60=to_float(base.get("linfit_close_60_raw", base.get("linfit_close_60"))),
                dir_vol_ratio_60=to_float(base.get("dir_vol_ratio_60_raw", base.get("dir_vol_ratio_60"))),
                markers=marker_list,
            ))
            price_value = to_float(base.get("close"))
            for entry in entries:
                trade_rec = trade_points.setdefault(entry.trade_index, {})
                if entry.marker_type == "buy":
                    trade_rec["buy"] = (idx, price_value)
                elif entry.marker_type == "sell":
                    trade_rec["sell"] = (idx, price_value)

        if not records:
            return None

        trade_segments: List[Dict[str, Any]] = []
        if trade_points:
            offset_tracker: Dict[Tuple[int, int], int] = {}
            for trade_index, points in trade_points.items():
                if "buy" not in points or "sell" not in points:
                    continue
                start_idx, start_price = points["buy"]
                end_idx, end_price = points["sell"]
                key = (start_idx, end_idx)
                level = offset_tracker.get(key, 0)
                offset_tracker[key] = level + 1
                trade_segments.append(
                    {
                        "start_idx": start_idx,
                        "end_idx": end_idx,
                        "start_price": start_price,
                        "end_price": end_price,
                        "color": trade_color(trade_index),
                        "offset_level": level,
                        "trade_index": trade_index,
                    }
                )

        return {
            "name": name,
            "records": records,
            "trade_segments": trade_segments,
            "trade_index_list": trade_index_list,
            "sr_levels": sr_levels,
        }

    view_sets: List[Dict[str, Any]] = []
    for view_def in view_defs:
        built = build_view(view_def)
        if built is not None:
            view_sets.append(built)

    if not view_sets:
        print("No data available for interactive viewer.")
        return

    try:
        chart = FeatureChart(
            view_sets[0]["records"],
            legend_lines,
            view_sets[0]["trade_segments"],
            view_sets[0].get("trade_index_list"),
            view_sets[0].get("sr_levels"),
            view_sets=view_sets,
        )
        chart.run()
    except RuntimeError as exc:
        print(str(exc))

# ---- Runner (edit below to use full data) ----
if __name__ == "__main__":
    DATA_PATH = "SOLUSDT_15m_Aug-Sep_2025.csv"
    USE_FULL_DATA = True
    SAMPLE_SIZE = 800
    PLOT_PRICE_BARS = 220
    MARKERS_BASE = Path("trade_markers.parquet")
    MARKER_CANDIDATES = [
        ("operating", MARKERS_BASE),
        ("profit_factor", MARKERS_BASE.with_name(f"{MARKERS_BASE.stem}_pf{MARKERS_BASE.suffix}")),
        ("balanced", MARKERS_BASE.with_name(f"{MARKERS_BASE.stem}_balanced{MARKERS_BASE.suffix}")),
    ]

    raw = load_price_data()
    raw["timestamp"] = pd.to_datetime(raw["timestamp"], utc=True)
    raw = raw.sort_values("timestamp").reset_index(drop=True)
    debug(
        f"Loaded {len(raw)} price rows spanning {raw['timestamp'].min()} → {raw['timestamp'].max()}"
    )

    marker_sets: List[Dict[str, Any]] = []
    combined_marker_frames: List[pd.DataFrame] = []
    for name, path in MARKER_CANDIDATES:
        df = load_markers(path)
        if df.empty:
            continue
        marker_sets.append({"name": name, "path": path, "df": df})
        combined_marker_frames.append(df.assign(marker_set=name))
        debug(
            f"Loaded {len(df)} marker points covering {df['trade_index'].nunique()} trades ({name}) from {path}"
        )

    combined_markers = (
        pd.concat(combined_marker_frames, ignore_index=True) if combined_marker_frames else pd.DataFrame()
    )
    if not combined_markers.empty:
        raw = ensure_price_covers_markers(raw, combined_markers)
        raw["timestamp"] = pd.to_datetime(raw["timestamp"], utc=True)
        raw = raw.sort_values("timestamp").reset_index(drop=True)
        marker_ts_min = combined_markers["timestamp"].min()
        marker_ts_max = combined_markers["timestamp"].max()
        raw = raw[
            (raw["timestamp"] >= marker_ts_min)
            & (raw["timestamp"] <= marker_ts_max)
        ].reset_index(drop=True)
        debug(f"Price coverage after extension: {raw['timestamp'].min()} → {raw['timestamp'].max()}")
        debug(f"Trimmed to marker range {marker_ts_min} → {marker_ts_max} ({len(raw)} rows)")
    else:
        debug("No trade markers found; using raw price span")

    if marker_sets:
        sample = raw.copy()
        debug("Using marker-bounded dataset for analysis")
    elif USE_FULL_DATA or len(raw) <= SAMPLE_SIZE:
        sample = raw.copy()
        debug("Using full dataset for analysis")
    else:
        start = max(0, len(raw)//3 - SAMPLE_SIZE//2)
        end = min(len(raw), start + SAMPLE_SIZE)
        sample = raw.iloc[start:end].copy()
        debug(f"Using window rows [{start}:{end}] for analysis")

    sample["timestamp"] = pd.to_datetime(sample["timestamp"], utc=True)
    primary_markers = marker_sets[0]["df"] if marker_sets else pd.DataFrame()
    if not primary_markers.empty:
        ts_min = sample["timestamp"].min()
        ts_max = sample["timestamp"].max()
        markers_for_sample = primary_markers[
            (primary_markers["timestamp"] >= ts_min)
            & (primary_markers["timestamp"] <= ts_max)
        ].copy()
        debug(
            f"Filtered markers to {len(markers_for_sample)} rows within sample range {ts_min} → {ts_max}"
        )
    else:
        markers_for_sample = pd.DataFrame()
        debug("No markers available within sample range")

    features = engineer_features(sample).reset_index(drop=True)
    if "timestamp" not in features.columns and "timestamp" in sample.columns:
        features["timestamp"] = pd.to_datetime(sample["timestamp"], utc=True).reset_index(drop=True)
    marker_views: List[Dict[str, Any]] = []
    if marker_sets:
        for marker_set in marker_sets:
            m_df = marker_set["df"]
            ts_min = m_df["timestamp"].min()
            ts_max = m_df["timestamp"].max()
            price_slice = sample[
                (sample["timestamp"] >= ts_min)
                & (sample["timestamp"] <= ts_max)
            ].reset_index(drop=True)
            feature_slice = features[
                (features["timestamp"] >= ts_min)
                & (features["timestamp"] <= ts_max)
            ].reset_index(drop=True)
            marker_views.append(
                {
                    "name": marker_set["name"],
                    "price_df": price_slice,
                    "feature_df": feature_slice,
                    "marker_df": m_df,
                }
            )
    else:
        marker_views.append(
            {
                "name": "all",
                "price_df": sample.reset_index(drop=True),
                "feature_df": features.reset_index(drop=True),
                "marker_df": pd.DataFrame(),
            }
        )

    ART_DIR = os.path.join(os.getcwd(), "artifacts")
    ensure_dir(ART_DIR)
    sample.to_csv(os.path.join(ART_DIR, "raw_sample.csv"), index=False)
    features.to_csv(os.path.join(ART_DIR, "features_sample.csv"), index=False)
    with open(os.path.join(ART_DIR, "feature_metadata.json"), "w") as f:
        json.dump({"note":"see code for full feature list and formulas"}, f, indent=2)

    # Plots
    def savefig(path):
        plt.tight_layout()
        plt.savefig(path, bbox_inches="tight")
        plt.close()

    plot_df = sample.tail(PLOT_PRICE_BARS).reset_index(drop=True)
    plot_feat = features.tail(PLOT_PRICE_BARS).reset_index(drop=True)

    fig, ax = plt.subplots(figsize=(14, 7))
    plot_candles(
        ax,
        plot_df["timestamp"].values,
        plot_df["open"].values,
        plot_df["high"].values,
        plot_df["low"].values,
        plot_df["close"].values,
    )
    ax.plot(plot_feat["ema_20"].values, linewidth=1.2, color="#1f77b4", label="EMA 20")
    ax.plot(plot_feat["ema_50"].values, linewidth=1.1, color="#ff7f0e", label="EMA 50")
    ax.plot(plot_feat["bb_up_20"].values, linewidth=1.0, color="#9467bd", label="Bollinger Upper (20, 2 sigma)")
    ax.plot(plot_feat["bb_mid_20"].values, linewidth=1.0, color="#c5b0d5", label="Bollinger Mid (20)")
    ax.plot(plot_feat["bb_lo_20"].values, linewidth=1.0, color="#7f7f7f", label="Bollinger Lower (20, 2 sigma)")
    ax.plot(plot_feat["don_up_20"].values, linewidth=1.0, linestyle="--", color="#8c564b", label="Donchian Upper (20)")
    ax.plot(plot_feat["don_lo_20"].values, linewidth=1.0, linestyle="--", color="#bcbd22", label="Donchian Lower (20)")
    x = np.arange(len(plot_df))
    bo_up = plot_feat["setup_breakout_up_20"].values
    bo_dn = plot_feat["setup_breakout_dn_20"].values
    sfp_up = plot_feat["setup_sfp_up_20"].values
    sfp_dn = plot_feat["setup_sfp_dn_20"].values
    buy_marker_idx: List[int] = []
    buy_marker_price: List[float] = []
    sell_marker_idx: List[int] = []
    sell_marker_price: List[float] = []
    trade_pairs: List[Tuple[int, float, int, float, str, int]] = []
    if not markers_for_sample.empty:
        ts_to_idx = {ts: idx for idx, ts in enumerate(plot_df["timestamp"])}
        trade_pts: Dict[int, Dict[str, Tuple[int, float]]] = {}
        for row in markers_for_sample.itertuples():
            idx_pt = ts_to_idx.get(row.timestamp)
            if idx_pt is None:
                continue
            price_val = float(plot_df.loc[idx_pt, "close"])
            if row.marker_type == "buy":
                buy_marker_idx.append(idx_pt)
                buy_marker_price.append(price_val)
            elif row.marker_type == "sell":
                sell_marker_idx.append(idx_pt)
                sell_marker_price.append(price_val)
            trade_entry = trade_pts.setdefault(row.trade_index, {})
            if row.marker_type == "buy":
                trade_entry["buy"] = (idx_pt, price_val)
            elif row.marker_type == "sell":
                trade_entry["sell"] = (idx_pt, price_val)
        offset_counts: Dict[Tuple[int, int], int] = {}
        for trade_index, pts in trade_pts.items():
            if "buy" not in pts or "sell" not in pts:
                continue
            start_idx, start_price = pts["buy"]
            end_idx, end_price = pts["sell"]
            key = (start_idx, end_idx)
            level = offset_counts.get(key, 0)
            offset_counts[key] = level + 1
            trade_pairs.append((start_idx, start_price, end_idx, end_price, trade_color(trade_index), level))
    ax.scatter(
        x[bo_up == 1],
        plot_df["close"].values[bo_up == 1],
        s=36,
        color="#2ca02c",
        edgecolors="#0f2910",
        linewidths=0.6,
        label="Breakout Up",
    )
    ax.scatter(
        x[bo_dn == 1],
        plot_df["close"].values[bo_dn == 1],
        s=36,
        color="#d62728",
        edgecolors="#391111",
        linewidths=0.6,
        label="Breakout Down",
    )
    ax.scatter(
        x[sfp_up == 1],
        plot_df["high"].values[sfp_up == 1],
        s=52,
        color="#17becf",
        marker="^",
        edgecolors="#0b3a40",
        linewidths=0.6,
        label="Swing Failure Up",
    )
    ax.scatter(
        x[sfp_dn == 1],
        plot_df["low"].values[sfp_dn == 1],
        s=52,
        color="#ff9896",
        marker="v",
        edgecolors="#57211f",
        linewidths=0.6,
        label="Swing Failure Down",
    )
    if buy_marker_idx:
        ax.scatter(
            buy_marker_idx,
            buy_marker_price,
            marker="^",
            s=70,
            color="#1abc9c",
            edgecolors="#0c4f3e",
            linewidths=0.7,
            label="Model Buy Marker",
        )
    if sell_marker_idx:
        ax.scatter(
            sell_marker_idx,
            sell_marker_price,
            marker="v",
            s=70,
            color="#e74c3c",
            edgecolors="#641313",
            linewidths=0.7,
            label="Model Sell Marker",
        )
    if trade_pairs:
        price_span = float(plot_df["high"].max() - plot_df["low"].min())
        base_offset = price_span * 0.01 if price_span > 0 else 0.01
        for start_idx, start_price, end_idx, end_price, color, level in trade_pairs:
            offset_price = level * base_offset
            ax.axvspan(start_idx, end_idx, color=color, alpha=0.08, linewidth=0)
            ax.plot(
                [start_idx, end_idx],
                [start_price + offset_price, end_price + offset_price],
                color=color,
                linewidth=1.4,
                linestyle="--",
                alpha=0.85,
            )
    if not markers_for_sample.empty:
        ts_to_idx = {ts: idx for idx, ts in enumerate(plot_df["timestamp"])}
        buy_idx, buy_price, sell_idx, sell_price = [], [], [], []
        for row in markers_for_sample.itertuples():
            idx = ts_to_idx.get(row.timestamp)
            if idx is None or idx >= len(plot_df):
                continue
            price = float(plot_df.loc[idx, "close"])
            if row.marker_type == "buy":
                buy_idx.append(idx)
                buy_price.append(price)
            elif row.marker_type == "sell":
                sell_idx.append(idx)
                sell_price.append(price)
        if buy_idx:
            ax.scatter(
                buy_idx,
                buy_price,
                marker="^",
                s=70,
                color="#1abc9c",
                edgecolors="#0c4f3e",
                linewidths=0.7,
                label="Model Buy Marker",
            )
        if sell_idx:
            ax.scatter(
                sell_idx,
                sell_price,
                marker="v",
                s=70,
                color="#e74c3c",
                edgecolors="#641313",
                linewidths=0.7,
                label="Model Sell Marker",
            )
    legend_handles = [
        Line2D([0], [0], color="#1f77b4", linewidth=1.2, label="EMA 20"),
        Line2D([0], [0], color="#ff7f0e", linewidth=1.1, label="EMA 50"),
        Line2D([0], [0], color="#9467bd", linewidth=1.0, label="Bollinger Upper (20, 2 sigma)"),
        Line2D([0], [0], color="#c5b0d5", linewidth=1.0, label="Bollinger Mid (20)"),
        Line2D([0], [0], color="#7f7f7f", linewidth=1.0, label="Bollinger Lower (20, 2 sigma)"),
        Line2D([0], [0], color="#8c564b", linewidth=1.0, linestyle="--", label="Donchian Upper (20)"),
        Line2D([0], [0], color="#bcbd22", linewidth=1.0, linestyle="--", label="Donchian Lower (20)"),
        Line2D([0], [0], marker="o", color="#2ca02c", linestyle="None", markerfacecolor="#2ca02c", markeredgecolor="#0f2910", label="Breakout Up"),
        Line2D([0], [0], marker="o", color="#d62728", linestyle="None", markerfacecolor="#d62728", markeredgecolor="#391111", label="Breakout Down"),
        Line2D([0], [0], marker="^", color="#17becf", linestyle="None", markerfacecolor="#17becf", markeredgecolor="#0b3a40", label="Swing Failure Up"),
        Line2D([0], [0], marker="v", color="#ff9896", linestyle="None", markerfacecolor="#ff9896", markeredgecolor="#57211f", label="Swing Failure Down"),
        Line2D([0], [0], marker="^", color="#1abc9c", linestyle="None", markerfacecolor="#1abc9c", markeredgecolor="#0c4f3e", label="Model Buy Marker"),
        Line2D([0], [0], marker="v", color="#e74c3c", linestyle="None", markerfacecolor="#e74c3c", markeredgecolor="#641313", label="Model Sell Marker"),
        Line2D([0], [0], color="#8dd3c7", linewidth=1.4, linestyle="--", label="Buy→Sell Connector"),
    ]
    ax.legend(handles=legend_handles, loc="upper left", fontsize=8, ncol=2, framealpha=0.85)
    ax.set_title("Price With Breakouts, SFPs, and Envelope Indicators")
    savefig(os.path.join(ART_DIR, "chart_price_overlays.png"))

    fig, ax = plt.subplots(figsize=(14, 3))
    ax.bar(
        np.arange(len(plot_df)),
        plot_df["volume"].fillna(0.0).values,
        label="Volume (raw)",
        color="#7f7f7f",
        alpha=0.8,
    )
    ax.set_title("Volume")
    ax.set_xlabel("Index")
    ax.set_ylabel("Volume")
    ax.grid(alpha=0.2, linestyle="--", linewidth=0.5)
    ax.legend(loc="upper left", fontsize=8)
    savefig(os.path.join(ART_DIR, "chart_volume.png"))

    fig, ax = plt.subplots(figsize=(14, 3))
    ax.plot(plot_feat["mom_rsi_14"].values, linewidth=1.1, color="#1f77b4", label="RSI(14)")
    ax.axhline(30, linestyle="--", linewidth=0.8, color="#2ca02c", label="Oversold (30)")
    ax.axhline(70, linestyle="--", linewidth=0.8, color="#d62728", label="Overbought (70)")
    ax.set_title("RSI(14)")
    ax.set_xlabel("Index")
    ax.set_ylabel("RSI")
    ax.set_ylim(0, 100)
    ax.grid(alpha=0.2, linestyle="--", linewidth=0.5)
    ax.legend(loc="upper left", fontsize=8)
    savefig(os.path.join(ART_DIR, "chart_rsi.png"))

    fig, ax = plt.subplots(figsize=(14, 3))
    ax.plot(plot_feat["mom_macd"].values, linewidth=1.1, color="#1f77b4", label="MACD Line")
    ax.plot(plot_feat["mom_macd_signal"].values, linewidth=1.0, color="#ff7f0e", label="Signal Line")
    ax.bar(
        np.arange(len(plot_feat)),
        plot_feat["mom_macd_hist"].values,
        color="#17becf",
        alpha=0.7,
        label="Histogram",
    )
    ax.set_title("MACD")
    ax.set_xlabel("Index")
    ax.set_ylabel("MACD / Signal / Hist")
    ax.axhline(0, color="#444444", linewidth=0.7, linestyle="--")
    ax.grid(alpha=0.2, linestyle="--", linewidth=0.5)
    ax.legend(loc="upper left", fontsize=8)
    savefig(os.path.join(ART_DIR, "chart_macd.png"))

    fig, ax = plt.subplots(figsize=(14, 3))
    ax.plot(plot_feat["trend_adx"].values, linewidth=1.1, color="#9467bd", label="ADX(14)")
    ax.plot(plot_feat["trend_plus_di"].values, linewidth=1.0, color="#2ca02c", label="+DI")
    ax.plot(plot_feat["trend_minus_di"].values, linewidth=1.0, color="#d62728", label="-DI")
    ax.set_title("ADX (+DI / -DI)")
    ax.set_xlabel("Index")
    ax.set_ylabel("Value")
    ax.grid(alpha=0.2, linestyle="--", linewidth=0.5)
    ax.legend(loc="upper left", fontsize=8)
    savefig(os.path.join(ART_DIR, "chart_adx.png"))

    fig, ax = plt.subplots(figsize=(14, 3))
    ax.plot(plot_feat["vol_obv"].values, linewidth=1.1, color="#1f77b4", label="On-Balance Volume")
    ax.set_title("On-Balance Volume")
    ax.set_xlabel("Index")
    ax.set_ylabel("OBV")
    ax.grid(alpha=0.2, linestyle="--", linewidth=0.5)
    ax.legend(loc="upper left", fontsize=8)
    savefig(os.path.join(ART_DIR, "chart_obv.png"))

    corr_target_col = "target_fwd_logret_12"
    corr = features.corr(numeric_only=True)[corr_target_col].sort_values(ascending=False)
    topN = 20
    corr_top = corr.dropna().head(topN).to_frame(name="corr").reset_index()
    fig, ax = plt.subplots(figsize=(12, 6))
    ax.barh(
        np.arange(len(corr_top)),
        corr_top["corr"].values,
        color=np.where(corr_top["corr"].values >= 0, "#2ca02c", "#d62728"),
        label=f"Pearson corr vs {corr_target_col}",
        alpha=0.8,
    )
    ax.set_yticks(np.arange(len(corr_top)))
    ax.set_yticklabels(corr_top["index"].values)
    ax.invert_yaxis()
    ax.set_title(f"Top {topN} correlations vs {corr_target_col}")
    ax.set_xlabel("Pearson correlation")
    ax.axvline(0.0, color="#444444", linestyle="--", linewidth=0.7)
    ax.grid(axis="x", alpha=0.2, linestyle="--", linewidth=0.5)
    ax.legend(loc="lower right", fontsize=8)
    savefig(os.path.join(ART_DIR, "chart_corr_vs_fwd_ret12.png"))

    chart_entries = build_chart_entries(ART_DIR, corr_target_col)
    with open(os.path.join(ART_DIR, "chart_keys.json"), "w") as f:
        json.dump(chart_entries, f, indent=2)
    price_legend = chart_entries[0]["legend"] if chart_entries else []
    launch_pygame_viewer(
        sample.reset_index(drop=True),
        features.reset_index(drop=True),
        price_legend,
        markers_for_sample,
        marker_views=marker_views,
    )
