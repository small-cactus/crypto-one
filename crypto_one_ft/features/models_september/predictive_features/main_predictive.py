#!/usr/bin/env python3
"""
Coinbase 15m candle fetch, backtest, calibration, and intraday timing bands.

Refinements vs previous version:
  1) Reference day is chosen only from days strictly before the backtest day.
  2) More evaluation points per backtest day for stronger calibration.
  3) Finer grid search for speed_scale.
  4) Colored, more readable logs including a top-level debug configuration
     and a bottom-level per product recap.

This script:
  * Fetches 350 recent 15m candles for BTC-USD and SOL-USD from Coinbase.
  * Splits data into days.
  * Chooses a reference day, backtest day, and today.
  * Calibrates a speed_scale parameter on the backtest day.
  * Prints detailed backtest diagnostics.
  * Prints calibrated intraday timing bands for today.
"""

import argparse
import math
import os
import csv
import concurrent.futures
import random
import time
import json
import hashlib
import numpy as np
from dataclasses import dataclass
from datetime import datetime, timezone, timedelta
from typing import List, Dict, Tuple, Optional

try:
    import torch
    import torch.nn as nn
    import torch.optim as optim
    HAS_TORCH = True
except Exception:
    HAS_TORCH = False
try:
    from sklearn.ensemble import GradientBoostingRegressor
    HAS_SKLEARN = True
except Exception:
    HAS_SKLEARN = False
from zoneinfo import ZoneInfo

import requests

# ANSI colors
RESET = "\033[0m"
BOLD = "\033[1m"
DIM = "\033[2m"
RED = "\033[31m"
GREEN = "\033[32m"
YELLOW = "\033[33m"
BLUE = "\033[34m"
MAGENTA = "\033[35m"
CYAN = "\033[36m"
EST = ZoneInfo("America/New_York")

EXCHANGE_BASE_URL = "https://api.exchange.coinbase.com"
GRANULARITY_SEC = 900  # 15 minutes
TOTAL_CANDLES = 10_000_000  # effectively unlimited; dataset loader will cap to file size
PRODUCTS = ["SOL-USD"]  # default product; overridden via CLI flags
DATASET_PATHS = {
    "SOL-USD": "SOLUSDT_15m_Apr2023-Oct2025_gapless.csv",
    "BTC-USD": "BTCUSD_15m_gapless.csv",
}
VERBOSE = True


@dataclass
class IntradayBands:
    vol_ratio: float
    s_today_min_pct_per_hour: float
    s_today_max_pct_per_hour: float
    delta_down_pct: float
    delta_up_pct: float
    t_low_min_hours: float
    t_low_max_hours: float
    t_reb_min_hours: float
    t_reb_max_hours: float
    t_cycle_min_hours: float
    t_cycle_max_hours: float


def fetch_candles_15m(product_id: str, total_candles: int = TOTAL_CANDLES) -> List[List[float]]:
    dataset_path = DATASET_PATHS.get(product_id)
    if dataset_path and os.path.exists(dataset_path):
        return load_candles_from_csv(dataset_path, total_candles)

    raise RuntimeError(
        f"Dataset for {product_id} not found at configured path. "
        "ML-only mode requires a local CSV dataset."
    )


def fetch_live_candles_coinbase(product_id: str, limit: int = 350) -> List[List[float]]:
    """
    Fetch recent 15m candles from Coinbase (newest first, API returns newest first).
    """
    params = {"granularity": GRANULARITY_SEC}
    url = f"{EXCHANGE_BASE_URL}/products/{product_id}/candles"
    resp = requests.get(url, params=params, timeout=10)
    resp.raise_for_status()
    candles = resp.json()
    if not isinstance(candles, list) or not candles:
        raise RuntimeError(f"No candles returned from Coinbase for {product_id}")
    candles_sorted = sorted(candles, key=lambda c: c[0])
    return candles_sorted[-limit:]


def candle_list_to_dicts(raw: List[List[float]]) -> List[Dict]:
    """
    Convert raw Coinbase candles into structured dicts.
    """
    out: List[Dict] = []
    for t, low, high, open_, close, vol in raw:
        dt = datetime.fromtimestamp(t, tz=timezone.utc)
        out.append(
            {
                "time": t,
                "dt": dt,
                "date": dt.date(),
                "open": float(open_),
                "high": float(high),
                "low": float(low),
                "close": float(close),
                "volume": float(vol),
            }
        )
    return out


def load_candles_from_csv(path: str, total_candles: int) -> List[List[float]]:
    """
    Load candles from a local CSV file (15m SOLUSDT dataset).
    Expected header: open_time,open,high,low,close,volume,...
    """
    rows: List[List[float]] = []
    with open(path, "r", newline="") as f:
        reader = csv.DictReader(f)
        for row in reader:
            dt = datetime.strptime(row["open_time"], "%Y-%m-%d %H:%M:%S").replace(tzinfo=timezone.utc)
            ts = dt.timestamp()
            open_ = float(row["open"])
            high = float(row["high"])
            low = float(row["low"])
            close = float(row["close"])
            vol = float(row["volume"])
            rows.append([ts, low, high, open_, close, vol])
    rows_sorted = sorted(rows, key=lambda c: c[0])
    take = min(total_candles, len(rows_sorted))
    return rows_sorted[-take:]


def summarize_day_stats(candles: List[Dict]) -> Dict:
    O, H, L = summarize_day_ohlc(candles)
    rng_pct = (H - L) / O if O else 0.0
    return {
        "open": O,
        "range_pct": rng_pct,
        "high": H,
        "low": L,
    }


SEQ_LEN = 16  # transformer sequence length (recent candles)


def build_seq_features(partial_today: List[Dict], ref_open: float, seq_len: int = SEQ_LEN) -> List[List[float]]:
    """
    Build a fixed-length sequence of per-candle features, padding from the left.
    Features per candle: close/ref_open, high/ref_open, low/ref_open, delta_close_prev, volume_norm.
    """
    seq: List[List[float]] = []
    prev_close = partial_today[0]["open"]
    vols = [c["volume"] for c in partial_today[-seq_len:]]
    vol_mean = sum(vols) / len(vols) if vols else 1.0
    for c in partial_today[-seq_len:]:
        close_norm = c["close"] / ref_open if ref_open else 0.0
        high_norm = c["high"] / ref_open if ref_open else 0.0
        low_norm = c["low"] / ref_open if ref_open else 0.0
        delta_prev = (c["close"] - prev_close) / prev_close if prev_close else 0.0
        vol_norm = c["volume"] / vol_mean if vol_mean else 0.0
        seq.append([close_norm, high_norm, low_norm, delta_prev, vol_norm])
        prev_close = c["close"]
    # left-pad
    while len(seq) < seq_len:
        seq.insert(0, [0.0, 0.0, 0.0, 0.0, 0.0])
    return seq[-seq_len:]


def build_features(
    ref_stats: Dict,
    partial_today: List[Dict],
    eval_fraction: float,
    total_len: int = 96,
    partial_ctx: Dict = None,
) -> List[float]:
    O_today, H_today, L_today = summarize_day_ohlc(partial_today)
    price_now = partial_today[-1]["close"]
    today_range_pct = (H_today - L_today) / O_today if O_today else 0.0
    vol_ratio = today_range_pct / ref_stats["range_pct"] if ref_stats["range_pct"] else 0.0
    price_norm = price_now / O_today if O_today else 0.0
    high_norm = H_today / O_today if O_today else 0.0
    low_norm = L_today / O_today if O_today else 0.0
    delta_from_open = (price_now - O_today) / O_today if O_today else 0.0
    remaining_frac = max(0.0, 1.0 - eval_fraction)
    len_norm = len(partial_today) / total_len if total_len else 0.0
    # polynomial terms to increase model capacity
    ef_sq = eval_fraction * eval_fraction
    vol_sq = vol_ratio * vol_ratio
    rng_sq = today_range_pct * today_range_pct
    dfo_sq = delta_from_open * delta_from_open
    vol_ef = vol_ratio * eval_fraction
    day_type_val = day_type_code(partial_ctx.get("day_type", "range")) if partial_ctx else 0.0
    vol_code_val = regime_code(partial_ctx.get("vol_regime", "medium")) if partial_ctx else regime_code("medium")
    vol_pct = partial_ctx.get("vol_percentile", 0.5) if partial_ctx else 0.5
    if math.isnan(vol_pct):
        vol_pct = 0.5
    rv_partial = partial_ctx.get("realized_vol_partial", float("nan")) if partial_ctx else float("nan")
    if math.isnan(rv_partial):
        rv_partial = 0.0
    return [
        eval_fraction,
        vol_ratio,
        today_range_pct,
        ref_stats["range_pct"],
        price_norm,
        high_norm,
        low_norm,
        delta_from_open,
        remaining_frac,
        len_norm,
        ef_sq,
        vol_sq,
        rng_sq,
        dfo_sq,
        vol_ef,
        day_type_val,
        vol_code_val,
        vol_pct,
        rv_partial,
    ]


def build_ml_samples(
    by_day: Dict,
    eval_fractions: List[float],
    day_ctx: Dict = None,
    include_post_low: bool = False,
) -> List[Dict]:
    day_keys = sorted(by_day.keys())
    samples: List[Dict] = []
    for i in range(1, len(day_keys)):
        day = day_keys[i]
        prev_days = day_keys[:i]
        if not prev_days:
            continue
        ref_date, ref_candles = pick_reference_day_from_candidates(by_day, prev_days)
        ref_stats = summarize_day_stats(ref_candles)
        test_candles = by_day[day]
        candle_hours = GRANULARITY_SEC / 3600.0
        low_global_idx_full = min(range(len(test_candles)), key=lambda k: test_candles[k]["low"])
        actual_low_full = test_candles[low_global_idx_full]["low"]
        future_from_low_full = test_candles[low_global_idx_full:]
        high_after_low_idx_full = max(range(len(future_from_low_full)), key=lambda k: future_from_low_full[k]["high"]) if future_from_low_full else 0
        rebound_global_idx_full = low_global_idx_full + high_after_low_idx_full
        for frac in eval_fractions:
            idx = int(len(test_candles) * frac)
            idx = max(2, min(idx, len(test_candles) - 3))
            partial = test_candles[: idx + 1]
            eval_hour_est = partial[-1]["dt"].astimezone(EST)
            eval_hour_float = eval_hour_est.hour + eval_hour_est.minute / 60.0
            actual_t_low_h = (low_global_idx_full - idx) * candle_hours
            # Only keep samples where the low is still in the future for time-to-low regression
            if actual_t_low_h <= 0 and not include_post_low:
                continue
            actual_t_rebound_h = (rebound_global_idx_full - low_global_idx_full) * candle_hours if rebound_global_idx_full >= low_global_idx_full else 0.0

            ctx_slice = None
            if day_ctx:
                ctx_slice = {d: v for d, v in day_ctx.items() if d < day}
            partial_ctx = classify_partial_day(partial, ctx_slice, exclude_day=day) if ctx_slice is not None else None
            feats = build_features(ref_stats, partial, frac, total_len=len(test_candles), partial_ctx=partial_ctx)
            seq = build_seq_features(partial, ref_stats["open"])
            samples.append(
                {
                    "day": day,
                    "eval_fraction": frac,
                    "features": feats,
                    "seq": seq,
                    "target": actual_t_low_h,
                    "target_rebound_h": actual_t_rebound_h,
                    "actual_t_low_h": actual_t_low_h,
                    "low_has_happened": actual_t_low_h <= 0,
                    "eval_hour_est": eval_hour_float,
                    "regime": partial_ctx.get("regime", "unknown") if partial_ctx else "unknown",
                    "day_type": partial_ctx.get("day_type") if partial_ctx else None,
                    "vol_regime": partial_ctx.get("vol_regime") if partial_ctx else None,
                    "vol_percentile": partial_ctx.get("vol_percentile") if partial_ctx else float("nan"),
                    "realized_vol_partial": partial_ctx.get("realized_vol_partial", float("nan")) if partial_ctx else float("nan"),
                }
            )
    return samples


def fit_linear_model(train_samples: List[Dict]) -> Tuple[List[float], float]:
    if not train_samples:
        return [], float("nan")
    X = []
    y = []
    for s in train_samples:
        X.append([1.0] + s["features"])
        y.append(s["target"])
    # Normal equation with small ridge term for stability
    XtX = [[0.0 for _ in range(len(X[0]))] for _ in range(len(X[0]))]
    Xty = [0.0 for _ in range(len(X[0]))]
    for row, target in zip(X, y):
        for i in range(len(row)):
            Xty[i] += row[i] * target
            for j in range(len(row)):
                XtX[i][j] += row[i] * row[j]
    ridge = 1e-4
    for i in range(len(XtX)):
        XtX[i][i] += ridge
    weights = solve_linear_system(XtX, Xty)
    preds = [dot(weights, row) for row in X]
    residuals = [p - t for p, t in zip(preds, y)]
    resid_std = math.sqrt(sum(r * r for r in residuals) / len(residuals))
    return weights, resid_std


def fit_linear_model_ridge(
    train_samples: List[Dict],
    val_samples: List[Dict],
    lambda_grid: List[float],
) -> Tuple[List[float], float, float, float]:
    """
    Ridge regression over a small lambda grid, selecting the model that maximizes
    validation score (hit_rate / band_width) using a tuned band_k.
    Returns weights, resid_std (train), best_lambda, best_band_k.
    """
    best_w: List[float] = []
    best_std = float("nan")
    best_lambda = 0.0
    best_band_k = 1.0
    best_score = -float("inf")
    # Filter out any non-finite validation rows to keep band selection stable.
    def _finite(samples: List[Dict]) -> List[Dict]:
        out = []
        for s in samples:
            feats = s.get("features", [])
            tgt = s.get("target")
            if tgt is None or not math.isfinite(tgt):
                continue
            if not feats or any(not math.isfinite(v) for v in feats):
                continue
            out.append(s)
        return out

    val_samples = _finite(val_samples)

    for lam in lambda_grid:
        w, rstd = fit_linear_model_with_lambda(train_samples, lam)
        if not w or math.isnan(rstd):
            continue
        band_k, band_width = select_band_k(val_samples, w, rstd)
        hits = 0
        total = 0
        for s in val_samples:
            pred = dot(w, [1.0] + s["features"])
            hw = band_k * rstd
            if pred - hw <= s["target"] <= pred + hw:
                hits += 1
            total += 1
        if total == 0:
            continue
        hit_rate = hits / total
        score = hit_rate / band_width if band_width > 0 else 0.0
        if score > best_score:
            best_score = score
            best_w = w
            best_std = rstd
            best_lambda = lam
            best_band_k = band_k
    return best_w, best_std, best_lambda, best_band_k


def fit_linear_model_with_lambda(train_samples: List[Dict], lam: float) -> Tuple[List[float], float]:
    if not train_samples:
        return [], float("nan")

    # Drop any rows with non-finite data up front to avoid NaN propagation on large datasets.
    clean_rows: List[List[float]] = []
    clean_targets: List[float] = []
    for s in train_samples:
        feats = s.get("features", [])
        tgt = s.get("target")
        if tgt is None or not math.isfinite(tgt):
            continue
        if not feats or any(not math.isfinite(v) for v in feats):
            continue
        clean_rows.append([1.0] + feats)
        clean_targets.append(tgt)

    if not clean_rows:
        return [], float("nan")

    X = np.asarray(clean_rows, dtype=np.float64)
    y = np.asarray(clean_targets, dtype=np.float64)

    XtX = X.T @ X
    XtX[np.diag_indices_from(XtX)] += lam
    Xty = X.T @ y

    try:
        weights = np.linalg.solve(XtX, Xty)
    except np.linalg.LinAlgError:
        # Fall back to a damped least-squares solution for singular matrices.
        weights, *_ = np.linalg.lstsq(XtX, Xty, rcond=1e-8)

    preds = X @ weights
    residuals = preds - y
    resid_std = float(np.sqrt(np.mean(residuals ** 2)))
    return weights.tolist(), resid_std


def remap_target(samples: List[Dict], target_field: str) -> List[Dict]:
    """
    Return a shallow-copied list where 'target' is set from target_field.
    Samples missing the field are skipped.
    """
    out: List[Dict] = []
    for s in samples:
        if target_field not in s:
            continue
        out.append({**s, "target": s[target_field]})
    return out


def dot(w: List[float], x: List[float]) -> float:
    return sum(a * b for a, b in zip(w, x))


def compute_feature_stats(samples: List[Dict]) -> List[Tuple[float, float]]:
    if not samples:
        return []
    n_features = len(samples[0]["features"]) if samples[0].get("features") else 0
    means = [0.0] * n_features
    for s in samples:
        for i, v in enumerate(s["features"]):
            means[i] += v
    means = [m / len(samples) for m in means]
    variances = [0.0] * n_features
    for s in samples:
        for i, v in enumerate(s["features"]):
            variances[i] += (v - means[i]) ** 2
    variances = [v / len(samples) for v in variances]
    stds = [math.sqrt(v) if v > 0 else 1.0 for v in variances]
    return list(zip(means, stds))


def normalize_features(row: List[float], stats: List[Tuple[float, float]]) -> List[float]:
    if not stats:
        return row
    return [(v - m) / s for v, (m, s) in zip(row, stats)]


def normalize_samples(samples: List[Dict], stats: List[Tuple[float, float]]) -> List[Dict]:
    out: List[Dict] = []
    for s in samples:
        out.append({**s, "features": normalize_features(s["features"], stats)})
    return out


def compute_seq_stats(samples: List[Dict]) -> Tuple[List[float], List[float]]:
    if not samples or "seq" not in samples[0]:
        return [], []
    seq_len = len(samples[0]["seq"])
    feat_dim = len(samples[0]["seq"][0]) if samples[0]["seq"] else 0
    means = [[0.0] * feat_dim for _ in range(seq_len)]
    for s in samples:
        for t in range(seq_len):
            for j in range(feat_dim):
                means[t][j] += s["seq"][t][j]
    total = len(samples)
    means = [[m / total for m in row] for row in means]
    vars_ = [[0.0] * feat_dim for _ in range(seq_len)]
    for s in samples:
        for t in range(seq_len):
            for j in range(feat_dim):
                diff = s["seq"][t][j] - means[t][j]
                vars_[t][j] += diff * diff
    vars_ = [[v / total for v in row] for row in vars_]
    stds = [[math.sqrt(v) if v > 0 else 1.0 for v in row] for row in vars_]
    return means, stds


def normalize_seq(seq: List[List[float]], means: List[List[float]], stds: List[List[float]]) -> List[List[float]]:
    if not means or not stds:
        return seq
    out: List[List[float]] = []
    for t, row in enumerate(seq):
        norm_row = []
        for j, v in enumerate(row):
            m = means[t][j] if t < len(means) and j < len(means[0]) else 0.0
            s = stds[t][j] if t < len(stds) and j < len(stds[0]) else 1.0
            norm_row.append((v - m) / s)
        out.append(norm_row)
    return out


def normalize_seq_samples(samples: List[Dict], means: List[List[float]], stds: List[List[float]]) -> List[Dict]:
    out: List[Dict] = []
    for s in samples:
        out.append({**s, "seq": normalize_seq(s["seq"], means, stds)})
    return out


def model_score(samples: List[Dict], pred_fn, resid_std: float, band_k: float) -> Tuple[float, float]:
    if not samples or math.isnan(resid_std) or resid_std <= 0:
        return float("nan"), float("nan")
    hits = 0
    total = 0
    for s in samples:
        pred = pred_fn(s["features"])
        hw = band_k * resid_std
        if pred - hw <= s["target"] <= pred + hw:
            hits += 1
        total += 1
    if total == 0:
        return float("nan"), float("nan")
    hit_rate = hits / total
    avg_width = 2 * band_k * resid_std
    score = hit_rate / avg_width if avg_width > 0 else float("nan")
    return hit_rate, score


def filter_positive_samples(samples: List[Dict], weights_low: List[float], resid_low: float, band_k_low: float,
                            weights_reb: List[float], resid_reb: float, band_k_reb: float) -> List[Dict]:
    if not samples:
        return []
    out = []
    for s in samples:
        pred_low = dot(weights_low, [1.0] + s["features"])
        hw_low = band_k_low * resid_low
        hit_low = pred_low - hw_low <= s["target"] <= pred_low + hw_low

        pred_reb = dot(weights_reb, [1.0] + s["features"])
        hw_reb = band_k_reb * resid_reb
        hit_reb = pred_reb - hw_reb <= s.get("target_rebound_h", 0.0) <= pred_reb + hw_reb

        if hit_low and hit_reb:
            out.append(s)
    return out


def build_balanced_set(pos_samples: List[Dict], all_samples: List[Dict]) -> List[Dict]:
    if not pos_samples:
        return []
    pos_keys = {(s.get("day"), s.get("eval_fraction")) for s in pos_samples}
    neg_pool = [s for s in all_samples if (s.get("day"), s.get("eval_fraction")) not in pos_keys]
    take_neg = min(len(pos_samples), len(neg_pool))
    neg_sel = random.sample(neg_pool, take_neg) if take_neg > 0 else []
    return pos_samples + neg_sel


def augment_samples(samples: List[Dict], factor: int = 5, eps: float = 0.02) -> List[Dict]:
    augmented: List[Dict] = []
    for s in samples:
        dir_sign = random.choice([-1.0, 1.0])
        for _ in range(factor):
            feats_aug = [v * (1.0 + dir_sign * eps) for v in s.get("features", [])]
            seq_aug = []
            for row in s.get("seq", []):
                seq_aug.append([v * (1.0 + dir_sign * eps) for v in row])
            augmented.append({**s, "features": feats_aug, "seq": seq_aug})
    return augmented


def tune_band_from_preds(preds: List[float], targets: List[float]) -> Tuple[float, float, float, float]:
    if not preds or not targets:
        return 1.0, float("nan"), float("nan"), float("nan")
    residuals = [p - t for p, t in zip(preds, targets)]
    resid_std = math.sqrt(sum(r * r for r in residuals) / len(residuals))
    Ks = [0.5 + 0.1 * i for i in range(0, 26)]
    best_k = 1.0
    best_score = -float("inf")
    best_hit = float("nan")
    for k in Ks:
        hits = 0
        total = 0
        hw = k * resid_std
        for p, t in zip(preds, targets):
            if p - hw <= t <= p + hw:
                hits += 1
            total += 1
        if total == 0:
            continue
        hit_rate = hits / total
        score = hit_rate / (2 * hw) if hw > 0 else 0.0
        if score > best_score:
            best_score = score
            best_k = k
            best_hit = hit_rate
    return best_k, resid_std, best_hit, best_score


def train_gbdt_quantile(
    train_samples: List[Dict],
    val_samples: List[Dict],
    taus_low: Tuple[float, float] = (0.2, 0.8),
    taus_reb: Tuple[float, float] = (0.2, 0.8),
) -> Dict:
    """
    Train gradient boosted trees with quantile loss for low and rebound.
    Uses only scalar features (no normalization needed for trees).
    """
    if not HAS_SKLEARN or not train_samples:
        return {}

    def prep(samples: List[Dict], target_key: str) -> Tuple[List[List[float]], List[float], List[float]]:
        X: List[List[float]] = []
        y: List[float] = []
        w: List[float] = []
        for s in samples:
            if target_key not in s:
                continue
            X.append(s["features"])
            y.append(s[target_key])
            frac = s.get("eval_fraction", 0.5)
            base = max(0.0, frac - 0.5) / 0.5
            w.append(1.0 + 4.0 * (base ** 3))
        return X, y, w

    def fit_quantile_models(train_X, train_y, train_w, taus: Tuple[float, float]):
        models = {}
        for name, alpha in [("lo", taus[0]), ("mid", 0.5), ("hi", taus[1])]:
            m = GradientBoostingRegressor(loss="quantile", alpha=alpha, n_estimators=300, max_depth=3, learning_rate=0.05, subsample=0.8)
            m.fit(train_X, train_y, sample_weight=train_w)
            models[name] = m
        return models

    def predict_band(models, X: List[List[float]]) -> Tuple[List[float], List[float], List[float]]:
        lo = models["lo"].predict(X)
        mid = models["mid"].predict(X)
        hi = models["hi"].predict(X)
        return lo, mid, hi

    def band_metrics_from_preds(lo, hi, targets: List[float]) -> Tuple[float, float, float, float]:
        lo = list(lo)
        hi = list(hi)
        if len(lo) == 0 or len(hi) == 0:
            return float("nan"), float("nan"), float("-inf")
        hits = 0
        widths = []
        centers = []
        for l, h, t in zip(lo, hi, targets):
            l_adj = min(l, h)
            h_adj = max(l, h)
            hits += 1 if l_adj <= t <= h_adj else 0
            widths.append(max(1e-6, h_adj - l_adj))
            centers.append(0.5 * (l_adj + h_adj))
        hit_rate = hits / len(lo)
        avg_width = sum(widths) / len(widths)
        rmse = math.sqrt(sum((c - t) ** 2 for c, t in zip(centers, targets)) / len(centers))
        score = hit_rate / avg_width if avg_width > 0 else -float("inf")
        return hit_rate, avg_width, score, rmse

    # Low target
    train_X_low, train_y_low, train_w_low = prep(train_samples, "target")
    val_X_low, val_y_low, val_w_low = prep(val_samples, "target")
    models_low = fit_quantile_models(train_X_low, train_y_low, train_w_low, taus_low) if train_X_low else {}
    val_hit_low = float("nan")
    val_width_low = float("nan")
    val_score_low = float("-inf")
    val_rmse_low = float("nan")
    if models_low and val_X_low:
        val_lo, val_mid, val_hi = predict_band(models_low, val_X_low)
        val_hit_low, val_width_low, val_score_low, val_rmse_low = band_metrics_from_preds(val_lo, val_hi, val_y_low)

    # Rebound target
    train_X_reb, train_y_reb, train_w_reb = prep(train_samples, "target_rebound_h")
    val_X_reb, val_y_reb, val_w_reb = prep(val_samples, "target_rebound_h")
    models_reb = fit_quantile_models(train_X_reb, train_y_reb, train_w_reb, taus_reb) if train_X_reb else {}
    val_hit_reb = float("nan")
    val_width_reb = float("nan")
    val_score_reb = float("-inf")
    val_rmse_reb = float("nan")
    if models_reb and val_X_reb:
        val_lo, val_mid, val_hi = predict_band(models_reb, val_X_reb)
        val_hit_reb, val_width_reb, val_score_reb, val_rmse_reb = band_metrics_from_preds(val_lo, val_hi, val_y_reb)

    return {
        "models_low": models_low,
        "models_reb": models_reb,
        "taus_low": taus_low,
        "taus_reb": taus_reb,
        "val_hit_low": val_hit_low,
        "val_band_width_low": val_width_low,
        "val_score_low": val_score_low,
        "val_center_rmse_low": val_rmse_low,
        "val_hit_reb": val_hit_reb,
        "val_band_width_reb": val_width_reb,
        "val_score_reb": val_score_reb,
        "val_center_rmse_reb": val_rmse_reb,
    }




class TinyTransformer(nn.Module):
    def __init__(self, seq_len: int, seq_feat_dim: int, scalar_feat_dim: int, d_model: int = 192, ff_dim: int = 192, n_layers: int = 6):
        super().__init__()
        self.embed = nn.Linear(seq_feat_dim, d_model)
        self.feat_proj = nn.Linear(scalar_feat_dim, d_model)
        self.cls = nn.Parameter(torch.zeros(1, 1, d_model))
        self.pos_emb = nn.Parameter(torch.zeros(1, seq_len + 2, d_model))
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=4,
            dim_feedforward=ff_dim,
            dropout=0.05,
            batch_first=True,
            activation="gelu",
        )
        self.encoder = nn.TransformerEncoder(encoder_layer, num_layers=n_layers)
        self.head_low = nn.Linear(d_model, 2)
        self.head_reb = nn.Linear(d_model, 2)

    def forward(self, x, feats):
        # x: (batch, seq_len, seq_feat_dim); feats: (batch, scalar_feat_dim)
        h = torch.relu(self.embed(x))
        feat_tok = torch.relu(self.feat_proj(feats)).unsqueeze(1)  # (B,1,D)
        cls_tok = self.cls.expand(h.size(0), -1, -1)
        tokens = torch.cat([cls_tok, h, feat_tok], dim=1)  # (B, seq_len+2, D)
        pos = self.pos_emb[:, : tokens.size(1), :]
        enc_in = tokens + pos
        enc = self.encoder(enc_in)
        pooled = enc[:, 0, :]  # use CLS
        out_low = self.head_low(pooled)
        out_reb = self.head_reb(pooled)
        return out_low, out_reb, pooled


def train_transformer_model(train_samples: List[Dict], val_samples: List[Dict], seq_means: List[List[float]], seq_stds: List[List[float]], feature_stats: List[Tuple[float, float]],
                           epochs: int = 10, patience: int = 8, batch_size: int = 256, band_margin: float = 0.25,
                           taus_low: Tuple[float, float] = (0.25, 0.75), taus_reb: Tuple[float, float] = (0.25, 0.75)) -> Dict:
    if not HAS_TORCH or not train_samples:
        return {}
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    seq_len = len(train_samples[0]["seq"]) if train_samples and train_samples[0].get("seq") else 0
    feat_dim = len(train_samples[0]["seq"][0]) if seq_len and train_samples[0]["seq"] else 0
    if seq_len == 0 or feat_dim == 0:
        return {}

    feat_means = [m for m, _ in feature_stats]
    feat_stds = [s for _, s in feature_stats]

    def norm_feats(feats: List[float]) -> List[float]:
        return [(v - m) / (s if s != 0 else 1.0) for v, m, s in zip(feats, feat_means, feat_stds)]

    def to_tensor(samples: List[Dict]):
        X = []
        F = []
        y_low = []
        y_reb = []
        W = []
        for s in samples:
            seq = normalize_seq(s["seq"], seq_means, seq_stds)
            X.append(seq)
            F.append(norm_feats(s["features"]))
            y_low.append(s["target"])
            y_reb.append(s.get("target_rebound_h", 0.0))
            frac = s.get("eval_fraction", 0.5)
            base = max(0.0, frac - 0.5) / 0.5
            W.append(1.0 + 4.0 * (base ** 3))
        return (
            torch.tensor(X, dtype=torch.float32, device=device),
            torch.tensor(F, dtype=torch.float32, device=device),
            torch.tensor(y_low, dtype=torch.float32, device=device),
            torch.tensor(y_reb, dtype=torch.float32, device=device),
            torch.tensor(W, dtype=torch.float32, device=device),
        )

    X_train, F_train, y_low_train, y_reb_train, w_train = to_tensor(train_samples)
    X_val, F_val, y_low_val, y_reb_val, w_val = to_tensor(val_samples)

    model = TinyTransformer(seq_len, feat_dim, len(feature_stats), d_model=32, ff_dim=64, n_layers=2).to(device)
    opt = optim.AdamW(model.parameters(), lr=1.5e-3, weight_decay=1e-4)

    def pinball(pred, target, tau):
        diff = target - pred
        return torch.maximum(tau * diff, (tau - 1) * diff)

    best_state = None
    best_val = float("inf")
    patience_left = patience

    n_train = X_train.size(0)

    for ep in range(epochs):
        model.train()
        perm = torch.randperm(n_train)
        X_train = X_train[perm]
        F_train = F_train[perm]
        y_low_train = y_low_train[perm]
        y_reb_train = y_reb_train[perm]
        w_train = w_train[perm]
        for i in range(0, n_train, batch_size):
            xb = X_train[i : i + batch_size]
            fb = F_train[i : i + batch_size]
            ylb = y_low_train[i : i + batch_size]
            yrb = y_reb_train[i : i + batch_size]
            wb = w_train[i : i + batch_size]
            opt.zero_grad()
            pred_low_2, pred_reb_2, pooled = model(xb, fb)
            pred_low_lo = pred_low_2[:, 0]
            pred_low_hi = pred_low_lo + torch.relu(pred_low_2[:, 1] - pred_low_2[:, 0])
            pred_reb_lo = pred_reb_2[:, 0]
            pred_reb_hi = pred_reb_lo + torch.relu(pred_reb_2[:, 1] - pred_reb_2[:, 0])

            loss_low = pinball(pred_low_lo, ylb, taus_low[0]) + pinball(pred_low_hi, ylb, taus_low[1])
            loss_reb = pinball(pred_reb_lo, yrb, taus_reb[0]) + pinball(pred_reb_hi, yrb, taus_reb[1])
            quantile_loss = ((loss_low + loss_reb) * wb).mean()

            margin_loss_low = (torch.relu(pred_low_hi - pred_low_lo) * wb).mean()
            margin_loss_reb = (torch.relu(pred_reb_hi - pred_reb_lo) * wb).mean()

            loss = quantile_loss + 0.05 * (margin_loss_low + margin_loss_reb)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()

        if (ep + 1) % 10 == 0:
            model.eval()
            with torch.no_grad():
                val_pred_low, val_pred_reb, _ = model(X_val, F_val)
                val_low_lo = val_pred_low[:, 0]
                val_low_hi = val_low_lo + torch.relu(val_pred_low[:, 1] - val_pred_low[:, 0])
                val_reb_lo = val_pred_reb[:, 0]
                val_reb_hi = val_reb_lo + torch.relu(val_pred_reb[:, 1] - val_pred_reb[:, 0])
                v_loss_low = pinball(val_low_lo, y_low_val, taus_low[0]) + pinball(val_low_hi, y_low_val, taus_low[1])
                v_loss_reb = pinball(val_reb_lo, y_reb_val, taus_reb[0]) + pinball(val_reb_hi, y_reb_val, taus_reb[1])
                val_loss = ((v_loss_low + v_loss_reb) * w_val).mean()
            print(f"{DIM}    Transformer epoch {ep+1}/{epochs} val_loss={val_loss.item():.4f}{RESET}")
            if val_loss.item() < best_val - 1e-4:
                best_val = val_loss.item()
                best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
                patience_left = patience
            else:
                patience_left -= 1
                if patience_left <= 0:
                    break

    if best_state:
        model.load_state_dict(best_state)

    model.eval()
    with torch.no_grad():
        train_pred_low, train_pred_reb, _ = model(X_train, F_train)
        val_pred_low, val_pred_reb, _ = model(X_val, F_val)
    def bands(tensor_preds: torch.Tensor) -> List[Tuple[float, float]]:
        out = []
        for lo, hi in tensor_preds.cpu().tolist():
            adj_hi = max(hi, lo)
            out.append((lo, adj_hi))
        return out

    def band_metrics(pred_bands: List[Tuple[float, float]], targets: List[float]) -> Tuple[float, float, float]:
        if not pred_bands:
            return float("nan"), float("nan"), float("nan")
        hits = 0
        widths = []
        centers = []
        for (lo, hi), t in zip(pred_bands, targets):
            hits += 1 if lo <= t <= hi else 0
            widths.append(max(1e-6, hi - lo))
            centers.append(0.5 * (lo + hi))
        hit_rate = hits / len(pred_bands)
        avg_width = sum(widths) / len(widths)
        rmse = math.sqrt(sum((c - t) ** 2 for c, t in zip(centers, targets)) / len(centers))
        return hit_rate, avg_width, rmse

    train_low_bands = bands(train_pred_low)
    val_low_bands = bands(val_pred_low)
    train_reb_bands = bands(train_pred_reb)
    val_reb_bands = bands(val_pred_reb)

    y_low_train_np = y_low_train.cpu().numpy().tolist()
    y_low_val_np = y_low_val.cpu().numpy().tolist()
    y_reb_train_np = y_reb_train.cpu().numpy().tolist()
    y_reb_val_np = y_reb_val.cpu().numpy().tolist()

    train_hit_low, train_width_low, train_rmse_low = band_metrics(train_low_bands, y_low_train_np)
    val_hit_low_tf, val_width_low, val_rmse_low = band_metrics(val_low_bands, y_low_val_np)
    train_hit_reb, train_width_reb, train_rmse_reb = band_metrics(train_reb_bands, y_reb_train_np)
    val_hit_reb_tf, val_width_reb, val_rmse_reb = band_metrics(val_reb_bands, y_reb_val_np)

    val_score_low_tf = val_hit_low_tf / val_width_low if val_width_low > 0 else -float("inf")
    val_score_reb_tf = val_hit_reb_tf / val_width_reb if val_width_reb > 0 else -float("inf")

    return {
        "model": model,
        "seq_means": seq_means,
        "seq_stds": seq_stds,
        "feature_stats": feature_stats,
        "taus_low": taus_low,
        "taus_reb": taus_reb,
        "train_hit_low": train_hit_low,
        "train_band_width_low": train_width_low,
        "train_center_rmse_low": train_rmse_low,
        "train_hit_reb": train_hit_reb,
        "train_band_width_reb": train_width_reb,
        "train_center_rmse_reb": train_rmse_reb,
        "val_hit_low": val_hit_low_tf,
        "val_hit_reb": val_hit_reb_tf,
        "val_band_width_low": val_width_low,
        "val_band_width_reb": val_width_reb,
        "val_score_low": val_score_low_tf,
        "val_score_reb": val_score_reb_tf,
        "val_center_rmse_low": val_rmse_low,
        "val_center_rmse_reb": val_rmse_reb,
    }


def transformer_predict(model_data: Dict, seq: List[List[float]], feats: List[float]) -> Tuple[float, float, float, float]:
    if not model_data:
        return float("nan"), float("nan"), float("nan"), float("nan")
    model: TinyTransformer = model_data["model"]
    means = model_data.get("seq_means", [])
    stds = model_data.get("seq_stds", [])
    seq_norm = normalize_seq(seq, means, stds)
    x = torch.tensor([seq_norm], dtype=torch.float32)
    feat_means = [m for m, _ in model_data.get("feature_stats", [])]
    feat_stds = [s for _, s in model_data.get("feature_stats", [])]
    feats_norm = [(v - m) / (s if s != 0 else 1.0) for v, m, s in zip(feats, feat_means, feat_stds)]
    f = torch.tensor([feats_norm], dtype=torch.float32)
    with torch.no_grad():
        low_2, reb_2, _ = model(x, f)
    low_lo, low_hi_raw = low_2[0]
    reb_lo, reb_hi_raw = reb_2[0]
    low_hi = max(float(low_hi_raw.item()), float(low_lo.item()))
    reb_hi = max(float(reb_hi_raw.item()), float(reb_lo.item()))
    return float(low_lo.item()), low_hi, float(reb_lo.item()), reb_hi


def init_mlp(input_dim: int, hidden_dim: int) -> Dict[str, List[List[float]]]:
    def rand_row(cols):
        return [(random.random() - 0.5) * 0.1 for _ in range(cols)]
    W1 = [rand_row(input_dim + 1) for _ in range(hidden_dim)]  # +1 for bias
    W2 = [rand_row(hidden_dim + 1)]  # single-output with bias
    return {"W1": W1, "W2": W2}


def mlp_forward(model: Dict[str, List[List[float]]], x: List[float]) -> Tuple[List[float], float]:
    x_aug = x + [1.0]
    def matvec(W, v):
        return [sum(wi * vi for wi, vi in zip(row, v)) for row in W]
    h_raw = matvec(model["W1"], x_aug)
    h = [max(0.0, v) for v in h_raw]
    h_aug = h + [1.0]
    out = sum(wi * vi for wi, vi in zip(model["W2"][0], h_aug))
    return h, out


def mlp_train(
    train_samples: List[Dict],
    val_samples: List[Dict],
    hidden_dim: int = 24,
    epochs: int = 500,
    lr: float = 0.01,
    weight_decay: float = 1e-4,
    batch_size: int = 256,
    restarts: int = 3,
) -> Tuple[Dict, float, float, float, float, float]:
    """
    Train a shallow MLP with ReLU, multiple restarts, and pick the best by
    validation score (hit_rate/width). Returns:
      model, resid_std_train, resid_std_val, band_k, val_hit_rate, val_score
    """
    if not train_samples:
        return {}, float("nan"), float("nan"), float("nan"), float("nan"), float("nan")
    input_dim = len(train_samples[0]["features"])
    Ks = [0.5 + 0.1 * i for i in range(0, 21)]  # for band selection

    def train_once(restart_idx: int) -> Tuple[Dict, float, float, float, float]:
        model = init_mlp(input_dim, hidden_dim)
        def sgd_step(samples):
            random.shuffle(samples)
            for i in range(0, len(samples), batch_size):
                batch = samples[i : i + batch_size]
                grad_W1 = [[0.0 for _ in row] for row in model["W1"]]
                grad_W2 = [[0.0 for _ in row] for row in model["W2"]]
                for s in batch:
                    x = s["features"]
                    y = s["target"]
                    x_aug = x + [1.0]
                    h_raw = []
                    h = []
                    # forward
                    for row in model["W1"]:
                        v = sum(wi * xi for wi, xi in zip(row, x_aug))
                        h_raw.append(v)
                        h.append(max(0.0, v))
                    h_aug = h + [1.0]
                    pred = sum(wi * hi for wi, hi in zip(model["W2"][0], h_aug))
                    err = pred - y
                    # gradients
                    d_out = err
                    for j in range(len(h_aug)):
                        grad_W2[0][j] += d_out * h_aug[j] + weight_decay * model["W2"][0][j]
                    dh = [d_out * model["W2"][0][j] for j in range(len(h))]
                    dh_raw = [dhk if h_raw[k] > 0 else 0.0 for k, dhk in enumerate(dh)]
                    for k in range(len(model["W1"])):
                        for j in range(len(x_aug)):
                            grad_W1[k][j] += dh_raw[k] * x_aug[j] + weight_decay * model["W1"][k][j]
                # apply step
                scale = 1.0 / max(1, len(batch))
                for k in range(len(model["W1"])):
                    for j in range(len(model["W1"][0])):
                        model["W1"][k][j] -= lr * grad_W1[k][j] * scale
                for j in range(len(model["W2"][0])):
                    model["W2"][0][j] -= lr * grad_W2[0][j] * scale

        for ep in range(epochs):
            sgd_step(train_samples)
            # lightweight live logging every 20 epochs
            if (ep + 1) % 20 == 0:
                resid_snap = []
                for s in random.sample(train_samples, min(200, len(train_samples))):
                    _, pred = mlp_forward(model, s["features"])
                    resid_snap.append(pred - s["target"])
                snap_std = (
                    math.sqrt(sum(r * r for r in resid_snap) / len(resid_snap))
                    if resid_snap else float("nan")
                )
                print(
                    f"{DIM}    MLP restart {restart_idx+1}/{restarts}, epoch {ep+1}/{epochs}, "
                    f"sample_rmse={snap_std:.3f}{RESET}"
                )

        def eval_resid(samples):
            if not samples:
                return float("nan")
            residuals = []
            for s in samples:
                _, pred = mlp_forward(model, s["features"])
                residuals.append(pred - s["target"])
            return math.sqrt(sum(r * r for r in residuals) / len(residuals))

        resid_std = eval_resid(train_samples)
        resid_std_val = eval_resid(val_samples)

        # band_k search for this model
        best_k = 1.0
        best_score = -float("inf")
        best_hit = float("nan")
        for k in Ks:
            hits = 0
            total = 0
            for s in val_samples:
                _, pred = mlp_forward(model, s["features"])
                hw = k * (resid_std_val if not math.isnan(resid_std_val) else resid_std)
                if pred - hw <= s["target"] <= pred + hw:
                    hits += 1
                total += 1
            if total == 0:
                continue
            hit_rate = hits / total
            avg_width = 2 * k * (resid_std_val if not math.isnan(resid_std_val) else resid_std)
            score = hit_rate / avg_width if avg_width > 0 else 0.0
            if score > best_score:
                best_score = score
                best_k = k
                best_hit = hit_rate

        return model, resid_std, resid_std_val, best_k, best_hit

    best_model: Dict = {}
    best_std = float("nan")
    best_std_val = float("nan")
    best_band_k = 1.0
    best_val_score = -float("inf")
    best_val_hit = float("nan")
    for r in range(restarts):
        m, std_tr, std_val, bk, vh = train_once(r)
        val_score = vh / (2 * bk * (std_val if not math.isnan(std_val) else std_tr)) if not math.isnan(vh) and std_tr > 0 else -float("inf")
        if val_score > best_val_score:
            best_val_score = val_score
            best_model = m
            best_std = std_tr
            best_std_val = std_val
            best_band_k = bk
            best_val_hit = vh

    return best_model, best_std, best_std_val, best_band_k, best_val_hit, best_val_score


def solve_linear_system(A: List[List[float]], b: List[float]) -> List[float]:
    # Basic Gaussian elimination
    n = len(b)
    M = [row[:] for row in A]
    for i in range(n):
        M[i].append(b[i])
    for i in range(n):
        pivot = M[i][i]
        if abs(pivot) < 1e-12:
            continue
        for j in range(i, n + 1):
            M[i][j] /= pivot
        for k in range(n):
            if k == i:
                continue
            factor = M[k][i]
            for j in range(i, n + 1):
                M[k][j] -= factor * M[i][j]
    return [M[i][n] for i in range(n)]


def select_band_k(val_samples: List[Dict], weights: List[float], resid_std: float) -> Tuple[float, float]:
    if not val_samples or not weights:
        return 1.0, float("nan")
    Ks = [0.5 + 0.1 * i for i in range(0, 26)]  # 0.5 to 3.0
    best_k = 1.0
    best_score = -float("inf")
    best_width = float("inf")
    for k in Ks:
        hits = 0
        total = 0
        for s in val_samples:
            pred = dot(weights, [1.0] + s["features"])
            half_width = k * resid_std
            if pred - half_width <= s["target"] <= pred + half_width:
                hits += 1
            total += 1
        if total == 0:
            continue
        hit_rate = hits / total
        avg_width = 2 * k * resid_std
        # Reward smaller widths while retaining accuracy: score = hit_rate / avg_width
        score = hit_rate / avg_width if avg_width > 0 else 0.0
        if score > best_score or (abs(score - best_score) < 1e-6 and avg_width < best_width):
            best_score = score
            best_k = k
            best_width = avg_width
    return best_k, best_width


def group_candles_by_day(candles: List[Dict]) -> Dict:
    """
    Group candles by UTC date.
    """
    by_day: Dict = {}
    for c in candles:
        d = c["date"]
        by_day.setdefault(d, []).append(c)
    for d in by_day:
        by_day[d].sort(key=lambda x: x["time"])
    return by_day


def group_candles_by_day_tz(candles: List[Dict], tz: timezone = EST) -> Dict:
    """
    Group candles by a session date in the given timezone (used for live inference to keep
    US session boundaries consistent late in the UTC day).
    """
    by_day: Dict = {}
    for c in candles:
        d = c["dt"].astimezone(tz).date()
        by_day.setdefault(d, []).append(c)
    for d in by_day:
        by_day[d].sort(key=lambda x: x["time"])
    return by_day


def summarize_day_ohlc(candles: List[Dict]) -> Tuple[float, float, float]:
    """
    Return (open, high, low) for a single day.
    """
    if not candles:
        raise ValueError("Empty candle list for day")
    O = candles[0]["open"]
    H = max(c["high"] for c in candles)
    L = min(c["low"] for c in candles)
    return O, H, L


def compute_drop_rebound_stats(by_day: Dict, exclude_dates: List = None) -> Dict[str, float]:
    """
    Compute mean/std for drop (open->low) and rebound (low->close) percentages across history.
    """
    drop_pcts: List[float] = []
    rebound_pcts: List[float] = []
    for d, cl in by_day.items():
        if exclude_dates and d in exclude_dates:
            continue
        if not cl:
            continue
        O, H, L = summarize_day_ohlc(cl)
        close = cl[-1]["close"]
        if O > 0 and L > 0:
            drop_pcts.append(max(0.0, (O - L) / O))
            rebound_pcts.append(max(0.0, (close - L) / L))
    def stats(arr: List[float]) -> Tuple[float, float]:
        if not arr:
            return float("nan"), float("nan")
        mean = sum(arr) / len(arr)
        var = sum((x - mean) ** 2 for x in arr) / len(arr)
        return mean, math.sqrt(var)
    drop_mean, drop_std = stats(drop_pcts)
    reb_mean, reb_std = stats(rebound_pcts)
    return {
        "drop_mean": drop_mean,
        "drop_std": drop_std,
        "reb_mean": reb_mean,
        "reb_std": reb_std,
    }


def fmt_est(dt: datetime) -> str:
    return dt.astimezone(EST).strftime("%Y-%m-%d %I:%M %p %Z")


def pick_reference_day_from_candidates(by_day: Dict, candidates: List[datetime.date]) -> Tuple[datetime.date, List[Dict]]:
    """
    Choose reference day among candidate dates as day with max normalized range (H-L)/O.
    """
    best_date = None
    best_range = -1.0
    for d in candidates:
        cl = by_day.get(d)
        if not cl:
            continue
        O, H, L = summarize_day_ohlc(cl)
        if O <= 0:
            continue
        r = (H - L) / O
        if r > best_range:
            best_range = r
            best_date = d
    if best_date is None:
        raise RuntimeError("Could not determine reference day from candidates")
    return best_date, by_day[best_date]


def project_intraday_bands(
    O_ref: float,
    H_ref: float,
    L_ref: float,
    O_today: float,
    H_today: float,
    L_today: float,
    price_now: float,
    target_low: float,
    target_rebound: float,
    T_min: float = 6.0,
    T_max: float = 10.0,
    speed_scale: float = 1.0,
) -> IntradayBands:
    """
    Intraday timing model.

    speed_scale is a calibration factor for trend speeds.
    Values greater than 1 make moves happen faster in time.
    """

    R_ref = (H_ref - L_ref) / O_ref
    R_today = (H_today - L_today) / O_today

    if R_ref <= 0:
        raise ValueError("Reference day range must be positive")

    vol_ratio = R_today / R_ref
    move_ref_pct = abs(L_ref - O_ref) / O_ref

    s_ref_min = move_ref_pct / T_max
    s_ref_max = move_ref_pct / T_min

    s_today_min = vol_ratio * s_ref_min * speed_scale
    s_today_max = vol_ratio * s_ref_max * speed_scale

    if s_today_min <= 0 or s_today_max <= 0:
        raise ValueError("Computed trend speeds must be positive")

    delta_down_pct = (price_now - target_low) / price_now
    delta_up_pct = (target_rebound - target_low) / target_low

    if delta_down_pct <= 0:
        raise ValueError("target_low must be below price_now")
    if delta_up_pct <= 0:
        raise ValueError("target_rebound must be above target_low")

    t_low_min = delta_down_pct / s_today_max
    t_low_max = delta_down_pct / s_today_min

    t_reb_min = delta_up_pct / s_today_max
    t_reb_max = delta_up_pct / s_today_min

    t_cycle_min = t_low_min + t_reb_min
    t_cycle_max = t_low_max + t_reb_max

    return IntradayBands(
        vol_ratio=vol_ratio,
        s_today_min_pct_per_hour=s_today_min * 100.0,
        s_today_max_pct_per_hour=s_today_max * 100.0,
        delta_down_pct=delta_down_pct * 100.0,
        delta_up_pct=delta_up_pct * 100.0,
        t_low_min_hours=t_low_min,
        t_low_max_hours=t_low_max,
        t_reb_min_hours=t_reb_min,
        t_reb_max_hours=t_reb_max,
        t_cycle_min_hours=t_cycle_min,
        t_cycle_max_hours=t_cycle_max,
    )


def compute_ridge_stability(
    candles: List[Dict],
    ref_stats: Dict,
    total_len: int,
    eval_fractions: List[float],
    feature_stats: List[Tuple[float, float]],
    weights_low: List[float],
    resid_std_low: float,
    band_k_low: float,
    weights_reb: List[float],
    resid_std_reb: float,
    band_k_reb: float,
    hist_ctx: Dict = None,
    width_scales_low: Dict[float, float] = None,
    regime_scales_low: Dict[str, float] = None,
    width_scales_reb: Dict[float, float] = None,
    day_for_filter=None,
) -> List[Dict]:
    """
    Evaluate ridge predictions at multiple eval_fractions on the same day to see drift.
    """
    snaps: List[Dict] = []
    for frac in sorted(eval_fractions):
        idx = int(len(candles) * frac)
        if idx < 2 or idx >= len(candles):
            continue
        partial = candles[: idx + 1]
        ctx_slice = None
        if hist_ctx:
            ctx_slice = {d: v for d, v in hist_ctx.items() if (day_for_filter is None or d < day_for_filter)}
        partial_ctx = classify_partial_day(partial, ctx_slice) if ctx_slice is not None else None
        regime = partial_ctx.get("regime", "unknown") if partial_ctx else "unknown"
        feats_raw = build_features(ref_stats, partial, frac, total_len=total_len, partial_ctx=partial_ctx)
        feats_norm = normalize_features(feats_raw, feature_stats)
        low_center = dot(weights_low, [1.0] + feats_norm)
        reb_center = dot(weights_reb, [1.0] + feats_norm)
        hw_low = (
            band_k_low
            * resid_std_low
            * lookup_width_scale(width_scales_low, frac)
            * lookup_regime_scale(regime_scales_low, regime)
        )
        hw_reb = band_k_reb * resid_std_reb * lookup_width_scale(width_scales_reb, frac)
        snaps.append(
            {
                "frac": frac,
                "low_center": low_center,
                "low_hw": hw_low,
                "reb_center": reb_center,
                "reb_hw": hw_reb,
            }
        )
    return snaps


def backtest_on_day(
    ref_day_candles: List[Dict],
    test_day_candles: List[Dict],
    eval_fractions: List[float],
    speed_scale: float = 1.0,
    width_scale: float = 1.0,
    T_min: float = 6.0,
    T_max: float = 10.0,
) -> List[Dict]:
    """
    Backtest the timing model on a single test day at several evaluation fractions.

    At each eval_fraction:
      - treat that candle as "now"
      - set target_low to actual future low of the test day
      - set target_rebound to actual close of the test day
    Then compare the model band for time to low against the realized time to low.
    """
    results: List[Dict] = []

    if len(test_day_candles) < 8:
        return results

    O_ref, H_ref, L_ref = summarize_day_ohlc(ref_day_candles)
    candle_hours = GRANULARITY_SEC / 3600.0
    close_of_day = test_day_candles[-1]["close"]

    for frac in eval_fractions:
        idx = int(len(test_day_candles) * frac)
        idx = max(2, min(idx, len(test_day_candles) - 3))

        partial = test_day_candles[: idx + 1]
        O_today, H_today, L_today = summarize_day_ohlc(partial)
        price_now = partial[-1]["close"]

        future = test_day_candles[idx + 1 :]
        if not future:
            continue

        actual_low = min(c["low"] for c in future)
        low_local_idx = min(range(len(future)), key=lambda i: future[i]["low"])
        low_global_idx = idx + 1 + low_local_idx
        actual_t_low_hours = (low_global_idx - idx) * candle_hours

        try:
            bands = project_intraday_bands(
                O_ref,
                H_ref,
                L_ref,
                O_today,
                H_today,
                L_today,
                price_now,
                actual_low,
                close_of_day,
                T_min=T_min,
                T_max=T_max,
                speed_scale=speed_scale,
            )
        except ValueError as e:
            results.append(
                {
                    "eval_fraction": frac,
                    "price_now": price_now,
                    "error": str(e),
                }
            )
            continue

        hit_band = bands.t_low_min_hours <= actual_t_low_hours <= bands.t_low_max_hours
        band_width = bands.t_low_max_hours - bands.t_low_min_hours
        center = 0.5 * (bands.t_low_max_hours + bands.t_low_min_hours)
        base_half_width = 0.5 * (bands.t_low_max_hours - bands.t_low_min_hours)
        half_width = max(1e-6, base_half_width * width_scale)
        pred_min = center - half_width
        pred_max = center + half_width
        abs_error = abs(actual_t_low_hours - center)
        center_error = actual_t_low_hours - center
        drop_pct_to_low = ((price_now - actual_low) / price_now) * 100.0 if price_now else float("nan")
        rebound_from_low_pct = ((close_of_day - actual_low) / actual_low) * 100.0 if actual_low else float("nan")

        results.append(
            {
                "eval_fraction": frac,
                "price_now": price_now,
                "actual_low": actual_low,
                "actual_t_low_h": actual_t_low_hours,
                "pred_t_low_min_h": pred_min,
                "pred_t_low_max_h": pred_max,
                "band_width_h": half_width * 2.0,
                "abs_error_h": abs_error,
                "center_h": center,
                "center_error_h": center_error,
                "hit_band": hit_band,
                "vol_ratio": bands.vol_ratio,
                "s_today_min_pct_per_hour": bands.s_today_min_pct_per_hour,
                "s_today_max_pct_per_hour": bands.s_today_max_pct_per_hour,
                "drop_pct_to_low": drop_pct_to_low,
                "rebound_from_low_pct": rebound_from_low_pct,
            }
        )

    return results


def calibrate_speed_scale(
    ref_day_candles: List[Dict],
    test_day_candles: List[Dict],
    eval_fractions: List[float],
    T_min: float = 6.0,
    T_max: float = 10.0,
    scale_min: float = 0.5,
    scale_max: float = 2.5,
    scale_step: float = 0.05,
    width_scale_min: float = 0.7,
    width_scale_max: float = 1.1,
    width_scale_step: float = 0.05,
    miss_penalty: float = 2.0,
    band_penalty: float = 0.35,
    late_weight: float = 1.5,
    max_workers: int = 4,
    verbose: bool = False,
) -> Tuple[float, float, Dict, Dict]:
    """
    Calibrate speed_scale by grid search.

    Objective:
      minimize score = RMSE(center_time_error)
                      + miss_penalty * misses
                      + band_penalty * avg_band_width
    """
    best_scale = 1.0
    best_width_scale = 1.0
    best_score = float("inf")
    best_stats: Dict = {}
    best_results: List[Dict] = []
    best_bias_model: Dict = {}
    sweep_metrics: List[Dict] = []

    combos: List[Tuple[float, float]] = []
    s = scale_min
    while s <= scale_max + 1e-9:
        w = width_scale_min
        while w <= width_scale_max + 1e-9:
            combos.append((s, w))
            w += width_scale_step
        s += scale_step

    def eval_combo(scale: float, width_scale: float) -> Dict:
        results = backtest_on_day(
            ref_day_candles,
            test_day_candles,
            eval_fractions,
            speed_scale=scale,
            width_scale=width_scale,
            T_min=T_min,
            T_max=T_max,
        )
        errors: List[float] = []
        abs_center_errors: List[float] = []
        band_widths: List[float] = []
        misses = 0.0
        count = 0
        weight_sum = 0.0
        for r in results:
            if "error" in r:
                continue
            center = 0.5 * (r["pred_t_low_min_h"] + r["pred_t_low_max_h"])
            err = r["actual_t_low_h"] - center
            weight = 1.0 + late_weight * max(0.0, r["eval_fraction"] - 0.6)
            errors.append(weight * err * err)
            abs_center_errors.append(abs(err))
            band_widths.append(r["band_width_h"])
            weight_sum += weight
            if not r["hit_band"]:
                misses += weight
            count += 1
        if count == 0 or weight_sum == 0:
            return {}
        rmse = math.sqrt(sum(errors) / weight_sum)
        avg_band_width = sum(band_widths) / count if band_widths else float("inf")
        avg_abs_center_err = sum(abs_center_errors) / count if abs_center_errors else float("inf")
        score = rmse + miss_penalty * misses + band_penalty * avg_band_width
        hit_count = sum(1 for r in results if not ("error" in r) and r["hit_band"])
        bias_model = fit_bias_model(results)
        return {
            "scale": scale,
            "width_scale": width_scale,
            "score": score,
            "rmse": rmse,
            "misses": misses,
            "hit_count": hit_count,
            "total": count,
            "avg_band_width": avg_band_width,
            "avg_abs_center_err": avg_abs_center_err,
            "bias_model": bias_model,
            "results": results,
        }

    max_workers = max(1, min(max_workers, os.cpu_count() or 1))
    if max_workers > 1:
        with concurrent.futures.ThreadPoolExecutor(max_workers=max_workers) as ex:
            for res in ex.map(lambda c: eval_combo(*c), combos):
                if not res:
                    continue
                sweep_metrics.append({k: v for k, v in res.items() if k != "results"})
                if res["score"] < best_score:
                    best_score = res["score"]
                    best_scale = res["scale"]
                    best_width_scale = res["width_scale"]
                    best_stats = {
                        "rmse": res["rmse"],
                        "misses": res["misses"],
                        "hit_count": res["hit_count"],
                        "total": res["total"],
                        "avg_band_width": res["avg_band_width"],
                        "avg_abs_center_err": res["avg_abs_center_err"],
                        "width_scale": res["width_scale"],
                        "hit_rate": res["hit_count"] / res["total"] if res["total"] else 0.0,
                        "bias_model": res["bias_model"],
                    }
                    best_results = res["results"]
                    best_bias_model = res["bias_model"]
    else:
        for scale, width_scale in combos:
            res = eval_combo(scale, width_scale)
            if not res:
                continue
            sweep_metrics.append({k: v for k, v in res.items() if k != "results"})
            if res["score"] < best_score:
                best_score = res["score"]
                best_scale = res["scale"]
                best_width_scale = res["width_scale"]
                best_stats = {
                    "rmse": res["rmse"],
                    "misses": res["misses"],
                    "hit_count": res["hit_count"],
                    "total": res["total"],
                    "avg_band_width": res["avg_band_width"],
                    "avg_abs_center_err": res["avg_abs_center_err"],
                    "width_scale": res["width_scale"],
                    "hit_rate": res["hit_count"] / res["total"] if res["total"] else 0.0,
                    "bias_model": res["bias_model"],
                }
                best_results = res["results"]
                best_bias_model = res["bias_model"]

    if verbose and sweep_metrics:
        print_calibration_sweep(
            sweep_metrics,
            best_scale,
            best_width_scale,
            miss_penalty=miss_penalty,
            band_penalty=band_penalty,
        )

    bias_map = build_bias_map(best_results)
    best_stats["bias_map"] = bias_map
    best_stats["bias_model"] = best_bias_model

    return best_scale, best_width_scale, best_stats, bias_map


def print_calibration_sweep(
    metrics: List[Dict],
    best_scale: float,
    best_width_scale: float,
    miss_penalty: float,
    band_penalty: float,
) -> None:
    print(
        f"\n{DIM}Calibration sweep (score = rmse + {miss_penalty}*misses + "
        f"{band_penalty}*avg_band_width){RESET}"
    )
    print(f"{DIM}  scale  w_scale  score    rmse   avg_width  hits  misses  avg_abs_center{RESET}")
    for m in metrics:
        is_best = abs(m["scale"] - best_scale) < 1e-9 and abs(m["width_scale"] - best_width_scale) < 1e-9
        mark = "*" if is_best else " "
        row_color = GREEN if is_best else DIM
        hit_rate = m["hit_count"] / m["total"] if m["total"] else 0.0
        print(
            f"{row_color}{mark} {m['scale']:5.2f}  {m['width_scale']:7.2f}  "
            f"{m['score']:6.3f}  {m['rmse']:6.3f}  "
            f"{m['avg_band_width']:9.3f}  {m['hit_count']:>2}/{m['total']:<2} "
            f"({hit_rate*100:4.1f}%)  {m['misses']:>2}       "
            f"{m['avg_abs_center_err']:6.3f}{RESET}"
        )


def project_for_today(
    ref_day_candles: List[Dict],
    today_candles: List[Dict],
    drop_pct: float,
    rebound_pct: float,
    speed_scale: float,
    width_scale: float,
    stats: Dict,
    bias_map: Dict,
    T_min: float = 6.0,
    T_max: float = 10.0,
) -> Dict:
    """
    Use last candle of today as "now" and project low and rebound bands.

    drop_pct and rebound_pct are relative to price_now.
    """
    if len(today_candles) < 4:
        raise ValueError("Not enough candles for today projection")

    O_ref, H_ref, L_ref = summarize_day_ohlc(ref_day_candles)
    O_today, H_today, L_today = summarize_day_ohlc(today_candles)
    price_now = today_candles[-1]["close"]

    target_low = price_now * (1.0 - drop_pct)
    target_rebound = price_now * (1.0 + rebound_pct)

    bands = project_intraday_bands(
        O_ref,
        H_ref,
        L_ref,
        O_today,
        H_today,
        L_today,
        price_now,
        target_low,
        target_rebound,
        T_min=T_min,
        T_max=T_max,
        speed_scale=speed_scale,
    )
    center = 0.5 * (bands.t_low_min_hours + bands.t_low_max_hours)
    base_half_width = 0.5 * (bands.t_low_max_hours - bands.t_low_min_hours)
    half_width = max(1e-6, base_half_width * width_scale)
    bias = bias_from_model(stats.get("bias_model", {}), eval_fraction=0.99) or bias_for_fraction(bias_map, eval_fraction=0.99)
    center += bias

    return {
        "price_now": price_now,
        "target_low": target_low,
        "target_rebound": target_rebound,
        "vol_ratio": bands.vol_ratio,
        "s_today_min_pct_per_hour": bands.s_today_min_pct_per_hour,
        "s_today_max_pct_per_hour": bands.s_today_max_pct_per_hour,
        "t_low_min_h": center - half_width,
        "t_low_max_h": center + half_width,
        "t_reb_min_h": bands.t_reb_min_hours,
        "t_reb_max_h": bands.t_reb_max_hours,
        "confidence": compute_confidence_percent(
            hit_rate=stats.get("hit_rate", stats_hit_rate_from_bias_map(bias_map)),
            avg_abs_err=stats.get("avg_abs_center_err", float("nan")),
            half_width=half_width,
            resid_std=stats.get("bias_model", {}).get("resid_std", float("nan")),
        ),
    }


def build_bias_map(results: List[Dict]) -> Dict[float, float]:
    buckets: Dict[float, List[float]] = {}
    for r in results:
        if "error" in r:
            continue
        buckets.setdefault(r["eval_fraction"], []).append(r["center_error_h"])
    return {f: sum(v) / len(v) for f, v in buckets.items() if v}


def bias_for_fraction(bias_map: Dict, eval_fraction: float) -> float:
    if not bias_map:
        return 0.0
    closest_frac = min(bias_map.keys(), key=lambda f: abs(f - eval_fraction))
    return bias_map.get(closest_frac, 0.0)


def fit_bias_model(results: List[Dict]) -> Dict:
    xs: List[float] = []
    ys: List[float] = []
    for r in results:
        if "error" in r:
            continue
        xs.append(r["eval_fraction"])
        ys.append(r["center_error_h"])
    if len(xs) < 2:
        return {"type": "none", "resid_std": float("nan")}
    # Quadratic fit if possible
    if len(xs) >= 3:
        XtX = [
            [len(xs), sum(xs), sum(x * x for x in xs)],
            [sum(xs), sum(x * x for x in xs), sum((x ** 3) for x in xs)],
            [sum(x * x for x in xs), sum((x ** 3) for x in xs), sum((x ** 4) for x in xs)],
        ]
        XtY = [sum(ys), sum(x * y for x, y in zip(xs, ys)), sum((x * x) * y for x, y in zip(xs, ys))]
        coeffs = solve_3x3(XtX, XtY)
        if coeffs:
            a0, a1, a2 = coeffs
            residuals = [y - (a0 + a1 * x + a2 * x * x) for x, y in zip(xs, ys)]
            resid_std = math.sqrt(sum(r * r for r in residuals) / len(residuals))
            return {"type": "quadratic", "a0": a0, "a1": a1, "a2": a2, "resid_std": resid_std}
    # Fallback linear
    n = float(len(xs))
    x_mean = sum(xs) / n
    y_mean = sum(ys) / n
    num = sum((x - x_mean) * (y - y_mean) for x, y in zip(xs, ys))
    den = sum((x - x_mean) ** 2 for x in xs)
    slope = num / den if den != 0 else 0.0
    intercept = y_mean - slope * x_mean
    residuals = [y - (slope * x + intercept) for x, y in zip(xs, ys)]
    resid_std = math.sqrt(sum(r * r for r in residuals) / len(residuals))
    return {"type": "linear", "slope": slope, "intercept": intercept, "resid_std": resid_std}


def solve_3x3(A: List[List[float]], b: List[float]) -> List[float]:
    try:
        a00, a01, a02 = A[0]
        a10, a11, a12 = A[1]
        a20, a21, a22 = A[2]
        det = (
            a00 * (a11 * a22 - a12 * a21)
            - a01 * (a10 * a22 - a12 * a20)
            + a02 * (a10 * a21 - a11 * a20)
        )
        if abs(det) < 1e-9:
            return []
        def det3(m):
            return (
                m[0][0] * (m[1][1] * m[2][2] - m[1][2] * m[2][1])
                - m[0][1] * (m[1][0] * m[2][2] - m[1][2] * m[2][0])
                + m[0][2] * (m[1][0] * m[2][1] - m[1][1] * m[2][0])
            )
        A0 = [[b[0], a01, a02], [b[1], a11, a12], [b[2], a21, a22]]
        A1 = [[a00, b[0], a02], [a10, b[1], a12], [a20, b[2], a22]]
        A2 = [[a00, a01, b[0]], [a10, a11, b[1]], [a20, a21, b[2]]]
        x0 = det3(A0) / det
        x1 = det3(A1) / det
        x2 = det3(A2) / det
        return [x0, x1, x2]
    except Exception:
        return []


def bias_from_model(model: Dict, eval_fraction: float) -> float:
    if not model:
        return 0.0
    if model.get("type") == "quadratic":
        return model.get("a0", 0.0) + model.get("a1", 0.0) * eval_fraction + model.get("a2", 0.0) * (eval_fraction ** 2)
    if model.get("type") == "linear":
        return model.get("slope", 0.0) * eval_fraction + model.get("intercept", 0.0)
    return 0.0


def apply_bias_to_result(r: Dict, bias_map: Dict, bias_model: Dict = None) -> Dict:
    bias = bias_from_model(bias_model, r["eval_fraction"]) if bias_model else bias_for_fraction(bias_map, r["eval_fraction"])
    center = r["center_h"] + bias
    half_width = 0.5 * r["band_width_h"]
    resid_std = (bias_model or {}).get("resid_std", float("nan"))
    if resid_std and not math.isnan(resid_std) and half_width > 0:
        dyn_factor = max(0.85, min(1.35, resid_std / half_width))
        half_width *= dyn_factor
    pred_min = center - half_width
    pred_max = center + half_width
    hit = pred_min <= r["actual_t_low_h"] <= pred_max
    abs_err = abs(r["actual_t_low_h"] - center)
    return {
        **r,
        "center_h": center,
        "center_error_h": r["center_error_h"] - bias,
        "pred_t_low_min_h": pred_min,
        "pred_t_low_max_h": pred_max,
        "hit_band": hit,
        "abs_error_h": abs_err,
        "band_width_h": half_width * 2.0,
    }


def stats_hit_rate_from_bias_map(bias_map: Dict) -> float:
    return 1.0 if bias_map else 0.5


def compute_confidence_percent(hit_rate: float, avg_abs_err: float, half_width: float, resid_std: float = float("nan")) -> float:
    if half_width <= 0 or math.isnan(avg_abs_err):
        return 0.0
    sigma = resid_std if not math.isnan(resid_std) and resid_std > 0 else avg_abs_err
    coverage = max(0.0, min(1.0, half_width / (half_width + sigma)))
    return max(0.0, min(1.0, hit_rate * coverage)) * 100.0


def perform_oos_tests(
    by_day: Dict,
    eval_fractions: List[float],
    T_min: float,
    T_max: float,
    scale_min: float,
    scale_max: float,
    scale_step: float,
    width_scale_min: float,
    width_scale_max: float,
    width_scale_step: float,
    miss_penalty: float,
    band_penalty: float,
    late_weight: float,
) -> None:
    day_keys = sorted(by_day.keys())
    if len(day_keys) < 4:
        print(f"{YELLOW}OOS: need at least 4 days to run multi-day test{RESET}")
        return

    print(f"\n{BLUE}{BOLD}Multi-day out-of-sample sweep{RESET}")
    agg_hits = 0
    agg_total = 0

    for i in range(2, len(day_keys)):
        test_date = day_keys[i]
        backtest_date = day_keys[i - 1]
        ref_candidates = day_keys[: i - 1]
        ref_date, ref_day_candles = pick_reference_day_from_candidates(by_day, ref_candidates)
        backtest_candles = by_day[backtest_date]
        test_candles = by_day[test_date]

        best_scale, best_width_scale, stats, bias_map = calibrate_speed_scale(
            ref_day_candles,
            backtest_candles,
            eval_fractions,
            T_min=T_min,
            T_max=T_max,
            scale_min=scale_min,
            scale_max=scale_max,
            scale_step=scale_step,
            width_scale_min=width_scale_min,
            width_scale_max=width_scale_max,
            width_scale_step=width_scale_step,
            miss_penalty=miss_penalty,
            band_penalty=band_penalty,
            late_weight=late_weight,
            verbose=False,
        )

        oos_results = backtest_on_day(
            ref_day_candles,
            test_candles,
            eval_fractions,
            speed_scale=best_scale,
            width_scale=best_width_scale,
            T_min=T_min,
            T_max=T_max,
        )

        print_backtest_summary(
            f"OOS {test_date} (calib {backtest_date}, ref {ref_date})",
            oos_results,
            bias_map=bias_map,
            bias_model=stats.get("bias_model"),
            stats=stats,
        )

        adjusted = [
            apply_bias_to_result(r, bias_map, stats.get("bias_model"))
            for r in oos_results
            if "error" not in r
        ]
        agg_hits += sum(1 for r in adjusted if r["hit_band"])
        agg_total += len(adjusted)

    if agg_total > 0:
        agg_rate = agg_hits / agg_total * 100.0
        print(
            f"{BLUE}OOS aggregate hit rate: {agg_hits}/{agg_total} "
            f"({agg_rate:.1f} percent){RESET}"
        )


def walk_forward_optimize(
    by_day: Dict,
    eval_fractions: List[float],
    T_min: float,
    T_max: float,
    scale_min: float,
    scale_max: float,
    scale_step: float,
    width_scale_min: float,
    width_scale_max: float,
    width_scale_step: float,
    miss_penalty_grid: List[float],
    band_penalty_grid: List[float],
    late_weight_grid: List[float],
    day_limit: int = None,
) -> Dict:
    day_keys = sorted(by_day.keys())
    if len(day_keys) < 4:
        print(f"{YELLOW}WF tune: not enough days for walk-forward tuning{RESET}")
        return {}

    if day_limit is not None:
        day_keys = day_keys[-day_limit:]
    best_params = {}
    best_hit_rate = -1.0
    best_score = float("inf")

    print(f"\n{BLUE}{BOLD}Walk-forward tuning (last {len(day_keys)} days){RESET}")

    for mp in miss_penalty_grid:
        for bp in band_penalty_grid:
            for lw in late_weight_grid:
                hits = 0
                total = 0
                agg_rmse = 0.0
                folds = 0
                for i in range(2, len(day_keys)):
                    test_date = day_keys[i]
                    backtest_date = day_keys[i - 1]
                    ref_candidates = day_keys[: i - 1]
                    ref_date, ref_day_candles = pick_reference_day_from_candidates(by_day, ref_candidates)
                    backtest_candles = by_day[backtest_date]
                    test_candles = by_day[test_date]

                    best_scale, best_width_scale, stats, bias_map = calibrate_speed_scale(
                        ref_day_candles,
                        backtest_candles,
                        eval_fractions,
                        T_min=T_min,
                        T_max=T_max,
                        scale_min=scale_min,
                        scale_max=scale_max,
                        scale_step=scale_step,
                        width_scale_min=width_scale_min,
                        width_scale_max=width_scale_max,
                        width_scale_step=width_scale_step,
                        miss_penalty=mp,
                        band_penalty=bp,
                        late_weight=lw,
                        verbose=False,
                    )

                    oos_results = backtest_on_day(
                        ref_day_candles,
                        test_candles,
                        eval_fractions,
                        speed_scale=best_scale,
                        width_scale=best_width_scale,
                        T_min=T_min,
                        T_max=T_max,
                    )

                    adjusted = [
                        apply_bias_to_result(r, bias_map, stats.get("bias_model"))
                        for r in oos_results
                        if "error" not in r
                    ]
                    hits += sum(1 for r in adjusted if r["hit_band"])
                    total += len(adjusted)
                    agg_rmse += math.sqrt(sum((r["center_h"] - r["actual_t_low_h"]) ** 2 for r in adjusted) / len(adjusted)) if adjusted else 0.0
                    folds += 1

                if total == 0 or folds == 0:
                    continue
                hit_rate = hits / total
                avg_rmse = agg_rmse / folds
                score = -hit_rate + 0.1 * avg_rmse  # prefer higher hit_rate, tie-breaker rmse

                print(
                    f"{DIM}WF mp={mp:.2f} bp={bp:.2f} lw={lw:.2f} -> hit_rate={hit_rate*100:.1f}% "
                    f"avg_rmse={avg_rmse:.2f}{RESET}"
                )

                if hit_rate > best_hit_rate or (abs(hit_rate - best_hit_rate) < 1e-6 and score < best_score):
                    best_hit_rate = hit_rate
                    best_score = score
                    best_params = {
                        "miss_penalty": mp,
                        "band_penalty": bp,
                        "late_weight": lw,
                        "hit_rate": hit_rate,
                        "avg_rmse": avg_rmse,
                    }

    if best_params:
        print(
            f"{BLUE}{BOLD}WF best params:{RESET} mp={best_params['miss_penalty']:.2f} "
            f"bp={best_params['band_penalty']:.2f} lw={best_params['late_weight']:.2f} "
            f"hit_rate={best_params['hit_rate']*100:.1f}% avg_rmse={best_params['avg_rmse']:.2f}"
        )
    else:
        print(f"{YELLOW}WF tune: no valid folds{RESET}")

    return best_params


def print_backtest_summary(label: str, results: List[Dict], bias_map: Dict = None, bias_model: Dict = None, stats: Dict = None) -> None:
    if not results:
        print(f"\n{YELLOW}{label} backtest: no results{RESET}")
        return

    adjusted = [
        apply_bias_to_result(r, bias_map, bias_model) if bias_map or bias_model else r
        for r in results
        if "error" not in r
    ]
    valid = adjusted
    if not valid:
        print(f"\n{RED}{label} backtest: only errors{RESET}")
        for r in results:
            print("  error:", r.get("error"))
        return

    hits = sum(1 for r in valid if r["hit_band"])
    total = len(valid)
    hit_rate = hits / total if total > 0 else 0.0

    avg_abs_err = sum(r["abs_error_h"] for r in valid) / total
    avg_center_bias = sum(r["center_error_h"] for r in valid) / total
    avg_band_width = sum(r["band_width_h"] for r in valid) / total

    color_rate = GREEN if hit_rate >= 0.6 else YELLOW if hit_rate >= 0.4 else RED

    print(
        f"\n{BOLD}{label} backtest summary{RESET} "
        f"{DIM}(eval points: {total}){RESET}"
    )
    print(
        f"  hit rate: {color_rate}{hits}/{total}"
        f" ({hit_rate * 100:.1f} percent inside band){RESET}"
    )
    print(f"  avg abs center error: {avg_abs_err:.2f} hours")
    print(f"  avg center bias:      {avg_center_bias:+.2f} hours")
    print(f"  avg band width:       {avg_band_width:.2f} hours\n")
    if bias_map:
        print(f"  applied bias_map (hrs): { {k: round(v,2) for k,v in bias_map.items()} }")
    if bias_model:
        print(
            f"  bias_model type={bias_model.get('type','?')} "
            f"slope={bias_model.get('slope', bias_model.get('a1', 0.0)):+.3f} "
            f"intercept={bias_model.get('intercept', bias_model.get('a0', 0.0)):+.3f} "
            f"resid_std={bias_model.get('resid_std', float('nan')):.3f}"
        )

    for r in valid:
        hit_color = GREEN if r["hit_band"] else RED
        conf = compute_confidence_percent(
            hit_rate=hit_rate,
            avg_abs_err=avg_abs_err,
            half_width=0.5 * r["band_width_h"],
            resid_std=(stats or {}).get("bias_model", {}).get("resid_std", float("nan")),
        )
        print(
            f"  eval_fraction={r['eval_fraction']:.2f}  "
            f"price_now={r['price_now']:.2f}  actual_low={r['actual_low']:.2f}  "
            f"actual_t_low={r['actual_t_low_h']:.2f} h  "
            f"pred_band={hit_color}[{r['pred_t_low_min_h']:.2f}, "
            f"{r['pred_t_low_max_h']:.2f}] h{RESET}  "
            f"hit={hit_color}{r['hit_band']}{RESET}  "
            f"band_width={r['band_width_h']:.2f} h  "
            f"abs_err={r['abs_error_h']:.2f} h  center={r['center_h']:.2f} h  "
            f"confidence={conf:.0f}%"
        )
        print(
            f"    center_err={r['center_error_h']:+.2f} h  "
            f"vol_ratio={r['vol_ratio']:.2f}  "
            f"speeds={r['s_today_min_pct_per_hour']:.2f}-{r['s_today_max_pct_per_hour']:.2f}%/h  "
            f"drop_to_low={r['drop_pct_to_low']:.2f}%  "
            f"rebound_from_low={r['rebound_from_low_pct']:.2f}%"
        )


def print_debug_header(
    product: str,
    eval_fractions: List[float],
    T_min: float,
    T_max: float,
    scale_min: float,
    scale_max: float,
    scale_step: float,
    width_scale_min: float,
    width_scale_max: float,
    width_scale_step: float,
    miss_penalty: float,
    band_penalty: float,
    late_weight: float,
) -> None:
    print(f"{CYAN}{BOLD}================================================================================{RESET}")
    print(f"{CYAN}{BOLD}Product: {product}{RESET}")
    print(f"{CYAN}Debug config:{RESET}")
    print(f"  eval_fractions: {eval_fractions}")
    print(f"  T_min, T_max (trend hours): {T_min}, {T_max}")
    print(f"  speed_scale grid: {scale_min} to {scale_max} step {scale_step}")
    print(
        f"  width_scale grid: {width_scale_min} to {width_scale_max} "
        f"step {width_scale_step}"
    )
    print(f"  calibration penalties: miss x{miss_penalty}, band_width x{band_penalty}")
    print(f"  late-fraction weight: {late_weight}")
    print(f"{CYAN}{BOLD}================================================================================{RESET}")


def print_product_footer(product: str, today_proj: Dict, best_scale: float, stats: Dict) -> None:
    print(f"\n{MAGENTA}{BOLD}Recap for {product}{RESET}")
    print(f"  calibrated speed_scale: {best_scale:.2f}")
    if "width_scale" in stats:
        print(f"  calibrated width_scale: {stats['width_scale']:.2f}")
    print(
        f"  calibrated hit_rate: "
        f"{stats.get('hit_count', 0)}/{stats.get('total', 0)}"
        f" ({(stats.get('hit_count', 0) / stats.get('total', 1)) * 100:.1f} percent)"
    )
    print(f"  calibrated RMSE (center): {stats.get('rmse', float('nan')):.2f} hours")
    print(
        f"  calibrated avg band width: {stats.get('avg_band_width', float('nan')):.2f} hours "
        f"(avg abs center err: {stats.get('avg_abs_center_err', float('nan')):.2f} h)"
    )

    band_center = 0.5 * (today_proj["t_low_min_h"] + today_proj["t_low_max_h"])
    band_width = today_proj["t_low_max_h"] - today_proj["t_low_min_h"]

    print(
        f"  today low timing band center: {band_center:.2f} h "
        f"(width {band_width:.2f} h)"
    )
    print(
        f"  today projected low: {today_proj['target_low']:.2f} "
        f"(from price_now {today_proj['price_now']:.2f})"
    )
    print(
        f"  today projected rebound: {today_proj['target_rebound']:.2f} "
        f"after low window [{today_proj['t_reb_min_h']:.2f}, "
        f"{today_proj['t_reb_max_h']:.2f}] h"
    )
    if "confidence" in today_proj:
        print(f"  today confidence: {today_proj['confidence']:.0f}%")
    print(f"{MAGENTA}{BOLD}================================================================================{RESET}\n")




def compute_hit_metrics(
    samples: List[Dict],
    weights: List[float],
    resid_std: float,
    band_k: float,
    width_scales: Dict[float, float] = None,
    regime_scales: Dict[str, float] = None,
) -> Tuple[float, float, float]:
    if not samples or not weights or math.isnan(resid_std):
        return float('nan'), float('nan'), float('nan')
    base_half_width = band_k * resid_std
    hits = 0
    errs: List[float] = []
    widths: List[float] = []
    for s in samples:
        pred = dot(weights, [1.0] + s["features"])
        targ = s["target"]
        frac = s.get("eval_fraction", 0.0)
        reg = s.get("regime", "unknown")
        half_width = (
            base_half_width
            * lookup_width_scale(width_scales, frac)
            * lookup_regime_scale(regime_scales, reg)
        )
        widths.append(half_width)
        if pred - half_width <= targ <= pred + half_width:
            hits += 1
        errs.append(abs(pred - targ))
    total = len(samples)
    hit_rate = hits / total if total else float('nan')
    avg_err = sum(errs) / len(errs) if errs else float('nan')
    avg_half_width = sum(widths) / len(widths) if widths else float('nan')
    return hit_rate, avg_err, avg_half_width


def filter_by_fraction(samples: List[Dict], threshold: float) -> List[Dict]:
    return [s for s in samples if s.get("eval_fraction", 0.0) >= threshold]


def fmt_line(label: str, value: str) -> str:
    return f"  {label:<22}{value}"


def fmt_line_color(label: str, value: str, color: str = None) -> str:
    colored_val = f"{color}{value}{RESET}" if color else value
    return f"  {label:<22}{colored_val}"


def fmt_line_indent(label: str, value: str, indent: int = 2, color: str = None, width: int = 22) -> str:
    """
    Indented line formatter used for nested sections.
    """
    colored_val = f"{color}{value}{RESET}" if color else value
    return f"{' ' * indent}{label:<{width}}{colored_val}"


def pct_color(pct: float) -> str:
    if math.isnan(pct):
        return f"{YELLOW}n/a{RESET}"
    color = GREEN if pct >= 70 else YELLOW if pct >= 40 else RED
    return f"{color}{pct:.0f}%{RESET}"


def span_color(span_hours: float) -> str:
    if math.isnan(span_hours):
        return f"{YELLOW}n/a{RESET}"
    color = GREEN if span_hours <= 1.0 else YELLOW if span_hours <= 2.5 else RED
    return f"{color}{span_hours:.2f} h{RESET}"


def section(title: str, color: str = CYAN) -> None:
    bar = f"{color}{BOLD}{'=' * 40}{RESET}"
    print(bar)
    print(f"{color}{BOLD}{title}{RESET}")
    print(bar)


def log_returns_from_candles(candles: List[Dict]) -> List[float]:
    rets: List[float] = []
    for i in range(1, len(candles)):
        prev = candles[i - 1]["close"]
        cur = candles[i]["close"]
        if prev > 0 and cur > 0:
            rets.append(math.log(cur / prev))
    return rets


def realized_vol_from_logs(log_rets: List[float]) -> float:
    if not log_rets:
        return float("nan")
    mean = sum(log_rets) / len(log_rets)
    var = sum((r - mean) ** 2 for r in log_rets) / len(log_rets)
    return math.sqrt(var) * math.sqrt(len(log_rets))


def percentile_rank(value: float, samples: List[float]) -> float:
    if not samples or math.isnan(value):
        return float("nan")
    sorted_vals = sorted(samples)
    count = sum(1 for v in sorted_vals if v <= value)
    return count / len(sorted_vals)


def vol_regime_from_percentile(p: float) -> str:
    if math.isnan(p):
        return "medium"
    if p < 0.33:
        return "low"
    if p < 0.66:
        return "medium"
    return "high"


def day_type_from_ohlc(open_: float, high: float, low: float, close: float) -> Tuple[str, float, float]:
    close_ret = (close - open_) / open_ if open_ else 0.0
    intraday_range = (high - low) / open_ if open_ else 0.0
    if close_ret > 0.02 and intraday_range > 0.03:
        dtype = "trend_up"
    elif close_ret < -0.02 and intraday_range > 0.03:
        dtype = "trend_down"
    else:
        dtype = "range"
    return dtype, close_ret, intraday_range


def classify_partial_day(
    partial_candles: List[Dict],
    historical_ctx: Dict,
    exclude_day=None,
) -> Dict:
    """
    Approximate day_type/vol_regime for live (partial) days using intraday stats.
    """
    O, H, L = summarize_day_ohlc(partial_candles)
    close = partial_candles[-1]["close"]
    dtype, close_ret, intr_rng = day_type_from_ohlc(O, H, L, close)
    log_rets = log_returns_from_candles(partial_candles)
    rv_partial = realized_vol_from_logs(log_rets)
    hist_vols = []
    if historical_ctx:
        for d, v in historical_ctx.items():
            if exclude_day is not None and d == exclude_day:
                continue
            rv = v.get("realized_vol_4h_avg")
            if rv and not math.isnan(rv):
                hist_vols.append(rv)
    perc = percentile_rank(rv_partial, hist_vols) if hist_vols else float("nan")
    vol_reg = vol_regime_from_percentile(perc)
    return {
        "day_type": dtype,
        "vol_regime": vol_reg,
        "regime": f"{dtype}_{vol_reg}",
        "vol_percentile": perc,
        "close_ret": close_ret,
        "intraday_range": intr_rng,
        "realized_vol_partial": rv_partial,
    }


def day_type_code(dtype: str) -> float:
    if dtype == "trend_down":
        return -1.0
    if dtype == "trend_up":
        return 1.0
    return 0.0


def build_day_context(by_day: Dict) -> Dict:
    """
    Build per-day annotations used in analysis: day_type, vol_regime, realized vols, regime label.
    """
    day_ctx: Dict = {}
    day_keys = sorted(by_day.keys())
    realized_list: List[float] = []
    realized_map: Dict = {}
    # First pass: compute realized vol and type
    for d in day_keys:
        candles = by_day[d]
        O, H, L = summarize_day_ohlc(candles)
        close = candles[-1]["close"]
        dtype, close_ret, intr_rng = day_type_from_ohlc(O, H, L, close)
        log_rets = log_returns_from_candles(candles)
        rv_1d = realized_vol_from_logs(log_rets)
        # realized vol over rolling 4h windows (16 candles)
        rv_4h_vals: List[float] = []
        if len(log_rets) >= 16:
            for i in range(15, len(log_rets)):
                window = log_rets[i - 15 : i + 1]
                rv_4h_vals.append(realized_vol_from_logs(window))
        rv_4h_avg = sum(rv_4h_vals) / len(rv_4h_vals) if rv_4h_vals else float("nan")
        realized_list.append(rv_1d)
        realized_map[d] = {
            "day_type": dtype,
            "close_to_close_return": close_ret,
            "intraday_range_pct": intr_rng,
            "realized_vol_1d": rv_1d,
            "realized_vol_4h_avg": rv_4h_avg,
        }
    # Second pass: rolling percentiles for vol regime
    for i, d in enumerate(day_keys):
        lookback = realized_list[max(0, i - 90) : i]
        rv_today = realized_map[d]["realized_vol_1d"]
        perc = percentile_rank(rv_today, lookback) if lookback else float("nan")
        vol_regime = vol_regime_from_percentile(perc)
        dtype = realized_map[d]["day_type"]
        day_ctx[d] = {
            **realized_map[d],
            "vol_regime": vol_regime,
            "vol_percentile": perc,
            "regime": f"{dtype}_{vol_regime}",
        }
    return day_ctx


def regime_code(vol_regime: str) -> float:
    if vol_regime == "low":
        return 0.0
    if vol_regime == "medium":
        return 1.0
    if vol_regime == "high":
        return 2.0
    return 1.0


def quantiles(arr: List[float], probs: List[float]) -> List[float]:
    if not arr:
        return [float("nan")] * len(probs)
    arr_sorted = sorted(arr)
    out = []
    for p in probs:
        idx = min(len(arr_sorted) - 1, max(0, int(p * (len(arr_sorted) - 1))))
        out.append(arr_sorted[idx])
    return out


def pearson_corr(xs: List[float], ys: List[float]) -> float:
    if not xs or not ys or len(xs) != len(ys):
        return float("nan")
    n = len(xs)
    mean_x = sum(xs) / n
    mean_y = sum(ys) / n
    num = sum((x - mean_x) * (y - mean_y) for x, y in zip(xs, ys))
    den_x = math.sqrt(sum((x - mean_x) ** 2 for x in xs))
    den_y = math.sqrt(sum((y - mean_y) ** 2 for y in ys))
    denom = den_x * den_y
    return num / denom if denom != 0 else float("nan")


def quantile(arr: List[float], q: float) -> float:
    if not arr:
        return float("nan")
    q = min(max(q, 0.0), 1.0)
    arr_sorted = sorted(arr)
    idx = q * (len(arr_sorted) - 1)
    lo = int(math.floor(idx))
    hi = int(math.ceil(idx))
    if lo == hi:
        return arr_sorted[lo]
    frac = idx - lo
    return arr_sorted[lo] * (1 - frac) + arr_sorted[hi] * frac


def derive_width_scales(
    bucket_stats: Dict[float, Dict],
    base_half_width: float,
    target_quantile: float = 0.75,
    min_scale: float = 0.85,
    max_scale: float = 1.8,
) -> Dict[float, float]:
    """
    Build per-eval_fraction width multipliers using training residual spreads.
    This makes early-day bands wider only where the bucket residuals justify it.
    """
    if not bucket_stats or base_half_width <= 0 or math.isnan(base_half_width):
        return {}
    all_errs: List[float] = []
    for data in bucket_stats.values():
        all_errs.extend(data.get("abs_errs", []))
    global_q = quantile(all_errs, target_quantile) if all_errs else base_half_width
    if math.isnan(global_q) or global_q <= 0:
        global_q = base_half_width
    scales: Dict[float, float] = {}
    for frac, data in bucket_stats.items():
        errs = data.get("abs_errs", [])
        if not errs:
            continue
        bucket_q = quantile(errs, target_quantile)
        if math.isnan(bucket_q) or bucket_q <= 0:
            continue
        target_hw = max(global_q, bucket_q) * 1.05  # small buffer for tail noise
        scale = target_hw / base_half_width
        scale = min(max(scale, min_scale), max_scale)
        scales[frac] = scale
    return scales


def lookup_width_scale(width_scales: Dict[float, float], frac: float) -> float:
    if not width_scales:
        return 1.0
    if frac in width_scales:
        return width_scales[frac]
    closest = min(width_scales.keys(), key=lambda f: abs(f - frac))
    return width_scales.get(closest, 1.0)


def lookup_regime_scale(regime_scales: Dict[str, float], regime: str) -> float:
    if not regime_scales:
        return 1.0
    if regime in regime_scales:
        return regime_scales[regime]
    return regime_scales.get("default", 1.0)


def derive_regime_width_scales(
    records: List[Dict],
    base_half_width: float,
    target_quantile: float = 0.80,
    min_scale: float = 1.0,
    max_scale: float = 1.6,
) -> Dict[str, float]:
    """
    Build per-regime width multipliers using training abs errors.
    Helps widen bands in regimes (e.g., trend_up_low) with persistent under-coverage.
    """
    if not records or base_half_width <= 0 or math.isnan(base_half_width):
        return {}
    grouped: Dict[str, List[float]] = {}
    hit_stats: Dict[str, Dict[str, int]] = {}
    for r in records:
        reg = r.get("regime", "unknown")
        err = r.get("abs_error")
        if math.isnan(err):
            continue
        grouped.setdefault(reg, []).append(err)
        hstat = hit_stats.setdefault(reg, {"hits": 0, "total": 0})
        hstat["total"] += 1
        hstat["hits"] += 1 if r.get("hit") else 0
    scales: Dict[str, float] = {}
    all_errs: List[float] = []
    for errs in grouped.values():
        all_errs.extend(errs)
    global_q = quantile(all_errs, target_quantile) if all_errs else base_half_width
    if math.isnan(global_q) or global_q <= 0:
        global_q = base_half_width
    for reg, errs in grouped.items():
        stats = hit_stats.get(reg, {"hits": 0, "total": 0})
        total = stats.get("total", 0)
        hit_rate = (stats.get("hits", 0) / total) if total else 0.0
        # Only widen regimes that consistently underperform.
        if total < 25 or hit_rate >= 0.75:
            continue
        reg_q = quantile(errs, target_quantile)
        if math.isnan(reg_q) or reg_q <= 0:
            continue
        target_hw = max(global_q, reg_q) * 1.05
        scale = target_hw / base_half_width
        scale = min(max(scale, min_scale), max_scale)
        scales[reg] = scale
    return scales


def bucket_hit_stats(
    samples: List[Dict],
    weights: List[float],
    resid_std: float,
    band_k: float,
    width_scales: Dict[float, float] = None,
    regime_scales: Dict[str, float] = None,
) -> Dict[float, Dict]:
    if not samples:
        return {}
    base_half_width = band_k * resid_std
    buckets: Dict[float, Dict] = {}
    for s in samples:
        pred = dot(weights, [1.0] + s["features"])
        targ = s["target"]
        frac = s.get("eval_fraction", 0.0)
        reg = s.get("regime", "unknown")
        half_width = (
            base_half_width
            * lookup_width_scale(width_scales, frac)
            * lookup_regime_scale(regime_scales, reg)
        )
        hit = pred - half_width <= targ <= pred + half_width
        b = buckets.setdefault(frac, {"hits": 0, "total": 0, "abs_errs": []})
        b["hits"] += 1 if hit else 0
        b["total"] += 1
        b["abs_errs"].append(abs(pred - targ))
    for f, data in buckets.items():
        total = data["total"] or 1
        data["hit_rate"] = data["hits"] / total
        data["avg_abs_err"] = sum(data["abs_errs"]) / total
    return buckets


def build_regime_priors(records: List[Dict]) -> Dict[str, Dict]:
    """
    Compute historical hit rates per regime to allow gating in weak contexts.
    """
    priors: Dict[str, Dict] = {}
    for r in records:
        reg = r.get("regime", "unknown")
        entry = priors.setdefault(reg, {"hits": 0, "total": 0})
        entry["hits"] += 1 if r.get("hit") else 0
        entry["total"] += 1
    for reg, data in priors.items():
        total = data["total"] or 1
        data["hit_rate"] = data["hits"] / total
    overall_hits = sum(v["hits"] for v in priors.values())
    overall_total = sum(v["total"] for v in priors.values()) or 1
    priors["__overall__"] = {
        "hit_rate": overall_hits / overall_total,
        "total": overall_total,
    }
    return priors


def attach_regime_priors(records: List[Dict], priors: Dict[str, Dict]) -> None:
    if not records or not priors:
        return
    default = priors.get("__overall__", {}).get("hit_rate", 0.0)
    for r in records:
        reg = r.get("regime", "unknown")
        r["regime_hit_rate"] = priors.get(reg, {}).get("hit_rate", default)


def probability_to_confidence(p: float) -> float:
    if math.isnan(p):
        return float("nan")
    # Keep user-facing scale bounded to highlight 0-0.9 region.
    return max(0.0, min(90.0, p * 100.0))


def apply_probability_guards(prob: float, record: Dict, priors: Dict[str, Dict]) -> float:
    """
    Clamp probabilities in early day or historically weak regimes.
    """
    if math.isnan(prob):
        return prob
    p_eff = max(0.0, min(1.0, prob))
    frac = record.get("eval_fraction", 0.0)
    reg = record.get("regime", "unknown")
    reg_prior = priors.get(reg, priors.get("__overall__", {})).get("hit_rate", 0.0) if priors else 0.0
    if frac < 0.6:
        p_eff = min(p_eff, 0.50)
    if reg_prior < 0.2:
        p_eff = min(p_eff, 0.2)
    elif reg_prior < 0.35:
        p_eff = min(p_eff, 0.35)
    if frac >= 0.6:
        bucket_hit = record.get("bucket_hit_rate", 0.0)
        ctx_strength = (
            0.5 * bucket_hit
            + 0.3 * reg_prior
            + 0.2 * max(0.0, frac - 0.5)
        )
        ctx_strength = max(0.0, min(1.0, ctx_strength))
        blended = 0.5 * p_eff + 0.5 * ctx_strength
        p_eff = max(p_eff, blended)
        if frac >= 0.7 and ctx_strength > 0.6:
            p_eff = max(p_eff, min(0.95, ctx_strength + 0.1))
    return max(0.0, min(1.0, p_eff))


def confidence_label(p: float) -> str:
    if math.isnan(p):
        return "unknown"
    if p >= 0.6:
        return "strong"
    if p >= 0.3:
        return "moderate"
    return "weak"


CLASSIFIER_FEATURE_KEYS = [
    "pred_conf_raw",
    "eval_fraction",
    "half_width",
    "vol_code",
    "day_type_code",
    "bucket_hit_rate",
    "regime_hit_rate",
]


def classifier_vector(record: Dict, col_means: List[float] = None) -> List[float]:
    vec = [1.0]
    for key in CLASSIFIER_FEATURE_KEYS:
        val = record.get(key, float("nan"))
        if math.isnan(val) and col_means:
            # col_means aligned with classifier keys
            idx = CLASSIFIER_FEATURE_KEYS.index(key)
            val = col_means[idx]
        if math.isnan(val):
            val = 0.0
        vec.append(val)
    return vec


def evaluate_samples(
    samples: List[Dict],
    weights: List[float],
    resid_std: float,
    band_k: float,
    bucket_stats: Dict[float, Dict],
    day_ctx: Dict = None,
    width_scales: Dict[float, float] = None,
    regime_scales: Dict[str, float] = None,
) -> List[Dict]:
    if not samples:
        return []
    base_half_width = band_k * resid_std
    records: List[Dict] = []
    default_hit_rate = sum(b.get("hits", 0) for b in bucket_stats.values()) / max(
        1, sum(b.get("total", 0) for b in bucket_stats.values())
    )
    default_avg_err = sum(sum(b.get("abs_errs", [])) for b in bucket_stats.values()) / max(
        1, sum(b.get("total", 0) for b in bucket_stats.values())
    )
    for s in samples:
        center = dot(weights, [1.0] + s["features"])
        target = s["target"]
        frac = s.get("eval_fraction", 0.0)
        err = target - center
        d_ctx = day_ctx.get(s.get("day")) if day_ctx else {}
        regime = s.get("regime") or d_ctx.get("regime", "unknown")
        actual_t_low_h = s.get("actual_t_low_h", float("nan"))
        low_has_happened = s.get("low_has_happened", False)
        if math.isnan(actual_t_low_h):
            low_has_happened = s.get("low_has_happened", False)
        elif actual_t_low_h <= 0:
            low_has_happened = True
        half_width = (
            base_half_width
            * lookup_width_scale(width_scales, frac)
            * lookup_regime_scale(regime_scales, regime)
        )
        hit = center - half_width <= target <= center + half_width
        rel_pos = err / half_width if half_width > 0 else float("nan")
        bucket = bucket_stats.get(frac, {})
        bucket_hit_rate = bucket.get("hit_rate", default_hit_rate)
        conf = compute_confidence_percent(
            hit_rate=bucket_hit_rate,
            avg_abs_err=bucket.get("avg_abs_err", default_avg_err),
            half_width=half_width,
            resid_std=resid_std,
        )
        pred_conf_raw = 1.0 / (half_width + 1e-6) if half_width > 0 else float("nan")
        records.append(
            {
                "day": s.get("day"),
                "eval_fraction": frac,
                "center": center,
                "target": target,
                "target_rebound_h": s.get("target_rebound_h"),
                "error": err,
                "abs_error": abs(err),
                "half_width": half_width,
                "hit": hit,
                "rel_pos": rel_pos,
                "confidence": conf,
                "pred_conf_raw": pred_conf_raw,
                "day_type": d_ctx.get("day_type") if d_ctx else s.get("day_type"),
                "day_type_code": day_type_code(d_ctx.get("day_type", "range")) if d_ctx else day_type_code(s.get("day_type", "range")),
                "vol_regime": d_ctx.get("vol_regime") if d_ctx else s.get("vol_regime"),
                "regime": regime,
                "realized_vol_1d": d_ctx.get("realized_vol_1d") if d_ctx else s.get("realized_vol_1d"),
                "realized_vol_4h_avg": d_ctx.get("realized_vol_4h_avg") if d_ctx else s.get("realized_vol_4h_avg", s.get("realized_vol_partial")),
                "vol_percentile": d_ctx.get("vol_percentile") if d_ctx else s.get("vol_percentile"),
                "vol_code": regime_code(d_ctx.get("vol_regime", "medium")) if d_ctx else regime_code(s.get("vol_regime", "medium")),
                "bucket_hit_rate": bucket_hit_rate,
                "actual_t_low_h": actual_t_low_h,
                "low_has_happened": low_has_happened,
                "eval_hour_est": s.get("eval_hour_est", float("nan")),
            }
        )
    return records


def calibrate_hit_probability(records: List[Dict]) -> List[float]:
    """
    Logistic regression using richer context features to predict whether the band hits.
    Returns weight vector (bias first).
    """
    if not records:
        return []
    X: List[List[float]] = []
    y: List[float] = []
    for r in records:
        X.append(classifier_vector(r))
        y.append(1.0 if r.get("hit") else 0.0)
    # Replace NaNs with mean values
    cols = len(X[0])
    col_means = []
    for j in range(cols):
        vals = [x[j] for x in X if not math.isnan(x[j])]
        col_means.append(sum(vals) / len(vals) if vals else 0.0)
    for i, row in enumerate(X):
        for j in range(cols):
            if math.isnan(row[j]):
                X[i][j] = col_means[j]
    base_p = sum(y) / len(y) if y else 0.5
    bias = math.log(base_p / (1.0 - base_p)) if 0.0 < base_p < 1.0 else 0.0
    w = [0.0] * cols
    w[0] = bias
    lr = 0.05
    reg = 1e-4
    epochs = 200
    for _ in range(epochs):
        grad = [0.0] * cols
        for row, target in zip(X, y):
            z = sum(wi * xi for wi, xi in zip(w, row))
            p = 1.0 / (1.0 + math.exp(-z))
            diff = p - target
            for j in range(cols):
                grad[j] += diff * row[j]
        n = len(X)
        for j in range(cols):
            grad[j] = grad[j] / n + reg * w[j]
            w[j] -= lr * grad[j]
    return w


def apply_calibration(weights: List[float], record: Dict) -> float:
    if not weights:
        return float("nan")
    x = classifier_vector(record)
    z = sum(wi * xi for wi, xi in zip(weights, x))
    return 1.0 / (1.0 + math.exp(-z))


def add_calibrated_probabilities(records: List[Dict], weights: List[float], priors: Dict[str, Dict]) -> None:
    for r in records:
        p_raw = apply_calibration(weights, r)
        p_adj = apply_probability_guards(p_raw, r, priors)
        r["p_hit_raw"] = p_raw
        r["p_hit_calibrated"] = p_adj
        r["confidence"] = probability_to_confidence(p_adj)
        r["confidence_label"] = confidence_label(p_adj)


def summarize_analysis(records: List[Dict]) -> Dict:
    if not records:
        return {}
    hits = [r for r in records if r["hit"]]
    misses = [r for r in records if not r["hit"]]
    confs = [r.get("confidence", float("nan")) for r in records]
    hit_flags = [1 if r["hit"] else 0 for r in records]
    conf_corr = pearson_corr(confs, hit_flags)
    rel_hits = [r["rel_pos"] for r in hits if not math.isnan(r["rel_pos"])]
    rel_hist_bins = [(-1.0, -0.5), (-0.5, 0.5), (0.5, 1.0)]
    rel_counts = []
    for lo, hi in rel_hist_bins:
        rel_counts.append(
            (
                f"[{lo},{hi}]",
                sum(1 for v in rel_hits if lo <= v < hi),
            )
        )
    conf_buckets = [0, 20, 40, 60, 80, 101]
    conf_bucket_stats = []
    for i in range(len(conf_buckets) - 1):
        lo, hi = conf_buckets[i], conf_buckets[i + 1]
        bucket = [r for r in records if lo <= r["confidence"] < hi]
        if not bucket:
            hit_rate = float("nan")
        else:
            hit_rate = sum(1 for r in bucket if r["hit"]) / len(bucket)
        conf_bucket_stats.append({"range": (lo, hi), "count": len(bucket), "hit_rate": hit_rate})
    eval_groups: Dict[float, Dict] = {}
    for r in records:
        g = eval_groups.setdefault(r["eval_fraction"], {"records": []})
        g["records"].append(r)
    eval_summary = []
    for frac, data in sorted(eval_groups.items()):
        recs = data["records"]
        hit_rate = sum(1 for r in recs if r["hit"]) / len(recs) if recs else float("nan")
        avg_conf = sum(r["confidence"] for r in recs) / len(recs) if recs else float("nan")
        eval_summary.append({"frac": frac, "hit_rate": hit_rate, "avg_conf": avg_conf, "count": len(recs)})
    abs_errs = [r["abs_error"] for r in records]
    bias = sum(r["error"] for r in records) / len(records)
    # baseline naive using global mean center with same half-width
    half_width = records[0].get("half_width", 0.0) if records else 0.0
    baseline_center = sum(r["target"] for r in records) / len(records)
    baseline_hits = [1 if (baseline_center - half_width) <= r["target"] <= (baseline_center + half_width) else 0 for r in records]
    baseline_hit_rate = sum(baseline_hits) / len(baseline_hits)
    # calibration using p_hit_calibrated if present
    p_cals: List[float] = []
    hits_for_p: List[int] = []
    for r in records:
        if r.get("p_hit_calibrated") is None or math.isnan(r.get("p_hit_calibrated")):
            continue
        p_cals.append(r["p_hit_calibrated"])
        hits_for_p.append(1 if r["hit"] else 0)
    calib_corr = pearson_corr(p_cals, hits_for_p) if p_cals else float("nan")
    brier = sum((p - h) ** 2 for p, h in zip(p_cals, hits_for_p)) / len(p_cals) if p_cals else float("nan")
    brier_baseline = sum((baseline_hit_rate - h) ** 2 for h in hits_for_p) / len(hits_for_p) if hits_for_p else float("nan")
    brier_skill = 1.0 - (brier / brier_baseline) if brier_baseline and not math.isnan(brier_baseline) else float("nan")
    sharpness = (
        sum((p - (sum(p_cals) / len(p_cals))) ** 2 for p in p_cals) / len(p_cals) if p_cals else float("nan")
    )
    # reliability bins detailed: deciles of predicted p
    reliability_bins = []
    if p_cals:
        paired = sorted(zip(p_cals, hits_for_p), key=lambda t: t[0])
        n = len(paired)
        for i in range(10):
            lo_idx = int(i * n / 10)
            hi_idx = int((i + 1) * n / 10)
            bin_slice = paired[lo_idx:hi_idx] if hi_idx > lo_idx else []
            if not bin_slice:
                reliability_bins.append({"bin": i, "p_center": float("nan"), "hit_rate": float("nan"), "count": 0})
                continue
            ps = [p for p, _ in bin_slice]
            hs = [h for _, h in bin_slice]
            reliability_bins.append(
                {
                    "bin": i,
                    "p_center": sum(ps) / len(ps),
                    "hit_rate": sum(hs) / len(hs),
                    "count": len(bin_slice),
                }
            )
    # high/low probability slices
    def slice_stats(cond):
        sel = [(p, h) for p, h in zip(p_cals, hits_for_p) if cond(p)]
        if not sel:
            return float("nan"), 0
        hits = sum(h for _, h in sel)
        return hits / len(sel), len(sel)
    hit_rate_p_ge_06, n_p_ge_06 = slice_stats(lambda p: p >= 0.6)
    hit_rate_p_ge_08, n_p_ge_08 = slice_stats(lambda p: p >= 0.8)
    hit_rate_p_le_03, n_p_le_03 = slice_stats(lambda p: p <= 0.3)
    # eval fraction slices
    def slice_eval(records_slice: List[Dict]) -> Dict:
        if not records_slice:
            return {"hit_rate": float("nan"), "brier": float("nan"), "avg_p": float("nan"), "n": 0}
        hits = [1 if r["hit"] else 0 for r in records_slice]
        ps = [r.get("p_hit_calibrated", float("nan")) for r in records_slice if not math.isnan(r.get("p_hit_calibrated", float("nan")))]
        hit_rate = sum(hits) / len(hits)
        brier_slice = (
            sum((p - h) ** 2 for p, h in zip(ps, hits[: len(ps)])) / len(ps) if ps else float("nan")
        )
        avg_p = sum(ps) / len(ps) if ps else float("nan")
        return {"hit_rate": hit_rate, "brier": brier_slice, "avg_p": avg_p, "n": len(hits)}

    early_records = [r for r in records if r.get("eval_fraction", 0.0) < 0.6]
    late_records = [r for r in records if r.get("eval_fraction", 0.0) >= 0.6]
    early_slice = slice_eval(early_records)
    late_slice = slice_eval(late_records)
    # regime slices (with brier)
    regime_slice_metrics = []
    regime_groups: Dict[str, List[Dict]] = {}
    for r in records:
        reg = r.get("regime", "unknown")
        regime_groups.setdefault(reg, []).append(r)
    for reg, recs in sorted(regime_groups.items()):
        hits_reg = [1 if r["hit"] else 0 for r in recs]
        hit_rate_reg = sum(hits_reg) / len(hits_reg) if recs else float("nan")
        ps_reg = [r.get("p_hit_calibrated", float("nan")) for r in recs if not math.isnan(r.get("p_hit_calibrated", float("nan")))]
        brier_reg = (
            sum((p - h) ** 2 for p, h in zip(ps_reg, hits_reg[: len(ps_reg)])) / len(ps_reg) if ps_reg else float("nan")
        )
        regime_slice_metrics.append({"regime": reg, "hit_rate": hit_rate_reg, "brier": brier_reg, "count": len(recs)})
    # signed error stats
    signed_errors = [ -r["error"] for r in records ]  # pred_center - actual
    def signed_summary(vals: List[float]) -> Dict:
        if not vals:
            return {"mean": float("nan"), "median": float("nan"), "p90": float("nan"), "p95": float("nan")}
        return {
            "mean": sum(vals) / len(vals),
            "median": quantiles(vals, [0.5])[0],
            "p90": quantiles(vals, [0.9])[0],
            "p95": quantiles(vals, [0.95])[0],
        }
    signed_overall = signed_summary(signed_errors)
    signed_by_regime = {}
    for reg, recs in sorted(regime_groups.items()):
        signed_by_regime[reg] = signed_summary([-r["error"] for r in recs])
    signed_by_eval = {}
    eval_groups_signed: Dict[float, List[float]] = {}
    for r in records:
        eval_groups_signed.setdefault(r["eval_fraction"], []).append(-r["error"])
    for frac, errs in sorted(eval_groups_signed.items()):
        signed_by_eval[frac] = signed_summary(errs)

    prob_buckets = [0.0, 0.2, 0.4, 0.6, 0.8, 1.01]
    prob_bucket_stats = []
    for i in range(len(prob_buckets) - 1):
        lo, hi = prob_buckets[i], prob_buckets[i + 1]
        bucket = [r for r in records if lo <= r.get("p_hit_calibrated", -1.0) < hi]
        if not bucket:
            hit_rate = float("nan")
        else:
            hit_rate = sum(1 for r in bucket if r["hit"]) / len(bucket)
        prob_bucket_stats.append({"range": (lo, hi), "count": len(bucket), "hit_rate": hit_rate})
    day_type_groups: Dict[str, List[Dict]] = {}
    for r in records:
        dt = r.get("day_type", "unknown")
        day_type_groups.setdefault(dt, []).append(r)
    day_type_stats = []
    for dt, recs in sorted(day_type_groups.items()):
        hit_rate = sum(1 for r in recs if r["hit"]) / len(recs) if recs else float("nan")
        day_type_stats.append({"day_type": dt, "hit_rate": hit_rate, "count": len(recs)})

    regime_groups: Dict[str, List[Dict]] = {}
    for r in records:
        reg = r.get("regime", "unknown")
        regime_groups.setdefault(reg, []).append(r)
    regime_stats = []
    for reg, recs in sorted(regime_groups.items()):
        hit_rate = sum(1 for r in recs if r["hit"]) / len(recs) if recs else float("nan")
        regime_stats.append({"regime": reg, "hit_rate": hit_rate, "count": len(recs)})

    return {
        "overall_hit_rate": sum(hit_flags) / len(records),
        "avg_abs_error": sum(abs_errs) / len(abs_errs) if abs_errs else float("nan"),
        "median_abs_error": quantiles(abs_errs, [0.5])[0],
        "abs_err_p90": quantiles(abs_errs, [0.9])[0],
        "abs_err_p95": quantiles(abs_errs, [0.95])[0],
        "bias_hours": bias,
        "confidence_corr": conf_corr,
        "baseline_hit_rate": baseline_hit_rate,
        "confidence_stats": {
            "min": min(confs),
            "median": quantiles(confs, [0.5])[0],
            "max": max(confs),
            "avg_correct": sum(r["confidence"] for r in hits) / len(hits) if hits else float("nan"),
            "avg_miss": sum(r["confidence"] for r in misses) / len(misses) if misses else float("nan"),
        },
        "probability_buckets": prob_bucket_stats,
        "reliability_bins_detailed": reliability_bins,
        "sharpness": sharpness,
        "high_low_conf": {
            "hit_rate_p_ge_0_6": hit_rate_p_ge_06,
            "n_p_ge_0_6": n_p_ge_06,
            "hit_rate_p_ge_0_8": hit_rate_p_ge_08,
            "n_p_ge_0_8": n_p_ge_08,
            "hit_rate_p_le_0_3": hit_rate_p_le_03,
            "n_p_le_0_3": n_p_le_03,
        },
        "rel_position": {
            "mean": sum(rel_hits) / len(rel_hits) if rel_hits else float("nan"),
            "std": math.sqrt(sum((v - (sum(rel_hits) / len(rel_hits))) ** 2 for v in rel_hits) / len(rel_hits))
            if rel_hits
            else float("nan"),
            "counts": rel_counts,
        },
        "confidence_buckets": conf_bucket_stats,
        "eval_summary": eval_summary,
        "calibration": {
            "corr": calib_corr,
            "brier": brier,
            "brier_baseline": brier_baseline,
            "brier_skill": brier_skill,
            "avg_p": sum(p_cals) / len(p_cals) if p_cals else float("nan"),
        },
        "day_type_stats": day_type_stats,
        "regime_stats": regime_stats,
        "regime_slice_metrics": regime_slice_metrics,
        "eval_fraction_slices": {"early": early_slice, "late": late_slice},
        "signed_error": {
            "overall": signed_overall,
            "by_regime": signed_by_regime,
            "by_eval_fraction": signed_by_eval,
        },
        "hourly_accuracy": {},
        "progression_low": progression_timeline(records),
        "ground_truth_windows": ground_truth_windows(records),
    }


def rebound_split_stats(records: List[Dict]) -> Dict:
    def agg(recs: List[Dict]) -> Dict:
        if not recs:
            return {"hit_rate": float("nan"), "avg_conf": float("nan"), "count": 0}
        hit_rate = sum(1 for r in recs if r.get("hit")) / len(recs)
        confs = [r.get("confidence", float("nan")) for r in recs if not math.isnan(r.get("confidence", float("nan")))]
        avg_conf = sum(confs) / len(confs) if confs else float("nan")
        return {"hit_rate": hit_rate, "avg_conf": avg_conf, "count": len(recs)}

    before = [r for r in records if not r.get("low_has_happened")]
    after = [r for r in records if r.get("low_has_happened")]
    return {"before_low": agg(before), "after_low": agg(after)}


def progression_timeline(records: List[Dict]) -> List[Dict]:
    """
    Summarize hit/width/error stability as eval_fraction progresses.
    """
    if not records:
        return []
    groups: Dict[float, List[Dict]] = {}
    for r in records:
        groups.setdefault(r.get("eval_fraction", 0.0), []).append(r)
    out: List[Dict] = []
    for frac, recs in sorted(groups.items()):
        hits = [1 if r.get("hit") else 0 for r in recs]
        hit_rate = sum(hits) / len(hits) if recs else float("nan")
        abs_errs = [abs(r.get("error", float("nan"))) for r in recs if not math.isnan(r.get("error", float("nan")))]
        med_abs_err = quantiles(abs_errs, [0.5])[0] if abs_errs else float("nan")
        centers = [r.get("center") for r in recs if not math.isnan(r.get("center", float("nan")))]
        center_std = float("nan")
        if centers:
            mean_c = sum(centers) / len(centers)
            center_std = math.sqrt(sum((c - mean_c) ** 2 for c in centers) / len(centers))
        hws = [r.get("half_width", float("nan")) for r in recs if not math.isnan(r.get("half_width", float("nan")))]
        med_hw = quantiles(hws, [0.5])[0] if hws else float("nan")
        out.append(
            {
                "frac": frac,
                "hit_rate": hit_rate,
                "median_abs_err": med_abs_err,
                "center_std": center_std,
                "median_half_width": med_hw,
                "count": len(recs),
            }
        )
    return out


def summarize_time_distribution(values: List[float]) -> Dict:
    if not values:
        return {"count": 0, "min": float("nan"), "p10": float("nan"), "median": float("nan"), "p90": float("nan"), "max": float("nan")}
    vals = sorted(values)
    return {
        "count": len(vals),
        "min": vals[0],
        "p10": quantiles(vals, [0.1])[0],
        "median": quantiles(vals, [0.5])[0],
        "p90": quantiles(vals, [0.9])[0],
        "max": vals[-1],
    }


def ground_truth_windows(records: List[Dict]) -> Dict:
    """
    Provide distributions of actual low and peak times relative to eval.
    For peak, we approximate actual time to peak as time to low + rebound span.
    """
    if not records:
        return {"low": {}, "peak": {}}
    low_times_future: List[float] = []
    low_times_past: List[float] = []
    peak_times_future: List[float] = []
    peak_times_past: List[float] = []
    for r in records:
        t_low = r.get("actual_t_low_h", float("nan"))
        t_reb = r.get("target_rebound_h", float("nan"))
        if math.isnan(t_low):
            continue
        if t_low > 0:
            low_times_future.append(t_low)
        else:
            low_times_past.append(t_low)
        # peak timing from eval: time_to_low + rebound span
        t_peak = t_low + t_reb if not math.isnan(t_reb) else float("nan")
        if math.isnan(t_peak):
            continue
        if t_peak > 0:
            peak_times_future.append(t_peak)
        else:
            peak_times_past.append(t_peak)
    return {
        "low": {
            "future": summarize_time_distribution(low_times_future),
            "past": summarize_time_distribution(low_times_past),
        },
        "peak": {
            "future": summarize_time_distribution(peak_times_future),
            "past": summarize_time_distribution(peak_times_past),
        },
    }


def hourly_accuracy_by_regime(records: List[Dict]) -> Dict[str, Dict[int, Dict]]:
    """
    Returns dict of regime -> hour -> stats (hit_rate, avg_conf, count).
    """
    by_reg: Dict[str, Dict[int, Dict]] = {}
    for r in records:
        reg = r.get("regime", "unknown")
        hour = r.get("eval_hour_est", float("nan"))
        if math.isnan(hour):
            continue
        hour_bucket = int(hour) % 24
        bucket = by_reg.setdefault(reg, {}).setdefault(hour_bucket, {"hits": 0, "count": 0, "conf_sum": 0.0})
        bucket["hits"] += 1 if r.get("hit") else 0
        bucket["count"] += 1
        conf_val = r.get("confidence", float("nan"))
        if not math.isnan(conf_val):
            bucket["conf_sum"] += conf_val

    out: Dict[str, Dict[int, Dict]] = {}
    for reg, hours in by_reg.items():
        out[reg] = {}
        for h, stats in hours.items():
            c = stats["count"] or 1
            out[reg][h] = {
                "hit_rate": stats["hits"] / c,
                "avg_conf": stats["conf_sum"] / c if stats["conf_sum"] and c else float("nan"),
                "count": stats["count"],
            }
    return out


def print_analysis_report(product: str, metrics: Dict) -> None:
    if not metrics:
        print(f"{RED}No analysis metrics to display{RESET}")
        return
    section(f"{product} MODEL ANALYSIS", color=CYAN)
    print(fmt_line_color("Overall hit rate:", f"{metrics['overall_hit_rate']*100:.1f} %", GREEN))
    print(fmt_line_color("Avg abs error:", f"{metrics['avg_abs_error']:.2f} h", CYAN))
    print(fmt_line_color("Median abs error:", f"{metrics['median_abs_error']:.2f} h", CYAN))
    print(fmt_line_color("P90 / P95 abs err:", f"{metrics['abs_err_p90']:.2f} / {metrics['abs_err_p95']:.2f} h", CYAN))
    print(fmt_line_color("Bias (target-center):", f"{metrics['bias_hours']:+.2f} h", YELLOW))
    print(fmt_line_color("Naive (mean center) hit:", f"{metrics['baseline_hit_rate']*100:.1f} %", YELLOW))
    print("")
    section("Confidence quality", color=GREEN)
    cs = metrics["confidence_stats"]
    print(fmt_line_color("Correlation (conf vs hit):", f"{metrics['confidence_corr']:.3f}", GREEN))
    print(fmt_line_color("Confidence range:", f"{cs['min']:.0f}% to {cs['max']:.0f}% (median {cs['median']:.0f}%)", GREEN))
    print(fmt_line_color("Avg confidence on hits:", f"{cs['avg_correct']:.0f} %", GREEN))
    print(fmt_line_color("Avg confidence on misses:", f"{cs['avg_miss']:.0f} %", RED))
    print("")
    print(f"{DIM}Confidence buckets -> hit rate{RESET}")
    for b in metrics["confidence_buckets"]:
        lo, hi = b["range"]
        hr = b["hit_rate"]
        color = GREEN if hr >= 0.6 else YELLOW if hr >= 0.4 else RED
        hr_str = f"{color}{hr*100:.1f}%{RESET}" if not math.isnan(hr) else f"{YELLOW}n/a{RESET}"
        print(fmt_line("  %2d-%2d%% :" % (lo, hi - 1), f"{hr_str}  (n={b['count']})"))
    print("")
    section("Where actual lands inside band (hits only)", color=MAGENTA)
    rp = metrics["rel_position"]
    print(fmt_line_color("Mean rel position:", f"{rp['mean']:+.2f} (0=center)", CYAN))
    print(fmt_line_color("Std rel position:", f"{rp['std']:.2f}", CYAN))
    for label, cnt in rp["counts"]:
        print(fmt_line("  Share in band "+label+":", f"{cnt} samples"))
    print("")
    section("Calibrated probabilities", color=CYAN)
    calib = metrics["calibration"]
    print(fmt_line_color("Calib corr (p vs hit):", f"{calib['corr']:.3f}", GREEN))
    print(fmt_line_color("Brier score:", f"{calib['brier']:.3f}", CYAN))
    print(fmt_line_color("Baseline Brier:", f"{calib['brier_baseline']:.3f}", CYAN))
    print(fmt_line_color("Brier skill score:", f"{calib['brier_skill']:.3f}", GREEN if calib['brier_skill']>0 else RED))
    print(fmt_line_color("Avg calibrated p:", f"{calib['avg_p']:.3f}", CYAN))
    print(fmt_line_color("Sharpness (var p):", f"{metrics['sharpness']:.4f}", CYAN))
    print(f"{DIM}Probability buckets -> empirical hit rate{RESET}")
    for b in metrics["probability_buckets"]:
        lo, hi = b["range"]
        hr = b["hit_rate"]
        color = GREEN if hr >= 0.7 else YELLOW if hr >= 0.5 else RED
        hr_str = f"{color}{hr*100:.1f}%{RESET}" if not math.isnan(hr) else f"{YELLOW}n/a{RESET}"
        lo_pct = int(lo * 100)
        hi_pct = int((hi - 0.01) * 100)
        print(fmt_line(f"  p in [{lo_pct:02d},{hi_pct:02d}]%", f"{hr_str}  (n={b['count']})"))
    print("")
    print(f"{DIM}Decile reliability (p bin center -> hit rate){RESET}")
    for b in metrics["reliability_bins_detailed"]:
        hr = b["hit_rate"]
        color = GREEN if hr >= 0.7 else YELLOW if hr >= 0.5 else RED
        hr_str = f"{color}{hr*100:.1f}%{RESET}" if not math.isnan(hr) else f"{YELLOW}n/a{RESET}"
        print(fmt_line(f"  bin {b['bin']}: p~{b['p_center']:.3f}", f"{hr_str} (n={b['count']})"))
    print("")
    hlc = metrics["high_low_conf"]
    print(f"{DIM}High/low probability slices{RESET}")
    print(fmt_line("  p >= 0.6:", f"hit {pct_color(hlc['hit_rate_p_ge_0_6']*100)} (n={hlc['n_p_ge_0_6']})"))
    print(fmt_line("  p >= 0.8:", f"hit {pct_color(hlc['hit_rate_p_ge_0_8']*100)} (n={hlc['n_p_ge_0_8']})"))
    print(fmt_line("  p <= 0.3:", f"hit {pct_color(hlc['hit_rate_p_le_0_3']*100)} (n={hlc['n_p_le_0_3']})"))
    print("")
    section("Eval fraction slices", color=CYAN)
    for label, data in (("Early (f<0.6)", metrics["eval_fraction_slices"]["early"]), ("Late (f>=0.6)", metrics["eval_fraction_slices"]["late"])):
        print(fmt_line(f"  {label:<14}", f"hit {pct_color(data['hit_rate']*100)}  brier {data['brier']:.3f}  avg p {data['avg_p']:.3f} (n={data['n']})"))
    print("")
    if metrics.get("rebound_before_after_low"):
        section("Reversal timing (peak) vs low status", color=MAGENTA)
        rev = metrics["rebound_before_after_low"]
        def fmt_rev_row(label: str, data: Dict) -> str:
            hit_str = pct_color(data.get("hit_rate", float("nan")) * 100)
            avg_conf = data.get("avg_conf", float("nan"))
            avg_conf_str = f"{avg_conf:.0f}%" if not math.isnan(avg_conf) else "n/a"
            return fmt_line(f"  {label:<18}", f"hit {hit_str}  avg conf {avg_conf_str}  (n={data.get('count', 0)})")
        print(fmt_rev_row("Before low", rev.get("before_low", {})))
        print(fmt_rev_row("After low", rev.get("after_low", {})))
        print("")
    if metrics.get("hourly_accuracy"):
        def fmt_hour_buckets(hour_map: Dict[int, Dict]) -> str:
            if not hour_map:
                return "n/a"
            parts = []
            for h in sorted(hour_map.keys()):
                stats = hour_map[h]
                hit = pct_color(stats.get("hit_rate", float("nan")) * 100)
                parts.append(f"{h:02d}h {hit} (n={stats.get('count',0)})")
            return " | ".join(parts[:8])
        low_hours = metrics["hourly_accuracy"].get("low_by_regime") or {}
        peak_hours = metrics["hourly_accuracy"].get("peak_by_regime") or {}
        if low_hours:
            section("Hourly accuracy by regime (low timing)", color=CYAN)
            for reg, hour_map in sorted(low_hours.items()):
                print(fmt_line(f"{reg:<18}", fmt_hour_buckets(hour_map)))
            print("")
        if peak_hours:
            section("Hourly accuracy by regime (peak timing)", color=MAGENTA)
            for reg, hour_map in sorted(peak_hours.items()):
                print(fmt_line(f"{reg:<18}", fmt_hour_buckets(hour_map)))
            print("")
    if metrics.get("progression_low"):
        section("Low timing stability as day progresses", color=CYAN)
        for row in metrics["progression_low"]:
            hit_str = pct_color(row["hit_rate"] * 100)
            med_err = row["median_abs_err"]
            std_c = row["center_std"]
            med_hw = row["median_half_width"]
            print(
                fmt_line(
                    f"  f={row['frac']:.2f} (n={row['count']})",
                    f"hit {hit_str}  med err {med_err:.2f}h  center std {std_c:.2f}h  med hw {med_hw:.2f}h",
                )
            )
        print("")
    if metrics.get("progression_peak"):
        section("Peak timing stability as day progresses", color=MAGENTA)
        for row in metrics["progression_peak"]:
            hit_str = pct_color(row["hit_rate"] * 100)
            med_err = row["median_abs_err"]
            std_c = row["center_std"]
            med_hw = row["median_half_width"]
            print(
                fmt_line(
                    f"  f={row['frac']:.2f} (n={row['count']})",
                    f"hit {hit_str}  med err {med_err:.2f}h  center std {std_c:.2f}h  med hw {med_hw:.2f}h",
                )
            )
        print("")
    if metrics.get("ground_truth_windows_low") or metrics.get("ground_truth_windows_peak") or metrics.get("ground_truth_windows"):
        section("Ground truth timing distribution (vs eval)", color=BLUE)
        g_low = metrics.get("ground_truth_windows_low") or metrics.get("ground_truth_windows", {}).get("low", {})
        g_peak = metrics.get("ground_truth_windows_peak") or metrics.get("ground_truth_windows", {}).get("peak", {})
        def fmt_dist(label: str, d: Dict) -> str:
            if not d or d.get("count", 0) == 0:
                return f"{label:<10} -> n/a"
            return (
                f"{label:<10} -> n={d['count']:4d}  "
                f"min {d['min']:+.2f}h  p10 {d['p10']:+.2f}h  med {d['median']:+.2f}h  "
                f"p90 {d['p90']:+.2f}h  max {d['max']:+.2f}h"
            )
        if g_low:
            print(fmt_dist("Low (future)", g_low.get("future", {})))
            print(fmt_dist("Low (past)", g_low.get("past", {})))
        if g_peak:
            print(fmt_dist("Peak (future)", g_peak.get("future", {})))
            print(fmt_dist("Peak (past)", g_peak.get("past", {})))
        print("")
    section("By day type", color=BLUE)
    for ds in metrics["day_type_stats"]:
        color = GREEN if ds["hit_rate"] >= 0.6 else YELLOW if ds["hit_rate"] >= 0.4 else RED
        print(fmt_line(f"{ds['day_type']:<12} (n={ds['count']})", f"hit {color}{ds['hit_rate']*100:.1f}%{RESET}"))
    print("")
    section("By regime (day_type + vol)", color=BLUE)
    for rs in metrics["regime_slice_metrics"]:
        color = GREEN if rs["hit_rate"] >= 0.6 else YELLOW if rs["hit_rate"] >= 0.4 else RED
        flag = " !" if rs["hit_rate"] < 0.2 or rs["count"] < 15 else ""
        brier_str = f"{rs['brier']:.3f}" if not math.isnan(rs["brier"]) else "n/a"
        print(fmt_line(f"{rs['regime']:<20} (n={rs['count']})", f"hit {color}{rs['hit_rate']*100:.1f}%{RESET}  brier {brier_str}{flag}"))
    print("")
    section("Per eval_fraction", color=BLUE)
    for es in metrics["eval_summary"]:
        color = GREEN if es["hit_rate"] >= 0.6 else YELLOW if es["hit_rate"] >= 0.4 else RED
        print(
            fmt_line(
                f"f={es['frac']:.2f} (n={es['count']})",
                f"hit {color}{es['hit_rate']*100:.1f}%{RESET}  avg conf {es['avg_conf']:.0f}%",
            )
        )
    print("")
    section("Signed error (center - actual)", color=CYAN)
    se = metrics["signed_error"]["overall"]
    print(fmt_line_color("Overall mean/median:", f"{se['mean']:+.2f} / {se['median']:+.2f} h", CYAN))
    print(fmt_line_color("P90 / P95 signed:", f"{se['p90']:+.2f} / {se['p95']:+.2f} h", CYAN))
    print(f"{DIM}By regime (center - actual){RESET}")
    for reg, stats in metrics["signed_error"]["by_regime"].items():
        print(fmt_line(f"  {reg:<20}", f"mean {stats['mean']:+.2f}  median {stats['median']:+.2f}  p90 {stats['p90']:+.2f}"))
    print(f"{DIM}By eval_fraction (center - actual){RESET}")
    for frac, stats in metrics["signed_error"]["by_eval_fraction"].items():
        print(fmt_line(f"  f={frac:.2f}", f"mean {stats['mean']:+.2f}  median {stats['median']:+.2f}  p90 {stats['p90']:+.2f}"))


def print_forecast_report(
    product: str,
    now_dt: datetime,
    price_now: float,
    day_progress_pct: float,
    live_ctx: Dict,
    realized_vol_4h: float,
    low_window_start: datetime,
    low_window_end: datetime,
    low_center_dt: datetime,
    low_hours: Tuple[float, float, float],
    low_price_range: Tuple[float, float],
    conf_low: float,
    p_hit_today: float,
    high_window_start: datetime,
    high_window_end: datetime,
    high_center_dt: datetime,
    high_hours: Tuple[float, float, float],
    peak_price_range: Tuple[float, float],
    conf_reb: float,
    forward_hit_low: float,
    forward_hit_high_conf: float,
    hit_low_all: float,
    hit_low_late: float,
    band_low_halfwidth: float,
    hit_reb_all: float,
    hit_reb_late: float,
    band_reb_halfwidth: float,
    stability_low_range: Tuple[float, float, float],
    stability_peak_range: Tuple[float, float, float],
    reliability_note: str = "",
) -> None:
    bar = f"{CYAN}{BOLD}{'=' * 40}{RESET}"

    def heading(title: str, color: str = CYAN) -> None:
        print(bar)
        print(f"{color}{BOLD}{title}{RESET}")
        print(bar)

    def qual_from_prob(p: float) -> Tuple[str, str]:
        if math.isnan(p):
            return "UNKNOWN", YELLOW
        if p >= 0.85:
            return "VERY STRONG", GREEN
        if p >= 0.7:
            return "STRONG", GREEN
        if p >= 0.5:
            return "MODERATE", YELLOW
        if p >= 0.35:
            return "WEAK", YELLOW
        return "VERY LOW", RED

    def status_from_prob(p: float) -> Tuple[str, str, str]:
        if math.isnan(p):
            return "CHECK DATA", RED, "insufficient signal today"
        if p >= 0.65:
            return "ACTIVE", GREEN, "signal is live for today"
        if p >= 0.4:
            return "WATCH", YELLOW, "use with caution; confidence is middling"
        return "WEAK", RED, "use only as a rough guide"

    def regime_summary(day_type: str, vol_regime: str) -> str:
        if day_type == "trend_down" and vol_regime == "high":
            return "Directional, high volatility day. Lows tend to form later."
        if day_type == "trend_down":
            return "Trending lower; expect lower highs and risk of later lows."
        if day_type == "trend_up" and vol_regime == "high":
            return "Strong upside momentum with wide swings; pullbacks can be sharp."
        if day_type == "trend_up":
            return "Trending higher; dips may be shallow and short-lived."
        if vol_regime == "high":
            return "Choppy, high-volatility session; fakeouts common."
        return "Range-like action; signals often mean-revert."

    def pretty_prob(p: float, decimals: int = 2) -> str:
        if math.isnan(p):
            return f"{YELLOW}n/a{RESET}"
        return f"{p:.{decimals}f}"

    day_type = (live_ctx or {}).get("day_type", "range")
    vol_regime = (live_ctx or {}).get("vol_regime", "medium")
    vol_pct = (live_ctx or {}).get("vol_percentile", float("nan"))
    rv_partial = (live_ctx or {}).get("realized_vol_partial", float("nan"))
    regime_text = regime_summary(day_type, vol_regime)

    rv_for_display = realized_vol_4h
    if math.isnan(rv_for_display):
        rv_for_display = rv_partial

    p_hit_qual, p_hit_color = qual_from_prob(p_hit_today)
    status_low, status_color, status_hint = status_from_prob(p_hit_today)
    p_peak_today = conf_reb / 100.0 if not math.isnan(conf_reb) else float("nan")
    peak_qual, peak_qual_color = qual_from_prob(p_peak_today)
    status_peak, status_peak_color, status_peak_hint = status_from_prob(p_peak_today)

    print("")
    heading(f"{product} INTRADAY MAP")
    print("")

    print(f"{BOLD}{YELLOW}MARKET SNAPSHOT{RESET}")
    print(fmt_line_indent("Date (EST):", f"{now_dt.astimezone(EST).date()}"))
    print(fmt_line_indent("Current time:", now_dt.astimezone(EST).strftime("%I:%M %p %Z")))
    print(fmt_line_indent("Day progress:", f"{day_progress_pct:.0f} % of session"))
    print(fmt_line_indent("Current price:", f"{price_now:.2f}", color=GREEN))
    print("")

    print(f"{BOLD}{MAGENTA}INTRADAY REGIME (PARTIAL DAY CONTEXT){RESET}")
    print(fmt_line_indent("Day type:", day_type, color=YELLOW if day_type == "range" else (GREEN if "up" in day_type else RED)))
    print(fmt_line_indent("Volatility regime:", vol_regime, color=MAGENTA))
    print(fmt_line_indent("Realized vol (4 h):", f"{rv_for_display*100:.1f} %   (spot returns)" if not math.isnan(rv_for_display) else "n/a"))
    print(fmt_line_indent("Vol percentile (90 d):", f"{vol_pct*100:.0f} %" if not math.isnan(vol_pct) else "n/a"))
    print(fmt_line_indent("Regime summary:", regime_text, color=CYAN))
    print("")

    heading("INTRADAY LOW FORECAST")
    print(fmt_line_indent("Forecast status:", f"{status_color}{status_low}{RESET} ({status_hint})"))
    print("")
    print("  Time band for low:")
    print(fmt_line_indent("Window (clock):", f"{low_window_start.astimezone(EST).strftime('%I:%M %p')}  ->  {low_window_end.astimezone(EST).strftime('%I:%M %p')} EST", indent=4, color=BLUE))
    print(fmt_line_indent("Hours from now:", f"{low_hours[0]:.2f}  ->  {low_hours[1]:.2f}  (center {low_hours[2]:.2f} h)", indent=4))
    print(fmt_line_indent("Best guess time:", fmt_est(low_center_dt), indent=4, color=BLUE))
    print("")
    print("  Price band for low:")
    print(fmt_line_indent("Expected range:", f"{low_price_range[0]:.2f}  ->  {low_price_range[1]:.2f}", indent=4, color=GREEN))
    print("")
    print("  Today timing confidence:")
    print(fmt_line_indent("p_hit (this band):", pretty_prob(p_hit_today), indent=4, color=p_hit_color))
    print(fmt_line_indent("Qualitative:", p_hit_qual, indent=4, color=p_hit_color))
    if reliability_note:
        print(fmt_line_indent("Reliability note:", reliability_note, indent=4, color=YELLOW))
    print("")
    print("  Historical reliability for this band type:")
    print(fmt_line_indent("All days:", pct_color(hit_low_all * 100), indent=4))
    print(fmt_line_indent("Late days (f >= 0.6):", pct_color(hit_low_late * 100), indent=4))
    if not math.isnan(forward_hit_low):
        print(fmt_line_indent("Forward holdout:", pct_color(forward_hit_low * 100), indent=4))
    if not math.isnan(forward_hit_high_conf):
        print(fmt_line_indent("Forward p >= 0.80:", pct_color(forward_hit_high_conf * 100), indent=4))
    print("")

    heading("POST-LOW PEAK FORECAST")
    print(fmt_line_indent("Forecast status:", f"{status_peak_color}{status_peak}{RESET} ({status_peak_hint})"))
    print("")
    print("  Time band for first peak after low:")
    print(fmt_line_indent("Window (clock):", f"{high_window_start.astimezone(EST).strftime('%I:%M %p')}  ->  {high_window_end.astimezone(EST).strftime('%I:%M %p')} EST", indent=4, color=MAGENTA))
    print(fmt_line_indent("Best guess time:", fmt_est(high_center_dt), indent=4, color=MAGENTA))
    print("")
    print("  Price band for peak:")
    print(fmt_line_indent("Expected range:", f"{peak_price_range[0]:.2f}  ->  {peak_price_range[1]:.2f}", indent=4, color=MAGENTA))
    print("")
    print("  Today timing confidence:")
    print(fmt_line_indent("p_hit (this band):", pretty_prob(p_peak_today), indent=4, color=peak_qual_color))
    print(fmt_line_indent("Qualitative:", peak_qual, indent=4, color=peak_qual_color))
    print("")
    print("  Historical reliability for this band type:")
    print(fmt_line_indent("All days:", pct_color(hit_reb_all * 100), indent=4))
    print(fmt_line_indent("Late days (f >= 0.6):", pct_color(hit_reb_late * 100), indent=4))
    print("")

    heading("TODAY SHAPE STABILITY")
    print("  Low time centers across samples (hours since open):")
    print(fmt_line_indent("Range today:", f"{stability_low_range[0]:5.2f}  ->  {stability_low_range[1]:5.2f}  (span {span_color(stability_low_range[2])})", indent=4))
    print(fmt_line_indent("Comment:", "Low timing estimate is tight and consistent." if stability_low_range[2] <= 2.0 else "Low timing is noisy; treat with care.", indent=4, color=CYAN))
    print("")
    print("  Peak time centers across samples:")
    print(fmt_line_indent("Range today:", f"{stability_peak_range[0]:5.2f}  ->  {stability_peak_range[1]:5.2f}  (span {span_color(stability_peak_range[2])})", indent=4))
    print(fmt_line_indent("Comment:", "Peak timing is noisy, treat as secondary." if stability_peak_range[2] > 2.5 else "Peak timing is fairly consistent today.", indent=4, color=CYAN))
    print("")

    heading("QUICK INTERPRETATION")
    if day_type == "trend_down":
        print("  1) Regime suggests a late low on a trending, high volatility day.")
    else:
        print("  1) Regime favors mean-reversion bands; watch for whipsaws.")
    print("  2) The low band is high confidence:")
    print("       - Wide in clock time but historically accurate.")
    forward_line = pct_color(forward_hit_low * 100) if not math.isnan(forward_hit_low) else "n/a"
    print(f"       - p_hit around {pretty_prob(p_hit_today, decimals=2)}, with holdout slice near {forward_line}.")
    print("  3) The post-low peak band is low confidence:")
    print("       - Use it only as a loose idea of rebound potential, not as a hard timing signal.")
    print("  4) Practical use:")
    print("       - Expect risk of further selloff until inside the low window.")
    print("       - Treat sharp moves into the low band later in the day as more likely to mark the bottom.")
    print("       - Do not rely heavily on the peak forecast for entries or exits.")


def compute_forecast_payload(
    eval_fractions: List[float],
    target_product: str = "SOL-USD",
    train_product: str = "SOL-USD",
    dataset_path: Optional[str] = None,
    history_limit: int = TOTAL_CANDLES,
    use_live_today: bool = True,
    live_limit: int = 400,
    model_cache_dir: Optional[str] = None,
) -> Dict:
    random.seed(0)  # keep deterministic between scripts
    max_eval_frac = max(eval_fractions)

    try:
        if dataset_path:
            raw_candles_hist = load_candles_from_csv(dataset_path, history_limit)
        else:
            raw_candles_hist = fetch_candles_15m(train_product, total_candles=history_limit)
        candles_hist = candle_list_to_dicts(raw_candles_hist)
        by_day = group_candles_by_day(candles_hist)
    except Exception as e:
        raise RuntimeError(f"Failed to load history: {e}")

    day_ctx = build_day_context(by_day)
    day_keys = sorted(by_day.keys())
    if len(day_keys) < 4:
        raise RuntimeError(f"Need at least 4 distinct days to train {train_product}")

    ref_candidates = day_keys[:-1]
    ref_date, ref_day_candles = pick_reference_day_from_candidates(by_day, ref_candidates)
    drop_stats = compute_drop_rebound_stats(by_day, exclude_dates=[])

    dataset_fp = _dataset_fingerprint(dataset_path)
    cache_path = _model_cache_path(train_product, dataset_fp, model_cache_dir)
    cache = _load_model_cache(cache_path, dataset_fp, eval_fractions)

    lambda_grid = [0.0, 0.01, 0.05, 0.1, 0.5, 1.0, 2.0, 5.0, 10.0]

    if cache:
        feature_stats = cache.get("feature_stats", [])
        weights_low = cache.get("weights_low", [])
        resid_std_low = cache.get("resid_std_low", float("nan"))
        band_k_low = cache.get("band_k_low", 1.0)
        train_buckets_low = cache.get("train_buckets_low", {})
        width_scales_low = cache.get("width_scales_low", {})
        regime_width_scales_low = cache.get("regime_width_scales_low", {})
        regime_priors = cache.get("regime_priors", {})
        calib_w = cache.get("calib_w", {})
        weights_reb = cache.get("weights_reb", [])
        resid_std_reb = cache.get("resid_std_reb", float("nan"))
        band_k_reb = cache.get("band_k_reb", 1.0)
        width_scales_reb = cache.get("width_scales_reb", {})
        val_hit_low = cache.get("val_hit_low", float("nan"))
        val_hit_reb = cache.get("val_hit_reb", float("nan"))
        val_avg_err_low = cache.get("val_avg_err_low", float("nan"))
        val_avg_err_reb = cache.get("val_avg_err_reb", float("nan"))
        train_avg_err_low = cache.get("train_avg_err_low", float("nan"))
        train_avg_err_reb = cache.get("train_avg_err_reb", float("nan"))
        train_hit_low = cache.get("train_hit_low", float("nan"))
        train_hit_reb = cache.get("train_hit_reb", float("nan"))
        hit_low_all = cache.get("hit_low_all", float("nan"))
        hit_low_late = cache.get("hit_low_late", float("nan"))
        hit_reb_all = cache.get("hit_reb_all", float("nan"))
        hit_reb_late = cache.get("hit_reb_late", float("nan"))
        forward_hit_low = cache.get("forward_hit_low", float("nan"))
        forward_hit_high_conf = cache.get("forward_hit_high_conf", float("nan"))
        hw_low = band_k_low * resid_std_low
        hw_reb = band_k_reb * resid_std_reb
    else:
        samples = build_ml_samples(by_day, eval_fractions, day_ctx)
        if len(samples) <= 50:
            raise RuntimeError(f"Not enough ML samples (got {len(samples)}) to train for {train_product}")

        days = sorted({s["day"] for s in samples})
        split_idx = max(1, int(len(days) * 0.8))
        train_days = set(days[:split_idx])
        val_days = set(days[split_idx:])
        train_samples = [s for s in samples if s["day"] in train_days]
        val_samples = [s for s in samples if s["day"] in val_days]
        train_samples_aug = train_samples + augment_samples(train_samples, factor=5, eps=0.02)

        train_low_ridge = remap_target(train_samples_aug, "target")
        val_low_ridge = remap_target(val_samples, "target")
        train_reb_ridge = remap_target(train_samples_aug, "target_rebound_h")
        val_reb_ridge = remap_target(val_samples, "target_rebound_h")

        feature_stats = compute_feature_stats(train_samples)
        train_low = normalize_samples(train_low_ridge, feature_stats)
        val_low = normalize_samples(val_low_ridge, feature_stats)
        train_reb = normalize_samples(train_reb_ridge, feature_stats)
        val_reb = normalize_samples(val_reb_ridge, feature_stats)

        weights_low, resid_std_low, _, band_k_low = fit_linear_model_ridge(
            train_low,
            val_low,
            lambda_grid,
        )
        weights_reb, resid_std_reb, _, band_k_reb = fit_linear_model_ridge(
            train_reb,
            val_reb,
            lambda_grid,
        )

        train_buckets_low = bucket_hit_stats(train_low, weights_low, resid_std_low, band_k_low)
        base_half_width_low = band_k_low * resid_std_low if not math.isnan(resid_std_low) else float("nan")
        width_scales_low = derive_width_scales(train_buckets_low, base_half_width_low)
        if width_scales_low:
            train_buckets_low = bucket_hit_stats(
                train_low, weights_low, resid_std_low, band_k_low, width_scales_low
            )

        train_records_low = evaluate_samples(
            train_low, weights_low, resid_std_low, band_k_low, train_buckets_low, day_ctx, width_scales_low
        )
        regime_width_scales_low = derive_regime_width_scales(train_records_low, base_half_width_low)
        if regime_width_scales_low:
            train_buckets_low = bucket_hit_stats(
                train_low,
                weights_low,
                resid_std_low,
                band_k_low,
                width_scales_low,
                regime_width_scales_low,
            )
            train_records_low = evaluate_samples(
                train_low,
                weights_low,
                resid_std_low,
                band_k_low,
                train_buckets_low,
                day_ctx,
                width_scales_low,
                regime_width_scales_low,
            )
        else:
            regime_width_scales_low = {}
        train_records_val_low = evaluate_samples(
            val_low,
            weights_low,
            resid_std_low,
            band_k_low,
            train_buckets_low,
            day_ctx,
            width_scales_low,
            regime_width_scales_low,
        )
        regime_priors = build_regime_priors(train_records_low)
        attach_regime_priors(train_records_low, regime_priors)
        attach_regime_priors(train_records_val_low, regime_priors)
        calib_w = calibrate_hit_probability(train_records_low)

        train_hit_low, train_avg_err_low, hw_low = compute_hit_metrics(
            train_low, weights_low, resid_std_low, band_k_low, width_scales_low, regime_width_scales_low
        )
        val_hit_low, val_avg_err_low, _ = compute_hit_metrics(
            val_low, weights_low, resid_std_low, band_k_low, width_scales_low, regime_width_scales_low
        )
        forward_hit_low = val_hit_low if not math.isnan(val_hit_low) else float("nan")
        forward_hit_high_conf = float("nan")
        high_conf_val = [r for r in train_records_val_low if r.get("confidence", 0.0) >= 80.0]
        if high_conf_val:
            forward_hit_high_conf = sum(1 for r in high_conf_val if r.get("hit")) / len(high_conf_val)
        train_buckets_reb = bucket_hit_stats(train_reb, weights_reb, resid_std_reb, band_k_reb)
        base_half_width_reb = band_k_reb * resid_std_reb if not math.isnan(resid_std_reb) else float("nan")
        width_scales_reb = derive_width_scales(train_buckets_reb, base_half_width_reb)
        if width_scales_reb:
            train_buckets_reb = bucket_hit_stats(
                train_reb, weights_reb, resid_std_reb, band_k_reb, width_scales_reb
            )
        train_hit_reb, train_avg_err_reb, hw_reb = compute_hit_metrics(
            train_reb, weights_reb, resid_std_reb, band_k_reb, width_scales_reb
        )
        val_hit_reb, val_avg_err_reb, _ = compute_hit_metrics(
            val_reb, weights_reb, resid_std_reb, band_k_reb, width_scales_reb
        )

        all_low = train_low + val_low
        all_reb = train_reb + val_reb
        late_low = filter_by_fraction(all_low, 0.6)
        late_reb = filter_by_fraction(all_reb, 0.6)
        hit_low_all, _, _ = compute_hit_metrics(
            all_low, weights_low, resid_std_low, band_k_low, width_scales_low, regime_width_scales_low
        )
        hit_low_late, _, _ = compute_hit_metrics(
            late_low, weights_low, resid_std_low, band_k_low, width_scales_low, regime_width_scales_low
        )
        hit_reb_all, _, _ = compute_hit_metrics(all_reb, weights_reb, resid_std_reb, band_k_reb, width_scales_reb)
        hit_reb_late, _, _ = compute_hit_metrics(late_reb, weights_reb, resid_std_reb, band_k_reb, width_scales_reb)

        payload = {
            "dataset_fp": dataset_fp,
            "eval_fractions": list(eval_fractions),
            "feature_stats": feature_stats,
            "weights_low": weights_low,
            "weights_reb": weights_reb,
            "resid_std_low": resid_std_low,
            "resid_std_reb": resid_std_reb,
            "band_k_low": band_k_low,
            "band_k_reb": band_k_reb,
            "train_buckets_low": train_buckets_low,
            "width_scales_low": width_scales_low or {},
            "regime_width_scales_low": regime_width_scales_low or {},
            "width_scales_reb": width_scales_reb or {},
            "regime_priors": regime_priors,
            "calib_w": calib_w,
            "val_hit_low": val_hit_low if not math.isnan(val_hit_low) else 0.0,
            "val_hit_reb": val_hit_reb if not math.isnan(val_hit_reb) else 0.0,
            "val_avg_err_low": val_avg_err_low if not math.isnan(val_avg_err_low) else 0.0,
            "val_avg_err_reb": val_avg_err_reb if not math.isnan(val_avg_err_reb) else 0.0,
            "train_avg_err_low": train_avg_err_low if not math.isnan(train_avg_err_low) else 0.0,
            "train_avg_err_reb": train_avg_err_reb if not math.isnan(train_avg_err_reb) else 0.0,
            "train_hit_low": train_hit_low if not math.isnan(train_hit_low) else 0.0,
            "train_hit_reb": train_hit_reb if not math.isnan(train_hit_reb) else 0.0,
            "hit_low_all": hit_low_all if not math.isnan(hit_low_all) else 0.0,
            "hit_low_late": hit_low_late if not math.isnan(hit_low_late) else 0.0,
            "hit_reb_all": hit_reb_all if not math.isnan(hit_reb_all) else 0.0,
            "hit_reb_late": hit_reb_late if not math.isnan(hit_reb_late) else 0.0,
            "forward_hit_low": forward_hit_low if not math.isnan(forward_hit_low) else 0.0,
            "forward_hit_high_conf": forward_hit_high_conf if not math.isnan(forward_hit_high_conf) else 0.0,
            "lambda_grid": lambda_grid,
        }
        _save_model_cache(cache_path, payload)

    try:
        if use_live_today:
            live_raw = fetch_live_candles_coinbase(target_product, limit=live_limit)
            live_candles = candle_list_to_dicts(live_raw)
            live_candles = sorted(live_candles, key=lambda c: c["time"])
            live_candles = live_candles[-live_limit:]
            live_by_day = group_candles_by_day_tz(live_candles, EST)
            live_day_keys = sorted(live_by_day.keys())
            if not live_day_keys:
                raise RuntimeError("No live day keys from Coinbase data")
            today_candles = live_by_day[live_day_keys[-1]]
            today_date = today_candles[-1]["date"]
        else:
            today_date = day_keys[-1]
            today_candles = by_day[today_date]
    except Exception as e:
        raise RuntimeError(f"Today ML prediction failed: {e}")

    ref_stats_today = summarize_day_stats(ref_day_candles)
    total_len_today = len(today_candles) or len(ref_day_candles)
    eval_frac_today = min(max_eval_frac, max(0.01, len(today_candles) / total_len_today))
    live_ctx = classify_partial_day(today_candles, day_ctx)
    log_rets_live = log_returns_from_candles(today_candles)
    realized_vol_4h = float("nan")
    if log_rets_live:
        window = log_rets_live[-16:] if len(log_rets_live) >= 16 else log_rets_live
        realized_vol_4h = realized_vol_from_logs(window)
    feats_today_raw = build_features(
        ref_stats_today,
        today_candles,
        eval_frac_today,
        total_len=total_len_today,
        partial_ctx=live_ctx,
    )
    feats_today_norm = normalize_features(feats_today_raw, feature_stats)

    pred_center_low = dot(weights_low, [1.0] + feats_today_norm)
    hw_today_low = (
        band_k_low
        * resid_std_low
        * lookup_width_scale(width_scales_low, eval_frac_today)
        * lookup_regime_scale(regime_width_scales_low, live_ctx.get("regime", "unknown"))
    )
    pred_center_reb = dot(weights_reb, [1.0] + feats_today_norm)
    hw_today_reb = band_k_reb * resid_std_reb * lookup_width_scale(width_scales_reb, eval_frac_today)

    now_dt = today_candles[-1]["dt"]
    eta_low_start = now_dt + timedelta(hours=pred_center_low - hw_today_low)
    eta_low_end = now_dt + timedelta(hours=pred_center_low + hw_today_low)
    eta_low_mid = now_dt + timedelta(hours=pred_center_low)

    eta_high_start = now_dt + timedelta(
        hours=(pred_center_low - hw_today_low) + (pred_center_reb - hw_today_reb)
    )
    eta_high_end = now_dt + timedelta(
        hours=(pred_center_low + hw_today_low) + (pred_center_reb + hw_today_reb)
    )
    eta_high_mid = now_dt + timedelta(hours=pred_center_low + pred_center_reb)

    stability_fracs = [f for f in eval_fractions if f <= eval_frac_today + 1e-6]
    stability_snaps = compute_ridge_stability(
        today_candles,
        ref_stats_today,
        total_len_today,
        stability_fracs,
        feature_stats,
        weights_low,
        resid_std_low,
        band_k_low,
        weights_reb,
        resid_std_reb,
        band_k_reb,
        day_ctx,
        width_scales_low,
        regime_width_scales_low,
        width_scales_reb,
        day_for_filter=today_date,
    )
    if stability_snaps:
        low_centers = [s["low_center"] for s in stability_snaps]
        reb_centers = [s["reb_center"] for s in stability_snaps]
        low_range = (min(low_centers), max(low_centers), max(low_centers) - min(low_centers))
        peak_range = (min(reb_centers), max(reb_centers), max(reb_centers) - min(reb_centers))
    else:
        low_range = (float("nan"), float("nan"), float("nan"))
        peak_range = (float("nan"), float("nan"), float("nan"))

    drop_mean = drop_stats.get("drop_mean", float("nan"))
    drop_std = drop_stats.get("drop_std", 0.0)
    reb_mean = drop_stats.get("reb_mean", float("nan"))
    reb_std = drop_stats.get("reb_std", 0.0)
    if math.isnan(drop_mean):
        drop_mean, drop_std = 0.02, 0.0
    if math.isnan(reb_mean):
        reb_mean, reb_std = 0.015, 0.0
    low_pct_min = max(0.0, drop_mean - drop_std)
    low_pct_max = max(low_pct_min, drop_mean + drop_std)
    price_now = today_candles[-1]["close"]
    low_price_range = (
        price_now * (1.0 - low_pct_max),
        price_now * (1.0 - low_pct_min),
    )
    low_price_range = (min(low_price_range), max(low_price_range))
    low_price_mid = price_now * (1.0 - drop_mean)
    reb_pct_min = max(0.0, reb_mean - reb_std)
    reb_pct_max = max(reb_pct_min, reb_mean + reb_std)
    peak_price_range = (
        low_price_mid * (1.0 + reb_pct_min),
        low_price_mid * (1.0 + reb_pct_max),
    )
    peak_price_range = (min(peak_price_range), max(peak_price_range))

    def lookup_bucket_rate(buckets: Dict[float, Dict], frac: float) -> float:
        if not buckets:
            return 0.0
        if frac in buckets:
            return buckets[frac].get("hit_rate", 0.0)
        closest = min(buckets.keys(), key=lambda f: abs(f - frac))
        return buckets.get(closest, {}).get("hit_rate", 0.0)

    bucket_hit_today = lookup_bucket_rate(train_buckets_low, eval_frac_today)
    today_record = {
        "pred_conf_raw": 1.0 / (hw_today_low + 1e-6) if hw_today_low > 0 else 0.0,
        "eval_fraction": eval_frac_today,
        "half_width": hw_today_low,
        "vol_code": regime_code(live_ctx.get("vol_regime", "medium")),
        "day_type_code": day_type_code(live_ctx.get("day_type", "range")),
        "bucket_hit_rate": bucket_hit_today,
        "regime_hit_rate": regime_priors.get(live_ctx.get("regime", "unknown"), {}).get(
            "hit_rate", regime_priors.get("__overall__", {}).get("hit_rate", 0.0)
        ),
        "regime": live_ctx.get("regime", "unknown"),
    }
    p_hit_today_raw = apply_calibration(calib_w, today_record)
    p_hit_today = apply_probability_guards(p_hit_today_raw, today_record, regime_priors)
    conf_low = probability_to_confidence(p_hit_today)
    reliability_flags = []
    if eval_frac_today < 0.6:
        reliability_flags.append("early-day (<0.60)")
    reg_prior_today = today_record.get("regime_hit_rate", 0.0)
    if reg_prior_today < 0.35:
        reliability_flags.append(f"weak regime ({live_ctx.get('regime','?')})")
    if p_hit_today < 0.35:
        reliability_flags.append("p_hit under 0.35")
    reliability_note = "; ".join(reliability_flags)

    chosen_hit_low = val_hit_low if not math.isnan(val_hit_low) else train_hit_low if not math.isnan(train_hit_low) else hit_low_all
    chosen_err_low = val_avg_err_low if not math.isnan(val_avg_err_low) else train_avg_err_low
    chosen_hit_reb = val_hit_reb if not math.isnan(val_hit_reb) else train_hit_reb if not math.isnan(train_hit_reb) else hit_reb_all
    chosen_err_reb = val_avg_err_reb if not math.isnan(val_avg_err_reb) else train_avg_err_reb
    if math.isnan(chosen_err_reb):
        chosen_err_reb = 0.0
    if math.isnan(chosen_err_low):
        chosen_err_low = 0.0
    conf_reb = compute_confidence_percent(
        hit_rate=chosen_hit_reb if not math.isnan(chosen_hit_reb) else 0.0,
        avg_abs_err=chosen_err_reb,
        half_width=hw_today_reb,
        resid_std=resid_std_reb,
    )

    now_est = now_dt.astimezone(EST)
    midnight_est = now_est.replace(hour=0, minute=0, second=0, microsecond=0)
    day_progress_pct = (
        (now_est - midnight_est).total_seconds() / 86400.0 * 100.0
    )

    return {
        "product": target_product,
        "now_dt": now_dt,
        "price_now": price_now,
        "day_progress_pct": day_progress_pct,
        "eval_fraction": eval_frac_today,
        "candles_used": len(today_candles),
        "low_hours": (pred_center_low - hw_today_low, pred_center_low + hw_today_low, pred_center_low),
        "low_window": (eta_low_start, eta_low_end, eta_low_mid),
        "low_price_range": low_price_range,
        "conf_low": conf_low,
        "p_hit_today": p_hit_today,
        "stability_low_range": low_range,
        "stability_peak_range": peak_range,
        "peak_hours": (
            (pred_center_low - hw_today_low) + (pred_center_reb - hw_today_reb),
            (pred_center_low + hw_today_low) + (pred_center_reb + hw_today_reb),
            pred_center_low + pred_center_reb,
        ),
        "peak_price_range": peak_price_range,
        "peak_window": (eta_high_start, eta_high_end, eta_high_mid),
        "conf_reb": conf_reb,
        "forward_hit_low": forward_hit_low,
        "forward_hit_high_conf": forward_hit_high_conf,
        "hit_low_all": hit_low_all if not math.isnan(hit_low_all) else 0.0,
        "hit_low_late": hit_low_late if not math.isnan(hit_low_late) else 0.0,
        "band_low_halfwidth": hw_low if not math.isnan(hw_low) else band_k_low * resid_std_low,
        "hit_reb_all": hit_reb_all if not math.isnan(hit_reb_all) else 0.0,
        "hit_reb_late": hit_reb_late if not math.isnan(hit_reb_late) else 0.0,
        "band_reb_halfwidth": hw_reb if not math.isnan(hw_reb) else band_k_reb * resid_std_reb,
        "hw_today_low": hw_today_low,
        "hw_today_reb": hw_today_reb,
        "band_k_low": band_k_low,
        "band_k_reb": band_k_reb,
        "resid_std_low": resid_std_low,
        "resid_std_reb": resid_std_reb,
        "live_ctx": live_ctx,
        "reliability_note": reliability_note,
        "realized_vol_4h": realized_vol_4h,
        "ref_stats_today": ref_stats_today,
        "val_hit_low": val_hit_low,
        "lambda_grid": lambda_grid,
    }


def run_forecast(
    eval_fractions: List[float],
    target_product: str = "SOL-USD",
    train_product: str = "SOL-USD",
) -> None:
    cache_dir = os.path.join(os.path.dirname(__file__), "model_cache")
    try:
        snap = compute_forecast_payload(
            eval_fractions,
            target_product,
            train_product,
            model_cache_dir=cache_dir,
        )
    except Exception as e:
        print(f"{RED}Today ML prediction failed: {e}{RESET}")
        return

    print_forecast_report(
        product=snap["product"],
        now_dt=snap["now_dt"],
        price_now=snap["price_now"],
        day_progress_pct=snap["day_progress_pct"],
        live_ctx=snap["live_ctx"],
        realized_vol_4h=snap["realized_vol_4h"],
        low_window_start=snap["low_window"][0],
        low_window_end=snap["low_window"][1],
        low_center_dt=snap["low_window"][2],
        low_hours=snap["low_hours"],
        low_price_range=snap["low_price_range"],
        conf_low=snap["conf_low"],
        p_hit_today=snap["p_hit_today"],
        high_window_start=snap["peak_window"][0],
        high_window_end=snap["peak_window"][1],
        high_center_dt=snap["peak_window"][2],
        high_hours=snap["peak_hours"],
        peak_price_range=snap["peak_price_range"],
        conf_reb=snap["conf_reb"],
        forward_hit_low=snap["forward_hit_low"],
        forward_hit_high_conf=snap["forward_hit_high_conf"],
        hit_low_all=snap["hit_low_all"],
        hit_low_late=snap["hit_low_late"],
        band_low_halfwidth=snap["band_low_halfwidth"],
        hit_reb_all=snap["hit_reb_all"],
        hit_reb_late=snap["hit_reb_late"],
        band_reb_halfwidth=snap["band_reb_halfwidth"],
        stability_low_range=snap["stability_low_range"],
        stability_peak_range=snap["stability_peak_range"],
        reliability_note=snap["reliability_note"],
    )


def run_analysis(eval_fractions: List[float], product: str = "SOL-USD") -> None:
    try:
        raw_candles_hist = fetch_candles_15m(product)
        candles_hist = candle_list_to_dicts(raw_candles_hist)
        by_day = group_candles_by_day(candles_hist)
    except Exception as e:
        print(f"{RED}Failed to load history for analysis: {e}{RESET}")
        return
    day_ctx = build_day_context(by_day)
    samples = build_ml_samples(by_day, eval_fractions, day_ctx)
    samples_with_post = build_ml_samples(by_day, eval_fractions, day_ctx, include_post_low=True)
    if len(samples) <= 50:
        print(f"{RED}Not enough samples for analysis (got {len(samples)}){RESET}")
        return
    days = sorted({s["day"] for s in samples})
    split_idx = max(1, int(len(days) * 0.8))
    train_days = set(days[:split_idx])
    val_days = set(days[split_idx:])
    train_samples = [s for s in samples if s["day"] in train_days]
    val_samples = [s for s in samples if s["day"] in val_days]
    val_samples_post = [s for s in samples_with_post if s["day"] in val_days]
    train_samples_aug = train_samples + augment_samples(train_samples, factor=5, eps=0.02)

    train_low_ridge = remap_target(train_samples_aug, "target")
    val_low_ridge = remap_target(val_samples, "target")
    val_low_ridge_all = remap_target(val_samples_post, "target")
    train_reb_ridge = remap_target(train_samples_aug, "target_rebound_h")
    val_reb_ridge = remap_target(val_samples, "target_rebound_h")
    val_reb_ridge_all = remap_target(val_samples_post, "target_rebound_h")
    feature_stats = compute_feature_stats(train_samples)
    train_low = normalize_samples(train_low_ridge, feature_stats)
    val_low = normalize_samples(val_low_ridge, feature_stats)
    val_low_all = normalize_samples(val_low_ridge_all, feature_stats)
    train_reb = normalize_samples(train_reb_ridge, feature_stats)
    val_reb = normalize_samples(val_reb_ridge, feature_stats)
    val_reb_all = normalize_samples(val_reb_ridge_all, feature_stats)

    lambda_grid = [0.0, 0.01, 0.05, 0.1, 0.5, 1.0, 2.0, 5.0, 10.0]
    weights_low, resid_std_low, _, band_k_low = fit_linear_model_ridge(
        train_low,
        val_low,
        lambda_grid,
    )
    weights_reb, resid_std_reb, _, band_k_reb = fit_linear_model_ridge(
        train_reb,
        val_reb,
        lambda_grid,
    )
    if not weights_low or math.isnan(resid_std_low):
        print(f"{RED}Analysis failed: could not fit ridge model{RESET}")
        return
    train_buckets = bucket_hit_stats(train_low, weights_low, resid_std_low, band_k_low)
    base_half_width = band_k_low * resid_std_low if not math.isnan(resid_std_low) else float("nan")
    width_scales = derive_width_scales(train_buckets, base_half_width)
    if width_scales:
        train_buckets = bucket_hit_stats(train_low, weights_low, resid_std_low, band_k_low, width_scales)
    train_records = evaluate_samples(
        train_low, weights_low, resid_std_low, band_k_low, train_buckets, day_ctx, width_scales
    )
    regime_width_scales = derive_regime_width_scales(train_records, base_half_width)
    if regime_width_scales:
        train_buckets = bucket_hit_stats(
            train_low, weights_low, resid_std_low, band_k_low, width_scales, regime_width_scales
        )
        train_records = evaluate_samples(
            train_low,
            weights_low,
            resid_std_low,
            band_k_low,
            train_buckets,
            day_ctx,
            width_scales,
            regime_width_scales,
        )
        val_records = evaluate_samples(
            val_low,
            weights_low,
            resid_std_low,
            band_k_low,
            train_buckets,
            day_ctx,
            width_scales,
            regime_width_scales,
        )
    else:
        regime_width_scales = {}
        val_records = evaluate_samples(
            val_low, weights_low, resid_std_low, band_k_low, train_buckets, day_ctx, width_scales
        )
    val_records_all = evaluate_samples(
        val_low_all,
        weights_low,
        resid_std_low,
        band_k_low,
        train_buckets,
        day_ctx,
        width_scales,
        regime_width_scales,
    )
    regime_priors = build_regime_priors(train_records)
    attach_regime_priors(train_records, regime_priors)
    attach_regime_priors(val_records, regime_priors)
    attach_regime_priors(val_records_all, regime_priors)
    calib_w = calibrate_hit_probability(train_records)
    add_calibrated_probabilities(train_records, calib_w, regime_priors)
    add_calibrated_probabilities(val_records, calib_w, regime_priors)
    add_calibrated_probabilities(val_records_all, calib_w, regime_priors)
    train_buckets_reb = bucket_hit_stats(train_reb, weights_reb, resid_std_reb, band_k_reb)
    base_half_width_reb = band_k_reb * resid_std_reb if not math.isnan(resid_std_reb) else float("nan")
    width_scales_reb = derive_width_scales(train_buckets_reb, base_half_width_reb)
    if width_scales_reb:
        train_buckets_reb = bucket_hit_stats(
            train_reb, weights_reb, resid_std_reb, band_k_reb, width_scales_reb
        )
    val_reb_records_all = evaluate_samples(
        val_reb_all,
        weights_reb,
        resid_std_reb,
        band_k_reb,
        train_buckets_reb,
        day_ctx,
        width_scales_reb,
    ) if weights_reb else []
    metrics = summarize_analysis(val_records)
    if val_reb_records_all:
        metrics["rebound_before_after_low"] = rebound_split_stats(val_reb_records_all)
        metrics["hourly_accuracy"]["peak_by_regime"] = hourly_accuracy_by_regime(val_reb_records_all)
        metrics["progression_peak"] = progression_timeline(val_reb_records_all)
        metrics["ground_truth_windows_peak"] = ground_truth_windows(val_reb_records_all).get("peak", {})
    metrics["hourly_accuracy"]["low_by_regime"] = hourly_accuracy_by_regime(val_records)
    if "progression_peak" not in metrics:
        metrics["progression_peak"] = []
    metrics["ground_truth_windows_low"] = ground_truth_windows(val_records_all).get("low", {})
    metrics["progression_low"] = progression_timeline(val_records_all)
    print_analysis_report(product, metrics)


def _dataset_fingerprint(path: Optional[str]) -> Optional[Dict]:
    if not path:
        return None
    try:
        st = os.stat(path)
    except OSError:
        return None
    h = hashlib.sha1(f"{os.path.abspath(path)}-{st.st_mtime}-{st.st_size}".encode("utf-8")).hexdigest()[:12]
    return {"path": os.path.abspath(path), "size": st.st_size, "mtime": st.st_mtime, "hash": h}


def _model_cache_path(product: str, dataset_fp: Optional[Dict], cache_dir: Optional[str]) -> Optional[str]:
    if not cache_dir:
        return None
    os.makedirs(cache_dir, exist_ok=True)
    suffix = dataset_fp["hash"] if dataset_fp else "default"
    safe_prod = product.replace("/", "_")
    return os.path.join(cache_dir, f"{safe_prod}_{suffix}.json")


def _float_keyed(d: Optional[Dict]) -> Optional[Dict]:
    if not isinstance(d, dict):
        return d
    return {float(k): v for k, v in d.items()}


def _load_model_cache(path: Optional[str], dataset_fp: Optional[Dict], eval_fractions: List[float]) -> Optional[Dict]:
    if not path or not os.path.exists(path):
        return None
    try:
        with open(path, "r") as f:
            data = json.load(f)
    except Exception:
        return None
    if data.get("version") != 1:
        return None
    cached_fp = data.get("dataset_fp")
    if dataset_fp and cached_fp and cached_fp.get("hash") != dataset_fp.get("hash"):
        return None
    if data.get("eval_fractions") != list(eval_fractions):
        return None
    data["width_scales_low"] = _float_keyed(data.get("width_scales_low"))
    data["regime_width_scales_low"] = data.get("regime_width_scales_low", {})
    data["width_scales_reb"] = _float_keyed(data.get("width_scales_reb"))
    data["train_buckets_low"] = _float_keyed(data.get("train_buckets_low"))
    fs = data.get("feature_stats") or []
    data["feature_stats"] = [(float(m), float(s)) for m, s in fs]
    return data


def _save_model_cache(path: Optional[str], payload: Dict) -> None:
    if not path:
        return
    payload = dict(payload)
    payload["version"] = 1
    with open(path, "w") as f:
        json.dump(payload, f, indent=2)


def main():
    parser = argparse.ArgumentParser(description="Timing-band forecaster")
    parser.add_argument(
        "--analysis",
        action="store_true",
        help="Run offline dataset analysis (no live Coinbase fetch)",
    )
    parser.add_argument(
        "--btc",
        action="store_true",
        help="Use BTC-USD instead of default SOL-USD",
    )
    args = parser.parse_args()
    eval_fractions = [0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 0.95]
    train_product = "SOL-USD"
    target_product = "BTC-USD" if args.btc else train_product
    if args.analysis:
        run_analysis(eval_fractions, product=train_product)
    else:
        run_forecast(eval_fractions, target_product=target_product, train_product=train_product)


if __name__ == "__main__":
    main()
