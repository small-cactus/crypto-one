#!/usr/bin/env python3
"""
Standalone default forecast path (ridge model) using only a CSV dataset.
No external modules besides the standard library and PyTorch.
"""

import argparse
import csv
import json
import math
from datetime import datetime, timezone, timedelta
from typing import Dict, List, Tuple

import requests
from tester import compute_forecast_payload

GRANULARITY_SEC = 900  # 15m
CANDLE_HOURS = GRANULARITY_SEC / 3600.0
SEQ_LEN = 16
EXCHANGE_BASE_URL = "https://api.exchange.coinbase.com"


# --------------------------- Data loading --------------------------- #
def load_candles_from_csv(path: str, limit: int | None = None) -> List[List[float]]:
    rows: List[List[float]] = []
    with open(path, newline="") as f:
        for row in csv.DictReader(f):
            dt = datetime.strptime(row["open_time"], "%Y-%m-%d %H:%M:%S").replace(tzinfo=timezone.utc)
            rows.append(
                [
                    dt.timestamp(),
                    float(row["low"]),
                    float(row["high"]),
                    float(row["open"]),
                    float(row["close"]),
                    float(row["volume"]),
                ]
            )
    rows.sort(key=lambda r: r[0])
    return rows[-limit:] if limit else rows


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


def candle_dicts(raw: List[List[float]]) -> List[Dict]:
    out: List[Dict] = []
    for t, low, high, open_, close, vol in raw:
        dt = datetime.fromtimestamp(t, tz=timezone.utc)
        out.append(
            {
                "time": t,
                "dt": dt,
                "date": dt.date(),
                "open": open_,
                "high": high,
                "low": low,
                "close": close,
                "volume": vol,
            }
        )
    return out


def group_by_day(candles: List[Dict]) -> Dict:
    by: Dict = {}
    for c in candles:
        by.setdefault(c["date"], []).append(c)
    for v in by.values():
        v.sort(key=lambda c: c["time"])
    return by


def summarize_day_ohlc(candles: List[Dict]) -> Tuple[float, float, float]:
    O = candles[0]["open"]
    H = max(c["high"] for c in candles)
    L = min(c["low"] for c in candles)
    return O, H, L


def summarize_day_stats(candles: List[Dict]) -> Dict:
    O, H, L = summarize_day_ohlc(candles)
    rng = (H - L) / O if O else 0.0
    return {"open": O, "range_pct": rng, "high": H, "low": L}


# --------------------------- Feature builder --------------------------- #
def build_seq_features(partial: List[Dict], ref_open: float, seq_len: int = SEQ_LEN) -> List[List[float]]:
    seq: List[List[float]] = []
    prev_close = partial[0]["open"]
    vols = [c["volume"] for c in partial[-seq_len:]]
    vol_mean = sum(vols) / len(vols) if vols else 1.0
    for c in partial[-seq_len:]:
        close_norm = c["close"] / ref_open if ref_open else 0.0
        high_norm = c["high"] / ref_open if ref_open else 0.0
        low_norm = c["low"] / ref_open if ref_open else 0.0
        delta_prev = (c["close"] - prev_close) / prev_close if prev_close else 0.0
        vol_norm = c["volume"] / vol_mean if vol_mean else 0.0
        seq.append([close_norm, high_norm, low_norm, delta_prev, vol_norm])
        prev_close = c["close"]
    while len(seq) < seq_len:
        seq.insert(0, [0.0, 0.0, 0.0, 0.0, 0.0])
    return seq[-seq_len:]


def build_features(ref_stats: Dict, partial: List[Dict], eval_fraction: float, total_len: int) -> List[float]:
    O, H, L = summarize_day_ohlc(partial)
    price_now = partial[-1]["close"]
    today_range = (H - L) / O if O else 0.0
    vol_ratio = today_range / ref_stats["range_pct"] if ref_stats["range_pct"] else 0.0
    delta_from_open = (price_now - O) / O if O else 0.0
    len_norm = len(partial) / total_len if total_len else 0.0
    ef_sq = eval_fraction * eval_fraction
    rng_sq = today_range * today_range
    dfo_sq = delta_from_open * delta_from_open
    return [
        eval_fraction,
        vol_ratio,
        today_range,
        ref_stats["range_pct"],
        price_now / O if O else 0.0,
        H / O if O else 0.0,
        L / O if O else 0.0,
        delta_from_open,
        max(0.0, 1.0 - eval_fraction),
        len_norm,
        ef_sq,
        rng_sq,
        dfo_sq,
        vol_ratio * eval_fraction,
    ]


def build_ml_samples(by_day: Dict, eval_fractions: List[float]) -> List[Dict]:
    days = sorted(by_day.keys())
    samples: List[Dict] = []
    for i in range(1, len(days)):
        ref = by_day[days[i - 1]]
        test = by_day[days[i]]
        if len(test) < 8:
            continue
        ref_stats = summarize_day_stats(ref)
        low_idx = min(range(len(test)), key=lambda k: test[k]["low"])
        for frac in eval_fractions:
            idx = int(len(test) * frac)
            idx = max(2, min(idx, len(test) - 3))
            if idx >= low_idx:
                continue
            partial = test[: idx + 1]
            feats = build_features(ref_stats, partial, frac, total_len=len(test))
            seq = build_seq_features(partial, ref_stats["open"])
            target = (low_idx - idx) * CANDLE_HOURS
            samples.append(
                {
                    "day": days[i],
                    "features": feats,
                    "seq": seq,
                    "target": target,
                    "eval_fraction": idx / len(test),
                }
            )
    return samples


# --------------------------- Normalization --------------------------- #
def compute_feature_stats(samples: List[Dict]) -> List[Tuple[float, float]]:
    if not samples:
        return []
    n = len(samples[0]["features"])
    means = [0.0] * n
    for s in samples:
        for i, v in enumerate(s["features"]):
            means[i] += v
    means = [m / len(samples) for m in means]
    vars_ = [0.0] * n
    for s in samples:
        for i, v in enumerate(s["features"]):
            diff = v - means[i]
            vars_[i] += diff * diff
    stds = [math.sqrt(v / len(samples)) if v > 0 else 1.0 for v in vars_]
    return list(zip(means, stds))


def normalize_features(row: List[float], stats: List[Tuple[float, float]]) -> List[float]:
    return [(v - m) / (s if s else 1.0) for v, (m, s) in zip(row, stats)]


def normalize_samples(samples: List[Dict], stats: List[Tuple[float, float]]) -> List[Dict]:
    return [{**s, "features": normalize_features(s["features"], stats)} for s in samples]


# --------------------------- Ridge model --------------------------- #
def dot(w: List[float], x: List[float]) -> float:
    return sum(a * b for a, b in zip(w, x))


def solve_linear_system(A: List[List[float]], b: List[float]) -> List[float]:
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


def fit_linear_model_with_lambda(train_samples: List[Dict], lam: float) -> Tuple[List[float], float]:
    if not train_samples:
        return [], float("nan")
    X = []
    y = []
    for s in train_samples:
        X.append([1.0] + s["features"])
        y.append(s["target"])
    dim = len(X[0])
    XtX = [[0.0 for _ in range(dim)] for _ in range(dim)]
    Xty = [0.0 for _ in range(dim)]
    for row, target in zip(X, y):
        for i in range(dim):
            Xty[i] += row[i] * target
            for j in range(dim):
                XtX[i][j] += row[i] * row[j]
    for i in range(dim):
        XtX[i][i] += lam
    weights = solve_linear_system(XtX, Xty)
    preds = [dot(weights, row) for row in X]
    residuals = [p - t for p, t in zip(preds, y)]
    resid_std = math.sqrt(sum(r * r for r in residuals) / len(residuals))
    return weights, resid_std


def select_band_k(val_samples: List[Dict], weights: List[float], resid_std: float) -> Tuple[float, float]:
    if not val_samples or not weights or math.isnan(resid_std) or resid_std <= 0:
        return 1.0, float("nan")
    Ks = [0.5 + 0.1 * i for i in range(26)]  # 0.5..3.0
    best_k = 1.0
    best_score = -float("inf")
    best_width = float("inf")
    for k in Ks:
        hits = 0
        total = 0
        for s in val_samples:
            pred = dot(weights, [1.0] + s["features"])
            hw = k * resid_std
            if pred - hw <= s["target"] <= pred + hw:
                hits += 1
            total += 1
        if total == 0:
            continue
        hit_rate = hits / total
        avg_width = 2 * k * resid_std
        score = hit_rate / avg_width if avg_width > 0 else 0.0
        if score > best_score or (abs(score - best_score) < 1e-6 and avg_width < best_width):
            best_score = score
            best_k = k
            best_width = avg_width
    return best_k, best_width


# --------------------------- Train + predict --------------------------- #
def _hit_rate(samples: List[Dict], weights: List[float], resid_std: float, band_k: float) -> float:
    if not samples:
        return float("nan")
    hits = 0
    for s in samples:
        pred = dot(weights, [1.0] + s["features"])
        hw = band_k * resid_std
        hits += 1 if pred - hw <= s["target"] <= pred + hw else 0
    return hits / len(samples)


def train_ridge_model(samples: List[Dict], lambda_grid: List[float]) -> Tuple[List[float], float, float, List[Tuple[float, float]], float]:
    if not samples:
        raise RuntimeError("No samples to train")
    days = sorted({s["day"] for s in samples})
    split_idx = max(1, int(len(days) * 0.8))
    train_days = set(days[:split_idx])
    val_days = set(days[split_idx:])
    train = [s for s in samples if s["day"] in train_days]
    val = [s for s in samples if s["day"] in val_days] or train

    feat_stats = compute_feature_stats(train)
    train_n = normalize_samples(train, feat_stats)
    val_n = normalize_samples(val, feat_stats)

    best_w: List[float] = []
    best_std = float("nan")
    best_k = 1.0
    best_score = -float("inf")
    best_val_hit = float("nan")
    for lam in lambda_grid:
        w, rstd = fit_linear_model_with_lambda(train_n, lam)
        if not w or math.isnan(rstd):
            continue
        k, width = select_band_k(val_n, w, rstd)
        if width != width:  # NaN guard
            continue
        score = 1.0 / width
        if score > best_score:
            best_score = score
            best_w = w
            best_std = rstd
            best_k = k
            best_val_hit = _hit_rate(val_n, w, rstd, k)
    if not best_w:
        raise RuntimeError("Failed to fit ridge model")
    return best_w, best_std, best_k, feat_stats, best_val_hit


def predict_today(by_day: Dict, weights: List[float], resid_std: float, band_k: float, feat_stats: List[Tuple[float, float]], fraction: float, total_len: int) -> Dict:
    days = sorted(by_day.keys())
    ref_day = by_day[days[-2]]
    today = by_day[days[-1]]
    if len(today) < 1:
        raise RuntimeError("Today has no candles; cannot infer")
    ref_stats = summarize_day_stats(ref_day)
    take = max(1, int(len(today) * fraction))
    partial = today[:take]
    feats = build_features(ref_stats, partial, len(partial) / len(today), total_len=len(today))
    feats_n = normalize_features(feats, feat_stats)
    center = dot(weights, [1.0] + feats_n)
    half_width = band_k * resid_std
    return {
        "eval_fraction": len(partial) / len(today),
        "candles_used": len(partial),
        "pred_hours_to_low": center,
        "band_low": center - half_width,
        "band_high": center + half_width,
        "partial": partial,
        "half_width": half_width,
    }


# --------------------------- Reporting --------------------------- #
# --------------------------- CLI --------------------------- #
def main() -> None:
    parser = argparse.ArgumentParser(description="Standalone predictive timing (default ridge forecast path)")
    parser.add_argument("--csv", default="SOLUSDT_15m_Apr2023-Oct2025_gapless.csv")
    parser.add_argument("--limit", type=int, help="Optional max rows to load for quick tests")
    parser.add_argument(
        "--fraction",
        type=float,
        default=0.95,
        help="Maximum eval fraction to consider (caps latest candle used)",
    )
    parser.add_argument("--today", action="store_true", help="Fetch today's candles live from Coinbase instead of CSV last day")
    parser.add_argument("--product", default="SOL-USD", help="Product id for live fetch (default SOL-USD)")
    parser.add_argument("--model-cache-dir", default="model_cache", help="Directory to persist trained models")
    args = parser.parse_args()

    base_eval_fracs = [0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 0.95]
    eval_fracs = [f for f in base_eval_fracs if f <= args.fraction + 1e-6] or [args.fraction]
    if args.fraction not in eval_fracs:
        eval_fracs.append(args.fraction)
    eval_fracs = sorted(set(eval_fracs))

    history_limit = args.limit if args.limit else 10_000_000
    lambda_grid = [0.0, 0.01, 0.05, 0.1, 0.5, 1.0, 2.0, 5.0, 10.0]

    try:
        snap = compute_forecast_payload(
            eval_fracs,
            target_product=args.product,
            train_product=args.product,
            dataset_path=args.csv,
            history_limit=history_limit,
            use_live_today=args.today,
            live_limit=400,
            model_cache_dir=args.model_cache_dir,
        )
    except Exception as e:
        raise RuntimeError(f"Forecast failed: {e}")

    center_low = snap["low_hours"][2]
    hw_low = snap["hw_today_low"]
    peak_center = snap["peak_hours"][2]
    hw_peak = snap["hw_today_reb"]
    live_ctx = snap.get("live_ctx", {}) or {}
    day_type = live_ctx.get("day_type", "unknown")
    vol_regime = live_ctx.get("vol_regime", "unknown")
    vol_pct = live_ctx.get("vol_percentile", float("nan"))

    output = {
        "product": args.product,
        "timestamp_utc": snap["now_dt"].isoformat(),
        "price_now": snap["price_now"],
        "day_progress_pct": snap["day_progress_pct"],
        "eval_fraction": snap["eval_fraction"],
        "candles_used": snap["candles_used"],
        "p_hit": snap["p_hit_today"],
        "confidence": snap["conf_low"] / 100.0 if not math.isnan(snap["conf_low"]) else 0.0,
        "context": {
            "day_type": day_type,
            "vol_percentile": vol_pct if not math.isnan(vol_pct) else 0.0,
            "vol_label": vol_regime,
        },
        "low": {
            "center_hours": center_low,
            "half_width_hours": hw_low,
            "band_hours": [center_low - hw_low, center_low + hw_low],
            "eta_window_utc": [snap["low_window"][0].isoformat(), snap["low_window"][1].isoformat()],
            "center_time_utc": snap["low_window"][2].isoformat(),
            "price_range": list(snap["low_price_range"]),
        },
        "peak": {
            "center_hours": peak_center,
            "half_width_hours": hw_peak,
            "band_hours": [peak_center - hw_peak, peak_center + hw_peak],
            "eta_window_utc": [snap["peak_window"][0].isoformat(), snap["peak_window"][1].isoformat()],
            "center_time_utc": snap["peak_window"][2].isoformat(),
            "price_range": list(snap["peak_price_range"]),
        },
        "meta": {
            "val_hit_low": snap.get("val_hit_low", 0.0) if not math.isnan(snap.get("val_hit_low", float("nan"))) else 0.0,
            "resid_std": snap["resid_std_low"],
            "band_k": snap["band_k_low"],
            "lambda_grid": lambda_grid,
        },
    }

    print(json.dumps(output, indent=2))


if __name__ == "__main__":
    main()
