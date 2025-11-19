# Quant Timing Forecaster

Two cooperating scripts implement an intraday low/peak forecaster for 15‑minute crypto candles:

- `tester.py` – full training / calibration / reporting tool (colorized CLI). Primary source-of-truth for model logic.
- `predictive_feature_builder.py` – thin wrapper that reuses the trained model path for JSON output suitable for downstream consumers.

Both scripts share the same data pipeline, feature engineering, ridge model fitting, band selection, and live inference. The builder imports the forecasting payload from `tester.py` to guarantee identical numbers.

## Feature math (detailed)

Scalar features are engineered to encode intraday shape, relative positioning, and contextual regime in a lightweight, model-friendly way:

- **Eval fraction** `f = n_candles_today / total_len` — normalizes progress in the session.
- **Today range %** `rng_today = (H_today - L_today) / O_today` — realized range relative to open.
- **Reference range %** `rng_ref` — same metric on prior day (stability baseline).
- **Volume ratio (vol_ratio)** `= rng_today / rng_ref` (if `rng_ref` > 0) — proxies how “stretched” today is relative to a comparable day.
- **Price normalization**: `price_now / O_today`, `H_today / O_today`, `L_today / O_today`, `delta_from_open = (price_now - O_today) / O_today` — anchors prices and drift to today’s open.
- **Remaining fraction** `= max(0, 1 - f)` — how much session is left.
- **Length norm** `= len(partial_today) / total_len` — guards against short or long days.
- **Polynomial terms**: `f^2`, `vol_ratio^2`, `rng_today^2`, `delta_from_open^2`, and `vol_ratio * f` — capture mild nonlinearity for ridge/linear models.
- **Context codes**: `day_type_code`, `vol_regime_code`, `vol_percentile` (default 0.5), `realized_vol_partial` (log-return volatility over recent window) — inject regime-aware bias and scale.

Sequence features capture short-term microstructure over the last 16 candles (padded left if fewer):

- Per-candle vector `[close/ref_open, high/ref_open, low/ref_open, delta_close_prev, volume_norm]`
  - `ref_open` is prior-day open; normalizes prices to a stable anchor.
  - `delta_close_prev = (close_t - close_{t-1}) / close_{t-1}` — short-term momentum.
  - `volume_norm = vol_t / mean(vol_last_seq)` — relative activity.

Targets:

- **Low time target** `t_low = (idx_low - idx_eval) * 0.25` hours (15m = 0.25h), only if the low is in the future at eval.
- **Rebound target** `t_reb` = time from low to first local max after the low (0 if missing).

Band construction at inference:

- Predict center `c = w • x` (ridge weights) on normalized features.
- Half-width `hw = band_k * resid_std * width_scale * regime_scale` where:
  - `band_k` is tuned on validation,
  - `resid_std` is train residual std,
  - `width_scale` adjusts by eval fraction bucket,
  - `regime_scale` adjusts by regime priors.
- ETA window: `[now + (c - hw) hours, now + (c + hw) hours]`; price bands derived from historical drop/rebound stats.
- Probability calibration: bucket/regime-informed logistic calibration clamps probabilities, with early-day/weak-regime guards; `confidence` is bounded p_hit scaled to 0–100 (tester) or 0–1 (builder).

## Data inputs

- Live candles: Coinbase REST (`https://api.exchange.coinbase.com/products/{product}/candles`, 15m granularity). Live fetch is capped via `live_limit` (default 400) and **only** the latest session’s candles are used, grouped by EST session date to avoid UTC-day leakage.
- Historical candles: Local CSV files (`SOLUSDT_15m_Apr2023-Oct2025_gapless.csv`, `BTCUSD_15m_gapless.csv`) with headers `open_time,open,high,low,close,volume`.
- Granularity: 900 seconds (15 minutes). A full day is typically 96 candles.

## Core workflow (shared)

1. **Load & group**  
   - CSV -> `load_candles_from_csv` -> `candle_list_to_dicts`.  
   - Group per session date (`group_candles_by_day_tz` for live, EST).
2. **Feature building (per sample)**  
   - Scalar features: day range %, volume ratio vs prior day, price/open deltas, eval fraction, polynomials, contextual codes (day type, vol regime, vol percentile, realized vol).
   - Sequence features: last 16 candles, normalized by reference open (close/high/low ratios, close delta, normalized volume).
3. **Sample generation** (`build_ml_samples`)  
   - For each day (except first), use the previous day as reference; create samples at multiple evaluation fractions (0.2…0.95). Targets: hours to future low; also rebound timing.
   - Filters enforce the low to be in the future at the eval cutoff (unless explicitly including post-low for analysis).
4. **Train/validation split**  
   - Split by day (~80/20). Augment training samples with small multiplicative noise for robustness.
5. **Ridge model fitting** (`fit_linear_model_ridge`)  
   - Ridge regression over a lambda grid, choosing band_k that maximizes hit_rate / band_width on validation.  
   - Store weights, residual std, band_k, feature normalization stats, per-fraction bucket stats, regime priors, calibration weights.
6. **Model caching**  
   - Cached on disk (`model_cache/{product}_{dataset_hash}.json`) keyed by dataset fingerprint and eval fractions. Subsequent runs load instead of retraining unless the dataset or eval fractions change.
7. **Live inference** (`compute_forecast_payload`)  
   - Fetch live candles, keep only today’s session.  
   - Build features with the same normalization; predict center/half-width for low and rebound.  
   - Derive price bands from historical drop/rebound stats.  
   - Compute calibrated p_hit and confidence; emit regime context.
8. **Outputs**  
   - `tester.py`: prints colored human report (bands in clock time and hours, price ranges, p_hit, regime notes, stability).  
   - `predictive_feature_builder.py`: prints JSON with timings (UTC ISO), price bands, p_hit, confidence, and `context` (day_type, vol_percentile, vol_label). Identical numerics to tester.

## Key functions and structures

- `compute_forecast_payload(...)` (tester.py): Central orchestration returning a dict with everything needed for reporting/JSON. Handles caching, live fetch, feature build, prediction, calibration, and price/ETA bands.
- `fit_linear_model_with_lambda`, `select_band_k`: Ridge solution + band width tuning.
- `build_features`, `build_seq_features`, `compute_feature_stats`, `normalize_features`: Feature engineering and normalization.
- `bucket_hit_stats`, `derive_width_scales`, `derive_regime_width_scales`: Adaptive band scaling by eval fraction and regime.
- `calibrate_hit_probability`: Converts raw band confidence into calibrated p_hit.
- `group_candles_by_day_tz`: Session-aware grouping for live inference (EST).

## CLI usage

### tester (full report)
```
python3 tester.py            # SOL-USD live forecast with cached model
python3 tester.py --btc      # BTC-USD live forecast (uses SOL model by default)
python3 tester.py --analysis # Offline analysis on CSV (no live fetch)
```

### predictive_feature_builder (JSON)
```
python3 predictive_feature_builder.py --today --model-cache-dir model_cache
python3 predictive_feature_builder.py --csv SOLUSDT_15m_Apr2023-Oct2025_gapless.csv --fraction 0.9
```
Flags:
- `--csv`: path to historical CSV (defaults to SOL dataset).
- `--fraction`: max eval fraction; filters eval_fractions ≤ this value (defaults 0.95).
- `--today`: fetch live Coinbase candles; otherwise, use last CSV day.
- `--product`: product id for live fetch (default SOL-USD).
- `--model-cache-dir`: directory for persisted models (default `model_cache`).
- `--limit` (builder) / `history_limit` (payload): optional cap on rows loaded from CSV.

## Output fields (JSON builder)

- `product`, `timestamp_utc`, `price_now`, `day_progress_pct`
- `eval_fraction`, `candles_used`
- `p_hit` (calibrated), `confidence` (= p_hit scaled to 0–1)
- `context`: `{ day_type, vol_percentile, vol_label }`
- `low`/`peak`: center/half-width hours, UTC window, UTC center, price_range
- `meta`: `val_hit_low`, `resid_std`, `band_k`, `lambda_grid`

## Notes and guarantees

- Numeric alignment: Builder imports `compute_forecast_payload` from tester to ensure identical forecasts.
- Day scope: Live inference uses only the current EST session’s candles; no spillover from prior days.
- Determinism: `random.seed(0)` is set in payload computation; caching further stabilizes outputs.
- Calibration: p_hit and confidence derive from historical bucket/regime priors and calibration weights; confidence is bounded and regime/early-day guarded.
