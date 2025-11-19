# Data Leak Fix Implementation Summary

## Problem Identified
The token enricher was fetching **current** data from DexScreener API and storing it with current timestamps. This meant technical indicators (RSI, MACD, trends) included price movements that happened **after** the trades they were being used to analyze, causing future data to leak into training.

## Solution Implemented

### 1. Split Metrics into Fast and Slow

**Fast Metrics** (computed from swap stream):
- `price`, `volume_m5`, `trend5m`, `trend15m`
- `rsi14`, `macd_fast`, `macd_slow`, `macd_hist`
- `buys_per_min`, `buyer_sell_gap`

**Slow Metrics** (from DexScreener API):
- `liquidity`, `buyers_total`, `sellers_total`
- `holders`, `top10_share`, `pair_age_min`

### 2. New Architecture

```
raw_swaps → fast_metrics_updater → token_metrics_fast
    ↓                                      ↓
    └→ token_metrics_updater → token_metrics_slow
                                           ↓
                                    feature_builder
```

### 3. Key Changes

#### `fast_metrics_updater.py` (NEW)
- Maintains per-token ring buffer of last 15 minutes of swaps
- Computes technical indicators using only historical data
- Updates every 10 seconds or on new swap
- Zero API calls - uses swap stream data

#### `helius_stream_collector.py` (MODIFIED)
- Feeds swap data to fast metrics updater in real-time
- Tracks new mints for bootstrap
- Queues new mints for both fast and slow metrics

#### `token_metrics_updater.py` (MODIFIED)
- Now only fetches slow-changing fundamentals
- Removed all price-based calculations
- Writes to `token_metrics_slow` table

#### `feature_builder.py` (MODIFIED)
- Joins with both `token_metrics_fast` and `token_metrics_slow`
- Uses lateral joins with `ts <= buy_time` constraint
- Ensures no future data can leak

### 4. Database Schema

```sql
-- Fast metrics (no API lag, computed from swaps)
CREATE TABLE token_metrics_fast (
    token_mint VARCHAR(64),
    ts TIMESTAMP,
    price, volume_m5, trend5m, trend15m,
    rsi14, macd_fast, macd_slow, macd_hist,
    buys_per_min, buyer_sell_gap,
    PRIMARY KEY (token_mint, ts)
);

-- Slow metrics (from DexScreener, 5-min lag acceptable)
CREATE TABLE token_metrics_slow (
    token_mint VARCHAR(64),
    ts TIMESTAMP,
    liquidity, buyers_total, sellers_total,
    holders, top10_share, pair_age_min,
    buyers_total_log, sellers_total_log,
    holders_log, pair_age_log,
    PRIMARY KEY (token_mint, ts)
);
```

### 5. Bootstrap Process
1. First swap for a mint triggers bootstrap
2. Fast metrics computed immediately from swap data
3. Mint queued for DexScreener fetch (respecting rate limits)
4. Ensures even first trades have feature vectors

### 6. Testing
Run `python crypto_one_ft/test_data_leak_fix.py` to verify:
- No metrics with `ts > buy_time` exist
- Good coverage of trades with metrics
- Reasonable metric freshness (lag times)

## Expected Impact
- **Training AUCPR may drop initially** - we lost the "leaked alpha"
- **Live performance will improve** - no more train/prod mismatch
- **Data quality monitor** should show improved match rates
- **Model predictions** will be based on truly historical data

## Next Steps
1. Run the new collectors and enrichers
2. Let data accumulate for a few hours
3. Run the data leak test to verify fix
4. Retrain models with clean data
5. Compare live vs backtest performance 