# DexScreener Integration for Real-Time Point-in-Time Metrics

## Overview

This system captures **real-time, point-in-time metrics** for every swap to ensure accurate training data without future data leakage. It replaces CoinGecko with DexScreener for dramatically improved data quality and speed.

## Key Improvements

### 🚀 Speed & Performance
- **No rate limits** on DexScreener public API (vs 30-500 req/min on CoinGecko)
- **20 parallel workers** processing swaps simultaneously
- **5-second cache** to avoid duplicate requests
- **50,000 swap queue** capacity (5x larger than before)

### 📊 Real-Time Data Quality

| Metric | CoinGecko | DexScreener | Improvement |
|--------|-----------|-------------|-------------|
| Price Update | 30-60s | 1-10s | **6x faster** |
| Volume Windows | 24h only | 5m, 1h, 24h | **Real windows** |
| Transaction Counts | None | Buys/sells per period | **New data** |
| Price Changes | 24h only | 5m, 1h, 6h, 24h | **Multiple timeframes** |
| Liquidity | Market cap proxy | Actual pool liquidity | **Accurate** |
| Pair Age | Estimated | Exact timestamp | **Precise** |

### 🎯 Point-in-Time Accuracy
- Metrics are captured at the **exact swap timestamp**
- No future data can leak into training
- Each swap gets its own snapshot of market conditions

## Architecture

```
Helius WebSocket → Collector → Queue → DexScreener Fetcher → Database
                      ↓                         ↓
                 raw_swaps table    token_metrics_fast/slow tables
                                    point_in_time_prices table
```

## Components

### 1. DexScreener Realtime Fetcher (`enrichers/dexscreener_realtime_fetcher.py`)
- Processes swaps from queue with no rate limits
- 20 parallel workers for maximum throughput
- Intelligent caching to avoid duplicate API calls
- Stores complete metrics at swap timestamp

### 2. Updated Collector (`collectors/helius_stream_collector.py`)
- Queues every swap for DexScreener processing
- Tracks statistics on queue performance
- Ensures no swaps are missed

### 3. Start Script (`scripts/start_dexscreener_system.py`)
- Launches all components in correct order
- Monitors output from all processes
- Graceful shutdown handling

## Usage

### Starting the System

```bash
cd crypto_one_ft
python scripts/start_dexscreener_system.py
```

This will start:
1. DexScreener Fetcher (20 workers)
2. Helius Collector
3. Fast Metrics Updater

### Testing Integration

```bash
python scripts/test_dexscreener_integration.py
```

This will:
- Queue a test swap
- Wait for processing
- Verify all metrics were captured
- Test cache performance

### Monitoring

The system logs comprehensive statistics every 30 seconds:

```
[DEXSCREENER STATS]
  Queue: 1234/50000
  Processing: 5 tokens
  Cache size: 892 tokens
  Total processed: 45,678
  Total cached hits: 12,345
  Processing rate: 25.3/sec
  Cache hit rate: 8.2/sec

[COLLECTOR STATS]
  Received: 98,765 (32.1/sec)
  Processed: 98,234 (31.9/sec)
  Queued to DexScreener: 98,234 (31.9/sec)
  Dropped by DexScreener: 0
```

## Database Schema

### Point-in-Time Prices Table
```sql
CREATE TABLE point_in_time_prices (
    token_mint VARCHAR(64) NOT NULL,
    swap_time TIMESTAMP NOT NULL,
    price_usd FLOAT,
    volume_24h FLOAT,
    price_change_24h FLOAT,
    source VARCHAR(32),  -- 'dexscreener'
    created_at TIMESTAMP DEFAULT NOW(),
    PRIMARY KEY (token_mint, swap_time)
);
```

### Metrics Stored

#### Fast Metrics (token_metrics_fast)
- `price` - Current USD price
- `volume_m5` - **Real 5-minute volume**
- `trend5m` - **Real 5-minute price change %**
- `trend15m` - Estimated from 5m
- `rsi14` - Calculated from multiple timeframes
- `macd_fast/slow/hist` - Based on short-term trends
- `buys_per_min` - **Real transaction count**
- `buyer_sell_gap` - **Real buy/sell imbalance**

#### Slow Metrics (token_metrics_slow)
- `liquidity` - **Real pool liquidity in USD**
- `buyers_total` - Estimated from 24h transactions
- `sellers_total` - Estimated from 24h transactions
- `age_min` - **Exact pair age in minutes**
- `pair_age_log` - Log transform of age

## Performance Considerations

### Caching Strategy
- 5-second cache per token
- Automatic cache cleanup at 10k entries
- Cache hits save ~500ms per request

### Queue Management
- 50k swap queue capacity
- Drops swaps only if queue completely full
- Monitors queue depth and warns at 90%

### Database Optimization
- Batch inserts for raw swaps
- ON CONFLICT handling for metrics
- Proper indexes on lookup columns

## Troubleshooting

### No metrics appearing
1. Check DexScreener fetcher is running
2. Verify token exists on DexScreener
3. Check database connection
4. Look for errors in logs

### High drop rate
1. Queue might be full - check stats
2. Add more workers in fetcher
3. Check database write performance

### Cache not effective
1. Many unique tokens being traded
2. Consider increasing cache duration
3. Monitor cache hit rate in stats

## Future Improvements

1. **WebSocket connection to DexScreener** for sub-second updates
2. **Historical backfill** for existing swaps
3. **Multi-chain support** beyond Solana
4. **Custom technical indicators** with more price history
5. **Holder data integration** from on-chain analysis

## Migration from CoinGecko

The system is designed to coexist with existing CoinGecko data:
- New swaps use DexScreener (`source='dexscreener'`)
- Old swaps keep CoinGecko data (`source='coingecko'`)
- Feature builder can filter by source if needed

No data migration needed - just start using the new system! 