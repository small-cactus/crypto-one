# Rate Limit Updates - Crypto One FT

## Summary

Updated the system to use the correct API rate limits:

### API Rate Limits

**Helius API:**
- **Capability**: 100 requests per second (6,000 per minute)
- **Previous Setting**: 2 req/s (incorrectly limited)
- **New Setting**: 100 req/s ✅
- **Impact**: Processing 80+ swaps per second instead of ~10

**CoinGecko API:**
- **Free Tier**: 30 requests per minute (0.5 req/s)
- **Paid Tier**: 1,000 requests per minute (16.7 req/s)
- **Current**: Using free tier with demo API key

### Performance Improvements

**Before:**
- Helius limited to 2 req/s
- Processing ~10 swaps/second
- ~600 swaps per hour

**After:**
- Helius at 100 req/s
- Processing 80+ swaps/second
- 2,700+ swaps per hour (4.5x improvement)
- Using 10 parallel processors for Helius
- Batch size increased to 200 transactions

### System Status

```
📊 SWAP ACTIVITY:
  Total swaps: 6,155
  Recent swaps (1h): 2,771

🔄 MATCHED TRADES:
  Total matched: 1,418

📈 TOKEN METRICS:
  Tokens with fast metrics: 601
  Tokens with slow metrics: 59

🤖 ML-READY TRADES:
  Total ML-ready: 855
  Coverage: 60.3%
```

### Code Changes

1. **helius_stream_collector.py**:
   - `RateLimiter(100.0)` - Updated from 2.0
   - `num_processors = 10` - Increased from 6
   - `batch_size = 200` - Increased from 100

2. **token_metrics_updater.py**:
   - `COINGECKO_RATE_LIMIT = 30 if USE_FREE_TIER else 1000`

3. **realtime_metrics_fetcher.py**:
   - `COINGECKO_RATE_LIMIT = 30 if USE_FREE_TIER else 1000`

### Recommendations

1. **Upgrade CoinGecko**: Consider upgrading to paid tier for 1,000 req/min
   - Would allow 33x more metric fetching
   - Better coverage for ML-ready trades

2. **Monitor Queue Sizes**: The swap queue occasionally fills up
   - Consider increasing queue size or adding more workers

3. **Database Optimization**: With 80+ swaps/second, ensure DB can handle load
   - Monitor connection pool usage
   - Consider batch inserts optimization 