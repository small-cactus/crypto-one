# Crypto One FT - Dynamic Rate Limiting System

## Overview

The system now includes dynamic rate limiting that automatically pauses Helius swap collection when approaching CoinGecko API rate limits. This ensures we don't exceed the API limits while maximizing data collection.

## Configuration

### Environment Variables

Add these to your `.env` file:

```bash
# Required
HELIUS_API_KEY=your_helius_api_key_here

# Optional (for better rate limits)
COINGECKO_API_KEY=your_coingecko_api_key_here
COINGECKO_FREE_TIER=true  # Set to false if you have a paid plan
```

### Rate Limits

- **Free Tier**: 30 requests/minute (27 tokens/minute with buffer)
- **Paid Tier**: 500 requests/minute (450 tokens/minute with buffer)

## How It Works

1. **Token Metrics Updater** (CoinGecko) fetches market data for tokens
2. **Rate Coordinator** monitors how many tokens received metrics in the last minute
3. When approaching the limit (90% of max), it pauses the Helius stream
4. When below 90% of limit, it resumes collection
5. This ensures we never exceed CoinGecko's rate limits

## Quick Start

1. **Check Configuration**:
   ```bash
   python crypto_one_ft/scripts/check_env_config.py
   ```

2. **Start All Services**:
   ```bash
   ./crypto_one_ft/scripts/start_and_monitor.sh
   ```

3. **Monitor Activity**:
   ```bash
   python crypto_one_ft/monitor_activity.py
   ```

## Debugging ML-Ready Trades

ML-ready trades require:
- A matched buy/sell trade
- Fast metrics (technical indicators) at or before buy time
- Slow metrics (CoinGecko data) at or before buy time

To debug issues:
```bash
python crypto_one_ft/scripts/debug_ml_ready_trades.py
```

## Service Architecture

```
┌─────────────────┐     ┌──────────────────┐     ┌─────────────────┐
│ Helius Stream   │────▶│ Raw Swaps        │────▶│ Trade Matcher   │
│ Collector       │     │ (PostgreSQL)     │     │                 │
└─────────────────┘     └──────────────────┘     └─────────────────┘
        │                        │                         │
        ▼                        ▼                         ▼
┌─────────────────┐     ┌──────────────────┐     ┌─────────────────┐
│ Rate            │     │ Fast Metrics     │     │ Matched Trades  │
│ Coordinator     │     │ Updater          │     │                 │
└─────────────────┘     └──────────────────┘     └─────────────────┘
                                 │                         │
                                 ▼                         ▼
                        ┌──────────────────┐     ┌─────────────────┐
                        │ Slow Metrics     │     │ ML-Ready Trades │
                        │ (CoinGecko)      │     │                 │
                        └──────────────────┘     └─────────────────┘
```

## Monitoring Commands

### View Service Logs
```bash
# All services
docker compose -f crypto_one_ft/docker/docker-compose.yml logs -f

# Specific service
docker compose -f crypto_one_ft/docker/docker-compose.yml logs -f enricher
```

### Check Service Status
```bash
docker compose -f crypto_one_ft/docker/docker-compose.yml ps
```

### Stop Services
```bash
docker compose -f crypto_one_ft/docker/docker-compose.yml down
```

## Troubleshooting

### No ML-Ready Trades

1. **Check Fast Metrics**: Ensure `fast-enricher` container is running
2. **Check Slow Metrics**: Ensure `enricher` container is running
3. **Check Timing**: New tokens need time to accumulate metrics
4. **Check Rate Limiting**: Monitor logs for rate limit messages

### Rate Limiting Issues

- If collection is paused too often, consider upgrading CoinGecko plan
- Check `[RATE_COORD]` messages in logs for status
- Adjust `COINGECKO_FREE_TIER` based on your plan

### Database Issues

- Ensure PostgreSQL is healthy: `docker compose ps`
- Check disk space for database volume
- Run `VACUUM ANALYZE` if queries are slow

## Notes

- The system prioritizes tokens with matched trades for metrics updates
- New tokens are automatically queued for bootstrap when first seen
- Rate limiting is dynamic and adjusts based on actual API usage
- ML-ready trades will increase over time as metrics accumulate 