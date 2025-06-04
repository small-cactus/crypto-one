# Crypto One FT - Docker Deployment Guide

## Overview

This guide explains how to deploy the complete Crypto One FT system using Docker Compose.

## Prerequisites

1. Docker and Docker Compose installed
2. Helius API key
3. At least 4GB RAM available
4. 10GB+ disk space for PostgreSQL data

## Quick Start

### 1. Create Environment File

Create a `.env` file in the `crypto_one_ft` directory:

```bash
# Required
HELIUS_API_KEY=your_helius_api_key_here

# Optional (defaults shown)
POSTGRES_USER=crypto
POSTGRES_PASSWORD=crypto
POSTGRES_DB=crypto_one
```

### 2. Build and Start Services

```bash
# Build the Docker image
docker-compose build

# Start all services
docker-compose up -d

# View logs
docker-compose logs -f
```

### 3. Monitor Progress

```bash
# Check ML-ready trades progress
docker exec crypto_one_monitor python scripts/monitor_ml_ready_progress.py

# Check individual service logs
docker-compose logs -f collector      # Helius stream collector
docker-compose logs -f dexscreener    # DexScreener enricher
docker-compose logs -f trade_matcher  # Trade matcher
```

## Architecture

The system consists of 6 services:

1. **postgres**: PostgreSQL database
2. **collector**: Helius WebSocket stream collector
3. **dexscreener**: Real-time metrics fetcher
4. **fast_metrics**: Fast metrics updater
5. **trade_matcher**: Matches buy/sell pairs
6. **monitor**: Activity monitor (optional)

## Service Details

### PostgreSQL Database
- Port: 5433 (host) → 5432 (container)
- Persistent volume for data
- Auto-initialized with required schema

### Collector Service
- Connects to Helius WebSocket
- Stores raw swaps in database
- Queues swaps for DexScreener enrichment
- ~30-50 swaps/second throughput

### DexScreener Service
- Fetches real-time metrics
- No rate limits (public API)
- 3 parallel workers
- 5-second cache per token

### Trade Matcher
- Finds buy/sell pairs
- Calculates ROI
- Creates ML-ready trades
- Runs continuously

## Data Flow

```
Helius WebSocket
    ↓
Collector → raw_swaps table
    ↓
DexScreener Queue → DexScreener API
    ↓
token_metrics_fast/slow tables
    ↓
Trade Matcher → matched_trades
    ↓
ML-Ready Trades (with metrics)
```

## Monitoring

### Check System Health

```bash
# Overall status
docker-compose ps

# Database connections
docker exec crypto_one_postgres psql -U crypto -d crypto_one -c "SELECT count(*) FROM pg_stat_activity;"

# Queue status
docker exec crypto_one_collector python scripts/check_dexscreener_queue.py
```

### View ML Progress

```bash
# Real-time ML progress monitor
docker exec crypto_one_monitor python scripts/monitor_ml_ready_progress.py

# Diagnostic check
docker exec crypto_one_monitor python scripts/check_ml_ready_trades.py
```

## Troubleshooting

### No ML-Ready Trades

This is normal initially. The system needs:
1. Swaps to be collected (immediate)
2. Metrics to be fetched (seconds)
3. Traders to complete buy→sell cycles (minutes to hours)

### Service Crashes

Services auto-restart. Check logs:
```bash
docker-compose logs -f [service_name]
```

### Database Connection Issues

Ensure max pool size is appropriate:
- Each service uses max 5 connections
- PostgreSQL allows 100 connections total

### Reset System

```bash
# Stop all services
docker-compose down

# Remove volumes (WARNING: deletes all data)
docker-compose down -v

# Restart fresh
docker-compose up -d
```

## Performance Tuning

### Increase Workers

Edit `enrichers/dexscreener_realtime_fetcher.py`:
```python
num_workers = 3  # Increase if needed
```

### Database Optimization

Add indexes for common queries:
```sql
CREATE INDEX CONCURRENTLY idx_raw_swaps_recent 
ON raw_swaps(block_time DESC) 
WHERE block_time > NOW() - INTERVAL '1 hour';
```

## Production Considerations

1. **Backup Database**: Regular PostgreSQL backups
2. **Monitor Disk Space**: Database grows ~1GB/day
3. **Health Checks**: Set up monitoring alerts
4. **Resource Limits**: Add to docker-compose.yml:

```yaml
services:
  collector:
    mem_limit: 1g
    cpus: '0.5'
```

## Useful Commands

```bash
# View real-time metrics
docker exec crypto_one_postgres psql -U crypto -d crypto_one -c "SELECT * FROM token_metrics_fast ORDER BY ts DESC LIMIT 5;"

# Check swap rate
docker exec crypto_one_postgres psql -U crypto -d crypto_one -c "SELECT COUNT(*), DATE_TRUNC('minute', block_time) as minute FROM raw_swaps WHERE block_time > NOW() - INTERVAL '10 minutes' GROUP BY minute ORDER BY minute DESC;"

# Export ML-ready trades
docker exec crypto_one_postgres pg_dump -U crypto -d crypto_one -t matched_trades -t token_metrics_fast -t token_metrics_slow --data-only > ml_data_export.sql
``` 