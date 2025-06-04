#!/usr/bin/env python3
"""
DexScreener Realtime Metrics Fetcher - Ultra Fast, No Rate Limits
Captures point-in-time metrics for every swap to ensure accurate training data
"""
print("[DEBUG] Starting imports...")
import asyncio
import httpx
import os
import sys
import time
from typing import Optional, Dict, Set
import asyncpg
from datetime import datetime, timedelta
from math import log1p

print("[DEBUG] Adding path...")
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
print("[DEBUG] Importing db module...")
from utils.db import get_pool

print("[DEBUG] Imports complete")

# DexScreener API - No rate limits on public API!
DEXSCREENER_BASE_URL = "https://api.dexscreener.com/latest/dex"

# Processing state
_processing_tokens: Set[str] = set()
_token_cache: Dict[str, tuple[float, dict]] = {}  # token -> (timestamp, data)
CACHE_DURATION = 5  # Cache for 5 seconds to avoid duplicate requests

# Stats tracking
_stats = {
    'processed': 0,
    'cached': 0,
    'failed': 0,
    'not_found': 0,
    'queued': 0
}


async def ensure_queue_table(pool: asyncpg.Pool):
    """Ensure the queue table exists"""
    async with pool.acquire() as conn:
        await conn.execute("""
            CREATE TABLE IF NOT EXISTS dexscreener_queue (
                id SERIAL PRIMARY KEY,
                token_mint VARCHAR(64) NOT NULL,
                swap_time TIMESTAMP NOT NULL,
                side VARCHAR(10) NOT NULL,
                created_at TIMESTAMP DEFAULT NOW(),
                processing BOOLEAN DEFAULT FALSE,
                processed BOOLEAN DEFAULT FALSE
            );
            
            CREATE INDEX IF NOT EXISTS idx_dexscreener_queue_unprocessed 
            ON dexscreener_queue(processed, processing) 
            WHERE processed = FALSE;
            
            CREATE INDEX IF NOT EXISTS idx_dexscreener_queue_created 
            ON dexscreener_queue(created_at);
        """)


async def fetch_dexscreener_metrics(
    client: httpx.AsyncClient,
    token_mint: str
) -> Optional[dict]:
    """Fetch real-time metrics from DexScreener"""
    try:
        url = f"{DEXSCREENER_BASE_URL}/tokens/{token_mint}"
        r = await client.get(url, timeout=2.0)  # 2 second timeout for speed
        
        if r.status_code == 200:
            data = r.json()
            if data.get('pairs') and len(data['pairs']) > 0:
                # Get the most liquid pair
                pairs = sorted(data['pairs'], 
                             key=lambda x: float(x.get('liquidity', {}).get('usd', 0)), 
                             reverse=True)
                return pairs[0]  # Return most liquid pair
        elif r.status_code == 404:
            return None  # Token not found
            
    except asyncio.TimeoutError:
        pass  # Timeout - move on
    except Exception:
        pass  # Any error - move on
    
    return None


async def store_point_in_time_metrics(
    pool: asyncpg.Pool,
    token_mint: str,
    swap_time: datetime,
    pair_data: dict,
    side: str
) -> None:
    """Store all metrics at the exact swap time for accurate training data"""
    try:
        # Extract all real-time data
        price = float(pair_data.get('priceUsd', 0))
        liquidity = float(pair_data.get('liquidity', {}).get('usd', 0))
        volume_5m = float(pair_data.get('volume', {}).get('m5', 0))
        volume_1h = float(pair_data.get('volume', {}).get('h1', 0))
        volume_24h = float(pair_data.get('volume', {}).get('h24', 0))
        
        # Price changes
        price_change_5m = float(pair_data.get('priceChange', {}).get('m5', 0))
        price_change_1h = float(pair_data.get('priceChange', {}).get('h1', 0))
        price_change_24h = float(pair_data.get('priceChange', {}).get('h24', 0))
        
        # Transaction counts
        txns = pair_data.get('txns', {})
        buys_5m = txns.get('m5', {}).get('buys', 0)
        sells_5m = txns.get('m5', {}).get('sells', 0)
        buys_1h = txns.get('h1', {}).get('buys', 0)
        sells_1h = txns.get('h1', {}).get('sells', 0)
        buys_24h = txns.get('h24', {}).get('buys', 0)
        sells_24h = txns.get('h24', {}).get('sells', 0)
        
        # Calculate metrics
        buys_per_min = buys_5m / 5.0 if buys_5m else 0
        buyer_sell_gap = buys_5m - sells_5m
        
        # Trends
        trend5m = price_change_5m
        trend15m = price_change_5m * 3  # Estimate
        
        # RSI estimation from multiple timeframes
        weighted_change = (price_change_5m * 0.5) + (price_change_1h * 0.3) + (price_change_24h * 0.2)
        if weighted_change > 20:
            rsi14 = min(90, 70 + weighted_change * 0.5)
        elif weighted_change > 0:
            rsi14 = 50 + weighted_change * 0.5
        else:
            rsi14 = max(10, 50 + weighted_change * 0.5)
        
        # MACD estimation
        macd_fast = price_change_5m * 0.01
        macd_slow = price_change_1h * 0.005
        macd_hist = macd_fast - macd_slow
        
        # Pair age
        pair_created_at = pair_data.get('pairCreatedAt', 0)
        if pair_created_at:
            age_min = (swap_time.timestamp() * 1000 - pair_created_at) / 60000
        else:
            age_min = 1440  # Default 1 day
        pair_age_log = log1p(age_min)
        
        # Estimate buyer/seller counts
        buyers_total = int(buys_24h * 0.7)  # Assume 30% repeat buyers
        sellers_total = int(sells_24h * 0.7)
        buyers_total_log = log1p(buyers_total)
        sellers_total_log = log1p(sellers_total)
        
        async with pool.acquire() as conn:
            # Insert fast metrics
            await conn.execute("""
                INSERT INTO token_metrics_fast(
                    token_mint, ts, price, volume_m5, trend5m, trend15m,
                    rsi14, macd_fast, macd_slow, macd_hist,
                    buys_per_min, buyer_sell_gap
                )
                VALUES($1,$2,$3,$4,$5,$6,$7,$8,$9,$10,$11,$12)
                ON CONFLICT (token_mint, ts) DO UPDATE SET
                    price = EXCLUDED.price,
                    volume_m5 = EXCLUDED.volume_m5,
                    trend5m = EXCLUDED.trend5m,
                    trend15m = EXCLUDED.trend15m,
                    rsi14 = EXCLUDED.rsi14,
                    macd_fast = EXCLUDED.macd_fast,
                    macd_slow = EXCLUDED.macd_slow,
                    macd_hist = EXCLUDED.macd_hist,
                    buys_per_min = EXCLUDED.buys_per_min,
                    buyer_sell_gap = EXCLUDED.buyer_sell_gap
            """, token_mint, swap_time, price, volume_5m, trend5m, trend15m,
                 rsi14, macd_fast, macd_slow, macd_hist, buys_per_min, buyer_sell_gap)
            
            # Insert slow metrics
            await conn.execute("""
                INSERT INTO token_metrics_slow(
                    token_mint, ts, liquidity,
                    buyers_total, sellers_total,
                    holders, top10_share, age_min,
                    buyers_total_log, sellers_total_log,
                    holders_log, pair_age_log
                ) VALUES($1,$2,$3,$4,$5,$6,$7,$8,$9,$10,$11,$12)
                ON CONFLICT (token_mint, ts) DO UPDATE SET
                    liquidity = EXCLUDED.liquidity,
                    buyers_total = EXCLUDED.buyers_total,
                    sellers_total = EXCLUDED.sellers_total,
                    age_min = EXCLUDED.age_min,
                    buyers_total_log = EXCLUDED.buyers_total_log,
                    sellers_total_log = EXCLUDED.sellers_total_log,
                    pair_age_log = EXCLUDED.pair_age_log
            """, token_mint, swap_time, liquidity,
                 buyers_total, sellers_total, None, None, age_min,
                 buyers_total_log, sellers_total_log, None, pair_age_log)
            
            # Store point-in-time price record
            await conn.execute("""
                INSERT INTO point_in_time_prices(
                    token_mint, swap_time, price_usd, 
                    volume_24h, price_change_24h, source
                ) VALUES($1,$2,$3,$4,$5,$6)
                ON CONFLICT (token_mint, swap_time) DO UPDATE SET
                    price_usd = EXCLUDED.price_usd,
                    volume_24h = EXCLUDED.volume_24h,
                    price_change_24h = EXCLUDED.price_change_24h,
                    source = EXCLUDED.source
            """, token_mint, swap_time, price, volume_24h, price_change_24h, 'dexscreener')
        
        _stats['processed'] += 1
        
    except Exception as e:
        print(f"[DEXSCREENER] Error storing metrics: {e}")
        _stats['failed'] += 1


async def process_worker(worker_id: int, pool: asyncpg.Pool):
    """Worker to process swaps from database queue as fast as possible"""
    async with httpx.AsyncClient() as client:
        while True:
            try:
                async with pool.acquire() as conn:
                    # Get next unprocessed item from queue
                    row = await conn.fetchrow("""
                        UPDATE dexscreener_queue
                        SET processing = TRUE
                        WHERE id = (
                            SELECT id FROM dexscreener_queue
                            WHERE processed = FALSE AND processing = FALSE
                            ORDER BY created_at
                            LIMIT 1
                            FOR UPDATE SKIP LOCKED
                        )
                        RETURNING id, token_mint, swap_time, side
                    """)
                    
                    if not row:
                        # No items in queue, wait a bit
                        await asyncio.sleep(0.1)
                        continue
                    
                    queue_id = row['id']
                    token_mint = row['token_mint']
                    swap_time = row['swap_time']
                    side = row['side']
                    
                    # Check cache first
                    now = time.time()
                    if token_mint in _token_cache:
                        cache_time, cached_data = _token_cache[token_mint]
                        if now - cache_time < CACHE_DURATION:
                            # Use cached data
                            await store_point_in_time_metrics(
                                pool, token_mint, swap_time, cached_data, side
                            )
                            _stats['cached'] += 1
                            
                            # Mark as processed
                            await conn.execute("""
                                UPDATE dexscreener_queue 
                                SET processed = TRUE, processing = FALSE 
                                WHERE id = $1
                            """, queue_id)
                            continue
                    
                    # Skip if already being processed by another worker
                    if token_mint in _processing_tokens:
                        # Release this item
                        await conn.execute("""
                            UPDATE dexscreener_queue 
                            SET processing = FALSE 
                            WHERE id = $1
                        """, queue_id)
                        continue
                    
                    _processing_tokens.add(token_mint)
                    
                    try:
                        # Fetch from DexScreener
                        pair_data = await fetch_dexscreener_metrics(client, token_mint)
                        
                        if pair_data:
                            # Cache the data
                            _token_cache[token_mint] = (now, pair_data)
                            
                            # Store metrics
                            await store_point_in_time_metrics(
                                pool, token_mint, swap_time, pair_data, side
                            )
                            
                            # Clean cache if too large
                            if len(_token_cache) > 10000:
                                # Remove oldest half
                                sorted_cache = sorted(_token_cache.items(), 
                                                    key=lambda x: x[1][0])
                                for token, _ in sorted_cache[:5000]:
                                    del _token_cache[token]
                        else:
                            _stats['not_found'] += 1
                            
                        # Mark as processed
                        await conn.execute("""
                            UPDATE dexscreener_queue 
                            SET processed = TRUE, processing = FALSE 
                            WHERE id = $1
                        """, queue_id)
                        
                    finally:
                        _processing_tokens.discard(token_mint)
                    
            except Exception as e:
                print(f"[DEXSCREENER-{worker_id}] Error: {e}")
                await asyncio.sleep(0.1)


async def cleanup_old_queue_items(pool: asyncpg.Pool):
    """Clean up old processed items from queue"""
    while True:
        try:
            async with pool.acquire() as conn:
                # Delete processed items older than 1 hour
                cutoff = datetime.utcnow() - timedelta(hours=1)
                result = await conn.execute("""
                    DELETE FROM dexscreener_queue 
                    WHERE processed = TRUE AND created_at < $1
                """, cutoff)
                
                if result.split()[-1] != '0':
                    print(f"[DEXSCREENER] Cleaned up {result.split()[-1]} old queue items")
                    
        except Exception as e:
            print(f"[DEXSCREENER] Cleanup error: {e}")
            
        await asyncio.sleep(300)  # Run every 5 minutes


async def stats_monitor(pool: asyncpg.Pool):
    """Monitor and log statistics"""
    last_stats = _stats.copy()
    
    while True:
        await asyncio.sleep(30)
        
        # Get queue size
        async with pool.acquire() as conn:
            queue_size = await conn.fetchval("""
                SELECT COUNT(*) FROM dexscreener_queue 
                WHERE processed = FALSE
            """)
        
        # Calculate rates
        processed_rate = (_stats['processed'] - last_stats['processed']) / 30
        cached_rate = (_stats['cached'] - last_stats['cached']) / 30
        queued_rate = (_stats['queued'] - last_stats.get('queued', 0)) / 30
        
        print(f"\n[DEXSCREENER STATS]")
        print(f"  Queue: {queue_size} pending")
        print(f"  Processing: {len(_processing_tokens)} tokens")
        print(f"  Cache size: {len(_token_cache)} tokens")
        print(f"  Total queued: {_stats['queued']:,}")
        print(f"  Total processed: {_stats['processed']:,}")
        print(f"  Total cached hits: {_stats['cached']:,}")
        print(f"  Total not found: {_stats['not_found']:,}")
        print(f"  Total failed: {_stats['failed']:,}")
        print(f"  Queue rate: {queued_rate:.1f}/sec")
        print(f"  Processing rate: {processed_rate:.1f}/sec")
        print(f"  Cache hit rate: {cached_rate:.1f}/sec")
        
        last_stats = _stats.copy()


async def main():
    """Main function"""
    print("[DEXSCREENER] Starting DexScreener Realtime Metrics Fetcher...")
    print("[DEXSCREENER] No rate limits - processing at maximum speed!")
    
    pool = await get_pool()
    
    # Ensure tables exist
    await ensure_queue_table(pool)
    
    async with pool.acquire() as conn:
        await conn.execute("""
            CREATE TABLE IF NOT EXISTS point_in_time_prices (
                token_mint VARCHAR(64) NOT NULL,
                swap_time TIMESTAMP NOT NULL,
                price_usd FLOAT,
                volume_24h FLOAT,
                price_change_24h FLOAT,
                source VARCHAR(32),
                created_at TIMESTAMP DEFAULT NOW(),
                PRIMARY KEY (token_mint, swap_time)
            );
            
            CREATE INDEX IF NOT EXISTS idx_pit_prices_source 
            ON point_in_time_prices(source);
        """)
    
    # Start many workers for maximum parallel processing
    num_workers = 3  # Limited by database pool size (5 connections, leaving 2 for monitor/cleanup)
    workers = []
    
    for i in range(num_workers):
        worker = asyncio.create_task(process_worker(i, pool))
        workers.append(worker)
    
    # Start stats monitor
    monitor = asyncio.create_task(stats_monitor(pool))
    
    # Start cleanup task
    cleanup = asyncio.create_task(cleanup_old_queue_items(pool))
    
    # Wait for all tasks
    await asyncio.gather(monitor, cleanup, *workers)


# Export function for collector to use
async def queue_swap(token_mint: str, block_time: datetime, side: str) -> bool:
    """Queue a swap for processing - can be called from other processes"""
    try:
        pool = await get_pool()
        async with pool.acquire() as conn:
            await conn.execute("""
                INSERT INTO dexscreener_queue (token_mint, swap_time, side)
                VALUES ($1, $2, $3)
            """, token_mint, block_time, side)
        _stats['queued'] += 1
        return True
    except Exception as e:
        print(f"[DEXSCREENER] Failed to queue swap: {e}")
        return False


if __name__ == "__main__":
    asyncio.run(main()) 