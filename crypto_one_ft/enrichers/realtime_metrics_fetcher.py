#!/usr/bin/env python3
"""
Realtime Metrics Fetcher - Ultra Fast
Processes metrics immediately, drops if rate limited
"""
import asyncio
import httpx
import os
import sys
import time
from typing import Optional, Dict, Set
import asyncpg
from datetime import datetime

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from utils.db import get_pool

# CoinGecko configuration – Pro (paid) tier
# Cheapest paid plan: 500 requests per minute
COINGECKO_API_KEY = os.getenv("COINGECKO_API_KEY")  # Pro key
COINGECKO_RATE_LIMIT = 500  # 500 req/min (Analyst / Starter plan)

COINGECKO_URL = (
    "https://pro-api.coingecko.com/api/v3/simple/token_price/solana"
    "?contract_addresses={}&vs_currencies=usd"
    "&include_market_cap=true&include_24hr_vol=true"
    "&include_24hr_change=true&include_last_updated_at=true"
)

# Global rate limiter
_last_minute_requests = []
_processing_tokens: Set[str] = set()  # Tokens currently being processed
_token_last_processed: Dict[str, float] = {}  # Last time each token was processed

# Direct queue for immediate processing
realtime_queue: asyncio.Queue = asyncio.Queue(maxsize=10000)


def can_make_request() -> bool:
    """Check if we can make a request without exceeding rate limit"""
    now = time.time()
    # Remove requests older than 60 seconds
    global _last_minute_requests
    _last_minute_requests = [t for t in _last_minute_requests if now - t < 60]
    
    # Check if under limit
    if len(_last_minute_requests) < COINGECKO_RATE_LIMIT:
        _last_minute_requests.append(now)
        return True
    return False


async def fetch_and_store_metrics(
    client: httpx.AsyncClient, 
    pool: asyncpg.Pool,
    token_mint: str,
    swap_time: datetime,
    side: str
) -> bool:
    """Fetch metrics and store immediately. Returns True if successful."""
    
    # Skip if recently processed (within 5 seconds)
    now = time.time()
    last_processed = _token_last_processed.get(token_mint, 0)
    if now - last_processed < 5:
        return False
    
    # Skip if already being processed
    if token_mint in _processing_tokens:
        return False
    
    # Check rate limit - DROP if would exceed
    if not can_make_request():
        print(f"[REALTIME] Dropping {token_mint[:8]}... - rate limit reached")
        return False
    
    _processing_tokens.add(token_mint)
    
    try:
        # Fetch from CoinGecko with ultra-short timeout
        url = COINGECKO_URL.format(token_mint)
        headers = {}
        if COINGECKO_API_KEY:
            headers["x-cg-pro-api-key"] = COINGECKO_API_KEY  # Pro header
        
        r = await client.get(url, headers=headers, timeout=2.0)  # 2 second timeout
        
        if r.status_code == 200:
            data = r.json()
            token_data = data.get(token_mint.lower()) or data.get(token_mint.upper()) or data.get(token_mint)
            
            if token_data:
                # Extract metrics
                liquidity = float(token_data.get("usd_market_cap") or 0)
                price_usd = float(token_data.get("usd") or 0)
                volume_24h = float(token_data.get("usd_24h_vol") or 0)
                
                # Store immediately
                async with pool.acquire() as conn:
                    # Insert slow metrics at swap time
                    await conn.execute("""
                        INSERT INTO token_metrics_slow(
                            token_mint, ts, liquidity,
                            buyers_total, sellers_total,
                            holders, top10_share, age_min,
                            buyers_total_log, sellers_total_log,
                            holders_log, pair_age_log
                        ) VALUES($1,$2,$3,$4,$5,$6,$7,$8,$9,$10,$11,$12)
                        ON CONFLICT (token_mint, ts) DO UPDATE SET
                            liquidity = EXCLUDED.liquidity
                    """, token_mint, swap_time, liquidity,
                    None, None, None, None, 0, None, None, None, 0)
                    
                    # Store point-in-time price
                    if price_usd > 0:
                        await conn.execute("""
                            INSERT INTO point_in_time_prices(
                                token_mint, swap_time, price_usd, 
                                volume_24h, price_change_24h, source
                            ) VALUES($1,$2,$3,$4,$5,$6)
                            ON CONFLICT DO NOTHING
                        """, token_mint, swap_time, price_usd, 
                        volume_24h, 0, 'coingecko')
                
                print(f"[REALTIME] ✅ {side} {token_mint[:8]}... @ ${price_usd:.8f}")
                _token_last_processed[token_mint] = now
                return True
                
        elif r.status_code == 429:
            print(f"[REALTIME] Rate limited by CoinGecko, dropping {token_mint[:8]}...")
        elif r.status_code == 404:
            # Token not on CoinGecko - this is fine for new tokens
            pass
            
    except asyncio.TimeoutError:
        print(f"[REALTIME] Timeout for {token_mint[:8]}... - dropping")
    except Exception as e:
        # Any error = drop the request, don't retry
        pass
    finally:
        _processing_tokens.discard(token_mint)
    
    return False


async def process_worker(worker_id: int, pool: asyncpg.Pool):
    """Worker to process swaps from queue"""
    async with httpx.AsyncClient() as client:
        processed = 0
        dropped = 0
        
        while True:
            try:
                # Get swap from queue
                swap_data = await realtime_queue.get()
                
                # Process immediately
                success = await fetch_and_store_metrics(
                    client, pool,
                    swap_data['token_mint'],
                    swap_data['block_time'],
                    swap_data['side']
                )
                
                if success:
                    processed += 1
                else:
                    dropped += 1
                
                # Log stats every 100 swaps
                if (processed + dropped) % 100 == 0:
                    print(f"[REALTIME-{worker_id}] Processed: {processed}, Dropped: {dropped}")
                    
            except Exception as e:
                print(f"[REALTIME-{worker_id}] Error: {e}")
                await asyncio.sleep(0.1)


async def stats_monitor():
    """Monitor and log statistics"""
    while True:
        await asyncio.sleep(30)
        queue_size = realtime_queue.qsize()
        requests_last_min = len(_last_minute_requests)
        tokens_processing = len(_processing_tokens)
        
        print(f"\n[REALTIME STATS]")
        print(f"  Queue: {queue_size}/10000")
        print(f"  Requests/min: {requests_last_min}/{COINGECKO_RATE_LIMIT}")
        print(f"  Processing: {tokens_processing} tokens")
        print(f"  Cached tokens: {len(_token_last_processed)}")


async def main():
    """Main function"""
    print("[REALTIME] Starting Realtime Metrics Fetcher...")
    print(f"[REALTIME] Rate limit: {COINGECKO_RATE_LIMIT} req/min")
    print("[REALTIME] Strategy: Process immediately or drop")
    
    pool = await get_pool()
    
    # Ensure tables exist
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
        """)
    
    # Start multiple workers for parallel processing
    num_workers = 5  # 5 workers to handle queue
    workers = []
    
    for i in range(num_workers):
        worker = asyncio.create_task(process_worker(i, pool))
        workers.append(worker)
    
    # Start stats monitor
    monitor = asyncio.create_task(stats_monitor())
    
    # Wait for all tasks
    await asyncio.gather(monitor, *workers)


# Export the queue for collector to use
def queue_swap(token_mint: str, block_time: datetime, side: str) -> bool:
    """Queue a swap for immediate processing"""
    try:
        realtime_queue.put_nowait({
            'token_mint': token_mint,
            'block_time': block_time,
            'side': side
        })
        return True
    except asyncio.QueueFull:
        # Queue full = drop
        return False


if __name__ == "__main__":
    asyncio.run(main()) 