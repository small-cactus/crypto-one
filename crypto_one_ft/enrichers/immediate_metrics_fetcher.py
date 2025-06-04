#!/usr/bin/env python3
"""
Immediate Metrics Fetcher
Fetches token metrics immediately when a buy/sell swap is detected
This ensures we have point-in-time data for accurate ROI calculations
"""
import asyncio
import httpx
import os
import sys
import time
from datetime import datetime
from typing import Optional, Dict, List
import asyncpg

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from utils.db import get_pool
from math import log1p

# CoinGecko configuration
COINGECKO_API_KEY = os.getenv("COINGECKO_API_KEY")
USE_FREE_TIER = os.getenv("COINGECKO_FREE_TIER", "true").lower() == "true"
COINGECKO_RATE_LIMIT = 30 if USE_FREE_TIER else 500

COINGECKO_URL = (
    "https://api.coingecko.com/api/v3/simple/token_price/solana"
    "?contract_addresses={}&vs_currencies=usd"
    "&include_market_cap=true&include_24hr_vol=true"
    "&include_24hr_change=true&include_last_updated_at=true"
)

# Rate limiter for CoinGecko
_cg_requests: List[float] = []

# Process immediate metrics from database queue

# Cache to avoid duplicate requests
_recent_fetches: Dict[str, float] = {}
CACHE_DURATION = 10  # Don't fetch same token within 10 seconds


async def rate_limit_check() -> None:
    """Enforce CoinGecko rate limit"""
    now = time.time()
    _cg_requests[:] = [t for t in _cg_requests if now - t < 60]
    
    if len(_cg_requests) >= COINGECKO_RATE_LIMIT:
        wait_time = 60 - (now - _cg_requests[0]) + 1
        print(f"[IMMEDIATE] Rate limit reached, waiting {wait_time:.1f}s...")
        await asyncio.sleep(wait_time)
        _cg_requests[:] = [t for t in _cg_requests if now - t < 60]
    
    _cg_requests.append(now)


async def fetch_immediate_metrics(client: httpx.AsyncClient, mint: str) -> Optional[dict]:
    """Fetch token metrics from CoinGecko immediately"""
    try:
        await rate_limit_check()
        
        url = COINGECKO_URL.format(mint)
        headers = {}
        if COINGECKO_API_KEY:
            headers["x-cg-demo-api-key"] = COINGECKO_API_KEY
        
        r = await client.get(url, headers=headers, timeout=5)  # Shorter timeout for immediacy
        
        if r.status_code == 200:
            data = r.json()
            token_data = data.get(mint.lower()) or data.get(mint.upper()) or data.get(mint)
            if token_data:
                return token_data
        elif r.status_code == 429:
            print(f"[IMMEDIATE] Rate limited for {mint[:8]}...")
        elif r.status_code == 404:
            # Token not on CoinGecko yet
            return None
            
    except Exception as e:
        print(f"[IMMEDIATE] Error fetching {mint[:8]}...: {e}")
    
    return None


async def insert_point_in_time_metrics(pool: asyncpg.Pool, swap_data: Dict, cg_data: Optional[dict]) -> None:
    """Insert metrics with timestamp matching the swap time"""
    try:
        mint = swap_data['token_mint']
        swap_time = swap_data['block_time']
        
        # If we have CoinGecko data, use it
        if cg_data:
            liquidity = float(cg_data.get("usd_market_cap") or 0)
            price_usd = float(cg_data.get("usd") or 0)
            volume_24h = float(cg_data.get("usd_24h_vol") or 0)
            price_change_24h = float(cg_data.get("usd_24h_change") or 0)
        else:
            # Use defaults for new tokens
            liquidity = 0
            price_usd = 0
            volume_24h = 0
            price_change_24h = 0
        
        # Calculate derived metrics
        age_min = 0  # Will be updated if we have creation time
        if cg_data and cg_data.get("last_updated_at"):
            pair_created = cg_data.get("last_updated_at")
            age_min = (swap_time.timestamp() - pair_created) / 60 if pair_created else 0
        
        # Log transforms
        pair_age_log = log1p(age_min)
        
        # Insert with swap timestamp for point-in-time accuracy
        async with pool.acquire() as con:
            # Insert slow metrics
            await con.execute(
                """
                INSERT INTO token_metrics_slow(
                    token_mint, ts, liquidity,
                    buyers_total, sellers_total,
                    holders, top10_share, age_min,
                    buyers_total_log, sellers_total_log,
                    holders_log, pair_age_log
                ) VALUES($1,$2,$3,$4,$5,$6,$7,$8,$9,$10,$11,$12)
                ON CONFLICT (token_mint, ts) DO UPDATE SET
                    liquidity = EXCLUDED.liquidity,
                    age_min = EXCLUDED.age_min,
                    pair_age_log = EXCLUDED.pair_age_log
                """,
                mint,
                swap_time,  # Use swap time, not current time!
                liquidity,
                None,  # buyers_total
                None,  # sellers_total
                None,  # holders
                None,  # top10_share
                age_min,
                None,  # buyers_total_log
                None,  # sellers_total_log
                None,  # holders_log
                pair_age_log
            )
            
            # Also store point-in-time price if available
            if price_usd > 0:
                await con.execute(
                    """
                    INSERT INTO point_in_time_prices(
                        token_mint, swap_time, price_usd, 
                        volume_24h, price_change_24h, source
                    ) VALUES($1,$2,$3,$4,$5,$6)
                    ON CONFLICT (token_mint, swap_time) DO UPDATE SET
                        price_usd = EXCLUDED.price_usd,
                        volume_24h = EXCLUDED.volume_24h,
                        price_change_24h = EXCLUDED.price_change_24h
                    """,
                    mint, swap_time, price_usd, 
                    volume_24h, price_change_24h, 'coingecko'
                )
            
        print(f"[IMMEDIATE] ✅ Stored point-in-time metrics for {mint[:8]}... at {swap_time}")
        
    except Exception as e:
        print(f"[IMMEDIATE] ❌ Failed to insert metrics: {e}")


async def process_immediate_requests(pool: asyncpg.Pool):
    """Process immediate metric requests from database queue"""
    async with httpx.AsyncClient() as client:
        while True:
            try:
                # Get pending requests from database
                async with pool.acquire() as conn:
                    # Get and claim up to 10 pending requests
                    pending = await conn.fetch("""
                        UPDATE immediate_metrics_queue
                        SET processed = true, processed_at = NOW()
                        WHERE id IN (
                            SELECT id FROM immediate_metrics_queue
                            WHERE processed = false
                            ORDER BY created_at ASC
                            LIMIT 10
                            FOR UPDATE SKIP LOCKED
                        )
                        RETURNING token_mint, swap_time, side, price_in_sol
                    """)
                
                if not pending:
                    await asyncio.sleep(1)  # No pending requests
                    continue
                
                for row in pending:
                    mint = row['token_mint']
                    swap_data = {
                        'token_mint': mint,
                        'block_time': row['swap_time'],
                        'side': row['side'],
                        'price_in_sol': row['price_in_sol']
                    }
                    
                    # Check cache
                    now = time.time()
                    last_fetch = _recent_fetches.get(mint, 0)
                    
                    if now - last_fetch < CACHE_DURATION:
                        print(f"[IMMEDIATE] Skipping {mint[:8]}... (cached)")
                        continue
                    
                    # Fetch metrics immediately
                    print(f"[IMMEDIATE] Fetching metrics for {swap_data['side']} swap of {mint[:8]}...")
                    cg_data = await fetch_immediate_metrics(client, mint)
                    
                    # Store point-in-time metrics
                    await insert_point_in_time_metrics(pool, swap_data, cg_data)
                    
                    # Update cache
                    _recent_fetches[mint] = now
                
                # Clean old cache entries periodically
                if len(_recent_fetches) > 1000:
                    _recent_fetches.clear()
                    
            except Exception as e:
                print(f"[IMMEDIATE] Error processing request: {e}")
                await asyncio.sleep(1)


async def main():
    """Main function"""
    print("[IMMEDIATE] Starting Immediate Metrics Fetcher...")
    
    # Create necessary tables
    pool = await get_pool()
    async with pool.acquire() as con:
        # Create immediate metrics queue table
        await con.execute("""
            CREATE TABLE IF NOT EXISTS immediate_metrics_queue (
                id SERIAL PRIMARY KEY,
                token_mint VARCHAR(64) NOT NULL,
                swap_time TIMESTAMP NOT NULL,
                side VARCHAR(10),
                price_in_sol FLOAT,
                processed BOOLEAN DEFAULT FALSE,
                created_at TIMESTAMP DEFAULT NOW(),
                processed_at TIMESTAMP,
                UNIQUE(token_mint, swap_time)
            );
            
            CREATE INDEX IF NOT EXISTS idx_imq_processed 
            ON immediate_metrics_queue(processed, created_at) 
            WHERE processed = false;
        """)
        
        # Create point_in_time_prices table
        await con.execute("""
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
            
            CREATE INDEX IF NOT EXISTS idx_pit_prices_mint_time 
            ON point_in_time_prices(token_mint, swap_time DESC);
        """)
        
        print("[IMMEDIATE] Tables created/verified")
    
    # Start processing immediate requests
    await process_immediate_requests(pool)


if __name__ == "__main__":
    asyncio.run(main()) 