# crypto_one_ft/enrichers/token_metrics_updater.py
import asyncio
import httpx
import datetime as dt
import sys
import os
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from utils.db import get_pool
from math import log1p
from typing import Optional, Dict, List
import time
import asyncpg

# CoinGecko API configuration
COINGECKO_API_KEY = os.getenv("COINGECKO_API_KEY")
USE_FREE_TIER = os.getenv("COINGECKO_FREE_TIER", "false").lower() == "true"  # Default to paid tier

# CoinGecko endpoint (contract address on Solana)
# Using the more comprehensive endpoint for additional data
COINGECKO_URL = (
    "https://api.coingecko.com/api/v3/simple/token_price/solana"
    "?contract_addresses={}&vs_currencies=usd"
    "&include_market_cap=true&include_24hr_vol=true"
    "&include_24hr_change=true&include_last_updated_at=true"
)

# Rate limiting settings 
COINGECKO_RATE_LIMIT = 30 if USE_FREE_TIER else 1000  # 30/min free, 1000/min paid

# Rate limiter tracking - only track actual API calls
_api_call_times: List[float] = []

# Queue for on-demand bootstrap requests from collector
bootstrap_queue: asyncio.Queue[str] = asyncio.Queue()


async def rate_limit_check() -> None:
    """Enforce CoinGecko rate limit - only for actual API calls"""
    now = time.time()
    
    # Remove requests older than 1 minute
    _api_call_times[:] = [t for t in _api_call_times if now - t < 60]
    
    # If we've hit the limit, wait
    if len(_api_call_times) >= COINGECKO_RATE_LIMIT:
        wait_time = 60 - (now - _api_call_times[0]) + 0.1
        print(f"[RATE LIMIT] Hit {COINGECKO_RATE_LIMIT} req/min limit, waiting {wait_time:.1f}s...")
        await asyncio.sleep(wait_time)
        # Clean up after waiting
        now = time.time()
        _api_call_times[:] = [t for t in _api_call_times if now - t < 60]
    
    # Record this API call
    _api_call_times.append(now)


async def fetch_coingecko(
    client: httpx.AsyncClient, mint: str, retry_count: int = 0
) -> Optional[dict]:
    """Fetch token info from CoinGecko with retry logic"""
    try:
        # Check rate limit before making request
        await rate_limit_check()
        
        # Build URL with API key if available
        url = COINGECKO_URL.format(mint)
        headers = {}
        if COINGECKO_API_KEY:
            # Use pro API key header for paid tier
            if USE_FREE_TIER:
                headers["x-cg-demo-api-key"] = COINGECKO_API_KEY
            else:
                headers["x-cg-pro-api-key"] = COINGECKO_API_KEY
        
        r = await client.get(url, headers=headers, timeout=10)
        
        if r.status_code == 200:
            data = r.json()
            # CoinGecko returns data keyed by contract address
            token_data = data.get(mint.lower()) or data.get(mint.upper()) or data.get(mint)
            if token_data:
                return token_data
        elif r.status_code == 429:
            # Rate limited by CoinGecko - shouldn't happen with our limiter
            print(f"⚠️ Rate limited by CoinGecko for {mint[:8]}...")
        elif r.status_code == 404:
            # Token not found - this is normal for very new tokens
            pass  # Don't print anything for 404s
        else:
            print(f"CoinGecko returned {r.status_code} for {mint[:8]}...")
    except Exception as e:
        print(f"Error fetching CoinGecko data for {mint[:8]}...: {e}")
    return None


async def insert_slow_metrics(pool: asyncpg.Pool, mint: str, cg: dict) -> None:
    """Insert slow metrics into database with all available CoinGecko data"""
    try:
        # Extract all available data from CoinGecko
        price = float(cg.get("usd", 0))
        liquidity = float(cg.get("usd_market_cap", 0))
        volume_24h = float(cg.get("usd_24h_vol", 0))
        change_24h = float(cg.get("usd_24h_change", 0))
        
        # Get last updated time and calculate age
        last_updated_at = cg.get("last_updated_at")  # unix secs
        pair_created = last_updated_at or 0
        age_min = (dt.datetime.utcnow().timestamp() - pair_created) / 60 if pair_created else 0
        
        # CoinGecko doesn't provide these fields - set to None or calculate defaults
        volume_m5 = None  # 5-minute volume not available
        rsi14 = None  # Technical indicator - would need price history
        trend5m = None  # Would need 5-min candles
        trend15m = None  # Would need 15-min candles
        macd_fast = None  # Technical indicator
        macd_slow = None  # Technical indicator
        macd_hist = None  # Technical indicator
        buys_total = None  # Not provided by CoinGecko
        buyers_total = None  # Not provided by CoinGecko
        sellers_total = None  # Not provided by CoinGecko
        holders = None  # Not provided by CoinGecko
        top10_share = None  # Not provided by CoinGecko
        buys_per_min = None  # Not provided by CoinGecko
        buyer_sell_gap = None  # Not provided by CoinGecko
        
        # Log transforms for available data
        buyers_total_log = log1p(buyers_total) if buyers_total is not None else None
        sellers_total_log = log1p(sellers_total) if sellers_total is not None else None
        holders_log = log1p(holders) if holders is not None else None
        pair_age_log = log1p(age_min)
        
        # Insert into database with all fields
        now = dt.datetime.utcnow()
        async with pool.acquire() as con:
            await con.execute(
                """
                INSERT INTO token_metrics_slow(
                  token_mint, ts, price, liquidity, volume_m5,
                  rsi14, trend5m, trend15m, macd_fast, macd_slow, macd_hist,
                  buys_total, buyers_total, sellers_total,
                  holders, top10_share, age_min,
                  buys_per_min, buyer_sell_gap,
                  buyers_total_log, sellers_total_log,
                  holders_log, pair_age_log)
                VALUES($1,$2,$3,$4,$5,$6,$7,$8,$9,$10,$11,$12,$13,$14,$15,$16,$17,$18,$19,$20,$21,$22,$23)
                ON CONFLICT (token_mint, ts) DO UPDATE SET
                  price = EXCLUDED.price,
                  liquidity = EXCLUDED.liquidity,
                  volume_m5 = EXCLUDED.volume_m5,
                  rsi14 = EXCLUDED.rsi14,
                  trend5m = EXCLUDED.trend5m,
                  trend15m = EXCLUDED.trend15m,
                  macd_fast = EXCLUDED.macd_fast,
                  macd_slow = EXCLUDED.macd_slow,
                  macd_hist = EXCLUDED.macd_hist,
                  buys_total = EXCLUDED.buys_total,
                  buyers_total = EXCLUDED.buyers_total,
                  sellers_total = EXCLUDED.sellers_total,
                  holders = EXCLUDED.holders,
                  top10_share = EXCLUDED.top10_share,
                  age_min = EXCLUDED.age_min,
                  buys_per_min = EXCLUDED.buys_per_min,
                  buyer_sell_gap = EXCLUDED.buyer_sell_gap,
                  buyers_total_log = EXCLUDED.buyers_total_log,
                  sellers_total_log = EXCLUDED.sellers_total_log,
                  holders_log = EXCLUDED.holders_log,
                  pair_age_log = EXCLUDED.pair_age_log
                """,
                mint,
                now,
                price,
                liquidity,
                volume_m5,
                rsi14,
                trend5m,
                trend15m,
                macd_fast,
                macd_slow,
                macd_hist,
                buys_total,
                buyers_total,
                sellers_total,
                holders,
                top10_share,
                age_min,
                buys_per_min,
                buyer_sell_gap,
                buyers_total_log,
                sellers_total_log,
                holders_log,
                pair_age_log,
            )
            
        # Log what we actually got from CoinGecko
        print(f"✅ Updated slow metrics for {mint[:8]}... (price=${price:.6f}, mcap=${liquidity:,.0f}, vol24h=${volume_24h:,.0f})")
            
    except Exception as e:
        print(f"❌ Failed to insert slow metrics for {mint[:8]}...: {e}")


async def process_token_batch(client: httpx.AsyncClient, pool: asyncpg.Pool, tokens: List[dict]) -> int:
    """Process a batch of tokens in parallel"""
    successful = 0
    
    # Process tokens concurrently
    tasks = []
    for token in tokens:
        mint = token['token_mint']
        task = process_single_token(client, pool, mint)
        tasks.append(task)
    
    # Wait for all to complete
    results = await asyncio.gather(*tasks, return_exceptions=True)
    
    for i, result in enumerate(results):
        if result is True:
            successful += 1
        elif isinstance(result, Exception):
            print(f"Error processing {tokens[i]['token_mint'][:8]}...: {result}")
            
    return successful


async def process_single_token(client: httpx.AsyncClient, pool: asyncpg.Pool, mint: str) -> bool:
    """Process a single token"""
    # Skip if we have a very recent update (5 minutes)
    async with pool.acquire() as con:
        recent = await con.fetchval(
            """
            SELECT 1 FROM token_metrics_slow 
            WHERE token_mint = $1 AND ts > NOW() - INTERVAL '5 minutes' 
            LIMIT 1
            """, 
            mint
        )
    
    if recent:
        return False  # Already have recent data
        
    # Fetch from CoinGecko
    cg_data = await fetch_coingecko(client, mint)
    if cg_data:
        await insert_slow_metrics(pool, mint, cg_data)
        print(f"✅ Updated slow metrics for {mint[:8]}...")
        return True
    
    return False


async def loop() -> None:
    pool = await get_pool()
    
    # Log API key and rate limit status
    tier_status = "free tier" if USE_FREE_TIER else "paid tier"
    api_status = "with API key" if COINGECKO_API_KEY else "without API key"
    print(f"🔑 CoinGecko: {tier_status} {api_status} (rate limit: {COINGECKO_RATE_LIMIT} req/min)")
    
    async with httpx.AsyncClient() as client:
        poll_count = 0
        total_successful = 0
        
        # Use full API capacity - with paid tier we can be more aggressive
        batch_size = min(COINGECKO_RATE_LIMIT, 200)  # Process large batches but not too large for memory
        
        while True:
            try:
                poll_count += 1
                batch_start = time.time()
                
                # Get high priority tokens that need metrics
                async with pool.acquire() as con:
                    # Priority 1: Tokens with matched trades but no slow metrics
                    priority_tokens = await con.fetch(
                        """
                        SELECT DISTINCT mt.token_mint, COUNT(*) as trade_count
                        FROM matched_trades mt
                        WHERE NOT EXISTS (
                            SELECT 1 FROM token_metrics_slow tms 
                            WHERE tms.token_mint = mt.token_mint 
                            AND tms.ts > NOW() - INTERVAL '5 minutes'
                        )
                        GROUP BY mt.token_mint
                        ORDER BY trade_count DESC
                        LIMIT $1
                        """,
                        batch_size
                    )
                    
                    if len(priority_tokens) < batch_size:
                        # Fill remaining slots with recent swap tokens
                        remaining = batch_size - len(priority_tokens)
                        additional_tokens = await con.fetch(
                            """
                            SELECT DISTINCT rs.token_mint, COUNT(*) as swap_count
                            FROM raw_swaps rs
                            WHERE rs.block_time > NOW() - INTERVAL '1 hour'
                            AND rs.token_mint NOT IN (
                                SELECT token_mint FROM token_metrics_slow 
                                WHERE ts > NOW() - INTERVAL '5 minutes'
                            )
                            AND rs.token_mint NOT IN (
                                SELECT token_mint FROM unnest($1::text[]) AS token_mint
                            )
                            GROUP BY rs.token_mint
                            ORDER BY swap_count DESC
                            LIMIT $2
                            """,
                            [t['token_mint'] for t in priority_tokens],
                            remaining
                        )
                        
                        # Combine both lists
                        all_tokens = list(priority_tokens) + list(additional_tokens)
                    else:
                        all_tokens = list(priority_tokens)
                
                if not all_tokens:
                    print(f"[Poll {poll_count}] No tokens need updates, waiting...")
                    await asyncio.sleep(10)
                    continue
                    
                print(f"\n[Poll {poll_count}] Processing {len(all_tokens)} tokens...")
                print(f"  - {len(priority_tokens)} from matched trades")
                if len(all_tokens) > len(priority_tokens):
                    print(f"  - {len(all_tokens) - len(priority_tokens)} from recent swaps")
                
                # Process batch
                successful = await process_token_batch(client, pool, all_tokens)
                total_successful += successful
                
                # Calculate timing
                batch_duration = time.time() - batch_start
                api_calls_made = len([t for t in _api_call_times if t > batch_start])
                
                print(f"\n[Poll {poll_count}] Results:")
                print(f"  - Processed: {successful}/{len(all_tokens)} tokens")
                print(f"  - API calls: {api_calls_made}")
                print(f"  - Duration: {batch_duration:.1f}s")
                print(f"  - Total successful: {total_successful}")
                print(f"  - Current rate: {len(_api_call_times)}/{COINGECKO_RATE_LIMIT} req/min")
                
                # If we have capacity, loop immediately
                if len(_api_call_times) < COINGECKO_RATE_LIMIT - 5:
                    continue
                else:
                    # Otherwise wait a bit
                    await asyncio.sleep(5)
                    
            except Exception as e:
                print(f"Error in main loop: {e}")
                import traceback
                traceback.print_exc()
                await asyncio.sleep(5)


if __name__ == "__main__":
    asyncio.run(loop()) 