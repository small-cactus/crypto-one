# crypto_one_ft/enrichers/fast_metrics_updater.py
import asyncio
from collections import defaultdict, deque
from datetime import datetime, timedelta
import sys
import os
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from utils.db import get_pool
from typing import Dict, List, Tuple, Optional
import time
import asyncpg
import logging

# Time windows in seconds
WINDOW_5MIN = 300
WINDOW_15MIN = 900
RSI_PERIOD = 14

# MACD parameters (same as before)
FAST, SLOW, SIGNAL = 12, 26, 9
ALPHA_FAST = 2 / (FAST + 1)
ALPHA_SLOW = 2 / (SLOW + 1)
ALPHA_SIG = 2 / (SIGNAL + 1)

# Per-token state
price_ring: Dict[str, deque] = defaultdict(lambda: deque(maxlen=1000))
macd_state: Dict[str, Tuple[float, float, float]] = defaultdict(lambda: (0.0, 0.0, 0.0))
last_update: Dict[str, float] = defaultdict(float)

# Database insert SQL
INSERT_SQL = """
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
"""


def prune_older_than(ring: deque, window_seconds: int) -> None:
    """Remove entries older than window_seconds from the ring buffer."""
    if not ring:
        return
    
    cutoff = time.time() - window_seconds
    while ring and ring[0][0] < cutoff:
        ring.popleft()


def calculate_rsi_from_ring(ring: deque, period: int = RSI_PERIOD) -> Optional[float]:
    """Calculate RSI from price ring buffer."""
    if len(ring) < period + 1:
        return None
    
    prices = [entry[1] for entry in ring]  # Extract prices
    gains = []
    losses = []
    
    for i in range(1, len(prices)):
        change = prices[i] - prices[i-1]
        if change > 0:
            gains.append(change)
            losses.append(0)
        else:
            gains.append(0)
            losses.append(abs(change))
    
    if len(gains) < period:
        return None
        
    avg_gain = sum(gains[-period:]) / period
    avg_loss = sum(losses[-period:]) / period
    
    if avg_loss == 0:
        return 100.0
    
    rs = avg_gain / avg_loss
    rsi = 100 - (100 / (1 + rs))
    return rsi


def update_macd(mint: str, price: float) -> Tuple[float, float, float]:
    """Update MACD indicators incrementally."""
    fast, slow, sig = macd_state[mint]
    
    # Initialize if first price
    if fast == 0 and slow == 0:
        fast = price
        slow = price
        sig = 0
    else:
        fast = price * ALPHA_FAST + fast * (1 - ALPHA_FAST)
        slow = price * ALPHA_SLOW + slow * (1 - ALPHA_SLOW)
    
    macd = fast - slow
    sig = macd * ALPHA_SIG + sig * (1 - ALPHA_SIG)
    hist = macd - sig
    
    macd_state[mint] = (fast, slow, sig)
    return fast, slow, hist


async def update_and_insert_fast_metrics(mint: str, pool: asyncpg.Pool) -> None:
    print(f"[fast_metrics] update_and_insert_fast_metrics called for {mint[:8]}")
    ring = price_ring[mint]
    
    if not ring:
        return
    
    # Get current state
    current_time = time.time()
    current_price = ring[-1][1]  # Last price
    
    # Calculate volume_m5
    cutoff_5m = current_time - WINDOW_5MIN
    volume_m5 = sum(abs(entry[2]) for entry in ring if entry[0] >= cutoff_5m)
    
    # Calculate trend5m
    trend5m = None
    for entry in ring:
        if entry[0] >= cutoff_5m:
            price_5m_ago = entry[1]
            if price_5m_ago > 0:
                trend5m = ((current_price - price_5m_ago) / price_5m_ago) * 100
            break
    
    # Calculate trend15m
    trend15m = None
    cutoff_15m = current_time - WINDOW_15MIN
    for entry in ring:
        if entry[0] >= cutoff_15m:
            price_15m_ago = entry[1]
            if price_15m_ago > 0:
                trend15m = ((current_price - price_15m_ago) / price_15m_ago) * 100
            break
    
    # Calculate RSI
    rsi14 = calculate_rsi_from_ring(ring)
    
    # Update MACD
    macd_fast, macd_slow, macd_hist = update_macd(mint, current_price)
    
    # Calculate buys_per_min and buyer_sell_gap from 5min window
    buys_5m = sum(1 for entry in ring if entry[0] >= cutoff_5m and entry[3] == "buy")
    sells_5m = sum(1 for entry in ring if entry[0] >= cutoff_5m and entry[3] == "sell")
    buys_per_min = buys_5m / 5.0 if buys_5m > 0 else 0
    buyer_sell_gap = buys_5m - sells_5m
    
    # Insert to database
    try:
        async with pool.acquire() as con:
            await con.execute(
                INSERT_SQL,
                mint,
                datetime.utcnow(),
                current_price,
                volume_m5,
                trend5m or 0,
                trend15m or 0,
                rsi14,
                macd_fast,
                macd_slow,
                macd_hist,
                buys_per_min,
                buyer_sell_gap
            )
        print(f"[fast_metrics] Updated for {mint[:8]} at {datetime.utcnow().isoformat(timespec='seconds')}")
    except Exception as e:
        print(f"[fast_metrics] Error inserting for {mint[:8]}: {e}")


async def add_swap_to_ring(
    mint: str, 
    timestamp: float, 
    price: float, 
    sol_delta: float, 
    side: str,
    pool: asyncpg.Pool
) -> None:
    try:
        # Ensure timestamp is a float representing seconds since epoch
        if isinstance(timestamp, datetime):
            timestamp = timestamp.timestamp()
        
        # Validate timestamp
        if not isinstance(timestamp, (int, float)):
            print(f"[ERROR] Invalid timestamp type: {type(timestamp)}")
            return
        
        # Validate mint
        if not mint or len(mint) < 32:
            print(f"[ERROR] Invalid token mint: {mint}")
            return
        
        # Validate price
        if not isinstance(price, (int, float)) or price <= 0:
            print(f"[ERROR] Invalid price: {price}")
            return
        
        # Validate sol_delta
        if not isinstance(sol_delta, (int, float)):
            print(f"[ERROR] Invalid SOL delta: {sol_delta}")
            return
        
        # Validate side
        if side not in ['buy', 'sell']:
            print(f"[ERROR] Invalid side: {side}")
            return
        
        # Add the swap to the ring buffer
        price_ring[mint].append((timestamp, price, sol_delta, side))
        
        # Prune old entries
        prune_older_than(price_ring[mint], WINDOW_15MIN)
        
        # Update metrics if enough time has passed
        current_time = time.time()
        last_update_time = last_update[mint]
        
        if current_time - last_update_time >= 10 or last_update_time == 0:
            await update_and_insert_fast_metrics(mint, pool)
            last_update[mint] = current_time
    
    except Exception as e:
        print(f"[ERROR] Failed to process swap for mint {mint}: {e}")
        import traceback
        traceback.print_exc()


# Bootstrap function for new mints
async def bootstrap_mint(mint: str, pool: asyncpg.Pool) -> None:
    """Initialize fast metrics for a brand new mint."""
    # Check if we have any data
    if mint not in price_ring or not price_ring[mint]:
        print(f"No swap data yet for {mint[:8]}... to bootstrap fast metrics")
        return
    
    # Force an immediate update
    await update_and_insert_fast_metrics(mint, pool)
    print(f"✅ Bootstrapped fast metrics for new mint {mint[:8]}...")


async def loop() -> None:
    pool = await get_pool()
    poll_count = 0
    while True:
        try:
            # Acquire a connection from the pool
            async with pool.acquire() as con:
                # Fetch recent swaps using the monitor's exact method
                swaps = await con.fetch("""
                    SELECT 
                        token_mint, 
                        block_time, 
                        price_in_sol, 
                        sol_delta, 
                        side
                    FROM raw_swaps 
                    WHERE block_time > NOW() - INTERVAL '5 minutes'
                    AND token_mint IS NOT NULL
                    AND token_mint != ''
                    ORDER BY block_time ASC
                    LIMIT 1000
                """)
            
            # If no swaps in the last 5 minutes, get historical data
            if not swaps:
                # Reacquire connection for historical data
                async with pool.acquire() as con:
                    print("[DEBUG] No recent swaps found, fetching historical data...")
                    swaps = await con.fetch("""
                        SELECT 
                            token_mint, 
                            block_time, 
                            price_in_sol, 
                            sol_delta, 
                            side
                        FROM raw_swaps 
                        WHERE block_time > (SELECT MAX(block_time) - INTERVAL '5 minutes' FROM raw_swaps)
                        AND token_mint IS NOT NULL
                        AND token_mint != ''
                        ORDER BY block_time ASC
                        LIMIT 1000
                    """)
            
            if not swaps:
                print("[DEBUG] No swaps found at all, sleeping...")
                await asyncio.sleep(10)
                continue
            
            print(f"\n[DEBUG] Processing {len(swaps)} swaps...")
            processed_count = 0
            skipped_count = 0
            
            # Reuse the same connection for processing
            async with pool.acquire() as con:
                for swap in swaps:
                    try:
                        # Validate and extract token mint
                        mint = swap['token_mint']
                        if not mint or len(mint) < 32:  # Basic sanity check
                            print(f"[DEBUG] Skipping swap with invalid mint: {mint}")
                            skipped_count += 1
                            continue
                        
                        # Handle timestamp conversion
                        try:
                            # If block_time is a datetime, use its timestamp
                            # If it's already a float/int, use it directly
                            if isinstance(swap['block_time'], datetime):
                                timestamp = swap['block_time'].timestamp()
                            elif isinstance(swap['block_time'], (int, float)):
                                timestamp = float(swap['block_time'])
                            else:
                                print(f"[DEBUG] Invalid timestamp type for mint {mint}: {type(swap['block_time'])}")
                                skipped_count += 1
                                continue
                        except (AttributeError, ValueError, TypeError) as e:
                            print(f"[DEBUG] Timestamp conversion error for mint {mint}: {e}")
                            skipped_count += 1
                            continue
                        
                        # Use price_in_sol for price
                        try:
                            price = float(swap['price_in_sol'] or 0.0)
                            if price <= 0:
                                print(f"[DEBUG] Skipping swap with invalid price: {price}")
                                skipped_count += 1
                                continue
                        except (TypeError, ValueError) as e:
                            print(f"[DEBUG] Invalid price for mint {mint}: {e}")
                            skipped_count += 1
                            continue
                        
                        # Use sol_delta 
                        try:
                            sol_delta = float(swap['sol_delta'] or 0.0)
                        except (TypeError, ValueError):
                            sol_delta = 0.0
                        
                        # Use side
                        side = swap['side'] or 'unknown'
                        
                        # Add swap to ring buffer
                        await add_swap_to_ring(mint, timestamp, price, sol_delta, side, pool)
                        processed_count += 1
                    
                    except Exception as swap_error:
                        print(f"[DEBUG] Error processing swap: {swap_error}")
                        skipped_count += 1
                        continue
            
            poll_count += 1
            print(f"[DEBUG] Completed poll cycle {poll_count}:")
            print(f"  - Total swaps: {len(swaps)}")
            print(f"  - Processed: {processed_count}")
            print(f"  - Skipped: {skipped_count}")
            await asyncio.sleep(5)
        
        except Exception as e:
            print(f"[DEBUG] Error in main loop: {e}")
            # If there's an error, print out more details
            import traceback
            traceback.print_exc()
            await asyncio.sleep(30)


if __name__ == "__main__":
    asyncio.run(loop()) 