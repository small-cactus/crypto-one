"""
Rate Limiting Coordinator
Tracks matched trades per minute and controls Helius stream collection
"""
import asyncio
import asyncpg
import time
from datetime import datetime, timedelta
from typing import Dict, Optional
import os
import sys
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from utils.db import get_pool
from utils.shared_config import get_max_tokens_per_minute

# Track matched trades per minute
matched_trades_timestamps: list[float] = []
_lock = asyncio.Lock()
_paused = False

async def get_matched_trades_last_minute(pool: asyncpg.Pool) -> int:
    """Get count of matched trades in the last minute from database"""
    try:
        async with pool.acquire() as conn:
            count = await conn.fetchval("""
                SELECT COUNT(*) 
                FROM matched_trades 
                WHERE buy_time > NOW() - INTERVAL '1 minute'
            """)
            return count or 0
    except Exception as e:
        print(f"[RATE_COORD] Error getting matched trades count: {e}")
        return 0

async def get_tokens_with_metrics_last_minute(pool: asyncpg.Pool) -> int:
    """Get count of unique tokens that received slow metrics in the last minute"""
    try:
        async with pool.acquire() as conn:
            count = await conn.fetchval("""
                SELECT COUNT(DISTINCT token_mint) 
                FROM token_metrics_slow 
                WHERE ts > NOW() - INTERVAL '1 minute'
            """)
            return count or 0
    except Exception as e:
        print(f"[RATE_COORD] Error getting tokens with metrics count: {e}")
        return 0

async def should_pause_collection() -> bool:
    """Check if we should pause Helius collection based on rate limits"""
    async with _lock:
        return _paused

async def update_collection_state(pool: asyncpg.Pool) -> bool:
    """Update collection state based on current metrics"""
    global _paused
    
    try:
        # Get max tokens per minute based on CoinGecko tier
        max_tokens = get_max_tokens_per_minute()
        
        # Get current tokens processed in last minute
        tokens_processed = await get_tokens_with_metrics_last_minute(pool)
        
        async with _lock:
            # If we're at or above limit, pause
            if tokens_processed >= max_tokens:
                if not _paused:
                    print(f"[RATE_COORD] Pausing Helius collection: {tokens_processed}/{max_tokens} tokens processed")
                _paused = True
            # Resume when we drop below 90% of limit
            elif tokens_processed < max_tokens * 0.9:
                if _paused:
                    print(f"[RATE_COORD] Resuming Helius collection: {tokens_processed}/{max_tokens} tokens processed")
                _paused = False
            
            return _paused
            
    except Exception as e:
        print(f"[RATE_COORD] Error updating collection state: {e}")
        return False

async def monitor_rate_limits(pool: asyncpg.Pool):
    """Continuously monitor and update rate limiting state"""
    print("[RATE_COORD] Starting rate limit monitor")
    
    while True:
        try:
            # Update collection state
            is_paused = await update_collection_state(pool)
            
            # Log current state every 30 seconds
            if int(time.time()) % 30 == 0:
                tokens_processed = await get_tokens_with_metrics_last_minute(pool)
                max_tokens = get_max_tokens_per_minute()
                status = "PAUSED" if is_paused else "ACTIVE"
                print(f"[RATE_COORD] Status: {status} | Tokens: {tokens_processed}/{max_tokens}")
            
            await asyncio.sleep(5)  # Check every 5 seconds
            
        except Exception as e:
            print(f"[RATE_COORD] Monitor error: {e}")
            await asyncio.sleep(10)

# Standalone service to run the monitor
async def main():
    """Run as standalone service"""
    pool = await get_pool()
    await monitor_rate_limits(pool)

if __name__ == "__main__":
    asyncio.run(main()) 