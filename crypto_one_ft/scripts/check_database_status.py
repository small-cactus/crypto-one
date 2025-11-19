#!/usr/bin/env python3
"""Check the current status of the database"""
import asyncio
import sys
import os
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from utils.db import get_pool
from datetime import datetime, timedelta


async def check_status():
    pool = await get_pool()
    
    async with pool.acquire() as con:
        # Count raw swaps
        total_swaps = await con.fetchval("SELECT COUNT(*) FROM raw_swaps")
        recent_swaps = await con.fetchval(
            "SELECT COUNT(*) FROM raw_swaps WHERE block_time > NOW() - INTERVAL '1 hour'"
        )
        
        # Count matched trades
        matched_trades = await con.fetchval("SELECT COUNT(*) FROM matched_trades")
        
        # Count tokens with slow metrics
        tokens_with_metrics = await con.fetchval("SELECT COUNT(DISTINCT token_mint) FROM token_metrics_slow")
        recent_metrics = await con.fetchval(
            "SELECT COUNT(DISTINCT token_mint) FROM token_metrics_slow WHERE ts > NOW() - INTERVAL '10 minutes'"
        )
        
        # ML-ready trades (matched trades with metrics)
        ml_ready = await con.fetchval("""
            SELECT COUNT(*) FROM matched_trades mt
            WHERE EXISTS (
                SELECT 1 FROM token_metrics_slow tms 
                WHERE tms.token_mint = mt.token_mint
                AND ABS(EXTRACT(EPOCH FROM (tms.ts - mt.buy_time))) < 300
            )
        """)
        
        # Get swap rate
        first_swap = await con.fetchval("SELECT MIN(block_time) FROM raw_swaps")
        if first_swap:
            duration = (datetime.utcnow() - first_swap).total_seconds()
            swap_rate = total_swaps / duration if duration > 0 else 0
        else:
            swap_rate = 0
            
    print("📊 Database Status")
    print("=" * 50)
    print(f"Total swaps collected: {total_swaps:,}")
    print(f"Swaps in last hour: {recent_swaps:,}")
    print(f"Current swap rate: {swap_rate:.1f} swaps/sec")
    print("")
    print(f"Matched trades: {matched_trades:,}")
    print(f"Tokens with metrics: {tokens_with_metrics:,}")
    print(f"Recently updated metrics: {recent_metrics:,}")
    print("")
    print(f"✅ ML-ready trades: {ml_ready:,}")
    
    if matched_trades > 0:
        coverage = (ml_ready / matched_trades) * 100
        print(f"📈 Coverage: {coverage:.1f}%")


if __name__ == "__main__":
    asyncio.run(check_status()) 