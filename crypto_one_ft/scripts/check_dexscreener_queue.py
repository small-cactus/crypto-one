#!/usr/bin/env python3
"""Check DexScreener queue status and analyze missing metrics"""
import asyncio
import sys
import os
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from utils.db import get_pool
from datetime import datetime, timedelta

async def check_queue():
    pool = await get_pool()
    async with pool.acquire() as con:
        # Queue stats
        total_queued = await con.fetchval("SELECT COUNT(*) FROM dexscreener_queue")
        unprocessed = await con.fetchval("SELECT COUNT(*) FROM dexscreener_queue WHERE processed = FALSE")
        processing = await con.fetchval("SELECT COUNT(*) FROM dexscreener_queue WHERE processing = TRUE AND processed = FALSE")
        
        print("=== DexScreener Queue Status ===")
        print(f"Total items ever queued: {total_queued}")
        print(f"Unprocessed items: {unprocessed}")
        print(f"Currently processing: {processing}")
        
        if unprocessed > 0:
            # Get oldest unprocessed
            oldest = await con.fetchrow("""
                SELECT token_mint, swap_time, created_at 
                FROM dexscreener_queue 
                WHERE processed = FALSE 
                ORDER BY created_at 
                LIMIT 1
            """)
            if oldest:
                age = datetime.utcnow() - oldest['created_at']
                print(f"\nOldest unprocessed item:")
                print(f"  Token: {oldest['token_mint'][:8]}...")
                print(f"  Swap time: {oldest['swap_time']}")
                print(f"  Queued: {oldest['created_at']} ({age} ago)")
        
        # Check if fetcher is running
        recent_processed = await con.fetchval("""
            SELECT COUNT(*) FROM dexscreener_queue 
            WHERE processed = TRUE 
            AND created_at > NOW() - INTERVAL '5 minutes'
        """)
        
        if recent_processed > 0:
            print(f"\n✅ Fetcher is active: {recent_processed} items processed in last 5 minutes")
        else:
            print("\n⚠️  Fetcher appears to be STOPPED - no items processed recently!")
            print("   Run: cd enrichers && python dexscreener_realtime_fetcher.py")
        
        # Analyze why trades might be missing metrics
        print("\n=== Analyzing Missing Metrics ===")
        
        # Check for trades that were never queued
        never_queued = await con.fetchval("""
            SELECT COUNT(DISTINCT mt.id)
            FROM matched_trades mt
            LEFT JOIN dexscreener_queue dq ON 
                dq.token_mint = mt.token_mint 
                AND ABS(EXTRACT(EPOCH FROM (dq.swap_time - mt.buy_time))) <= 1
            WHERE dq.id IS NULL
        """)
        
        print(f"Trades never queued for DexScreener: {never_queued}")
        
        # Check collection timing
        collector_start = await con.fetchrow("""
            SELECT MIN(created_at) as started, MAX(created_at) as latest
            FROM dexscreener_queue
        """)
        
        if collector_start and collector_start['started']:
            print(f"\nDexScreener collection:")
            print(f"  Started: {collector_start['started']}")
            print(f"  Latest: {collector_start['latest']}")
            
            # Check if old trades predate collection
            old_trades = await con.fetchval("""
                SELECT COUNT(*) FROM matched_trades
                WHERE buy_time < $1
            """, collector_start['started'])
            
            if old_trades > 0:
                print(f"\n📊 {old_trades} trades predate DexScreener collection")
                print("   These trades will never have exact-time metrics")

asyncio.run(check_queue()) 