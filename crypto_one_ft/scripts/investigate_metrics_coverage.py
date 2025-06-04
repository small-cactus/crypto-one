#!/usr/bin/env python3
"""
Investigate metrics coverage for matched trades.
"""
import asyncio
import sys
import os
from datetime import datetime

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from utils.db import get_pool


async def investigate_metrics():
    pool = await get_pool()
    
    async with pool.acquire() as con:
        # Total trades
        total_trades = await con.fetchval("SELECT COUNT(*) FROM matched_trades")
        print(f"Total matched trades: {total_trades}")
        
        # Trades with fast metrics
        with_fast = await con.fetchval("""
            SELECT COUNT(DISTINCT mt.id)
            FROM matched_trades mt
            WHERE EXISTS (
                SELECT 1 FROM token_metrics_fast f
                WHERE f.token_mint = mt.token_mint 
                  AND f.ts <= mt.buy_time
            )
        """)
        print(f"Trades with fast metrics: {with_fast} ({with_fast/total_trades*100:.1f}%)")
        
        # Trades with slow metrics
        with_slow = await con.fetchval("""
            SELECT COUNT(DISTINCT mt.id)
            FROM matched_trades mt
            WHERE EXISTS (
                SELECT 1 FROM token_metrics_slow s
                WHERE s.token_mint = mt.token_mint 
                  AND s.ts <= mt.buy_time
            )
        """)
        print(f"Trades with slow metrics: {with_slow} ({with_slow/total_trades*100:.1f}%)")
        
        # Trades with both
        with_both = await con.fetchval("""
            SELECT COUNT(DISTINCT mt.id)
            FROM matched_trades mt
            WHERE EXISTS (
                SELECT 1 FROM token_metrics_fast f
                WHERE f.token_mint = mt.token_mint 
                  AND f.ts <= mt.buy_time
            ) AND EXISTS (
                SELECT 1 FROM token_metrics_slow s
                WHERE s.token_mint = mt.token_mint 
                  AND s.ts <= mt.buy_time
            )
        """)
        print(f"Trades with both metrics: {with_both} ({with_both/total_trades*100:.1f}%)")
        
        # Check time ranges
        print("\n=== Time Range Analysis ===")
        
        # Matched trades time range
        trade_range = await con.fetchrow("""
            SELECT MIN(buy_time) as min_time, MAX(buy_time) as max_time
            FROM matched_trades
        """)
        print(f"Matched trades: {trade_range['min_time']} to {trade_range['max_time']}")
        
        # Fast metrics time range
        fast_range = await con.fetchrow("""
            SELECT MIN(ts) as min_time, MAX(ts) as max_time
            FROM token_metrics_fast
        """)
        if fast_range['min_time']:
            print(f"Fast metrics: {fast_range['min_time']} to {fast_range['max_time']}")
        else:
            print("Fast metrics: No data")
        
        # Slow metrics time range
        slow_range = await con.fetchrow("""
            SELECT MIN(ts) as min_time, MAX(ts) as max_time
            FROM token_metrics_slow
        """)
        if slow_range['min_time']:
            print(f"Slow metrics: {slow_range['min_time']} to {slow_range['max_time']}")
        else:
            print("Slow metrics: No data")
        
        # Sample trades without metrics
        print("\n=== Sample Trades Without Metrics ===")
        no_metrics = await con.fetch("""
            SELECT mt.id, mt.token_mint, mt.buy_time
            FROM matched_trades mt
            WHERE NOT EXISTS (
                SELECT 1 FROM token_metrics_fast f
                WHERE f.token_mint = mt.token_mint 
                  AND f.ts <= mt.buy_time
            )
            ORDER BY mt.buy_time DESC
            LIMIT 5
        """)
        
        for row in no_metrics:
            print(f"ID: {row['id']}, Token: {row['token_mint'][:8]}..., Buy time: {row['buy_time']}")
            
        # Check unique tokens
        print("\n=== Token Coverage ===")
        trade_tokens = await con.fetchval("SELECT COUNT(DISTINCT token_mint) FROM matched_trades")
        fast_tokens = await con.fetchval("SELECT COUNT(DISTINCT token_mint) FROM token_metrics_fast")
        slow_tokens = await con.fetchval("SELECT COUNT(DISTINCT token_mint) FROM token_metrics_slow")
        
        print(f"Unique tokens in trades: {trade_tokens}")
        print(f"Unique tokens in fast metrics: {fast_tokens}")
        print(f"Unique tokens in slow metrics: {slow_tokens}")
        
        # ID ranges
        print("\n=== ID Ranges ===")
        id_ranges = await con.fetch("""
            SELECT 
                MIN(id) as min_id, 
                MAX(id) as max_id,
                COUNT(*) as count
            FROM matched_trades
            GROUP BY id / 5000
            ORDER BY min_id
        """)
        
        for row in id_ranges:
            print(f"IDs {row['min_id']}-{row['max_id']}: {row['count']} trades")


if __name__ == "__main__":
    asyncio.run(investigate_metrics()) 