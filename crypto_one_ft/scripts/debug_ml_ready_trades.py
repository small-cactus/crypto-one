#!/usr/bin/env python3
"""
Debug script to analyze ML-ready trades issue
"""
import asyncio
import asyncpg
import os
import sys
from datetime import datetime
from dotenv import load_dotenv

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from utils.db import get_pool

async def debug_ml_ready_trades():
    """Debug why ML-ready trades are showing as 0"""
    pool = await get_pool()
    
    print("=" * 80)
    print("ML-READY TRADES DEBUG ANALYSIS")
    print("=" * 80)
    
    async with pool.acquire() as conn:
        # 1. Check total matched trades
        total_trades = await conn.fetchval("SELECT COUNT(*) FROM matched_trades")
        print(f"\n1. Total matched trades: {total_trades}")
        
        # 2. Check tokens with fast metrics
        tokens_with_fast = await conn.fetchval("SELECT COUNT(DISTINCT token_mint) FROM token_metrics_fast")
        print(f"\n2. Tokens with fast metrics: {tokens_with_fast}")
        
        # 3. Check tokens with slow metrics
        tokens_with_slow = await conn.fetchval("SELECT COUNT(DISTINCT token_mint) FROM token_metrics_slow")
        print(f"3. Tokens with slow metrics: {tokens_with_slow}")
        
        # 4. Check recent metrics timestamps
        print("\n4. Recent metrics timestamps:")
        
        latest_fast = await conn.fetchrow("""
            SELECT token_mint, ts, price, volume_m5 
            FROM token_metrics_fast 
            ORDER BY ts DESC 
            LIMIT 1
        """)
        if latest_fast:
            print(f"   Latest fast metric: {latest_fast['token_mint'][:16]}... at {latest_fast['ts']}")
        else:
            print("   No fast metrics found!")
        
        latest_slow = await conn.fetchrow("""
            SELECT token_mint, ts, liquidity 
            FROM token_metrics_slow 
            ORDER BY ts DESC 
            LIMIT 1
        """)
        if latest_slow:
            print(f"   Latest slow metric: {latest_slow['token_mint'][:16]}... at {latest_slow['ts']}")
        else:
            print("   No slow metrics found!")
        
        # 5. Sample matched trades and check their metrics
        print("\n5. Sample matched trades analysis:")
        sample_trades = await conn.fetch("""
            SELECT token_mint, buy_time, sell_time, roi_pct
            FROM matched_trades
            ORDER BY buy_time DESC
            LIMIT 5
        """)
        
        for trade in sample_trades:
            print(f"\n   Trade: {trade['token_mint'][:16]}...")
            print(f"   Buy time: {trade['buy_time']}")
            
            # Check fast metrics
            fast_metrics = await conn.fetchrow("""
                SELECT ts, price, volume_m5
                FROM token_metrics_fast
                WHERE token_mint = $1 AND ts <= $2
                ORDER BY ts DESC
                LIMIT 1
            """, trade['token_mint'], trade['buy_time'])
            
            if fast_metrics:
                print(f"   ✓ Fast metrics found at {fast_metrics['ts']}")
            else:
                print(f"   ✗ No fast metrics before buy time")
            
            # Check slow metrics
            slow_metrics = await conn.fetchrow("""
                SELECT ts, liquidity
                FROM token_metrics_slow
                WHERE token_mint = $1 AND ts <= $2
                ORDER BY ts DESC
                LIMIT 1
            """, trade['token_mint'], trade['buy_time'])
            
            if slow_metrics:
                print(f"   ✓ Slow metrics found at {slow_metrics['ts']}")
            else:
                print(f"   ✗ No slow metrics before buy time")
        
        # 6. Count trades that have metrics
        print("\n6. Trades with metrics breakdown:")
        
        trades_with_fast = await conn.fetchval("""
            SELECT COUNT(DISTINCT mt.id)
            FROM matched_trades mt
            WHERE EXISTS (
                SELECT 1 FROM token_metrics_fast f
                WHERE f.token_mint = mt.token_mint
                AND f.ts <= mt.buy_time
            )
        """)
        print(f"   Trades with fast metrics: {trades_with_fast}")
        
        trades_with_slow = await conn.fetchval("""
            SELECT COUNT(DISTINCT mt.id)
            FROM matched_trades mt
            WHERE EXISTS (
                SELECT 1 FROM token_metrics_slow s
                WHERE s.token_mint = mt.token_mint
                AND s.ts <= mt.buy_time
            )
        """)
        print(f"   Trades with slow metrics: {trades_with_slow}")
        
        trades_with_both = await conn.fetchval("""
            SELECT COUNT(DISTINCT mt.id)
            FROM matched_trades mt
            WHERE EXISTS (
                SELECT 1 FROM token_metrics_fast f
                WHERE f.token_mint = mt.token_mint
                AND f.ts <= mt.buy_time
            )
            AND EXISTS (
                SELECT 1 FROM token_metrics_slow s
                WHERE s.token_mint = mt.token_mint
                AND s.ts <= mt.buy_time
            )
        """)
        print(f"   Trades with BOTH metrics (ML-ready): {trades_with_both}")
        
        # 7. Check timing issues
        print("\n7. Timing analysis:")
        
        # Find trades where metrics were added after the buy
        late_metrics = await conn.fetch("""
            SELECT 
                mt.token_mint,
                mt.buy_time,
                MIN(f.ts) as first_fast_metric,
                MIN(s.ts) as first_slow_metric
            FROM matched_trades mt
            LEFT JOIN token_metrics_fast f ON f.token_mint = mt.token_mint
            LEFT JOIN token_metrics_slow s ON s.token_mint = mt.token_mint
            GROUP BY mt.token_mint, mt.buy_time
            HAVING MIN(f.ts) > mt.buy_time OR MIN(s.ts) > mt.buy_time
            LIMIT 5
        """)
        
        if late_metrics:
            print("   Found trades where metrics came AFTER the buy:")
            for trade in late_metrics:
                print(f"   - Token {trade['token_mint'][:16]}...")
                print(f"     Buy: {trade['buy_time']}")
                print(f"     First fast metric: {trade['first_fast_metric']}")
                print(f"     First slow metric: {trade['first_slow_metric']}")
        
        # 8. Check service status
        print("\n8. Service health check:")
        
        # Check if fast metrics are being updated
        recent_fast_count = await conn.fetchval("""
            SELECT COUNT(*) 
            FROM token_metrics_fast 
            WHERE ts > NOW() - INTERVAL '5 minutes'
        """)
        print(f"   Fast metrics in last 5 min: {recent_fast_count}")
        
        # Check if slow metrics are being updated
        recent_slow_count = await conn.fetchval("""
            SELECT COUNT(*) 
            FROM token_metrics_slow 
            WHERE ts > NOW() - INTERVAL '5 minutes'
        """)
        print(f"   Slow metrics in last 5 min: {recent_slow_count}")
        
        # Check swap collection
        recent_swaps = await conn.fetchval("""
            SELECT COUNT(*) 
            FROM raw_swaps 
            WHERE block_time > NOW() - INTERVAL '5 minutes'
        """)
        print(f"   Swaps in last 5 min: {recent_swaps}")
    
    print("\n" + "=" * 80)
    print("RECOMMENDATIONS:")
    print("=" * 80)
    
    if tokens_with_fast == 0:
        print("❌ Fast metrics updater is not running or not working!")
        print("   - Check if the fast-enricher container is running")
        print("   - Check logs: docker logs <container_name>")
    
    if tokens_with_slow == 0:
        print("❌ Slow metrics updater is not running or not working!")
        print("   - Check if the enricher container is running")
        print("   - Check CoinGecko API key is set")
        print("   - Check logs: docker logs <container_name>")
    
    if trades_with_both == 0 and total_trades > 0:
        print("❌ Timing issue: Metrics are being added AFTER trades occur")
        print("   - This is expected for new tokens")
        print("   - Wait for more data to accumulate")
        print("   - Ensure enrichers are running continuously")

if __name__ == "__main__":
    load_dotenv()
    asyncio.run(debug_ml_ready_trades()) 