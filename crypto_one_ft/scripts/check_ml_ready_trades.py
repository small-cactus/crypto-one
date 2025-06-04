#!/usr/bin/env python3
"""Check ML-ready trades and diagnose issues"""
import asyncio
import sys
import os
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from utils.db import get_pool

async def main():
    pool = await get_pool()
    async with pool.acquire() as conn:
        print("🔍 Diagnosing ML-Ready Trades Issue...\n")
        
        # 1. Check matched trades
        matched_count = await conn.fetchval("SELECT COUNT(*) FROM matched_trades")
        print(f"1️⃣ Matched Trades: {matched_count}")
        
        if matched_count == 0:
            print("   ❌ No matched trades found! Need to run trade matcher.")
            # Check if we have both buys and sells
            buy_count = await conn.fetchval("SELECT COUNT(*) FROM raw_swaps WHERE side = 'buy'")
            sell_count = await conn.fetchval("SELECT COUNT(*) FROM raw_swaps WHERE side = 'sell'")
            print(f"   - Raw buys: {buy_count}")
            print(f"   - Raw sells: {sell_count}")
        else:
            # Sample matched trades
            sample_trades = await conn.fetch("""
                SELECT token_mint, buy_time, sell_time, roi_pct 
                FROM matched_trades 
                ORDER BY buy_time DESC 
                LIMIT 5
            """)
            print("   ✅ Sample trades:")
            for t in sample_trades:
                print(f"      {t['token_mint'][:16]}... | Buy: {t['buy_time']} | ROI: {t['roi_pct']:.2f}%")
        
        print("\n2️⃣ Checking Metrics Coverage:")
        
        # Check fast metrics
        fast_count = await conn.fetchval("SELECT COUNT(DISTINCT token_mint) FROM token_metrics_fast")
        fast_records = await conn.fetchval("SELECT COUNT(*) FROM token_metrics_fast")
        print(f"   - Fast metrics: {fast_count} tokens, {fast_records} records")
        
        # Check slow metrics
        slow_count = await conn.fetchval("SELECT COUNT(DISTINCT token_mint) FROM token_metrics_slow")
        slow_records = await conn.fetchval("SELECT COUNT(*) FROM token_metrics_slow")
        print(f"   - Slow metrics: {slow_count} tokens, {slow_records} records")
        
        # Check point-in-time prices from DexScreener
        pit_count = await conn.fetchval("SELECT COUNT(*) FROM point_in_time_prices")
        print(f"   - Point-in-time prices: {pit_count} records")
        
        if matched_count > 0:
            print("\n3️⃣ Checking Metric-Trade Alignment:")
            
            # Get a sample trade and check for metrics
            sample_trade = await conn.fetchrow("""
                SELECT token_mint, buy_time 
                FROM matched_trades 
                ORDER BY buy_time DESC 
                LIMIT 1
            """)
            
            if sample_trade:
                token = sample_trade['token_mint']
                buy_time = sample_trade['buy_time']
                
                print(f"\n   Sample trade: {token[:16]}... at {buy_time}")
                
                # Check exact match
                exact_fast = await conn.fetchval("""
                    SELECT COUNT(*) FROM token_metrics_fast 
                    WHERE token_mint = $1 AND ts = $2
                """, token, buy_time)
                
                exact_slow = await conn.fetchval("""
                    SELECT COUNT(*) FROM token_metrics_slow 
                    WHERE token_mint = $1 AND ts = $2
                """, token, buy_time)
                
                print(f"   - Exact timestamp match: Fast={exact_fast}, Slow={exact_slow}")
                
                # Check within 1 minute window
                window_fast = await conn.fetchval("""
                    SELECT COUNT(*) FROM token_metrics_fast 
                    WHERE token_mint = $1 
                    AND ts >= $2::timestamp - INTERVAL '1 minute' 
                    AND ts <= $2::timestamp + INTERVAL '1 minute'
                """, token, buy_time)
                
                window_slow = await conn.fetchval("""
                    SELECT COUNT(*) FROM token_metrics_slow 
                    WHERE token_mint = $1 
                    AND ts >= $2::timestamp - INTERVAL '1 minute' 
                    AND ts <= $2::timestamp + INTERVAL '1 minute'
                """, token, buy_time)
                
                print(f"   - Within 1-min window: Fast={window_fast}, Slow={window_slow}")
                
                # Show actual timestamps
                print("\n   Actual metric timestamps for this token:")
                fast_times = await conn.fetch("""
                    SELECT ts FROM token_metrics_fast 
                    WHERE token_mint = $1 
                    ORDER BY ts DESC 
                    LIMIT 5
                """, token)
                
                if fast_times:
                    print("   Fast metric times:")
                    for ft in fast_times:
                        diff = (buy_time - ft['ts']).total_seconds()
                        print(f"      {ft['ts']} (diff: {diff:.1f}s)")
        
        print("\n4️⃣ ML-Ready Trade Count (Current Logic):")
        
        # Check with current logic
        ml_ready_current = await conn.fetchval("""
            SELECT COUNT(DISTINCT mt.id) 
            FROM matched_trades mt
            WHERE EXISTS (
                SELECT 1 FROM token_metrics_fast f 
                WHERE f.token_mint = mt.token_mint AND f.ts <= mt.buy_time
            ) AND EXISTS (
                SELECT 1 FROM token_metrics_slow s
                WHERE s.token_mint = mt.token_mint AND s.ts <= mt.buy_time
            )
        """)
        
        print(f"   - With current logic (ts <= buy_time): {ml_ready_current}")
        
        # Check with exact match
        ml_ready_exact = await conn.fetchval("""
            SELECT COUNT(DISTINCT mt.id) 
            FROM matched_trades mt
            WHERE EXISTS (
                SELECT 1 FROM token_metrics_fast f 
                WHERE f.token_mint = mt.token_mint AND f.ts = mt.buy_time
            ) AND EXISTS (
                SELECT 1 FROM token_metrics_slow s
                WHERE s.token_mint = mt.token_mint AND s.ts = mt.buy_time
            )
        """)
        
        print(f"   - With exact match (ts = buy_time): {ml_ready_exact}")
        
        # Check with 1-minute window
        ml_ready_window = await conn.fetchval("""
            SELECT COUNT(DISTINCT mt.id) 
            FROM matched_trades mt
            WHERE EXISTS (
                SELECT 1 FROM token_metrics_fast f 
                WHERE f.token_mint = mt.token_mint 
                AND f.ts >= mt.buy_time - INTERVAL '1 minute' 
                AND f.ts <= mt.buy_time + INTERVAL '1 minute'
            ) AND EXISTS (
                SELECT 1 FROM token_metrics_slow s
                WHERE s.token_mint = mt.token_mint 
                AND s.ts >= mt.buy_time - INTERVAL '1 minute' 
                AND s.ts <= mt.buy_time + INTERVAL '1 minute'
            )
        """)
        
        print(f"   - With 1-min window: {ml_ready_window}")
        
        print("\n5️⃣ Recommendations:")
        if matched_count == 0:
            print("   ⚠️  Run the trade matcher to create matched trades")
        elif ml_ready_current == 0 and ml_ready_window > 0:
            print("   ⚠️  Timestamps are slightly misaligned - consider using a time window")
        elif fast_count == 0 or slow_count == 0:
            print("   ⚠️  Metrics are not being stored - check DexScreener integration")
        else:
            print("   ✅ System appears to be working, just needs more time to accumulate data")

if __name__ == "__main__":
    asyncio.run(main()) 