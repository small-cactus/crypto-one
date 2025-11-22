#!/usr/bin/env python3
"""Monitor ML-ready trade progress in real-time"""
import asyncio
import sys
import os
from datetime import datetime, timezone
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from utils.db import get_pool

async def main():
    pool = await get_pool()
    
    print("📊 Monitoring ML-Ready Trade Progress")
    print("=" * 60)
    
    while True:
        async with pool.acquire() as conn:
            # Get basic counts
            total_swaps = await conn.fetchval("SELECT COUNT(*) FROM raw_swaps")
            total_trades = await conn.fetchval("SELECT COUNT(*) FROM matched_trades")
            
            # Get metrics coverage
            fast_metrics = await conn.fetchval("SELECT COUNT(DISTINCT token_mint) FROM token_metrics_fast")
            slow_metrics = await conn.fetchval("SELECT COUNT(DISTINCT token_mint) FROM token_metrics_slow")
            pit_prices = await conn.fetchval("SELECT COUNT(*) FROM point_in_time_prices")
            
            # Get ML-ready trades with proper time window
            ml_ready = await conn.fetchval("""
                SELECT COUNT(DISTINCT mt.id) 
                FROM matched_trades mt
                WHERE EXISTS (
                    SELECT 1 FROM token_metrics_fast f 
                    WHERE f.token_mint = mt.token_mint 
                    AND ABS(EXTRACT(EPOCH FROM (f.ts - mt.buy_time))) < 60
                ) AND EXISTS (
                    SELECT 1 FROM token_metrics_slow s
                    WHERE s.token_mint = mt.token_mint 
                    AND ABS(EXTRACT(EPOCH FROM (s.ts - mt.buy_time))) < 60
                )
            """)
            
            # Get recent activity
            recent_swaps = await conn.fetchval("""
                SELECT COUNT(*) FROM raw_swaps 
                WHERE block_time > NOW() - INTERVAL '5 minutes'
            """)
            
            recent_trades = await conn.fetchval("""
                SELECT COUNT(*) FROM matched_trades 
                WHERE buy_time > NOW() - INTERVAL '5 minutes'
            """)
            
            # Get DexScreener queue status
            queue_pending = await conn.fetchval("""
                SELECT COUNT(*) FROM dexscreener_queue 
                WHERE processed = FALSE
            """)
            
            # Clear screen and display status
            print("\033[2J\033[H")  # Clear screen and move cursor to top
            print(f"📊 ML-Ready Trade Monitor - {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
            print("=" * 60)
            
            print(f"\n📈 Overall Status:")
            print(f"   Total Swaps: {total_swaps:,}")
            print(f"   Matched Trades: {total_trades:,}")
            print(f"   ML-Ready Trades: {ml_ready:,} ({ml_ready/total_trades*100:.1f}% of trades)" if total_trades > 0 else "   ML-Ready Trades: 0")
            
            print(f"\n🔥 Recent Activity (5 min):")
            print(f"   Recent Swaps: {recent_swaps}")
            print(f"   Recent Trades: {recent_trades}")
            print(f"   DexScreener Queue: {queue_pending} pending")
            
            print(f"\n📊 Metrics Coverage:")
            print(f"   Fast Metrics: {fast_metrics} tokens")
            print(f"   Slow Metrics: {slow_metrics} tokens")
            print(f"   Point-in-Time Prices: {pit_prices:,} records")
            
            # Get a sample ML-ready trade
            if ml_ready > 0:
                sample = await conn.fetchrow("""
                    SELECT mt.token_mint, mt.buy_time, mt.sell_time, mt.roi_pct,
                           f.price, f.volume_m5, f.rsi14, s.liquidity
                    FROM matched_trades mt
                    JOIN token_metrics_fast f ON f.token_mint = mt.token_mint 
                        AND ABS(EXTRACT(EPOCH FROM (f.ts - mt.buy_time))) < 60
                    JOIN token_metrics_slow s ON s.token_mint = mt.token_mint 
                        AND ABS(EXTRACT(EPOCH FROM (s.ts - mt.buy_time))) < 60
                    ORDER BY mt.buy_time DESC
                    LIMIT 1
                """)
                
                if sample:
                    print(f"\n✅ Sample ML-Ready Trade:")
                    print(f"   Token: {sample['token_mint'][:16]}...")
                    print(f"   ROI: {sample['roi_pct']:.2f}%")
                    print(f"   Price: ${sample['price']:.8f}")
                    print(f"   Volume 5m: ${sample['volume_m5']:,.2f}")
                    print(f"   RSI: {sample['rsi14']:.1f}")
                    print(f"   Liquidity: ${sample['liquidity']:,.2f}")
            
            print(f"\n💡 Progress:")
            if ml_ready == 0:
                print("   ⏳ Waiting for trades with complete metrics...")
                print("   System needs traders to complete buy→sell cycles")
            elif ml_ready < 100:
                print(f"   📈 Building ML dataset... {ml_ready}/100,000 target")
            else:
                print(f"   ✅ ML-ready trades accumulating! {ml_ready:,} available")
            
            print("\nPress Ctrl+C to exit")
        
        # Wait 5 seconds before next update
        await asyncio.sleep(5)

if __name__ == "__main__":
    try:
        asyncio.run(main())
    except KeyboardInterrupt:
        print("\n\n✅ Monitoring stopped") 