#!/usr/bin/env python3
"""Check for recent swaps that have point-in-time metrics"""
import asyncio
import sys
import os
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from utils.db import get_pool
from datetime import datetime, timezone, timedelta

async def main():
    pool = await get_pool()
    async with pool.acquire() as conn:
        print("🔍 Checking Recent ML-Ready Data...\n")
        
        # Get the time when DexScreener started collecting
        first_pit = await conn.fetchrow("""
            SELECT MIN(swap_time) as first_time, COUNT(*) as total 
            FROM point_in_time_prices
        """)
        
        if first_pit['first_time']:
            print(f"✅ DexScreener started at: {first_pit['first_time']}")
            print(f"   Total point-in-time prices: {first_pit['total']}")
        else:
            print("❌ No point-in-time prices found!")
            return
        
        # Get recent swaps AFTER DexScreener started
        recent_swaps = await conn.fetchval("""
            SELECT COUNT(*) FROM raw_swaps 
            WHERE block_time >= $1
        """, first_pit['first_time'])
        
        print(f"\n📊 Swaps collected since DexScreener started: {recent_swaps}")
        
        # Check for potential ML-ready trades
        print("\n🎯 Checking for potential ML-ready trades:")
        
        # Get tokens that have both buy and sell after DexScreener started
        potential_trades = await conn.fetch("""
            WITH recent_activity AS (
                SELECT 
                    token_mint,
                    COUNT(CASE WHEN side = 'buy' THEN 1 END) as buys,
                    COUNT(CASE WHEN side = 'sell' THEN 1 END) as sells,
                    MIN(block_time) as first_time,
                    MAX(block_time) as last_time
                FROM raw_swaps
                WHERE block_time >= $1
                GROUP BY token_mint
                HAVING COUNT(CASE WHEN side = 'buy' THEN 1 END) > 0 
                   AND COUNT(CASE WHEN side = 'sell' THEN 1 END) > 0
            )
            SELECT * FROM recent_activity 
            ORDER BY buys + sells DESC
            LIMIT 10
        """, first_pit['first_time'])
        
        print(f"\nTokens with both buys and sells: {len(potential_trades)}")
        
        for token in potential_trades[:5]:
            print(f"\n   Token: {token['token_mint'][:16]}...")
            print(f"   - Buys: {token['buys']}, Sells: {token['sells']}")
            print(f"   - Period: {token['first_time']} to {token['last_time']}")
            
            # Check if this token has metrics
            has_fast = await conn.fetchval("""
                SELECT COUNT(*) FROM token_metrics_fast 
                WHERE token_mint = $1 AND ts >= $2
            """, token['token_mint'], first_pit['first_time'])
            
            has_slow = await conn.fetchval("""
                SELECT COUNT(*) FROM token_metrics_slow 
                WHERE token_mint = $1 AND ts >= $2
            """, token['token_mint'], first_pit['first_time'])
            
            has_pit = await conn.fetchval("""
                SELECT COUNT(*) FROM point_in_time_prices 
                WHERE token_mint = $1
            """, token['token_mint'])
            
            print(f"   - Metrics: Fast={has_fast}, Slow={has_slow}, PIT={has_pit}")
        
        # Check if trade matcher has processed recent data
        print("\n📈 Recent matched trades:")
        recent_matched = await conn.fetch("""
            SELECT token_mint, buy_time, sell_time, roi_pct
            FROM matched_trades
            WHERE buy_time >= $1
            ORDER BY buy_time DESC
            LIMIT 5
        """, first_pit['first_time'])
        
        if recent_matched:
            print(f"   Found {len(recent_matched)} recent matched trades:")
            for trade in recent_matched:
                print(f"   - {trade['token_mint'][:16]}... | ROI: {trade['roi_pct']:.2f}%")
                
                # Check if this has metrics
                has_metrics = await conn.fetchval("""
                    SELECT EXISTS(
                        SELECT 1 FROM token_metrics_fast f
                        WHERE f.token_mint = $1 
                        AND f.ts >= $2 - INTERVAL '1 minute'
                        AND f.ts <= $2 + INTERVAL '1 minute'
                    )
                """, trade['token_mint'], trade['buy_time'])
                
                print(f"     Has metrics: {'✅' if has_metrics else '❌'}")
        else:
            print("   ❌ No matched trades since DexScreener started")
            print("   ⏳ Trade matcher needs more time to find complete buy/sell pairs")
        
        # Summary
        print("\n📊 Summary:")
        if recent_swaps > 100 and len(potential_trades) > 0:
            print("   ✅ System is collecting data properly")
            print("   ⏳ Keep running to accumulate ML-ready trades")
            print("   💡 Trade matcher will create matches as sell orders complete")
        else:
            print("   ⚠️  Need more swap activity to generate ML-ready trades")

if __name__ == "__main__":
    asyncio.run(main()) 