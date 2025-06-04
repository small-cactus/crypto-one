#!/usr/bin/env python3
"""Monitor activity and ML-ready trades in the database"""
import asyncio
import asyncpg
import os
import sys
from datetime import datetime, timedelta

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from utils.db import get_pool


async def check_ml_ready_trades():
    """Check for ML-ready trades with all required metrics"""
    pool = await get_pool()
    
    async with pool.acquire() as conn:
        # Total swaps
        total_swaps = await conn.fetchval("SELECT COUNT(*) FROM raw_swaps")
        
        # Recent swaps (last hour)
        recent_swaps = await conn.fetchval("""
            SELECT COUNT(*) FROM raw_swaps 
            WHERE block_time > NOW() - INTERVAL '1 hour'
        """)
        
        # Matched trades
        total_matched = await conn.fetchval("SELECT COUNT(*) FROM matched_trades")
        
        # Tokens with metrics
        tokens_with_fast = await conn.fetchval("""
            SELECT COUNT(DISTINCT token_mint) FROM token_metrics_fast 
            WHERE ts > NOW() - INTERVAL '24 hours'
        """)
        
        tokens_with_slow = await conn.fetchval("""
            SELECT COUNT(DISTINCT token_mint) FROM token_metrics_slow 
            WHERE ts > NOW() - INTERVAL '24 hours'
        """)
        
        # ML-ready trades (matched trades with both metrics)
        ml_ready = await conn.fetchval("""
            SELECT COUNT(*) 
            FROM matched_trades mt
            WHERE EXISTS (
                SELECT 1 FROM token_metrics_fast tmf 
                WHERE tmf.token_mint = mt.token_mint 
                AND tmf.ts <= mt.buy_time
            )
            AND EXISTS (
                SELECT 1 FROM token_metrics_slow tms 
                WHERE tms.token_mint = mt.token_mint 
                AND tms.ts <= mt.buy_time
            )
        """)
        
        # Recent ML-ready (last hour)
        recent_ml_ready = await conn.fetchval("""
            SELECT COUNT(*) 
            FROM matched_trades mt
            WHERE mt.buy_time > NOW() - INTERVAL '1 hour'
            AND EXISTS (
                SELECT 1 FROM token_metrics_fast tmf 
                WHERE tmf.token_mint = mt.token_mint 
                AND tmf.ts <= mt.buy_time
            )
            AND EXISTS (
                SELECT 1 FROM token_metrics_slow tms 
                WHERE tms.token_mint = mt.token_mint 
                AND tms.ts <= mt.buy_time
            )
        """)
        
        # Point-in-time prices
        pit_prices = await conn.fetchval("""
            SELECT COUNT(*) FROM point_in_time_prices 
            WHERE swap_time > NOW() - INTERVAL '1 hour'
        """)
        
        print("\n" + "="*60)
        print(f"DATABASE ACTIVITY MONITOR - {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
        print("="*60)
        
        print("\n📊 SWAP ACTIVITY:")
        print(f"  Total swaps: {total_swaps:,}")
        print(f"  Recent swaps (1h): {recent_swaps:,}")
        
        print("\n🔄 MATCHED TRADES:")
        print(f"  Total matched: {total_matched:,}")
        
        print("\n📈 TOKEN METRICS:")
        print(f"  Tokens with fast metrics: {tokens_with_fast:,}")
        print(f"  Tokens with slow metrics: {tokens_with_slow:,}")
        
        print("\n🤖 ML-READY TRADES:")
        print(f"  Total ML-ready: {ml_ready:,}")
        print(f"  Recent ML-ready (1h): {recent_ml_ready:,}")
        print(f"  Coverage: {ml_ready/total_matched*100:.1f}%" if total_matched > 0 else "0%")
        
        print("\n💰 POINT-IN-TIME PRICES:")
        print(f"  Recent prices (1h): {pit_prices:,}")
        
        # Sample recent ML-ready trades
        if ml_ready > 0:
            print("\n📋 SAMPLE ML-READY TRADES:")
            recent_trades = await conn.fetch("""
                SELECT 
                    mt.token_mint,
                    mt.buy_time,
                    mt.sell_time,
                    mt.roi_pct,
                    mt.roi_class
                FROM matched_trades mt
                WHERE EXISTS (
                    SELECT 1 FROM token_metrics_fast tmf 
                    WHERE tmf.token_mint = mt.token_mint 
                    AND tmf.ts <= mt.buy_time
                )
                AND EXISTS (
                    SELECT 1 FROM token_metrics_slow tms 
                    WHERE tms.token_mint = mt.token_mint 
                    AND tms.ts <= mt.buy_time
                )
                ORDER BY mt.buy_time DESC
                LIMIT 5
            """)
            
            for trade in recent_trades:
                roi_emoji = "🟢" if trade['roi_pct'] > 0 else "🔴"
                print(f"  {roi_emoji} {trade['token_mint'][:8]}... ROI: {trade['roi_pct']:.2f}% "
                      f"(Class {trade['roi_class']}) Duration: {trade['sell_time'] - trade['buy_time']}")


async def main():
    """Run the monitor"""
    await check_ml_ready_trades()


if __name__ == "__main__":
    asyncio.run(main()) 