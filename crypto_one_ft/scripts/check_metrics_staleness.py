#!/usr/bin/env python3
"""
Check how stale metrics are for trades - critical issue!
Each trade needs metrics at its EXACT buy time, not shared old metrics.
"""
import asyncio
import sys
import os
from datetime import timedelta

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from utils.db import get_pool


async def check_metrics_staleness():
    pool = await get_pool()
    
    print("🚨 CHECKING METRICS STALENESS - CRITICAL FOR ML ACCURACY 🚨")
    print("=" * 70)
    
    async with pool.acquire() as con:
        # Get a sample of trades with their metrics timestamps
        query = """
        SELECT 
            mt.id,
            mt.token_mint,
            mt.buy_time,
            fast.ts as metrics_timestamp,
            mt.buy_time - fast.ts as staleness
        FROM matched_trades mt
        LEFT JOIN LATERAL (
            SELECT ts FROM token_metrics_fast f
            WHERE f.token_mint = mt.token_mint 
              AND f.ts <= mt.buy_time
            ORDER BY f.ts DESC 
            LIMIT 1
        ) fast ON TRUE
        WHERE fast.ts IS NOT NULL
        ORDER BY mt.buy_time - fast.ts DESC
        LIMIT 100
        """
        
        worst_cases = await con.fetch(query)
        
        print("\n🔴 WORST CASES - Trades using OLD metrics:")
        print("-" * 70)
        
        for i, row in enumerate(worst_cases[:10]):
            staleness = row['staleness']
            # Convert to readable format
            if staleness:
                total_seconds = staleness.total_seconds()
                hours = int(total_seconds // 3600)
                minutes = int((total_seconds % 3600) // 60)
                seconds = int(total_seconds % 60)
                
                print(f"\nTrade {row['id']}:")
                print(f"  Token: {row['token_mint'][:8]}...")
                print(f"  Buy time: {row['buy_time']}")
                print(f"  Metrics from: {row['metrics_timestamp']}")
                print(f"  📊 STALENESS: {hours}h {minutes}m {seconds}s OLD!")
        
        # Get overall statistics
        print("\n" + "=" * 70)
        print("📊 STALENESS STATISTICS:")
        
        # Average staleness
        avg_staleness = await con.fetchval("""
            SELECT AVG(mt.buy_time - fast.ts)
            FROM matched_trades mt
            LEFT JOIN LATERAL (
                SELECT ts FROM token_metrics_fast f
                WHERE f.token_mint = mt.token_mint 
                  AND f.ts <= mt.buy_time
                ORDER BY f.ts DESC 
                LIMIT 1
            ) fast ON TRUE
            WHERE fast.ts IS NOT NULL
        """)
        
        if avg_staleness:
            total_seconds = avg_staleness.total_seconds()
            hours = int(total_seconds // 3600)
            minutes = int((total_seconds % 3600) // 60)
            print(f"\nAverage staleness: {hours}h {minutes}m")
        
        # Count trades by staleness buckets
        print("\n📈 STALENESS DISTRIBUTION:")
        
        buckets = await con.fetch("""
            WITH staleness_data AS (
                SELECT 
                    mt.id,
                    mt.buy_time - fast.ts as staleness
                FROM matched_trades mt
                LEFT JOIN LATERAL (
                    SELECT ts FROM token_metrics_fast f
                    WHERE f.token_mint = mt.token_mint 
                      AND f.ts <= mt.buy_time
                    ORDER BY f.ts DESC 
                    LIMIT 1
                ) fast ON TRUE
                WHERE fast.ts IS NOT NULL
            ),
            bucketed AS (
                SELECT 
                    CASE 
                        WHEN staleness < interval '1 minute' THEN '< 1 minute'
                        WHEN staleness < interval '5 minutes' THEN '1-5 minutes'
                        WHEN staleness < interval '30 minutes' THEN '5-30 minutes'
                        WHEN staleness < interval '1 hour' THEN '30-60 minutes'
                        WHEN staleness < interval '6 hours' THEN '1-6 hours'
                        ELSE '> 6 hours'
                    END as staleness_bucket,
                    COUNT(*) as count
                FROM staleness_data
                GROUP BY 1
            )
            SELECT 
                staleness_bucket,
                count
            FROM bucketed
            ORDER BY 
                CASE staleness_bucket
                    WHEN '< 1 minute' THEN 1
                    WHEN '1-5 minutes' THEN 2
                    WHEN '5-30 minutes' THEN 3
                    WHEN '30-60 minutes' THEN 4
                    WHEN '1-6 hours' THEN 5
                    ELSE 6
                END
        """)
        
        total_trades = sum(row['count'] for row in buckets)
        
        for row in buckets:
            pct = row['count'] / total_trades * 100
            bar = '█' * int(pct / 2)
            print(f"{row['staleness_bucket']:>15}: {row['count']:>5} ({pct:>5.1f}%) {bar}")
        
        # Check specific example
        print("\n" + "=" * 70)
        print("💥 EXAMPLE: Why this DESTROYS ML accuracy:")
        
        example = await con.fetch("""
            SELECT 
                mt.id,
                mt.token_mint,
                mt.buy_time,
                mt.roi_pct,
                fast.ts as metrics_time,
                fast.price as metrics_price
            FROM matched_trades mt
            LEFT JOIN LATERAL (
                SELECT ts, price FROM token_metrics_fast f
                WHERE f.token_mint = mt.token_mint 
                  AND f.ts <= mt.buy_time
                ORDER BY f.ts DESC 
                LIMIT 1
            ) fast ON TRUE
            WHERE mt.token_mint = (
                SELECT token_mint FROM matched_trades 
                GROUP BY token_mint 
                HAVING COUNT(*) > 100 
                LIMIT 1
            )
            ORDER BY mt.buy_time
            LIMIT 5
        """)
        
        if example:
            token = example[0]['token_mint'][:8]
            print(f"\nToken {token}... - Multiple trades using SAME metrics:")
            for row in example:
                staleness = row['buy_time'] - row['metrics_time']
                print(f"\n  Trade {row['id']}:")
                print(f"    Buy at: {row['buy_time']}")
                print(f"    Metrics from: {row['metrics_time']} ({staleness} ago)")
                print(f"    Price in metrics: ${row['metrics_price']:.6f}")
                print(f"    Actual ROI: {row['roi_pct']:.2f}%")
            
            print("\n⚠️  All these trades use the SAME price/metrics despite buying at different times!")
            print("   The price could have changed significantly between trades!")


if __name__ == "__main__":
    asyncio.run(check_metrics_staleness()) 