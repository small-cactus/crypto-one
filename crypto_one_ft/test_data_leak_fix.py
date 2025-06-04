# crypto_one_ft/test_data_leak_fix.py
import asyncio
import sys
import os
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from utils.db import get_pool
from datetime import datetime, timedelta

async def test_data_leak():
    """Test that no future data leaks into training features"""
    pool = await get_pool()
    
    print("🔍 Testing for data leakage in token metrics...")
    print("=" * 60)
    
    async with pool.acquire() as con:
        # Check fast metrics
        print("\n1. Checking token_metrics_fast for future data leakage...")
        fast_leak = await con.fetchval("""
            SELECT COUNT(*) as leakage_count
            FROM matched_trades mt
            JOIN token_metrics_fast f ON f.token_mint = mt.token_mint
            WHERE f.ts > mt.buy_time
        """)
        
        if fast_leak == 0:
            print("✅ PASS: No future data leakage in fast metrics")
        else:
            print(f"❌ FAIL: Found {fast_leak} cases of future data in fast metrics")
            
            # Show examples
            examples = await con.fetch("""
                SELECT 
                    mt.token_mint,
                    mt.buy_time,
                    f.ts as metric_time,
                    f.ts - mt.buy_time as time_diff
                FROM matched_trades mt
                JOIN token_metrics_fast f ON f.token_mint = mt.token_mint
                WHERE f.ts > mt.buy_time
                ORDER BY f.ts - mt.buy_time DESC
                LIMIT 5
            """)
            
            print("\nExamples of leakage:")
            for ex in examples:
                print(f"  Token: {ex['token_mint'][:16]}...")
                print(f"    Buy time:    {ex['buy_time']}")
                print(f"    Metric time: {ex['metric_time']}")
                print(f"    Leaked by:   {ex['time_diff']}")
        
        # Check slow metrics
        print("\n2. Checking token_metrics_slow for future data leakage...")
        slow_leak = await con.fetchval("""
            SELECT COUNT(*) as leakage_count
            FROM matched_trades mt
            JOIN token_metrics_slow s ON s.token_mint = mt.token_mint
            WHERE s.ts > mt.buy_time
        """)
        
        if slow_leak == 0:
            print("✅ PASS: No future data leakage in slow metrics")
        else:
            print(f"❌ FAIL: Found {slow_leak} cases of future data in slow metrics")
        
        # Check data coverage
        print("\n3. Checking data coverage...")
        coverage = await con.fetchrow("""
            SELECT 
                COUNT(DISTINCT mt.id) as total_trades,
                COUNT(DISTINCT CASE WHEN f.price IS NOT NULL THEN mt.id END) as with_fast_metrics,
                COUNT(DISTINCT CASE WHEN s.liquidity IS NOT NULL THEN mt.id END) as with_slow_metrics
            FROM matched_trades mt
            LEFT JOIN LATERAL (
                SELECT * FROM token_metrics_fast f
                WHERE f.token_mint = mt.token_mint 
                  AND f.ts <= mt.buy_time
                ORDER BY f.ts DESC 
                LIMIT 1
            ) f ON TRUE
            LEFT JOIN LATERAL (
                SELECT * FROM token_metrics_slow s
                WHERE s.token_mint = mt.token_mint 
                  AND s.ts <= mt.buy_time
                ORDER BY s.ts DESC 
                LIMIT 1
            ) s ON TRUE
        """)
        
        total = coverage['total_trades']
        fast_pct = (coverage['with_fast_metrics'] / total * 100) if total > 0 else 0
        slow_pct = (coverage['with_slow_metrics'] / total * 100) if total > 0 else 0
        
        print(f"  Total matched trades: {total}")
        print(f"  With fast metrics:    {coverage['with_fast_metrics']} ({fast_pct:.1f}%)")
        print(f"  With slow metrics:    {coverage['with_slow_metrics']} ({slow_pct:.1f}%)")
        
        # Check metric freshness
        print("\n4. Checking metric freshness...")
        freshness = await con.fetch("""
            SELECT 
                'fast' as metric_type,
                AVG(EXTRACT(EPOCH FROM (mt.buy_time - f.ts))/60) as avg_lag_minutes,
                MAX(EXTRACT(EPOCH FROM (mt.buy_time - f.ts))/60) as max_lag_minutes,
                PERCENTILE_CONT(0.5) WITHIN GROUP (ORDER BY EXTRACT(EPOCH FROM (mt.buy_time - f.ts))) / 60 as median_lag_minutes
            FROM matched_trades mt
            JOIN LATERAL (
                SELECT * FROM token_metrics_fast f
                WHERE f.token_mint = mt.token_mint 
                  AND f.ts <= mt.buy_time
                ORDER BY f.ts DESC 
                LIMIT 1
            ) f ON TRUE
            WHERE f.price IS NOT NULL
            
            UNION ALL
            
            SELECT 
                'slow' as metric_type,
                AVG(EXTRACT(EPOCH FROM (mt.buy_time - s.ts))/60) as avg_lag_minutes,
                MAX(EXTRACT(EPOCH FROM (mt.buy_time - s.ts))/60) as max_lag_minutes,
                PERCENTILE_CONT(0.5) WITHIN GROUP (ORDER BY EXTRACT(EPOCH FROM (mt.buy_time - s.ts))) / 60 as median_lag_minutes
            FROM matched_trades mt
            JOIN LATERAL (
                SELECT * FROM token_metrics_slow s
                WHERE s.token_mint = mt.token_mint 
                  AND s.ts <= mt.buy_time
                ORDER BY s.ts DESC 
                LIMIT 1
            ) s ON TRUE
            WHERE s.liquidity IS NOT NULL
        """)
        
        for row in freshness:
            print(f"\n  {row['metric_type'].capitalize()} metrics lag:")
            print(f"    Average: {row['avg_lag_minutes']:.1f} minutes")
            print(f"    Median:  {row['median_lag_minutes']:.1f} minutes")
            print(f"    Maximum: {row['max_lag_minutes']:.1f} minutes")
        
        # Summary
        print("\n" + "=" * 60)
        if fast_leak == 0 and slow_leak == 0:
            print("✅ SUCCESS: No data leakage detected!")
            print("   The model will only see historical data during training.")
        else:
            print("❌ FAILURE: Data leakage detected!")
            print("   Future information is leaking into training features.")
            print("   This must be fixed before training the model.")


if __name__ == "__main__":
    asyncio.run(test_data_leak()) 