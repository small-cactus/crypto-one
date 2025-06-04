#!/usr/bin/env python3
"""
Verify that immediate metrics are being captured at trade time
"""
import asyncio
import asyncpg
import os
from datetime import datetime
from dotenv import load_dotenv

load_dotenv()

async def verify():
    conn = await asyncpg.connect(
        host=os.getenv('POSTGRES_HOST', 'db'),
        port=5432,
        user=os.getenv('POSTGRES_USER', 'crypto'),
        password=os.getenv('POSTGRES_PASSWORD', 'crypto'),
        database=os.getenv('POSTGRES_DB', 'crypto_one')
    )
    
    print("=" * 80)
    print("IMMEDIATE METRICS VERIFICATION")
    print("=" * 80)
    
    # Check if point_in_time_prices table exists
    table_exists = await conn.fetchval("""
        SELECT EXISTS (
            SELECT FROM information_schema.tables 
            WHERE table_name = 'point_in_time_prices'
        )
    """)
    
    if table_exists:
        print("\n✅ point_in_time_prices table exists")
        
        # Get recent point-in-time prices
        recent_pit = await conn.fetch("""
            SELECT token_mint, swap_time, price_usd, source
            FROM point_in_time_prices
            ORDER BY swap_time DESC
            LIMIT 5
        """)
        
        if recent_pit:
            print("\nRecent point-in-time prices:")
            for r in recent_pit:
                print(f"  {r['token_mint'][:16]}... at {r['swap_time']} - ${r['price_usd']:.8f}")
        else:
            print("\n❌ No point-in-time prices found yet")
    else:
        print("\n❌ point_in_time_prices table doesn't exist")
    
    # Check recent swaps and their metrics
    print("\n" + "-" * 80)
    print("CHECKING RECENT SWAPS WITH METRICS:")
    
    recent_swaps = await conn.fetch("""
        SELECT 
            rs.sig,
            rs.token_mint,
            rs.block_time,
            rs.side,
            rs.price_in_sol,
            tms.ts as slow_metric_time,
            tms.liquidity,
            tmf.ts as fast_metric_time,
            tmf.price as fast_price
        FROM raw_swaps rs
        LEFT JOIN token_metrics_slow tms ON rs.token_mint = tms.token_mint 
            AND tms.ts <= rs.block_time + INTERVAL '1 second'
            AND tms.ts >= rs.block_time - INTERVAL '1 second'
        LEFT JOIN token_metrics_fast tmf ON rs.token_mint = tmf.token_mint
            AND tmf.ts <= rs.block_time + INTERVAL '10 seconds'
            AND tmf.ts >= rs.block_time - INTERVAL '10 seconds'
        WHERE rs.block_time > NOW() - INTERVAL '5 minutes'
        ORDER BY rs.block_time DESC
        LIMIT 10
    """)
    
    if recent_swaps:
        immediate_count = 0
        delayed_count = 0
        
        for swap in recent_swaps:
            print(f"\n{swap['side'].upper()} {swap['token_mint'][:16]}... at {swap['block_time']}")
            
            if swap['slow_metric_time']:
                time_diff = abs((swap['slow_metric_time'] - swap['block_time']).total_seconds())
                if time_diff < 2:
                    print(f"  ✅ Slow metrics: IMMEDIATE (within {time_diff:.1f}s)")
                    immediate_count += 1
                else:
                    print(f"  ⚠️  Slow metrics: DELAYED by {time_diff:.1f}s")
                    delayed_count += 1
            else:
                print(f"  ❌ Slow metrics: MISSING")
            
            if swap['fast_metric_time']:
                time_diff = abs((swap['fast_metric_time'] - swap['block_time']).total_seconds())
                print(f"  ✓ Fast metrics: within {time_diff:.1f}s")
        
        print(f"\n" + "-" * 80)
        print(f"SUMMARY: {immediate_count} immediate metrics, {delayed_count} delayed")
        
        if immediate_count > delayed_count:
            print("✅ Immediate metrics are working!")
        else:
            print("⚠️  Most metrics are delayed - immediate fetcher may not be running")
    else:
        print("No recent swaps found")
    
    # Check matched trades with point-in-time data
    print("\n" + "-" * 80)
    print("MATCHED TRADES WITH POINT-IN-TIME DATA:")
    
    matched_with_pit = await conn.fetchval("""
        SELECT COUNT(DISTINCT mt.id)
        FROM matched_trades mt
        JOIN point_in_time_prices pit_buy ON mt.token_mint = pit_buy.token_mint
            AND ABS(EXTRACT(EPOCH FROM (pit_buy.swap_time - mt.buy_time))) < 60
        JOIN point_in_time_prices pit_sell ON mt.token_mint = pit_sell.token_mint  
            AND ABS(EXTRACT(EPOCH FROM (pit_sell.swap_time - mt.sell_time))) < 60
    """)
    
    total_matched = await conn.fetchval("SELECT COUNT(*) FROM matched_trades")
    
    print(f"Matched trades with point-in-time prices: {matched_with_pit}/{total_matched}")
    
    if matched_with_pit > 0:
        pct = (matched_with_pit / total_matched) * 100
        print(f"Coverage: {pct:.1f}%")
    
    await conn.close()
    
    print("\n" + "=" * 80)

asyncio.run(verify()) 