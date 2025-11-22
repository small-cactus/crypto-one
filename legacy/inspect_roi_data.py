#!/usr/bin/env python3
"""
Inspect ROI data in the database to understand why everything shows 0%
"""

import asyncpg
import asyncio

DB_URL = "postgresql://postgres:postgres@localhost:5432/solana"

async def inspect_roi_data():
    """Check what's actually in the database for ROI calculations"""
    
    print("🔍 Inspecting ROI data in database...")
    
    conn = await asyncpg.connect(DB_URL)
    
    # Check recent swaps with price data
    recent_swaps = await conn.fetch("""
        SELECT id, mint_out, 
               price_out_usd,                    -- Original swap price (likely NULL)
               price_out_usd_at_trade,          -- Current market price  
               price_out_usd_tplus24h,          -- T+24h price (same as current)
               roi_24h,                         -- Calculated ROI
               label_3cls,                      -- Label (-1,0,1)
               block_time
        FROM raw_swaps 
        WHERE price_out_usd_at_trade IS NOT NULL
        ORDER BY id DESC
        LIMIT 10
    """)
    
    print(f"\n📊 Recent swaps with price data ({len(recent_swaps)} found):")
    print("-" * 120)
    print(f"{'ID':<8} {'Mint':<45} {'Original$':<12} {'Current$':<12} {'T+24h$':<12} {'ROI%':<8} {'Label':<6}")
    print("-" * 120)
    
    for swap in recent_swaps:
        original = swap['price_out_usd']
        current = swap['price_out_usd_at_trade'] 
        tplus24h = swap['price_out_usd_tplus24h']
        roi = swap['roi_24h']
        label = swap['label_3cls']
        
        original_str = f"${original:.6f}" if original else "NULL"
        current_str = f"${current:.6f}" if current else "NULL"
        tplus24h_str = f"${tplus24h:.6f}" if tplus24h else "NULL"
        roi_str = f"{roi*100:.2f}%" if roi is not None else "NULL"
        
        print(f"{swap['id']:<8} {swap['mint_out'][:43]:<45} {original_str:<12} {current_str:<12} {tplus24h_str:<12} {roi_str:<8} {label}")
    
    # Check statistics
    stats = await conn.fetchrow("""
        SELECT 
            COUNT(*) as total_with_prices,
            COUNT(CASE WHEN price_out_usd IS NOT NULL THEN 1 END) as with_original_price,
            COUNT(CASE WHEN roi_24h = 0.0 THEN 1 END) as zero_roi_count,
            COUNT(CASE WHEN roi_24h > 0 THEN 1 END) as positive_roi_count,
            COUNT(CASE WHEN roi_24h < 0 THEN 1 END) as negative_roi_count,
            AVG(price_out_usd_at_trade) as avg_current_price,
            MIN(price_out_usd_at_trade) as min_current_price,
            MAX(price_out_usd_at_trade) as max_current_price
        FROM raw_swaps 
        WHERE price_out_usd_at_trade IS NOT NULL
    """)
    
    print(f"\n📈 Statistics:")
    print(f"   Total swaps with current prices: {stats['total_with_prices']:,}")
    print(f"   Swaps with original swap price: {stats['with_original_price']:,}")
    print(f"   Zero ROI count: {stats['zero_roi_count']:,}")
    print(f"   Positive ROI count: {stats['positive_roi_count']:,}")  
    print(f"   Negative ROI count: {stats['negative_roi_count']:,}")
    print(f"   Average current price: ${stats['avg_current_price']:.8f}")
    print(f"   Min current price: ${stats['min_current_price']:.8f}")
    print(f"   Max current price: ${stats['max_current_price']:.8f}")
    
    # Check if prices are too small
    tiny_prices = await conn.fetch("""
        SELECT mint_out, price_out_usd_at_trade, price_out_usd_tplus24h
        FROM raw_swaps 
        WHERE price_out_usd_at_trade IS NOT NULL
        AND price_out_usd_at_trade < 0.000001  -- Less than $0.000001
        ORDER BY price_out_usd_at_trade DESC
        LIMIT 5
    """)
    
    if tiny_prices:
        print(f"\n🔬 Examples of very small prices:")
        for row in tiny_prices:
            print(f"   {row['mint_out']}: ${row['price_out_usd_at_trade']:.10f}")
    
    # Check price history table
    price_history_count = await conn.fetchval("SELECT COUNT(*) FROM price_history")
    print(f"\n📚 Price history records: {price_history_count:,}")
    
    if price_history_count > 0:
        recent_history = await conn.fetch("""
            SELECT mint, price_usd, recorded_at 
            FROM price_history 
            ORDER BY recorded_at DESC 
            LIMIT 5
        """)
        print("   Recent price history entries:")
        for row in recent_history:
            print(f"     {row['mint']}: ${row['price_usd']:.6f} at {row['recorded_at']}")
    
    await conn.close()
    
    print(f"\n🎯 CONCLUSION:")
    if stats['with_original_price'] == 0:
        print("   ❌ NO ORIGINAL SWAP PRICES - This is why ROI = 0%")
        print("   📋 Current logic: ROI = (current_price - original_price) / original_price")
        print("   📋 Since original_price is NULL, fallback: current_price = T+24h_price → ROI = 0%")
        print("\n💡 SOLUTION: Need historical price data or different ROI calculation method")
    else:
        print("   ✅ Some original prices exist - investigate ROI calculation logic")

if __name__ == "__main__":
    asyncio.run(inspect_roi_data()) 