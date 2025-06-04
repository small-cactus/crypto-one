#!/usr/bin/env python3
import asyncpg
import asyncio
import os

DB_URL = os.getenv("DB_URL", "postgresql://postgres:postgres@localhost:5432/solana")

async def debug_matching():
    conn = await asyncpg.connect(DB_URL)
    
    print("🔍 DEBUGGING USDC SWAPS:")
    
    # Check all USDC swaps first
    all_usdc = await conn.fetchval("""
        SELECT COUNT(*) 
        FROM raw_swaps 
        WHERE mint_out = 'EPjFWdd5AufqSSqeM2qN1xzybapC8G4wEGGkZwyTDt1'
    """)
    print(f"📊 Total USDC swaps: {all_usdc}")
    
    # Check USDC swaps with prices
    usdc_with_prices = await conn.fetchval("""
        SELECT COUNT(*) 
        FROM raw_swaps 
        WHERE mint_out = 'EPjFWdd5AufqSSqeM2qN1xzybapC8G4wEGGkZwyTDt1'
        AND price_out_usd_at_trade IS NOT NULL
    """)
    print(f"💰 USDC swaps with prices: {usdc_with_prices}")
    
    # Check USDC swaps older than 24h
    usdc_old = await conn.fetchval("""
        SELECT COUNT(*) 
        FROM raw_swaps 
        WHERE mint_out = 'EPjFWdd5AufqSSqeM2qN1xzybapC8G4wEGGkZwyTDt1'
        AND price_out_usd_at_trade IS NOT NULL
        AND block_time < NOW() - INTERVAL '24 hours'
    """)
    print(f"⏰ USDC swaps older than 24h: {usdc_old}")
    
    # Check USDC ROI status
    usdc_roi_stats = await conn.fetchrow("""
        SELECT 
            COUNT(CASE WHEN roi_24h = 0.0 THEN 1 END) as zero_roi,
            COUNT(CASE WHEN roi_24h IS NULL THEN 1 END) as null_roi,
            COUNT(CASE WHEN roi_24h > 0 THEN 1 END) as positive_roi,
            COUNT(CASE WHEN roi_24h < 0 THEN 1 END) as negative_roi
        FROM raw_swaps 
        WHERE mint_out = 'EPjFWdd5AufqSSqeM2qN1xzybapC8G4wEGGkZwyTDt1'
        AND price_out_usd_at_trade IS NOT NULL
    """)
    print(f"📈 USDC ROI status: Zero={usdc_roi_stats['zero_roi']}, NULL={usdc_roi_stats['null_roi']}, "
          f"Positive={usdc_roi_stats['positive_roi']}, Negative={usdc_roi_stats['negative_roi']}")
    
    # Try without the 24h requirement
    usdc_any_time = await conn.fetch("""
        SELECT id, mint_out, block_time, price_out_usd_at_trade, roi_24h
        FROM raw_swaps 
        WHERE mint_out = 'EPjFWdd5AufqSSqeM2qN1xzybapC8G4wEGGkZwyTDt1'
        AND price_out_usd_at_trade IS NOT NULL
        AND (roi_24h = 0.0 OR roi_24h IS NULL)
        ORDER BY block_time DESC
        LIMIT 5
    """)
    
    print(f"\n🎯 USDC swaps that need ROI (any time): {len(usdc_any_time)}")
    for swap in usdc_any_time:
        hours_ago = f"({(swap['block_time'] - conn.fetchval('SELECT NOW()')).total_seconds() / -3600:.1f}h ago)"
        print(f"  ID: {swap['id']}, Time: {swap['block_time']} {hours_ago}, Price: ${swap['price_out_usd_at_trade']:.6f}, ROI: {swap['roi_24h']}")
    
    await conn.close()

if __name__ == "__main__":
    asyncio.run(debug_matching()) 