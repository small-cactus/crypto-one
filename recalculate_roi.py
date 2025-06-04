#!/usr/bin/env python3
"""
Recalculate ROI for existing swaps using price history data
"""

import asyncio
import asyncpg
import datetime

DB_URL = "postgresql://postgres:postgres@localhost:5432/solana"

async def recalculate_roi():
    """
    Recalculate ROI for swaps that currently have 0% ROI using price history
    """
    
    print("🔄 Recalculating ROI using price history data...")
    
    conn = await asyncpg.connect(DB_URL)
    
    # Get swaps with current prices but 0% ROI
    zero_roi_swaps = await conn.fetch("""
        SELECT id, mint_out, price_out_usd_at_trade, block_time
        FROM raw_swaps 
        WHERE price_out_usd_at_trade IS NOT NULL 
        AND roi_24h = 0.0
        AND block_time < NOW() - INTERVAL '24 hours'  -- Only process old swaps
        ORDER BY id DESC
        LIMIT 100  -- Process 100 at a time
    """)
    
    print(f"Found {len(zero_roi_swaps)} swaps with 0% ROI to recalculate...")
    
    updated_count = 0
    real_roi_count = 0
    
    for swap in zero_roi_swaps:
        swap_id = swap['id']
        mint = swap['mint_out']
        current_price = swap['price_out_usd_at_trade']
        block_time = swap['block_time']
        
        try:
            # Look for historical price 24 hours before the swap
            lookback_time = block_time - datetime.timedelta(hours=24)
            
            historical_result = await conn.fetchrow("""
                SELECT price_usd, recorded_at, confidence_score,
                       ABS(EXTRACT(EPOCH FROM (recorded_at - $2))) AS time_diff_seconds
                FROM price_history 
                WHERE mint = $1 
                AND recorded_at BETWEEN $2 - INTERVAL '12 hours' AND $2 + INTERVAL '12 hours'
                ORDER BY time_diff_seconds ASC
                LIMIT 1
            """, mint, lookback_time)
            
            if historical_result:
                historical_price = historical_result['price_usd']
                confidence = historical_result['confidence_score']
                time_diff_hours = historical_result['time_diff_seconds'] / 3600
                
                if historical_price > 0:
                    # Calculate ROI
                    roi_24h = (current_price - historical_price) / historical_price
                    
                    # Determine label
                    if roi_24h >= 0.03:
                        label = 1  # Positive
                    elif roi_24h <= -0.03:
                        label = -1  # Negative
                    else:
                        label = 0  # Neutral
                    
                    # Update the database
                    await conn.execute("""
                        UPDATE raw_swaps
                        SET roi_24h = $1,
                            label_3cls = $2,
                            price_out_usd_tplus24h = $3
                        WHERE id = $4
                    """, roi_24h, label, current_price, swap_id)
                    
                    updated_count += 1
                    if roi_24h != 0:
                        real_roi_count += 1
                    
                    if updated_count % 10 == 0:
                        print(f"   Updated {updated_count} swaps... (latest: {mint} ROI={roi_24h:.4%})")
                        
        except Exception as e:
            print(f"   Error processing swap {swap_id}: {e}")
            continue
    
    await conn.close()
    
    print(f"\n✅ Recalculation complete!")
    print(f"   📊 Updated {updated_count} swaps")
    print(f"   💰 {real_roi_count} swaps now have non-zero ROI")
    print(f"   📈 Success rate: {(real_roi_count/updated_count*100):.1f}%" if updated_count > 0 else "   📈 Success rate: 0%")

async def show_updated_stats():
    """Show updated statistics after recalculation"""
    
    conn = await asyncpg.connect(DB_URL)
    
    stats = await conn.fetchrow("""
        SELECT 
            COUNT(*) as total_with_prices,
            COUNT(CASE WHEN roi_24h = 0.0 THEN 1 END) as zero_roi_count,
            COUNT(CASE WHEN roi_24h > 0 THEN 1 END) as positive_roi_count,
            COUNT(CASE WHEN roi_24h < 0 THEN 1 END) as negative_roi_count,
            AVG(roi_24h) as avg_roi,
            MAX(roi_24h) as max_roi,
            MIN(roi_24h) as min_roi
        FROM raw_swaps 
        WHERE price_out_usd_at_trade IS NOT NULL
    """)
    
    print(f"\n📊 Updated ROI Statistics:")
    print(f"   Total swaps with prices: {stats['total_with_prices']:,}")
    print(f"   Zero ROI: {stats['zero_roi_count']:,} ({stats['zero_roi_count']/stats['total_with_prices']*100:.1f}%)")
    print(f"   Positive ROI: {stats['positive_roi_count']:,} ({stats['positive_roi_count']/stats['total_with_prices']*100:.1f}%)")
    print(f"   Negative ROI: {stats['negative_roi_count']:,} ({stats['negative_roi_count']/stats['total_with_prices']*100:.1f}%)")
    print(f"   Average ROI: {stats['avg_roi']*100:.2f}%")
    print(f"   Max ROI: {stats['max_roi']*100:.2f}%")
    print(f"   Min ROI: {stats['min_roi']*100:.2f}%")
    
    # Show some examples
    examples = await conn.fetch("""
        SELECT mint_out, roi_24h, price_out_usd_at_trade, label_3cls
        FROM raw_swaps 
        WHERE price_out_usd_at_trade IS NOT NULL 
        AND roi_24h != 0.0
        ORDER BY ABS(roi_24h) DESC
        LIMIT 5
    """)
    
    if examples:
        print(f"\n💎 Top ROI Examples:")
        for ex in examples:
            roi_pct = ex['roi_24h'] * 100
            label_desc = {1: "positive", 0: "neutral", -1: "negative"}.get(ex['label_3cls'], "unknown")
            print(f"   {ex['mint_out'][:20]}... ROI: {roi_pct:+.2f}% ({label_desc})")
    
    await conn.close()

if __name__ == "__main__":
    asyncio.run(recalculate_roi())
    asyncio.run(show_updated_stats()) 