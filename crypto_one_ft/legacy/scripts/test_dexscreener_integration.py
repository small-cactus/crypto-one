#!/usr/bin/env python3
"""
Test DexScreener integration end-to-end
Simulates a swap and verifies point-in-time metrics are captured
"""
import asyncio
import sys
import os
from datetime import datetime
import time

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from utils.db import get_pool
from enrichers.dexscreener_realtime_fetcher import queue_swap as queue_dexscreener_swap


async def test_integration():
    """Test the complete DexScreener integration"""
    print("🧪 Testing DexScreener Integration...")
    print("=" * 60)
    
    pool = await get_pool()
    
    # Test token (WETH on Solana)
    test_token = os.getenv("TEST_TOKEN_MINT", "TOKEN_MINT_HERE")
    test_time = datetime.utcnow()
    
    print(f"\n1️⃣ Queueing test swap:")
    print(f"   Token: {test_token[:16]}...")
    print(f"   Time: {test_time}")
    print(f"   Side: buy")
    
    # Queue the swap
    queued = queue_dexscreener_swap(test_token, test_time, "buy")
    print(f"   Result: {'✅ Queued' if queued else '❌ Failed to queue'}")
    
    if not queued:
        print("\n❌ Failed to queue swap. Is the DexScreener fetcher running?")
        print("   Run: python -m crypto_one_ft.scripts.start_dexscreener_system")
        return
    
    # Wait for processing
    print("\n2️⃣ Waiting for processing (10 seconds)...")
    await asyncio.sleep(10)
    
    # Check if metrics were stored
    print("\n3️⃣ Checking database for point-in-time metrics:")
    
    async with pool.acquire() as conn:
        # Check fast metrics
        fast_metrics = await conn.fetchrow("""
            SELECT * FROM token_metrics_fast 
            WHERE token_mint = $1 AND ts = $2
        """, test_token, test_time)
        
        if fast_metrics:
            print("\n✅ Fast metrics found:")
            print(f"   Price: ${fast_metrics['price']:.8f}")
            print(f"   Volume 5m: ${fast_metrics['volume_m5']:,.2f}")
            print(f"   Trend 5m: {fast_metrics['trend5m']:.2f}%")
            print(f"   RSI: {fast_metrics['rsi14']:.1f}")
            print(f"   Buys/min: {fast_metrics['buys_per_min']:.2f}")
        else:
            print("\n⚠️  Fast metrics not found")
        
        # Check slow metrics
        slow_metrics = await conn.fetchrow("""
            SELECT * FROM token_metrics_slow 
            WHERE token_mint = $1 AND ts = $2
        """, test_token, test_time)
        
        if slow_metrics:
            print("\n✅ Slow metrics found:")
            print(f"   Liquidity: ${slow_metrics['liquidity']:,.2f}")
            print(f"   Buyers: {slow_metrics['buyers_total']}")
            print(f"   Sellers: {slow_metrics['sellers_total']}")
            print(f"   Pair age: {slow_metrics['age_min']:.1f} minutes")
        else:
            print("\n⚠️  Slow metrics not found")
        
        # Check point-in-time price
        pit_price = await conn.fetchrow("""
            SELECT * FROM point_in_time_prices 
            WHERE token_mint = $1 AND swap_time = $2
        """, test_token, test_time)
        
        if pit_price:
            print("\n✅ Point-in-time price found:")
            print(f"   Price: ${pit_price['price_usd']:.8f}")
            print(f"   Volume 24h: ${pit_price['volume_24h']:,.2f}")
            print(f"   Change 24h: {pit_price['price_change_24h']:.2f}%")
            print(f"   Source: {pit_price['source']}")
        else:
            print("\n⚠️  Point-in-time price not found")
        
        # Check cache effectiveness
        print("\n4️⃣ Testing cache (queueing same token again):")
        start = time.time()
        queued2 = queue_dexscreener_swap(test_token, datetime.utcnow(), "sell")
        elapsed = time.time() - start
        print(f"   Queued: {'✅' if queued2 else '❌'}")
        print(f"   Time: {elapsed*1000:.1f}ms (should be <1ms if cached)")
        
        # Summary
        print("\n" + "=" * 60)
        if fast_metrics and slow_metrics and pit_price:
            print("✅ ALL TESTS PASSED - DexScreener integration working!")
            print("\n🎯 Point-in-time data captured successfully!")
            print("   This ensures accurate training data with no future leakage.")
        else:
            print("⚠️  PARTIAL SUCCESS - Some metrics missing")
            print("\nPossible issues:")
            print("  - Token might not be on DexScreener")
            print("  - DexScreener fetcher might need more time")
            print("  - Try running the test again")


if __name__ == "__main__":
    asyncio.run(test_integration()) 
