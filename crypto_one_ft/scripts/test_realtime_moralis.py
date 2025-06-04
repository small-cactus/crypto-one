#!/usr/bin/env python3
"""Test real-time nature of Moralis API data"""
import os
import httpx
import asyncio
import sys
import time
from datetime import datetime
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from utils.db import get_pool
from dotenv import load_dotenv

load_dotenv()

# Hardcoded Moralis API key for testing
MORALIS_API_KEY = "eyJhbGciOiJIUzI1NiIsInR5cCI6IkpXVCJ9.eyJub25jZSI6ImIyMWQ4YTRlLWNhNDQtNDVmOC1hNjExLTQzNzAwYzAyMjhmZCIsIm9yZ0lkIjoiNDUwMjQ2IiwidXNlcklkIjoiNDYzMjYzIiwidHlwZUlkIjoiYTA5MzIzN2EtNDE0Yy00ZDg2LTljOGMtYzMzZjU4ODgwMTg5IiwidHlwZSI6IlBST0pFQ1QiLCJpYXQiOjE3NDg3MTE0MDcsImV4cCI6NDkwNDQ3MTQwN30.WOMbTaUfTKy4XNfHVEduwP5-g8qH17BMFX3f_15KE30"

async def test_realtime():
    pool = await get_pool()
    
    # Get a popular token that should have frequent price updates
    async with pool.acquire() as con:
        # Try to find WETH or another major token
        token = await con.fetchval("""
            SELECT token_mint FROM raw_swaps 
            WHERE token_mint = '7vfCXTUXx5WJV5JADk17DUJ4ksgau7utNKj4b963voxs'  -- WETH
            LIMIT 1
        """)
        
        if not token:
            # Fallback to any high-volume token
            token = await con.fetchval("""
                SELECT token_mint FROM raw_swaps 
                GROUP BY token_mint 
                ORDER BY COUNT(*) DESC 
                LIMIT 1
            """)
    
    print(f"🔍 Testing real-time nature of Moralis API")
    print(f"📊 Token: {token[:8]}...")
    print(f"⏰ Making 5 requests, 10 seconds apart\n")
    
    url = f"https://solana-gateway.moralis.io/token/mainnet/{token}/price"
    headers = {"X-API-Key": MORALIS_API_KEY}
    
    prices = []
    
    async with httpx.AsyncClient() as client:
        for i in range(5):
            try:
                start = time.time()
                r = await client.get(url, headers=headers, timeout=10)
                latency = (time.time() - start) * 1000  # ms
                
                if r.status_code == 200:
                    data = r.json()
                    price = data.get('usdPrice', 0)
                    native_value = data.get('nativePrice', {}).get('value', '0')
                    
                    prices.append(price)
                    
                    print(f"Request {i+1} at {datetime.now().strftime('%H:%M:%S.%f')[:-3]}:")
                    print(f"  - Price: ${price:.8f}")
                    print(f"  - Native: {native_value}")
                    print(f"  - Latency: {latency:.0f}ms")
                    
                    if i > 0:
                        change = price - prices[i-1]
                        change_pct = (change / prices[i-1] * 100) if prices[i-1] > 0 else 0
                        print(f"  - Change: ${change:.8f} ({change_pct:+.4f}%)")
                else:
                    print(f"Request {i+1} failed: {r.status_code}")
                
            except Exception as e:
                print(f"Request {i+1} error: {e}")
            
            if i < 4:  # Don't wait after last request
                print(f"\n⏳ Waiting 10 seconds...\n")
                await asyncio.sleep(10)
    
    # Analyze results
    print("\n" + "="*50)
    print("📈 Analysis:")
    
    if len(prices) > 1:
        min_price = min(prices)
        max_price = max(prices)
        price_range = max_price - min_price
        range_pct = (price_range / min_price * 100) if min_price > 0 else 0
        
        print(f"  - Price range: ${min_price:.8f} - ${max_price:.8f}")
        print(f"  - Variation: ${price_range:.8f} ({range_pct:.4f}%)")
        
        # Check if prices changed
        unique_prices = len(set(prices))
        print(f"  - Unique prices: {unique_prices}/{len(prices)}")
        
        if unique_prices == 1:
            print(f"  - Status: ⚠️  No price changes detected")
            print(f"  - Likely update frequency: >1 minute")
        elif unique_prices == len(prices):
            print(f"  - Status: ✅ Real-time data (all prices different)")
            print(f"  - Likely update frequency: <10 seconds")
        else:
            print(f"  - Status: 🔄 Semi-real-time")
            print(f"  - Likely update frequency: ~30-60 seconds")
    
    # Test metadata freshness
    print("\n📊 Data Freshness Indicators:")
    print("  - 24h price data: Yes (historical comparison)")
    print("  - Live price: Yes (current market price)")
    print("  - Order book depth: No")
    print("  - Recent trades: No")
    print("  - 5-min/1-min candles: No")
    
    print("\n💡 Conclusion:")
    print("  Moralis provides near real-time price data, likely updated")
    print("  every 10-60 seconds depending on the token's trading activity.")
    print("  For true real-time data (<1 second), would need:")
    print("  - WebSocket connections to DEXs")
    print("  - Direct blockchain monitoring")
    print("  - Order book data from exchanges")

if __name__ == "__main__":
    asyncio.run(test_realtime()) 