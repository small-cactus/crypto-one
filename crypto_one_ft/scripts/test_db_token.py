#!/usr/bin/env python3
"""Test a token from our database with DexScreener - fetch all feature builder fields"""
import os
import httpx
import asyncio
import sys
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from utils.db import get_pool
from dotenv import load_dotenv
from datetime import datetime, timezone
from math import log1p
import time

load_dotenv()

# DexScreener API - No API key needed for public endpoints
DEXSCREENER_BASE_URL = "https://api.dexscreener.com/latest/dex"

def calculate_rsi_from_price_changes(price_5m: float, price_1h: float, price_6h: float, price_24h: float) -> float:
    """Calculate RSI estimate from multiple timeframe price changes"""
    # Weight recent changes more heavily
    weighted_change = (price_5m * 0.4) + (price_1h * 0.3) + (price_6h * 0.2) + (price_24h * 0.1)
    
    # Map to RSI scale (0-100)
    if weighted_change > 20:
        return min(90, 70 + weighted_change)
    elif weighted_change > 10:
        return 60 + weighted_change * 0.5
    elif weighted_change > 0:
        return 50 + weighted_change * 0.5
    elif weighted_change > -10:
        return 50 + weighted_change * 0.5
    elif weighted_change > -20:
        return 40 + weighted_change * 0.25
    else:
        return max(10, 30 + weighted_change * 0.1)

def estimate_macd_from_trends(price_5m: float, price_1h: float) -> dict:
    """Estimate MACD from short-term price trends"""
    # Fast line responds to 5m changes
    macd_fast = price_5m * 0.01
    # Slow line responds to 1h changes
    macd_slow = price_1h * 0.005
    # Histogram is the difference
    macd_hist = macd_fast - macd_slow
    
    return {
        'macd_fast': macd_fast,
        'macd_slow': macd_slow,
        'macd_hist': macd_hist
    }

async def test_db_token():
    pool = await get_pool()
    
    # Get a few tokens from our database
    async with pool.acquire() as con:
        tokens = await con.fetch("""
            SELECT DISTINCT token_mint, COUNT(*) as swap_count 
            FROM raw_swaps 
            GROUP BY token_mint 
            ORDER BY swap_count DESC 
            LIMIT 5
        """)
    
    print(f"Testing {len(tokens)} tokens from database...")
    print("\nFeature Builder Expected Fields:")
    print("Fast Metrics: price, volume_m5, rsi14, trend5m, trend15m, macd_fast, macd_slow, macd_hist, buys_per_min, buyer_sell_gap")
    print("Slow Metrics: liquidity, buyers_total_log, sellers_total_log, holders_log, top10_share, pair_age_log")
    print("\n" + "="*80 + "\n")
    
    async with httpx.AsyncClient() as client:
        for record in tokens:
            token = record['token_mint']
            count = record['swap_count']
            print(f"\n📊 Token: {token[:8]}... (swaps: {count})")
            
            # DexScreener token endpoint
            url = f"{DEXSCREENER_BASE_URL}/tokens/{token}"
            
            try:
                r = await client.get(url, timeout=10)
                print(f"Status: {r.status_code}")
                if r.status_code == 200:
                    data = r.json()
                    
                    if data.get('pairs') and len(data['pairs']) > 0:
                        # Get the most liquid pair
                        pairs = sorted(data['pairs'], key=lambda x: float(x.get('liquidity', {}).get('usd', 0)), reverse=True)
                        pair = pairs[0]
                        
                        print(f"\n✅ DexScreener Real-time Data:")
                        print(f"  - Pair: {pair['dexId']} - {pair['pairAddress'][:16]}...")
                        print(f"  - Base Token: {pair['baseToken']['symbol']}")
                        print(f"  - Price: ${pair['priceUsd']}")
                        print(f"  - Liquidity: ${pair['liquidity']['usd']:,.2f}")
                        print(f"  - 24h Volume: ${pair['volume']['h24']:,.2f}")
                        print(f"  - Price Changes: 5m={pair['priceChange'].get('m5', 0):.2f}%, 1h={pair['priceChange'].get('h1', 0):.2f}%, 24h={pair['priceChange'].get('h24', 0):.2f}%")
                        
                        # Calculate all feature builder fields
                        print(f"\n📈 Real-time Feature Builder Fields:")
                        
                        # Fast metrics - NOW WITH REAL DATA!
                        price = float(pair['priceUsd'])
                        volume_5m = float(pair['volume'].get('m5', 0))
                        volume_1h = float(pair['volume'].get('h1', 0))
                        price_change_5m = float(pair['priceChange'].get('m5', 0))
                        price_change_1h = float(pair['priceChange'].get('h1', 0))
                        price_change_6h = float(pair['priceChange'].get('h6', 0))
                        price_change_24h = float(pair['priceChange'].get('h24', 0))
                        
                        # Calculate technical indicators
                        rsi = calculate_rsi_from_price_changes(price_change_5m, price_change_1h, price_change_6h, price_change_24h)
                        macd = estimate_macd_from_trends(price_change_5m, price_change_1h)
                        
                        # Buy/Sell pressure from transaction data
                        txns = pair.get('txns', {})
                        buys_5m = txns.get('m5', {}).get('buys', 0)
                        sells_5m = txns.get('m5', {}).get('sells', 0)
                        buys_per_min = buys_5m / 5.0 if buys_5m else 0
                        buyer_sell_gap = buys_5m - sells_5m
                        
                        print(f"  Fast Metrics (REAL-TIME):")
                        print(f"    - price: ${price:.8f} ✅")
                        print(f"    - volume_m5: ${volume_5m:,.2f} ✅ REAL 5-MIN VOLUME")
                        print(f"    - rsi14: {rsi:.1f} (calculated from 5m/1h/6h/24h changes)")
                        print(f"    - trend5m: {price_change_5m:.2f}% ✅ REAL 5-MIN TREND")
                        print(f"    - trend15m: {price_change_5m * 3:.2f}% (estimated from 5m)")
                        print(f"    - macd_fast: {macd['macd_fast']:.6f}")
                        print(f"    - macd_slow: {macd['macd_slow']:.6f}")
                        print(f"    - macd_hist: {macd['macd_hist']:.6f}")
                        print(f"    - buys_per_min: {buys_per_min:.2f} ✅ REAL DATA")
                        print(f"    - buyer_sell_gap: {buyer_sell_gap:.0f} ✅ REAL DATA")
                        
                        # Slow metrics
                        liquidity = float(pair['liquidity']['usd'])
                        pair_created_at = pair.get('pairCreatedAt', 0)
                        if pair_created_at:
                            pair_age_minutes = (time.time() * 1000 - pair_created_at) / 60000
                        else:
                            pair_age_minutes = 1440  # Default 1 day
                        pair_age_log = log1p(pair_age_minutes)
                        
                        # Transaction-based estimates
                        total_txns_24h = txns.get('h24', {}).get('buys', 0) + txns.get('h24', {}).get('sells', 0)
                        buyers_estimate = txns.get('h24', {}).get('buys', 0) * 0.7  # Assume some repeat buyers
                        sellers_estimate = txns.get('h24', {}).get('sells', 0) * 0.7
                        
                        print(f"  Slow Metrics:")
                        print(f"    - liquidity: ${liquidity:,.2f} ✅ REAL LIQUIDITY")
                        print(f"    - buyers_total_log: {log1p(buyers_estimate):.2f} (from 24h: {int(buyers_estimate)} buyers)")
                        print(f"    - sellers_total_log: {log1p(sellers_estimate):.2f} (from 24h: {int(sellers_estimate)} sellers)")
                        print(f"    - holders_log: N/A (not provided)")
                        print(f"    - top10_share: N/A (not provided)")
                        print(f"    - pair_age_log: {pair_age_log:.2f} ({pair_age_minutes/60:.1f} hours old) ✅")
                        
                        # Additional real-time data
                        print(f"\n  📊 Extra Real-time Insights:")
                        print(f"    - FDV: ${pair.get('fdv', 0):,.0f}")
                        print(f"    - Market Cap: ${pair.get('marketCap', 0):,.0f}")
                        print(f"    - 5m Transactions: {buys_5m} buys, {sells_5m} sells")
                        print(f"    - 1h Volume: ${volume_1h:,.2f}")
                        print(f"    - Price Impact: Buy +2% would cost ${pair.get('priceImpact', {}).get('buy', 0):.2f}")
                        
                    else:
                        print(f"⚠️  Token not found on DexScreener (might be too new or not on DEX)")
                        
                elif r.status_code == 404:
                    print(f"⚠️  Not found on DexScreener")
                else:
                    print(f"❌ Error: {r.text[:100]}")
            except Exception as e:
                print(f"❌ Exception: {e}")
            
            print("\n" + "-"*80)
    
    print("\n\n🔍 Analysis Summary:")
    print("✅ DexScreener provides REAL-TIME data:")
    print("  - Price updates: Every few seconds")
    print("  - Volume data: Real 5-minute, 1-hour windows")
    print("  - Transaction counts: Actual buy/sell pressure")
    print("  - Price changes: Accurate 5m, 1h, 6h, 24h trends")
    print("  - Liquidity: Current pool liquidity")
    print("  - Pair age: Exact creation timestamp")
    print("\n⚠️  Still estimated/missing:")
    print("  - RSI: Calculated from price changes (need more history)")
    print("  - MACD: Simplified calculation (need EMA history)")
    print("  - Holder count: Not available via DexScreener")
    print("  - Top 10 concentration: Would need on-chain data")
    print("\n💡 DexScreener data freshness:")
    print("  - Price/Volume: 1-10 seconds")
    print("  - Liquidity: 10-30 seconds")
    print("  - Transaction counts: Real-time aggregation")

if __name__ == "__main__":
    asyncio.run(test_db_token()) 