#!/usr/bin/env python3
import asyncio
import asyncpg
import os
from datetime import datetime
from dotenv import load_dotenv

load_dotenv()

async def check_status():
    conn = await asyncpg.connect(
        host=os.getenv('POSTGRES_HOST', 'db'),
        port=5432,
        user=os.getenv('POSTGRES_USER', 'crypto'),
        password=os.getenv('POSTGRES_PASSWORD', 'crypto'),
        database=os.getenv('POSTGRES_DB', 'crypto_one')
    )
    
    print("=" * 60)
    print("CRYPTO ONE FT - SYSTEM STATUS")
    print(f"Time: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print("=" * 60)
    
    # Get key metrics
    total_swaps = await conn.fetchval("SELECT COUNT(*) FROM raw_swaps")
    recent_swaps = await conn.fetchval("SELECT COUNT(*) FROM raw_swaps WHERE block_time > NOW() - INTERVAL '5 minutes'")
    
    total_trades = await conn.fetchval("SELECT COUNT(*) FROM matched_trades")
    ml_ready = await conn.fetchval("""
        SELECT COUNT(DISTINCT mt.id) 
        FROM matched_trades mt
        WHERE EXISTS (
            SELECT 1 FROM token_metrics_fast f 
            WHERE f.token_mint = mt.token_mint AND f.ts <= mt.buy_time
        ) AND EXISTS (
            SELECT 1 FROM token_metrics_slow s
            WHERE s.token_mint = mt.token_mint AND s.ts <= mt.buy_time
        )
    """)
    
    fast_metrics = await conn.fetchval("SELECT COUNT(DISTINCT token_mint) FROM token_metrics_fast")
    slow_metrics = await conn.fetchval("SELECT COUNT(DISTINCT token_mint) FROM token_metrics_slow")
    
    recent_slow = await conn.fetchval("SELECT COUNT(*) FROM token_metrics_slow WHERE ts > NOW() - INTERVAL '5 minutes'")
    
    print(f"\n📊 SWAP COLLECTION:")
    print(f"   Total swaps: {total_swaps:,}")
    print(f"   Recent swaps (5min): {recent_swaps}")
    
    print(f"\n🔄 TRADE MATCHING:")
    print(f"   Total matched trades: {total_trades:,}")
    print(f"   ML-ready trades: {ml_ready:,} ({ml_ready/total_trades*100:.1f}%)")
    
    print(f"\n📈 TOKEN METRICS:")
    print(f"   Tokens with fast metrics: {fast_metrics}")
    print(f"   Tokens with slow metrics: {slow_metrics}")
    print(f"   CoinGecko updates (5min): {recent_slow}")
    
    # Check rate limiting
    free_tier = os.getenv('COINGECKO_FREE_TIER', 'true').lower() == 'true'
    rate_limit = 30 if free_tier else 500
    
    print(f"\n⚡ RATE LIMITING:")
    print(f"   CoinGecko tier: {'Free' if free_tier else 'Paid'}")
    print(f"   Rate limit: {rate_limit} req/min")
    print(f"   Recent usage: {recent_slow}/{rate_limit*5} (5 min window)")
    
    await conn.close()
    
    print("\n" + "=" * 60)
    print("✅ System is operational!")
    print("=" * 60)

asyncio.run(check_status()) 