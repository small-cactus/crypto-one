#!/usr/bin/env python3
import asyncpg
import asyncio
import os

DB_URL = os.getenv("DB_URL", "postgresql://postgres:postgres@localhost:5432/solana")

async def check_exact_mints():
    conn = await asyncpg.connect(DB_URL)
    
    print("🔍 CHECKING EXACT MINT ADDRESSES:")
    
    # Check for USDC-like addresses
    usdc_like = await conn.fetch("""
        SELECT mint_out, COUNT(*) as count
        FROM raw_swaps 
        WHERE mint_out LIKE 'EPjFWdd5AufqSSqeM2qN1xzybapC8G4wEGGkZwyTDt1%'
        GROUP BY mint_out
        ORDER BY count DESC
    """)
    
    if usdc_like:
        print("📍 USDC-like addresses found:")
        for row in usdc_like:
            print(f"  {row['mint_out']} ({row['count']} swaps)")
    else:
        print("❌ No USDC-like addresses found")
        
        # Show the actual top mint addresses with prices
        print("\n📊 Top 10 mint addresses with prices:")
        top_mints = await conn.fetch("""
            SELECT mint_out, COUNT(*) as count
            FROM raw_swaps 
            WHERE price_out_usd_at_trade IS NOT NULL
            GROUP BY mint_out
            ORDER BY count DESC
            LIMIT 10
        """)
        
        for i, row in enumerate(top_mints, 1):
            print(f"  {i:2d}. {row['mint_out']} ({row['count']} swaps)")
    
    await conn.close()

if __name__ == "__main__":
    asyncio.run(check_exact_mints()) 