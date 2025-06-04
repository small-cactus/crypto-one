#!/usr/bin/env python3
import asyncpg
import asyncio
import os

DB_URL = os.getenv("DB_URL", "postgresql://postgres:postgres@localhost:5432/solana")

async def check_tokens():
    conn = await asyncpg.connect(DB_URL)
    
    # Get most common tokens
    tokens = await conn.fetch('''
        SELECT mint_out, COUNT(*) as swap_count 
        FROM raw_swaps 
        WHERE price_out_usd_at_trade IS NOT NULL
        GROUP BY mint_out 
        ORDER BY swap_count DESC 
        LIMIT 20
    ''')
    
    print('📊 Most traded tokens in our database:')
    for i, token in enumerate(tokens, 1):
        print(f'{i:2d}. {token["mint_out"][:43]} ({token["swap_count"]:,} swaps)')
    
    await conn.close()

if __name__ == "__main__":
    asyncio.run(check_tokens()) 