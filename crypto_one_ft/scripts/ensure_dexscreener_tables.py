#!/usr/bin/env python3
"""Ensure all DexScreener-related tables exist"""
import asyncio
import sys
import os
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from utils.db import get_pool

async def main():
    pool = await get_pool()
    async with pool.acquire() as conn:
        # Create point_in_time_prices table
        await conn.execute("""
            CREATE TABLE IF NOT EXISTS point_in_time_prices (
                token_mint VARCHAR(64) NOT NULL,
                swap_time TIMESTAMP NOT NULL,
                price_usd FLOAT,
                volume_24h FLOAT,
                price_change_24h FLOAT,
                source VARCHAR(32),
                created_at TIMESTAMP DEFAULT NOW(),
                PRIMARY KEY (token_mint, swap_time)
            );
            
            CREATE INDEX IF NOT EXISTS idx_pit_prices_source 
            ON point_in_time_prices(source);
            
            CREATE INDEX IF NOT EXISTS idx_pit_prices_token_time
            ON point_in_time_prices(token_mint, swap_time DESC);
        """)
        
        print("✅ Created point_in_time_prices table")
        
        # Ensure queue table exists
        await conn.execute("""
            CREATE TABLE IF NOT EXISTS dexscreener_queue (
                id SERIAL PRIMARY KEY,
                token_mint VARCHAR(64) NOT NULL,
                swap_time TIMESTAMP NOT NULL,
                side VARCHAR(10) NOT NULL,
                created_at TIMESTAMP DEFAULT NOW(),
                processing BOOLEAN DEFAULT FALSE,
                processed BOOLEAN DEFAULT FALSE
            );
            
            CREATE INDEX IF NOT EXISTS idx_dexscreener_queue_unprocessed 
            ON dexscreener_queue(processed, processing) 
            WHERE processed = FALSE;
            
            CREATE INDEX IF NOT EXISTS idx_dexscreener_queue_created 
            ON dexscreener_queue(created_at);
        """)
        
        print("✅ Created dexscreener_queue table")

if __name__ == "__main__":
    asyncio.run(main()) 