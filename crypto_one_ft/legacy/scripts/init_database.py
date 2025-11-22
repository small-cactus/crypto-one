#!/usr/bin/env python3
"""Initialize database with all required tables and schemas"""
import asyncio
import sys
import os
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from utils.db import get_pool, init_db

async def main():
    print("🚀 Initializing Crypto One FT Database...")
    
    try:
        # Initialize basic schema from utils.db
        await init_db()
        print("✅ Basic schema initialized")
        
        # Get pool for additional schema
        pool = await get_pool()
        
        async with pool.acquire() as conn:
            # Ensure DexScreener tables exist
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
            print("✅ Point-in-time prices table created")
            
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
            print("✅ DexScreener queue table created")
            
            # Ensure sellers_total_log column exists
            await conn.execute("""
                ALTER TABLE token_metrics_slow 
                ADD COLUMN IF NOT EXISTS sellers_total_log NUMERIC;
            """)
            print("✅ Added sellers_total_log column")
            
            # Add useful indexes for performance
            await conn.execute("""
                -- Index for trade matching
                CREATE INDEX IF NOT EXISTS idx_raw_swaps_wallet_token_side 
                ON raw_swaps(wallet, token_mint, side);
                
                -- Index for finding recent swaps
                CREATE INDEX IF NOT EXISTS idx_raw_swaps_block_time_desc 
                ON raw_swaps(block_time DESC);
                
                -- Index for metrics lookups
                CREATE INDEX IF NOT EXISTS idx_token_metrics_fast_token_ts 
                ON token_metrics_fast(token_mint, ts DESC);
                
                CREATE INDEX IF NOT EXISTS idx_token_metrics_slow_token_ts 
                ON token_metrics_slow(token_mint, ts DESC);
                
                -- Index for matched trades
                CREATE INDEX IF NOT EXISTS idx_matched_trades_buy_time 
                ON matched_trades(buy_time DESC);
            """)
            print("✅ Performance indexes created")
            
            # Verify all tables
            tables = await conn.fetch("""
                SELECT tablename FROM pg_tables 
                WHERE schemaname = 'public' 
                ORDER BY tablename
            """)
            
            print("\n📊 Database tables:")
            for table in tables:
                count = await conn.fetchval(f"SELECT COUNT(*) FROM {table['tablename']}")
                print(f"   - {table['tablename']}: {count:,} records")
        
        print("\n✅ Database initialization complete!")
        
    except Exception as e:
        print(f"❌ Error initializing database: {e}")
        sys.exit(1)

if __name__ == "__main__":
    asyncio.run(main()) 