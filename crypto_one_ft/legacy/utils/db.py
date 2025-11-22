# crypto_one_ft/utils/db.py
import os
import asyncpg
import asyncio
from typing import Optional

_DB_POOL: Optional[asyncpg.Pool] = None


async def get_pool() -> asyncpg.Pool:
    global _DB_POOL
    if _DB_POOL is None:
        # Use environment variables with appropriate defaults
        host = os.getenv("POSTGRES_HOST", "localhost")
        port = int(os.getenv("POSTGRES_PORT", "5434"))
        
        # If running in Docker without explicit host, use 'db'
        if os.path.exists("/.dockerenv") and host == "localhost":
            host = "db"
            port = 5432

        # Always default to 'crypto_one' unless POSTGRES_DB is set
        db_name = os.getenv("POSTGRES_DB", "crypto_one")
        db_user = os.getenv("POSTGRES_USER", "crypto")
        db_password = os.getenv("POSTGRES_PASSWORD", "crypto")

        print(f"[DB] Connecting to pool: host={host} port={port} db={db_name} user={db_user}")
        
        _DB_POOL = await asyncpg.create_pool(
            host=host,
            port=port,
            user=db_user,
            password=db_password,
            database=db_name,
            min_size=1,
            max_size=5,  # Reduced to allow multiple processes
        )
    if _DB_POOL is None: # Should not happen if above logic is correct
        raise ConnectionError("Failed to create database pool.")
    return _DB_POOL


CREATE_SQL = """
CREATE TABLE IF NOT EXISTS raw_swaps(
 sig TEXT PRIMARY KEY,
 block_time TIMESTAMP,
 slot BIGINT,
 wallet TEXT,
 program TEXT,
 token_mint TEXT,
 token_delta NUMERIC,
 sol_delta NUMERIC,
 price_in_sol NUMERIC,
 side TEXT
);
CREATE TABLE IF NOT EXISTS matched_trades(
 id BIGSERIAL PRIMARY KEY,
 wallet TEXT,
 token_mint TEXT,
 buy_sig TEXT,
 sell_sig TEXT,
 buy_time TIMESTAMP,
 sell_time TIMESTAMP,
 roi_pct NUMERIC,
 roi_class SMALLINT
);
CREATE TABLE IF NOT EXISTS token_metrics_slow(
 token_mint TEXT,
 ts TIMESTAMP,
 price NUMERIC,
 liquidity NUMERIC,
 volume_m5 NUMERIC,
 rsi14 NUMERIC,
 trend5m NUMERIC,
 trend15m NUMERIC,
 macd_fast NUMERIC,
 macd_slow NUMERIC,
 macd_hist NUMERIC,
 buys_total BIGINT,
 buyers_total BIGINT,
 sellers_total BIGINT,
 holders BIGINT,
 top10_share NUMERIC,
 age_min NUMERIC,
 buys_per_min NUMERIC,
 buyer_sell_gap NUMERIC,
 buyers_total_log NUMERIC,
 holders_log NUMERIC,
 pair_age_log NUMERIC,
 PRIMARY KEY(token_mint, ts)
);
CREATE TABLE IF NOT EXISTS token_metrics_fast(
    token_mint TEXT,
    ts TIMESTAMP,
    price NUMERIC,
    volume_m5 NUMERIC, 
    trend5m NUMERIC,
    trend15m NUMERIC,
    rsi14 NUMERIC,
    macd_fast NUMERIC,
    macd_slow NUMERIC,
    macd_hist NUMERIC,
    buys_per_min NUMERIC,
    buyer_sell_gap NUMERIC,
 PRIMARY KEY(token_mint, ts)
);
"""


async def init_db() -> None:
    print("[DB] Initializing database schema...")
    pool = await get_pool()
    async with pool.acquire() as con:
        await con.execute(CREATE_SQL)
    print("[DB] Database schema initialized (or already exists).")

async def close_pool() -> None:
    global _DB_POOL
    if _DB_POOL:
        print("[DB] Closing database pool...")
        await _DB_POOL.close()
        _DB_POOL = None
        print("[DB] Database pool closed.")


if __name__ == "__main__":
    async def main():
        await init_db()
        # Example usage: 
        # pool = await get_pool()
        # async with pool.acquire() as conn:
        #     result = await conn.fetchval("SELECT 1")
        #     print(f"Test query result: {result}")
        await close_pool()
    asyncio.run(main()) 