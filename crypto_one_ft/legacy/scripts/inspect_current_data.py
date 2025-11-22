# crypto_one_ft/scripts/inspect_current_data.py
import asyncio
import asyncpg
import os
import sys
from datetime import datetime

# Add project root to sys.path
sys.path.append(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
from crypto_one_ft.utils.db import get_pool

async def get_table_stats(pool: asyncpg.Pool, table_name: str, time_column: str) -> None:
    async with pool.acquire() as conn:
        try:
            count = await conn.fetchval(f"SELECT COUNT(*) FROM {table_name}")
            min_ts = await conn.fetchval(f"SELECT MIN({time_column}) FROM {table_name}")
            max_ts = await conn.fetchval(f"SELECT MAX({time_column}) FROM {table_name}")
            
            print(f"\n--- Stats for {table_name} ---")
            print(f"Total rows: {count}")
            if min_ts:
                print(f"Min timestamp: {min_ts.strftime('%Y-%m-%d %H:%M:%S.%f') if isinstance(min_ts, datetime) else min_ts}")
            if max_ts:
                print(f"Max timestamp: {max_ts.strftime('%Y-%m-%d %H:%M:%S.%f') if isinstance(max_ts, datetime) else max_ts}")
        except Exception as e:
            print(f"Error getting stats for {table_name}: {e}")

async def get_detailed_raw_swaps(pool: asyncpg.Pool) -> None:
    async with pool.acquire() as conn:
        try:
            print("\n--- Detailed Raw Swaps (ordered by wallet, token_mint, block_time) ---")
            query = """
                SELECT sig, wallet, token_mint, side, block_time, price_in_sol
                FROM raw_swaps
                ORDER BY wallet, token_mint, block_time ASC;
            """
            rows = await conn.fetch(query)
            if not rows:
                print("No rows found in raw_swaps.")
                return

            print(f"Found {len(rows)} raw swaps.")
            print("Sig                                                              | Wallet                                     | Token Mint                                 | Side | Block Time                  | Price (SOL)")
            print("-------------------------------------------------------------------+--------------------------------------------+--------------------------------------------+------+-----------------------------+-------------")
            for row in rows:
                price_in_sol = row['price_in_sol'] if row['price_in_sol'] is not None else 0.0
                block_time_str = row['block_time'].strftime('%Y-%m-%d %H:%M:%S.%f') if row['block_time'] else 'N/A'

                print(f"{row['sig']:66} | {row['wallet']:42} | {row['token_mint']:42} | {row['side']:4} | {block_time_str:27} | {price_in_sol:11.8f}")
        
        except Exception as e:
            print(f"Error getting detailed raw_swaps: {e}")


async def get_unmatched_buys_stats(pool: asyncpg.Pool) -> None:
    async with pool.acquire() as conn:
        try:
            # Count unmatched buys
            unmatched_buys_count = await conn.fetchval("""
                SELECT COUNT(*)
                FROM raw_swaps rs
                LEFT JOIN matched_trades mt ON rs.sig = mt.buy_sig AND rs.token_mint = mt.token_mint
                WHERE rs.side = 'buy' AND mt.buy_sig IS NULL;
            """)
            print(f"\n--- Unmatched Buys Stats ---")
            print(f"Total unmatched buy transactions in raw_swaps: {unmatched_buys_count}")
        except Exception as e:
            print(f"Error getting unmatched buys stats: {e}")


async def main():
    pool = await get_pool()
    try:
        print(f"Getting stats at {datetime.now().strftime('%H:%M:%S')}")
        print("Connecting to database...")
        # Test connection by getting current time from DB
        async with pool.acquire() as conn:
            db_time = await conn.fetchval("SELECT NOW();")
        print(f"Connected to database. DB time: {db_time.strftime('%Y-%m-%d %H:%M:%S.%f')}")

        await get_table_stats(pool, "raw_swaps", "block_time")
        await get_table_stats(pool, "matched_trades", "buy_time")
        await get_unmatched_buys_stats(pool)
        await get_detailed_raw_swaps(pool) # Get detailed view

    except Exception as e:
        print(f"Error in get_stats: {e}")    
    finally:
        if pool:
            await pool.close()
            print("Connection closed in finally block of main inspect script")

if __name__ == "__main__":
    asyncio.run(main()) 