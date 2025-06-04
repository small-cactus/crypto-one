import asyncio
import asyncpg
import os
import sys
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from utils.db import get_pool
from datetime import datetime, timedelta

async def check_swaps():
    try:
        # Use the project's get_pool function
        pool = await get_pool()
        
        print("Database pool acquired successfully.")
        
        async with pool.acquire() as con:
            print("Database connection acquired.")
            
            # Current time and 5 minutes ago
            current_time = datetime.now()
            five_minutes_ago = current_time - timedelta(minutes=5)
            
            print(f"Current time: {current_time}")
            print(f"5 minutes ago: {five_minutes_ago}")
            
            # Detailed swap query investigation
            print("\n[DETAILED QUERY] Investigating swap retrieval:")
            
            # Total swaps in the last 5 minutes
            total_swaps_5m = await con.fetchval("""
                SELECT COUNT(*) 
                FROM raw_swaps 
                WHERE block_time > $1
                AND token_mint IS NOT NULL
                AND token_mint != ''
            """, five_minutes_ago)
            print(f"Total swaps in last 5 minutes: {total_swaps_5m}")
            
            # Detailed swap retrieval
            swaps_5m = await con.fetch("""
                SELECT 
                    token_mint, 
                    block_time, 
                    price_in_sol, 
                    sol_delta, 
                    side,
                    sig  -- Add signature for unique identification
                FROM raw_swaps 
                WHERE block_time > $1
                AND token_mint IS NOT NULL
                AND token_mint != ''
                ORDER BY block_time ASC
                LIMIT 1000
            """, five_minutes_ago)
            
            print(f"\nDetailed swaps in last 5 minutes:")
            for swap in swaps_5m:
                print(f"  Mint: {swap['token_mint'][:16]}...")
                print(f"    Block Time: {swap['block_time']}")
                print(f"    Price: {swap['price_in_sol']}")
                print(f"    SOL Delta: {swap['sol_delta']}")
                print(f"    Side: {swap['side']}")
                print(f"    Signature: {swap['sig'][:16]}...")
                print("  ---")
            
            # Investigate timestamp conversion
            print("\n[TIMESTAMP INVESTIGATION]")
            sample_swap = await con.fetchrow("""
                SELECT 
                    token_mint, 
                    block_time, 
                    EXTRACT(EPOCH FROM block_time) as block_time_epoch,
                    CURRENT_TIMESTAMP as current_db_time
                FROM raw_swaps 
                WHERE block_time > $1
                LIMIT 1
            """, five_minutes_ago)
            
            if sample_swap:
                print("Sample Swap Timestamp Details:")
                print(f"  Token Mint: {sample_swap['token_mint']}")
                print(f"  Block Time: {sample_swap['block_time']}")
                print(f"  Block Time (Epoch): {sample_swap['block_time_epoch']}")
                print(f"  Current DB Time: {sample_swap['current_db_time']}")
    
    except Exception as e:
        print(f"Error occurred: {e}")
        import traceback
        traceback.print_exc()

if __name__ == "__main__":
    asyncio.run(check_swaps()) 