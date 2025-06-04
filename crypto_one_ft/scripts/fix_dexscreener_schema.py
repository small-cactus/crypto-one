#!/usr/bin/env python3
"""Fix missing sellers_total_log column in token_metrics_slow table"""
import asyncio
import sys
import os
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from utils.db import get_pool

async def main():
    pool = await get_pool()
    async with pool.acquire() as conn:
        # Add the missing column
        await conn.execute("""
            ALTER TABLE token_metrics_slow 
            ADD COLUMN IF NOT EXISTS sellers_total_log NUMERIC;
        """)
        
        print("✅ Added sellers_total_log column to token_metrics_slow table")

if __name__ == "__main__":
    asyncio.run(main()) 