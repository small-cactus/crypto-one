#!/usr/bin/env python3
"""Reset stuck items in DexScreener queue"""
import asyncio
import sys
import os
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from utils.db import get_pool

async def main():
    pool = await get_pool()
    async with pool.acquire() as conn:
        # Reset stuck items
        result = await conn.execute("""
            UPDATE dexscreener_queue 
            SET processing = FALSE 
            WHERE processing = TRUE AND processed = FALSE
        """)
        
        count = int(result.split()[-1])
        print(f"✅ Reset {count} stuck items in DexScreener queue")
        
        # Show current status
        pending = await conn.fetchval('SELECT COUNT(*) FROM dexscreener_queue WHERE processed = FALSE')
        print(f"📊 Total pending items: {pending}")

if __name__ == "__main__":
    asyncio.run(main()) 