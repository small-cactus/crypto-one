#!/usr/bin/env python3
"""Test database pool connectivity"""
import asyncio
import sys
import os
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from utils.db import get_pool

async def main():
    print("Testing database pool connectivity...")
    try:
        pool = await get_pool()
        print("✅ Pool created successfully")
        
        # Try to acquire a connection
        print("Acquiring connection...")
        async with pool.acquire() as conn:
            print("✅ Connection acquired")
            result = await conn.fetchval("SELECT 1")
            print(f"✅ Query result: {result}")
            
        print("✅ Connection released")
        
        # Check pool stats if available
        print(f"\nPool stats:")
        print(f"  Min size: {pool._minsize}")
        print(f"  Max size: {pool._maxsize}")
        print(f"  Current size: {pool._size}")
        print(f"  Free connections: {pool._freesize}")
        
    except Exception as e:
        print(f"❌ Error: {e}")
        import traceback
        traceback.print_exc()

if __name__ == "__main__":
    asyncio.run(main()) 