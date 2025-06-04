#!/usr/bin/env python3

import asyncio
import sys
from utils.db import get_pool

async def check_database():
    print("Connecting to database...")
    pool = await get_pool()
    print("Connected to database.")
    
    async with pool.acquire() as con:
        # Check token_metrics_fast columns
        fields_fast = await con.fetch(
            "SELECT column_name FROM information_schema.columns WHERE table_name = 'token_metrics_fast'"
        )
        print("Fast metrics columns:")
        print("\n".join([r['column_name'] for r in fields_fast]))
        
        # Check token_metrics_slow columns
        fields_slow = await con.fetch(
            "SELECT column_name FROM information_schema.columns WHERE table_name = 'token_metrics_slow'"
        )
        print("\nSlow metrics columns:")
        print("\n".join([r['column_name'] for r in fields_slow]))
        
        # Check sample data for holders and top10_share
        print("\nSample data for token_metrics_slow (first 5 rows):")
        data_samples = await con.fetch("SELECT token_mint, holders, top10_share, holders_log FROM token_metrics_slow LIMIT 5")
        for row in data_samples:
            print(dict(row))
        
        # Check for non-null values in these fields
        holders_data = await con.fetch(
            "SELECT COUNT(*) as count FROM token_metrics_slow WHERE holders IS NOT NULL LIMIT 1"
        )
        top10_data = await con.fetch(
            "SELECT COUNT(*) as count FROM token_metrics_slow WHERE top10_share IS NOT NULL LIMIT 1"
        )
        
        print("\nCounts:")
        print(f"Records with non-null holders: {holders_data[0]['count'] if holders_data else 'None'}")
        print(f"Records with non-null top10_share: {top10_data[0]['count'] if top10_data else 'None'}")
        
        # Check source of trend5m and trend15m
        print("\nChecking source of trend5m and trend15m:")
        fast_metrics_sample = await con.fetch(
            "SELECT token_mint, trend5m, trend15m FROM token_metrics_fast WHERE trend5m IS NOT NULL AND trend15m IS NOT NULL LIMIT 5"
        )
        print("Sample trend data from token_metrics_fast:")
        for row in fast_metrics_sample:
            print(dict(row))

if __name__ == "__main__":
    asyncio.run(check_database()) 