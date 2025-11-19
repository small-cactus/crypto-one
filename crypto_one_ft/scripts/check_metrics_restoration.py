#!/usr/bin/env python3
"""
Check if restored trades have metrics in the metrics tables.
"""
import asyncio
import pandas as pd
import sys
import os

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from utils.db import get_pool


async def check_metrics_for_restored_trades():
    pool = await get_pool()
    
    # Load original feature file to see what trades had metrics
    feature_file = "features/df.pkl"
    if os.path.exists(feature_file):
        df_features = pd.read_pickle(feature_file)
        print(f"Original feature file has {len(df_features)} trades")
        
        # Get a sample of trade IDs from features
        sample_ids = df_features['id'].head(10).tolist()
        print(f"\nChecking sample trade IDs: {sample_ids}")
    else:
        print("Original feature file not found!")
        return
    
    async with pool.acquire() as con:
        # Check if these trades exist in matched_trades
        for trade_id in sample_ids:
            # Check matched_trades
            trade = await con.fetchrow("""
                SELECT id, token_mint, buy_time 
                FROM matched_trades 
                WHERE id = $1
            """, trade_id)
            
            if trade:
                print(f"\nTrade {trade_id}:")
                print(f"  Token: {trade['token_mint'][:8]}...")
                print(f"  Buy time: {trade['buy_time']}")
                
                # Check fast metrics
                fast_metrics = await con.fetchrow("""
                    SELECT COUNT(*) as count
                    FROM token_metrics_fast
                    WHERE token_mint = $1 AND ts <= $2
                """, trade['token_mint'], trade['buy_time'])
                print(f"  Fast metrics records: {fast_metrics['count']}")
                
                # Check slow metrics
                slow_metrics = await con.fetchrow("""
                    SELECT COUNT(*) as count
                    FROM token_metrics_slow
                    WHERE token_mint = $1 AND ts <= $2
                """, trade['token_mint'], trade['buy_time'])
                print(f"  Slow metrics records: {slow_metrics['count']}")
            else:
                print(f"\nTrade {trade_id}: NOT FOUND in matched_trades")
        
        # Overall statistics
        print("\n=== Overall Statistics ===")
        
        # Count trades in feature IDs that exist in DB
        feature_ids = df_features['id'].tolist()
        placeholders = ','.join(['$' + str(i+1) for i in range(len(feature_ids))])
        
        if len(feature_ids) <= 1000:  # PostgreSQL has limits on parameters
            trades_found = await con.fetchval(f"""
                SELECT COUNT(*) FROM matched_trades 
                WHERE id IN ({placeholders})
            """, *feature_ids[:1000])
            print(f"Trades from features found in DB: {trades_found}/1000 (first 1000)")
        
        # Check how many have metrics
        trades_with_metrics = await con.fetchval("""
            SELECT COUNT(DISTINCT mt.id)
            FROM matched_trades mt
            WHERE mt.id <= 8753  -- Original feature file max ID
            AND EXISTS (
                SELECT 1 FROM token_metrics_fast f
                WHERE f.token_mint = mt.token_mint 
                  AND f.ts <= mt.buy_time
            )
        """)
        print(f"Original trades (ID <= 8753) with metrics: {trades_with_metrics}")


if __name__ == "__main__":
    asyncio.run(check_metrics_for_restored_trades()) 