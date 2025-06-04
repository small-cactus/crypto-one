#!/usr/bin/env python3
"""
Restore metrics data from feature files to token_metrics_fast and token_metrics_slow tables.
This allows the feature builder to find all trades.
"""
import asyncio
import pandas as pd
import joblib
import sys
import os
from datetime import datetime

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from utils.db import get_pool


async def restore_metrics():
    """Restore metrics from feature files to metrics tables."""
    
    # Load feature file and scaler
    feature_file = "features/df.pkl"
    scaler_file = "features/scalers.pkl"
    
    if not os.path.exists(feature_file) or not os.path.exists(scaler_file):
        print("Feature files not found!")
        return
    
    print("Loading feature data...")
    df = pd.read_pickle(feature_file)
    scaler = joblib.load(scaler_file)
    
    # Columns to reverse scale
    FAST_COLS = [
        "price", "volume_m5", "trend5m", "trend15m", "rsi14",
        "macd_fast", "macd_slow", "macd_hist", "buys_per_min", "buyer_sell_gap"
    ]
    SLOW_COLS = [
        "liquidity", "buyers_total", "sellers_total", "age_min",
        "buyers_total_log", "pair_age_log", "sellers_total_log"
    ]
    NUM_COLS = FAST_COLS + SLOW_COLS
    
    # Reverse scaling
    existing_cols = [col for col in NUM_COLS if col in df.columns]
    if existing_cols:
        print(f"Reversing scaling for {len(existing_cols)} columns...")
        df[existing_cols] = scaler.inverse_transform(df[existing_cols])
    
    pool = await get_pool()
    
    async with pool.acquire() as con:
        # Check which trades need metrics
        print("\nChecking which trades need metrics...")
        
        # Get trades without metrics
        no_metrics = await con.fetch("""
            SELECT DISTINCT mt.id, mt.token_mint, mt.buy_time
            FROM matched_trades mt
            WHERE mt.id <= 8753  -- Only original feature trades
            AND NOT EXISTS (
                SELECT 1 FROM token_metrics_fast f
                WHERE f.token_mint = mt.token_mint 
                  AND f.ts <= mt.buy_time
            )
            ORDER BY mt.id
        """)
        
        print(f"Found {len(no_metrics)} trades without metrics")
        
        if len(no_metrics) == 0:
            print("All trades already have metrics!")
            return
        
        # Create a mapping of trade IDs to missing metrics
        missing_ids = {row['id'] for row in no_metrics}
        
        # Filter dataframe to only missing trades
        df_missing = df[df['id'].isin(missing_ids)]
        print(f"Will restore metrics for {len(df_missing)} trades")
        
        # Group by token to minimize inserts
        tokens_processed = 0
        fast_inserted = 0
        slow_inserted = 0
        
        for token_mint, group in df_missing.groupby('token_mint'):
            # Use the earliest buy_time for this token as the metrics timestamp
            # (since we don't have the exact metrics timestamp)
            metrics_ts = group['buy_time'].min()
            
            # Check if metrics already exist for this token/time
            existing_fast = await con.fetchval("""
                SELECT COUNT(*) FROM token_metrics_fast
                WHERE token_mint = $1 AND ts = $2
            """, token_mint, metrics_ts)
            
            if existing_fast == 0:
                # Get the first row for this token (they should all have same metrics)
                row = group.iloc[0]
                
                # Insert fast metrics
                try:
                    await con.execute("""
                        INSERT INTO token_metrics_fast 
                        (token_mint, ts, price, volume_m5, rsi14, trend5m, trend15m,
                         macd_fast, macd_slow, macd_hist, buys_per_min, buyer_sell_gap)
                        VALUES ($1, $2, $3, $4, $5, $6, $7, $8, $9, $10, $11, $12)
                    """, 
                        token_mint, metrics_ts,
                        float(row['price']) if pd.notna(row['price']) else None,
                        float(row['volume_m5']) if pd.notna(row['volume_m5']) else None,
                        float(row['rsi14']) if pd.notna(row['rsi14']) else None,
                        float(row['trend5m']) if pd.notna(row['trend5m']) else None,
                        float(row['trend15m']) if pd.notna(row['trend15m']) else None,
                        float(row['macd_fast']) if pd.notna(row['macd_fast']) else None,
                        float(row['macd_slow']) if pd.notna(row['macd_slow']) else None,
                        float(row['macd_hist']) if pd.notna(row['macd_hist']) else None,
                        float(row['buys_per_min']) if pd.notna(row['buys_per_min']) else None,
                        float(row['buyer_sell_gap']) if pd.notna(row['buyer_sell_gap']) else None
                    )
                    fast_inserted += 1
                except Exception as e:
                    print(f"Error inserting fast metrics for {token_mint}: {e}")
            
            # Check slow metrics
            existing_slow = await con.fetchval("""
                SELECT COUNT(*) FROM token_metrics_slow
                WHERE token_mint = $1 AND ts = $2
            """, token_mint, metrics_ts)
            
            if existing_slow == 0:
                # Insert slow metrics
                try:
                    await con.execute("""
                        INSERT INTO token_metrics_slow 
                        (token_mint, ts, liquidity, buyers_total, sellers_total, age_min,
                         buyers_total_log, pair_age_log, sellers_total_log)
                        VALUES ($1, $2, $3, $4, $5, $6, $7, $8, $9)
                    """, 
                        token_mint, metrics_ts,
                        float(row['liquidity']) if pd.notna(row['liquidity']) else None,
                        int(row['buyers_total']) if pd.notna(row['buyers_total']) else None,
                        int(row['sellers_total']) if pd.notna(row['sellers_total']) else None,
                        float(row['age_min']) if pd.notna(row['age_min']) else None,
                        float(row['buyers_total_log']) if pd.notna(row['buyers_total_log']) else None,
                        float(row['pair_age_log']) if pd.notna(row['pair_age_log']) else None,
                        float(row['sellers_total_log']) if pd.notna(row['sellers_total_log']) else None
                    )
                    slow_inserted += 1
                except Exception as e:
                    print(f"Error inserting slow metrics for {token_mint}: {e}")
            
            tokens_processed += 1
            if tokens_processed % 50 == 0:
                print(f"Processed {tokens_processed} tokens...")
        
        print(f"\nMetrics restoration complete!")
        print(f"Fast metrics inserted: {fast_inserted}")
        print(f"Slow metrics inserted: {slow_inserted}")
        
        # Verify the restoration
        print("\n=== Verification ===")
        
        # Check how many trades have metrics now
        trades_with_metrics = await con.fetchval("""
            SELECT COUNT(DISTINCT mt.id)
            FROM matched_trades mt
            WHERE mt.id <= 8753
            AND EXISTS (
                SELECT 1 FROM token_metrics_fast f
                WHERE f.token_mint = mt.token_mint 
                  AND f.ts <= mt.buy_time
            )
        """)
        print(f"Trades (ID <= 8753) with metrics after restoration: {trades_with_metrics}/8753")
        
        # Check total metrics count
        fast_count = await con.fetchval("SELECT COUNT(*) FROM token_metrics_fast")
        slow_count = await con.fetchval("SELECT COUNT(*) FROM token_metrics_slow")
        print(f"Total fast metrics records: {fast_count}")
        print(f"Total slow metrics records: {slow_count}")


if __name__ == "__main__":
    asyncio.run(restore_metrics()) 