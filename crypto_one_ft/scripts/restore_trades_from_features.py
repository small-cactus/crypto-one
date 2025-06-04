#!/usr/bin/env python3
"""
Restore matched trades from saved feature files back into the database.
This recovers data that may have been wiped from the DB but exists in the built features.
"""
import asyncio
import pandas as pd
import joblib
import sys
import os
from datetime import datetime
from typing import List, Dict, Any

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from utils.db import get_pool

# Columns that were scaled and need to be reversed
NUM_COLS = [
    "price", "volume_m5", "trend5m", "trend15m", "rsi14",
    "macd_fast", "macd_slow", "macd_hist", "buys_per_min", "buyer_sell_gap",
    "liquidity", "buyers_total", "sellers_total", "age_min",
    "buyers_total_log", "pair_age_log", "sellers_total_log"
]


async def restore_trades_from_features():
    """Restore matched trades from feature files back to database."""
    
    # Check if feature files exist
    feature_file = "features/df.pkl"
    scaler_file = "features/scalers.pkl"
    
    if not os.path.exists(feature_file):
        print(f"Feature file {feature_file} not found!")
        return
    
    if not os.path.exists(scaler_file):
        print(f"Scaler file {scaler_file} not found!")
        return
    
    print("Loading feature data...")
    df = pd.read_pickle(feature_file)
    scaler = joblib.load(scaler_file)
    
    print(f"Loaded {len(df)} trades from features")
    
    # Reverse the scaling for numeric columns
    existing_num_cols = [col for col in NUM_COLS if col in df.columns]
    if existing_num_cols:
        print(f"Reversing scaling for {len(existing_num_cols)} numeric columns...")
        df[existing_num_cols] = scaler.inverse_transform(df[existing_num_cols])
    
    # Get database connection
    pool = await get_pool()
    
    async with pool.acquire() as con:
        # Check how many trades already exist
        existing_count = await con.fetchval("SELECT COUNT(*) FROM matched_trades")
        print(f"Current matched_trades count: {existing_count}")
        
        # Get existing trade IDs to avoid duplicates
        existing_ids = await con.fetch("SELECT id FROM matched_trades")
        existing_id_set = {row['id'] for row in existing_ids}
        
        # Filter to only new trades
        new_trades = df[~df['id'].isin(existing_id_set)]
        print(f"Found {len(new_trades)} trades to restore")
        
        if len(new_trades) == 0:
            print("No new trades to restore")
            return
        
        # Prepare data for insertion
        restored_count = 0
        batch_size = 1000
        
        for i in range(0, len(new_trades), batch_size):
            batch = new_trades.iloc[i:i+batch_size]
            
            # Prepare values for insertion
            values = []
            for _, row in batch.iterrows():
                values.append((
                    row['id'],
                    row['wallet'],
                    row['token_mint'],
                    row['buy_sig'],
                    row['sell_sig'],
                    row['buy_time'],
                    row['sell_time'],
                    float(row['roi_pct']),
                    int(row['roi_class'])
                ))
            
            # Insert batch
            try:
                await con.executemany("""
                    INSERT INTO matched_trades 
                    (id, wallet, token_mint, buy_sig, sell_sig, buy_time, sell_time, roi_pct, roi_class)
                    VALUES ($1, $2, $3, $4, $5, $6, $7, $8, $9)
                    ON CONFLICT (id) DO NOTHING
                """, values)
                
                restored_count += len(values)
                print(f"Restored {restored_count}/{len(new_trades)} trades...")
                
            except Exception as e:
                print(f"Error inserting batch: {e}")
                continue
        
        # Final count
        final_count = await con.fetchval("SELECT COUNT(*) FROM matched_trades")
        print(f"\nRestoration complete!")
        print(f"Matched trades before: {existing_count}")
        print(f"Matched trades after: {final_count}")
        print(f"Trades restored: {final_count - existing_count}")
        
        # Show sample of restored data
        if final_count > existing_count:
            print("\nSample of restored trades:")
            sample = await con.fetch("""
                SELECT id, token_mint, buy_time, sell_time, roi_pct, roi_class
                FROM matched_trades
                ORDER BY buy_time DESC
                LIMIT 5
            """)
            for row in sample:
                print(f"  ID: {row['id']}, Token: {row['token_mint'][:8]}..., "
                      f"ROI: {row['roi_pct']:.2f}%, Class: {row['roi_class']}")
        
        # Note about metrics
        print("\nNOTE: This only restores the matched_trades table.")
        print("Token metrics (fast/slow) cannot be fully restored as only snapshots at buy time were saved.")
        print("The restored metric values are available in the DataFrame but would need special handling to reinsert.")


async def show_available_metrics():
    """Show what metric data is available in the features for potential restoration."""
    
    feature_file = "features/df.pkl"
    scaler_file = "features/scalers.pkl"
    
    if not os.path.exists(feature_file):
        print(f"Feature file {feature_file} not found!")
        return
        
    print("\nAnalyzing available metric data in features...")
    df = pd.read_pickle(feature_file)
    
    # Check which metric columns have data
    metric_cols = {
        'Fast metrics': [
            'price', 'volume_m5', 'rsi14', 'trend5m', 'trend15m',
            'macd_fast', 'macd_slow', 'macd_hist', 'buys_per_min', 'buyer_sell_gap'
        ],
        'Slow metrics': [
            'liquidity', 'buyers_total', 'sellers_total', 'age_min',
            'buyers_total_log', 'pair_age_log', 'sellers_total_log'
        ]
    }
    
    for metric_type, cols in metric_cols.items():
        print(f"\n{metric_type}:")
        for col in cols:
            if col in df.columns:
                non_null = df[col].notna().sum()
                pct = non_null / len(df) * 100
                print(f"  {col}: {non_null}/{len(df)} ({pct:.1f}%) have data")
            else:
                print(f"  {col}: NOT IN DATAFRAME")
    
    # Show unique tokens with metrics
    tokens_with_data = df[df['price'].notna()]['token_mint'].nunique()
    print(f"\nUnique tokens with metric data: {tokens_with_data}")
    
    # Show time range
    print(f"\nTime range of trades:")
    print(f"  Earliest buy: {df['buy_time'].min()}")
    print(f"  Latest buy: {df['buy_time'].max()}")


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "metrics":
        asyncio.run(show_available_metrics())
    else:
        asyncio.run(restore_trades_from_features()) 