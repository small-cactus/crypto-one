#!/usr/bin/env python3
"""
Fix trade restoration by handling ID collisions properly.
The issue: Same IDs are being used for different trades in features vs database.
"""
import asyncio
import pandas as pd
import joblib
import sys
import os
from datetime import datetime
from typing import Optional

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from utils.db import get_pool


async def fix_restoration(mode: str = "analyze"):
    """
    Fix trade restoration with proper ID handling.
    
    Modes:
    - analyze: Show the problem
    - clear_and_restore: Clear DB and restore from features
    - merge_with_new_ids: Keep both sets with new IDs for features
    """
    
    # Load feature file
    feature_file = "features/df.pkl"
    scaler_file = "features/scalers.pkl"
    
    if not os.path.exists(feature_file):
        print(f"Feature file {feature_file} not found!")
        return
    
    print("Loading feature data...")
    df_features = pd.read_pickle(feature_file)
    scaler = joblib.load(scaler_file)
    
    # Reverse scaling
    NUM_COLS = [
        "price", "volume_m5", "trend5m", "trend15m", "rsi14",
        "macd_fast", "macd_slow", "macd_hist", "buys_per_min", "buyer_sell_gap",
        "liquidity", "buyers_total", "sellers_total", "age_min",
        "buyers_total_log", "pair_age_log", "sellers_total_log"
    ]
    existing_num_cols = [col for col in NUM_COLS if col in df_features.columns]
    if existing_num_cols:
        df_features[existing_num_cols] = scaler.inverse_transform(df_features[existing_num_cols])
    
    pool = await get_pool()
    
    if mode == "analyze":
        async with pool.acquire() as con:
            # Check for ID collisions by comparing actual data
            print("\n=== Checking for ID Collisions ===")
            
            collisions = 0
            sample_collisions = []
            
            for idx, feat_row in df_features.iterrows():
                db_row = await con.fetchrow("""
                    SELECT * FROM matched_trades WHERE id = $1
                """, feat_row['id'])
                
                if db_row:
                    # Check if it's the same trade or different
                    if (db_row['token_mint'] != feat_row['token_mint'] or 
                        db_row['buy_sig'] != feat_row['buy_sig']):
                        collisions += 1
                        if len(sample_collisions) < 5:
                            sample_collisions.append({
                                'id': feat_row['id'],
                                'feat_token': feat_row['token_mint'][:8],
                                'db_token': db_row['token_mint'][:8],
                                'feat_time': feat_row['buy_time'],
                                'db_time': db_row['buy_time']
                            })
                
                if idx % 1000 == 0:
                    print(f"Checked {idx}/{len(df_features)} trades...")
            
            print(f"\nFound {collisions} ID collisions out of {len(df_features)} trades")
            print(f"Collision rate: {collisions/len(df_features)*100:.1f}%")
            
            if sample_collisions:
                print("\nSample collisions:")
                for col in sample_collisions:
                    print(f"  ID {col['id']}: {col['feat_token']}... ({col['feat_time']}) vs "
                          f"{col['db_token']}... ({col['db_time']})")
    
    elif mode == "clear_and_restore":
        print("\n⚠️  WARNING: This will DELETE all current trades and restore from features!")
        print("Press Ctrl+C to cancel, or wait 5 seconds to continue...")
        await asyncio.sleep(5)
        
        async with pool.acquire() as con:
            # Clear the table
            await con.execute("DELETE FROM matched_trades")
            print("Cleared matched_trades table")
            
            # Restore all from features
            batch_size = 1000
            for i in range(0, len(df_features), batch_size):
                batch = df_features.iloc[i:i+batch_size]
                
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
                
                await con.executemany("""
                    INSERT INTO matched_trades 
                    (id, wallet, token_mint, buy_sig, sell_sig, buy_time, sell_time, roi_pct, roi_class)
                    VALUES ($1, $2, $3, $4, $5, $6, $7, $8, $9)
                """, values)
                
                print(f"Restored {min(i+batch_size, len(df_features))}/{len(df_features)} trades...")
            
            final_count = await con.fetchval("SELECT COUNT(*) FROM matched_trades")
            print(f"\nRestoration complete! Total trades: {final_count}")
    
    elif mode == "merge_with_new_ids":
        async with pool.acquire() as con:
            # Get all existing trades to check for duplicates
            print("Loading existing trades to check for duplicates...")
            existing_trades = await con.fetch("""
                SELECT wallet, token_mint, buy_sig, sell_sig
                FROM matched_trades
            """)
            
            # Create a set of existing trade signatures
            existing_sigs = {
                (row['wallet'], row['token_mint'], row['buy_sig'], row['sell_sig'])
                for row in existing_trades
            }
            print(f"Found {len(existing_sigs)} unique existing trades")
            
            # Get max ID from database
            max_db_id = await con.fetchval("SELECT MAX(id) FROM matched_trades")
            print(f"Current max ID in database: {max_db_id}")
            
            # Filter out exact duplicates from features
            unique_features = []
            duplicates = 0
            
            for _, row in df_features.iterrows():
                trade_sig = (row['wallet'], row['token_mint'], row['buy_sig'], row['sell_sig'])
                if trade_sig not in existing_sigs:
                    unique_features.append(row)
                else:
                    duplicates += 1
            
            print(f"\nFound {duplicates} exact duplicate trades in features")
            print(f"Will insert {len(unique_features)} unique trades")
            
            if len(unique_features) == 0:
                print("No new unique trades to insert!")
                return
            
            # Assign new IDs to unique feature trades
            current_id = max_db_id + 1
            
            # Insert unique trades with new IDs
            batch_size = 1000
            inserted = 0
            
            for i in range(0, len(unique_features), batch_size):
                batch = unique_features[i:i+batch_size]
                
                values = []
                for row in batch:
                    values.append((
                        current_id,
                        row['wallet'],
                        row['token_mint'],
                        row['buy_sig'],
                        row['sell_sig'],
                        row['buy_time'],
                        row['sell_time'],
                        float(row['roi_pct']),
                        int(row['roi_class'])
                    ))
                    current_id += 1
                
                await con.executemany("""
                    INSERT INTO matched_trades 
                    (id, wallet, token_mint, buy_sig, sell_sig, buy_time, sell_time, roi_pct, roi_class)
                    VALUES ($1, $2, $3, $4, $5, $6, $7, $8, $9)
                """, values)
                
                inserted += len(values)
                print(f"Inserted {inserted}/{len(unique_features)} unique trades...")
            
            final_count = await con.fetchval("SELECT COUNT(*) FROM matched_trades")
            print(f"\nMerge complete! Total trades: {final_count}")
            print(f"Started with: {len(existing_sigs)} trades")
            print(f"Added: {len(unique_features)} unique trades")
            print(f"Skipped: {duplicates} duplicate trades")
            print(f"Final count: {final_count} trades")


if __name__ == "__main__":
    import sys
    mode = sys.argv[1] if len(sys.argv) > 1 else "analyze"
    
    if mode not in ["analyze", "clear_and_restore", "merge_with_new_ids"]:
        print("Usage: python fix_trade_restoration.py [analyze|clear_and_restore|merge_with_new_ids]")
        sys.exit(1)
    
    asyncio.run(fix_restoration(mode)) 