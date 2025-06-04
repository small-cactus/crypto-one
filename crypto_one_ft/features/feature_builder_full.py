# crypto_one_ft/features/feature_builder_full.py
import asyncio
import pandas as pd
import joblib
from sklearn.preprocessing import StandardScaler
import sys
import os
from datetime import datetime
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from utils.db import get_pool
import numpy as np
from typing import Optional

# Updated columns from fast and slow tables
FAST_COLS = [
    "price",
    "volume_m5",
    "trend5m",
    "trend15m",
    "rsi14",
    "macd_fast",
    "macd_slow",
    "macd_hist",
    "buys_per_min",
    "buyer_sell_gap",
]

SLOW_COLS = [
    "liquidity",
    "buyers_total",
    "sellers_total",
    "age_min",
    "buyers_total_log",
    "pair_age_log",
    "sellers_total_log",
]

NUM_COLS = FAST_COLS + SLOW_COLS


async def build(output_suffix: str = "_full"):
    """
    Build features for all trades in the database.
    
    Args:
        output_suffix: Suffix to add to output files (default: "_full")
                      This preserves the original files.
    """
    pool = await get_pool()
    
    # Query to join matched trades with both fast and slow token metrics at buy time
    query = """
    SELECT 
        mt.id,
        mt.wallet,
        mt.token_mint,
        mt.buy_sig,
        mt.sell_sig,
        mt.buy_time,
        mt.sell_time,
        mt.roi_pct,
        mt.roi_class,
        -- Fast metrics
        fast.price,
        fast.volume_m5,
        fast.rsi14,
        fast.trend5m,
        fast.trend15m,
        fast.macd_fast,
        fast.macd_slow,
        fast.macd_hist,
        fast.buys_per_min,
        fast.buyer_sell_gap,
        -- Slow metrics
        slow.liquidity,
        slow.buyers_total,
        slow.sellers_total,
        slow.age_min,
        slow.buyers_total_log,
        slow.pair_age_log,
        slow.sellers_total_log
    FROM matched_trades mt
    LEFT JOIN LATERAL (
        SELECT * FROM token_metrics_fast f
        WHERE f.token_mint = mt.token_mint 
          AND f.ts <= mt.buy_time
        ORDER BY f.ts DESC 
        LIMIT 1
    ) fast ON TRUE
    LEFT JOIN LATERAL (
        SELECT * FROM token_metrics_slow s
        WHERE s.token_mint = mt.token_mint 
          AND s.ts <= mt.buy_time
        ORDER BY s.ts DESC 
        LIMIT 1
    ) slow ON TRUE
    WHERE fast.price IS NOT NULL  -- Require at least fast metrics
    ORDER BY mt.buy_time DESC
    """
    
    try:
        print(f"Building features with suffix: {output_suffix}")
        print("Querying database for all matched trades...")
        
        async with pool.acquire() as con:
            # Get total count first
            total_count = await con.fetchval("SELECT COUNT(*) FROM matched_trades")
            print(f"Total trades in database: {total_count}")
            
            rows = await con.fetch(query)
        
        if not rows:
            print("No data found for feature building")
            return pd.DataFrame()
        
        # Convert to DataFrame
        df = pd.DataFrame([dict(row) for row in rows])
        print(f"Loaded {len(df)} matched trades with features (out of {total_count} total)")
        
        # Handle missing values in numeric columns
        for col in NUM_COLS:
            if col in df.columns:
                # Fill NaN with median for each column
                median_val = df[col].median()
                if pd.isna(median_val):
                    median_val = 0
                df[col] = df[col].fillna(median_val)
        
        # Create and fit scaler
        scaler = StandardScaler()
        
        # Only scale columns that exist
        existing_cols = [col for col in NUM_COLS if col in df.columns]
        if existing_cols:
            df[existing_cols] = scaler.fit_transform(df[existing_cols])
            
            # Save scaler with suffix
            scaler_file = f"features/scalers{output_suffix}.pkl"
            joblib.dump(scaler, scaler_file)
            print(f"Saved scaler to {scaler_file}")
        
        # Add categorical feature (token hash)
        df["token_hash"] = df["token_mint"].apply(lambda x: hash(x) % 32768)
        
        # Save processed dataframe with suffix
        df_file = f"features/df{output_suffix}.pkl"
        df.to_pickle(df_file)
        print(f"Saved feature dataframe to {df_file} with shape {df.shape}")
        
        # Print class distribution
        class_counts = df["roi_class"].value_counts().sort_index()
        print("\nClass distribution:")
        for cls, count in class_counts.items():
            pct = count / len(df) * 100
            class_name = ["Loss", "Neutral", "Profit"][cls]
            print(f"  Class {cls} ({class_name}): {count} ({pct:.1f}%)")
        
        # Print data quality stats
        print("\nData quality:")
        print(f"  Trades with fast metrics: {(~df['price'].isna()).sum()} ({(~df['price'].isna()).sum()/len(df)*100:.1f}%)")
        print(f"  Trades with slow metrics: {(~df['liquidity'].isna()).sum()} ({(~df['liquidity'].isna()).sum()/len(df)*100:.1f}%)")
        
        # Compare with original file if it exists
        original_file = "features/df.pkl"
        if os.path.exists(original_file):
            print(f"\nComparison with original {original_file}:")
            original_df = pd.read_pickle(original_file)
            print(f"  Original: {len(original_df)} trades")
            print(f"  New: {len(df)} trades")
            print(f"  Difference: {len(df) - len(original_df)} trades")
        
        return df
        
    except Exception as e:
        print(f"Error building features: {e}")
        raise


async def compare_features():
    """Compare the original and full feature files."""
    
    original_file = "features/df.pkl"
    full_file = "features/df_full.pkl"
    
    if not os.path.exists(original_file):
        print(f"Original file {original_file} not found!")
        return
        
    if not os.path.exists(full_file):
        print(f"Full file {full_file} not found! Run with default parameters first.")
        return
    
    print("Loading feature files for comparison...")
    df_original = pd.read_pickle(original_file)
    df_full = pd.read_pickle(full_file)
    
    print(f"\n=== Feature File Comparison ===")
    print(f"Original file: {len(df_original)} trades")
    print(f"Full file: {len(df_full)} trades")
    print(f"New trades added: {len(df_full) - len(df_original)}")
    
    # Check for overlap
    original_ids = set(df_original['id'].values)
    full_ids = set(df_full['id'].values)
    
    common_ids = original_ids & full_ids
    new_ids = full_ids - original_ids
    
    print(f"\nID Analysis:")
    print(f"  Common IDs: {len(common_ids)}")
    print(f"  New IDs in full: {len(new_ids)}")
    
    # Time range comparison
    print(f"\nTime ranges:")
    print(f"  Original: {df_original['buy_time'].min()} to {df_original['buy_time'].max()}")
    print(f"  Full: {df_full['buy_time'].min()} to {df_full['buy_time'].max()}")
    
    # Token comparison
    original_tokens = set(df_original['token_mint'].unique())
    full_tokens = set(df_full['token_mint'].unique())
    
    print(f"\nToken Analysis:")
    print(f"  Original unique tokens: {len(original_tokens)}")
    print(f"  Full unique tokens: {len(full_tokens)}")
    print(f"  New tokens: {len(full_tokens - original_tokens)}")


if __name__ == "__main__":
    import sys
    if len(sys.argv) > 1 and sys.argv[1] == "compare":
        asyncio.run(compare_features())
    else:
        # Default: build full features
        asyncio.run(build()) 