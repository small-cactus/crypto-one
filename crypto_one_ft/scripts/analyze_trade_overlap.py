#!/usr/bin/env python3
"""
Analyze the overlap between trades in the database and feature files.
This helps understand why restoration numbers don't match expectations.
"""
import asyncio
import pandas as pd
import joblib
import sys
import os
from datetime import datetime

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from utils.db import get_pool


async def analyze_overlap():
    """Analyze overlap between DB trades and feature file trades."""
    
    # Load feature file
    feature_file = "features/df.pkl"
    if not os.path.exists(feature_file):
        print(f"Feature file {feature_file} not found!")
        return
    
    print("Loading feature data...")
    df_features = pd.read_pickle(feature_file)
    print(f"Feature file contains {len(df_features)} trades")
    
    # Get database trades
    pool = await get_pool()
    async with pool.acquire() as con:
        print("\nQuerying database trades...")
        rows = await con.fetch("""
            SELECT id, wallet, token_mint, buy_sig, sell_sig, 
                   buy_time, sell_time, roi_pct, roi_class
            FROM matched_trades
            ORDER BY id
        """)
        
        db_count = len(rows)
        print(f"Database contains {db_count} trades")
        
        if db_count == 0:
            print("\nDatabase is empty! All feature trades can be restored.")
            return
        
        # Convert to DataFrame for analysis
        df_db = pd.DataFrame([dict(row) for row in rows])
        
        # Analyze ID overlap
        feature_ids = set(df_features['id'].values)
        db_ids = set(df_db['id'].values)
        
        common_ids = feature_ids & db_ids
        feature_only_ids = feature_ids - db_ids
        db_only_ids = db_ids - feature_ids
        
        print(f"\n=== ID Analysis ===")
        print(f"Feature file IDs: {len(feature_ids)}")
        print(f"Database IDs: {len(db_ids)}")
        print(f"Common IDs: {len(common_ids)} ({len(common_ids)/len(feature_ids)*100:.1f}% of features)")
        print(f"Feature-only IDs: {len(feature_only_ids)}")
        print(f"Database-only IDs: {len(db_only_ids)}")
        
        # Check if common IDs have matching data
        if common_ids:
            print(f"\n=== Data Consistency Check (sampling 5 common trades) ===")
            sample_ids = list(common_ids)[:5]
            
            for trade_id in sample_ids:
                feat_row = df_features[df_features['id'] == trade_id].iloc[0]
                db_row = df_db[df_db['id'] == trade_id].iloc[0]
                
                print(f"\nTrade ID {trade_id}:")
                print(f"  Token: {feat_row['token_mint'][:8]}... (feature) vs {db_row['token_mint'][:8]}... (db)")
                print(f"  ROI: {feat_row['roi_pct']:.2f}% (feature) vs {db_row['roi_pct']:.2f}% (db)")
                print(f"  Match: {feat_row['token_mint'] == db_row['token_mint'] and abs(feat_row['roi_pct'] - db_row['roi_pct']) < 0.01}")
        
        # Time range analysis
        print(f"\n=== Time Range Analysis ===")
        print(f"Feature file time range:")
        print(f"  Earliest: {df_features['buy_time'].min()}")
        print(f"  Latest: {df_features['buy_time'].max()}")
        print(f"Database time range:")
        print(f"  Earliest: {df_db['buy_time'].min()}")
        print(f"  Latest: {df_db['buy_time'].max()}")
        
        # Token analysis
        feature_tokens = set(df_features['token_mint'].unique())
        db_tokens = set(df_db['token_mint'].unique())
        common_tokens = feature_tokens & db_tokens
        
        print(f"\n=== Token Analysis ===")
        print(f"Unique tokens in features: {len(feature_tokens)}")
        print(f"Unique tokens in database: {len(db_tokens)}")
        print(f"Common tokens: {len(common_tokens)}")
        
        # Restoration potential
        print(f"\n=== Restoration Summary ===")
        print(f"Trades that can be restored: {len(feature_only_ids)}")
        print(f"Trades already in DB: {len(common_ids)}")
        print(f"Expected DB size after restoration: {db_count + len(feature_only_ids)}")
        
        # Show why the numbers might not add up
        if len(common_ids) > 0:
            overlap_pct = len(common_ids) / len(feature_ids) * 100
            print(f"\n⚠️  {overlap_pct:.1f}% of feature trades already exist in the database!")
            print("This explains why restoration doesn't add 8,749 trades.")
            
        # Additional insights
        if db_only_ids:
            print(f"\n📊 Database has {len(db_only_ids)} trades not in the feature file.")
            print("These are likely new trades collected after features were built.")
            
            # Show some examples
            print("\nSample of DB-only trades:")
            db_only_sample = df_db[df_db['id'].isin(list(db_only_ids)[:5])]
            for _, row in db_only_sample.iterrows():
                print(f"  ID: {row['id']}, Token: {row['token_mint'][:8]}..., "
                      f"Buy time: {row['buy_time']}, ROI: {row['roi_pct']:.2f}%")


async def suggest_actions():
    """Suggest actions based on the overlap analysis."""
    
    print("\n" + "="*60)
    print("SUGGESTED ACTIONS:")
    print("="*60)
    
    print("\n1. If you want to restore ONLY missing trades:")
    print("   - The current restore script is working correctly")
    print("   - It only adds trades that don't exist in the DB")
    
    print("\n2. If you want to REPLACE all trades with feature file data:")
    print("   - Clear the matched_trades table first")
    print("   - Then run the restore script")
    print("   - Command: DELETE FROM matched_trades;")
    
    print("\n3. If you want to keep DB-only trades AND add feature trades:")
    print("   - Current approach is correct")
    print("   - This preserves newer trades not in features")
    
    print("\n4. To rebuild features with ALL current data:")
    print("   - Run the feature builder again")
    print("   - This will include all trades currently in DB")


if __name__ == "__main__":
    asyncio.run(analyze_overlap())
    asyncio.run(suggest_actions()) 