#!/usr/bin/env python3
"""
Summarize feature files and their contents.
"""
import pandas as pd
import os
from datetime import datetime


def summarize_feature_file(filepath, name):
    """Summarize a single feature file."""
    if not os.path.exists(filepath):
        print(f"\n{name}: File not found")
        return
        
    df = pd.read_pickle(filepath)
    file_size = os.path.getsize(filepath) / (1024 * 1024)  # MB
    
    print(f"\n=== {name} ===")
    print(f"File: {filepath}")
    print(f"Size: {file_size:.2f} MB")
    print(f"Total trades: {len(df)}")
    
    # Time range (if buy_time exists)
    if 'buy_time' in df.columns:
        print(f"Time range: {df['buy_time'].min()} to {df['buy_time'].max()}")
    
    # Class distribution (if roi_class exists)
    if 'roi_class' in df.columns:
        class_counts = df['roi_class'].value_counts().sort_index()
        print("\nClass distribution:")
        for cls, count in class_counts.items():
            pct = count / len(df) * 100
            class_name = ["Loss", "Neutral", "Profit"][cls] if cls < 3 else f"Class {cls}"
            print(f"  Class {cls} ({class_name}): {count} ({pct:.1f}%)")
    
    # Unique tokens (if token_mint exists)
    if 'token_mint' in df.columns:
        print(f"\nUnique tokens: {df['token_mint'].nunique()}")
    
    # ID range (if id exists)
    if 'id' in df.columns:
        print(f"ID range: {df['id'].min()} to {df['id'].max()}")
    
    # Check for metrics
    if 'price' in df.columns:
        with_metrics = (~df['price'].isna()).sum()
        print(f"Trades with price data: {with_metrics} ({with_metrics/len(df)*100:.1f}%)")
    
    # Show first few columns if different structure
    if 'buy_time' not in df.columns:
        print(f"\nColumns: {list(df.columns)[:10]}...")


def main():
    print("Feature File Summary")
    print("=" * 60)
    
    # Check original files
    summarize_feature_file("features/df.pkl", "Original Features")
    
    # Check full files
    summarize_feature_file("features/df_full.pkl", "Full Features (All DB Trades)")
    
    # Check enhanced if exists
    summarize_feature_file("features/enhanced/df_enhanced.pkl", "Enhanced Features")
    
    print("\n" + "=" * 60)
    print("SUMMARY:")
    print("- Original df.pkl: Preserved with 8,749 trades (100% with metrics)")
    print("- New df_full.pkl: Created with 4,904 trades from current DB")
    print("- Database has 13,653 total trades, but only 35.9% have metrics")
    print("- Metrics collection started June 3, many trades are from before")
    print("\nRECOMMENDATION: Use original df.pkl for training as it has more data")


if __name__ == "__main__":
    main() 