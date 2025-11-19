#!/usr/bin/env python3
"""
INVESTIGATE RETURN CALCULATION ISSUES
The return values are clearly wrong - let's understand what they actually represent
"""

import pandas as pd
import numpy as np

def main():
    print("=== INVESTIGATING RETURN CALCULATION ISSUES ===\n")
    
    # Load metadata
    metadata = pd.read_parquet('model_metadata.parquet')
    print(f"Loaded {len(metadata)} sequences")
    
    print("\n1. EXAMINING EXTREME VALUES")
    print("-" * 40)
    
    # Look at some extreme examples
    return_cols = ['return_1m', 'return_5m', 'return_10m', 'return_15m', 'return_25m']
    
    for col in return_cols:
        values = metadata[col].values
        
        # Find extreme values
        max_idx = np.argmax(values)
        min_idx = np.argmin(values) 
        
        print(f"\n{col}:")
        print(f"  Max value: {values[max_idx]:,.2f} (sequence {max_idx})")
        print(f"  Min value: {values[min_idx]:,.2f} (sequence {min_idx})")
        print(f"  Mean: {values.mean():,.2f}")
        print(f"  Median: {np.median(values):,.2f}")
        print(f"  90th percentile: {np.percentile(values, 90):,.2f}")
        print(f"  99th percentile: {np.percentile(values, 99):,.2f}")
    
    print("\n2. EXAMINING SPECIFIC EXTREME EXAMPLES")
    print("-" * 40)
    
    # Look at the sequence with the highest 5m return
    max_5m_idx = np.argmax(metadata['return_5m'].values)
    extreme_row = metadata.iloc[max_5m_idx]
    
    print(f"Sequence with highest 5m return (index {max_5m_idx}):")
    print(f"  Mint: {extreme_row['mint']}")
    print(f"  Timestamp: {extreme_row['timestamp']}")
    print(f"  Liquidity: {extreme_row['liquidity']:,.2f}")
    print(f"  Return 1m: {extreme_row['return_1m']:,.2f}")
    print(f"  Return 5m: {extreme_row['return_5m']:,.2f}")
    print(f"  Return 10m: {extreme_row['return_10m']:,.2f}")
    print(f"  Return 15m: {extreme_row['return_15m']:,.2f}")
    print(f"  Return 25m: {extreme_row['return_25m']:,.2f}")
    
    # Check if these might be percentages stored as decimals
    print("\n3. CHECKING IF RETURNS ARE FORMATTED INCORRECTLY")
    print("-" * 40)
    
    # Sample some normal-looking returns
    return_5m = metadata['return_5m'].values
    reasonable_mask = (return_5m > -50) & (return_5m < 50) & (return_5m != 0)
    reasonable_returns = return_5m[reasonable_mask]
    
    if len(reasonable_returns) > 0:
        print(f"'Reasonable' 5m returns (between -50 and +50):")
        print(f"  Count: {len(reasonable_returns)}")
        print(f"  Sample values: {reasonable_returns[:10]}")
        print(f"  Mean: {reasonable_returns.mean():.4f}")
        print(f"  These might be percentage returns stored as decimals")
    
    print("\n4. DISTRIBUTION ANALYSIS")
    print("-" * 40)
    
    # Look at distribution of returns
    for col in ['return_1m', 'return_5m']:
        values = metadata[col].values
        non_zero = values[values != 0]
        
        print(f"\n{col} distribution:")
        print(f"  Values between -1 and 1: {np.sum((values >= -1) & (values <= 1))} ({100*np.sum((values >= -1) & (values <= 1))/len(values):.1f}%)")
        print(f"  Values between -10 and 10: {np.sum((values >= -10) & (values <= 10))} ({100*np.sum((values >= -10) & (values <= 10))/len(values):.1f}%)")
        print(f"  Values between -100 and 100: {np.sum((values >= -100) & (values <= 100))} ({100*np.sum((values >= -100) & (values <= 100))/len(values):.1f}%)")
        print(f"  Values > 1000: {np.sum(values > 1000)} ({100*np.sum(values > 1000)/len(values):.1f}%)")
    
    print("\n5. TOKEN ANALYSIS")
    print("-" * 40)
    
    # Check if certain tokens are causing the extreme values
    token_stats = []
    
    for mint in metadata['mint'].unique()[:10]:  # Just first 10 tokens
        token_data = metadata[metadata['mint'] == mint]
        
        stats = {
            'mint': mint[:20] + '...' if len(mint) > 20 else mint,
            'sequences': len(token_data),
            'avg_5m_return': token_data['return_5m'].mean(),
            'max_5m_return': token_data['return_5m'].max(),
            'liquidity': token_data['liquidity'].mean()
        }
        token_stats.append(stats)
    
    # Sort by average return
    token_stats.sort(key=lambda x: x['avg_5m_return'], reverse=True)
    
    print("Token performance (top 10 by avg 5m return):")
    for stats in token_stats[:10]:
        print(f"  {stats['mint']}: {stats['sequences']} seqs, "
              f"avg return: {stats['avg_5m_return']:,.1f}, "
              f"max return: {stats['max_5m_return']:,.1f}, "
              f"liquidity: {stats['liquidity']:,.0f}")
    
    print("\n=== CONCLUSIONS ===")
    print("The return values appear to be calculated incorrectly.")
    print("They may be:")
    print("1. Percentage changes multiplied by 10,000 instead of 100")
    print("2. Raw price ratios instead of percentage changes") 
    print("3. Cumulative returns instead of period returns")
    print("4. Including decimal/precision errors")
    print("\nWithout proper returns, model evaluation is meaningless.")

if __name__ == "__main__":
    main()