#!/usr/bin/env python3
"""
Simple Realistic Performance Analysis
Focus on the actual returns without complex model inference
"""

import pandas as pd
import numpy as np
from scipy import stats

def analyze_realistic_performance():
    """Analyze realistic performance without model inference"""
    print("=" * 80)
    print("CRYPTO MODEL REALISTIC PERFORMANCE ANALYSIS")
    print("=" * 80)
    
    # Load actual returns data
    metadata = pd.read_parquet('model_metadata.parquet')
    print(f"Total sequences: {len(metadata):,}")
    
    return_cols = ['return_1m', 'return_5m', 'return_10m', 'return_15m', 'return_25m']
    
    print("\n" + "=" * 50)
    print("RAW DATA ANALYSIS")
    print("=" * 50)
    
    for col in return_cols:
        values = metadata[col].dropna()
        print(f"\n{col.upper()}:")
        print(f"  Count: {len(values):,}")
        print(f"  Mean: {values.mean():.4f}%")
        print(f"  Median: {values.median():.4f}%")
        print(f"  Std: {values.std():.2f}%")
        print(f"  Range: {values.min():.2f}% to {values.max():.2f}%")
        
        # Check for data quality issues
        extreme_outliers = ((values > 1000) | (values < -90)).sum()
        print(f"  Extreme outliers: {extreme_outliers} ({extreme_outliers/len(values)*100:.2f}%)")
    
    print("\n" + "=" * 50)
    print("REALISTIC ANALYSIS (OUTLIERS REMOVED)")
    print("=" * 50)
    
    realistic_results = {}
    
    for col in return_cols:
        values = metadata[col].dropna()
        
        # Remove extreme outliers (>500% or <-90% in minutes is unrealistic)
        clean_values = values[(values > -90) & (values < 500)]
        removed = len(values) - len(clean_values)
        
        print(f"\n{col.upper()} - CLEANED:")
        print(f"  Removed {removed:,} outliers ({removed/len(values)*100:.1f}%)")
        print(f"  Clean samples: {len(clean_values):,}")
        
        if len(clean_values) == 0:
            continue
            
        # Basic statistics
        mean_return = clean_values.mean()
        median_return = clean_values.median()
        std_return = clean_values.std()
        
        print(f"  Mean: {mean_return:.4f}%")
        print(f"  Median: {median_return:.4f}%")
        print(f"  Std: {std_return:.4f}%")
        
        # Win rates
        win_rate = (clean_values > 0).mean() * 100
        profit_01 = (clean_values > 0.1).mean() * 100  # After 0.1% transaction costs
        profit_05 = (clean_values > 0.5).mean() * 100  # After 0.5% transaction costs
        
        print(f"  Win Rate (>0%): {win_rate:.1f}%")
        print(f"  Profit Rate (>0.1%): {profit_01:.1f}%")
        print(f"  Profit Rate (>0.5%): {profit_05:.1f}%")
        
        # Expected value analysis
        expected_return_01 = clean_values[clean_values > 0.1].mean() if (clean_values > 0.1).any() else 0
        expected_loss_01 = clean_values[clean_values <= 0.1].mean() if (clean_values <= 0.1).any() else 0
        
        print(f"  Avg winning trade: {expected_return_01:.3f}%")
        print(f"  Avg losing trade: {expected_loss_01:.3f}%")
        
        # Risk metrics
        if std_return > 0:
            sharpe = mean_return / std_return
            print(f"  Sharpe Ratio: {sharpe:.3f}")
            
        # Percentiles
        p10 = np.percentile(clean_values, 10)
        p25 = np.percentile(clean_values, 25)
        p75 = np.percentile(clean_values, 75)
        p90 = np.percentile(clean_values, 90)
        
        print(f"  10th percentile: {p10:.3f}%")
        print(f"  25th percentile: {p25:.3f}%")
        print(f"  75th percentile: {p75:.3f}%")
        print(f"  90th percentile: {p90:.3f}%")
        
        # Store results
        realistic_results[col] = {
            'clean_count': len(clean_values),
            'mean': mean_return,
            'median': median_return,
            'std': std_return,
            'win_rate': win_rate,
            'profit_rate_01': profit_01,
            'profit_rate_05': profit_05,
            'sharpe': sharpe if std_return > 0 else 0,
            'avg_winning': expected_return_01,
            'avg_losing': expected_loss_01
        }
    
    print("\n" + "=" * 50)
    print("SUMMARY TABLE")
    print("=" * 50)
    
    print(f"{'Timeframe':<12} {'Samples':<8} {'Mean%':<8} {'Median%':<8} {'Win%':<6} {'Profit%':<8} {'Sharpe':<8}")
    print("-" * 70)
    
    for col in return_cols:
        if col in realistic_results:
            r = realistic_results[col]
            timeframe = col.replace('return_', '').replace('m', 'min')
            print(f"{timeframe:<12} {r['clean_count']:<8,} {r['mean']:<8.3f} {r['median']:<8.3f} {r['win_rate']:<6.1f} {r['profit_rate_01']:<8.1f} {r['sharpe']:<8.3f}")
    
    print("\n" + "=" * 50)
    print("REALITY CHECK")
    print("=" * 50)
    
    # Reality check for 1-minute returns (most reliable)
    if 'return_1m' in realistic_results:
        r1m = realistic_results['return_1m']
        
        print(f"1-MINUTE PERFORMANCE REALITY:")
        print(f"  • Only {r1m['win_rate']:.1f}% of trades are profitable")
        print(f"  • After 0.1% transaction costs: {r1m['profit_rate_01']:.1f}% profitable")
        print(f"  • Average return per trade: {r1m['mean']:.4f}%")
        print(f"  • Risk (std dev): {r1m['std']:.3f}%")
        print(f"  • Risk-adjusted return (Sharpe): {r1m['sharpe']:.3f}")
        
        # Trading assessment
        if r1m['profit_rate_01'] < 52:
            print(f"  • Assessment: WORSE than random (need >52% after costs)")
        elif r1m['profit_rate_01'] < 55:
            print(f"  • Assessment: MARGINALLY better than random")
        else:
            print(f"  • Assessment: Significantly better than random")
            
        if r1m['sharpe'] < 0:
            print(f"  • Risk Assessment: NEGATIVE Sharpe ratio - losing money on average")
        elif r1m['sharpe'] < 0.5:
            print(f"  • Risk Assessment: LOW Sharpe ratio - barely profitable")
        elif r1m['sharpe'] < 1.0:
            print(f"  • Risk Assessment: MODERATE Sharpe ratio - reasonably profitable")
        else:
            print(f"  • Risk Assessment: GOOD Sharpe ratio - strong risk-adjusted returns")

    print("\n" + "=" * 50)
    print("CONCLUSION")
    print("=" * 50)
    
    # Overall assessment
    if 'return_1m' in realistic_results:
        r1m = realistic_results['return_1m']
        
        print("REALISTIC MODEL PERFORMANCE:")
        if r1m['mean'] < 0:
            print("• Model LOSES money on average")
        elif r1m['mean'] < 0.05:
            print("• Model barely breaks even (< 0.05% average return)")
        elif r1m['mean'] < 0.2:
            print("• Model has modest positive returns")
        else:
            print("• Model has strong positive returns")
            
        print(f"• Win rate: {r1m['win_rate']:.1f}% (need >50% to beat random)")
        print(f"• Profit after costs: {r1m['profit_rate_01']:.1f}% (need >52% to be viable)")
        print(f"• Risk-adjusted returns: {r1m['sharpe']:.3f} Sharpe ratio")
        
        # Final verdict
        if r1m['profit_rate_01'] >= 55 and r1m['sharpe'] > 0.5:
            print("\n*** VERDICT: Model shows PROFITABLE potential ***")
        elif r1m['profit_rate_01'] >= 52 and r1m['sharpe'] > 0:
            print("\n*** VERDICT: Model is MARGINALLY viable ***")
        else:
            print("\n*** VERDICT: Model is NOT profitable in realistic conditions ***")

if __name__ == "__main__":
    analyze_realistic_performance()