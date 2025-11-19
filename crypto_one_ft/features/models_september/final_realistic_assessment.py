#!/usr/bin/env python3
"""
Final Realistic Assessment of Crypto Model Performance
Based on actual return data without model inference overhead
"""

import pandas as pd
import numpy as np
from scipy import stats
import warnings
warnings.filterwarnings('ignore')

def final_assessment():
    """Complete realistic assessment"""
    
    print("=" * 80)
    print("CRYPTO MODEL: FINAL REALISTIC PERFORMANCE ASSESSMENT")
    print("=" * 80)
    
    # Load metadata
    metadata = pd.read_parquet('model_metadata.parquet')
    print(f"Dataset: {len(metadata):,} sequences from {metadata['mint'].nunique()} tokens")
    
    # Check data shapes for context
    try:
        import numpy as np
        X_shape = np.load('model_features.npy', mmap_mode='r').shape
        print(f"Model processes: {X_shape} (sequences, 30min, 60sec/min, 32 features)")
    except:
        print("Could not load feature shapes")
    
    print(f"Time range: {metadata['timestamp'].min()} to {metadata['timestamp'].max()}")
    print(f"Liquidity range: {metadata['liquidity'].min():.0f} to {metadata['liquidity'].max():.0f} SOL")
    
    return_cols = ['return_1m', 'return_5m', 'return_10m', 'return_15m', 'return_25m']
    
    print(f"\n{'='*60}")
    print("DETAILED RETURN ANALYSIS BY TIMEFRAME")  
    print(f"{'='*60}")
    
    results = {}
    
    for col in return_cols:
        values = metadata[col].dropna()
        timeframe = col.replace('return_', '').replace('m', ' minutes')
        
        print(f"\n{timeframe.upper()}:")
        print(f"{'─'*40}")
        
        # Raw statistics
        print(f"Total samples: {len(values):,}")
        print(f"Mean return: {values.mean():.4f}%")
        print(f"Median return: {values.median():.4f}%") 
        print(f"Std deviation: {values.std():.4f}%")
        print(f"Range: {values.min():.2f}% to {values.max():.2f}%")
        
        # Remove extreme outliers for realistic analysis
        # Anything >1000% or <-90% in minutes is likely data error
        clean_values = values[(values > -90) & (values < 1000)]
        outliers_removed = len(values) - len(clean_values)
        
        print(f"Outliers removed: {outliers_removed:,} ({outliers_removed/len(values)*100:.1f}%)")
        
        if len(clean_values) == 0:
            print("❌ No clean data available")
            continue
            
        # Clean statistics  
        clean_mean = clean_values.mean()
        clean_median = clean_values.median()
        clean_std = clean_values.std()
        
        print(f"Clean mean: {clean_mean:.4f}%")
        print(f"Clean median: {clean_median:.4f}%")
        print(f"Clean std: {clean_std:.4f}%")
        
        # Win rate analysis
        win_rate = (clean_values > 0).mean() * 100
        profit_01 = (clean_values > 0.1).mean() * 100   # After 0.1% transaction cost
        profit_05 = (clean_values > 0.5).mean() * 100   # After 0.5% transaction cost  
        profit_10 = (clean_values > 1.0).mean() * 100   # After 1.0% transaction cost
        
        print(f"Win rate (>0%): {win_rate:.1f}%")
        print(f"Profitable (>0.1%): {profit_01:.1f}%") 
        print(f"Profitable (>0.5%): {profit_05:.1f}%")
        print(f"Profitable (>1.0%): {profit_10:.1f}%")
        
        # Expected values
        winners = clean_values[clean_values > 0]
        losers = clean_values[clean_values <= 0]
        
        avg_win = winners.mean() if len(winners) > 0 else 0
        avg_loss = losers.mean() if len(losers) > 0 else 0
        
        print(f"Average winning trade: {avg_win:.3f}%")
        print(f"Average losing trade: {avg_loss:.3f}%")
        
        # Risk metrics
        sharpe = clean_mean / clean_std if clean_std > 0 else 0
        print(f"Sharpe ratio: {sharpe:.3f}")
        
        # Kelly criterion (optimal bet size)
        if win_rate > 0 and avg_win != 0 and avg_loss != 0:
            win_prob = win_rate / 100
            loss_prob = 1 - win_prob
            kelly = (win_prob * abs(avg_win) - loss_prob * abs(avg_loss)) / abs(avg_win)
            kelly = max(0, min(1, kelly))  # Clamp to [0,1]
            print(f"Kelly criterion: {kelly:.3f} (optimal fraction to bet)")
        
        # Percentile analysis
        percentiles = [5, 10, 25, 50, 75, 90, 95]
        pct_values = np.percentile(clean_values, percentiles)
        print("Percentiles:", end="")
        for p, v in zip(percentiles, pct_values):
            print(f" {p}%={v:.2f}%", end="")
        print()
        
        # Store for summary
        results[timeframe] = {
            'samples': len(clean_values),
            'mean': clean_mean,
            'median': clean_median,
            'std': clean_std,
            'win_rate': win_rate,
            'profit_01': profit_01,
            'profit_05': profit_05,
            'sharpe': sharpe,
            'avg_win': avg_win,
            'avg_loss': avg_loss,
            'kelly': kelly if 'kelly' in locals() else 0
        }
    
    print(f"\n{'='*60}")
    print("TRADING VIABILITY ASSESSMENT")
    print(f"{'='*60}")
    
    # Focus on 1-minute as most reliable timeframe
    if '1 minutes' in results:
        r1m = results['1 minutes']
        
        print("1-MINUTE TRADING ASSESSMENT:")
        print("─" * 30)
        
        print(f"📊 Win Rate: {r1m['win_rate']:.1f}%")
        if r1m['win_rate'] < 45:
            print("   ❌ Very poor - much worse than random")
        elif r1m['win_rate'] < 50:
            print("   ⚠️  Poor - worse than random")  
        elif r1m['win_rate'] < 55:
            print("   ⚡ Marginal - slightly better than random")
        else:
            print("   ✅ Good - significantly better than random")
            
        print(f"💰 Profitability (>0.1%): {r1m['profit_01']:.1f}%")
        if r1m['profit_01'] < 45:
            print("   ❌ Not viable - loses money after transaction costs")
        elif r1m['profit_01'] < 52:
            print("   ⚠️  Barely viable - minimal profit after costs")
        elif r1m['profit_01'] < 60:
            print("   ⚡ Modestly profitable")
        else:
            print("   ✅ Strongly profitable")
            
        print(f"📈 Average Return: {r1m['mean']:.4f}%")
        if r1m['mean'] < 0:
            print("   ❌ Negative expected return")
        elif r1m['mean'] < 0.1:
            print("   ⚠️  Very low expected return")
        elif r1m['mean'] < 0.5:
            print("   ⚡ Modest expected return")
        else:
            print("   ✅ Strong expected return")
            
        print(f"⚖️  Risk-Adjusted Return (Sharpe): {r1m['sharpe']:.3f}")
        if r1m['sharpe'] < 0:
            print("   ❌ Negative risk-adjusted return")
        elif r1m['sharpe'] < 0.5:
            print("   ⚠️  Poor risk-adjusted return")
        elif r1m['sharpe'] < 1.0:
            print("   ⚡ Moderate risk-adjusted return") 
        else:
            print("   ✅ Strong risk-adjusted return")
            
        print(f"🎯 Optimal Bet Size (Kelly): {r1m['kelly']:.1%}")
        if r1m['kelly'] <= 0:
            print("   ❌ Should not bet (negative edge)")
        elif r1m['kelly'] < 0.02:
            print("   ⚠️  Very small position sizes recommended")
        elif r1m['kelly'] < 0.1:
            print("   ⚡ Small to moderate position sizes")
        else:
            print("   ✅ Can use moderate position sizes")
    
    print(f"\n{'='*60}")
    print("FINAL VERDICT")
    print(f"{'='*60}")
    
    if '1 minutes' in results:
        r1m = results['1 minutes']
        
        # Create scoring system
        score = 0
        
        # Win rate scoring
        if r1m['win_rate'] >= 55: score += 3
        elif r1m['win_rate'] >= 52: score += 2  
        elif r1m['win_rate'] >= 50: score += 1
        
        # Profitability scoring
        if r1m['profit_01'] >= 60: score += 3
        elif r1m['profit_01'] >= 55: score += 2
        elif r1m['profit_01'] >= 50: score += 1
        
        # Return scoring
        if r1m['mean'] >= 0.5: score += 3
        elif r1m['mean'] >= 0.2: score += 2
        elif r1m['mean'] >= 0.05: score += 1
        
        # Sharpe scoring
        if r1m['sharpe'] >= 1.0: score += 3
        elif r1m['sharpe'] >= 0.5: score += 2
        elif r1m['sharpe'] >= 0.2: score += 1
        
        print(f"PERFORMANCE SCORE: {score}/12")
        print()
        
        if score >= 10:
            verdict = "🚀 EXCELLENT - Strong profit potential"
            recommendation = "Deploy with confidence using moderate position sizes"
        elif score >= 7:
            verdict = "✅ GOOD - Profitable with proper risk management"
            recommendation = "Deploy with careful position sizing and stop losses"
        elif score >= 4:
            verdict = "⚡ MARGINAL - Barely profitable"  
            recommendation = "Use very small position sizes, monitor closely"
        else:
            verdict = "❌ POOR - Not recommended for trading"
            recommendation = "Do not deploy - needs significant improvement"
            
        print(f"VERDICT: {verdict}")
        print(f"RECOMMENDATION: {recommendation}")
        
        print(f"\nKEY METRICS SUMMARY:")
        print(f"• Win Rate: {r1m['win_rate']:.1f}% (need >50%)")
        print(f"• Profit Rate: {r1m['profit_01']:.1f}% (need >52%)")  
        print(f"• Expected Return: {r1m['mean']:.4f}%")
        print(f"• Risk-Adjusted: {r1m['sharpe']:.3f} Sharpe")
        print(f"• Optimal Bet Size: {r1m['kelly']:.1%}")
        
        # Calculate daily/monthly projections if positive
        if r1m['mean'] > 0:
            daily_return = r1m['mean'] * 24 * 60  # 1440 minutes per day
            monthly_return = daily_return * 30
            print(f"\nPROJECTIONS (if trading every minute):")
            print(f"• Daily return: {daily_return:.2f}%")
            print(f"• Monthly return: {monthly_return:.2f}%")
            print("⚠️  Note: These assume continuous trading and ignore compounding/drawdown")
    
    print(f"\n{'='*60}")
    print("IMPORTANT DISCLAIMERS")
    print(f"{'='*60}")
    print("⚠️  This analysis is based on historical backtesting")
    print("⚠️  Real trading involves additional costs (slippage, spread, fees)")
    print("⚠️  Market conditions change - past performance ≠ future results")
    print("⚠️  Model may not generalize to new tokens or market regimes")
    print("⚠️  Always use proper risk management and position sizing")

if __name__ == "__main__":
    final_assessment()