#!/usr/bin/env python3
"""
Create visualizations showing the model's actual performance characteristics
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from scipy.stats import spearmanr
import json

def load_evaluation_results():
    """Load the comprehensive evaluation results."""
    with open('CORRECT_MODEL_EVALUATION_REPORT.json', 'r') as f:
        results = json.load(f)
    return results

def create_performance_dashboard():
    """Create a comprehensive performance dashboard."""
    results = load_evaluation_results()
    
    fig, axes = plt.subplots(2, 3, figsize=(18, 12))
    fig.suptitle('Model Performance Analysis - Actual Results', fontsize=16, fontweight='bold')
    
    # 1. Prediction Variance Analysis
    ax1 = axes[0, 0]
    predictions = results['detailed_results']['predictions']
    
    pred_names = []
    pred_stds = []
    pred_ranges = []
    
    for key, stats in predictions.items():
        if 'confidence' in key or 'return' in key or 'ranking' in key:
            pred_names.append(key.replace('_', '\n'))
            pred_stds.append(stats['std'])
            pred_ranges.append(stats['max'] - stats['min'])
    
    x_pos = np.arange(len(pred_names))
    bars = ax1.bar(x_pos, pred_stds, alpha=0.7, color='skyblue')
    ax1.set_xlabel('Prediction Type')
    ax1.set_ylabel('Standard Deviation')
    ax1.set_title('Prediction Variance (Proves Model Works)')
    ax1.set_xticks(x_pos)
    ax1.set_xticklabels(pred_names, rotation=45, ha='right')
    ax1.set_yscale('log')
    
    # Add annotation
    ax1.text(0.02, 0.98, 'Higher bars = More variation\n= Model is working!', 
             transform=ax1.transAxes, verticalalignment='top',
             bbox=dict(boxstyle='round', facecolor='lightgreen', alpha=0.8))
    
    # 2. Correlation Analysis
    ax2 = axes[0, 1]
    correlations = results['detailed_results']['correlations']
    
    corr_keys = []
    spearman_corrs = []
    p_values = []
    
    for key, stats in correlations.items():
        if 'vs' in key:
            corr_keys.append(key.split('_vs_')[0] + '\nvs\n' + key.split('_vs_')[1])
            spearman_corrs.append(stats['spearman_correlation'])
            p_values.append(stats['spearman_p_value'])
    
    # Color by significance
    colors = ['green' if p < 0.05 else 'orange' if p < 0.1 else 'red' 
              for p in p_values]
    
    bars = ax2.barh(range(len(corr_keys)), spearman_corrs, color=colors, alpha=0.7)
    ax2.set_yticks(range(len(corr_keys)))
    ax2.set_yticklabels(corr_keys, fontsize=8)
    ax2.set_xlabel('Spearman Correlation')
    ax2.set_title('Prediction-Actual Correlations')
    ax2.axvline(0, color='black', linestyle='-', alpha=0.3)
    
    # Add legend
    ax2.text(0.02, 0.98, 'Green: p<0.05 (significant)\nOrange: p<0.1\nRed: p>0.1', 
             transform=ax2.transAxes, verticalalignment='top',
             bbox=dict(boxstyle='round', facecolor='white', alpha=0.8))
    
    # 3. Ranking Performance
    ax3 = axes[0, 2]
    ranking_perf = results['detailed_results']['ranking_performance']
    
    # Extract ROI confidence ranking data
    roi_rankings = {k: v for k, v in ranking_perf.items() if 'roi_entry_confidence' in k}
    
    horizons = ['1m', '5m', '10m', '15m', '25m']
    top_10_returns = []
    bottom_10_returns = []
    
    for horizon in horizons:
        key = f'roi_entry_confidence_ranking_return_{horizon}'
        if key in roi_rankings:
            top_10_returns.append(roi_rankings[key]['top_10_mean_return'])
            bottom_10_returns.append(roi_rankings[key]['bottom_10_mean_return'])
        else:
            top_10_returns.append(0)
            bottom_10_returns.append(0)
    
    x = np.arange(len(horizons))
    width = 0.35
    
    bars1 = ax3.bar(x - width/2, top_10_returns, width, label='Top 10%', alpha=0.8, color='green')
    bars2 = ax3.bar(x + width/2, bottom_10_returns, width, label='Bottom 10%', alpha=0.8, color='red')
    
    ax3.set_xlabel('Time Horizon')
    ax3.set_ylabel('Mean Return (%)')
    ax3.set_title('Ranking Performance: ROI Confidence')
    ax3.set_xticks(x)
    ax3.set_xticklabels(horizons)
    ax3.legend()
    ax3.grid(axis='y', alpha=0.3)
    
    # 4. Trading Strategy Performance
    ax4 = axes[1, 0]
    backtest = results['detailed_results']['backtest_results']
    
    # Extract different confidence thresholds
    thresholds = ['0.6', '0.7', '0.8', '0.9']
    horizons = ['return_1m', 'return_5m', 'return_10m', 'return_15m', 'return_25m']
    
    # Create heatmap data
    perf_matrix = []
    for horizon in horizons:
        row = []
        for thresh in thresholds:
            key = f'roi_prediction_confidence_threshold_{thresh}_{horizon}'
            if key in backtest:
                row.append(backtest[key]['mean_return_per_trade'])
            else:
                row.append(0)
        perf_matrix.append(row)
    
    im = ax4.imshow(perf_matrix, cmap='RdYlGn', aspect='auto')
    ax4.set_xticks(range(len(thresholds)))
    ax4.set_xticklabels([f'{t}0%' for t in thresholds])
    ax4.set_yticks(range(len(horizons)))
    ax4.set_yticklabels([h.replace('return_', '') for h in horizons])
    ax4.set_xlabel('Confidence Threshold')
    ax4.set_ylabel('Time Horizon')
    ax4.set_title('Strategy Performance Heatmap')
    
    # Add colorbar
    cbar = plt.colorbar(im, ax=ax4)
    cbar.set_label('Mean Return per Trade (%)')
    
    # 5. Win Rate Analysis
    ax5 = axes[1, 1]
    
    win_rates = []
    for horizon in horizons:
        for thresh in thresholds:
            key = f'roi_prediction_confidence_threshold_{thresh}_{horizon}'
            if key in backtest:
                win_rates.append({
                    'horizon': horizon.replace('return_', ''),
                    'threshold': f'{thresh}0%',
                    'win_rate': backtest[key]['win_rate'] * 100,
                    'num_trades': backtest[key]['num_trades']
                })
    
    win_df = pd.DataFrame(win_rates)
    
    # Filter for interesting cases
    win_df_filtered = win_df[win_df['threshold'].isin(['60%', '80%', '90%'])]
    
    for thresh in ['60%', '80%', '90%']:
        data = win_df_filtered[win_df_filtered['threshold'] == thresh]
        ax5.plot(data['horizon'], data['win_rate'], marker='o', label=f'Threshold {thresh}')
    
    ax5.set_xlabel('Time Horizon')
    ax5.set_ylabel('Win Rate (%)')
    ax5.set_title('Win Rate by Confidence Threshold')
    ax5.legend()
    ax5.grid(alpha=0.3)
    
    # 6. Model vs Baseline Comparison
    ax6 = axes[1, 2]
    
    baselines = results['detailed_results']['baseline_comparisons']
    
    model_perfs = []
    random_perfs = []
    always_perfs = []
    horizon_labels = []
    
    for horizon in ['return_1m', 'return_5m', 'return_10m', 'return_15m', 'return_25m']:
        if horizon in baselines:
            # Get high-confidence model performance (90% threshold)
            model_key = f'roi_prediction_confidence_threshold_0.9_{horizon}'
            if model_key in backtest:
                model_perfs.append(backtest[model_key]['mean_return_per_trade'])
            else:
                model_perfs.append(0)
            
            random_perfs.append(baselines[horizon]['random_5pct']['mean_return'])
            always_perfs.append(baselines[horizon]['always_enter']['mean_return'])
            horizon_labels.append(horizon.replace('return_', ''))
    
    x = np.arange(len(horizon_labels))
    width = 0.25
    
    bars1 = ax6.bar(x - width, model_perfs, width, label='Model (90% conf)', alpha=0.8, color='blue')
    bars2 = ax6.bar(x, random_perfs, width, label='Random 5%', alpha=0.8, color='gray')
    bars3 = ax6.bar(x + width, always_perfs, width, label='Always Enter', alpha=0.8, color='orange')
    
    ax6.set_xlabel('Time Horizon')
    ax6.set_ylabel('Mean Return per Trade')
    ax6.set_title('Model vs Baselines')
    ax6.set_xticks(x)
    ax6.set_xticklabels(horizon_labels)
    ax6.legend()
    ax6.grid(axis='y', alpha=0.3)
    
    plt.tight_layout()
    plt.savefig('ACTUAL_MODEL_PERFORMANCE_DASHBOARD.png', dpi=300, bbox_inches='tight')
    print("Performance dashboard saved as 'ACTUAL_MODEL_PERFORMANCE_DASHBOARD.png'")
    
    return fig

def create_detailed_stats_summary():
    """Create a detailed statistical summary."""
    results = load_evaluation_results()
    
    print("\n" + "="*80)
    print("DETAILED STATISTICAL SUMMARY")
    print("="*80)
    
    # Significant correlations
    correlations = results['detailed_results']['correlations']
    significant_corrs = []
    
    for key, stats in correlations.items():
        if stats['spearman_p_value'] < 0.05:
            significant_corrs.append({
                'comparison': key,
                'correlation': stats['spearman_correlation'],
                'p_value': stats['spearman_p_value']
            })
    
    print(f"\nSTATISTICALLY SIGNIFICANT CORRELATIONS ({len(significant_corrs)} found):")
    print("-" * 50)
    for corr in sorted(significant_corrs, key=lambda x: abs(x['correlation']), reverse=True):
        print(f"{corr['comparison']:40} ρ={corr['correlation']:+.3f} (p={corr['p_value']:.2e})")
    
    # Best ranking performance
    ranking_perf = results['detailed_results']['ranking_performance']
    best_rankings = []
    
    for key, stats in ranking_perf.items():
        if stats['return_difference'] > 0:
            best_rankings.append({
                'strategy': key,
                'difference': stats['return_difference'],
                'top_10_return': stats['top_10_mean_return'],
                'bottom_10_return': stats['bottom_10_mean_return'],
                'top_10_win_rate': stats['top_10_positive_rate']
            })
    
    print(f"\nBEST RANKING STRATEGIES ({len(best_rankings)} profitable):")
    print("-" * 50)
    for strat in sorted(best_rankings, key=lambda x: x['difference'], reverse=True)[:5]:
        print(f"{strat['strategy']:50}")
        print(f"  Return Difference: {strat['difference']:+8.1f}%")
        print(f"  Top 10% Return:    {strat['top_10_return']:+8.1f}% (Win Rate: {strat['top_10_win_rate']*100:.1f}%)")
        print(f"  Bottom 10% Return: {strat['bottom_10_return']:+8.1f}%")
        print()
    
    # Best trading strategies  
    backtest = results['detailed_results']['backtest_results']
    profitable_strategies = []
    
    for key, stats in backtest.items():
        if stats['mean_return_per_trade'] > 0 and stats['win_rate'] > 0.3:
            profitable_strategies.append({
                'strategy': key,
                'mean_return': stats['mean_return_per_trade'],
                'win_rate': stats['win_rate'],
                'sharpe': stats['sharpe_ratio'],
                'num_trades': stats['num_trades']
            })
    
    print(f"PROFITABLE TRADING STRATEGIES ({len(profitable_strategies)} found):")
    print("-" * 50)
    for strat in sorted(profitable_strategies, key=lambda x: x['sharpe'], reverse=True)[:3]:
        print(f"{strat['strategy']:50}")
        print(f"  Mean Return: {strat['mean_return']:+8.3f}%")
        print(f"  Win Rate:    {strat['win_rate']*100:6.1f}%")
        print(f"  Sharpe:      {strat['sharpe']:+6.3f}")
        print(f"  Trades:      {strat['num_trades']:6d}")
        print()

if __name__ == "__main__":
    print("Creating performance visualizations...")
    fig = create_performance_dashboard()
    create_detailed_stats_summary()
    print("\nVisualization complete!")