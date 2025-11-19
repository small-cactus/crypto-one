#!/usr/bin/env python3
"""
QUICK MODEL EVALUATION - Focus on key question: When model says BUY, what happens?
"""

import numpy as np
import pandas as pd
import torch
from transformer_model import create_model
import json

def main():
    print("=== QUICK MODEL EVALUATION: PREDICTIONS vs OUTCOMES ===\n")
    
    # Load model and data
    print("Loading model and data...")
    model = create_model(
        input_dim=32, hidden_dim=64, num_layers=4, num_heads=4, 
        num_groups=64, hazard_horizon=30, roi_horizon=10, 
        use_checkpointing=True, max_minutes=30, seconds_per_minute=60
    )
    model = model.double()
    model.load_state_dict(torch.load('best_model.pt', map_location='cpu'))
    model.eval()
    
    X = np.load('model_features.npy').astype(np.float64)  
    A = np.load('model_attention.npy').astype(np.float64) 
    metadata = pd.read_parquet('model_metadata.parquet')
    
    print(f"Data loaded: {X.shape[0]} sequences")
    
    # 1. CHECK ACTUAL RETURNS DISTRIBUTION QUICKLY
    print("\n1. ACTUAL RETURNS DISTRIBUTION")
    print("-" * 40)
    
    return_cols = ['return_1m', 'return_5m', 'return_10m', 'return_15m', 'return_25m']
    
    for col in return_cols:
        values = metadata[col].values
        non_zero = np.sum(values != 0)
        print(f"{col}: {non_zero}/{len(values)} non-zero ({100*non_zero/len(values):.1f}%), "
              f"mean: {values.mean():.6f}, range: [{values.min():.6f}, {values.max():.6f}]")
    
    # 2. GET PREDICTIONS FOR SAMPLE (faster)
    print("\n2. GETTING MODEL PREDICTIONS (sample of 1000)")
    print("-" * 40)
    
    # Take a sample to speed up
    sample_size = min(1000, len(X))
    indices = np.random.choice(len(X), sample_size, replace=False)
    
    X_sample = X[indices]
    A_sample = A[indices]
    metadata_sample = metadata.iloc[indices].reset_index(drop=True)
    
    # Get predictions
    seq_batch = torch.tensor(X_sample)
    att_batch = torch.tensor(A_sample)
    
    print("Running model inference...")
    with torch.no_grad():
        output = model(seq_batch, attention_weights=att_batch)
        predictions = output['predictions']
    
    # Extract key predictions
    entry_logits = predictions['roi_entry_confidence'].cpu().numpy()
    entry_confidence = 1.0 / (1.0 + np.exp(-entry_logits))  # sigmoid
    
    print(f"Entry confidence stats: mean={entry_confidence.mean():.3f}, "
          f"std={entry_confidence.std():.3f}, range=[{entry_confidence.min():.3f}, {entry_confidence.max():.3f}]")
    
    # 3. ANALYZE PROFITABILITY BY CONFIDENCE
    print("\n3. PROFITABILITY BY CONFIDENCE LEVEL")
    print("-" * 40)
    
    thresholds = [0.4, 0.5, 0.6, 0.7, 0.8]
    
    for horizon in ['1m', '5m', '10m', '15m', '25m']:
        actual_returns = metadata_sample[f'return_{horizon}'].values
        
        print(f"\n{horizon.upper()} HORIZON:")
        for threshold in thresholds:
            high_conf_mask = entry_confidence >= threshold
            
            if np.sum(high_conf_mask) > 0:
                high_conf_returns = actual_returns[high_conf_mask]
                avg_return = high_conf_returns.mean()
                win_rate = (high_conf_returns > 0).mean()
                trade_count = len(high_conf_returns)
                
                print(f"  ≥{threshold:.1f}: {trade_count:3d} trades, "
                      f"avg return: {avg_return:+.6f} ({avg_return*100:+.3f}%), "
                      f"win rate: {win_rate:.1%}")
    
    # 4. RANKING ANALYSIS
    print("\n4. RANKING ANALYSIS")
    print("-" * 40)
    
    for horizon in ['5m', '15m']:  # Focus on key horizons
        if f'ranking_score_{horizon}' in predictions:
            ranking_scores = predictions[f'ranking_score_{horizon}'].cpu().numpy()
            actual_returns = metadata_sample[f'return_{horizon}'].values
            
            # Sort by ranking scores
            sorted_indices = np.argsort(ranking_scores)[::-1]
            
            # Top 20% vs Bottom 20%
            n = len(sorted_indices)
            top_20_pct = sorted_indices[:n//5]
            bottom_20_pct = sorted_indices[-n//5:]
            
            top_returns = actual_returns[top_20_pct]
            bottom_returns = actual_returns[bottom_20_pct]
            
            correlation = np.corrcoef(ranking_scores, actual_returns)[0, 1]
            
            print(f"\n{horizon.upper()} RANKING:")
            print(f"  Top 20%:    avg return: {top_returns.mean():+.6f} ({top_returns.mean()*100:+.3f}%), "
                  f"win rate: {(top_returns > 0).mean():.1%}")
            print(f"  Bottom 20%: avg return: {bottom_returns.mean():+.6f} ({bottom_returns.mean()*100:+.3f}%), "
                  f"win rate: {(bottom_returns > 0).mean():.1%}")
            print(f"  Correlation: {correlation:.4f}")
    
    # 5. SIMPLE BOTTOM LINE
    print("\n5. BOTTOM LINE ANALYSIS")
    print("-" * 40)
    
    # Focus on 5m horizon as most practical
    actual_5m = metadata_sample['return_5m'].values
    
    # Test if high confidence trades are profitable
    high_conf_mask = entry_confidence >= 0.6
    
    if np.sum(high_conf_mask) > 0:
        high_conf_returns = actual_5m[high_conf_mask]
        avg_return = high_conf_returns.mean()
        win_rate = (high_conf_returns > 0).mean()
        
        print(f"TRADING STRATEGY (5m horizon, confidence ≥ 0.6):")
        print(f"  Trades: {len(high_conf_returns)}")
        print(f"  Average return per trade: {avg_return:+.6f} ({avg_return*100:+.3f}%)")
        print(f"  Win rate: {win_rate:.1%}")
        
        if avg_return > 0:
            print(f"  ✓ PROFITABLE: Model identifies profitable opportunities")
        else:
            print(f"  ✗ NOT PROFITABLE: Following model predictions loses money")
            
        # Compare to random
        all_returns = actual_5m
        random_avg = all_returns.mean()
        improvement = avg_return - random_avg
        
        print(f"  Improvement over random: {improvement:+.6f} ({improvement*100:+.3f}%)")
        
    else:
        print("No high confidence predictions found")
    
    print("\n=== EVALUATION COMPLETE ===")

if __name__ == "__main__":
    main()