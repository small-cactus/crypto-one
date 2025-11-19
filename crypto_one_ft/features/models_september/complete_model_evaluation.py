#!/usr/bin/env python3
"""
COMPLETE MODEL EVALUATION - When model says BUY, what actually happens?
Focus ONLY on model predictions vs actual outcomes
"""

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from transformer_model import create_model
import json
import matplotlib.pyplot as plt

def main():
    print("=== COMPLETE MODEL EVALUATION: PREDICTIONS vs ACTUAL OUTCOMES ===\n")
    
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
    
    # 1. EXAMINE ACTUAL RETURNS DISTRIBUTION
    print("\n1. EXAMINING ACTUAL RETURNS DISTRIBUTION")
    print("="*50)
    
    return_cols = ['return_1m', 'return_5m', 'return_10m', 'return_15m', 'return_25m']
    
    for col in return_cols:
        values = metadata[col].values
        non_zero = values[values != 0]
        
        print(f"\n{col}:")
        print(f"  Total values: {len(values)}")
        print(f"  Non-zero values: {len(non_zero)} ({100*len(non_zero)/len(values):.1f}%)")
        print(f"  Mean: {values.mean():.6f}")
        print(f"  Std: {values.std():.6f}")
        print(f"  Range: [{values.min():.6f}, {values.max():.6f}]")
        
        if len(non_zero) > 0:
            print(f"  Non-zero mean: {non_zero.mean():.6f}")
            print(f"  Non-zero std: {non_zero.std():.6f}")
    
    # 2. GET ALL MODEL PREDICTIONS
    print("\n2. GETTING MODEL PREDICTIONS")
    print("="*50)
    
    batch_size = 64
    all_predictions = {}
    
    print("Processing predictions in batches...")
    for i in range(0, len(X), batch_size):
        end_idx = min(i + batch_size, len(X))
        seq_batch = torch.tensor(X[i:end_idx])
        att_batch = torch.tensor(A[i:end_idx])
        
        with torch.no_grad():
            output = model(seq_batch, attention_weights=att_batch)
            predictions = output['predictions']
            
            # Store key predictions
            for key in ['roi_entry_confidence', 'roi_expected_return', 'roi_risk_probability', 
                       'return_1m', 'return_5m', 'return_15m', 'return_25m',
                       'ranking_score_1m', 'ranking_score_5m', 'ranking_score_15m', 'ranking_score_25m']:
                if key not in all_predictions:
                    all_predictions[key] = []
                all_predictions[key].append(predictions[key].cpu().numpy())
        
        if (i // batch_size + 1) % 10 == 0:
            print(f"  Processed {i + batch_size}/{len(X)} sequences")
    
    # Convert to arrays
    for key in all_predictions:
        all_predictions[key] = np.concatenate(all_predictions[key])
    
    print("✓ All predictions collected")
    
    # 3. ANALYZE ENTRY CONFIDENCE vs ACTUAL RETURNS
    print("\n3. ANALYZING ENTRY CONFIDENCE vs ACTUAL RETURNS")
    print("="*50)
    
    # Convert logits to probabilities for entry confidence
    entry_logits = all_predictions['roi_entry_confidence']
    entry_confidence = 1.0 / (1.0 + np.exp(-entry_logits))  # sigmoid
    
    print(f"Entry confidence statistics:")
    print(f"  Mean: {entry_confidence.mean():.3f}")
    print(f"  Std: {entry_confidence.std():.3f}")
    print(f"  Range: [{entry_confidence.min():.3f}, {entry_confidence.max():.3f}]")
    
    # 4. PROFITABILITY ANALYSIS BY CONFIDENCE LEVEL
    print("\n4. PROFITABILITY ANALYSIS BY CONFIDENCE LEVEL")
    print("="*50)
    
    results = {}
    
    # Test different confidence thresholds
    thresholds = [0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9]
    
    for horizon in ['1m', '5m', '10m', '15m', '25m']:
        actual_returns = metadata[f'return_{horizon}'].values
        
        print(f"\n--- {horizon.upper()} HORIZON ---")
        
        for threshold in thresholds:
            high_conf_mask = entry_confidence >= threshold
            high_conf_returns = actual_returns[high_conf_mask]
            
            if len(high_conf_returns) > 0:
                avg_return = high_conf_returns.mean()
                win_rate = (high_conf_returns > 0).mean()
                trade_count = len(high_conf_returns)
                
                print(f"  Confidence >= {threshold:.1f}: {trade_count:4d} trades, "
                      f"avg return: {avg_return:+.4f}, win rate: {win_rate:.2%}")
                
                if horizon not in results:
                    results[horizon] = {}
                results[horizon][threshold] = {
                    'trade_count': trade_count,
                    'avg_return': avg_return,
                    'win_rate': win_rate
                }
    
    # 5. RANKING ANALYSIS
    print("\n5. RANKING ANALYSIS - TOP vs BOTTOM PREDICTIONS")
    print("="*50)
    
    for horizon in ['1m', '5m', '15m', '25m']:
        if f'ranking_score_{horizon}' in all_predictions:
            ranking_scores = all_predictions[f'ranking_score_{horizon}']
            actual_returns = metadata[f'return_{horizon}'].values
            
            # Sort by ranking scores
            sorted_indices = np.argsort(ranking_scores)[::-1]  # High to low
            
            # Top 10% vs Bottom 10%
            n = len(sorted_indices)
            top_10_pct = sorted_indices[:n//10]
            bottom_10_pct = sorted_indices[-n//10:]
            
            top_returns = actual_returns[top_10_pct]
            bottom_returns = actual_returns[bottom_10_pct]
            
            print(f"\n--- {horizon.upper()} RANKING ANALYSIS ---")
            print(f"  Top 10% predictions ({len(top_10_pct)} trades):")
            print(f"    Average return: {top_returns.mean():+.4f}")
            print(f"    Win rate: {(top_returns > 0).mean():.2%}")
            print(f"  Bottom 10% predictions ({len(bottom_10_pct)} trades):")
            print(f"    Average return: {bottom_returns.mean():+.4f}")
            print(f"    Win rate: {(bottom_returns > 0).mean():.2%}")
            
            # Correlation
            correlation = np.corrcoef(ranking_scores, actual_returns)[0, 1]
            print(f"  Correlation (ranking vs actual): {correlation:.4f}")
    
    # 6. MODEL vs RANDOM BASELINE
    print("\n6. MODEL vs RANDOM BASELINE")
    print("="*50)
    
    np.random.seed(42)
    random_confidence = np.random.uniform(0, 1, len(entry_confidence))
    
    for horizon in ['1m', '5m', '10m', '15m', '25m']:
        actual_returns = metadata[f'return_{horizon}'].values
        
        # Model performance at 0.6 threshold
        model_mask = entry_confidence >= 0.6
        model_returns = actual_returns[model_mask]
        
        # Random performance at 0.6 threshold  
        random_mask = random_confidence >= 0.6
        random_returns = actual_returns[random_mask]
        
        if len(model_returns) > 0 and len(random_returns) > 0:
            print(f"\n{horizon.upper()} - Model vs Random (0.6 threshold):")
            print(f"  Model:  {len(model_returns):4d} trades, avg return: {model_returns.mean():+.4f}")
            print(f"  Random: {len(random_returns):4d} trades, avg return: {random_returns.mean():+.4f}")
            print(f"  Improvement: {model_returns.mean() - random_returns.mean():+.4f}")
    
    # 7. FINAL ASSESSMENT
    print("\n7. FINAL ASSESSMENT")
    print("="*50)
    
    # Best threshold analysis for 5m horizon (most practical for trading)
    actual_5m = metadata['return_5m'].values
    best_threshold = 0.6
    best_mask = entry_confidence >= best_threshold
    best_returns = actual_5m[best_mask]
    
    if len(best_returns) > 0:
        print(f"\nBEST TRADING STRATEGY ANALYSIS (5m horizon, {best_threshold} confidence):")
        print(f"  Number of trades: {len(best_returns)}")
        print(f"  Average return per trade: {best_returns.mean():+.4f} ({best_returns.mean()*100:+.2f}%)")
        print(f"  Win rate: {(best_returns > 0).mean():.1%}")
        print(f"  Best trade: {best_returns.max():+.4f} ({best_returns.max()*100:+.1f}%)")
        print(f"  Worst trade: {best_returns.min():+.4f} ({best_returns.min()*100:+.1f}%)")
        
        # Simple profitability
        if best_returns.mean() > 0:
            print(f"  ✓ PROFITABLE: Model identifies profitable opportunities")
        else:
            print(f"  ✗ NOT PROFITABLE: Following model predictions loses money")
    
    print("\n=== EVALUATION COMPLETE ===")
    
    # Save results
    evaluation_results = {
        'entry_confidence_stats': {
            'mean': float(entry_confidence.mean()),
            'std': float(entry_confidence.std()),
            'min': float(entry_confidence.min()),
            'max': float(entry_confidence.max())
        },
        'profitability_by_threshold': results,
        'best_strategy': {
            'threshold': best_threshold,
            'trades': int(len(best_returns)) if len(best_returns) > 0 else 0,
            'avg_return': float(best_returns.mean()) if len(best_returns) > 0 else 0,
            'win_rate': float((best_returns > 0).mean()) if len(best_returns) > 0 else 0
        }
    }
    
    with open('PROPER_MODEL_EVALUATION_RESULTS.json', 'w') as f:
        json.dump(evaluation_results, f, indent=2)
    
    print("Results saved to PROPER_MODEL_EVALUATION_RESULTS.json")

if __name__ == "__main__":
    main()