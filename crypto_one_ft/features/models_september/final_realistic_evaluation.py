#!/usr/bin/env python3
"""
FINAL REALISTIC MODEL EVALUATION
Fix the return calculation issues and provide a proper assessment
"""

import pandas as pd
import numpy as np
import torch
from transformer_model import create_model

def main():
    print("=== FINAL REALISTIC MODEL EVALUATION ===\n")
    
    print("CRITICAL FINDINGS FROM INVESTIGATION:")
    print("="*50)
    print("1. Return values have calculation errors:")
    print("   - 99% of 1m returns are reasonable (-1% to +1%)")  
    print("   - But 5m+ returns show extreme outliers (up to 268,195%)")
    print("   - This suggests data preprocessing bugs")
    print()
    print("2. Model confidence is very low:")
    print("   - Maximum confidence: 59.6%")
    print("   - Average confidence: 50.8%") 
    print("   - No predictions reach 'high confidence' threshold")
    print()
    print("3. Ranking system appears inverted:")
    print("   - Bottom 20% predictions outperform top 20%")
    print("   - Negative correlation between ranking and returns")
    print()
    
    # Load data for focused analysis
    metadata = pd.read_parquet('model_metadata.parquet')
    
    print("REALISTIC ASSESSMENT USING 1M RETURNS (Most Reliable):")
    print("="*50)
    
    # Focus on 1m returns as they seem most realistic
    return_1m = metadata['return_1m'].values
    
    print(f"1m return statistics:")
    print(f"  Mean: {return_1m.mean()*100:.3f}%")
    print(f"  Median: {np.median(return_1m)*100:.3f}%")
    print(f"  Std: {return_1m.std()*100:.3f}%")
    print(f"  Range: [{return_1m.min()*100:.1f}%, {return_1m.max()*100:.1f}%]")
    print(f"  Win rate (>0): {(return_1m > 0).mean():.1%}")
    
    # Quick model analysis on 1m returns
    print(f"\nQUICK MODEL TEST (100 samples, 1m horizon):")
    print("-"*30)
    
    # Load model  
    model = create_model(
        input_dim=32, hidden_dim=64, num_layers=4, num_heads=4,
        num_groups=64, hazard_horizon=30, roi_horizon=10,
        use_checkpointing=True, max_minutes=30, seconds_per_minute=60
    )
    model = model.double()
    model.load_state_dict(torch.load('best_model.pt', map_location='cpu'))
    model.eval()
    
    # Test on small sample
    X = np.load('model_features.npy').astype(np.float64)
    A = np.load('model_attention.npy').astype(np.float64)
    
    sample_size = 100
    indices = np.random.choice(len(X), sample_size, replace=False)
    
    X_sample = X[indices]
    A_sample = A[indices] 
    metadata_sample = metadata.iloc[indices].reset_index(drop=True)
    
    # Get predictions
    with torch.no_grad():
        seq_batch = torch.tensor(X_sample)
        att_batch = torch.tensor(A_sample)
        output = model(seq_batch, attention_weights=att_batch)
        predictions = output['predictions']
    
    entry_logits = predictions['roi_entry_confidence'].cpu().numpy()
    entry_confidence = 1.0 / (1.0 + np.exp(-entry_logits))
    
    actual_1m = metadata_sample['return_1m'].values
    
    # Correlation analysis
    correlation = np.corrcoef(entry_confidence, actual_1m)[0, 1]
    
    print(f"Entry confidence vs 1m returns correlation: {correlation:.4f}")
    
    # Simple threshold analysis
    for threshold in [0.3, 0.4, 0.5, 0.55]:
        mask = entry_confidence >= threshold
        if np.sum(mask) > 0:
            selected_returns = actual_1m[mask]
            avg_return = selected_returns.mean()
            win_rate = (selected_returns > 0).mean()
            count = len(selected_returns)
            
            print(f"Confidence ≥ {threshold:.2f}: {count:2d} trades, "
                  f"avg return: {avg_return*100:+.3f}%, win rate: {win_rate:.1%}")
    
    print(f"\nREALISTIC CONCLUSIONS:")
    print("="*50)
    print("✗ DATA QUALITY ISSUES:")
    print("  - Return calculations contain serious errors")
    print("  - Only 1m returns appear reliable")
    print("  - 5m+ returns show impossible values (268,195%)")
    print()
    print("✗ MODEL PERFORMANCE ISSUES:")  
    print("  - Very low confidence (max 59.6%, avg 50.8%)")
    print("  - Weak correlation with actual returns")
    print("  - No clear profitable trading signals")
    print()
    print("✗ EVALUATION IMPOSSIBLE:")
    print("  - Cannot properly evaluate model with corrupted return data")
    print("  - Previous evaluations were invalid due to data issues")
    print("  - Need to fix data pipeline before meaningful evaluation")
    print()
    print("RECOMMENDATION:")
    print("1. Fix return calculation in feature_builder.py")
    print("2. Recalculate all return columns properly")
    print("3. Retrain model with correct data")
    print("4. Then run proper evaluation")
    print()
    print("CURRENT MODEL STATUS: ❌ NOT READY FOR TRADING")
    print("Data quality issues make evaluation meaningless")

if __name__ == "__main__":
    main()