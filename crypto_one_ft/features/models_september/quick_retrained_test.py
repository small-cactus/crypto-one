#!/usr/bin/env python3
"""
QUICK RETRAINED MODEL TEST - Fast diagnosis of key issues
"""

import numpy as np
import pandas as pd
import torch
from transformer_model import create_model

def main():
    print("=== QUICK RETRAINED MODEL DIAGNOSTIC ===\n")
    
    # Load model
    print("Loading model...")
    model = create_model(
        input_dim=32, hidden_dim=64, num_layers=4, num_heads=4, 
        num_groups=64, hazard_horizon=30, roi_horizon=10, 
        use_checkpointing=True, max_minutes=30, seconds_per_minute=60
    )
    model = model.double()
    model.load_state_dict(torch.load('best_model.pt', map_location='cpu'))
    model.eval()
    
    # Load small sample for speed
    print("Loading data sample...")
    X = np.load('model_features.npy').astype(np.float64)[:100]  # Just 100 sequences
    A = np.load('model_attention.npy').astype(np.float64)[:100]
    metadata = pd.read_parquet('model_metadata.parquet').iloc[:100]
    
    print(f"Sample: {len(X)} sequences")
    
    # Get predictions
    print("Getting predictions...")
    seq_batch = torch.tensor(X)
    att_batch = torch.tensor(A)
    
    with torch.no_grad():
        output = model(seq_batch, attention_weights=att_batch)
        pred = output['predictions']
    
    # Check outputs
    entry_logits = pred['roi_entry_confidence'].cpu().numpy()
    entry_conf = 1.0 / (1.0 + np.exp(-entry_logits))
    expected_roi = pred['roi_expected_return'].cpu().numpy()
    
    print(f"\n=== DIAGNOSTIC RESULTS ===")
    print(f"Entry Confidence:")
    print(f"  Range: [{entry_conf.min():.6f}, {entry_conf.max():.6f}]")
    print(f"  Mean: {entry_conf.mean():.6f}, Std: {entry_conf.std():.6f}")
    print(f"  Unique values: {len(np.unique(entry_conf))}")
    
    print(f"\nEntry Logits (raw):")
    print(f"  Range: [{entry_logits.min():.6f}, {entry_logits.max():.6f}]")
    print(f"  Mean: {entry_logits.mean():.6f}, Std: {entry_logits.std():.6f}")
    
    print(f"\nExpected ROI:")
    print(f"  Range: [{expected_roi.min():.6f}, {expected_roi.max():.6f}]")
    print(f"  Mean: {expected_roi.mean():.6f}, Std: {expected_roi.std():.6f}")
    
    # Check if model is collapsed
    if entry_conf.std() < 1e-6:
        print(f"\n❌ CRITICAL: Entry confidence is collapsed (all same values)")
        print("This suggests the model training failed or confidence calibration went wrong")
    else:
        print(f"\n✓ Entry confidence shows variation")
    
    if expected_roi.std() < 1e-6:
        print(f"❌ CRITICAL: Expected ROI is collapsed")
    else:
        print(f"✓ Expected ROI shows variation")
    
    # Quick performance check on tiny sample
    actual_1m = metadata['return_1m'].values
    
    # Remove outliers
    clean_mask = np.abs(actual_1m) < 10
    actual_clean = actual_1m[clean_mask]
    conf_clean = entry_conf[clean_mask]
    roi_clean = expected_roi[clean_mask]
    
    if len(actual_clean) > 10:
        # Simple correlation
        from scipy.stats import pearsonr
        corr_conf, _ = pearsonr(conf_clean, actual_clean)
        corr_roi, _ = pearsonr(roi_clean, actual_clean)
        
        print(f"\nQuick Performance (small sample):")
        print(f"  Correlation (confidence, actual_1m): {corr_conf:.4f}")
        print(f"  Correlation (expected_roi, actual_1m): {corr_roi:.4f}")
        
        # High confidence performance
        high_conf_mask = conf_clean >= 0.6
        if np.sum(high_conf_mask) > 0:
            high_conf_returns = actual_clean[high_conf_mask]
            print(f"  High confidence (≥0.6): {len(high_conf_returns)} trades, "
                  f"avg return: {high_conf_returns.mean():+.4f}")
    
    print(f"\n=== CONCLUSION ===")
    if entry_conf.std() < 1e-6:
        print("❌ MODEL TRAINING APPEARS TO HAVE FAILED")
        print("   - All confidence scores are identical")
        print("   - This suggests the confidence calibration fixes broke the model")
        print("   - Recommend investigating training logs and reverting to pre-fix model")
    else:
        print("✓ Model produces varied outputs - basic functionality intact")
        print("   - Can proceed with full performance evaluation")
        print("   - Use full test script for detailed analysis")

if __name__ == "__main__":
    main()