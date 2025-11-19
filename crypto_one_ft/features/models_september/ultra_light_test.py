#!/usr/bin/env python3
"""
Ultra-lightweight test for the retrained model improvements.
Tests only 10 sequences to check for key changes.
"""

import torch
import numpy as np
import pandas as pd
from transformer_model import create_model

def ultra_light_test():
    print("="*50)
    print("ULTRA-LIGHT RETRAINED MODEL TEST")
    print("Testing only 10 sequences for speed")
    print("="*50)
    
    # Load model
    print("Loading model...")
    model = create_model(
        input_dim=32, hidden_dim=64, num_layers=4, num_heads=4, 
        num_groups=64, hazard_horizon=30, roi_horizon=10, 
        use_checkpointing=True, max_minutes=30, seconds_per_minute=60
    )
    model = model.double()
    
    try:
        model.load_state_dict(torch.load('best_model.pt', map_location='cpu'))
        model.eval()
        print("✓ Model loaded")
    except Exception as e:
        print(f"✗ Error: {e}")
        return
    
    # Load tiny sample
    print("Loading 10 sequences...")
    X = np.load('model_features.npy', mmap_mode='r')[:10].copy().astype(np.float64)
    A = np.load('model_attention.npy', mmap_mode='r')[:10].copy().astype(np.float64)
    metadata = pd.read_parquet('model_metadata.parquet').iloc[:10]
    
    print(f"✓ Testing {len(X)} sequences")
    
    # Run predictions
    print("Running predictions...")
    predictions = []
    
    with torch.no_grad():
        for i in range(len(X)):
            seq = torch.tensor(X[i:i+1])
            att = torch.tensor(A[i:i+1])
            
            try:
                output = model(seq, attention_weights=att)
                pred = output['predictions']
                
                entry_logits = float(pred['roi_entry_confidence'].item())
                entry_confidence = 1.0 / (1.0 + np.exp(-entry_logits))
                expected_roi = float(pred['roi_expected_return'].item())
                
                predictions.append({
                    'idx': i,
                    'confidence': entry_confidence,
                    'roi': expected_roi,
                    'actual_1m': metadata.iloc[i]['return_1m']
                })
                
            except Exception as e:
                print(f"Error on sequence {i}: {e}")
                predictions.append({
                    'idx': i,
                    'confidence': 0.5,
                    'roi': 0.0,
                    'actual_1m': 0.0
                })
    
    print(f"✓ Generated {len(predictions)} predictions")
    
    # Analyze results
    print("\nPREDICTION ANALYSIS:")
    print("=" * 30)
    
    confidences = [p['confidence'] for p in predictions]
    rois = [p['roi'] for p in predictions]
    
    print(f"Confidence range: {min(confidences):.4f} - {max(confidences):.4f}")
    print(f"Confidence spread: {(max(confidences) - min(confidences))*100:.1f}%")
    print(f"ROI range: {min(rois):.6f} - {max(rois):.6f}")
    print(f"ROI std: {np.std(rois):.8f}")
    
    # Individual predictions
    print(f"\nINDIVIDUAL PREDICTIONS:")
    print(f"{'Seq':<3} {'Confidence':<12} {'Expected ROI':<12} {'Actual 1m':<10}")
    print("-" * 45)
    
    for p in predictions:
        print(f"{p['idx']:<3} {p['confidence']:<12.4f} {p['roi']:<12.6f} {p['actual_1m']:<10.3f}")
    
    # Check for improvements
    print(f"\nIMPROVEMENT CHECK:")
    print("=" * 20)
    
    confidence_range = max(confidences) - min(confidences)
    roi_diversity = len(set(f"{r:.6f}" for r in rois))
    
    # Previous model was stuck at ~52.07-52.10% (0.03% range)
    print(f"Previous confidence range: 0.03%")
    print(f"Current confidence range: {confidence_range*100:.1f}%")
    
    if confidence_range > 0.001:  # >0.1%
        print("✓ IMPROVEMENT: Confidence range expanded!")
    else:
        print("✗ ISSUE: Confidence still narrow")
    
    print(f"ROI prediction diversity: {roi_diversity} unique values")
    
    if roi_diversity > 1:
        print("✓ IMPROVEMENT: ROI predictions diversified!")
    else:
        print("✗ ISSUE: ROI predictions still constant")
    
    # High confidence check
    high_conf = sum(1 for c in confidences if c > 0.6)
    print(f"High confidence (>60%): {high_conf}/{len(confidences)} predictions")
    
    if high_conf > 0:
        print("✓ IMPROVEMENT: Model makes high-confidence predictions!")
    else:
        print("? NOTE: No high-confidence predictions in sample")

if __name__ == "__main__":
    ultra_light_test()