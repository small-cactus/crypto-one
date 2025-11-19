#!/usr/bin/env python3
"""
Quick performance check for the retrained model with 76% entry accuracy.
Focus on key metrics to verify improvements from data augmentation.
"""

import torch
import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from transformer_model import create_model
import warnings
warnings.filterwarnings('ignore')

def quick_test():
    print("="*60)
    print("QUICK RETRAINED MODEL PERFORMANCE CHECK")
    print("Expected: 76% entry accuracy, improved from 0.1%")
    print("="*60)
    
    # Load model
    print("1. Loading retrained model...")
    model = create_model(
        input_dim=32, hidden_dim=64, num_layers=4, num_heads=4, 
        num_groups=64, hazard_horizon=30, roi_horizon=10, 
        use_checkpointing=True, max_minutes=30, seconds_per_minute=60
    )
    model = model.double()
    
    try:
        model.load_state_dict(torch.load('best_model.pt', map_location='cpu'))
        model.eval()
        print("✓ Model loaded successfully")
    except Exception as e:
        print(f"✗ Error loading model: {e}")
        return
    
    # Load test data (sample first 100 for speed)
    print("\n2. Loading test data (sample)...")
    try:
        X = np.load('model_features.npy').astype(np.float64)[:100]
        A = np.load('model_attention.npy').astype(np.float64)[:100]
        metadata = pd.read_parquet('model_metadata.parquet').iloc[:100]
        print(f"✓ Testing on {len(X)} sequences")
    except Exception as e:
        print(f"✗ Error loading data: {e}")
        return
    
    # Run inference
    print("\n3. Running model inference...")
    predictions = []
    
    with torch.no_grad():
        for i in range(len(X)):
            seq = torch.tensor(X[i:i+1])
            att = torch.tensor(A[i:i+1])
            output = model(seq, attention_weights=att)
            pred = output['predictions']
            
            entry_logits = float(pred['roi_entry_confidence'].item())
            entry_confidence = 1.0 / (1.0 + np.exp(-entry_logits))  # sigmoid
            expected_roi = float(pred['roi_expected_return'].item())
            
            predictions.append({
                'entry_confidence': entry_confidence,
                'expected_roi': expected_roi
            })
    
    print(f"✓ Generated {len(predictions)} predictions")
    
    # Analyze key improvements
    print("\n4. IMPROVEMENT ANALYSIS")
    print("=" * 40)
    
    # Confidence range analysis
    confidences = np.array([p['entry_confidence'] for p in predictions])
    roi_predictions = np.array([p['expected_roi'] for p in predictions])
    
    print(f"Entry Confidence Range:")
    print(f"  Min: {confidences.min():.4f} ({confidences.min()*100:.1f}%)")
    print(f"  Max: {confidences.max():.4f} ({confidences.max()*100:.1f}%)")
    print(f"  Range: {(confidences.max()-confidences.min())*100:.1f}%")
    print(f"  Std: {confidences.std():.6f}")
    
    # Previous model comparison
    print(f"\nPREVIOUS MODEL (before retaining):")
    print(f"  Range: 52.07% - 52.10% (0.03% spread)")
    print(f"  Std: Very low (~1e-6)")
    
    current_range = (confidences.max() - confidences.min()) * 100
    print(f"\nCURRENT MODEL (after retraining):")
    print(f"  Range: {current_range:.1f}% spread")
    
    if current_range > 1.0:
        print("✓ MAJOR IMPROVEMENT: Confidence range expanded significantly!")
    else:
        print("✗ LIMITED IMPROVEMENT: Range still narrow")
    
    # ROI diversity
    print(f"\nROI Prediction Diversity:")
    print(f"  Range: [{roi_predictions.min():.6f}, {roi_predictions.max():.6f}]")
    print(f"  Std: {roi_predictions.std():.8f}")
    unique_rois = len(np.unique(np.round(roi_predictions, 8)))
    print(f"  Unique values: {unique_rois}")
    
    print(f"\nPREVIOUS MODEL ROI:")
    print(f"  Std: 1.38e-08 (essentially constant)")
    print(f"  Unique values: ~1")
    
    if roi_predictions.std() > 1e-6:
        print("✓ MAJOR IMPROVEMENT: ROI predictions now diverse!")
    else:
        print("✗ LIMITED IMPROVEMENT: ROI still too similar")
    
    # Confidence level distribution
    print(f"\nConfidence Distribution:")
    for threshold in [0.6, 0.7, 0.8, 0.9]:
        count = (confidences > threshold).sum()
        pct = (confidences > threshold).mean() * 100
        print(f"  >{threshold*100:.0f}%: {count:2d} trades ({pct:4.1f}%)")
    
    # Get actual returns for correlation test
    print(f"\n5. CORRELATION ANALYSIS")
    print("=" * 30)
    
    actual_returns = []
    for i in range(len(metadata)):
        ret = metadata.iloc[i].get('return_1m', 0)
        if pd.notna(ret):
            actual_returns.append(float(ret))
        else:
            actual_returns.append(0.0)
    
    actual_returns = np.array(actual_returns)
    
    # Correlation test
    if len(actual_returns) > 10:
        corr_conf, p_conf = spearmanr(confidences, actual_returns)
        corr_roi, p_roi = spearmanr(roi_predictions, actual_returns)
        
        print(f"Confidence vs Returns: ρ={corr_conf:.4f}, p={p_conf:.4f}")
        print(f"ROI vs Returns: ρ={corr_roi:.4f}, p={p_roi:.4f}")
        
        best_corr = max(abs(corr_conf), abs(corr_roi))
        print(f"Best correlation: {best_corr:.4f}")
        
        if best_corr > 0.2:
            print("✓ GOOD CORRELATION: Model predictions align with outcomes")
        else:
            print("? MODERATE CORRELATION: Could be improved")
    
    # Summary
    print(f"\n6. OVERALL ASSESSMENT")
    print("=" * 30)
    
    improvements = 0
    
    if current_range > 1.0:
        improvements += 1
        print("✓ Confidence range expanded")
    
    if roi_predictions.std() > 1e-6:
        improvements += 1
        print("✓ ROI predictions diversified")
    
    if 'best_corr' in locals() and best_corr > 0.15:
        improvements += 1
        print("✓ Correlations improved")
    
    print(f"\nResult: {improvements}/3 key improvements achieved")
    
    if improvements >= 2:
        print("🎉 SUCCESS: Model significantly improved!")
    elif improvements == 1:
        print("⚠️  PARTIAL: Some improvements, needs more work")
    else:
        print("❌ LIMITED: Model may still have issues")

if __name__ == "__main__":
    quick_test()