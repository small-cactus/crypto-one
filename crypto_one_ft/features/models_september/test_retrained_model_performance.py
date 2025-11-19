#!/usr/bin/env python3
"""
Comprehensive performance test for the newly retrained model with 76% entry accuracy.
Tests for improvements from data augmentation and class balancing.

Expected improvements:
- Entry confidence range: Much wider than previous 52.07-52.10%
- ROI predictions: More diverse than previous constant 0.000508
- High confidence trades: Should correlate with better performance
- Overall decisiveness: Model should make stronger recommendations
"""

import torch
import numpy as np
import pandas as pd
from scipy.stats import spearmanr, pearsonr
import matplotlib.pyplot as plt
import seaborn as sns
from transformer_model import create_model
import warnings
warnings.filterwarnings('ignore')

def load_retrained_model():
    """Load the newly retrained model with 76% entry accuracy"""
    print("Loading retrained model with 76% entry accuracy...")
    
    # Model architecture (same as training)
    model = create_model(
        input_dim=32, 
        hidden_dim=64, 
        num_layers=4, 
        num_heads=4, 
        num_groups=64, 
        hazard_horizon=30, 
        roi_horizon=10, 
        use_checkpointing=True, 
        max_minutes=30, 
        seconds_per_minute=60
    )
    model = model.double()
    
    # Load the retrained weights
    try:
        state_dict = torch.load('best_model.pt', map_location='cpu')
        model.load_state_dict(state_dict)
        model.eval()
        print("✓ Successfully loaded retrained model")
    except Exception as e:
        print(f"✗ Error loading model: {e}")
        return None
        
    return model

def load_test_data():
    """Load the test data files"""
    print("Loading test data...")
    
    try:
        # Load hierarchical features, attention, and metadata
        X = np.load('model_features.npy').astype(np.float64)
        A = np.load('model_attention.npy').astype(np.float64)
        metadata = pd.read_parquet('model_metadata.parquet')
        
        print(f"✓ Features shape: {X.shape}")
        print(f"✓ Attention shape: {A.shape}")
        print(f"✓ Metadata shape: {metadata.shape}")
        
        return X, A, metadata
    except Exception as e:
        print(f"✗ Error loading data: {e}")
        return None, None, None

def run_model_inference(model, X, A, batch_size=32):
    """Run inference on all sequences and collect predictions"""
    print(f"Running inference on {len(X)} sequences...")
    
    predictions = []
    
    with torch.no_grad():
        for i in range(0, len(X), batch_size):
            end_idx = min(i + batch_size, len(X))
            batch_X = torch.tensor(X[i:end_idx])
            batch_A = torch.tensor(A[i:end_idx])
            
            # Run model inference
            output = model(batch_X, attention_weights=batch_A)
            pred = output['predictions']
            
            # Extract predictions for this batch
            for j in range(batch_X.shape[0]):
                entry_logits = float(pred['roi_entry_confidence'][j].item())
                entry_confidence = 1.0 / (1.0 + np.exp(-entry_logits))  # sigmoid
                expected_roi = float(pred['roi_expected_return'][j].item())
                
                predictions.append({
                    'entry_confidence': entry_confidence,
                    'expected_roi': expected_roi,
                    'sequence_idx': i + j
                })
    
    print(f"✓ Generated predictions for {len(predictions)} sequences")
    return predictions

def analyze_confidence_improvements(predictions):
    """Analyze improvements in confidence range and distribution"""
    print("\n" + "="*60)
    print("CONFIDENCE RANGE ANALYSIS")
    print("="*60)
    
    entry_confidences = np.array([p['entry_confidence'] for p in predictions])
    
    # Basic statistics
    print(f"Entry confidence range: [{entry_confidences.min():.4f}, {entry_confidences.max():.4f}]")
    print(f"Entry confidence mean: {entry_confidences.mean():.4f}")
    print(f"Entry confidence std: {entry_confidences.std():.6f}")
    print(f"Entry confidence median: {np.median(entry_confidences):.4f}")
    
    # Confidence level distributions
    confidence_thresholds = [0.4, 0.5, 0.6, 0.7, 0.8, 0.9]
    print("\nConfidence Distribution:")
    for threshold in confidence_thresholds:
        count = (entry_confidences > threshold).sum()
        pct = (entry_confidences > threshold).mean() * 100
        print(f"  >{threshold*100:2.0f}% confidence: {count:4d} trades ({pct:5.1f}%)")
    
    # Expected vs Previous Model
    print(f"\nPREVIOUS MODEL COMPARISON:")
    print(f"Previous range: [52.07%, 52.10%] (0.03% spread)")
    current_spread = (entry_confidences.max() - entry_confidences.min()) * 100
    print(f"Current range: [{entry_confidences.min()*100:.2f}%, {entry_confidences.max()*100:.2f}%] ({current_spread:.2f}% spread)")
    
    if current_spread > 0.1:
        print("✓ MAJOR IMPROVEMENT: Confidence range significantly expanded!")
    else:
        print("✗ LIMITED IMPROVEMENT: Still narrow confidence range")
    
    return entry_confidences

def analyze_roi_diversity(predictions):
    """Analyze ROI prediction diversity"""
    print("\n" + "="*60)
    print("ROI PREDICTION DIVERSITY ANALYSIS")
    print("="*60)
    
    expected_rois = np.array([p['expected_roi'] for p in predictions])
    
    # Basic statistics
    print(f"Expected ROI range: [{expected_rois.min():.6f}, {expected_rois.max():.6f}]")
    print(f"Expected ROI mean: {expected_rois.mean():.6f}")
    print(f"Expected ROI std: {expected_rois.std():.8f}")
    
    # Unique values
    unique_rois = np.unique(np.round(expected_rois, 8))
    print(f"Number of unique ROI predictions: {len(unique_rois)}")
    
    # Compare to previous model
    print(f"\nPREVIOUS MODEL COMPARISON:")
    print(f"Previous ROI std: 1.38e-08 (essentially constant)")
    print(f"Previous unique values: ~1 (constant 0.000508)")
    print(f"Current ROI std: {expected_rois.std():.8f}")
    print(f"Current unique values: {len(unique_rois)}")
    
    if expected_rois.std() > 1e-6:
        print("✓ MAJOR IMPROVEMENT: ROI predictions now diverse!")
    else:
        print("✗ LIMITED IMPROVEMENT: ROI predictions still too similar")
        
    return expected_rois

def test_high_confidence_performance(predictions, metadata):
    """Test performance of high-confidence predictions"""
    print("\n" + "="*60)
    print("HIGH-CONFIDENCE TRADING PERFORMANCE")
    print("="*60)
    
    entry_confidences = np.array([p['entry_confidence'] for p in predictions])
    sequence_indices = np.array([p['sequence_idx'] for p in predictions])
    
    # Get actual returns from metadata
    actual_returns = []
    for idx in sequence_indices:
        if idx < len(metadata):
            ret_1m = metadata.iloc[idx].get('return_1m', 0)
            if pd.notna(ret_1m):
                actual_returns.append(float(ret_1m))
            else:
                actual_returns.append(0.0)
        else:
            actual_returns.append(0.0)
    
    actual_returns = np.array(actual_returns)
    
    # Test different confidence thresholds
    thresholds = [0.5, 0.6, 0.7, 0.8, 0.9]
    
    print("Performance by Confidence Level:")
    print("-" * 80)
    print(f"{'Threshold':<10} {'Count':<8} {'Avg Return':<12} {'Win Rate':<10} {'Profit Rate':<12}")
    print("-" * 80)
    
    for threshold in thresholds:
        mask = entry_confidences > threshold
        if mask.sum() > 0:
            high_conf_returns = actual_returns[mask]
            avg_return = high_conf_returns.mean()
            win_rate = (high_conf_returns > 0).mean() * 100
            profit_rate = (high_conf_returns > 0.5).mean() * 100  # >0.5% return
            
            print(f">{threshold*100:3.0f}%      {mask.sum():<8} {avg_return:>8.3f}%      {win_rate:>6.1f}%      {profit_rate:>8.1f}%")
        else:
            print(f">{threshold*100:3.0f}%      {'0':<8} {'N/A':<12} {'N/A':<10} {'N/A':<12}")
    
    return actual_returns

def analyze_correlations(predictions, actual_returns):
    """Analyze correlation between predictions and actual outcomes"""
    print("\n" + "="*60)
    print("PREDICTION-OUTCOME CORRELATIONS")
    print("="*60)
    
    entry_confidences = np.array([p['entry_confidence'] for p in predictions])
    expected_rois = np.array([p['expected_roi'] for p in predictions])
    
    # Remove any invalid data
    valid_mask = ~(np.isnan(actual_returns) | np.isnan(entry_confidences) | np.isnan(expected_rois))
    
    if valid_mask.sum() > 10:
        valid_confidences = entry_confidences[valid_mask]
        valid_rois = expected_rois[valid_mask] 
        valid_returns = actual_returns[valid_mask]
        
        # Spearman correlations (rank-based, robust to outliers)
        corr_confidence_spear, p_conf_spear = spearmanr(valid_confidences, valid_returns)
        corr_roi_spear, p_roi_spear = spearmanr(valid_rois, valid_returns)
        
        # Pearson correlations (linear)
        corr_confidence_pear, p_conf_pear = pearsonr(valid_confidences, valid_returns)
        corr_roi_pear, p_roi_pear = pearsonr(valid_rois, valid_returns)
        
        print(f"Entry Confidence vs Actual Returns:")
        print(f"  Spearman ρ = {corr_confidence_spear:.4f}, p = {p_conf_spear:.4f}")
        print(f"  Pearson  r = {corr_confidence_pear:.4f}, p = {p_conf_pear:.4f}")
        
        print(f"\nExpected ROI vs Actual Returns:")
        print(f"  Spearman ρ = {corr_roi_spear:.4f}, p = {p_roi_spear:.4f}")
        print(f"  Pearson  r = {corr_roi_pear:.4f}, p = {p_roi_pear:.4f}")
        
        # Compare to expected improvements
        print(f"\nEXPECTED vs ACTUAL:")
        print(f"Previous correlation: ~0.19")
        print(f"Current best correlation: {max(abs(corr_confidence_spear), abs(corr_roi_spear)):.4f}")
        
        if max(abs(corr_confidence_spear), abs(corr_roi_spear)) > 0.25:
            print("✓ CORRELATION IMPROVEMENT: Better than previous model!")
        else:
            print("? CORRELATION: Similar to previous, may need more investigation")
            
        return {
            'confidence_spearman': corr_confidence_spear,
            'confidence_pearson': corr_confidence_pear,
            'roi_spearman': corr_roi_spear,
            'roi_pearson': corr_roi_pear
        }
    else:
        print("✗ Not enough valid data for correlation analysis")
        return None

def create_performance_summary(predictions, actual_returns, correlations):
    """Create overall performance summary"""
    print("\n" + "="*60)
    print("OVERALL PERFORMANCE SUMMARY")
    print("="*60)
    
    entry_confidences = np.array([p['entry_confidence'] for p in predictions])
    expected_rois = np.array([p['expected_roi'] for p in predictions])
    
    # Model utilization
    high_confidence_pct = (entry_confidences > 0.7).mean() * 100
    very_high_confidence_pct = (entry_confidences > 0.8).mean() * 100
    
    print(f"Model Decisiveness:")
    print(f"  High confidence (>70%): {high_confidence_pct:.1f}% of predictions")
    print(f"  Very high confidence (>80%): {very_high_confidence_pct:.1f}% of predictions")
    
    # Trading utility assessment
    confidence_range = entry_confidences.max() - entry_confidences.min()
    roi_diversity = len(np.unique(np.round(expected_rois, 6)))
    
    print(f"\nTrading Utility Metrics:")
    print(f"  Confidence range: {confidence_range:.4f} ({confidence_range*100:.1f}%)")
    print(f"  ROI prediction diversity: {roi_diversity} unique values")
    
    if correlations:
        best_corr = max(abs(correlations['confidence_spearman']), abs(correlations['roi_spearman']))
        print(f"  Best correlation: {best_corr:.4f}")
    
    # Overall assessment
    improvements = 0
    if confidence_range > 0.1:  # >10% range
        improvements += 1
        print("✓ PASS: Confidence range expanded")
    else:
        print("✗ FAIL: Confidence range still narrow")
        
    if roi_diversity > 100:  # Many unique predictions
        improvements += 1
        print("✓ PASS: ROI predictions diversified")
    else:
        print("✗ FAIL: ROI predictions still similar")
        
    if correlations and max(abs(correlations['confidence_spearman']), abs(correlations['roi_spearman'])) > 0.2:
        improvements += 1
        print("✓ PASS: Correlations improved")
    else:
        print("✗ FAIL: Correlations not significantly better")
        
    print(f"\nOVERALL ASSESSMENT: {improvements}/3 key improvements achieved")
    
    if improvements >= 2:
        print("🎉 SIGNIFICANT IMPROVEMENT: Model is substantially better!")
    elif improvements == 1:
        print("⚠️  PARTIAL IMPROVEMENT: Some progress, needs more work")
    else:
        print("❌ LIMITED IMPROVEMENT: Model may still have fundamental issues")

def main():
    """Run comprehensive performance test"""
    print("="*80)
    print("RETRAINED MODEL PERFORMANCE TEST")
    print("Testing model with 76% entry accuracy after data augmentation")
    print("="*80)
    
    # Load model and data
    model = load_retrained_model()
    if model is None:
        return
        
    X, A, metadata = load_test_data()
    if X is None:
        return
    
    # Run inference
    predictions = run_model_inference(model, X, A)
    
    # Analyze improvements
    entry_confidences = analyze_confidence_improvements(predictions)
    expected_rois = analyze_roi_diversity(predictions)
    actual_returns = test_high_confidence_performance(predictions, metadata)
    correlations = analyze_correlations(predictions, actual_returns)
    
    # Overall summary
    create_performance_summary(predictions, actual_returns, correlations)
    
    print(f"\n{'='*80}")
    print("PERFORMANCE TEST COMPLETE")
    print("="*80)

if __name__ == "__main__":
    main()