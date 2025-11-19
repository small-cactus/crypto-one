#!/usr/bin/env python3
"""
COMPREHENSIVE TEST OF RETRAINED MODEL - Post-Fix Performance Analysis

Tests the retrained model after fixes for:
- ROI target creation (using return_1m)
- Balanced loss weights (ROI=1.0, Entry=0.5)  
- Optimistic initialization (ROI head starts at +0.2%)
- Fixed target references (all code uses actual_roi_1m)

Key questions to answer:
1. Is the model now more accurate when it IS confident?
2. Does correlation between prediction and outcome improve?
3. Would a high-threshold strategy be profitable?
4. Are ROI predictions realistic and useful?
"""

import numpy as np
import pandas as pd
import torch
import matplotlib.pyplot as plt
from transformer_model import create_model
import json
from scipy.stats import spearmanr, pearsonr
import warnings
warnings.filterwarnings('ignore')

def load_model_and_data():
    """Load the retrained model and data"""
    print("Loading retrained model and data...")
    
    # Load model with same architecture
    model = create_model(
        input_dim=32, hidden_dim=64, num_layers=4, num_heads=4, 
        num_groups=64, hazard_horizon=30, roi_horizon=10, 
        use_checkpointing=True, max_minutes=30, seconds_per_minute=60
    )
    model = model.double()
    model.load_state_dict(torch.load('best_model.pt', map_location='cpu'))
    model.eval()
    
    # Load data
    X = np.load('model_features.npy').astype(np.float64)  
    A = np.load('model_attention.npy').astype(np.float64) 
    metadata = pd.read_parquet('model_metadata.parquet')
    
    print(f"✓ Model loaded: {X.shape[0]} sequences, {X.shape[1]}×{X.shape[2]}×{X.shape[3]} shape")
    print(f"✓ Data coverage: {len(metadata)} metadata records")
    
    return model, X, A, metadata

def analyze_model_outputs(model, X, A, metadata, sample_size=2000):
    """Analyze raw model outputs for debugging"""
    print(f"\n=== ANALYZING MODEL OUTPUTS (sample={sample_size}) ===")
    
    # Take sample for speed
    indices = np.random.choice(len(X), min(sample_size, len(X)), replace=False)
    X_sample = X[indices]
    A_sample = A[indices]
    metadata_sample = metadata.iloc[indices].reset_index(drop=True)
    
    # Get all model outputs
    seq_batch = torch.tensor(X_sample)
    att_batch = torch.tensor(A_sample)
    
    print("Running model inference...")
    with torch.no_grad():
        output = model(seq_batch, attention_weights=att_batch)
        predictions = output['predictions']
    
    # Extract all prediction components
    results = {}
    
    # Entry confidence (sigmoid of logits)
    entry_logits = predictions['roi_entry_confidence'].cpu().numpy()
    entry_confidence = 1.0 / (1.0 + np.exp(-entry_logits))
    results['entry_logits'] = entry_logits
    results['entry_confidence'] = entry_confidence
    
    # Expected ROI
    expected_roi = predictions['roi_expected_return'].cpu().numpy()
    results['expected_roi'] = expected_roi
    
    # Risk scores if available
    if 'roi_risk_score' in predictions:
        risk_scores = predictions['roi_risk_score'].cpu().numpy()
        results['risk_scores'] = risk_scores
    
    # Ranking scores for different horizons
    for horizon in ['1m', '5m', '10m', '15m', '25m']:
        if f'ranking_score_{horizon}' in predictions:
            ranking_scores = predictions[f'ranking_score_{horizon}'].cpu().numpy()
            results[f'ranking_score_{horizon}'] = ranking_scores
    
    # Actual returns
    results['actual_return_1m'] = metadata_sample['return_1m'].values
    results['actual_return_5m'] = metadata_sample['return_5m'].values
    results['actual_return_10m'] = metadata_sample['return_10m'].values
    results['actual_return_15m'] = metadata_sample['return_15m'].values
    results['actual_return_25m'] = metadata_sample['return_25m'].values
    
    return results

def diagnose_output_issues(results):
    """Diagnose if model outputs are collapsed or problematic"""
    print(f"\n=== OUTPUT DIAGNOSTIC ===")
    
    # Check entry confidence distribution
    entry_conf = results['entry_confidence']
    print(f"Entry Confidence:")
    print(f"  Range: [{entry_conf.min():.6f}, {entry_conf.max():.6f}]")
    print(f"  Mean: {entry_conf.mean():.6f}, Std: {entry_conf.std():.6f}")
    print(f"  Unique values: {len(np.unique(entry_conf))}")
    
    # Check if model output is collapsed (all same values)
    if entry_conf.std() < 1e-6:
        print(f"  ⚠️  WARNING: Entry confidence appears collapsed (std < 1e-6)")
        print(f"  Raw logits range: [{results['entry_logits'].min():.6f}, {results['entry_logits'].max():.6f}]")
    else:
        print(f"  ✓ Entry confidence shows variation")
    
    # Check expected ROI distribution
    expected_roi = results['expected_roi']
    print(f"\nExpected ROI:")
    print(f"  Range: [{expected_roi.min():.6f}, {expected_roi.max():.6f}]")
    print(f"  Mean: {expected_roi.mean():.6f}, Std: {expected_roi.std():.6f}")
    
    if expected_roi.std() < 1e-6:
        print(f"  ⚠️  WARNING: Expected ROI appears collapsed")
    else:
        print(f"  ✓ Expected ROI shows variation")
    
    # Check ranking scores
    ranking_available = False
    for horizon in ['1m', '5m', '10m', '15m', '25m']:
        if f'ranking_score_{horizon}' in results:
            ranking_available = True
            scores = results[f'ranking_score_{horizon}']
            print(f"\nRanking Score {horizon}:")
            print(f"  Range: [{scores.min():.6f}, {scores.max():.6f}]")
            print(f"  Mean: {scores.mean():.6f}, Std: {scores.std():.6f}")
    
    if not ranking_available:
        print(f"\n⚠️  No ranking scores found in model output")
    
    return entry_conf.std() > 1e-6 and expected_roi.std() > 1e-6

def analyze_conservative_performance(results):
    """Analyze performance of the conservative model"""
    print(f"\n=== CONSERVATIVE MODEL PERFORMANCE ===")
    
    entry_conf = results['entry_confidence']
    expected_roi = results['expected_roi']
    
    # Confidence thresholds for analysis
    thresholds = [0.5, 0.6, 0.7, 0.8, 0.9, 0.95, 0.99]
    
    print(f"\nConfidence Distribution:")
    for threshold in thresholds:
        count = np.sum(entry_conf >= threshold)
        pct = 100 * count / len(entry_conf)
        print(f"  ≥{threshold:.2f}: {count:4d} predictions ({pct:5.2f}%)")
    
    # Analyze performance at different confidence levels
    print(f"\nPERFORMANCE BY CONFIDENCE LEVEL:")
    print(f"{'Confidence':<12} {'Count':<8} {'Avg 1m':<12} {'Avg 5m':<12} {'Win Rate 1m':<12} {'Win Rate 5m':<12}")
    print("-" * 80)
    
    for threshold in thresholds:
        mask = entry_conf >= threshold
        count = np.sum(mask)
        
        if count > 0:
            # Get actual returns for high confidence predictions
            actual_1m = results['actual_return_1m'][mask]
            actual_5m = results['actual_return_5m'][mask]
            
            # Remove extreme outliers for cleaner analysis
            actual_1m_clean = actual_1m[np.abs(actual_1m) < 10]  # Remove >1000% returns
            actual_5m_clean = actual_5m[np.abs(actual_5m) < 100]  # Remove >10000% returns
            
            if len(actual_1m_clean) > 0 and len(actual_5m_clean) > 0:
                avg_1m = actual_1m_clean.mean()
                avg_5m = actual_5m_clean.mean()
                win_rate_1m = (actual_1m_clean > 0).mean()
                win_rate_5m = (actual_5m_clean > 0).mean()
                
                print(f"≥{threshold:.2f}      {count:<8} {avg_1m:<+12.4f} {avg_5m:<+12.4f} "
                      f"{win_rate_1m:<12.1%} {win_rate_5m:<12.1%}")

def analyze_roi_prediction_accuracy(results):
    """Test how accurate the ROI predictions are"""
    print(f"\n=== ROI PREDICTION ACCURACY ===")
    
    expected_roi = results['expected_roi']
    actual_1m = results['actual_return_1m']
    actual_5m = results['actual_return_5m']
    
    # Remove extreme outliers for correlation analysis
    mask_clean = (np.abs(actual_1m) < 10) & (np.abs(actual_5m) < 100) & (np.abs(expected_roi) < 10)
    
    expected_clean = expected_roi[mask_clean]
    actual_1m_clean = actual_1m[mask_clean]
    actual_5m_clean = actual_5m[mask_clean]
    
    print(f"Clean data: {len(expected_clean)}/{len(expected_roi)} sequences (removed outliers)")
    
    # Correlation analysis
    if len(expected_clean) > 10:
        corr_1m_pearson = pearsonr(expected_clean, actual_1m_clean)[0]
        corr_1m_spearman = spearmanr(expected_clean, actual_1m_clean)[0]
        corr_5m_pearson = pearsonr(expected_clean, actual_5m_clean)[0]
        corr_5m_spearman = spearmanr(expected_clean, actual_5m_clean)[0]
        
        print(f"\nCorrelation (Expected ROI vs Actual Returns):")
        print(f"  1m horizon - Pearson: {corr_1m_pearson:.4f}, Spearman: {corr_1m_spearman:.4f}")
        print(f"  5m horizon - Pearson: {corr_5m_pearson:.4f}, Spearman: {corr_5m_spearman:.4f}")
        
        # Quartile analysis  
        print(f"\nQUARTILE ANALYSIS (Expected ROI vs Actual 1m):")
        quartiles = np.percentile(expected_clean, [25, 50, 75])
        
        q1_mask = expected_clean <= quartiles[0]
        q2_mask = (expected_clean > quartiles[0]) & (expected_clean <= quartiles[1])
        q3_mask = (expected_clean > quartiles[1]) & (expected_clean <= quartiles[2])
        q4_mask = expected_clean > quartiles[2]
        
        for i, (label, mask) in enumerate([("Q1 (lowest)", q1_mask), ("Q2", q2_mask), 
                                          ("Q3", q3_mask), ("Q4 (highest)", q4_mask)]):
            if np.sum(mask) > 0:
                q_actual = actual_1m_clean[mask]
                print(f"  {label:<12}: {q_actual.mean():+.4f} avg return, {(q_actual > 0).mean():.1%} win rate")

def analyze_strategy_performance(results):
    """Test specific trading strategies"""
    print(f"\n=== TRADING STRATEGY ANALYSIS ===")
    
    entry_conf = results['entry_confidence']
    expected_roi = results['expected_roi']
    actual_1m = results['actual_return_1m']
    actual_5m = results['actual_return_5m']
    
    # Strategy 1: High confidence only
    print(f"\nSTRATEGY 1: High Confidence Trades")
    high_conf_thresholds = [0.7, 0.8, 0.9]
    
    for threshold in high_conf_thresholds:
        mask = entry_conf >= threshold
        count = np.sum(mask)
        
        if count > 0:
            trades_1m = actual_1m[mask]
            trades_5m = actual_5m[mask]
            
            # Remove extreme outliers
            trades_1m_clean = trades_1m[np.abs(trades_1m) < 10]
            trades_5m_clean = trades_5m[np.abs(trades_5m) < 100]
            
            if len(trades_1m_clean) > 0:
                avg_return_1m = trades_1m_clean.mean()
                win_rate_1m = (trades_1m_clean > 0).mean()
                profit_rate_1m = (trades_1m_clean > 0.5).mean()  # >0.5% profit
                
                print(f"  Confidence ≥{threshold:.1f}: {count} trades")
                print(f"    1m: avg={avg_return_1m:+.4f} ({avg_return_1m*100:+.2f}%), "
                      f"win={win_rate_1m:.1%}, profit={profit_rate_1m:.1%}")
    
    # Strategy 2: Combined confidence + expected ROI
    print(f"\nSTRATEGY 2: High Confidence + Positive Expected ROI")
    combined_mask = (entry_conf >= 0.7) & (expected_roi > 0)
    count = np.sum(combined_mask)
    
    if count > 0:
        trades_1m = actual_1m[combined_mask]
        trades_5m = actual_5m[combined_mask]
        
        trades_1m_clean = trades_1m[np.abs(trades_1m) < 10]
        
        if len(trades_1m_clean) > 0:
            avg_return = trades_1m_clean.mean()
            win_rate = (trades_1m_clean > 0).mean()
            
            print(f"  Combined filter: {count} trades")
            print(f"    1m: avg={avg_return:+.4f} ({avg_return*100:+.2f}%), win={win_rate:.1%}")
    
    # Compare to random baseline
    print(f"\nBASELINE COMPARISON:")
    random_1m = actual_1m[np.abs(actual_1m) < 10]
    random_avg = random_1m.mean()
    random_win_rate = (random_1m > 0).mean()
    
    print(f"  Random baseline: avg={random_avg:+.4f} ({random_avg*100:+.2f}%), win={random_win_rate:.1%}")

def main():
    print("=" * 80)
    print("COMPREHENSIVE RETRAINED MODEL TESTING")
    print("=" * 80)
    print("Testing model after fixes:")
    print("- ROI target creation (using return_1m)")
    print("- Balanced loss weights (ROI=1.0, Entry=0.5)")  
    print("- Optimistic initialization (ROI head starts at +0.2%)")
    print("- Fixed target references (all code uses actual_roi_1m)")
    print("=" * 80)
    
    # Load model and data
    model, X, A, metadata = load_model_and_data()
    
    # Analyze model outputs
    results = analyze_model_outputs(model, X, A, metadata, sample_size=3000)
    
    # Diagnose output issues
    outputs_healthy = diagnose_output_issues(results)
    
    if not outputs_healthy:
        print(f"\n❌ MODEL OUTPUTS APPEAR COLLAPSED - TRAINING MAY HAVE FAILED")
        return
    
    # Analyze conservative performance
    analyze_conservative_performance(results)
    
    # Test ROI prediction accuracy
    analyze_roi_prediction_accuracy(results)
    
    # Test trading strategies
    analyze_strategy_performance(results)
    
    print(f"\n" + "=" * 80)
    print("SUMMARY AND CONCLUSIONS")
    print("=" * 80)
    
    entry_conf = results['entry_confidence']
    expected_roi = results['expected_roi']
    
    # Key metrics
    max_confidence = entry_conf.max()
    confidence_variation = entry_conf.std()
    high_conf_count = np.sum(entry_conf >= 0.7)
    high_conf_pct = 100 * high_conf_count / len(entry_conf)
    
    print(f"Model Behavior:")
    print(f"  Max confidence: {max_confidence:.3f}")
    print(f"  Confidence variation: {confidence_variation:.6f}")
    print(f"  High confidence (≥0.7): {high_conf_count} predictions ({high_conf_pct:.2f}%)")
    
    # Determine if improvements were achieved
    if confidence_variation < 1e-6:
        print(f"\n❌ CONFIDENCE CALIBRATION FAILED - Model outputs identical scores")
    elif high_conf_pct < 0.1:
        print(f"\n⚠️  EXTREMELY CONSERVATIVE - Model rarely confident (may be over-calibrated)")
    elif high_conf_pct > 50:
        print(f"\n⚠️  NOT CONSERVATIVE ENOUGH - Model too confident too often")
    else:
        print(f"\n✓ REASONABLE CONSERVATISM - Model is selective about confidence")
    
    print(f"\nTest completed. Check individual sections above for detailed analysis.")

if __name__ == "__main__":
    main()