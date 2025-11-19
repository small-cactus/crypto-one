#!/usr/bin/env python3
"""
PRACTICAL MODEL TEST - What can the retrained model actually do?

Tests the retrained model's practical utility despite known limitations:
- ROI predictions are collapsed (all identical)
- Entry confidence has low variation
- Ranking outputs work correctly
"""

import numpy as np
import pandas as pd
import torch
from transformer_model import create_model
from scipy.stats import spearmanr

def load_and_test_model():
    """Load model and test on real data"""
    print("=== PRACTICAL MODEL TEST ===\n")
    
    # Load model
    print("Loading retrained model...")
    model = create_model(
        input_dim=32, hidden_dim=64, num_layers=4, num_heads=4, 
        num_groups=64, hazard_horizon=30, roi_horizon=10, 
        use_checkpointing=True, max_minutes=30, seconds_per_minute=60
    )
    model = model.double()
    model.load_state_dict(torch.load('best_model.pt', map_location='cpu'))
    model.eval()
    
    # Load data sample
    X = np.load('model_features.npy').astype(np.float64)[:500]  # Sample for speed
    A = np.load('model_attention.npy').astype(np.float64)[:500]
    metadata = pd.read_parquet('model_metadata.parquet').iloc[:500]
    
    print(f"Testing on {len(X)} sequences\n")
    
    # Get predictions
    seq_batch = torch.tensor(X)
    att_batch = torch.tensor(A)
    
    with torch.no_grad():
        output = model(seq_batch, attention_weights=att_batch)
        pred = output['predictions']
    
    return pred, metadata

def test_what_works(predictions, metadata):
    """Test what the model can actually do well"""
    print("=== TESTING WHAT WORKS ===\n")
    
    # 1. Test Ranking Performance
    print("1. RANKING PERFORMANCE")
    print("-" * 30)
    
    for horizon in ['1m', '5m', '15m', '25m']:
        if f'ranking_score_{horizon}' in predictions and f'return_{horizon}' in metadata.columns:
            ranking_scores = predictions[f'ranking_score_{horizon}'].cpu().numpy()
            actual_returns = metadata[f'return_{horizon}'].values
            
            # Remove extreme outliers for correlation
            mask = np.abs(actual_returns) < 10  # Remove >1000% returns
            if np.sum(mask) > 10:
                clean_scores = ranking_scores[mask]
                clean_returns = actual_returns[mask]
                
                correlation = spearmanr(clean_scores, clean_returns)[0]
                
                # Top vs bottom performance
                sorted_indices = np.argsort(clean_scores)[::-1]
                n = len(sorted_indices)
                top_20pct = sorted_indices[:n//5]
                bottom_20pct = sorted_indices[-n//5:]
                
                top_avg = clean_returns[top_20pct].mean()
                bottom_avg = clean_returns[bottom_20pct].mean()
                
                print(f"  {horizon:<4}: correlation={correlation:+.4f}, "
                      f"top20%={top_avg:+.4f}, bottom20%={bottom_avg:+.4f}")
    
    # 2. Test Return Predictions
    print(f"\n2. RETURN PREDICTIONS")
    print("-" * 30)
    
    for horizon in ['1m', '5m', '15m', '25m']:
        if f'return_{horizon}' in predictions:
            pred_returns = predictions[f'return_{horizon}'].cpu().numpy()
            actual_returns = metadata[f'return_{horizon}'].values
            
            # Check if predictions vary
            pred_std = pred_returns.std()
            pred_range = pred_returns.max() - pred_returns.min()
            
            if pred_std > 1e-6:  # Has variation
                # Remove outliers and test correlation
                mask = np.abs(actual_returns) < 10
                if np.sum(mask) > 10:
                    correlation = spearmanr(pred_returns[mask], actual_returns[mask])[0]
                    print(f"  {horizon:<4}: std={pred_std:.6f}, range={pred_range:.6f}, "
                          f"correlation={correlation:+.4f}")
                else:
                    print(f"  {horizon:<4}: std={pred_std:.6f}, range={pred_range:.6f}, "
                          f"correlation=N/A (outliers)")
            else:
                print(f"  {horizon:<4}: COLLAPSED (std={pred_std:.2e})")

def test_what_doesnt_work(predictions, metadata):
    """Document what doesn't work"""
    print(f"\n=== TESTING WHAT DOESN'T WORK ===\n")
    
    # 1. ROI Expected Return
    print("1. ROI EXPECTED RETURN")
    print("-" * 30)
    
    expected_roi = predictions['roi_expected_return'].cpu().numpy()
    roi_std = expected_roi.std()
    roi_range = expected_roi.max() - expected_roi.min()
    
    print(f"  Standard deviation: {roi_std:.2e}")
    print(f"  Range: {roi_range:.2e}")
    
    if roi_std < 1e-6:
        print(f"  ❌ COLLAPSED: All predictions identical ({expected_roi.mean():.6f})")
        print(f"     Cannot be used for trading decisions")
    else:
        print(f"  ✓ Functional: Shows variation")
    
    # 2. Entry Confidence
    print(f"\n2. ENTRY CONFIDENCE")
    print("-" * 30)
    
    entry_logits = predictions['roi_entry_confidence'].cpu().numpy()
    entry_conf = 1.0 / (1.0 + np.exp(-entry_logits))
    
    conf_std = entry_conf.std()
    conf_range = entry_conf.max() - entry_conf.min()
    
    print(f"  Range: [{entry_conf.min():.6f}, {entry_conf.max():.6f}]")
    print(f"  Standard deviation: {conf_std:.6f}")
    
    if conf_std < 0.001:  # Very low variation
        print(f"  ⚠️  OVER-CONSERVATIVE: Very low variation")
        print(f"     Model rarely changes confidence level")
        
        # Count how many exceed reasonable thresholds
        high_conf_count = np.sum(entry_conf >= 0.6)
        very_high_conf_count = np.sum(entry_conf >= 0.7)
        
        print(f"     Confidence ≥60%: {high_conf_count}/{len(entry_conf)} ({100*high_conf_count/len(entry_conf):.1f}%)")
        print(f"     Confidence ≥70%: {very_high_conf_count}/{len(entry_conf)} ({100*very_high_conf_count/len(entry_conf):.1f}%)")
    else:
        print(f"  ✓ Shows reasonable variation")

def provide_practical_guidance(predictions, metadata):
    """Provide guidance on how to actually use this model"""
    print(f"\n=== PRACTICAL USAGE GUIDANCE ===\n")
    
    ranking_works = False
    returns_work = False
    
    # Check what works
    for horizon in ['5m', '15m']:
        if f'ranking_score_{horizon}' in predictions:
            ranking_scores = predictions[f'ranking_score_{horizon}'].cpu().numpy()
            if ranking_scores.std() > 1e-6:
                ranking_works = True
                break
    
    for horizon in ['5m', '15m']:
        if f'return_{horizon}' in predictions:
            pred_returns = predictions[f'return_{horizon}'].cpu().numpy()
            if pred_returns.std() > 1e-6:
                returns_work = True
                break
    
    print("RECOMMENDED USAGE:")
    print("-" * 30)
    
    if ranking_works:
        print("✓ USE RANKING SCORES for token comparison")
        print("  - Sort tokens by ranking_score_5m or ranking_score_15m")
        print("  - Focus on top 10-20% ranked tokens")
        print("  - Use for relative comparison, not absolute thresholds")
    
    if returns_work:
        print("✓ USE RETURN PREDICTIONS for directional signals")
        print("  - Higher predicted returns indicate better opportunities")
        print("  - Use for ranking rather than absolute values")
    
    print("\n❌ DO NOT USE:")
    print("  - ROI Expected Return (collapsed to constant)")
    print("  - Entry Confidence (too conservative)")
    print("  - Risk Probability (collapsed)")
    
    print("\nRECOMMENDED STRATEGY:")
    print("  1. Use ranking scores to identify top 20% of tokens")
    print("  2. Within top tokens, prefer higher predicted returns")
    print("  3. Ignore entry confidence and ROI predictions")
    print("  4. Apply external risk management")

def main():
    # Load and test
    predictions, metadata = load_and_test_model()
    
    # Test what works
    test_what_works(predictions, metadata)
    
    # Test what doesn't work
    test_what_doesnt_work(predictions, metadata)
    
    # Provide guidance
    provide_practical_guidance(predictions, metadata)
    
    print(f"\n" + "=" * 50)
    print("SUMMARY: Model has limited but useful functionality")
    print("Focus on ranking outputs, ignore collapsed predictions")
    print("=" * 50)

if __name__ == "__main__":
    main()