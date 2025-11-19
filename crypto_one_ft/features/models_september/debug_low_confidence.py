#!/usr/bin/env python3
"""
Debug script to identify why the model has very low confidence (max 59.6%).
This is a FAST debugging approach focusing on the most likely root causes.
"""

import torch
import torch.nn.functional as F
import numpy as np
import pandas as pd
from pathlib import Path
import warnings
warnings.filterwarnings('ignore')

from transformer_model import create_model

def analyze_targets():
    """Quick analysis of training targets to see if they make sense"""
    print("=== TARGET DISTRIBUTION ANALYSIS ===")
    
    metadata = pd.read_parquet('model_metadata.parquet')
    print(f"Metadata shape: {metadata.shape}")
    print(f"Columns: {list(metadata.columns)}")
    
    # Check return columns
    return_cols = [col for col in metadata.columns if 'return_' in col]
    print(f"\nReturn columns: {return_cols}")
    
    for col in return_cols:
        values = metadata[col].dropna()
        if len(values) > 0:
            print(f"\n{col}:")
            print(f"  Count: {len(values)}")
            print(f"  Mean: {values.mean():.3f}%")
            print(f"  Std: {values.std():.3f}%")
            print(f"  Range: [{values.min():.1f}%, {values.max():.1f}%]")
            print(f"  Positive: {(values > 0).mean()*100:.1f}%")
            print(f"  >1% gains: {(values > 1).mean()*100:.1f}%")
            print(f"  >5% gains: {(values > 5).mean()*100:.1f}%")
            print(f"  >10% gains: {(values > 10).mean()*100:.1f}%")
    
    # Check if ROI targets exist
    roi_cols = [col for col in metadata.columns if any(x in col for x in ['should_enter', 'entry_quality', 'actual_roi'])]
    print(f"\nROI target columns: {roi_cols}")
    
    if 'should_enter' in metadata.columns:
        should_enter = metadata['should_enter']
        print(f"\nShould Enter Analysis:")
        print(f"  Entry rate: {should_enter.mean()*100:.1f}%")
        print(f"  Total entries: {should_enter.sum()}/{len(should_enter)}")
        
    if 'actual_roi_10m' in metadata.columns:
        roi = metadata['actual_roi_10m'].dropna()
        print(f"\nActual ROI Analysis:")
        print(f"  Mean ROI: {roi.mean():.2f}%")
        print(f"  Std ROI: {roi.std():.2f}%")
        print(f"  Range: [{roi.min():.1f}%, {roi.max():.1f}%]")
        
    # Check hazard targets
    if 'hazard_event_index_30m' in metadata.columns:
        hazard = metadata['hazard_event_index_30m']
        print(f"\nHazard Event Distribution:")
        for i in range(0, min(31, hazard.max()+1)):
            count = (hazard == i).sum()
            pct = count / len(hazard) * 100
            if count > 0:
                print(f"  Class {i}: {count} ({pct:.1f}%)")

def analyze_model_outputs():
    """Load model and analyze its predictions on actual data"""
    print("\n=== MODEL OUTPUT ANALYSIS ===")
    
    # Load the model
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    
    # Load data first to get dimensions
    X = np.load('model_features.npy')
    A = np.load('model_attention.npy') 
    print(f"Data shapes: X{X.shape}, A{A.shape}")
    
    # Create model with same architecture as training
    N, M, S, F = X.shape
    model = create_model(
        input_dim=F,
        hidden_dim=64,
        num_layers=4,
        num_heads=4,
        num_groups=64,
        hazard_horizon=30,
        max_minutes=M,
        seconds_per_minute=S
    )
    
    # Load weights
    model.load_state_dict(torch.load('best_model.pt', map_location=device))
    model.eval()
    model = model.to(device)
    
    print(f"Model loaded: {sum(p.numel() for p in model.parameters()):,} parameters")
    
    # Test on a batch of data
    batch_size = 16
    indices = np.random.choice(len(X), batch_size, replace=False)
    
    x_batch = torch.tensor(X[indices], dtype=torch.float64).to(device)
    a_batch = torch.tensor(A[indices], dtype=torch.float64).to(device)
    token_ids = torch.arange(batch_size).to(device)
    
    with torch.no_grad():
        outputs = model(x_batch, attention_weights=a_batch, token_ids=token_ids)
        predictions = outputs['predictions']
        
    print("\nModel Predictions Analysis:")
    
    # Check ROI predictions
    roi_keys = [k for k in predictions.keys() if 'roi_' in k]
    print(f"\nROI prediction keys: {roi_keys}")
    
    for key in roi_keys:
        if key in predictions:
            pred = predictions[key].cpu().numpy()
            print(f"\n{key}:")
            print(f"  Shape: {pred.shape}")
            print(f"  Range: [{pred.min():.4f}, {pred.max():.4f}]")
            print(f"  Mean: {pred.mean():.4f}")
            print(f"  Std: {pred.std():.4f}")
            
            # For entry confidence, convert logits to probabilities
            if 'entry_confidence' in key:
                probs = torch.sigmoid(torch.tensor(pred)).numpy()
                print(f"  As probabilities: [{probs.min():.4f}, {probs.max():.4f}]")
                print(f"  Above 0.5: {(probs > 0.5).sum()}/{len(probs)} ({(probs > 0.5).mean()*100:.1f}%)")
                print(f"  Above 0.7: {(probs > 0.7).sum()}/{len(probs)} ({(probs > 0.7).mean()*100:.1f}%)")
                print(f"  Above 0.9: {(probs > 0.9).sum()}/{len(probs)} ({(probs > 0.9).mean()*100:.1f}%)")
    
    # Check traditional hazard predictions  
    hazard_keys = [k for k in predictions.keys() if 'hazard_' in k]
    print(f"\nHazard prediction keys: {hazard_keys}")
    
    for key in hazard_keys:
        if key in predictions:
            pred = predictions[key].cpu().numpy()
            print(f"\n{key}:")
            print(f"  Shape: {pred.shape}")
            if 'logits' not in key:  # Already probabilities
                print(f"  Range: [{pred.min():.4f}, {pred.max():.4f}]")
                print(f"  Mean: {pred.mean():.4f}")

def check_loss_function_weights():
    """Analyze the loss function weights to see if they're balanced correctly"""
    print("\n=== LOSS FUNCTION ANALYSIS ===")
    
    from train_model import ROIOptimizedLoss, TradingLoss
    
    # Check ROI loss weights
    roi_loss = ROIOptimizedLoss(roi_horizon=10, w_roi=0.3, w_entry=1.0, w_risk=0.1, w_confidence=0.05)
    print("ROI Loss Weights:")
    print(f"  w_roi: {roi_loss.w_roi}")
    print(f"  w_entry: {roi_loss.w_entry}")
    print(f"  w_risk: {roi_loss.w_risk}")
    print(f"  w_confidence: {roi_loss.w_confidence}")
    
    # Check traditional loss weights
    trad_loss = TradingLoss(horizons=[1,5,15,25], hazard_horizon=30, w_hazard=1.0, w_rank=0.2, w_ret=0.05)
    print(f"\nTraditional Loss Weights:")
    print(f"  w_hazard: {trad_loss.w_hazard}")
    print(f"  w_rank: {trad_loss.w_rank}")
    print(f"  w_ret: {trad_loss.w_ret}")
    print(f"  hazard_class_weights: {trad_loss.hazard_class_weights}")

def check_model_initialization():
    """Check if model initialization might be causing low confidence"""
    print("\n=== MODEL INITIALIZATION ANALYSIS ===")
    
    # Create a fresh model to see initial predictions
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    X = np.load('model_features.npy')
    
    N, M, S, F = X.shape
    fresh_model = create_model(
        input_dim=F,
        hidden_dim=64,
        num_layers=4,
        num_heads=4,
        num_groups=64,
        hazard_horizon=30,
        max_minutes=M,
        seconds_per_minute=S
    )
    fresh_model.eval()
    fresh_model = fresh_model.to(device)
    
    # Test fresh model predictions
    x_sample = torch.tensor(X[:4], dtype=torch.float64).to(device)
    a_sample = torch.ones((4, M, S), dtype=torch.float64).to(device) * 0.1
    token_ids = torch.arange(4).to(device)
    
    with torch.no_grad():
        fresh_outputs = model(x_sample, attention_weights=a_sample, token_ids=token_ids)
        fresh_predictions = fresh_outputs['predictions']
    
    print("Fresh Model (Random Init) Predictions:")
    for key in ['roi_entry_confidence', 'roi_expected_return']:
        if key in fresh_predictions:
            pred = fresh_predictions[key].cpu().numpy()
            print(f"  {key}: range [{pred.min():.4f}, {pred.max():.4f}], mean {pred.mean():.4f}")
            
            if 'entry_confidence' in key:
                probs = torch.sigmoid(torch.tensor(pred)).numpy()
                print(f"    As probabilities: [{probs.min():.4f}, {probs.max():.4f}]")

def main():
    """Run all debugging checks"""
    print("DEBUGGING LOW CONFIDENCE ISSUE")
    print("=" * 50)
    
    try:
        analyze_targets()
    except Exception as e:
        print(f"Target analysis failed: {e}")
    
    try:
        analyze_model_outputs()
    except Exception as e:
        print(f"Model output analysis failed: {e}")
    
    try:
        check_loss_function_weights()
    except Exception as e:
        print(f"Loss function analysis failed: {e}")
    
    try:
        check_model_initialization()
    except Exception as e:
        print(f"Model initialization analysis failed: {e}")
    
    print("\n=== HYPOTHESIS FOR LOW CONFIDENCE ===")
    print("Likely causes:")
    print("1. LOSS FUNCTION IMBALANCE: w_entry=1.0 vs w_roi=0.3 - entry head dominant")
    print("2. TARGET IMBALANCE: 'should_enter' might be mostly zeros (low entry rate)")
    print("3. INITIALIZATION: ROI heads might be initialized too conservatively")
    print("4. DATA SCALING: Input features or targets might be poorly scaled")
    print("5. TRAINING COLLAPSE: Model learned to be conservative due to penalty")

if __name__ == "__main__":
    main()