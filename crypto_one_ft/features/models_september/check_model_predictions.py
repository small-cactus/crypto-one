#!/usr/bin/env python3
"""
Check if the model is making meaningful predictions vs constant outputs
"""

import pandas as pd
import numpy as np
import torch
from transformer_model import create_model
import warnings
warnings.filterwarnings('ignore')

def quick_model_check():
    """Check if model makes varying predictions"""
    
    try:
        print("Loading model...")
        model = create_model(input_dim=32, hidden_dim=64, num_layers=4, num_heads=4, num_groups=64)
        model = model.double()
        model.load_state_dict(torch.load('best_model.pt', map_location='cpu'))
        model.eval()
        print("✓ Model loaded")
        
        print("Loading data...")
        X = np.load('model_features.npy').astype(np.float64)
        A = np.load('model_attention.npy').astype(np.float64)
        metadata = pd.read_parquet('model_metadata.parquet')
        print(f"✓ Data loaded: {X.shape}")
        
        # Test on 100 random samples
        indices = np.random.choice(len(X), 100, replace=False)
        predictions = []
        
        print("Making predictions...")
        with torch.no_grad():
            for i in indices[:20]:  # Just 20 for speed
                seq = torch.tensor(X[i:i+1])
                att = torch.tensor(A[i:i+1])
                output = model(seq, attention_weights=att)
                pred = output['predictions']
                
                entry_conf = float(pred['roi_entry_confidence'].item())
                expected_roi = float(pred['roi_expected_return'].item())
                conf_prob = 1 / (1 + np.exp(-entry_conf))
                
                predictions.append({
                    'entry_conf': entry_conf,
                    'expected_roi': expected_roi,
                    'conf_prob': conf_prob,
                    'actual_1m': metadata.iloc[i]['return_1m']
                })
        
        pred_df = pd.DataFrame(predictions)
        
        print(f"\n=== MODEL PREDICTION ANALYSIS (20 samples) ===")
        print(f"Entry Confidence (logit): {pred_df['entry_conf'].min():.3f} to {pred_df['entry_conf'].max():.3f}")
        print(f"Entry Confidence (prob): {pred_df['conf_prob'].min():.3f} to {pred_df['conf_prob'].max():.3f}")
        print(f"Expected ROI: {pred_df['expected_roi'].min():.4f}% to {pred_df['expected_roi'].max():.4f}%")
        print(f"Expected ROI std: {pred_df['expected_roi'].std():.4f}%")
        
        # Check if predictions vary
        roi_variance = pred_df['expected_roi'].var()
        conf_variance = pred_df['conf_prob'].var()
        
        print(f"\nVariance check:")
        print(f"ROI variance: {roi_variance:.6f}")
        print(f"Confidence variance: {conf_variance:.6f}")
        
        if roi_variance < 1e-6:
            print("⚠️  Model appears to make CONSTANT predictions (no learning)")
        else:
            print("✓ Model makes varying predictions")
            
        # Check correlation with actual returns
        if len(pred_df) > 5:
            from scipy.stats import pearsonr, spearmanr
            
            # Remove extreme outliers from actual returns
            actual_clean = pred_df['actual_1m'][(pred_df['actual_1m'] > -50) & (pred_df['actual_1m'] < 100)]
            pred_clean = pred_df['expected_roi'][(pred_df['actual_1m'] > -50) & (pred_df['actual_1m'] < 100)]
            
            if len(actual_clean) > 5:
                corr_p, p_val_p = pearsonr(pred_clean, actual_clean)
                corr_s, p_val_s = spearmanr(pred_clean, actual_clean)
                
                print(f"\nCorrelation with actual 1m returns:")
                print(f"Pearson correlation: {corr_p:.3f} (p={p_val_p:.3f})")
                print(f"Spearman correlation: {corr_s:.3f} (p={p_val_s:.3f})")
                
                if abs(corr_p) > 0.1:
                    print("✓ Some correlation detected")
                else:
                    print("⚠️  Very weak correlation with actual returns")
        
        return pred_df
        
    except Exception as e:
        print(f"Error: {e}")
        return None

if __name__ == "__main__":
    quick_model_check()