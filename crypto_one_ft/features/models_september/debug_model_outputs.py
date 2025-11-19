#!/usr/bin/env python3
"""
Debug script to examine the actual model outputs and structure
"""

import numpy as np
import torch
from transformer_model import HierarchicalBuySignalTransformer

def debug_model_outputs():
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    
    # Load model
    model = HierarchicalBuySignalTransformer(
        input_dim=32,
        hidden_dim=64,
        num_layers=4,
        num_heads=4,
        target_horizons=[1, 5, 15, 25],
        hazard_horizon=30
    ).to(device)
    
    model.load_state_dict(torch.load('best_model.pt', map_location=device))
    model.eval()
    
    # Load a sample batch of features
    features = np.load('model_features.npy')
    sample_batch = torch.FloatTensor(features[:2]).to(device)  # Just 2 samples
    
    print(f"Input shape: {sample_batch.shape}")
    
    with torch.no_grad():
        outputs = model(sample_batch)
        
        print("\nModel output structure:")
        for key, value in outputs.items():
            if isinstance(value, torch.Tensor):
                print(f"{key}: shape={value.shape}, dtype={value.dtype}")
                print(f"  Sample values: {value.cpu().numpy().flatten()[:5]}")
                print(f"  Min: {torch.min(value):.6f}, Max: {torch.max(value):.6f}")
                print(f"  Mean: {torch.mean(value):.6f}, Std: {torch.std(value):.6f}")
            else:
                print(f"{key}: {type(value)} - {value}")
            print()

if __name__ == "__main__":
    debug_model_outputs()