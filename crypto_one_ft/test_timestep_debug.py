#!/usr/bin/env python3
"""Test timestep debugging with working model."""

import os
import sys
import torch
import numpy as np

# Add project root to path  
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from models.train_buy_shards import (
    load_shards, split_train_val_indices, 
    run_sell_model_validation_growing
)
from models.ft_transformer_buy import FTBuyModel

def test_timestep_debug():
    print("Loading data...")
    features_dir = "E:/crypto-one/crypto_one_ft/features/sell_v89" 
    labels_dir = "E:/crypto-one/crypto_one_ft/features/buy_labels_fast2"
    
    X, y, feature_names = load_shards(features_dir, labels_dir)
    X = X[:, :16, :]  # Use seq_len=16
    
    print(f"Data loaded: X={X.shape}, y={y.shape}")
    
    # Load the proper full transformer model
    model_path = "E:/crypto-one/crypto_one_ft/models/Buy_V2/proper_full_transformer.pt"
    if not os.path.exists(model_path):
        print(f"Model not found: {model_path}")
        return
    
    print(f"Loading model from {model_path}")
    checkpoint = torch.load(model_path, map_location='cpu')
    
    # Create model with full transformer architecture
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model = FTBuyModel(
        num_dynamic=26, 
        num_context=0,  # No context features
        d_token=32,
        seq_len=16, 
        n_layers=3,
        simple_encoder=False  # Full transformer
    ).to(device)
    
    model.load_state_dict(checkpoint['state_dict'])
    print("Model loaded successfully")
    
    # Load sell model (dummy)
    sell_model_path = "E:/crypto-one/crypto_one_ft/features/sell_v89/ft_sell.pt"
    sell_checkpoint = torch.load(sell_model_path, map_location='cpu')
    
    from models.ft_transformer_sell import FTSellModel
    sell_model = FTSellModel(
        num_dynamic=26,
        num_context=6,
        d_token=8,
        seq_len=16,
        n_layers=2
    ).to(device)
    sell_model.load_state_dict(sell_checkpoint['state_dict'])
    
    # Create validation split
    train_idx, val_idx = split_train_val_indices(X.shape[0], val_frac=0.2, seed=42)
    
    print("Running validation with debug output...")
    results = run_sell_model_validation_growing(
        buy_model=model,
        sell_model=sell_model, 
        val_loader=None,  # Not used
        device=device,
        X_base=X,
        val_indices=val_idx,
        feature_names=feature_names,
        best_thr=0.06  # Match model's learned probability range (0.04-0.08) 
    )
    
    print(f"\nFinal Results: {results}")

if __name__ == "__main__":
    test_timestep_debug()