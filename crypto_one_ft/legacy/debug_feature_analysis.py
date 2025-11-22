#!/usr/bin/env python3
"""Analyze meaningful features to understand why model always buys at t=0."""

import os
import sys
import numpy as np
import torch

# Add project root to path  
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from models.train_buy_shards import load_shards, GrowingSequenceDataset

def analyze_feature_diversity():
    print("=== ANALYZING FEATURE DIVERSITY ===")
    
    # Load data
    features_dir = "E:/crypto-one/crypto_one_ft/features/sell_v89" 
    labels_dir = "E:/crypto-one/crypto_one_ft/features/buy_labels_fast2"
    
    X, y, feature_names = load_shards(features_dir, labels_dir)
    X = X[:, :16, :]  # Use seq_len=16
    
    print(f"Data loaded: X={X.shape}, feature_names={len(feature_names)}")
    print(f"Feature names: {feature_names}")
    
    # Create the dataset to get meaningful features
    train_ds = GrowingSequenceDataset(
        X, y, feature_names,
        max_seq_len=16
    )
    
    # The meaningful features are hardcoded in the dataset
    meaningful_features = [
        'price', 'liquidity', 'seconds_elapsed', 'price_delta_pct', 
        'price_velocity_3s', 'price_accel', 'drawdown_5s', 'buy_price'
    ]
    print(f"\nMeaningful features used: {meaningful_features}")
    print(f"Feature indices: {train_ds._dyn_col_indices}")
    
    # Analyze first 10 sequences
    print("\n=== ANALYZING FIRST 10 SEQUENCES ===")
    
    for seq_idx in range(min(10, X.shape[0])):
        print(f"\n--- Sequence {seq_idx} ---")
        sequence = X[seq_idx]  # [seq_len, features]
        
        # Extract meaningful features
        meaningful_data = sequence[:, train_ds._dyn_col_indices]  # [seq_len, 8]
        
        print(f"Sequence length: {len(sequence)}")
        print("Feature values across timesteps:")
        
        for t in range(min(5, len(meaningful_data))):  # Show first 5 timesteps
            values = meaningful_data[t]
            print(f"  t{t}: {[f'{v:.6f}' for v in values]}")
        
        # Check if features vary within this sequence
        feature_stds = np.std(meaningful_data, axis=0)
        print(f"Feature std devs within sequence: {[f'{std:.8f}' for std in feature_stds]}")
        
        # Check price progression
        price_idx = 0  # Price is first meaningful feature
        prices = meaningful_data[:, price_idx]
        print(f"Price progression: {[f'{p:.8f}' for p in prices[:min(5, len(prices))]]}")
        
        # Calculate what the labeling would give for each timestep
        print("Label analysis for different timesteps:")
        final_price = float(prices[-1])
        
        # Find optimal timestep
        best_roi = -1.0
        best_t = 0
        for t in range(len(prices) - 1):
            buy_price = float(prices[t])
            if buy_price > 0:
                roi = (final_price / buy_price) - 1.0 - 0.002
                if roi > best_roi:
                    best_roi = roi
                    best_t = t
        
        print(f"  Optimal timestep: t{best_t} with ROI: {best_roi:.4f}")
        
        # Show labels for first few timesteps
        for t in range(min(3, len(prices))):
            buy_price = float(prices[t])
            if buy_price > 0:
                current_roi = (final_price / buy_price) - 1.0 - 0.002
                
                # Calculate what label this would get
                if t == best_t:
                    if best_roi > 0:
                        label = min(1.0, 0.8 + best_roi * 2.0)
                    else:
                        label = 0.3
                elif abs(t - best_t) <= 1:
                    if current_roi > 0:
                        label = min(0.8, 0.5 + current_roi)
                    else:
                        label = 0.1
                elif current_roi > best_roi * 0.8:
                    if current_roi > 0:
                        label = min(0.6, 0.3 + current_roi)
                    else:
                        label = 0.05
                else:
                    if current_roi > 0:
                        label = 0.2
                    elif current_roi > best_roi * 0.5:
                        label = 0.02
                    else:
                        label = 0.0
                
                print(f"  t{t}: price={buy_price:.8f}, roi={current_roi:.4f}, label={label:.4f}")
    
    # Check overall feature statistics
    print("\n=== OVERALL FEATURE STATISTICS ===")
    
    # Look at first 1000 sequences
    sample_data = X[:1000]  # [1000, seq_len, features]
    meaningful_sample = sample_data[:, :, train_ds._dyn_col_indices]  # [1000, seq_len, 8]
    
    # Flatten to analyze all timestep-feature combinations
    flattened = meaningful_sample.reshape(-1, meaningful_sample.shape[-1])  # [N, 8]
    
    print("Feature statistics across all timesteps and sequences:")
    for i, feat_name in enumerate(meaningful_features):
        values = flattened[:, i]
        print(f"{feat_name:15s}: mean={np.mean(values):10.6f}, std={np.std(values):10.6f}, "
              f"min={np.min(values):10.6f}, max={np.max(values):10.6f}")
    
    # Check if sequences have identical patterns
    print("\n=== CHECKING FOR IDENTICAL PATTERNS ===")
    
    # Compare first timestep of multiple sequences
    first_timesteps = meaningful_sample[:20, 0, :]  # [20, 8] - first timestep of 20 sequences
    
    print("First timestep values for 20 sequences:")
    for seq_i in range(min(5, len(first_timesteps))):
        values = first_timesteps[seq_i]
        print(f"Seq {seq_i}: {[f'{v:.6f}' for v in values]}")
    
    # Check if they're all the same
    if len(first_timesteps) > 1:
        all_same = np.allclose(first_timesteps[0], first_timesteps[1:], atol=1e-6)
        print(f"Are all first timesteps identical? {all_same}")
        
        if all_same:
            print("*** CRITICAL ISSUE: All sequences have identical first timesteps! ***")
            print("This explains why the model always buys at t=0 with same probability.")

if __name__ == "__main__":
    analyze_feature_diversity()