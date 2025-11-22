#!/usr/bin/env python3
"""Find the actual price data in the feature set."""

import os
import sys
import numpy as np

# Add project root to path  
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from models.train_buy_shards import load_shards

def find_real_price_data():
    print("=== FINDING REAL PRICE DATA ===")
    
    # Load data
    features_dir = "E:/crypto-one/crypto_one_ft/features/sell_v89" 
    labels_dir = "E:/crypto-one/crypto_one_ft/features/buy_labels_fast2"
    
    X, y, feature_names = load_shards(features_dir, labels_dir)
    X = X[:, :16, :]  # Use seq_len=16
    
    print(f"Data loaded: X={X.shape}")
    print(f"Feature names: {feature_names}")
    
    # Check each feature for non-zero variation
    print("\n=== FEATURE ANALYSIS ===")
    
    # Look at first sequence
    seq_0 = X[0]  # [seq_len, features]
    
    print(f"Analyzing first sequence with {len(seq_0)} timesteps and {len(feature_names)} features:")
    
    for feat_idx, feat_name in enumerate(feature_names):
        values = seq_0[:, feat_idx]
        mean_val = np.mean(values)
        std_val = np.std(values)
        min_val = np.min(values)
        max_val = np.max(values)
        
        # Flag features with meaningful variation
        has_variation = std_val > 1e-8
        might_be_price = 'price' in feat_name.lower() or mean_val > 0.01
        
        status = ""
        if has_variation and might_be_price:
            status = " <<<< POTENTIAL PRICE DATA!"
        elif has_variation:
            status = " (has variation)"
        
        print(f"{feat_idx:2d}. {feat_name:20s}: mean={mean_val:12.8f}, std={std_val:12.8f}, "
              f"min={min_val:12.8f}, max={max_val:12.8f}{status}")
    
    # Look at multiple sequences to see if any feature has price-like behavior
    print("\n=== CHECKING PRICE-LIKE BEHAVIOR ===")
    
    # Check first 5 sequences for features that vary and might be prices
    potential_price_features = []
    
    for feat_idx, feat_name in enumerate(feature_names):
        # Get values from first 5 sequences
        values_across_seqs = []
        for seq_idx in range(min(5, X.shape[0])):
            seq_values = X[seq_idx, :, feat_idx]
            values_across_seqs.extend(seq_values)
        
        values_array = np.array(values_across_seqs)
        mean_val = np.mean(values_array)
        std_val = np.std(values_array)
        
        # Check if this looks like price data
        if std_val > 1e-6 and mean_val > 0.001:  # Has variation and reasonable magnitude
            potential_price_features.append((feat_idx, feat_name, mean_val, std_val))
    
    print("Potential price features (with variation and reasonable values):")
    for feat_idx, feat_name, mean_val, std_val in potential_price_features:
        print(f"  {feat_idx:2d}. {feat_name:20s}: mean={mean_val:12.8f}, std={std_val:12.8f}")
    
    # Show some actual values from promising features
    if potential_price_features:
        print("\n=== SAMPLE VALUES FROM POTENTIAL PRICE FEATURES ===")
        
        for feat_idx, feat_name, _, _ in potential_price_features[:3]:  # Top 3 candidates
            print(f"\nFeature {feat_idx}: {feat_name}")
            print("Values from first sequence (first 8 timesteps):")
            
            seq_values = X[0, :8, feat_idx]
            for t, val in enumerate(seq_values):
                print(f"  t{t}: {val:.8f}")
    
    # Check the original price feature specifically
    print("\n=== ORIGINAL PRICE FEATURE ANALYSIS ===")
    
    if 'price' in feature_names:
        price_idx = feature_names.index('price')
        print(f"Original 'price' feature is at index {price_idx}")
        
        # Check a few sequences
        for seq_idx in range(min(3, X.shape[0])):
            price_vals = X[seq_idx, :5, price_idx]  # First 5 timesteps
            print(f"Sequence {seq_idx} price values: {[f'{p:.8f}' for p in price_vals]}")
    
    return potential_price_features

if __name__ == "__main__":
    find_real_price_data()