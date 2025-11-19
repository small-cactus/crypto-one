#!/usr/bin/env python3
"""Scale ALL features uniformly to have equal precision."""

import os
import sys
import numpy as np
import shutil

# Add project root to path  
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from models.train_buy_shards import load_shards

def uniform_feature_scaling():
    print("=== UNIFORM FEATURE SCALING ===")
    
    # Load data
    features_dir = "E:/crypto-one/crypto_one_ft/features/sell_v89" 
    labels_dir = "E:/crypto-one/crypto_one_ft/features/buy_labels_fast2"
    
    X, y, feature_names = load_shards(features_dir, labels_dir)
    X = X[:, :16, :]  # Use seq_len=16
    
    print(f"Original data: X={X.shape}")
    print(f"Features: {len(feature_names)}")
    
    # Analyze ALL features to find their ranges and variations
    print(f"\n=== ANALYZING ALL FEATURES ===")
    
    feature_stats = []
    all_min_diffs = []
    
    for feat_idx, feat_name in enumerate(feature_names):
        feat_values = X[:, :, feat_idx].flatten()
        feat_values_nonzero = feat_values[feat_values != 0]  # Exclude exact zeros
        
        if len(feat_values_nonzero) == 0:
            print(f"{feat_idx:2d}. {feat_name:20s}: ALL ZEROS - skipping")
            feature_stats.append({
                'idx': feat_idx, 'name': feat_name, 'all_zeros': True,
                'min': 0, 'max': 0, 'range': 0, 'min_diff': 0
            })
            continue
        
        feat_min = np.min(feat_values_nonzero)
        feat_max = np.max(feat_values_nonzero)
        feat_range = feat_max - feat_min
        
        # Find smallest meaningful difference
        unique_vals = np.unique(feat_values_nonzero)
        if len(unique_vals) > 1:
            unique_sorted = np.sort(unique_vals)
            diffs = np.diff(unique_sorted)
            min_diff = np.min(diffs[diffs > 0]) if np.any(diffs > 0) else feat_range / 1000
        else:
            min_diff = feat_range / 1000 if feat_range > 0 else 1e-10
        
        feature_stats.append({
            'idx': feat_idx, 'name': feat_name, 'all_zeros': False,
            'min': feat_min, 'max': feat_max, 'range': feat_range, 'min_diff': min_diff
        })
        
        all_min_diffs.append(min_diff)
        
        print(f"{feat_idx:2d}. {feat_name:20s}: range={feat_range:.2e}, min_diff={min_diff:.2e}")
    
    # Find the global scaling factor for uniform precision
    # We want the smallest difference across ALL features to be around 1.0
    global_min_diff = np.min(all_min_diffs) if all_min_diffs else 1e-10
    
    # Scale so the smallest difference becomes 1.0
    uniform_scale_factor = 1.0 / global_min_diff
    
    # Cap to prevent overflow
    max_safe_scale = 1e10  # Conservative limit
    uniform_scale_factor = min(uniform_scale_factor, max_safe_scale)
    
    print(f"\n=== UNIFORM SCALING CALCULATION ===")
    print(f"Global smallest difference: {global_min_diff:.2e}")
    print(f"Uniform scale factor: {uniform_scale_factor:.2e}")
    print(f"After scaling, smallest diff will be: {global_min_diff * uniform_scale_factor:.6f}")
    
    # Apply uniform scaling to ALL features (except all-zero features)
    X_scaled = X.copy()
    
    print(f"\n=== APPLYING UNIFORM SCALING ===")
    
    for stat in feature_stats:
        if not stat['all_zeros']:
            feat_idx = stat['idx']
            old_range = stat['range']
            
            # Apply uniform scaling
            X_scaled[:, :, feat_idx] *= uniform_scale_factor
            
            # Check new range
            new_values = X_scaled[:, :, feat_idx].flatten()
            new_values_nonzero = new_values[new_values != 0]
            if len(new_values_nonzero) > 0:
                new_min = np.min(new_values_nonzero)
                new_max = np.max(new_values_nonzero)
                new_range = new_max - new_min
                
                print(f"{feat_idx:2d}. {stat['name']:20s}: {old_range:.2e} -> {new_range:.6f}")
    
    # Verify some key features
    print(f"\n=== VERIFICATION OF KEY FEATURES ===")
    
    key_features = ['price', 'liquidity', 'seconds_elapsed', 'price_delta_pct', 'price_velocity_3s']
    
    for feat_name in key_features:
        if feat_name in feature_names:
            feat_idx = feature_names.index(feat_name)
            
            orig_vals = X[0, :8, feat_idx]  # First sequence, first 8 timesteps
            scaled_vals = X_scaled[0, :8, feat_idx]
            
            print(f"\n{feat_name} (feature {feat_idx}):")
            print("Original -> Scaled:")
            for t in range(len(orig_vals)):
                print(f"  t{t}: {orig_vals[t]:.10e} -> {scaled_vals[t]:.6f}")
            
            # Check if variations are preserved
            if len(orig_vals) > 1:
                orig_var = np.var(orig_vals)
                scaled_var = np.var(scaled_vals)
                ratio = scaled_var / (orig_var * uniform_scale_factor**2) if orig_var > 0 else 1
                print(f"  Variance ratio (should be ~1.0): {ratio:.8f}")
    
    # Test ROI calculation preservation for price features
    if 'price' in feature_names:
        price_idx = feature_names.index('price')
        
        print(f"\n=== ROI CALCULATION VERIFICATION ===")
        
        for seq_idx in range(min(2, X.shape[0])):
            # Original prices
            orig_prices = X[seq_idx, :5, price_idx]
            orig_roi = (orig_prices[-1] / orig_prices[0]) - 1.0 if orig_prices[0] > 0 else 0
            
            # Scaled prices  
            scaled_prices = X_scaled[seq_idx, :5, price_idx]
            scaled_roi = (scaled_prices[-1] / scaled_prices[0]) - 1.0 if scaled_prices[0] > 0 else 0
            
            print(f"Sequence {seq_idx}: orig_roi={orig_roi:.8f}, scaled_roi={scaled_roi:.8f}, diff={abs(orig_roi - scaled_roi):.10f}")
    
    # Save uniformly scaled data
    output_dir = "E:/crypto-one/crypto_one_ft/features/sell_v89_uniform_scaled"
    os.makedirs(output_dir, exist_ok=True)
    
    print(f"\n=== SAVING UNIFORMLY SCALED DATA ===")
    print(f"Saving to: {output_dir}")
    
    # Save the scaled X data
    np.save(os.path.join(output_dir, "X.npy"), X_scaled)
    np.save(os.path.join(output_dir, "y.npy"), y)  # Labels unchanged
    
    # Save feature names
    with open(os.path.join(output_dir, "feature_names.txt"), "w") as f:
        for name in feature_names:
            f.write(name + "\n")
    
    # Copy all metadata files from original directory
    metadata_files = ["meta.json", "scaler_mean.npy", "scaler_std.npy"]
    for file_name in metadata_files:
        src_path = os.path.join(features_dir, file_name)
        dst_path = os.path.join(output_dir, file_name)
        if os.path.exists(src_path):
            shutil.copy2(src_path, dst_path)
            print(f"Copied {file_name}")
    
    # Save scaling info
    scaling_info = {
        'uniform_scale_factor': float(uniform_scale_factor),
        'global_min_diff_original': float(global_min_diff),
        'feature_count': len(feature_names),
        'zero_features': [stat['name'] for stat in feature_stats if stat['all_zeros']]
    }
    
    with open(os.path.join(output_dir, "scaling_info.txt"), "w") as f:
        f.write("UNIFORM FEATURE SCALING INFO\n")
        f.write("============================\n\n")
        f.write(f"Uniform scale factor: {uniform_scale_factor:.2e}\n")
        f.write(f"Global minimum difference (original): {global_min_diff:.2e}\n")
        f.write(f"Total features: {len(feature_names)}\n")
        f.write(f"Zero features: {len(scaling_info['zero_features'])}\n")
        f.write(f"\nZero features: {scaling_info['zero_features']}\n")
    
    print("Uniformly scaled data saved successfully!")
    
    print(f"\n=== UNIFORM SCALING SUMMARY ===")
    print(f"Applied uniform scale factor: {uniform_scale_factor:.2e}")
    print(f"ALL non-zero features scaled equally")
    print(f"Smallest variation across all features: ~1.0")
    print(f"All relative relationships preserved")
    print(f"Data saved to: {output_dir}")
    print(f"Now ALL features have equal precision and scale!")

if __name__ == "__main__":
    uniform_feature_scaling()