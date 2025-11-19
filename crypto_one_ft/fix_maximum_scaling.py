#!/usr/bin/env python3
"""Scale price values to maximum precision to capture all variations."""

import os
import sys
import numpy as np
import shutil

# Add project root to path  
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from models.train_buy_shards import load_shards

def fix_maximum_scaling():
    print("=== FIXING MAXIMUM PRECISION SCALING ===")
    
    # Load data
    features_dir = "E:/crypto-one/crypto_one_ft/features/sell_v89" 
    labels_dir = "E:/crypto-one/crypto_one_ft/features/buy_labels_fast2"
    
    X, y, feature_names = load_shards(features_dir, labels_dir)
    X = X[:, :16, :]  # Use seq_len=16
    
    print(f"Original data: X={X.shape}")
    
    # Find price-related features
    price_idx = feature_names.index('price')
    buy_price_idx = feature_names.index('buy_price')
    
    print(f"Price feature at index {price_idx}")
    print(f"Buy_price feature at index {buy_price_idx}")
    
    # Check current price ranges
    price_values = X[:, :, price_idx].flatten()
    buy_price_values = X[:, :, buy_price_idx].flatten()
    
    print(f"\nOriginal price ranges:")
    print(f"Price: min={np.min(price_values):.15f}, max={np.max(price_values):.15f}")
    print(f"Buy_price: min={np.min(buy_price_values):.15f}, max={np.max(buy_price_values):.15f}")
    
    # Calculate the range of variations
    price_range = np.max(price_values) - np.min(price_values[price_values > 0])
    print(f"Price variation range: {price_range:.15f}")
    
    # Find the smallest meaningful difference
    unique_prices = np.unique(price_values[price_values > 0])
    unique_prices_sorted = np.sort(unique_prices)
    
    if len(unique_prices_sorted) > 1:
        min_diff = np.min(np.diff(unique_prices_sorted)[np.diff(unique_prices_sorted) > 0])
        print(f"Smallest price difference: {min_diff:.15f}")
    else:
        min_diff = price_range / 1000  # fallback
    
    # Scale to maximum precision: make the smallest difference = 1.0
    # This means every variation will be clearly visible
    scale_factor = 1.0 / min_diff
    
    # But cap it to prevent overflow (use reasonable maximum)
    max_scale = 1e12  # Prevent extreme scaling
    scale_factor = min(scale_factor, max_scale)
    
    print(f"\nMaximum precision scaling:")
    print(f"Smallest difference: {min_diff:.15f}")
    print(f"Scale factor: {scale_factor:.2e}")
    print(f"After scaling, smallest difference will be: {min_diff * scale_factor:.6f}")
    
    # Apply scaling
    X_scaled = X.copy()
    X_scaled[:, :, price_idx] *= scale_factor
    X_scaled[:, :, buy_price_idx] *= scale_factor
    
    # Check results
    scaled_price_values = X_scaled[:, :, price_idx].flatten()
    scaled_buy_price_values = X_scaled[:, :, buy_price_idx].flatten()
    
    print(f"\nScaled price ranges:")
    print(f"Price: min={np.min(scaled_price_values):.6f}, max={np.max(scaled_price_values):.6f}")
    print(f"Buy_price: min={np.min(scaled_buy_price_values):.6f}, max={np.max(scaled_buy_price_values):.6f}")
    
    # Check the actual variations are now visible
    scaled_unique = np.unique(scaled_price_values[scaled_price_values > 0])
    scaled_unique_sorted = np.sort(scaled_unique)
    
    if len(scaled_unique_sorted) > 1:
        scaled_min_diff = np.min(np.diff(scaled_unique_sorted)[np.diff(scaled_unique_sorted) > 0])
        print(f"Smallest scaled difference: {scaled_min_diff:.6f}")
    
    # Verify ROI calculations still work  
    print(f"\n=== VERIFYING ROI CALCULATIONS ===")
    
    for seq_idx in range(min(3, X.shape[0])):
        print(f"\nSequence {seq_idx}:")
        
        # Original prices
        orig_prices = X[seq_idx, :8, price_idx]
        orig_final = orig_prices[-1]
        orig_first = orig_prices[0]
        orig_roi = (orig_final / orig_first) - 1.0 if orig_first > 0 else 0
        
        # Scaled prices  
        scaled_prices = X_scaled[seq_idx, :8, price_idx]
        scaled_final = scaled_prices[-1]
        scaled_first = scaled_prices[0]
        scaled_roi = (scaled_final / scaled_first) - 1.0 if scaled_first > 0 else 0
        
        print(f"  Original: first={orig_first:.15f}, final={orig_final:.15f}, ROI={orig_roi:.6f}")
        print(f"  Scaled:   first={scaled_first:.6f}, final={scaled_final:.6f}, ROI={scaled_roi:.6f}")
        print(f"  ROI difference: {abs(orig_roi - scaled_roi):.10f} (should be ~0)")
        
        # Show price progression to see variations
        print(f"  Scaled price progression:")
        for t, price in enumerate(scaled_prices):
            print(f"    t{t}: {price:.6f}")
        
        # Calculate price differences between timesteps
        print(f"  Price changes between timesteps:")
        for t in range(1, len(scaled_prices)):
            diff = scaled_prices[t] - scaled_prices[t-1]
            pct_change = (diff / scaled_prices[t-1]) * 100 if scaled_prices[t-1] > 0 else 0
            print(f"    t{t-1}->t{t}: {diff:+.6f} ({pct_change:+.3f}%)")
    
    # Save scaled data with all required files
    output_dir = "E:/crypto-one/crypto_one_ft/features/sell_v89_max_scaled"
    os.makedirs(output_dir, exist_ok=True)
    
    print(f"\n=== SAVING MAXIMUM SCALED DATA ===")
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
    
    print("Maximum scaled data saved successfully!")
    
    print(f"\n=== MAXIMUM SCALING SUMMARY ===")
    print(f"Applied scale factor: {scale_factor:.2e}")
    print(f"Price range: {np.min(scaled_price_values):.6f} to {np.max(scaled_price_values):.6f}")
    print(f"Smallest variation: {scaled_min_diff:.6f}")
    print(f"ROI calculations preserved")
    print(f"Data saved to: {output_dir}")
    print(f"Even tiny variations are now clearly visible!")

if __name__ == "__main__":
    fix_maximum_scaling()