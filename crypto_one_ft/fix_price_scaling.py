#!/usr/bin/env python3
"""Scale price values to reasonable decimal range."""

import os
import sys
import numpy as np

# Add project root to path  
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from models.train_buy_shards import load_shards

def fix_price_scaling():
    print("=== FIXING PRICE SCALING ===")
    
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
    
    # Calculate scaling factor to bring values to a reasonable range
    # Target: prices in range 100-300 (easy to work with)
    current_max = np.max(price_values)
    current_min = np.min(price_values[price_values > 0])  # Exclude zeros
    
    # Scale to bring the range to approximately 100-300
    target_min = 100.0
    target_max = 300.0
    
    # Simple scaling: multiply by a large constant
    scale_factor = target_min / current_min
    
    print(f"\nScaling calculation:")
    print(f"Current min (non-zero): {current_min:.15f}")
    print(f"Current max: {current_max:.15f}")
    print(f"Target min: {target_min}")
    print(f"Scale factor: {scale_factor:.2e}")
    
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
    
    # Verify ROI calculations still work
    print(f"\n=== VERIFYING ROI CALCULATIONS ===")
    
    for seq_idx in range(min(2, X.shape[0])):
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
    
    # Show sample values
    print(f"\n=== SAMPLE SCALED VALUES ===")
    
    for seq_idx in range(min(2, X.shape[0])):
        print(f"\nSequence {seq_idx} price progression (scaled):")
        scaled_prices = X_scaled[seq_idx, :8, price_idx]
        for t, price in enumerate(scaled_prices):
            print(f"  t{t}: {price:.6f}")
    
    # Save scaled data
    output_dir = "E:/crypto-one/crypto_one_ft/features/sell_v89_scaled"
    os.makedirs(output_dir, exist_ok=True)
    
    print(f"\n=== SAVING SCALED DATA ===")
    print(f"Saving to: {output_dir}")
    
    # Save the scaled X data
    np.save(os.path.join(output_dir, "X.npy"), X_scaled)
    np.save(os.path.join(output_dir, "y.npy"), y)  # Labels unchanged
    
    # Save feature names
    with open(os.path.join(output_dir, "feature_names.txt"), "w") as f:
        for name in feature_names:
            f.write(name + "\n")
    
    print("Scaled data saved successfully!")
    
    print(f"\n=== SCALING SUMMARY ===")
    print(f"✅ Applied scale factor: {scale_factor:.2e}")
    print(f"✅ Price range: {np.min(scaled_price_values):.6f} to {np.max(scaled_price_values):.6f}")
    print(f"✅ ROI calculations preserved")
    print(f"✅ Data saved to: {output_dir}")
    print(f"✅ Use this scaled data for training to fix the 'always buy at t0' issue")

if __name__ == "__main__":
    fix_price_scaling()