#!/usr/bin/env python3
"""Examine prices with full decimal precision to see actual values."""

import os
import sys
import numpy as np

# Add project root to path  
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from models.train_buy_shards import load_shards

def examine_full_precision():
    print("=== EXAMINING PRICES WITH FULL PRECISION ===")
    
    # Load data
    features_dir = "E:/crypto-one/crypto_one_ft/features/sell_v89" 
    labels_dir = "E:/crypto-one/crypto_one_ft/features/buy_labels_fast2"
    
    X, y, feature_names = load_shards(features_dir, labels_dir)
    X = X[:, :16, :]  # Use seq_len=16
    
    print(f"Data loaded: X={X.shape}")
    
    # Find price feature
    price_idx = feature_names.index('price')
    buy_price_idx = feature_names.index('buy_price')
    
    print(f"\nPrice feature is at index {price_idx}")
    print(f"Buy_price feature is at index {buy_price_idx}")
    
    # Look at first few sequences with FULL precision
    print("\n=== PRICE VALUES WITH FULL PRECISION ===")
    
    for seq_idx in range(min(5, X.shape[0])):
        print(f"\n--- Sequence {seq_idx} ---")
        
        # Get price values with full precision
        price_values = X[seq_idx, :10, price_idx]  # First 10 timesteps
        buy_price_values = X[seq_idx, :10, buy_price_idx]  # First 10 timesteps
        
        print("PRICE values (full precision):")
        for t, price in enumerate(price_values):
            print(f"  t{t}: {price:.15f}")
        
        print("BUY_PRICE values (full precision):")
        for t, buy_price in enumerate(buy_price_values):
            print(f"  t{t}: {buy_price:.15f}")
        
        # Check if there's actual variation
        price_std = np.std(price_values)
        buy_price_std = np.std(buy_price_values)
        
        print(f"Price std dev: {price_std:.15f}")
        print(f"Buy_price std dev: {buy_price_std:.15f}")
        
        # Calculate price ranges
        price_min = np.min(price_values)
        price_max = np.max(price_values)
        price_range = price_max - price_min
        
        print(f"Price range: {price_min:.15f} to {price_max:.15f} (diff: {price_range:.15f})")
        
        # Check if variations are meaningful for ROI calculation
        if price_range > 0:
            max_roi = (price_max / price_min) - 1.0 if price_min > 0 else 0
            print(f"Max possible ROI in this sequence: {max_roi:.6f} ({max_roi*100:.3f}%)")
    
    # Check across multiple sequences to see if there are any meaningful price differences
    print("\n=== CHECKING PRICE VARIATION ACROSS SEQUENCES ===")
    
    # Sample prices from first timestep of multiple sequences
    first_timestep_prices = []
    for seq_idx in range(min(100, X.shape[0])):
        price = X[seq_idx, 0, price_idx]
        first_timestep_prices.append(price)
    
    first_timestep_prices = np.array(first_timestep_prices)
    
    print("First timestep prices across sequences (full precision):")
    print(f"Min: {np.min(first_timestep_prices):.15f}")
    print(f"Max: {np.max(first_timestep_prices):.15f}")
    print(f"Mean: {np.mean(first_timestep_prices):.15f}")
    print(f"Std: {np.std(first_timestep_prices):.15f}")
    print(f"Range: {np.max(first_timestep_prices) - np.min(first_timestep_prices):.15f}")
    
    # Show some actual values
    print("\nSample of first timestep prices:")
    for i in range(min(10, len(first_timestep_prices))):
        print(f"  Seq {i}: {first_timestep_prices[i]:.15f}")
    
    # Check if these tiny differences can create meaningful ROI calculations
    if np.std(first_timestep_prices) > 0:
        min_price = np.min(first_timestep_prices)
        max_price = np.max(first_timestep_prices)
        if min_price > 0:
            max_roi_between_seqs = (max_price / min_price) - 1.0
            print(f"\nMax ROI difference between sequences: {max_roi_between_seqs:.6f} ({max_roi_between_seqs*100:.4f}%)")
            
            if max_roi_between_seqs < 0.001:  # Less than 0.1% difference
                print("*** ISSUE: Price differences are too small for meaningful ROI calculations! ***")
            else:
                print("Price differences might be sufficient for ROI calculations.")
    
    # Also check if price_delta_pct gives us the real price signal
    print("\n=== COMPARING WITH PRICE_DELTA_PCT ===")
    
    price_delta_idx = feature_names.index('price_delta_pct')
    
    for seq_idx in range(min(2, X.shape[0])):
        print(f"\n--- Sequence {seq_idx} ---")
        
        prices = X[seq_idx, :8, price_idx]
        price_deltas = X[seq_idx, :8, price_delta_idx]
        
        print("Absolute prices vs Delta percentages:")
        for t in range(len(prices)):
            print(f"  t{t}: price={prices[t]:.15f}, delta_pct={price_deltas[t]:.6f}%")
        
        # Try to reconstruct prices from deltas
        if len(price_deltas) > 0:
            reconstructed_prices = []
            base_price = prices[0]  # Use first price as base
            
            reconstructed_prices.append(base_price)
            current_price = base_price
            
            for t in range(1, len(price_deltas)):
                # Apply delta to get next price
                delta_pct = price_deltas[t] / 100.0  # Convert percentage to decimal
                new_price = current_price * (1 + delta_pct)
                reconstructed_prices.append(new_price)
                current_price = new_price
            
            print("Reconstructed prices from deltas:")
            for t, recon_price in enumerate(reconstructed_prices):
                print(f"  t{t}: {recon_price:.15f}")
            
            # Check if reconstructed prices have meaningful variation
            recon_std = np.std(reconstructed_prices)
            recon_range = np.max(reconstructed_prices) - np.min(reconstructed_prices)
            print(f"Reconstructed price std: {recon_std:.15f}")
            print(f"Reconstructed price range: {recon_range:.15f}")
            
            if len(reconstructed_prices) > 1:
                min_recon = np.min(reconstructed_prices)
                max_recon = np.max(reconstructed_prices)
                if min_recon > 0:
                    max_roi_recon = (max_recon / min_recon) - 1.0
                    print(f"Max ROI with reconstructed prices: {max_roi_recon:.6f} ({max_roi_recon*100:.3f}%)")

if __name__ == "__main__":
    examine_full_precision()