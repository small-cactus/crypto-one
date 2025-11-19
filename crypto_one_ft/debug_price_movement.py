#!/usr/bin/env python3
"""Debug price movements in sequences to understand why urgency labeling fails."""

import os
import sys
import numpy as np

# Add project root to path  
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from models.train_buy_shards import load_shards

def debug_price_movement():
    print("=== DEBUGGING PRICE MOVEMENTS IN SEQUENCES ===")
    
    # Load data
    features_dir = "E:/crypto-one/crypto_one_ft/features/sell_v89_uniform_scaled"
    labels_dir = "E:/crypto-one/crypto_one_ft/features/buy_labels_fast2"
    
    X, y, feature_names = load_shards(features_dir, labels_dir)
    
    # Get price index
    price_idx = feature_names.index('price') if 'price' in feature_names else 0
    print(f"Price index: {price_idx}")
    
    # Check first 10 sequences
    print(f"\n=== PRICE ANALYSIS FOR FIRST 10 SEQUENCES ===")
    
    rising_count = 0
    falling_count = 0
    flat_count = 0
    
    for seq_idx in range(min(10, X.shape[0])):
        prices = X[seq_idx, :, price_idx]
        
        # Get key price points
        first_price = float(prices[0])
        min_price = float(np.min(prices))
        max_price = float(np.max(prices))
        final_price = float(prices[-1])
        
        # Calculate movements
        total_movement = (final_price - first_price) / first_price if first_price > 0 else 0
        max_upside = (max_price - min_price) / min_price if min_price > 0 else 0
        best_buy_profit = (final_price - min_price) / min_price if min_price > 0 else 0
        
        # Find min price location
        min_idx = np.argmin(prices)
        
        print(f"\nSequence {seq_idx}:")
        print(f"  First price: {first_price:.6f}")
        print(f"  Min price: {min_price:.6f} (at t={min_idx})")
        print(f"  Max price: {max_price:.6f}")
        print(f"  Final price: {final_price:.6f}")
        print(f"  Total movement: {total_movement*100:.2f}%")
        print(f"  Best buy profit: {best_buy_profit*100:.2f}% (buy at min, sell at end)")
        print(f"  Base label (y): {float(y[seq_idx]):.3f}")
        
        # Count trends
        if final_price > first_price * 1.001:
            rising_count += 1
            print(f"  -> RISING sequence")
        elif final_price < first_price * 0.999:
            falling_count += 1
            print(f"  -> FALLING sequence")
        else:
            flat_count += 1
            print(f"  -> FLAT sequence")
        
        # Check if there's ANY profitable buy point
        profitable_points = 0
        for t in range(len(prices) - 1):
            if prices[t] < final_price:
                profitable_points += 1
        
        print(f"  Profitable buy points: {profitable_points}/{len(prices)-1} ({100*profitable_points/(len(prices)-1):.1f}%)")
    
    print(f"\n=== SUMMARY ===")
    print(f"Rising sequences: {rising_count}/10")
    print(f"Falling sequences: {falling_count}/10")
    print(f"Flat sequences: {flat_count}/10")
    
    # Check overall statistics
    all_movements = []
    all_profits = []
    
    for seq_idx in range(min(100, X.shape[0])):
        prices = X[seq_idx, :, price_idx]
        first_price = float(prices[0])
        final_price = float(prices[-1])
        min_price = float(np.min(prices))
        
        movement = (final_price - first_price) / first_price if first_price > 0 else 0
        profit = (final_price - min_price) / min_price if min_price > 0 else 0
        
        all_movements.append(movement)
        all_profits.append(profit)
    
    print(f"\nOverall stats (first 100 sequences):")
    print(f"  Avg price movement: {np.mean(all_movements)*100:.2f}%")
    print(f"  Avg best profit potential: {np.mean(all_profits)*100:.2f}%")
    print(f"  Sequences with profit potential: {sum(1 for p in all_profits if p > 0.001)}/{len(all_profits)}")

if __name__ == "__main__":
    debug_price_movement()