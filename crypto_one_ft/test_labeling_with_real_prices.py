#!/usr/bin/env python3
"""Test the labeling logic with real price data to see if it's working correctly."""

import os
import sys
import numpy as np
import torch

# Add project root to path  
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from models.train_buy_shards import load_shards, GrowingSequenceDataset

def test_labeling_logic():
    print("=== TESTING LABELING LOGIC WITH REAL PRICES ===")
    
    # Load data
    features_dir = "E:/crypto-one/crypto_one_ft/features/sell_v89" 
    labels_dir = "E:/crypto-one/crypto_one_ft/features/buy_labels_fast2"
    
    X, y, feature_names = load_shards(features_dir, labels_dir)
    X = X[:, :16, :]  # Use seq_len=16
    
    # Create dataset to access labeling logic
    dataset = GrowingSequenceDataset(X, y, feature_names, max_seq_len=16)
    
    print(f"Dataset created with {len(dataset)} samples")
    print(f"Price index: {dataset.price_idx}")
    
    # Test labeling for a few sequences
    for seq_idx in range(min(3, X.shape[0])):
        print(f"\n=== SEQUENCE {seq_idx} LABELING ANALYSIS ===")
        
        sequence = X[seq_idx]  # [seq_len, features]
        prices = sequence[:, 0]  # Price feature (index 0)
        
        print("Full price sequence (15 decimal places):")
        for t, price in enumerate(prices):
            print(f"  t{t:2d}: {price:.15f}")
        
        # Calculate what the optimal timestep should be
        print("\nCalculating optimal buy timing:")
        final_price = float(prices[-1])
        print(f"Final price (selling price): {final_price:.15f}")
        
        best_roi = -1.0
        best_timestep = 0
        roi_details = []
        
        for t in range(len(prices) - 1):  # Don't include last timestep
            buy_price = float(prices[t])
            if buy_price > 0:
                roi = (final_price / buy_price) - 1.0 - 0.002  # Subtract fees
                roi_details.append((t, buy_price, roi))
                if roi > best_roi:
                    best_roi = roi
                    best_timestep = t
        
        print(f"Best timestep: t{best_timestep} with ROI: {best_roi:.6f} ({best_roi*100:.3f}%)")
        
        print("\nROI at each timestep:")
        for t, buy_price, roi in roi_details[:8]:  # Show first 8
            marker = " <<<< OPTIMAL" if t == best_timestep else ""
            print(f"  t{t:2d}: buy_price={buy_price:.15f}, roi={roi:.6f} ({roi*100:.3f}%){marker}")
        
        # Test the actual labeling function for different timesteps
        print("\nActual labels from dataset labeling function:")
        for current_timestep in range(min(8, len(prices) - 1)):
            # Call the dataset's labeling function
            base_label = float(y[seq_idx])
            label = dataset._calculate_optimal_buy_label(seq_idx, current_timestep, base_label)
            
            # Also calculate what we expect
            current_price = float(prices[current_timestep])
            current_roi = (final_price / current_price) - 1.0 - 0.002 if current_price > 0 else 0
            
            marker = " <<<< OPTIMAL" if current_timestep == best_timestep else ""
            print(f"  t{current_timestep:2d}: label={label:.4f}, actual_roi={current_roi:.6f}{marker}")
        
        # Check if labels favor early timesteps inappropriately
        early_labels = []
        late_labels = []
        
        for current_timestep in range(min(len(prices) - 1, 8)):
            base_label = float(y[seq_idx])
            label = dataset._calculate_optimal_buy_label(seq_idx, current_timestep, base_label)
            
            if current_timestep < 3:
                early_labels.append(label)
            elif current_timestep >= 5:
                late_labels.append(label)
        
        if early_labels and late_labels:
            avg_early = np.mean(early_labels)
            avg_late = np.mean(late_labels)
            print(f"\nLabel bias check:")
            print(f"  Average label for early timesteps (0-2): {avg_early:.4f}")
            print(f"  Average label for late timesteps (5+): {avg_late:.4f}")
            
            if avg_early > avg_late * 1.5:
                print("  *** WARNING: Labels are biased toward early timesteps! ***")
            elif avg_late > avg_early * 1.5:
                print("  *** INFO: Labels prefer later timesteps (good for learning timing) ***")
            else:
                print("  *** Labels seem balanced across timesteps ***")
    
    # Test a growing sequence sample to see what the model actually gets
    print("\n=== TESTING GROWING SEQUENCE SAMPLES ===")
    
    for i in range(min(5, len(dataset))):
        x_sample, y_sample = dataset[i]
        
        # Figure out which sequence and timestep this corresponds to
        # This is tricky because the dataset creates growing sequences
        print(f"\nSample {i}:")
        print(f"  Sequence shape: {x_sample.shape}")  # [seq_len, features]
        print(f"  Label: {y_sample:.4f}")
        print(f"  Sequence length: {x_sample.shape[0]}")
        
        # Show the price progression in this growing sequence
        if x_sample.shape[1] > 0:  # If we have the price feature
            prices_in_sample = x_sample[:, 0]  # Assuming price is first meaningful feature
            print(f"  Price progression:")
            for t, price in enumerate(prices_in_sample):
                print(f"    t{t}: {price:.15f}")
        
        # This represents the model's decision at the final timestep of this growing sequence
        final_timestep = x_sample.shape[0] - 1
        print(f"  Model decides at timestep {final_timestep} with label {y_sample:.4f}")
        
        if y_sample > 0.5:
            print(f"  >>> This would trigger a BUY decision! <<<")

if __name__ == "__main__":
    test_labeling_logic()