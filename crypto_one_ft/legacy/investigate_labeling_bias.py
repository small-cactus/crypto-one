#!/usr/bin/env python3
"""Investigate the labeling bias in growing sequences."""

import os
import sys
import numpy as np
import torch

# Add project root to path  
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from models.train_buy_shards import load_shards, GrowingSequenceDataset

def investigate_labeling_bias():
    print("=== INVESTIGATING LABELING BIAS ===")
    
    # Load data
    features_dir = "E:/crypto-one/crypto_one_ft/features/sell_v89_uniform_scaled" 
    labels_dir = "E:/crypto-one/crypto_one_ft/features/buy_labels_fast2"
    
    X, y, feature_names = load_shards(features_dir, labels_dir)
    X = X[:, :64, :]  # Use first 64 timesteps
    
    print(f"Loaded data: X={X.shape}")
    
    # Create growing sequence dataset
    dataset = GrowingSequenceDataset(X, y, feature_names, max_seq_len=64)
    
    print(f"Dataset created with {len(dataset)} growing sequence samples")
    
    # Check how labels are calculated
    print("\n1. CURRENT LABELING LOGIC")
    print("Looking at _calculate_optimal_buy_label function...")
    
    # Test with a specific sequence to see labeling bias
    test_seq_idx = 0
    base_sequence = X[test_seq_idx]  # Full sequence [64, features]
    price_idx = 0  # Price feature index
    
    print(f"\n2. TESTING SEQUENCE {test_seq_idx}")
    print("Full price progression (first 20 timesteps):")
    
    full_prices = base_sequence[:20, price_idx]
    for t, price in enumerate(full_prices):
        print(f"  t{t:2d}: {price:.6f}")
    
    # Find true optimal point in full sequence
    final_price = float(base_sequence[-1, price_idx])  # True final price
    best_roi_full = -1.0
    best_timestep_full = 0
    
    for t in range(len(base_sequence) - 1):
        buy_price = float(base_sequence[t, price_idx])
        if buy_price > 0:
            roi = (final_price / buy_price) - 1.0 - 0.002
            if roi > best_roi_full:
                best_roi_full = roi
                best_timestep_full = t
    
    print(f"\nTrue optimal timing in full sequence:")
    print(f"  Best timestep: t{best_timestep_full}")
    print(f"  Best ROI: {best_roi_full:.6f}")
    
    # Now test growing sequence labels
    print(f"\n3. GROWING SEQUENCE LABELS (CURRENT BIASED METHOD)")
    
    growing_sequence_labels = []
    
    for seq_len in range(1, min(21, len(base_sequence))):
        # Get the label that would be assigned to this growing sequence
        sample_idx = None
        
        # Find corresponding sample in dataset
        for i in range(min(1000, len(dataset))):  # Check first 1000 samples
            x_sample, y_sample = dataset[i]
            if x_sample.shape[0] == seq_len and len(x_sample.shape) == 2:
                # This is a growing sequence of the right length
                sample_idx = i
                break
        
        if sample_idx is not None:
            x_sample, y_sample = dataset[sample_idx]
            current_timestep = seq_len - 1
            
            # Calculate what the current method gives
            current_price = float(base_sequence[current_timestep, price_idx])
            
            # What would ROI be if we bought now and sold at the visible end?
            visible_end_price = float(base_sequence[seq_len-1, price_idx])
            roi_to_visible_end = (visible_end_price / current_price) - 1.0 - 0.002 if current_price > 0 else 0
            
            # What would ROI be if we bought now and sold at TRUE end?
            roi_to_true_end = (final_price / current_price) - 1.0 - 0.002 if current_price > 0 else 0
            
            growing_sequence_labels.append({
                'seq_len': seq_len,
                'current_timestep': current_timestep,
                'label': float(y_sample),
                'roi_to_visible_end': roi_to_visible_end,
                'roi_to_true_end': roi_to_true_end,
                'should_wait': current_timestep < best_timestep_full
            })
            
            print(f"  Seq len {seq_len:2d} (t{current_timestep:2d}): label={float(y_sample):.3f}, "
                  f"roi_visible={roi_to_visible_end:.4f}, roi_true={roi_to_true_end:.4f}, "
                  f"should_wait={current_timestep < best_timestep_full}")
    
    # Analyze bias
    print(f"\n4. ANALYZING LABELING BIAS")
    
    early_labels = [item for item in growing_sequence_labels if item['current_timestep'] < 10]
    late_labels = [item for item in growing_sequence_labels if item['current_timestep'] >= 10]
    
    if early_labels:
        early_avg_label = np.mean([item['label'] for item in early_labels])
        early_should_wait = np.mean([item['should_wait'] for item in early_labels])
        print(f"Early timesteps (t<10): avg_label={early_avg_label:.3f}, should_wait={early_should_wait:.1%}")
    
    if late_labels:
        late_avg_label = np.mean([item['label'] for item in late_labels])  
        late_should_wait = np.mean([item['should_wait'] for item in late_labels])
        print(f"Late timesteps (t>=10): avg_label={late_avg_label:.3f}, should_wait={late_should_wait:.1%}")
    
    # Count how many should wait vs labels that encourage buying
    should_wait_count = sum(1 for item in growing_sequence_labels if item['should_wait'])
    high_label_count = sum(1 for item in growing_sequence_labels if item['label'] > 0.5)
    
    print(f"\nShould wait for better timing: {should_wait_count}/{len(growing_sequence_labels)} ({should_wait_count/len(growing_sequence_labels):.1%})")
    print(f"Labels encouraging buying (>0.5): {high_label_count}/{len(growing_sequence_labels)} ({high_label_count/len(growing_sequence_labels):.1%})")
    
    if should_wait_count > high_label_count:
        print("*** LABELING BIAS CONFIRMED: Model encouraged to buy early despite better timing later! ***")
    
    print(f"\n5. PROPOSED FIX")
    print("Instead of calculating ROI within visible window:")
    print("  OLD: roi = (price_at_visible_end / price_at_current) - 1")
    print("  NEW: roi = (price_at_true_optimal / price_at_current) - 1")
    print("")
    print("This would teach the model:")
    print("  - Wait for truly optimal timing")
    print("  - Don't buy at suboptimal early timesteps")
    print("  - Understand there's usually a better opportunity later")
    
    # Show what the corrected labels would look like
    print(f"\n6. CORRECTED LABELS (WHAT THEY SHOULD BE)")
    
    for item in growing_sequence_labels[:10]:  # Show first 10
        # Calculate corrected label based on optimal timing
        current_timestep = item['current_timestep']
        is_optimal = (current_timestep == best_timestep_full)
        is_near_optimal = abs(current_timestep - best_timestep_full) <= 2
        
        if is_optimal:
            corrected_label = 0.9  # Strong buy signal
        elif is_near_optimal:
            corrected_label = 0.6  # Moderate buy signal
        elif item['roi_to_true_end'] > 0.01:  # Still profitable
            corrected_label = 0.3  # Weak buy signal
        else:
            corrected_label = 0.1  # Don't buy
        
        print(f"  t{current_timestep:2d}: current_label={item['label']:.3f} -> corrected_label={corrected_label:.3f} "
              f"(optimal=t{best_timestep_full})")

if __name__ == "__main__":
    investigate_labeling_bias()