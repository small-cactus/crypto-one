#!/usr/bin/env python3
"""Debug urgency-based labeling to ensure it encourages buying."""

import os
import sys
import numpy as np

# Add project root to path  
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from models.train_buy_shards import GrowingSequenceDataset, load_shards

def debug_urgency_labels():
    print("=== DEBUGGING URGENCY LABELING ===")
    
    # Load data
    features_dir = "E:/crypto-one/crypto_one_ft/features/sell_v89_uniform_scaled"
    labels_dir = "E:/crypto-one/crypto_one_ft/features/buy_labels_fast2"
    
    X, y, feature_names = load_shards(features_dir, labels_dir)
    X = X[:10, :, :]  # First 10 sequences only
    y = y[:10]
    
    print(f"Loaded data: X={X.shape}, y={y.shape}")
    
    # Create dataset with urgency labeling
    dataset = GrowingSequenceDataset(X, y, feature_names, max_seq_len=64)
    
    print(f"\n=== LABEL DISTRIBUTION BY TIMESTEP ===")
    
    # Sample labels at different points in sequence
    timestep_labels = {}
    
    for i in range(min(1000, len(dataset))):
        x_sample, y_label = dataset[i]
        seq_len = x_sample.shape[0]  # Current growing sequence length
        current_timestep = seq_len - 1  # Last timestep in growing sequence
        
        if current_timestep not in timestep_labels:
            timestep_labels[current_timestep] = []
        timestep_labels[current_timestep].append(float(y_label))
    
    # Show label statistics by timestep
    print("Timestep -> Avg Label (encourages buy if > 0.5)")
    for t in sorted(timestep_labels.keys()):
        labels = timestep_labels[t]
        avg_label = np.mean(labels)
        buy_encouraged = sum(1 for l in labels if l > 0.5) / len(labels)
        print(f"  t{t:3d}: avg_label={avg_label:.3f}, buy_encouraged={buy_encouraged:.1%} ({len(labels)} samples)")
    
    print(f"\n=== URGENCY EFFECT ===")
    
    # Check if labels increase toward end of sequence
    early_timesteps = [t for t in timestep_labels.keys() if t < 10]
    late_timesteps = [t for t in timestep_labels.keys() if t >= 50]
    
    if early_timesteps:
        early_labels = []
        for t in early_timesteps:
            early_labels.extend(timestep_labels[t])
        early_avg = np.mean(early_labels)
        early_buy_rate = sum(1 for l in early_labels if l > 0.5) / len(early_labels)
        print(f"Early (t<10): avg_label={early_avg:.3f}, buy_rate={early_buy_rate:.1%}")
    
    if late_timesteps:
        late_labels = []
        for t in late_timesteps:
            late_labels.extend(timestep_labels[t])
        late_avg = np.mean(late_labels)
        late_buy_rate = sum(1 for l in late_labels if l > 0.5) / len(late_labels)
        print(f"Late (t>=50): avg_label={late_avg:.3f}, buy_rate={late_buy_rate:.1%}")
        
        if early_timesteps:
            urgency_increase = late_avg - early_avg
            print(f"Urgency effect: +{urgency_increase:.3f} label increase from early to late")
    
    print(f"\n=== CHECKING PENALTY FOR NOT BUYING ===")
    
    # Check specific sequence to see if penalties are applied
    seq_idx = 0
    dataset_test = GrowingSequenceDataset(X[:1], y[:1], feature_names, max_seq_len=64)
    
    print(f"Sequence {seq_idx} label progression:")
    for t in [1, 10, 20, 30, 40, 50, 60, 63]:
        if t <= 64:
            # Get label for this timestep
            sample_idx = t - 1  # Convert to 0-indexed
            if sample_idx < len(dataset_test):
                _, label = dataset_test[sample_idx]
                print(f"  t{t:2d}: label={float(label):.3f}")

if __name__ == "__main__":
    debug_urgency_labels()