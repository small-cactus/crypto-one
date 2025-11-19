#!/usr/bin/env python3
"""Debug script to check GrowingSequenceDataset labels."""

import os
import sys
import numpy as np
import torch
from collections import Counter

# Add project root to path
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from models.train_buy_shards import load_shards, GrowingSequenceDataset, split_train_val_indices

def debug_dataset():
    print("Loading data...")
    features_dir = "E:/crypto-one/crypto_one_ft/features/sell_v89"
    labels_dir = "E:/crypto-one/crypto_one_ft/features/buy_labels_fast2"
    
    X, y, feature_names = load_shards(features_dir, labels_dir)
    X = X[:, :64, :]  # Use seq_len=64 like in training
    
    print(f"Original data: X={X.shape}, y={y.shape}")
    print(f"Original y stats: min={y.min():.3f}, max={y.max():.3f}, mean={y.mean():.3f}")
    print(f"Original positive rate: {(y > 0.5).mean():.3f}")
    
    # Split like training
    train_idx, val_idx = split_train_val_indices(X.shape[0], val_frac=0.2, seed=42)
    
    # Create dataset
    train_ds = GrowingSequenceDataset(X, y, feature_names, indices=train_idx, max_seq_len=64)
    
    print(f"\nDataset created: {len(train_ds)} samples")
    
    # Sample some labels
    print("\nSampling labels from dataset...")
    label_counts = Counter()
    label_values = []
    
    # Sample 1000 examples
    indices = np.random.choice(len(train_ds), 1000, replace=False)
    
    for i in indices:
        x, y_sample = train_ds[i]
        label_values.append(float(y_sample))
        if y_sample > 0.5:
            label_counts['positive'] += 1
        elif y_sample > 0.1:
            label_counts['weak_positive'] += 1
        else:
            label_counts['negative'] += 1
    
    print(f"Label distribution in 1000 samples:")
    print(f"  Positive (>0.5): {label_counts['positive']}")
    print(f"  Weak positive (0.1-0.5): {label_counts['weak_positive']}")
    print(f"  Negative (<=0.1): {label_counts['negative']}")
    
    label_values = np.array(label_values)
    print(f"\nLabel stats: min={label_values.min():.3f}, max={label_values.max():.3f}, mean={label_values.mean():.3f}")
    
    # Check specific sequence
    print(f"\nDebugging first few samples...")
    for i in range(min(10, len(train_ds))):
        seq_idx, end_t = train_ds.samples[i]
        x, y_sample = train_ds[i]
        original_label = y[train_idx[0] if seq_idx < len(train_idx) else seq_idx]
        current_timestep = end_t - 1
        
        print(f"Sample {i}: seq_idx={seq_idx}, end_t={end_t}, timestep={current_timestep}, "
              f"original_y={original_label:.3f}, dataset_y={y_sample:.3f}")

if __name__ == "__main__":
    debug_dataset()