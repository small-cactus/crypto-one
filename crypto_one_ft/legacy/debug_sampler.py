#!/usr/bin/env python3
"""Debug script to check balanced sampler behavior."""

import os
import sys
import numpy as np
import torch
from torch.utils.data import DataLoader
from collections import Counter

# Add project root to path
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from models.train_buy_shards import load_shards, GrowingSequenceDataset, split_train_val_indices, collate_variable_length
from models.balanced_sampler import BalancedBatchSampler

def debug_sampler():
    print("Loading data...")
    features_dir = "E:/crypto-one/crypto_one_ft/features/sell_v89"
    labels_dir = "E:/crypto-one/crypto_one_ft/features/buy_labels_fast2"
    
    X, y, feature_names = load_shards(features_dir, labels_dir)
    X = X[:, :64, :]  # Use seq_len=64 like in training
    
    # Split like training
    train_idx, val_idx = split_train_val_indices(X.shape[0], val_frac=0.2, seed=42)
    
    # Create dataset
    train_ds = GrowingSequenceDataset(X, y, feature_names, indices=train_idx, max_seq_len=64)
    
    print(f"Dataset created: {len(train_ds)} samples")
    
    # Create balanced sampler like in training
    print("Creating balanced sampler...")
    
    # Get all labels from dataset
    all_labels = []
    for i in range(len(train_ds)):
        _, y_sample = train_ds[i]
        all_labels.append(float(y_sample))
    
    all_labels = np.array(all_labels)
    binary_labels = (all_labels > 0.5).astype(int)  # Convert to binary for sampler
    
    print(f"Binary label distribution: {Counter(binary_labels)}")
    print(f"Positive rate in dataset: {binary_labels.mean():.3f}")
    
    # Create sampler
    sampler = BalancedBatchSampler(
        labels=binary_labels,
        batch_size=32,
        samples_per_class=16  # 16 positive + 16 negative = 32 total
    )
    
    # Create dataloader
    train_loader = DataLoader(
        train_ds,
        batch_sampler=sampler,
        collate_fn=collate_variable_length,
        num_workers=0,
        pin_memory=False
    )
    
    print(f"DataLoader created with {len(train_loader)} batches")
    
    # Sample first few batches
    print("\nSampling first 5 batches...")
    
    for batch_idx, (x_batch, y_batch) in enumerate(train_loader):
        if batch_idx >= 5:
            break
            
        y_np = y_batch.numpy()
        positive_count = (y_np > 0.5).sum()
        negative_count = (y_np <= 0.1).sum()
        weak_positive_count = len(y_np) - positive_count - negative_count
        
        print(f"Batch {batch_idx}: size={len(y_np)}, "
              f"pos={positive_count}, weak_pos={weak_positive_count}, neg={negative_count}, "
              f"mean_y={y_np.mean():.3f}, min_y={y_np.min():.3f}, max_y={y_np.max():.3f}")

if __name__ == "__main__":
    debug_sampler()