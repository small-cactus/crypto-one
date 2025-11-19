#!/usr/bin/env python3
"""Quick check of training data quality and class balance."""

import numpy as np
import os
import json

features_dir = "/media/server/SSD/crypto-one/crypto_one_ft/features/sell_v2"

# Load metadata
with open(os.path.join(features_dir, "meta.json")) as f:
    meta = json.load(f)
    
print(f"Dataset info:")
print(f"- Total sequences: {meta['num_sequences']:,}")
print(f"- Sequence length: {meta['seq_len']}")
print(f"- Feature dim: {meta['feature_dim']}")
print(f"- Shards: {meta['shards']}")

# Check class balance
seq_dir = os.path.join(features_dir, "sequences")
shard_files = sorted([f for f in os.listdir(seq_dir) if f.startswith("y_peak_") and f.endswith('.npy')])
total_positives = 0
total_samples = 0

for shard in shard_files:  # Check all shards
    labels = np.load(os.path.join(seq_dir, shard))
    positives = (labels == 1).sum()
    total_positives += positives
    total_samples += len(labels)
    print(f"\nShard {shard}: {positives}/{len(labels)} positives ({100*positives/len(labels):.1f}%)")

print(f"\nOverall positive rate: {100*total_positives/total_samples:.1f}%")

# Check feature statistics
seq_file = os.path.join(features_dir, "sequences", "seq_00000.npy")
if os.path.exists(seq_file):
    sequences = np.load(seq_file, mmap_mode='r')
    print(f"\nSequence shape: {sequences.shape}")
    print(f"Feature stats (first 1000 samples):")
    sample = sequences[:1000].reshape(-1, sequences.shape[-1])
    print(f"- Mean: {np.mean(sample, axis=0).mean():.3f}")
    print(f"- Std: {np.std(sample, axis=0).mean():.3f}")
    print(f"- Min: {np.min(sample):.3f}")
    print(f"- Max: {np.max(sample):.3f}")