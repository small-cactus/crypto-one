#!/usr/bin/env python3
"""Debug the labeling distribution to find why model fires at first timestep."""

import os
import sys
import numpy as np

# Add project root to path  
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from models.train_buy_shards import load_shards, GrowingSequenceDataset

def debug_labeling_distribution():
    print("=== DEBUGGING LABELING DISTRIBUTION ===")
    
    # Load limited data
    features_dir = "E:/crypto-one/crypto_one_ft/features/sell_v89_uniform_scaled"
    labels_dir = "E:/crypto-one/crypto_one_ft/features/buy_labels_fast2"
    
    X, y, feature_names = load_shards(features_dir, labels_dir)
    
    # Use same limited sequences as training
    X = X[:100, :, :]  # First 100 sequences only
    y = y[:100]
    
    print(f"Using {X.shape[0]} sequences for analysis")
    
    # Create dataset with same settings as training
    dataset = GrowingSequenceDataset(X, y, feature_names, max_seq_len=256)
    
    print(f"Total growing sequence samples: {len(dataset)}")
    
    # Sample labels from different sequence positions
    label_stats = {
        'early': [],      # First 10 timesteps
        'middle': [],     # Middle timesteps  
        'late': [],       # Last 10 timesteps
        'all': []
    }
    
    timestep_labels = {}  # timestep -> [labels]
    
    print(f"\nSampling labels from {min(10000, len(dataset))} samples...")
    
    for i in range(min(10000, len(dataset))):
        x_sample, y_label = dataset[i]
        seq_len = x_sample.shape[0]  # Current growing sequence length
        current_timestep = seq_len - 1  # Last timestep in growing sequence
        
        label_value = float(y_label)
        label_stats['all'].append(label_value)
        
        # Categorize by position in growing sequence
        if current_timestep < 10:
            label_stats['early'].append(label_value)
        elif current_timestep >= seq_len - 10:
            label_stats['late'].append(label_value)
        else:
            label_stats['middle'].append(label_value)
        
        # Track by specific timestep
        if current_timestep not in timestep_labels:
            timestep_labels[current_timestep] = []
        timestep_labels[current_timestep].append(label_value)
    
    print(f"\n=== LABEL STATISTICS ===")
    for category, labels in label_stats.items():
        if labels:
            mean_label = np.mean(labels)
            std_label = np.std(labels)
            above_threshold = sum(1 for l in labels if l > 0.25)
            print(f"{category:>6}: mean={mean_label:.3f} std={std_label:.3f} " +
                  f"above_0.25={above_threshold}/{len(labels)} ({above_threshold/len(labels):.1%})")
    
    print(f"\n=== TIMESTEP ANALYSIS ===")
    print("Timestep -> Avg Label (% above threshold)")
    
    sorted_timesteps = sorted(timestep_labels.keys())
    for t in sorted_timesteps[:20]:  # First 20 timesteps
        labels = timestep_labels[t]
        mean_label = np.mean(labels)
        above_thresh = sum(1 for l in labels if l > 0.25) / len(labels)
        print(f"  t{t:3d}: {mean_label:.3f} ({above_thresh:.1%} fire)")
    
    print("  ...")
    
    for t in sorted_timesteps[-10:]:  # Last 10 timesteps
        labels = timestep_labels[t]
        mean_label = np.mean(labels)
        above_thresh = sum(1 for l in labels if l > 0.25) / len(labels)
        print(f"  t{t:3d}: {mean_label:.3f} ({above_thresh:.1%} fire)")
    
    print(f"\n=== POTENTIAL ISSUES ===")
    
    early_fire_rate = np.mean([1 for l in label_stats['early'] if l > 0.25])
    late_fire_rate = np.mean([1 for l in label_stats['late'] if l > 0.25])
    
    if early_fire_rate > 0.1:
        print(f"❌ EARLY BIAS: {early_fire_rate:.1%} of early timesteps encouraged to fire")
    
    if late_fire_rate > early_fire_rate * 2:
        print(f"✅ LATE PREFERENCE: Late timesteps fire {late_fire_rate:.1%} vs early {early_fire_rate:.1%}")
    else:
        print(f"⚠️  NO CLEAR TIMING PREFERENCE: Early {early_fire_rate:.1%} vs Late {late_fire_rate:.1%}")
    
    # Check if all labels are too similar
    all_labels = label_stats['all']
    label_range = max(all_labels) - min(all_labels)
    if label_range < 0.1:
        print(f"❌ LABELS TOO SIMILAR: Range only {label_range:.3f}")
    else:
        print(f"✅ LABEL RANGE: {label_range:.3f} (min={min(all_labels):.3f}, max={max(all_labels):.3f})")

if __name__ == "__main__":
    debug_labeling_distribution()