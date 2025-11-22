#!/usr/bin/env python3
"""Investigate why sequences end at t31 instead of expected 10k+ timesteps."""

import os
import sys
import numpy as np
import glob

# Add project root to path  
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from models.train_buy_shards import load_shards, GrowingSequenceDataset

def investigate_temporal_aggregation():
    print("=== INVESTIGATING TEMPORAL AGGREGATION ===")
    print("User expects: 10k+ timesteps (400ms each)")
    print("User observes: sequences ending at t31")
    print("HYPOTHESIS: Massive temporal aggregation is happening")
    
    # Check the actual sequence files first
    features_dir = "E:/crypto-one/crypto_one_ft/features/sell_v89_uniform_scaled"
    labels_dir = "E:/crypto-one/crypto_one_ft/features/buy_labels_fast2"
    
    print(f"\n1. CHECKING RAW SEQUENCE FILES")
    print(f"Features dir: {features_dir}")
    
    sequences_dir = os.path.join(features_dir, "sequences")
    if os.path.exists(sequences_dir):
        seq_files = glob.glob(os.path.join(sequences_dir, "seq_*.npy"))
        print(f"Found {len(seq_files)} sequence files")
        
        if seq_files:
            # Check first few sequence files
            for i, seq_file in enumerate(seq_files[:3]):
                print(f"\nSequence file {i+1}: {os.path.basename(seq_file)}")
                try:
                    seq_data = np.load(seq_file)
                    print(f"  Shape: {seq_data.shape}")
                    
                    if len(seq_data.shape) >= 2:
                        num_sequences = seq_data.shape[0]
                        timesteps_per_seq = seq_data.shape[1]
                        features_per_timestep = seq_data.shape[2] if len(seq_data.shape) > 2 else 1
                        
                        print(f"  {num_sequences} sequences")
                        print(f"  {timesteps_per_seq} timesteps per sequence")
                        print(f"  {features_per_timestep} features per timestep")
                        
                        if timesteps_per_seq < 100:
                            print(f"  ⚠️  PROBLEM: Only {timesteps_per_seq} timesteps, expected 10k+!")
                        elif timesteps_per_seq > 1000:
                            print(f"  ✅ Good: {timesteps_per_seq} timesteps (closer to expected)")
                        
                        # Check if sequences have actual data or are mostly zeros
                        if num_sequences > 0:
                            first_seq = seq_data[0]
                            non_zero_timesteps = 0
                            for t in range(timesteps_per_seq):
                                if np.any(first_seq[t] != 0):
                                    non_zero_timesteps = t + 1
                            
                            print(f"  First sequence effective length: {non_zero_timesteps} timesteps")
                            
                            if non_zero_timesteps != timesteps_per_seq:
                                print(f"  ⚠️  Sequence has zero padding from t{non_zero_timesteps} onwards")
                
                except Exception as e:
                    print(f"  Error loading {seq_file}: {e}")
    else:
        print(f"  Sequences directory not found: {sequences_dir}")
    
    print(f"\n2. CHECKING LOAD_SHARDS FUNCTION")
    
    # Load data using the standard pipeline
    try:
        X, y, feature_names = load_shards(features_dir, labels_dir)
        print(f"load_shards returned: X={X.shape}, y={y.shape}")
        
        if X.shape[1] < 100:
            print(f"⚠️  CRITICAL: load_shards only returned {X.shape[1]} timesteps!")
            print("This confirms massive temporal aggregation is happening!")
        else:
            print(f"✅ load_shards returned {X.shape[1]} timesteps")
    
    except Exception as e:
        print(f"Error in load_shards: {e}")
    
    print(f"\n3. CHECKING GROWING SEQUENCE DATASET")
    
    # Check what the GrowingSequenceDataset does
    try:
        dataset = GrowingSequenceDataset(X, y, feature_names, max_seq_len=64)
        print(f"GrowingSequenceDataset created with {len(dataset)} samples")
        
        # Check a few samples
        sample_lengths = []
        for i in range(min(20, len(dataset))):
            x_sample, y_sample = dataset[i]
            sample_lengths.append(x_sample.shape[0])
        
        print(f"Sample sequence lengths: {sample_lengths[:10]}...")
        max_len = max(sample_lengths) if sample_lengths else 0
        min_len = min(sample_lengths) if sample_lengths else 0
        avg_len = np.mean(sample_lengths) if sample_lengths else 0
        
        print(f"Sequence length stats: min={min_len}, max={max_len}, avg={avg_len:.1f}")
        
        if max_len <= 64:
            print(f"⚠️  CONFIRMED: Max sequence length is only {max_len}")
            print("This explains why user sees sequences ending at t31!")
    
    except Exception as e:
        print(f"Error creating GrowingSequenceDataset: {e}")
    
    print(f"\n4. ANALYZING THE AGGREGATION PIPELINE")
    
    print("HYPOTHESIS: The aggregation could be happening at:")
    print("  A) Data creation time (when sequences are saved)")
    print("  B) load_shards function (aggregating during load)")
    print("  C) GrowingSequenceDataset (clipping to max_seq_len)")
    print("  D) Training script (limiting sequence length)")
    
    print(f"\n5. CHECKING TRAINING SCRIPT PARAMETERS")
    
    # Check the training script for sequence length limits
    train_file = "E:/crypto-one/crypto_one_ft/models/train_buy_shards.py"
    if os.path.exists(train_file):
        with open(train_file, 'r') as f:
            content = f.read()
        
        # Look for sequence length parameters
        lines = content.split('\n')
        seq_len_lines = []
        for i, line in enumerate(lines):
            line_lower = line.lower()
            if any(term in line_lower for term in ['seq_len', 'max_seq', 'sequence_length', '[:, :64']):
                seq_len_lines.append((i+1, line.strip()))
        
        if seq_len_lines:
            print("Found sequence length related lines in training script:")
            for line_num, line in seq_len_lines:
                print(f"  Line {line_num}: {line}")
                if ':64' in line or 'max_seq_len=64' in line:
                    print(f"    ⚠️  This line limits sequences to 64 timesteps!")
    
    print(f"\n6. ROOT CAUSE ANALYSIS")
    
    print("If sequences are ending at t31, the aggregation is likely happening because:")
    print("  1. GrowingSequenceDataset.max_seq_len is set too low (64)")
    print("  2. Training script clips X to [:, :64, :] ")
    print("  3. Original data might already be aggregated")
    
    print(f"\n7. IMPACT ON MODEL LEARNING")
    
    print("With only 31-64 timesteps (vs expected 10k+):")
    print("  ❌ Model sees only ~25 seconds of data (64 * 400ms)")
    print("  ❌ Cannot learn long-term timing patterns")
    print("  ❌ Optimal timing might be beyond visible window")
    print("  ❌ 400ms granularity is lost if data is pre-aggregated")
    
    print(f"\n8. RECOMMENDED FIXES")
    
    print("To restore 10k+ timestep sequences:")
    print("  1. Check if original data files have 10k+ timesteps")
    print("  2. Remove X = X[:, :64, :] clipping in training script")
    print("  3. Increase GrowingSequenceDataset.max_seq_len to 10000+")
    print("  4. Verify 400ms timestep granularity is preserved")
    print("  5. Test with longer sequences to confirm timing learning")

if __name__ == "__main__":
    investigate_temporal_aggregation()