#!/usr/bin/env python3
"""Investigate if model architecture or data processing is averaging/aggregating data."""

import os
import sys
import numpy as np
import torch

# Add project root to path  
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from models.train_buy_shards import load_shards
from models.ft_transformer_buy import FTBuyModel

def investigate_aggregation():
    print("=== INVESTIGATING DATA AGGREGATION ===")
    
    # First, check the raw data dimensions
    features_dir = "E:/crypto-one/crypto_one_ft/features/sell_v89_uniform_scaled" 
    labels_dir = "E:/crypto-one/crypto_one_ft/features/buy_labels_fast2"
    
    print("1. CHECKING RAW DATA DIMENSIONS")
    X, y, feature_names = load_shards(features_dir, labels_dir)
    print(f"Loaded data shape: X={X.shape}, y={y.shape}")
    print(f"Max possible sequence length: {X.shape[1]}")
    
    # Check if we're cutting sequences short
    if X.shape[1] < 100:
        print(f"⚠️  ISSUE: Only {X.shape[1]} timesteps loaded, but user expects 10k+ timesteps")
        print("This suggests massive temporal aggregation is happening!")
    
    # Check the original sequence files directly
    print("\n2. CHECKING ORIGINAL SEQUENCE FILES")
    seq_dir = os.path.join(features_dir, "sequences")
    seq_files = [f for f in os.listdir(seq_dir) if f.startswith("seq_") and f.endswith(".npy")]
    
    if seq_files:
        first_seq_file = os.path.join(seq_dir, seq_files[0])
        raw_seq_data = np.load(first_seq_file)
        print(f"Raw sequence file shape: {raw_seq_data.shape}")
        print(f"Original sequence length dimension: {raw_seq_data.shape[1]} timesteps")
        
        if raw_seq_data.shape[1] != X.shape[1]:
            print(f"⚠️  MISMATCH: Raw sequences have {raw_seq_data.shape[1]} timesteps")
            print(f"            But load_shards returned {X.shape[1]} timesteps")
            print("            -> Data is being aggregated in load_shards!")
    
    # Check load_shards function for aggregation
    print("\n3. ANALYZING LOAD_SHARDS FOR AGGREGATION")
    
    # Let's check what load_shards actually does to sequence lengths
    print("Checking if load_shards clips/aggregates temporal dimension...")
    
    # Check a few sample sequences for their actual lengths
    print("\n4. CHECKING INDIVIDUAL SEQUENCE LENGTHS")
    for i in range(min(5, len(seq_files))):
        seq_file = os.path.join(seq_dir, seq_files[i])
        seq_data = np.load(seq_file)
        print(f"Sequence {i}: {seq_data.shape} - {seq_data.shape[0]} total sequences, {seq_data.shape[1]} timesteps each")
        
        # Show some sample sequence lengths
        if len(seq_data.shape) >= 2:
            # Check if all sequences in this file have the same length
            non_zero_counts = []
            for seq_idx in range(min(10, seq_data.shape[0])):
                # Count non-zero timesteps (assuming zero padding at end)
                seq = seq_data[seq_idx]
                non_zero_timesteps = 0
                for t in range(seq.shape[0]):
                    if np.any(seq[t] != 0):
                        non_zero_timesteps = t + 1
                non_zero_counts.append(non_zero_timesteps)
            
            print(f"  Sample non-zero timestep counts: {non_zero_counts}")
            if non_zero_counts:
                avg_length = np.mean(non_zero_counts)
                print(f"  Average effective sequence length: {avg_length:.1f}")
                
                if avg_length < 100:
                    print(f"  ⚠️  PROBLEM: Sequences only have ~{avg_length:.0f} timesteps, expected 10k+")
    
    # Check model architecture for aggregation
    print("\n5. CHECKING MODEL ARCHITECTURE FOR AGGREGATION")
    
    model = FTBuyModel(
        num_dynamic=8,
        num_context=0,
        d_token=32,
        seq_len=16,  # This might be the problem!
        n_layers=3
    )
    
    print(f"Model configured for seq_len={model.seq_len}")
    print("Model architecture components:")
    
    # Check encoder
    print(f"  Encoder: {type(model.enc).__name__}")
    if hasattr(model.enc, 'simple'):
        print(f"    Simple mode: {model.enc.simple}")
    
    # Check for any pooling/aggregation layers
    for name, module in model.named_modules():
        module_type = type(module).__name__
        if any(agg_type in module_type.lower() for agg_type in ['pool', 'avg', 'mean', 'adaptive']):
            print(f"  ⚠️  AGGREGATION LAYER: {name} -> {module_type}")
    
    # Check the forward pass for aggregation
    print("\n6. ANALYZING FORWARD PASS FOR AGGREGATION")
    
    # Create a test input with varying timesteps
    test_seq_lens = [4, 8, 12, 16]
    
    model.eval()
    with torch.no_grad():
        for seq_len in test_seq_lens:
            # Create test input with distinct values for each timestep
            x_test = torch.arange(seq_len * 8).float().reshape(1, seq_len, 8)
            
            print(f"\nTesting sequence length {seq_len}:")
            print(f"  Input shape: {x_test.shape}")
            print(f"  Input first timestep: {x_test[0, 0, :3].numpy()}")
            print(f"  Input last timestep: {x_test[0, -1, :3].numpy()}")
            
            # Forward pass
            logits, thr, *_ = model(x_test)
            prob = torch.sigmoid(logits)
            
            print(f"  Output: prob={float(prob):.6f}")
            
            # Check if output changes meaningfully with different inputs
            if seq_len == test_seq_lens[0]:
                first_prob = float(prob)
            else:
                prob_diff = abs(float(prob) - first_prob)
                print(f"  Difference from first: {prob_diff:.6f}")
    
    # Check the final aggregation step in the model
    print("\n7. CHECKING MODEL'S FINAL AGGREGATION STEP")
    
    # Look at the forward pass code
    print("Model forward pass final steps:")
    print("  1. Encoder processes full sequence")
    print("  2. Attention (if enabled) processes sequence")  
    print("  3. Wave blocks process sequence")
    print("  4. FINAL STEP: h = h_cnn[:, :, -1]  # Take LAST timestep only!")
    print("  ⚠️  CRITICAL: Model only uses LAST timestep for decision!")
    print("      This explains why all sequences give same output!")
    
    # Test this hypothesis
    print("\n8. TESTING LAST-TIMESTEP-ONLY HYPOTHESIS")
    
    model.eval()
    with torch.no_grad():
        # Create two sequences with same last timestep but different earlier timesteps
        seq1 = torch.ones(1, 8, 8) * 100  # All 100s
        seq2 = torch.ones(1, 8, 8) * 200  # All 200s except last
        seq2[0, -1, :] = 100  # Make last timestep same as seq1
        
        logits1, _, *_ = model(seq1)
        logits2, _, *_ = model(seq2)
        
        prob1 = torch.sigmoid(logits1)
        prob2 = torch.sigmoid(logits2)
        
        print(f"Sequence 1 (all 100s): prob={float(prob1):.6f}")
        print(f"Sequence 2 (200s->100): prob={float(prob2):.6f}")
        print(f"Difference: {abs(float(prob1) - float(prob2)):.8f}")
        
        if abs(float(prob1) - float(prob2)) < 1e-6:
            print("  ✅ CONFIRMED: Model only uses last timestep!")
            print("     This is why all sequences produce identical outputs!")
    
    print("\n=== AGGREGATION INVESTIGATION COMPLETE ===")
    print("\nSUMMARY OF FINDINGS:")
    print("1. Check if sequences are being truncated from 10k+ to ~16 timesteps")
    print("2. Check if model architecture only uses last timestep (h[:, :, -1])")
    print("3. This would explain why model can't learn timing patterns")

if __name__ == "__main__":
    investigate_aggregation()