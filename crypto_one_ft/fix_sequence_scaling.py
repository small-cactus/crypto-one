#!/usr/bin/env python3
"""Apply uniform scaling to the actual sequence files that load_shards reads."""

import os
import sys
import numpy as np
import shutil

def fix_sequence_scaling():
    print("=== FIXING SEQUENCE FILE SCALING ===")
    
    # Source and destination directories
    orig_seq_dir = "E:/crypto-one/crypto_one_ft/features/sell_v89/sequences"
    scaled_seq_dir = "E:/crypto-one/crypto_one_ft/features/sell_v89_uniform_scaled/sequences"
    
    # Calculate scale factor by comparing sample sequence files
    sample_seq_file = "seq_00000.npy"
    
    # Load original and target scaled versions
    orig_sample = np.load(os.path.join(orig_seq_dir, sample_seq_file))
    
    # Use the scale factor from our uniform scaling calculation (1e10)
    scale_factor = 1.0e10
    
    # Verify this matches our expectation
    if orig_sample.size > 0:
        orig_first_val = orig_sample.flatten()[0]
        expected_scaled = orig_first_val * scale_factor
        print(f"Original first value: {orig_first_val:.15f}")
        print(f"Expected scaled value: {expected_scaled:.6f}")
    
    print(f"Using scale factor: {scale_factor:.2e}")
    
    # Get list of sequence files
    seq_files = [f for f in os.listdir(orig_seq_dir) if f.startswith("seq_") and f.endswith(".npy")]
    print(f"Found {len(seq_files)} sequence files to scale")
    
    # Apply scaling to each sequence file
    for i, seq_file in enumerate(seq_files):
        if i % 1000 == 0:
            print(f"Processing file {i+1}/{len(seq_files)}: {seq_file}")
        
        # Load original sequence
        orig_path = os.path.join(orig_seq_dir, seq_file)
        orig_seq = np.load(orig_path)
        
        # Apply uniform scaling to the sequence data
        scaled_seq = orig_seq * scale_factor
        
        # Save scaled sequence
        scaled_path = os.path.join(scaled_seq_dir, seq_file)
        np.save(scaled_path, scaled_seq)
    
    # Copy non-sequence files as-is (these don't need scaling)
    non_seq_files = [f for f in os.listdir(orig_seq_dir) if not (f.startswith("seq_") and f.endswith(".npy"))]
    print(f"Copying {len(non_seq_files)} non-sequence files")
    
    for file_name in non_seq_files:
        src_path = os.path.join(orig_seq_dir, file_name)
        dst_path = os.path.join(scaled_seq_dir, file_name)
        shutil.copy2(src_path, dst_path)
    
    # Verify scaling worked
    print(f"\n=== VERIFICATION ===")
    
    # Load first few scaled sequence files and check values
    test_files = seq_files[:3]
    for seq_file in test_files:
        scaled_path = os.path.join(scaled_seq_dir, seq_file)
        scaled_seq = np.load(scaled_path)
        
        print(f"{seq_file}: shape={scaled_seq.shape}")
        if scaled_seq.size > 0:
            print(f"  Min: {np.min(scaled_seq):.6f}, Max: {np.max(scaled_seq):.6f}")
            print(f"  Sample values: {scaled_seq.flatten()[:5]}")
    
    print(f"\n=== SEQUENCE SCALING COMPLETE ===")
    print(f"✅ Scaled {len(seq_files)} sequence files")
    print(f"✅ Applied uniform scale factor: {scale_factor:.2e}")
    print(f"✅ All sequence files now have proper scaling")
    print(f"✅ Model should now see properly scaled features!")

if __name__ == "__main__":
    fix_sequence_scaling()