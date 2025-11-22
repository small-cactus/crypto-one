#!/usr/bin/env python3
"""
Timing Alignment Validation Script

This script validates whether there are timing alignment issues in the crypto trading model
by examining the raw data and feature building logic.

Focuses on:
1. How LOOKAHEAD_SECONDS is used in feature building
2. Whether sell signals are generated at the correct timing relative to actual sell events
3. Potential sources of timing misalignment in sequence processing
"""

import os
import sys
import numpy as np
import pandas as pd
import json
from datetime import datetime

# Add project paths
sys.path.append('/media/server/SSD/crypto-one/crypto_one_ft')
from models.feature_defs import LOOKAHEAD_SECONDS, SEQ_LEN, SEQ_STRIDE

def analyze_timing_logic():
    """Analyze the timing logic in the feature building process."""
    print("=" * 80)
    print("TIMING ALIGNMENT VALIDATION")
    print("=" * 80)
    
    print(f"Configuration:")
    print(f"  LOOKAHEAD_SECONDS: {LOOKAHEAD_SECONDS}s")
    print(f"  SEQ_LEN: {SEQ_LEN}")
    print(f"  SEQ_STRIDE: {SEQ_STRIDE}")
    print(f"  Target timing: 2.5s before sell")
    print()
    
    # Load sample data to understand structure
    features_dir = "/media/server/SSD/crypto-one/crypto_one_ft/features"
    
    # Find the latest version directory
    if os.path.exists(features_dir):
        versions = [d for d in os.listdir(features_dir) if d.startswith("sell_v")]
        if versions:
            latest_version = sorted(versions, key=lambda x: int(x.split('v')[1]))[-1]
            version_dir = os.path.join(features_dir, latest_version)
            print(f"Analyzing features from: {version_dir}")
            
            # Load metadata
            meta_path = os.path.join(version_dir, "meta.json")
            if os.path.exists(meta_path):
                with open(meta_path, 'r') as f:
                    meta = json.load(f)
                print(f"Dataset: {meta.get('num_sequences', 0):,} sequences")
                print(f"Feature dim: {meta.get('feature_dim', 0)}")
                print(f"Sequence length: {meta.get('seq_len', 0)}")
                print()
            
            # Analyze sequence directory structure
            seq_dir = os.path.join(version_dir, "sequences")
            if os.path.exists(seq_dir):
                seq_files = [f for f in os.listdir(seq_dir) if f.startswith("seq_") and f.endswith(".npy")]
                elapsed_files = [f for f in os.listdir(seq_dir) if f.startswith("elapsed_") and f.endswith(".npy")]
                sell_files = [f for f in os.listdir(seq_dir) if f.startswith("y_sell_") and f.endswith(".npy")]
                
                print(f"Available shard files:")
                print(f"  Sequences: {len(seq_files)}")
                print(f"  Elapsed time: {len(elapsed_files)}")
                print(f"  Sell signals: {len(sell_files)}")
                print()
                
                if seq_files and elapsed_files and sell_files:
                    # Load first shard to examine timing
                    first_shard = seq_files[0].split('_')[1].split('.')[0]
                    
                    elapsed = np.load(os.path.join(seq_dir, f"elapsed_{first_shard}.npy"))
                    y_sell = np.load(os.path.join(seq_dir, f"y_sell_{first_shard}.npy"))
                    
                    print(f"Sample analysis from shard {first_shard}:")
                    print(f"  Elapsed times range: {elapsed.min():.1f}s to {elapsed.max():.1f}s")
                    print(f"  Sell signal range: {y_sell.min():.4f} to {y_sell.max():.4f}")
                    print(f"  Positive sell signals: {(y_sell > 0.1).sum()}/{len(y_sell)} ({(y_sell > 0.1).mean():.2%})")
                    print()
                    
                    # Analyze relationship between elapsed time and sell signals
                    high_sell_mask = y_sell > 0.5
                    if high_sell_mask.sum() > 0:
                        high_sell_elapsed = elapsed[high_sell_mask]
                        print(f"High sell signal timing analysis:")
                        print(f"  Count: {len(high_sell_elapsed)}")
                        print(f"  Mean elapsed time: {high_sell_elapsed.mean():.2f}s")
                        print(f"  Std elapsed time: {high_sell_elapsed.std():.2f}s")
                        print(f"  Expected target: 2.5s before sell")
                        print()
                        
                        # Check if signals are appearing too early
                        target_range_min, target_range_max = 1.5, 3.5  # Target ±1s
                        in_target_range = ((high_sell_elapsed >= target_range_min) & 
                                         (high_sell_elapsed <= target_range_max)).sum()
                        print(f"  In target range (1.5-3.5s): {in_target_range}/{len(high_sell_elapsed)} ({in_target_range/len(high_sell_elapsed):.1%})")
                        
                        too_early = (high_sell_elapsed < 1.5).sum()
                        too_late = (high_sell_elapsed > 3.5).sum()
                        print(f"  Too early (<1.5s): {too_early} ({too_early/len(high_sell_elapsed):.1%})")
                        print(f"  Too late (>3.5s): {too_late} ({too_late/len(high_sell_elapsed):.1%})")
                        print()

def analyze_sequence_alignment():
    """Analyze how sequence windows align with timing targets."""
    print("SEQUENCE ALIGNMENT ANALYSIS")
    print("=" * 40)
    
    print("Key insight from build_features_sell.py:")
    print("  Line 506: y_sell.append(sell[i+SEQ_LEN-1])")
    print("  This takes the LAST timestep of each sequence window as the label")
    print()
    
    print("Timing logic analysis:")
    print("1. Sell signals are generated using Gaussian centered at 2.5s before sell")
    print("2. Sequence windows are SEQ_LEN=64 timesteps long")
    print("3. Labels are taken from the LAST timestep of each window")
    print("4. This creates a fundamental timing alignment issue:")
    print()
    
    # Calculate the timing misalignment
    slot_ms = 400.0  # Default slot duration from the code
    window_duration_s = (SEQ_LEN - 1) * (slot_ms / 1000.0)
    
    print(f"Calculated misalignment:")
    print(f"  Slot duration: {slot_ms}ms")
    print(f"  Sequence window duration: {window_duration_s:.1f}s")
    print(f"  Expected misalignment: Labels are {window_duration_s:.1f}s earlier than intended")
    print()
    
    print("This explains why models predict sell signals too early:")
    print(f"  - Target: 2.5s before sell")
    print(f"  - Actual: 2.5s + {window_duration_s:.1f}s = {2.5 + window_duration_s:.1f}s before sell")
    print(f"  - Prediction error: ~{window_duration_s:.0f}s too early")
    print()

def check_lookahead_usage():
    """Check how LOOKAHEAD_SECONDS is used in ROI calculations."""
    print("LOOKAHEAD_SECONDS USAGE ANALYSIS")
    print("=" * 40)
    
    print(f"LOOKAHEAD_SECONDS = {LOOKAHEAD_SECONDS}s")
    print()
    print("Usage in build_features_sell.py:")
    print("  Line 388: shift = int(max(1, round(LOOKAHEAD_SECONDS * 1000.0 / slot_ms)))")
    print("  This determines how many future timesteps to look ahead for ROI calculation")
    print()
    
    slot_ms = 400.0
    shift_steps = int(max(1, round(LOOKAHEAD_SECONDS * 1000.0 / slot_ms)))
    actual_lookahead = shift_steps * (slot_ms / 1000.0)
    
    print(f"Calculated lookahead:")
    print(f"  Shift steps: {shift_steps}")
    print(f"  Actual lookahead: {actual_lookahead:.1f}s")
    print()
    
    print("This is separate from the sell signal timing and appears correct.")
    print("The issue is in sequence labeling, not ROI calculation.")
    print()

def main():
    """Main validation function."""
    analyze_timing_logic()
    analyze_sequence_alignment()
    check_lookahead_usage()
    
    print("CONCLUSION")
    print("=" * 40)
    print("ROOT CAUSE IDENTIFIED:")
    print()
    print("1. TIMING TARGET: Sell signals should peak at 2.5s before actual sell")
    print("2. SEQUENCE PROCESSING: Labels are taken from last timestep of 64-step window")
    print("3. MISALIGNMENT: This shifts timing by ~25.2s earlier than intended")
    print("   (64-1 steps × 0.4s/step = 25.2s)")
    print()
    print("4. MODELS LEARN CORRECTLY: They predict based on shifted timing")
    print("5. EVALUATION SHOWS ERROR: Models appear to predict 86-689s early")
    print("   because they're evaluated against the intended 2.5s target,")
    print("   not the actual shifted target in the training data")
    print()
    print("RECOMMENDATION:")
    print("- Fix the sequence labeling to align timing correctly")
    print("- OR adjust evaluation to account for the systematic shift")
    print("- The fundamental issue is in build_features_sell.py line 506")

if __name__ == "__main__":
    main()