#!/usr/bin/env python3
"""
Debug 74.5 Second Timing Offset

This script investigates the specific 74.5 second systematic timing offset 
in crypto sell prediction models. The goal is to trace where this offset
originates in the data processing pipeline.

Key facts from investigation:
- Previous report identified ~25.2s offset from sequence labeling (64-1 timesteps × 0.4s)
- Code was changed from i+63 to i+57 (6 timestep reduction = 2.4s)  
- Net expected change: 25.2s - 2.4s = 22.8s offset remaining
- However, 74.5s offset is still observed, suggesting additional issues

Areas to investigate:
1. Actual slot timing vs assumed 400ms
2. Elapsed time calculation in feature processing
3. Gaussian signal generation timing
4. Evaluation baseline calculations
5. Model inference timing alignment
"""

import os
import sys
import numpy as np
import pandas as pd
import json
from datetime import datetime

# Add project paths
sys.path.append('/media/server/SSD/crypto-one/crypto_one_ft')
try:
    from models.feature_defs import SEQ_LEN, SEQ_STRIDE, LOOKAHEAD_SECONDS
except ImportError:
    print("Could not import feature_defs, using defaults")
    SEQ_LEN = 64
    SEQ_STRIDE = 1
    LOOKAHEAD_SECONDS = 120

def analyze_timing_constants():
    """Analyze the fundamental timing constants used in the system."""
    print("=" * 80)
    print("TIMING CONSTANTS ANALYSIS")
    print("=" * 80)
    
    print("Core parameters:")
    print(f"  SEQ_LEN: {SEQ_LEN} timesteps")
    print(f"  SEQ_STRIDE: {SEQ_STRIDE}")
    print(f"  LOOKAHEAD_SECONDS: {LOOKAHEAD_SECONDS}s")
    print()
    
    # Check assumed vs actual slot timing
    assumed_slot_ms = 400.0
    print(f"Assumed slot duration: {assumed_slot_ms}ms")
    
    # Calculate theoretical offsets
    original_offset_s = (SEQ_LEN - 1) * (assumed_slot_ms / 1000.0)
    corrected_offset_s = (SEQ_LEN - 1 - 6) * (assumed_slot_ms / 1000.0)  # 6 timestep correction
    
    print(f"Theoretical sequence labeling offset:")
    print(f"  Original (i+63): {original_offset_s:.1f}s")
    print(f"  Corrected (i+57): {corrected_offset_s:.1f}s")
    print(f"  Correction applied: {original_offset_s - corrected_offset_s:.1f}s")
    print()
    
    # Check if 74.5s could come from different timing assumptions
    target_offset = 74.5
    print(f"Investigating 74.5s offset:")
    
    # If slot duration is different from 400ms
    actual_slot_for_74_5s = (target_offset * 1000) / (SEQ_LEN - 1 - 6)  # Using corrected sequence
    print(f"  If 74.5s offset is from sequence labeling, actual slot duration would be: {actual_slot_for_74_5s:.1f}ms")
    
    # If there are additional timesteps
    additional_steps_for_74_5s = (target_offset * 1000 / assumed_slot_ms) - (SEQ_LEN - 1 - 6)
    print(f"  If slot=400ms correct, additional timesteps needed: {additional_steps_for_74_5s:.1f}")
    
    return assumed_slot_ms

def analyze_gaussian_timing_generation():
    """Analyze how the Gaussian sell signals are generated."""
    print("=" * 80) 
    print("GAUSSIAN SIGNAL TIMING ANALYSIS")
    print("=" * 80)
    
    # Parameters from build_features_sell.py
    target_seconds_before_sell = 2.5
    sigma_slots = 2.0
    slot_ms = 400.0
    
    print(f"Gaussian parameters:")
    print(f"  Target: {target_seconds_before_sell}s before sell")
    print(f"  Sigma: {sigma_slots} slots = {sigma_slots * slot_ms / 1000:.1f}s")
    print()
    
    # Simulate the Gaussian generation
    # This is how it's done in the code:
    # g["sell_now"] = np.exp(-0.5 * ((lead_s - target) / sigma) ** 2)
    
    sigma_seconds = sigma_slots * (slot_ms / 1000.0)
    
    test_times = np.array([0, 1, 2, 2.5, 3, 4, 5, 10, 20, 50, 100])
    gaussian_values = np.exp(-0.5 * ((test_times - target_seconds_before_sell) / sigma_seconds) ** 2)
    
    print("Gaussian signal strength at different lead times:")
    print("Lead time (s) | Signal strength")
    print("-" * 30)
    for t, g in zip(test_times, gaussian_values):
        marker = " ← TARGET" if t == target_seconds_before_sell else ""
        print(f"{t:11.1f} | {g:12.4f}{marker}")
    print()
    
def load_and_analyze_features():
    """Load feature data and analyze timing patterns."""
    print("=" * 80)
    print("FEATURE DATA TIMING ANALYSIS")
    print("=" * 80)
    
    features_dir = "/media/server/SSD/crypto-one/crypto_one_ft/features"
    
    # Find latest version
    if not os.path.exists(features_dir):
        print(f"Features directory not found: {features_dir}")
        return None
    
    versions = [d for d in os.listdir(features_dir) if d.startswith("sell_v")]
    if not versions:
        print("No sell feature versions found")
        return None
    
    latest_version = sorted(versions, key=lambda x: int(x.split('v')[1]))[-1]
    version_dir = os.path.join(features_dir, latest_version)
    seq_dir = os.path.join(version_dir, "sequences")
    
    print(f"Analyzing: {version_dir}")
    
    if not os.path.exists(seq_dir):
        print("Sequences directory not found")
        return None
    
    # Load metadata
    meta_path = os.path.join(version_dir, "meta.json")
    if os.path.exists(meta_path):
        with open(meta_path, 'r') as f:
            meta = json.load(f)
        print(f"Dataset: {meta.get('num_sequences', 0):,} sequences")
        print(f"Features: {meta.get('feature_dim', 0)} dimensions")
        print()
    
    # Load first shard for analysis
    seq_files = [f for f in os.listdir(seq_dir) if f.startswith("seq_") and f.endswith(".npy")]
    if not seq_files:
        print("No sequence files found")
        return None
    
    first_shard = seq_files[0].split('_')[1].split('.')[0]
    
    try:
        elapsed = np.load(os.path.join(seq_dir, f"elapsed_{first_shard}.npy"))
        y_sell = np.load(os.path.join(seq_dir, f"y_sell_{first_shard}.npy"))
        
        print(f"Loaded shard {first_shard}:")
        print(f"  Samples: {len(elapsed):,}")
        print(f"  Elapsed time range: {elapsed.min():.1f}s to {elapsed.max():.1f}s")
        print(f"  Sell signal range: {y_sell.min():.4f} to {y_sell.max():.4f}")
        print()
        
        # Analyze high sell signals
        high_sell_threshold = 0.5
        high_sell_mask = y_sell > high_sell_threshold
        high_sell_count = high_sell_mask.sum()
        
        if high_sell_count > 0:
            high_sell_elapsed = elapsed[high_sell_mask]
            print(f"High sell signals (>{high_sell_threshold}):")
            print(f"  Count: {high_sell_count:,} ({high_sell_count/len(elapsed):.3%})")
            print(f"  Mean elapsed time: {high_sell_elapsed.mean():.2f}s")
            print(f"  Median elapsed time: {np.median(high_sell_elapsed):.2f}s")
            print(f"  Std elapsed time: {high_sell_elapsed.std():.2f}s")
            print()
            
            # Check timing vs 2.5s target
            target = 2.5
            timing_errors = high_sell_elapsed - target
            
            print(f"Timing vs 2.5s target:")
            print(f"  Mean error: {timing_errors.mean():.2f}s")
            print(f"  Median error: {np.median(timing_errors):.2f}s")
            print(f"  Std error: {timing_errors.std():.2f}s")
            print()
            
            # Distribution analysis
            ranges = [
                (0, 2.0, "Too early (0-2s)"),
                (2.0, 3.0, "Target range (2-3s)"),  
                (3.0, 10.0, "Slightly late (3-10s)"),
                (10.0, 50.0, "Late (10-50s)"),
                (50.0, 100.0, "Very late (50-100s)"),
                (100.0, float('inf'), "Extremely late (>100s)")
            ]
            
            print("Distribution of high sell signal timing:")
            for min_t, max_t, desc in ranges:
                count = ((high_sell_elapsed >= min_t) & (high_sell_elapsed < max_t)).sum()
                pct = count / high_sell_count * 100
                print(f"  {desc}: {count:,} ({pct:.1f}%)")
            print()
            
            return high_sell_elapsed
        else:
            print("No high sell signals found")
            return None
            
    except FileNotFoundError as e:
        print(f"Could not load shard files: {e}")
        return None

def investigate_74_5_offset_sources():
    """Investigate potential sources of the 74.5s offset."""
    print("=" * 80)
    print("74.5 SECOND OFFSET INVESTIGATION")
    print("=" * 80)
    
    target_offset = 74.5
    slot_ms = 400.0
    
    print(f"Investigating possible sources of {target_offset}s offset:")
    print()
    
    # Source 1: Sequence labeling with different slot timing
    seq_offset_steps = SEQ_LEN - 1 - 6  # Current corrected labeling
    implied_slot_ms = (target_offset * 1000) / seq_offset_steps
    print(f"1. Sequence labeling offset:")
    print(f"   Current: {seq_offset_steps} steps × {slot_ms}ms = {seq_offset_steps * slot_ms / 1000:.1f}s")
    print(f"   If {target_offset}s: {seq_offset_steps} steps × {implied_slot_ms:.1f}ms")
    print(f"   Implied slot duration: {implied_slot_ms:.1f}ms vs assumed {slot_ms}ms")
    print()
    
    # Source 2: Multiple timing offsets combined
    print(f"2. Combined offset sources:")
    
    # Corrected sequence offset
    current_seq_offset = seq_offset_steps * slot_ms / 1000
    remaining_offset = target_offset - current_seq_offset
    
    print(f"   Corrected sequence offset: {current_seq_offset:.1f}s")
    print(f"   Remaining offset needed: {remaining_offset:.1f}s")
    print(f"   Remaining as timesteps: {remaining_offset * 1000 / slot_ms:.1f} steps")
    print()
    
    # Source 3: Evaluation timing misalignment  
    print(f"3. Potential evaluation issues:")
    print(f"   - Wrong baseline in evaluation (comparing against wrong timestamp)")
    print(f"   - Model inference timing offset")
    print(f"   - Data preprocessing timing shift")
    print(f"   - Gaussian center vs sequence alignment mismatch")
    print()
    
    # Source 4: Raw data timing issues
    print(f"4. Raw data timing possibilities:")
    elapsed_in_steps = target_offset * 1000 / slot_ms
    print(f"   {target_offset}s = {elapsed_in_steps:.1f} timesteps")
    print(f"   Could be related to:")
    print(f"   - Trade start vs first data point offset")  
    print(f"   - Sell event timestamp vs last data point offset")
    print(f"   - Feature processing window alignment")
    print()

def create_timing_test_case():
    """Create a simple test case to validate timing alignment."""
    print("=" * 80)
    print("TIMING TEST CASE CREATION")  
    print("=" * 80)
    
    print("Test case scenario:")
    print("  Trade duration: 200 slots (80 seconds at 400ms/slot)")
    print("  Sell occurs at slot 200")
    print("  Gaussian target: 2.5s before sell (slot 193.75)")
    print()
    
    total_slots = 200
    sell_slot = 200
    slot_ms = 400.0
    target_timing_s = 2.5
    target_slot = sell_slot - (target_timing_s * 1000 / slot_ms)
    
    print(f"Simulated sequence generation:")
    
    # Simulate current corrected approach
    timing_offset_from_end = 6
    sequences = []
    
    for i in range(0, total_slots - SEQ_LEN + 1, SEQ_STRIDE):
        seq_start = i
        seq_end = i + SEQ_LEN - 1
        
        # Current corrected labeling approach
        label_idx = i + SEQ_LEN - 1 - timing_offset_from_end  # i+57
        
        # Calculate timing
        time_from_label_to_sell = (sell_slot - label_idx) * (slot_ms / 1000)
        elapsed_at_label = label_idx * (slot_ms / 1000) 
        time_remaining_at_label = (total_slots - label_idx) * (slot_ms / 1000)
        
        sequences.append({
            'seq_start': seq_start,
            'seq_end': seq_end, 
            'label_idx': label_idx,
            'time_to_sell': time_from_label_to_sell,
            'elapsed_time': elapsed_at_label,
            'time_remaining': time_remaining_at_label
        })
    
    # Find sequence closest to target
    seq_df = pd.DataFrame(sequences)
    target_seq = seq_df.iloc[seq_df['time_to_sell'].sub(target_timing_s).abs().idxmin()]
    
    print(f"Sequence closest to {target_timing_s}s target:")
    print(f"  Sequence: slots {target_seq['seq_start']}-{target_seq['seq_end']}")  
    print(f"  Label from slot: {target_seq['label_idx']}")
    print(f"  Time label to sell: {target_seq['time_to_sell']:.2f}s")
    print(f"  Elapsed time at label: {target_seq['elapsed_time']:.2f}s")
    print()
    
    print("Key insight:")
    timing_error = target_seq['time_to_sell'] - target_timing_s
    print(f"  Timing error: {timing_error:.2f}s")
    print(f"  This shows the systematic offset in the labeling approach")
    print()
    
    # Check what the original approach would have given
    original_label_idx = target_seq['seq_start'] + SEQ_LEN - 1  # i+63
    original_time_to_sell = (sell_slot - original_label_idx) * (slot_ms / 1000)
    original_timing_error = original_time_to_sell - target_timing_s
    
    print(f"Comparison to original approach (i+63):")
    print(f"  Original time to sell: {original_time_to_sell:.2f}s")  
    print(f"  Original timing error: {original_timing_error:.2f}s")
    print(f"  Improvement: {original_timing_error - timing_error:.2f}s")
    print()

def main():
    """Main analysis function."""
    print("DEBUGGING 74.5 SECOND TIMING OFFSET")
    print("Investigation started:", datetime.now().strftime("%Y-%m-%d %H:%M:%S"))
    print()
    
    # Step 1: Analyze timing constants
    slot_ms = analyze_timing_constants()
    print()
    
    # Step 2: Analyze Gaussian generation
    analyze_gaussian_timing_generation()
    print()
    
    # Step 3: Load and analyze feature data
    high_sell_elapsed = load_and_analyze_features()
    print()
    
    # Step 4: Investigate 74.5s offset sources
    investigate_74_5_offset_sources()
    print()
    
    # Step 5: Create test case
    create_timing_test_case()
    print()
    
    # Summary and recommendations
    print("=" * 80)
    print("SUMMARY AND NEXT STEPS")
    print("=" * 80)
    print()
    
    print("Key findings:")
    print("1. Code shows sequence labeling was corrected from i+63 to i+57")
    print("   This should have reduced timing offset by ~2.4s")
    print("2. However, 74.5s systematic offset persists")  
    print("3. This suggests the issue may be in:")
    print("   - Actual slot timing different from 400ms assumption")
    print("   - Additional preprocessing offsets not accounted for")
    print("   - Evaluation baseline calculation errors")
    print("   - Model inference timing misalignment")
    print()
    
    if high_sell_elapsed is not None:
        mean_elapsed = high_sell_elapsed.mean()
        error_from_target = mean_elapsed - 2.5
        print(f"4. Feature data analysis shows:")
        print(f"   Mean elapsed time for high sell signals: {mean_elapsed:.2f}s")
        print(f"   Error from 2.5s target: {error_from_target:.2f}s")
        
        if abs(error_from_target - 74.5) < 5.0:
            print(f"   ⚠️  This matches the reported 74.5s offset!")
        elif error_from_target > 50:
            print(f"   ⚠️  Large offset detected, but not exactly 74.5s")
        else:
            print(f"   ✅ Offset within reasonable range")
    print()
    
    print("Recommended next steps:")
    print("1. Verify actual slot timing in raw data (may not be exactly 400ms)")
    print("2. Check elapsed time calculation in feature builder")
    print("3. Examine model evaluation timing baseline")
    print("4. Trace through a single trade end-to-end")
    print("5. Run comprehensive timing validation on recent model")
    print()

if __name__ == "__main__":
    main()