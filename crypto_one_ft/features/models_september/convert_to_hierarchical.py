#!/usr/bin/env python3
"""
Convert existing flat 1-second sequences to hierarchical structure.

Transforms:
- Input:  [N, 1800, 5] - flat 1-second sequences 
- Output: [N, 30, 60, 5] - hierarchical minutes×seconds×features

This allows the model to see micro-movements (1-second changes) within 
the context of minute-level patterns for hierarchical learning.
"""

import numpy as np
import pandas as pd
from pathlib import Path
import time

def log(msg: str):
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)

def convert_to_hierarchical():
    """Convert flat sequences to hierarchical structure."""
    
    log("Converting flat 1-second sequences to hierarchical structure...")
    
    # Load existing flat sequences
    flat_file = Path("sequences_1s.npy")
    if not flat_file.exists():
        log("❌ Error: sequences_1s.npy not found!")
        return False
    
    log("Loading flat sequences...")
    X_flat = np.load(flat_file)
    log(f"Loaded flat sequences with shape: {X_flat.shape}")
    
    # Validate expected shape
    N, total_timesteps, features = X_flat.shape
    expected_timesteps = 30 * 60  # 30 minutes * 60 seconds
    
    if total_timesteps != expected_timesteps:
        log(f"❌ Error: Expected {expected_timesteps} timesteps, got {total_timesteps}")
        return False
        
    if features != 5:
        log(f"❌ Error: Expected 5 features, got {features}")
        return False
    
    log(f"✅ Input validation passed: {N} sequences × {total_timesteps} timesteps × {features} features")
    
    # Reshape to hierarchical structure
    log("Reshaping to hierarchical structure [N, minutes, seconds, features]...")
    minutes = 30
    seconds_per_minute = 60
    
    # Reshape: [N, 1800, 5] → [N, 30, 60, 5]
    X_hierarchical = X_flat.reshape(N, minutes, seconds_per_minute, features)
    
    log(f"✅ Reshaped to hierarchical: {X_hierarchical.shape}")
    log(f"   Structure: {N} sequences × {minutes} minutes × {seconds_per_minute} seconds × {features} features")
    
    # Validate the reshape worked correctly
    log("Validating reshape integrity...")
    
    # Check that the data is the same, just reshaped
    flat_sample = X_flat[0].flatten()
    hierarchical_sample = X_hierarchical[0].flatten()
    
    if np.allclose(flat_sample, hierarchical_sample):
        log("✅ Reshape integrity verified - data unchanged")
    else:
        log("❌ Error: Reshape changed the data!")
        return False
    
    # Create hierarchical attention weights
    log("Creating hierarchical attention weights...")
    attention_file = Path("attention_weights_1s.npy")
    if attention_file.exists():
        A_flat = np.load(attention_file)
        log(f"Loaded flat attention weights: {A_flat.shape}")
        
        # Reshape attention weights: [N, 1800] → [N, 30, 60]
        A_hierarchical = A_flat.reshape(N, minutes, seconds_per_minute)
        log(f"Reshaped attention weights: {A_hierarchical.shape}")
    else:
        log("⚠️  No attention weights found, creating uniform weights")
        A_hierarchical = np.ones((N, minutes, seconds_per_minute), dtype=np.float64)
    
    # Save hierarchical versions
    log("Saving hierarchical sequences...")
    np.save("sequence_features_hierarchical.npy", X_hierarchical)
    log(f"✅ Saved sequence_features_hierarchical.npy: {X_hierarchical.shape}")
    
    np.save("attention_weights_hierarchical.npy", A_hierarchical)
    log(f"✅ Saved attention_weights_hierarchical.npy: {A_hierarchical.shape}")
    
    # Copy metadata unchanged
    metadata_file = Path("sequence_metadata_1s.parquet")
    if metadata_file.exists():
        metadata = pd.read_parquet(metadata_file)
        metadata.to_parquet("sequence_metadata_hierarchical.parquet", index=False)
        log(f"✅ Copied metadata: {metadata.shape}")
    
    # Analyze the hierarchical structure
    log("\n" + "=" * 50)
    log("HIERARCHICAL STRUCTURE ANALYSIS")
    log("=" * 50)
    
    # Sample sequence analysis
    sample_seq = X_hierarchical[0]  # [30, 60, 5]
    log(f"Sample sequence shape: {sample_seq.shape}")
    
    # Check price continuity across minute boundaries
    price_data = sample_seq[:, :, 0]  # [30, 60] - all prices
    log(f"Price range: [{price_data.min():.6f}, {price_data.max():.6f}]")
    
    # Check minute-to-minute continuity
    continuity_checks = []
    for minute in range(29):  # 0 to 28
        last_second_price = price_data[minute, 59]      # Last second of current minute
        first_second_price = price_data[minute + 1, 0]  # First second of next minute
        
        if last_second_price > 0:
            price_jump = abs(first_second_price - last_second_price) / last_second_price
            continuity_checks.append(price_jump)
    
    if continuity_checks:
        avg_jump = np.mean(continuity_checks) * 100
        log(f"Average price jump between minutes: {avg_jump:.4f}%")
        
        if avg_jump < 1.0:
            log("✅ Excellent price continuity between minutes")
        elif avg_jump < 5.0:
            log("✅ Good price continuity between minutes")
        else:
            log("⚠️  Noticeable price jumps between minutes")
    
    # Memory usage
    flat_size_mb = X_flat.nbytes / (1024 * 1024)
    hierarchical_size_mb = X_hierarchical.nbytes / (1024 * 1024)
    attention_size_mb = A_hierarchical.nbytes / (1024 * 1024)
    
    log(f"\n💾 Memory usage comparison:")
    log(f"   Flat sequences: {flat_size_mb:.1f} MB")
    log(f"   Hierarchical sequences: {hierarchical_size_mb:.1f} MB")
    log(f"   Hierarchical attention: {attention_size_mb:.1f} MB")
    log(f"   Total hierarchical: {hierarchical_size_mb + attention_size_mb:.1f} MB")
    
    # Feature analysis per minute
    log(f"\n📊 Feature analysis (per minute averages):")
    feature_names = ['price', 'volume_rate', 'trade_intensity', 'buy_pressure', 'liquidity']
    
    for minute in [0, 14, 29]:  # First, middle, last minute
        minute_data = sample_seq[minute, :, :]  # [60, 5]
        log(f"   Minute {minute:2d}:")
        for f, name in enumerate(feature_names):
            avg_val = minute_data[:, f].mean()
            log(f"     {name:15s}: {avg_val:.6f}")
    
    log("\n" + "=" * 50)
    log("✅ CONVERSION TO HIERARCHICAL STRUCTURE COMPLETE")
    log("=" * 50)
    
    log(f"\n📋 SUMMARY:")
    log(f"✅ Converted {N:,} sequences from flat to hierarchical structure")
    log(f"✅ New shape: [{N}, {minutes}, {seconds_per_minute}, {features}] (N × minutes × seconds × features)")
    log(f"✅ Data integrity preserved during reshape")
    log(f"✅ Ready for hierarchical transformer training")
    
    log(f"\n🚀 NEXT STEPS:")
    log(f"1. Update transformer model to handle [minutes, seconds, features] input")
    log(f"2. Implement two-level attention: minute-level context + second-level precision")
    log(f"3. Train with hierarchical sequences for better pattern recognition")
    log(f"4. Use sequence_features_hierarchical.npy for training")
    
    return True

if __name__ == "__main__":
    success = convert_to_hierarchical()
    if success:
        print("\n🎉 Conversion successful! Use sequence_features_hierarchical.npy for training.")
    else:
        print("\n❌ Conversion failed. Check error messages above.")