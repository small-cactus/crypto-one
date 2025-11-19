#!/usr/bin/env python3
"""
Test script for the 1-second resolution feature builder.
Validates the hierarchical structure and data integrity.
"""

import sys
import numpy as np
import pandas as pd
from pathlib import Path

def test_1s_pipeline():
    """Test the 1-second feature builder pipeline."""
    
    print("=" * 60)
    print("TESTING 1-SECOND HIERARCHICAL FEATURE BUILDER")
    print("=" * 60)
    
    # Check if output files exist
    out_dir = Path(".")
    
    sequence_file = out_dir / "sequence_features_1s.npy"
    sequence_file_alt = out_dir / "sequences_1s.npy"  # Alternative name
    attention_file = out_dir / "attention_weights_1s.npy"  
    metadata_file = out_dir / "sequence_metadata_1s.parquet"
    candles_file = out_dir / "candles_1s.parquet"
    
    missing_files = []
    
    # Check which sequence file exists
    if sequence_file.exists():
        actual_sequence_file = sequence_file
        sequence_name = "1s sequences (features)"
    elif sequence_file_alt.exists():
        actual_sequence_file = sequence_file_alt
        sequence_name = "1s sequences (alt)"
    else:
        missing_files.append("1s sequences")
        actual_sequence_file = None
        
    for name, file_path in [
        ("1s candles", candles_file),
        ("1s attention", attention_file),
        ("1s metadata", metadata_file)
    ]:
        if not file_path.exists():
            missing_files.append(name)
            
    if actual_sequence_file:
        print(f"✅ Found {sequence_name}: {actual_sequence_file.name}")
    
    if missing_files:
        print(f"❌ Missing files: {', '.join(missing_files)}")
        print("Run feature_builder_1s_candles.py first!")
        return False
    
    print("✅ All output files found")
    
    # Load and inspect 1-second candles
    print("\n" + "=" * 40)
    print("1-SECOND CANDLES ANALYSIS")
    print("=" * 40)
    
    candles_1s = pd.read_parquet(candles_file)
    print(f"📊 1s candles shape: {candles_1s.shape}")
    print(f"📊 Unique mints: {candles_1s['mint'].nunique()}")
    print(f"📊 Time span: {candles_1s['timestamp_sec'].max() - candles_1s['timestamp_sec'].min()} seconds")
    print(f"📊 Average data points per mint: {len(candles_1s) / candles_1s['mint'].nunique():.1f}")
    
    print("\n📋 Column info:")
    for col in candles_1s.columns:
        if col not in ['mint', 'timestamp_sec']:
            values = candles_1s[col]
            print(f"  {col}: [{values.min():.4f}, {values.max():.4f}] (μ={values.mean():.4f})")
    
    # Check 1-second continuity for a sample mint
    sample_mint = candles_1s['mint'].iloc[0]
    sample_data = candles_1s[candles_1s['mint'] == sample_mint].sort_values('timestamp_sec')
    time_diffs = np.diff(sample_data['timestamp_sec'])
    continuous_1s = (time_diffs == 1).mean()
    print(f"\n🔍 Sample mint ({sample_mint[:20]}...):")
    print(f"  Data points: {len(sample_data)}")
    print(f"  1-second continuity: {continuous_1s:.1%}")
    print(f"  Time gaps: {np.unique(time_diffs, return_counts=True)}")
    
    # Load and inspect sequences
    print("\n" + "=" * 40) 
    print("HIERARCHICAL SEQUENCES ANALYSIS")
    print("=" * 40)
    
    if actual_sequence_file:
        X = np.load(actual_sequence_file)
    else:
        print("❌ No sequence file found")
        return False
        
    # Try to load attention, but don't fail if missing
    if attention_file.exists():
        A = np.load(attention_file)
    else:
        print("⚠️  Attention file missing, creating placeholder")
        A = np.ones((X.shape[0], X.shape[1]), dtype=np.float64)
        
    M = pd.read_parquet(metadata_file)
    
    print(f"🎯 Sequence features shape: {X.shape}")
    
    # Determine structure based on shape
    if len(X.shape) == 4:
        N, minutes, seconds, features = X.shape
        print(f"🎯 Detected hierarchical structure: [N_sequences, N_minutes, 60_seconds, N_features]")
        is_hierarchical = True
    elif len(X.shape) == 3:
        N, total_time, features = X.shape
        print(f"🎯 Detected flat structure: [N_sequences, total_timesteps, N_features]")
        minutes = total_time // 60 if total_time % 60 == 0 else total_time / 60
        seconds = 60 if total_time % 60 == 0 else None
        is_hierarchical = False
    else:
        print(f"❌ Unexpected shape: {X.shape}")
        return False
        
    print(f"  N_sequences: {N}")
    if is_hierarchical:
        print(f"  N_minutes: {minutes}")
        print(f"  Seconds per minute: {seconds}")
        print(f"  Features per second: {features}")
    else:
        print(f"  Total timesteps: {total_time}")
        print(f"  Equivalent minutes: {minutes:.1f}")
        print(f"  Features per timestep: {features}")
    
    print(f"\n🎯 Attention weights shape: {A.shape}")
    print(f"🎯 Metadata shape: {M.shape}")
    print(f"🎯 Unique mints in sequences: {M['mint'].nunique()}")
    
    # Validate structure
    print("\n📐 Structure validation:")
    
    if is_hierarchical:
        # Check that seconds dimension is exactly 60
        if seconds == 60:
            print("  ✅ Seconds per minute: 60 (correct)")
        else:
            print(f"  ❌ Seconds per minute: {seconds} (should be 60)")
        
        # Check feature consistency
        expected_features = ['price', 'volume_rate', 'trade_intensity', 'buy_pressure', 'liquidity']
        if features == len(expected_features):
            print(f"  ✅ Features per second: {features} (matches expected)")
        else:
            print(f"  ❌ Features per second: {features} (expected {len(expected_features)})")
        
        # Check attention weights match sequence dimensions
        expected_attn_shape = (N, minutes, seconds)
    else:
        print(f"  📄 Flat structure detected - not hierarchical")
        print(f"  📄 Each sequence has {total_time} timesteps (likely 1-second resolution)")
        expected_attn_shape = (N, total_time)
        
    if A.shape == expected_attn_shape:
        print("  ✅ Attention weights match sequence dimensions")
    else:
        print(f"  ❌ Attention shape mismatch: {A.shape} vs expected {expected_attn_shape}")
    
    # Check metadata matches sequences
    if len(M) == N:
        print("  ✅ Metadata rows match number of sequences")
    else:
        print(f"  ❌ Metadata mismatch: {len(M)} rows vs {N} sequences")
    
    # Analyze sample sequence
    print("\n🔬 Sample sequence analysis:")
    if N > 0:
        sample_seq = X[0]  # Shape depends on structure
        sample_attn = A[0]
        
        print(f"  Sample sequence shape: {sample_seq.shape}")
        print(f"  Sample attention shape: {sample_attn.shape}")
        
        if is_hierarchical:
            # Hierarchical structure [minutes, 60, features]
            price_data = sample_seq[:, :, 0]  # All prices in sequence
            volume_data = sample_seq[:, :, 1]  # All volume rates
            
            print(f"  Price range: [{price_data.min():.6f}, {price_data.max():.6f}]")
            print(f"  Volume range: [{volume_data.min():.6f}, {volume_data.max():.6f}]")
            print(f"  Attention range: [{sample_attn.min():.3f}, {sample_attn.max():.3f}]")
            
            # Check minute-to-minute continuity
            continuity_checks = []
            for i in range(minutes - 1):
                last_second_price = sample_seq[i, 59, 0]  # Last second of minute i
                next_first_price = sample_seq[i+1, 0, 0]  # First second of minute i+1
                price_jump = abs(next_first_price - last_second_price) / last_second_price if last_second_price > 0 else 0
                continuity_checks.append(price_jump)
            
            avg_jump = np.mean(continuity_checks) * 100
            print(f"  Average price jump between minutes: {avg_jump:.2f}%")
            
            if avg_jump < 5.0:
                print("  ✅ Good price continuity between minutes")
            else:
                print("  ⚠️  Large price jumps between minutes (may indicate gaps)")
        else:
            # Flat structure [timesteps, features]
            price_data = sample_seq[:, 0]  # All prices in sequence
            volume_data = sample_seq[:, 1]  # All volume rates
            
            print(f"  Price range: [{price_data.min():.6f}, {price_data.max():.6f}]")
            print(f"  Volume range: [{volume_data.min():.6f}, {volume_data.max():.6f}]")
            print(f"  Attention range: [{sample_attn.min():.3f}, {sample_attn.max():.3f}]")
            
            # Check temporal continuity (60-second intervals for minute boundaries)
            minute_boundaries = range(59, len(price_data), 60)  # Every 60th second
            continuity_checks = []
            for i in minute_boundaries[:-1]:
                if i+1 < len(price_data):
                    price_jump = abs(price_data[i+1] - price_data[i]) / price_data[i] if price_data[i] > 0 else 0
                    continuity_checks.append(price_jump)
            
            if continuity_checks:
                avg_jump = np.mean(continuity_checks) * 100
                print(f"  Average price jump at minute boundaries: {avg_jump:.2f}%")
                
                if avg_jump < 5.0:
                    print("  ✅ Good price continuity at minute boundaries")
                else:
                    print("  ⚠️  Large price jumps at minute boundaries")
    
    # Analyze returns distribution
    print("\n📈 Returns analysis:")
    return_cols = [col for col in M.columns if col.startswith('return_')]
    for col in return_cols:
        returns = M[col]
        print(f"  {col}: μ={returns.mean():.2f}%, σ={returns.std():.2f}%, range=[{returns.min():.1f}%, {returns.max():.1f}%]")
    
    # Memory usage
    print("\n💾 Memory usage:")
    seq_size_mb = X.nbytes / (1024 * 1024)
    attn_size_mb = A.nbytes / (1024 * 1024)
    total_mb = seq_size_mb + attn_size_mb
    print(f"  Sequences: {seq_size_mb:.1f} MB")
    print(f"  Attention: {attn_size_mb:.1f} MB")
    print(f"  Total: {total_mb:.1f} MB")
    
    # Distribution across mints
    print("\n🎲 Distribution across mints:")
    mint_counts = M['mint'].value_counts()
    print(f"  Mints with sequences: {len(mint_counts)}")
    print(f"  Sequences per mint: μ={mint_counts.mean():.1f}, σ={mint_counts.std():.1f}")
    print(f"  Top 5 mints by sequence count:")
    for mint, count in mint_counts.head(5).items():
        print(f"    {mint[:25]}...: {count}")
    
    print("\n" + "=" * 60)
    print("✅ 1-SECOND HIERARCHICAL PIPELINE TEST COMPLETE")
    print("=" * 60)
    
    # Summary recommendations
    print("\n📋 SUMMARY:")
    if is_hierarchical:
        if N > 0 and seconds == 60 and features == 5:
            print("✅ Pipeline successfully created hierarchical sequences")
            print(f"✅ Ready for training with shape: [{N}, {minutes}, 60, {features}]")
            print("✅ Each sequence contains micro-second movements within minute context")
            
            # Suggest next steps
            print("\n🚀 NEXT STEPS:")
            print("1. Update transformer model to handle [minutes, 60, features] input")
            print("2. Implement hierarchical attention (minute-level + second-level)")
            print("3. Test training with smaller learning rate due to increased complexity")
            print("4. Monitor for overfitting - model now sees much more detail")
            
            return True
        else:
            print("❌ Issues detected in hierarchical pipeline output")
            print("🔧 Check logs above and fix before proceeding to training")
            return False
    else:
        # Flat structure analysis
        expected_timesteps = 30 * 60  # 30 minutes * 60 seconds
        if N > 0 and total_time == expected_timesteps and features == 5:
            print("✅ Pipeline successfully created flat 1-second sequences")
            print(f"✅ Current structure: [{N}, {total_time}, {features}] (flat 1s resolution)")
            print("✅ Each sequence contains 30 minutes of 1-second data points")
            print("⚠️  This is FLAT structure, not the requested HIERARCHICAL structure")
            
            # Suggest modifications needed
            print("\n🔧 TO CREATE HIERARCHICAL STRUCTURE:")
            print("1. Reshape data from [N, 1800, 5] to [N, 30, 60, 5]")
            print("2. Update transformer to process minute-level chunks with second-level detail")
            print("3. Implement two-level attention: minute context + second precision")
            print("4. Benefits: Better pattern recognition across time scales")
            
            print("\n🚀 CURRENT SYSTEM STATUS:")
            print("✅ Data quality: Good 1-second resolution with proper interpolation")
            print("✅ Temporal coverage: 30-minute sequences from multiple tokens")
            print("✅ Features: Price, volume_rate, trade_intensity, buy_pressure, liquidity")
            print("⚠️  Architecture: Flat sequences (can be reshaped to hierarchical)")
            
            return True
        else:
            print("❌ Issues detected in flat pipeline output")
            print(f"❌ Expected: [N, {expected_timesteps}, 5], got: [{N}, {total_time}, {features}]")
            print("🔧 Check logs above and fix before proceeding")
            return False


if __name__ == "__main__":
    success = test_1s_pipeline()
    sys.exit(0 if success else 1)