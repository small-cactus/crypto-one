#!/usr/bin/env python3
"""
Verify that perfect labeling actually changes the data
"""
import numpy as np
import json

# Load normal features
normal_dir = "/media/server/SSD/crypto-one/crypto_one_ft/features/sell_v55/sequences"
perfect_dir = "/media/server/SSD/crypto-one/crypto_one_ft/features/sell_v56/sequences"

# Load data from both
print("Loading normal features...")
normal_seq = np.load(f"{normal_dir}/seq_00000.npy")
normal_sell = np.load(f"{normal_dir}/y_sell_00000.npy")
normal_roi = np.load(f"{normal_dir}/y_roi_00000.npy")

print("Loading perfect features...")
perfect_seq = np.load(f"{perfect_dir}/seq_00000.npy")
perfect_sell = np.load(f"{perfect_dir}/y_sell_00000.npy")
perfect_roi = np.load(f"{perfect_dir}/y_roi_00000.npy")

print(f"Normal dataset: {normal_seq.shape[0]} sequences")
print(f"Perfect dataset: {perfect_seq.shape[0]} sequences")

# Compare sell targets
print("\n=== SELL TARGETS ===")
print(f"Normal sell targets (first 10): {normal_sell[:10]}")
print(f"Perfect sell targets (first 10): {perfect_sell[:10]}")
print(f"Sell targets different: {not np.allclose(normal_sell, perfect_sell, atol=1e-6)}")

# Compare ROI predictions
print("\n=== ROI PREDICTIONS ===") 
print(f"Normal ROI (first 10): {normal_roi[:10]}")
print(f"Perfect ROI (first 10): {perfect_roi[:10]}")
print(f"ROI predictions different: {not np.allclose(normal_roi, perfect_roi, atol=1e-6)}")

# Check metadata
print("\n=== METADATA ===")
with open("/media/server/SSD/crypto-one/crypto_one_ft/features/sell_v55/meta.json") as f:
    normal_meta = json.load(f)
    
with open("/media/server/SSD/crypto-one/crypto_one_ft/features/sell_v56/meta.json") as f:
    perfect_meta = json.load(f)
    
print(f"Normal perfect_label: {normal_meta.get('perfect_label', 'MISSING')}")
print(f"Perfect perfect_label: {perfect_meta.get('perfect_label', 'MISSING')}")

# Compare statistics
print("\n=== STATISTICS ===")
print(f"Normal sell target stats: min={normal_sell.min():.4f}, max={normal_sell.max():.4f}, mean={normal_sell.mean():.4f}")
print(f"Perfect sell target stats: min={perfect_sell.min():.4f}, max={perfect_sell.max():.4f}, mean={perfect_sell.mean():.4f}")

print(f"Normal ROI stats: min={normal_roi.min():.4f}, max={normal_roi.max():.4f}, mean={normal_roi.mean():.4f}")
print(f"Perfect ROI stats: min={perfect_roi.min():.4f}, max={perfect_roi.max():.4f}, mean={perfect_roi.mean():.4f}")

# Check if any non-zero sell targets exist
normal_nonzero = (normal_sell > 0.01).sum()
perfect_nonzero = (perfect_sell > 0.01).sum()
print(f"\nNormal non-zero sell targets: {normal_nonzero}")
print(f"Perfect non-zero sell targets: {perfect_nonzero}")

# Check differences
if not np.allclose(normal_sell, perfect_sell, atol=1e-6) or not np.allclose(normal_roi, perfect_roi, atol=1e-6):
    print("\n✅ SUCCESS: Perfect labeling is working - data is different!")
else:
    print("\n❌ FAILURE: Perfect labeling had no effect - data is identical!")