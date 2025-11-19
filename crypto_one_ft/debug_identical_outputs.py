#!/usr/bin/env python3
"""Debug why model outputs identical probabilities for different sequences."""

import os
import sys
import numpy as np
import torch

# Add project root to path  
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from models.train_buy_shards import load_shards, GrowingSequenceDataset
from models.ft_transformer_buy import FTBuyModel

def debug_identical_outputs():
    print("=== DEBUGGING IDENTICAL MODEL OUTPUTS ===")
    
    # Load same data as training
    features_dir = "E:/crypto-one/crypto_one_ft/features/sell_v89_uniform_scaled"
    labels_dir = "E:/crypto-one/crypto_one_ft/features/buy_labels_fast2"
    
    X, y, feature_names = load_shards(features_dir, labels_dir)
    X = X[:10, :, :]  # First 10 sequences only
    y = y[:10]
    
    print(f"Loaded data: X={X.shape}, y={y.shape}")
    
    print(f"\n1. CHECKING INPUT SEQUENCE DIFFERENCES")
    
    # Check if different sequences actually have different values
    seq1 = X[0, :5, :]  # First 5 timesteps of sequence 0
    seq2 = X[1, :5, :]  # First 5 timesteps of sequence 1
    
    print(f"Sequence 0 first 5 timesteps, first 3 features:")
    print(seq1[:, :3])
    print(f"Sequence 1 first 5 timesteps, first 3 features:")
    print(seq2[:, :3])
    
    diff = np.abs(seq1 - seq2).max()
    print(f"Max difference between sequences: {diff}")
    
    if diff < 1e-6:
        print("❌ ISSUE: Sequences are nearly identical!")
    else:
        print(f"✅ Sequences are different (max diff: {diff})")
    
    print(f"\n2. CHECKING GROWING SEQUENCE DATASET")
    
    # Create dataset
    dataset = GrowingSequenceDataset(X, y, feature_names, max_seq_len=32)  # Use small length for debug
    
    # Get a few samples
    sample1 = dataset[0]  # Sequence 0, length 1
    sample2 = dataset[1]  # Sequence 0, length 2
    sample3 = dataset[32] # Sequence 1, length 1 (if exists)
    
    print(f"Sample 1 (seq 0, len 1): x.shape={sample1[0].shape}, x[0,:]={sample1[0][0, :3].numpy()}")
    print(f"Sample 2 (seq 0, len 2): x.shape={sample2[0].shape}, x[0,:]={sample2[0][0, :3].numpy()}")
    if len(dataset) > 32:
        print(f"Sample 3 (seq 1, len 1): x.shape={sample3[0].shape}, x[0,:]={sample3[0][0, :3].numpy()}")
    
    print(f"\n3. TESTING MODEL ARCHITECTURE")
    
    # Create model with same settings as training
    model = FTBuyModel(
        num_dynamic=8,  # Same as training
        num_context=0,
        d_token=16,
        seq_len=32,
        n_layers=2,
        disable_attn=False
    )
    model.eval()
    
    print(f"Model created: {sum(p.numel() for p in model.parameters())} parameters")
    
    # Test with different inputs
    with torch.no_grad():
        # Test 1: Two very different single timesteps
        x1 = torch.ones(1, 1, 8) * 100.0   # All 100s
        x2 = torch.ones(1, 1, 8) * 200.0   # All 200s
        
        out1 = model(x1)[0]  # logits
        out2 = model(x2)[0]  # logits
        
        print(f"\nTest 1 - Different single timesteps:")
        print(f"  Input x1 (100s): {x1[0, 0, :3].numpy()}")
        print(f"  Input x2 (200s): {x2[0, 0, :3].numpy()}")
        print(f"  Output logit1: {float(out1):.6f}")
        print(f"  Output logit2: {float(out2):.6f}")
        print(f"  Difference: {abs(float(out1) - float(out2)):.8f}")
        
        if abs(float(out1) - float(out2)) < 1e-6:
            print("❌ ISSUE: Model gives identical outputs for different inputs!")
        
        # Test 2: Different sequence lengths
        x3 = torch.randn(1, 3, 8)  # 3 timesteps
        x4 = torch.randn(1, 5, 8)  # 5 timesteps
        
        out3 = model(x3)[0]
        out4 = model(x4)[0]
        
        print(f"\nTest 2 - Different sequence lengths:")
        print(f"  Seq len 3: logit={float(out3):.6f}")
        print(f"  Seq len 5: logit={float(out4):.6f}")
        print(f"  Difference: {abs(float(out3) - float(out4)):.8f}")
    
    print(f"\n4. TESTING ATTENTION WEIGHTS")
    
    # Debug the attention mechanism I added
    with torch.no_grad():
        x_test = torch.randn(2, 4, 8)  # Batch=2, Seq=4, Features=8
        
        # Manually compute what the attention weights should be
        S = 4
        pos_weights = torch.arange(S, device=x_test.device).float() + 1.0  # [1, 2, 3, 4]
        pos_weights = pos_weights / S  # [0.25, 0.5, 0.75, 1.0]
        attn_weights = torch.softmax(pos_weights, dim=0)
        
        print(f"Expected attention weights for seq_len=4: {attn_weights.numpy()}")
        print(f"Later timesteps should have higher weights: {attn_weights[-1]:.3f} > {attn_weights[0]:.3f}")
    
    print(f"\n5. CHECKING FOR TRAINING ISSUES")
    
    # The model might be undertrained - check if it's still at initialization
    with torch.no_grad():
        # Get model's buy_head bias (should be initialized to target rate)
        buy_bias = model.buy_head.bias.item()
        print(f"Buy head bias: {buy_bias:.3f}")
        print(f"This corresponds to probability: {torch.sigmoid(torch.tensor(buy_bias)):.3f}")
        
        # If the model outputs are very close to this bias, it means the model
        # hasn't learned to deviate from its initialization
        test_input = torch.randn(1, 3, 8)
        test_output = model(test_input)[0]
        
        deviation = abs(float(test_output) - buy_bias)
        print(f"Model output deviation from bias: {deviation:.6f}")
        
        if deviation < 0.1:
            print("❌ ISSUE: Model hasn't learned - outputs still close to initialization bias!")
        else:
            print("✅ Model has learned - outputs deviate from initialization")

if __name__ == "__main__":
    debug_identical_outputs()