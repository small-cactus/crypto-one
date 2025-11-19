#!/usr/bin/env python3
"""Test if model properly uses attention and sequence context."""

import os
import sys
import torch
import numpy as np

# Add project root to path  
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from models.train_buy_shards import load_shards, GrowingSequenceDataset, split_train_val_indices
from models.ft_transformer_buy import FTBuyModel

def test_sequence_context():
    """Test if model outputs different probabilities based on sequence context."""
    print("TESTING SEQUENCE CONTEXT AND ATTENTION...")
    
    # Load data
    features_dir = "E:/crypto-one/crypto_one_ft/features/sell_v89" 
    labels_dir = "E:/crypto-one/crypto_one_ft/features/buy_labels_fast2"
    
    X, y, feature_names = load_shards(features_dir, labels_dir)
    X = X[:, :16, :]  # Use seq_len=16 for testing
    
    print(f"Data loaded: X={X.shape}")
    
    # Create model
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model = FTBuyModel(
        num_dynamic=26,
        num_context=0,
        d_token=32,
        seq_len=16,
        n_layers=3,
        disable_attn=False,  # ENSURE attention is enabled
        simple_encoder=False  # ENSURE full transformer
    ).to(device)
    
    model.eval()
    print(f"Model created with attention={'enabled' if model.use_attn else 'DISABLED'}")
    
    # Test 1: Same timestep, different sequence contexts
    print("\nTEST 1: Same timestep, different sequence lengths")
    
    # Get a sequence with varying prices
    test_seq_idx = 1000
    full_sequence = X[test_seq_idx]  # [seq_len, features]
    
    print(f"Testing sequence {test_seq_idx}:")
    price_idx = feature_names.index('price')
    for t in range(min(8, len(full_sequence))):
        price = full_sequence[t, price_idx]
        print(f"  t{t}: price={price:.8f}")
    
    # Test with growing sequence contexts: [1], [1,2], [1,2,3], etc.
    results = []
    with torch.no_grad():
        for seq_len in range(1, 9):  # Test sequences of length 1 to 8
            # Create sequence of length seq_len
            x_seq = full_sequence[:seq_len, :]  # [seq_len, features]
            
            # Extract dynamic features only
            dynamic_idxs = list(range(26))  # First 26 features are dynamic
            x_dynamic = x_seq[:, dynamic_idxs]  # [seq_len, 26]
            
            # Convert to tensor and add batch dimension
            x_tensor = torch.tensor(x_dynamic, dtype=torch.float32, device=device).unsqueeze(0)  # [1, seq_len, 26]
            
            # Get model prediction
            logits, thr, *_ = model(x_tensor)
            prob = torch.sigmoid(logits)
            
            last_price = x_seq[-1, price_idx]
            results.append({
                'seq_len': seq_len,
                'prob': float(prob),
                'logit': float(logits),
                'last_price': float(last_price)
            })
            
            print(f"  Seq len {seq_len}: prob={float(prob):.6f}, logit={float(logits):.3f}, last_price={last_price:.8f}")
    
    # Check if probabilities vary based on context
    probs = [r['prob'] for r in results]
    prob_range = max(probs) - min(probs)
    print(f"\nProbability range: {prob_range:.6f}")
    
    if prob_range < 1e-6:
        print("PROBLEM: All probabilities are identical - model not using sequence context!")
        return False
    else:
        print("GOOD: Probabilities vary with sequence context")
    
    # Test 2: Same sequence length, different content
    print("\nTEST 2: Same length, different sequences")
    
    test_sequences = [1000, 2000, 3000, 5000, 10000]
    seq_len = 8
    
    for i, seq_idx in enumerate(test_sequences):
        if seq_idx >= X.shape[0]:
            continue
            
        sequence = X[seq_idx, :seq_len, :]
        dynamic_idxs = list(range(26))
        x_dynamic = sequence[:, dynamic_idxs]
        x_tensor = torch.tensor(x_dynamic, dtype=torch.float32, device=device).unsqueeze(0)
        
        with torch.no_grad():
            logits, thr, *_ = model(x_tensor)
            prob = torch.sigmoid(logits)
        
        first_price = sequence[0, price_idx]
        last_price = sequence[-1, price_idx]
        print(f"  Seq {seq_idx}: prob={float(prob):.6f}, prices={first_price:.8f} to {last_price:.8f}")
    
    # Test 3: Check attention patterns (if accessible)
    print("\nTEST 3: Checking attention mechanism")
    
    # Create a test sequence with clear pattern (monotonically increasing prices)
    test_sequence = torch.zeros(1, 8, 26, device=device)
    prices = torch.linspace(0.0001, 0.0002, 8)  # Increasing prices
    test_sequence[0, :, 0] = prices  # Set price feature
    
    # Fill other features with small random values
    test_sequence[0, :, 1:] = torch.randn(8, 25, device=device) * 0.001
    
    print("Testing with synthetic increasing price sequence:")
    for t in range(8):
        print(f"  t{t}: price={float(prices[t]):.6f}")
    
    with torch.no_grad():
        logits, thr, *_ = model(test_sequence)
        prob = torch.sigmoid(logits)
        print(f"Model output: prob={float(prob):.6f}, logit={float(logits):.3f}")
    
    # Test 4: Verify model can distinguish good vs bad timing
    print("\nTEST 4: Testing timing sensitivity")
    
    # Create two sequences: one with decreasing prices (good for buying early)
    # and one with increasing prices (good for buying late)
    
    # Decreasing prices - should prefer early timesteps
    decreasing_seq = torch.zeros(1, 8, 26, device=device)
    decreasing_prices = torch.linspace(0.0002, 0.0001, 8)  # Decreasing
    decreasing_seq[0, :, 0] = decreasing_prices
    decreasing_seq[0, :, 1:] = torch.randn(8, 25, device=device) * 0.001
    
    # Increasing prices - should prefer later timesteps  
    increasing_seq = torch.zeros(1, 8, 26, device=device)
    increasing_prices = torch.linspace(0.0001, 0.0002, 8)  # Increasing
    increasing_seq[0, :, 0] = increasing_prices
    increasing_seq[0, :, 1:] = torch.randn(8, 25, device=device) * 0.001
    
    with torch.no_grad():
        # Test with just first timestep vs full sequence
        for seq_name, seq_data, prices in [
            ("Decreasing", decreasing_seq, decreasing_prices),
            ("Increasing", increasing_seq, increasing_prices)
        ]:
            print(f"\n{seq_name} price sequence:")
            for length in [1, 4, 8]:
                subseq = seq_data[:, :length, :]
                logits, thr, *_ = model(subseq)
                prob = torch.sigmoid(logits)
                print(f"  Length {length}: prob={float(prob):.6f}, end_price={float(prices[length-1]):.6f}")
    
    print("\nSEQUENCE CONTEXT TEST COMPLETE")
    return True

if __name__ == "__main__":
    test_sequence_context()