#!/usr/bin/env python3
"""Debug the model architecture to understand why it ignores sequence context."""

import os
import sys
import numpy as np
import torch

# Add project root to path  
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from models.train_buy_shards import load_shards, GrowingSequenceDataset
from models.ft_transformer_buy import FTBuyModel

def debug_model_architecture():
    print("=== DEBUGGING MODEL ARCHITECTURE ===")
    
    # Load uniformly scaled data
    features_dir = "E:/crypto-one/crypto_one_ft/features/sell_v89_uniform_scaled" 
    labels_dir = "E:/crypto-one/crypto_one_ft/features/buy_labels_fast2"
    
    X, y, feature_names = load_shards(features_dir, labels_dir)
    X = X[:, :16, :]  # Use seq_len=16
    
    print(f"Data loaded: X={X.shape}")
    
    # Create dataset
    dataset = GrowingSequenceDataset(X, y, feature_names, max_seq_len=16)
    print(f"Dataset created with {len(dataset)} samples")
    print(f"Using {dataset.num_dyn} meaningful features")
    
    # Create model
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model = FTBuyModel(
        num_dynamic=dataset.num_dyn,  # 8 meaningful features
        num_context=0,
        d_token=32,
        seq_len=16,
        n_layers=3,
        disable_attn=False,  # Ensure attention is enabled
        simple_encoder=False  # Full transformer
    ).to(device)
    
    print(f"Model created with {sum(p.numel() for p in model.parameters())} parameters")
    print(f"Model uses attention: {model.use_attn}")
    
    # Test with different sequence lengths from same base sequence
    print(f"\n=== TESTING SEQUENCE CONTEXT SENSITIVITY ===")
    
    # Get a base sequence and create growing sequences
    base_seq_idx = 0
    base_sequence = X[base_seq_idx]  # [seq_len, features]
    meaningful_features = base_sequence[:, dataset._dyn_col_indices]  # [seq_len, 8]
    
    print(f"Base sequence shape: {meaningful_features.shape}")
    print("Testing model with growing sequences from same base:")
    
    model.eval()
    with torch.no_grad():
        for seq_len in [1, 2, 4, 6, 8]:
            # Create growing sequence
            x_seq = meaningful_features[:seq_len, :]  # [seq_len, 8]
            x_tensor = torch.tensor(x_seq, dtype=torch.float32, device=device).unsqueeze(0)  # [1, seq_len, 8]
            
            print(f"\nSequence length {seq_len}:")
            print(f"  Input shape: {x_tensor.shape}")
            print(f"  Input values (first feature): {x_tensor[0, :, 0].cpu().numpy()}")
            
            # Forward pass
            logits, thr, *other_outputs = model(x_tensor)
            prob = torch.sigmoid(logits)
            
            print(f"  Output: logit={float(logits):.6f}, prob={float(prob):.6f}")
            
            # Check if inputs are actually different
            if seq_len > 1:
                input_var = torch.var(x_tensor[0, :, 0]).item()  # Variance of first feature
                print(f"  Input variance (1st feature): {input_var:.6f}")
    
    # Test with different sequences at same length
    print(f"\n=== TESTING DIFFERENT SEQUENCES ===")
    
    seq_len = 4
    for seq_idx in [0, 1, 2, 3, 4]:
        if seq_idx >= X.shape[0]:
            continue
            
        sequence = X[seq_idx][:seq_len, :]  # [seq_len, features] 
        meaningful_seq = sequence[:, dataset._dyn_col_indices]  # [seq_len, 8]
        x_tensor = torch.tensor(meaningful_seq, dtype=torch.float32, device=device).unsqueeze(0)
        
        with torch.no_grad():
            logits, thr, *_ = model(x_tensor)
            prob = torch.sigmoid(logits)
        
        print(f"Seq {seq_idx}: first_val={meaningful_seq[0, 0]:.6f}, last_val={meaningful_seq[-1, 0]:.6f}, prob={float(prob):.6f}")
    
    # Debug model internals
    print(f"\n=== DEBUGGING MODEL INTERNALS ===")
    
    # Test with a simple sequence
    test_seq = meaningful_features[:4, :]  # [4, 8]
    x_test = torch.tensor(test_seq, dtype=torch.float32, device=device).unsqueeze(0)  # [1, 4, 8]
    
    print(f"Test input shape: {x_test.shape}")
    print(f"Test input (first timestep): {x_test[0, 0, :].cpu().numpy()}")
    print(f"Test input (last timestep): {x_test[0, -1, :].cpu().numpy()}")
    
    model.eval()
    
    # Hook to capture intermediate outputs
    activations = {}
    
    def hook_fn(name):
        def hook(module, input, output):
            activations[name] = output.detach().cpu() if torch.is_tensor(output) else output
        return hook
    
    # Register hooks
    model.enc.register_forward_hook(hook_fn('encoder'))
    if hasattr(model, 'causal_attn'):
        model.causal_attn.register_forward_hook(hook_fn('attention'))
    
    with torch.no_grad():
        logits, thr, *_ = model(x_test)
        prob = torch.sigmoid(logits)
        
        print(f"\nModel output: logit={float(logits):.6f}, prob={float(prob):.6f}")
        
        # Check intermediate activations
        if 'encoder' in activations:
            enc_output = activations['encoder']
            print(f"Encoder output shape: {enc_output.shape}")
            print(f"Encoder output variance: {torch.var(enc_output).item():.6f}")
            
            # Check if encoder outputs vary across timesteps
            if enc_output.dim() == 3 and enc_output.size(1) > 1:
                timestep_vars = []
                for t in range(enc_output.size(1)):
                    timestep_var = torch.var(enc_output[0, t, :]).item()
                    timestep_vars.append(timestep_var)
                print(f"Encoder variance per timestep: {timestep_vars}")
    
    # Test with completely different inputs to see if model responds
    print(f"\n=== TESTING WITH EXTREME INPUTS ===")
    
    # Create artificial sequences with big differences
    artificial_seqs = [
        torch.ones(1, 4, 8, device=device) * 1000,      # All 1000s
        torch.ones(1, 4, 8, device=device) * 2000,      # All 2000s  
        torch.zeros(1, 4, 8, device=device),            # All zeros
    ]
    
    for i, art_seq in enumerate(artificial_seqs):
        with torch.no_grad():
            logits, thr, *_ = model(art_seq)
            prob = torch.sigmoid(logits)
        print(f"Artificial seq {i}: input_mean={torch.mean(art_seq).item():.1f}, prob={float(prob):.6f}")
    
    # Check if model weights are reasonable
    print(f"\n=== MODEL WEIGHT ANALYSIS ===")
    
    total_params = 0
    zero_params = 0
    
    for name, param in model.named_parameters():
        param_count = param.numel()
        zero_count = (param.abs() < 1e-8).sum().item()
        total_params += param_count
        zero_params += zero_count
        
        if param_count < 100:  # Only show small layers
            print(f"{name}: shape={list(param.shape)}, zeros={zero_count}/{param_count}")
    
    print(f"Total parameters: {total_params}")
    print(f"Near-zero parameters: {zero_params} ({zero_params/total_params*100:.1f}%)")
    
    # Check the actual forward pass step by step
    print(f"\n=== STEP-BY-STEP FORWARD PASS ===")
    
    x_debug = meaningful_features[:2, :].unsqueeze(0).to(device)  # [1, 2, 8]
    print(f"Debug input: {x_debug.shape}")
    
    model.eval()
    with torch.no_grad():
        # Step 1: Input processing
        x_sanitized = torch.nan_to_num(x_debug, nan=0.0, posinf=0.0, neginf=0.0)
        print(f"After sanitization: mean={torch.mean(x_sanitized).item():.6f}")
        
        # Step 2: Encoder
        h_seq = model.enc(x_sanitized)
        print(f"After encoder: shape={h_seq.shape}, mean={torch.mean(h_seq).item():.6f}")
        
        # Step 3: Attention (if enabled)
        if model.use_attn and hasattr(model, 'causal_attn'):
            S = h_seq.size(1)
            causal = torch.triu(torch.ones(S, S, dtype=torch.bool, device=h_seq.device), 1)
            attn, _ = model.causal_attn(h_seq, h_seq, h_seq, attn_mask=causal)
            h_seq_attn = h_seq + attn
            print(f"After attention: mean={torch.mean(h_seq_attn).item():.6f}")
        else:
            h_seq_attn = h_seq
            print("Attention disabled or not available")
        
        # Step 4: CNN blocks
        h_cnn = h_seq_attn.transpose(1, 2)
        for i, wb in enumerate(model.wave_blocks):
            h_cnn = wb(h_cnn)
            print(f"After wave block {i}: mean={torch.mean(h_cnn).item():.6f}")
        
        # Step 5: Final representation
        h = h_cnn[:, :, -1]  # Take last timestep
        print(f"Final representation: shape={h.shape}, mean={torch.mean(h).item():.6f}")
        
        # Step 6: Output head
        logits_raw = model.buy_head(h).squeeze(-1)
        prob_final = torch.sigmoid(logits_raw)
        print(f"Final output: logit={float(logits_raw):.6f}, prob={float(prob_final):.6f}")

if __name__ == "__main__":
    debug_model_architecture()