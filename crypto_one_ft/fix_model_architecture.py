#!/usr/bin/env python3
"""Fix the model architecture to use entire sequence instead of just last timestep."""

import os
import sys
import torch
import torch.nn as nn

# Add project root to path  
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

def investigate_and_fix_architecture():
    print("=== INVESTIGATING MODEL ARCHITECTURE ISSUE ===")
    
    # Read the current ft_transformer_buy.py to see the aggregation issue
    model_file = "E:/crypto-one/crypto_one_ft/models/ft_transformer_buy.py"
    
    print("1. CHECKING CURRENT MODEL ARCHITECTURE")
    
    with open(model_file, 'r') as f:
        content = f.read()
    
    # Find the problematic line
    lines = content.split('\n')
    
    problem_lines = []
    for i, line in enumerate(lines):
        if 'h_cnn[:, :, -1]' in line or 'h[:, :, -1]' in line:
            problem_lines.append((i+1, line.strip()))
    
    if problem_lines:
        print("FOUND PROBLEMATIC LINES:")
        for line_num, line in problem_lines:
            print(f"  Line {line_num}: {line}")
            print("  ^^^ This takes ONLY the last timestep!")
    
    # Show the specific issue
    print("\n2. THE CORE PROBLEM")
    print("Current model architecture:")
    print("  1. Processes full sequence through encoder + attention + CNN")
    print("  2. Then: h = h_cnn[:, :, -1]  # THROWS AWAY entire sequence history!")
    print("  3. Decision based only on final timestep representation")
    print("")
    print("This explains why:")
    print("  - All sequences produce similar outputs")
    print("  - Model can't learn timing patterns") 
    print("  - No sequence context is used for decisions")
    
    print("\n3. SOLUTION OPTIONS")
    print("Instead of h_cnn[:, :, -1], we could use:")
    print("  A) Global Average Pooling: torch.mean(h_cnn, dim=2)")
    print("  B) Global Max Pooling: torch.max(h_cnn, dim=2)[0]")
    print("  C) Attention-weighted pooling")
    print("  D) Multiple timestep sampling")
    print("  E) Sequential output (all timesteps)")
    
    print("\n4. RECOMMENDED FIX")
    print("For trading timing, we want the model to consider:")
    print("  - Price trends over time")
    print("  - Market momentum patterns") 
    print("  - Relative position in sequence")
    print("")
    print("Best approach: Use attention-weighted pooling or mean pooling")
    print("This preserves information from entire sequence")
    
    # Create the fix
    print("\n5. CREATING ARCHITECTURE FIX")
    
    fix_code = '''
    # ORIGINAL (BROKEN):
    # h = h_cnn[:, :, -1]  # Only uses last timestep
    
    # FIXED VERSION:
    # Use global average pooling to consider entire sequence
    h = torch.mean(h_cnn, dim=2)  # [batch, d_token]
    
    # Alternative: Use weighted combination of all timesteps
    # seq_weights = torch.softmax(torch.sum(h_cnn, dim=1, keepdim=True), dim=2)
    # h = torch.sum(h_cnn * seq_weights, dim=2)
    '''
    
    print("Suggested fix:")
    print(fix_code)
    
    # Show what this means for training
    print("\n6. IMPACT ON MODEL LEARNING")
    print("With the fix:")
    print("  ✅ Model will see entire price/market history")
    print("  ✅ Can learn optimal timing patterns")
    print("  ✅ Different sequences will produce different outputs")
    print("  ✅ Sequence context preserved for decisions")
    
    print("\n7. TESTING THE HYPOTHESIS")
    
    # Load the current broken model
    from models.ft_transformer_buy import FTBuyModel
    
    broken_model = FTBuyModel(num_dynamic=8, num_context=0, d_token=32, seq_len=64, n_layers=3)
    
    print("Testing current (broken) model:")
    
    # Create two very different sequences
    seq1 = torch.randn(1, 10, 8) * 0.1  # Small variations
    seq2 = torch.randn(1, 10, 8) * 10   # Large variations
    
    # Make the last timestep identical
    seq2[:, -1, :] = seq1[:, -1, :]
    
    broken_model.eval()
    with torch.no_grad():
        out1 = broken_model(seq1)[0]  # logits
        out2 = broken_model(seq2)[0]  # logits
    
    print(f"  Sequence 1 (small vars): logit={float(out1):.6f}")
    print(f"  Sequence 2 (large vars): logit={float(out2):.6f}")
    print(f"  Difference: {abs(float(out1) - float(out2)):.8f}")
    
    if abs(float(out1) - float(out2)) < 1e-4:
        print("  ✅ CONFIRMED: Model ignores sequence history!")
    else:
        print("  ❓ Unexpected: Model shows some sensitivity")

if __name__ == "__main__":
    investigate_and_fix_architecture()