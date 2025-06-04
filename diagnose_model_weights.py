#!/usr/bin/env python3
"""
Diagnose Model Weights - Find Root Cause of 33% Probability Issue

This script analyzes model checkpoints to understand why they produce
identical logits leading to 33% probabilities for all classes.
"""

import torch
import numpy as np
import os

def analyze_model_checkpoint(model_path, name):
    """Analyze a specific model checkpoint."""
    print(f"\n{'='*60}")
    print(f"ANALYZING: {name}")
    print(f"Path: {model_path}")
    print(f"{'='*60}")
    
    if not os.path.exists(model_path):
        print(f"❌ Model not found: {model_path}")
        return
    
    try:
        checkpoint = torch.load(model_path, map_location='cpu', weights_only=False)
        
        print("📊 MODEL CHECKPOINT CONTENTS:")
        print(f"   Keys: {list(checkpoint.keys())}")
        
        if 'model_state_dict' in checkpoint:
            state_dict = checkpoint['model_state_dict']
            
            print(f"\n🔍 LAYER ANALYSIS:")
            layer_count = 0
            for name, param in state_dict.items():
                if 'weight' in name and layer_count < 5:  # Focus on first few layers
                    weight_stats = {
                        'shape': param.shape,
                        'mean': param.abs().mean().item(),
                        'std': param.std().item(),
                        'min': param.min().item(),
                        'max': param.max().item(),
                        'near_zero_pct': (param.abs() < 1e-6).float().mean().item() * 100
                    }
                    
                    print(f"   {name}:")
                    print(f"     Shape: {weight_stats['shape']}")
                    print(f"     Mean abs: {weight_stats['mean']:.8f}")
                    print(f"     Std: {weight_stats['std']:.8f}")
                    print(f"     Range: [{weight_stats['min']:.8f}, {weight_stats['max']:.8f}]")
                    print(f"     Near-zero %: {weight_stats['near_zero_pct']:.1f}%")
                    
                    # Flag problematic weights
                    if weight_stats['mean'] < 0.01:
                        print(f"     ❌ EXTREMELY SMALL WEIGHTS - will zero out inputs!")
                    elif weight_stats['mean'] > 10:
                        print(f"     ⚠️  Very large weights - may cause saturation")
                    else:
                        print(f"     ✅ Reasonable weight magnitude")
                    
                    if weight_stats['near_zero_pct'] > 50:
                        print(f"     ❌ {weight_stats['near_zero_pct']:.1f}% weights near zero!")
                    
                    layer_count += 1
                    print()
            
            # Check batch norm stats if present
            bn_layers = [name for name in state_dict.keys() if 'running_mean' in name or 'running_var' in name]
            if bn_layers:
                print("🔍 BATCH NORM ANALYSIS:")
                for name in bn_layers:
                    param = state_dict[name]
                    if 'running_mean' in name:
                        mean_stats = param.abs().mean().item()
                        print(f"   {name}: mean magnitude = {mean_stats:.2f}")
                        if mean_stats > 1000:
                            print(f"     ❌ HUGE batch norm mean - indicates scaling issues!")
                    elif 'running_var' in name:
                        var_stats = param.mean().item()
                        print(f"   {name}: mean variance = {var_stats:.2e}")
                        if var_stats > 1e6:
                            print(f"     ❌ HUGE batch norm variance - indicates scaling issues!")
        
        # Check training info
        if 'best_val_loss' in checkpoint:
            print(f"\n📈 TRAINING INFO:")
            print(f"   Best validation loss: {checkpoint['best_val_loss']:.6f}")
        
        if 'config' in checkpoint:
            config = checkpoint['config']
            print(f"   Architecture: {getattr(config, 'hidden_layers', 'Unknown')}")
            print(f"   Dropout: {getattr(config, 'dropout_rate', 'Unknown')}")
        
        if 'selected_features' in checkpoint:
            features = checkpoint['selected_features']
            print(f"   Features: {len(features)} selected")
            print(f"   Feature list: {features}")
    
    except Exception as e:
        print(f"❌ Error analyzing {name}: {e}")

def test_model_output(model_path, name):
    """Test model with sample input to see actual output behavior."""
    print(f"\n🧪 TESTING MODEL OUTPUT: {name}")
    print("-" * 40)
    
    if not os.path.exists(model_path):
        print(f"❌ Model not found")
        return
    
    try:
        checkpoint = torch.load(model_path, map_location='cpu', weights_only=False)
        
        # Try to recreate model architecture
        # This is a simplified version - real architecture may differ
        import torch.nn as nn
        
        # Assume 12 input features based on checkpoint
        input_dim = 12
        
        # Simple test model with same structure we see in weights
        model = nn.Sequential(
            nn.Linear(input_dim, 64),
            nn.BatchNorm1d(64),
            nn.ReLU(),
            nn.Dropout(0.5),
            nn.Linear(64, 32),
            nn.BatchNorm1d(32),
            nn.ReLU(),
            nn.Dropout(0.5),
            nn.Linear(32, 3)
        )
        
        # Load weights
        model.load_state_dict(checkpoint['model_state_dict'])
        model.eval()
        
        # Test with varied inputs
        test_cases = [
            torch.randn(1, input_dim) * 0.1,  # Small values
            torch.randn(1, input_dim) * 1.0,  # Normal values
            torch.randn(1, input_dim) * 10.0, # Large values
            torch.zeros(1, input_dim),        # Zero input
            torch.ones(1, input_dim),         # Ones input
        ]
        
        case_names = ['Small Random', 'Normal Random', 'Large Random', 'Zeros', 'Ones']
        
        print("Input -> Raw Logits -> Probabilities:")
        
        for i, (test_input, case_name) in enumerate(zip(test_cases, case_names)):
            with torch.no_grad():
                # Get raw logits
                logits = model(test_input)
                probs = torch.softmax(logits, dim=1)
                
                print(f"  {case_name}:")
                print(f"    Input range: [{test_input.min():.3f}, {test_input.max():.3f}]")
                print(f"    Logits: [{logits[0][0]:.6f}, {logits[0][1]:.6f}, {logits[0][2]:.6f}]")
                print(f"    Probs:  [{probs[0][0]:.4f}, {probs[0][1]:.4f}, {probs[0][2]:.4f}]")
                
                # Check for 33% probabilities
                prob_values = probs[0].numpy()
                if all(abs(p - 0.3333) < 0.01 for p in prob_values):
                    print(f"    ❌ 33% PROBABILITIES DETECTED!")
                else:
                    print(f"    ✅ Varied probabilities")
                print()
    
    except Exception as e:
        print(f"❌ Error testing model: {e}")

def main():
    """Main diagnosis function."""
    print("🔍 MODEL WEIGHT DIAGNOSIS")
    print("Investigating why models produce 33% probabilities")
    print("=" * 80)
    
    # Models to check
    models_to_check = [
        ('crypto_pipeline/model/checkpoint/improved_model.pth', 'Primary Improved Model'),
        ('models/improved_best_model.pth', 'Alternative Improved Model'),
        ('models/best_model.pth', 'Baseline Model'),
    ]
    
    for model_path, model_name in models_to_check:
        analyze_model_checkpoint(model_path, model_name)
        test_model_output(model_path, model_name)
    
    print("\n" + "="*80)
    print("DIAGNOSIS SUMMARY")
    print("="*80)
    print("🔍 Key things to look for:")
    print("   1. First layer weights too small (< 0.01) = inputs get zeroed out")
    print("   2. Batch norm stats too large (mean > 1000, var > 1e6) = scaling issues")
    print("   3. All test inputs producing identical logits = model broken")
    print("   4. Model producing 33% probabilities = needs retraining")

if __name__ == "__main__":
    main() 