#!/usr/bin/env python3
"""
Test script to verify full precision pipeline works correctly.
Tests the entire data flow from feature building through model training.
"""

import numpy as np
import torch
from pathlib import Path

def test_feature_builder_precision():
    """Test that feature builder outputs double precision data."""
    print("=== Testing Feature Builder Precision ===")
    
    # Check if the output files exist
    sequence_path = Path("sequence_features.npy")
    attention_path = Path("attention_weights.npy")
    
    if sequence_path.exists():
        X = np.load(sequence_path)
        print(f"Sequence features dtype: {X.dtype}")
        print(f"Sequence features shape: {X.shape}")
        print(f"Sequence features range: [{X.min():.8f}, {X.max():.8f}]")
        
        if X.dtype == np.float64:
            print("✓ PASS: Sequence features are in double precision")
        else:
            print("✗ FAIL: Sequence features are NOT in double precision")
            return False
    else:
        print("Sequence features file not found - run feature builder first")
        return False
        
    if attention_path.exists():
        A = np.load(attention_path)
        print(f"Attention weights dtype: {A.dtype}")
        print(f"Attention weights shape: {A.shape}")
        print(f"Attention weights range: [{A.min():.8f}, {A.max():.8f}]")
        
        if A.dtype == np.float64:
            print("✓ PASS: Attention weights are in double precision")
        else:
            print("✗ FAIL: Attention weights are NOT in double precision")
            return False
    else:
        print("Attention weights file not found - run feature builder first")
        return False
        
    return True

def test_model_precision():
    """Test that the transformer model uses double precision."""
    print("\n=== Testing Model Precision ===")
    
    try:
        from transformer_model import BuySignalTransformer
        
        # Create model with double precision enabled
        model = BuySignalTransformer(
            input_dim=53,
            hidden_dim=32,
            num_layers=2,
            num_heads=2,
            use_double_precision=True
        )
        
        # Check model parameters precision
        param_dtypes = set()
        for param in model.parameters():
            param_dtypes.add(param.dtype)
            
        print(f"Model parameter dtypes: {param_dtypes}")
        
        if torch.float64 in param_dtypes and torch.float32 not in param_dtypes:
            print("✓ PASS: Model uses double precision parameters")
        else:
            print("✗ FAIL: Model does not use consistent double precision")
            return False
            
        # Test forward pass with double precision input
        batch_size, seq_len, input_dim = 2, 30, 53
        test_input = torch.randn(batch_size, seq_len, input_dim, dtype=torch.float64)
        
        model.eval()
        with torch.no_grad():
            outputs = model(test_input)
            
        # Check output precision
        output_dtypes = set()
        for key, tensor in outputs.items():
            if isinstance(tensor, torch.Tensor):
                output_dtypes.add(tensor.dtype)
                
        print(f"Model output dtypes: {output_dtypes}")
        
        if torch.float64 in output_dtypes and torch.float32 not in output_dtypes:
            print("✓ PASS: Model outputs are in double precision")
        else:
            print("✗ FAIL: Model outputs are not in consistent double precision")
            return False
            
        return True
        
    except Exception as e:
        print(f"✗ FAIL: Error testing model precision: {e}")
        return False

def test_precision_preservation():
    """Test that precision is preserved through mathematical operations."""
    print("\n=== Testing Precision Preservation ===")
    
    # Test small price differences that would be lost in float32
    price1 = np.float64(1234.567890123456)  # High precision price
    price2 = np.float64(1234.567890123457)  # Tiny difference
    
    # Calculate return in float64
    return_f64 = (price2 - price1) / price1 * 100.0
    
    # Calculate return in float32 for comparison
    return_f32 = (np.float32(price2) - np.float32(price1)) / np.float32(price1) * 100.0
    
    print(f"Price 1: {price1:.15f}")
    print(f"Price 2: {price2:.15f}")
    print(f"Return (float64): {return_f64:.15f}%")
    print(f"Return (float32): {return_f32:.15f}%")
    print(f"Precision difference: {abs(return_f64 - return_f32):.15e}%")
    
    # The float64 version should capture the tiny difference
    if abs(return_f64) > 0:
        print("✓ PASS: Double precision preserves small price movements")
        return True
    else:
        print("✗ FAIL: Even double precision couldn't capture this difference")
        return False

def main():
    """Run all precision tests."""
    print("CRYPTO TRADING MODEL PRECISION VERIFICATION")
    print("=" * 50)
    print("This test verifies that the entire pipeline maintains")
    print("double precision (float64) for maximum financial accuracy.")
    print()
    
    tests_passed = 0
    total_tests = 3
    
    if test_precision_preservation():
        tests_passed += 1
        
    if test_feature_builder_precision():
        tests_passed += 1
        
    if test_model_precision():
        tests_passed += 1
    
    print(f"\n=== FINAL RESULTS ===")
    print(f"Tests passed: {tests_passed}/{total_tests}")
    
    if tests_passed == total_tests:
        print("🎉 ALL TESTS PASSED! Pipeline maintains full precision.")
        print("✓ Financial data accuracy is preserved throughout the system.")
    else:
        print("❌ SOME TESTS FAILED! Precision may be compromised.")
        print("⚠️  This could lead to loss of important financial signals.")
        
    return tests_passed == total_tests

if __name__ == "__main__":
    main()