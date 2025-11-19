#!/usr/bin/env python3
"""
Test script to verify that dtype mismatch errors are fixed.
"""

import torch
import torch.nn as nn
import numpy as np
import pandas as pd

def test_loss_functions():
    """Test that loss functions handle mixed dtypes correctly."""
    print("=== Testing Loss Functions with Mixed Dtypes ===")
    
    # Import the loss class
    import sys
    sys.path.append('.')
    from train_model import ROIOptimizedLoss
    
    # Create loss function
    loss_fn = ROIOptimizedLoss()
    
    # Test with float64 predictions (from double precision model)
    batch_size = 4
    device = torch.device('cpu')
    
    # Simulate model predictions in float64
    predictions = {
        'roi_expected_return': torch.randn(batch_size, 1, dtype=torch.float64, device=device),
        'roi_entry_confidence': torch.sigmoid(torch.randn(batch_size, 1, dtype=torch.float64, device=device)),
        'roi_risk_probability': torch.sigmoid(torch.randn(batch_size, 1, dtype=torch.float64, device=device)),
        'roi_prediction_confidence': torch.sigmoid(torch.randn(batch_size, 1, dtype=torch.float64, device=device))
    }
    
    # Simulate targets that might come from dataset (could be float32 or float64)
    # Note: targets are typically squeezed in the training loop
    targets = {
        'actual_roi_10m': torch.randn(batch_size, dtype=torch.float32, device=device) * 10,  # Intentionally float32, no extra dim
        'should_enter': torch.randint(0, 2, (batch_size,), dtype=torch.float32, device=device),  # Intentionally float32, no extra dim
        'entry_quality': torch.rand(batch_size, dtype=torch.float32, device=device)  # Intentionally float32, no extra dim
    }
    
    # Empty batch for testing
    batch = {}
    
    try:
        # This should now work without dtype errors
        total_loss, loss_parts = loss_fn(predictions, targets, batch)
        print(f"✓ Loss calculation successful")
        print(f"  Total loss: {total_loss.item():.4f}")
        print(f"  Loss parts: {loss_parts}")
        print(f"  Loss dtype: {total_loss.dtype}")
        return True
    except RuntimeError as e:
        if "dtype" in str(e):
            print(f"✗ Dtype error still present: {e}")
            return False
        else:
            raise

def test_model_training_step():
    """Test a single training step with the model."""
    print("\n=== Testing Model Training Step ===")
    
    try:
        from transformer_model import BuySignalTransformer
        from train_model import ROIOptimizedLoss
        
        # Create model with double precision
        model = BuySignalTransformer(
            input_dim=15,  # Your current feature count
            hidden_dim=64,
            num_layers=4,
            num_heads=4,
            use_double_precision=True
        )
        
        # Create loss function
        loss_fn = ROIOptimizedLoss()
        
        # Create sample batch
        batch_size = 2
        seq_len = 30
        features = 15
        
        # Input data
        sequences = torch.randn(batch_size, seq_len, features, dtype=torch.float64)
        attention = torch.rand(batch_size, seq_len, dtype=torch.float64)
        
        # Forward pass
        outputs = model(sequences, attention_weights=attention)
        
        # Create targets (simulating dataset output which might be float32)
        # Targets are squeezed in training loop to match prediction shapes
        targets = {
            'actual_roi_10m': torch.randn(batch_size, dtype=torch.float32) * 10,
            'should_enter': torch.randint(0, 2, (batch_size,), dtype=torch.float32),
            'entry_quality': torch.rand(batch_size, dtype=torch.float32)
        }
        
        # Calculate loss
        total_loss, loss_parts = loss_fn(outputs['predictions'], targets, {})
        
        # Backward pass
        total_loss.backward()
        
        print(f"✓ Training step successful")
        print(f"  Model output dtype: {outputs['predictions']['roi_expected_return'].dtype}")
        print(f"  Loss dtype: {total_loss.dtype}")
        print(f"  Gradient computed successfully")
        return True
        
    except RuntimeError as e:
        if "dtype" in str(e):
            print(f"✗ Dtype error in training: {e}")
            return False
        else:
            raise
    except Exception as e:
        print(f"✗ Other error: {e}")
        return False

def main():
    """Run all dtype tests."""
    print("DTYPE FIX VERIFICATION")
    print("=" * 50)
    print("Testing that dtype mismatches are properly handled")
    print()
    
    tests_passed = 0
    total_tests = 2
    
    if test_loss_functions():
        tests_passed += 1
    
    if test_model_training_step():
        tests_passed += 1
    
    print()
    print("=" * 50)
    print(f"Results: {tests_passed}/{total_tests} tests passed")
    
    if tests_passed == total_tests:
        print("✅ All dtype issues are fixed!")
        print("The model should now train without dtype errors.")
    else:
        print("❌ Some dtype issues remain.")
        print("Please check the error messages above.")
    
    return tests_passed == total_tests

if __name__ == "__main__":
    success = main()
    import sys
    sys.exit(0 if success else 1)