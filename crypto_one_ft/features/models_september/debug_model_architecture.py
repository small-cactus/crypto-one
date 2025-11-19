#!/usr/bin/env python3
"""
DEBUG MODEL ARCHITECTURE - Check if model heads are working correctly
"""

import torch
import numpy as np
from transformer_model import create_model

def inspect_model_state(model):
    """Inspect the model's internal state and parameters"""
    print("=== MODEL ARCHITECTURE INSPECTION ===\n")
    
    # Check model parameters
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    
    print(f"Model Parameters:")
    print(f"  Total: {total_params:,}")
    print(f"  Trainable: {trainable_params:,}")
    
    # Check key components
    print(f"\nKey Components:")
    if hasattr(model, 'roi_entry_head'):
        print(f"  ROI Entry Head: {model.roi_entry_head}")
    if hasattr(model, 'roi_return_head'):
        print(f"  ROI Return Head: {model.roi_return_head}")
    if hasattr(model, 'roi_risk_head'):
        print(f"  ROI Risk Head: {model.roi_risk_head}")
    
    # Check final layer biases
    print(f"\nFinal Layer Biases:")
    for name, module in model.named_modules():
        if 'head' in name and hasattr(module, 'bias') and module.bias is not None:
            bias_val = module.bias.data.cpu().numpy()
            print(f"  {name}: {bias_val}")
    
    return model

def test_forward_pass_debug(model):
    """Test a forward pass and inspect intermediate outputs"""
    print(f"\n=== FORWARD PASS DEBUG ===\n")
    
    # Create small dummy input
    batch_size = 2
    minutes = 30
    seconds = 60
    features = 32
    
    # Random input
    x = torch.randn(batch_size, minutes, seconds, features, dtype=torch.float64)
    attention = torch.ones(batch_size, minutes, seconds, dtype=torch.float64)
    
    print(f"Input shape: {x.shape}")
    print(f"Attention shape: {attention.shape}")
    
    # Forward pass with debug
    model.eval()
    with torch.no_grad():
        try:
            output = model(x, attention_weights=attention)
            predictions = output['predictions']
            
            print(f"\nOutput keys: {list(output.keys())}")
            print(f"Prediction keys: {list(predictions.keys())}")
            
            # Check each prediction output
            for key, value in predictions.items():
                val_np = value.cpu().numpy()
                print(f"\n{key}:")
                print(f"  Shape: {val_np.shape}")
                print(f"  Range: [{val_np.min():.6f}, {val_np.max():.6f}]")
                print(f"  Mean: {val_np.mean():.6f}, Std: {val_np.std():.6f}")
                
                # Check if output is collapsed
                if val_np.std() < 1e-8:
                    print(f"  ⚠️  WARNING: Output appears collapsed (std < 1e-8)")
                
        except Exception as e:
            print(f"❌ Forward pass failed: {e}")
            import traceback
            traceback.print_exc()

def check_gradient_flow(model):
    """Check if gradients can flow through the model"""
    print(f"\n=== GRADIENT FLOW CHECK ===\n")
    
    # Create dummy input and target
    batch_size = 2
    x = torch.randn(batch_size, 30, 60, 32, dtype=torch.float64, requires_grad=True)
    attention = torch.ones(batch_size, 30, 60, dtype=torch.float64)
    
    # Dummy targets
    dummy_roi_target = torch.randn(batch_size, dtype=torch.float64)
    dummy_entry_target = torch.randint(0, 2, (batch_size,), dtype=torch.float64)
    
    model.train()
    
    try:
        # Forward pass
        output = model(x, attention_weights=attention)
        predictions = output['predictions']
        
        # Simple loss calculation
        roi_pred = predictions['roi_expected_return']
        entry_pred = predictions['roi_entry_confidence']
        
        loss_roi = torch.nn.functional.mse_loss(roi_pred, dummy_roi_target)
        loss_entry = torch.nn.functional.mse_loss(entry_pred, dummy_entry_target)
        total_loss = loss_roi + loss_entry
        
        print(f"Loss calculation successful:")
        print(f"  ROI loss: {loss_roi.item():.6f}")
        print(f"  Entry loss: {loss_entry.item():.6f}")
        print(f"  Total loss: {total_loss.item():.6f}")
        
        # Backward pass
        total_loss.backward()
        
        # Check gradients
        grad_norm = 0
        param_count = 0
        zero_grad_count = 0
        
        for name, param in model.named_parameters():
            if param.grad is not None:
                param_grad_norm = param.grad.data.norm(2)
                grad_norm += param_grad_norm.item() ** 2
                param_count += 1
                if param_grad_norm.item() < 1e-8:
                    zero_grad_count += 1
        
        grad_norm = grad_norm ** 0.5
        
        print(f"\nGradient Analysis:")
        print(f"  Total gradient norm: {grad_norm:.6f}")
        print(f"  Parameters with gradients: {param_count}")
        print(f"  Parameters with zero gradients: {zero_grad_count}")
        
        if grad_norm < 1e-6:
            print(f"  ⚠️  WARNING: Very small gradients - training may be ineffective")
        else:
            print(f"  ✓ Gradients are flowing")
            
    except Exception as e:
        print(f"❌ Gradient check failed: {e}")
        import traceback
        traceback.print_exc()

def main():
    print("=" * 60)
    print("MODEL ARCHITECTURE DEBUG")
    print("=" * 60)
    
    # Load model
    print("Loading model...")
    model = create_model(
        input_dim=32, hidden_dim=64, num_layers=4, num_heads=4, 
        num_groups=64, hazard_horizon=30, roi_horizon=10, 
        use_checkpointing=True, max_minutes=30, seconds_per_minute=60
    )
    model = model.double()
    
    # Load trained weights
    try:
        model.load_state_dict(torch.load('best_model.pt', map_location='cpu'))
        print("✓ Trained weights loaded")
    except Exception as e:
        print(f"❌ Failed to load weights: {e}")
        return
    
    # Inspect architecture
    inspect_model_state(model)
    
    # Test forward pass
    test_forward_pass_debug(model)
    
    # Check gradients
    check_gradient_flow(model)
    
    print(f"\n" + "=" * 60)
    print("DEBUG COMPLETE")
    print("=" * 60)

if __name__ == "__main__":
    main()