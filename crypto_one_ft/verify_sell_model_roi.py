#!/usr/bin/env python3
"""
Verify if the sell model's ROI head is properly trained
"""
import torch
import numpy as np
import sys
import os

# Add project root to path
sys.path.append(os.path.dirname(os.path.abspath(__file__)))
from models.ft_transformer_sell import FTSellModel

def check_roi_head():
    """Check if ROI predictions vary or are constant (untrained)"""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")
    
    # Check if model exists
    model_path = "models/ft_sell.pt"
    if not os.path.exists(model_path):
        print(f"❌ Model not found at {model_path}")
        return
    
    # Load model
    print(f"Loading model from {model_path}...")
    checkpoint = torch.load(model_path, map_location=device, weights_only=False)
    
    # Initialize model (assuming 29 features as per SELL_NUM_COLS)
    num_features = 29  # NUM_COLS(17) + EXTRA_NUM_COLS(6) + BUY_COLS(6)
    model = FTSellModel(num_numeric=num_features)
    
    if isinstance(checkpoint, dict):
        model.load_state_dict(checkpoint['state_dict'])
        print(f"✅ Model loaded successfully")
        print(f"   Temperature: {checkpoint.get('temperature', 'N/A')}")
        print(f"   Thresholds: {checkpoint.get('bin_thresholds', 'N/A')}")
    else:
        model.load_state_dict(checkpoint)
        print(f"✅ Model loaded (old format)")
    
    model.to(device)
    model.eval()
    
    # Test with random inputs
    print("\n🧪 Testing ROI predictions with 10 random samples...")
    roi_predictions = []
    sell_predictions = []
    
    with torch.no_grad():
        for i in range(10):
            # Random numeric features
            x_num = torch.randn(1, num_features).to(device)
            
            # Get predictions (no categorical features anymore)
            p_sell, p_roi, p_auc = model(x_num)
            
            roi_value = p_roi.item() * 100  # Convert to percentage
            sell_prob = p_sell.item()
            roi_predictions.append(roi_value)
            sell_predictions.append(sell_prob)
            
            print(f"   Sample {i+1}: ROI = {roi_value:6.3f}%, Sell prob = {sell_prob:.3f}")
    
    # Analyze results
    roi_array = np.array(roi_predictions)
    roi_std = np.std(roi_array)
    roi_mean = np.mean(roi_array)
    roi_min = np.min(roi_array)
    roi_max = np.max(roi_array)
    
    sell_array = np.array(sell_predictions)
    sell_std = np.std(sell_array)
    
    print(f"\n📊 ROI Prediction Statistics:")
    print(f"   Mean: {roi_mean:.3f}%")
    print(f"   Std:  {roi_std:.6f}%")
    print(f"   Min:  {roi_min:.3f}%")
    print(f"   Max:  {roi_max:.3f}%")
    print(f"   Range: {roi_max - roi_min:.6f}%")
    
    print(f"\n📊 Sell Probability Statistics:")
    print(f"   Mean: {np.mean(sell_array):.3f}")
    print(f"   Std:  {sell_std:.6f}")
    
    # Diagnose
    print("\n🔍 Diagnosis:")
    if roi_std < 0.001 and abs(roi_mean + 0.2) < 0.1:
        print("❌ ROI head is UNTRAINED - outputting constant ~-0.2%")
        print("   The model was trained with BINARY_ONLY=True")
        print("   Recommendation: Retrain with BINARY_ONLY=False")
    elif roi_std < 0.01:
        print("⚠️  ROI head shows very low variance - possibly undertrained")
        print("   Recommendation: Check training logs and consider retraining")
    else:
        print("✅ ROI head appears properly trained with reasonable variance")
        print(f"   Standard deviation of {roi_std:.3f}% indicates learned behavior")
    
    # Check if model is token-agnostic
    print("\n🔍 Testing token-agnostic behavior...")
    # Same features, should give same result
    fixed_features = torch.ones(1, num_features).to(device) * 0.5
    
    results = []
    for _ in range(5):
        with torch.no_grad():
            p_sell, p_roi, _ = model(fixed_features)
            results.append((p_sell.item(), p_roi.item() * 100))
    
    # Check if all results are identical (as they should be without token features)
    all_same = all(abs(r[0] - results[0][0]) < 1e-6 and abs(r[1] - results[0][1]) < 1e-6 for r in results)
    
    if all_same:
        print("✅ Model is token-agnostic - same features always produce same result")
    else:
        print("❌ Model shows variance with identical inputs - unexpected behavior")

if __name__ == "__main__":
    check_roi_head() 