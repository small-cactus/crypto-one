#!/usr/bin/env python3
import torch
import sys
import os
import numpy as np
sys.path.append('.')
from models.ft_transformer_sell import FTSellModel

# Test with all zero features
model = FTSellModel(num_numeric=29)
checkpoint = torch.load('models/ft_sell.pt', map_location='cpu', weights_only=False)
model.load_state_dict(checkpoint['state_dict'])
model.eval()

print("Testing with different feature combinations:")
print("-" * 50)

# All zeros
x_num = torch.zeros(1, 29)
x_cat = torch.zeros(1, 1, dtype=torch.long)

with torch.no_grad():
    _, roi, _ = model(x_num, x_cat)
    print(f'ROI with all zeros: {roi.item() * 100:.3f}%')

# Now test with scaled zeros (what happens after scaling)
import joblib

if os.path.exists('features/sell_scaler.pkl'):
    scaler = joblib.load('features/sell_scaler.pkl')
    zeros = np.zeros((1, 29))
    scaled = scaler.transform(zeros)
    x_num = torch.tensor(scaled, dtype=torch.float32)
    
    with torch.no_grad():
        _, roi, _ = model(x_num, x_cat)
        print(f'ROI with scaled zeros: {roi.item() * 100:.3f}%')
        
    # Print some scaled values to debug
    print(f"\nFirst few scaled values: {scaled[0][:5]}")
    print(f"Mean of scaled features: {scaled[0].mean():.6f}")
    print(f"Std of scaled features: {scaled[0].std():.6f}") 