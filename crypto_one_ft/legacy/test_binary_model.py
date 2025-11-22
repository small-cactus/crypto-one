#!/usr/bin/env python3
"""Quick test of binary classification model."""

import numpy as np
import torch
from models.ft_transformer_buy_binary import FTBuyBinaryModel
import json
import os

def test_model():
    """Test model creation and forward pass."""
    print("Testing binary classification model...")
    
    # Load test data
    data_dir = "E:/crypto-one/crypto_one_ft/features/progressive_binary_500_test"
    X = np.load(os.path.join(data_dir, "X.npy"))
    y = np.load(os.path.join(data_dir, "y.npy"))
    
    with open(os.path.join(data_dir, "meta.json"), "r") as f:
        meta = json.load(f)
    
    print(f"Data: X={X.shape}, y={y.shape}")
    print(f"Label dist: {meta['label_distribution']}")
    
    # Create model
    model = FTBuyBinaryModel(
        num_features=6,
        d_token=64,
        seq_len=256,
        n_layers=2
    )
    
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = model.to(device)
    print(f"Model created, device: {device}")
    
    # Test forward pass with small batch
    test_X = torch.FloatTensor(X[:4]).to(device)
    test_y = torch.LongTensor(y[:4]).to(device)
    
    print("Testing forward pass...")
    model.eval()
    with torch.no_grad():
        logits = model(test_X)
        probs = model.predict_proba(test_X)
        preds = model.predict(test_X, threshold=0.5)
    
    print(f"Logits shape: {logits.shape}")
    print(f"Logits: {logits}")
    print(f"Probabilities: {probs}")
    print(f"Predictions: {preds}")
    print(f"True labels: {test_y}")
    
    # Test loss
    criterion = torch.nn.CrossEntropyLoss()
    loss = criterion(logits, test_y)
    print(f"Loss: {loss.item():.4f}")
    
    print("✅ Model test passed!")

if __name__ == "__main__":
    test_model()