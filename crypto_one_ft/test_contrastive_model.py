#!/usr/bin/env python3
"""Quick test of contrastive model."""

import numpy as np
import torch
from models.ft_transformer_buy_contrastive import ContrastiveFTBuyModel, ContrastiveLoss
import json
import os

def test_contrastive_model():
    """Test contrastive model creation and forward pass."""
    print("Testing contrastive model...")
    
    # Load test data
    data_dir = "E:/crypto-one/crypto_one_ft/features/progressive_strict_500_test"
    X = np.load(os.path.join(data_dir, "X.npy"))
    y = np.load(os.path.join(data_dir, "y.npy"))
    
    with open(os.path.join(data_dir, "meta.json"), "r") as f:
        meta = json.load(f)
    
    print(f"Data: X={X.shape}, y={y.shape}")
    print(f"Label dist: {meta['label_distribution']}")
    
    # Create model
    model = ContrastiveFTBuyModel(
        num_features=6,
        d_token=64,
        seq_len=256,
        n_layers=2,
        embedding_dim=64
    )
    
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = model.to(device)
    print(f"Model created, device: {device}")
    
    # Test forward pass with small batch
    batch_size = 4
    test_X = torch.FloatTensor(X[:batch_size]).to(device)
    test_y = torch.LongTensor(y[:batch_size]).to(device)
    
    print("Testing forward pass...")
    model.eval()
    with torch.no_grad():
        logits = model(test_X)
        logits_with_emb, embeddings = model(test_X, return_embedding=True)
        probs = model.predict_proba(test_X)
    
    print(f"Logits shape: {logits.shape}")
    print(f"Embeddings shape: {embeddings.shape}")
    print(f"Probabilities: {probs}")
    print(f"True labels: {test_y}")
    
    # Test contrastive loss
    contrastive_loss = ContrastiveLoss()
    loss = contrastive_loss(embeddings, test_y)
    print(f"Contrastive loss: {loss.item():.4f}")
    
    # Test classification loss
    criterion = torch.nn.CrossEntropyLoss()
    class_loss = criterion(logits, test_y)
    print(f"Classification loss: {class_loss.item():.4f}")
    
    print("Model test passed!")
    return True

if __name__ == "__main__":
    test_contrastive_model()