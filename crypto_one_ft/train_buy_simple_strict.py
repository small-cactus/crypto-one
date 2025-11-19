#!/usr/bin/env python3
"""Simple training script for strict labeled data."""

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset, WeightedRandomSampler
import json
import os
from models.ft_transformer_buy_contrastive import ContrastiveFTBuyModel

def load_and_train_simple():
    """Simple training with strict data."""
    data_dir = "E:/crypto-one/crypto_one_ft/features/progressive_strict_500_test"
    
    # Load data
    X = np.load(os.path.join(data_dir, "X.npy"))
    y = np.load(os.path.join(data_dir, "y.npy"))
    
    print(f"Data: X={X.shape}, y={y.shape}")
    print(f"BUY: {np.sum(y)}, WAIT: {np.sum(y==0)}")
    print(f"Distribution: BUY={np.mean(y)*100:.2f}%, WAIT={np.mean(y==0)*100:.2f}%")
    
    # Simple train/val split
    n_train = int(0.8 * len(X))
    X_train, X_val = X[:n_train], X[n_train:]
    y_train, y_val = y[:n_train], y[n_train:]
    
    # Convert to tensors
    X_train_tensor = torch.FloatTensor(X_train)
    y_train_tensor = torch.LongTensor(y_train)
    X_val_tensor = torch.FloatTensor(X_val)
    y_val_tensor = torch.LongTensor(y_val)
    
    # Create weighted sampler for imbalanced data
    class_counts = np.bincount(y_train)
    class_weights = 1.0 / class_counts
    sample_weights = class_weights[y_train]
    sampler = WeightedRandomSampler(weights=sample_weights, num_samples=len(sample_weights))
    
    # Data loaders
    train_dataset = TensorDataset(X_train_tensor, y_train_tensor)
    val_dataset = TensorDataset(X_val_tensor, y_val_tensor)
    
    train_loader = DataLoader(train_dataset, batch_size=64, sampler=sampler)
    val_loader = DataLoader(val_dataset, batch_size=128, shuffle=False)
    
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
    print(f"Using device: {device}")
    
    # Loss and optimizer - use class weights
    pos_weight = torch.tensor([class_counts[0] / class_counts[1]], device=device)
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=0.001)
    
    # Train for a few epochs
    model.train()
    for epoch in range(5):
        train_loss = 0
        train_correct = 0
        train_total = 0
        
        for i, (batch_X, batch_y) in enumerate(train_loader):
            if i > 50:  # Limit training for quick test
                break
                
            batch_X = batch_X.to(device)
            batch_y = batch_y.to(device)
            
            optimizer.zero_grad()
            logits = model(batch_X)
            loss = criterion(logits, batch_y)
            loss.backward()
            optimizer.step()
            
            train_loss += loss.item()
            _, predicted = torch.max(logits.data, 1)
            train_total += batch_y.size(0)
            train_correct += (predicted == batch_y).sum().item()
        
        # Quick validation
        model.eval()
        val_probs = []
        val_labels = []
        
        with torch.no_grad():
            for batch_X, batch_y in val_loader:
                batch_X = batch_X.to(device)
                logits = model(batch_X)
                probs = torch.softmax(logits, dim=1)
                val_probs.extend(probs[:, 1].cpu().numpy())
                val_labels.extend(batch_y.cpu().numpy())
        
        model.train()
        
        avg_loss = train_loss / min(51, len(train_loader))
        train_acc = train_correct / train_total
        
        print(f"Epoch {epoch+1}: Loss={avg_loss:.4f}, Acc={train_acc:.4f}")
        
        # Test different thresholds
        for threshold in [0.1, 0.5, 0.9]:
            thresh_preds = (np.array(val_probs) > threshold).astype(int)
            fire_rate = np.mean(thresh_preds)
            if fire_rate > 0:
                from sklearn.metrics import precision_score
                precision = precision_score(val_labels, thresh_preds, zero_division=0)
                print(f"  Threshold {threshold}: Fire rate={fire_rate:.3f}, Precision={precision:.3f}")
            else:
                print(f"  Threshold {threshold}: No fires")
    
    # Save model
    output_dir = "E:/crypto-one/crypto_one_ft/features/buy_simple_strict_test"
    os.makedirs(output_dir, exist_ok=True)
    torch.save(model.state_dict(), os.path.join(output_dir, "model.pt"))
    
    print(f"Simple strict model saved to {output_dir}")
    return model

if __name__ == "__main__":
    load_and_train_simple()