#!/usr/bin/env python3
"""Simple buy model training script for enhanced dataset."""

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset
import json
import os
import argparse
from models.ft_transformer_buy import FTBuyModel

def load_training_data(data_dir):
    """Load training data from standard format."""
    X = np.load(os.path.join(data_dir, "X.npy"))
    y = np.load(os.path.join(data_dir, "y.npy"))
    
    with open(os.path.join(data_dir, "meta.json"), "r") as f:
        meta = json.load(f)
    
    print(f"Loaded data: X={X.shape}, y={y.shape}")
    print(f"Features: {meta['feature_names']}")
    print(f"Label stats: mean={y.mean():.3f}, std={y.std():.3f}")
    
    return X, y, meta

def train_model(data_dir, model_dir, epochs=10, batch_size=32, lr=0.001):
    """Train the buy model."""
    print("Loading training data...")
    X, y, meta = load_training_data(data_dir)
    
    # Convert to tensors
    X_tensor = torch.FloatTensor(X)
    y_tensor = torch.FloatTensor(y)
    
    # Create dataset and dataloader
    dataset = TensorDataset(X_tensor, y_tensor)
    train_loader = DataLoader(dataset, batch_size=batch_size, shuffle=True)
    
    # Create model
    num_features = X.shape[2]
    seq_len = X.shape[1]
    
    print(f"Creating model: num_features={num_features}, seq_len={seq_len}")
    model = FTBuyModel(
        num_dynamic=num_features,
        num_context=num_features,
        d_token=192,
        seq_len=seq_len,
        n_layers=3
    )
    
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = model.to(device)
    print(f"Using device: {device}")
    
    # Loss and optimizer
    criterion = nn.MSELoss()
    optimizer = optim.Adam(model.parameters(), lr=lr)
    
    # Training loop
    model.train()
    for epoch in range(epochs):
        total_loss = 0
        num_batches = 0
        
        for batch_X, batch_y in train_loader:
            batch_X = batch_X.to(device)
            batch_y = batch_y.to(device)
            
            optimizer.zero_grad()
            outputs = model(batch_X)
            # Model returns (logits, thr, roi, auc, tau, timing, hazard)
            logits = outputs[0]  # Use logits for training
            loss = criterion(logits.squeeze(), batch_y)
            loss.backward()
            optimizer.step()
            
            total_loss += loss.item()
            num_batches += 1
        
        avg_loss = total_loss / num_batches
        print(f"Epoch {epoch+1}/{epochs}, Average Loss: {avg_loss:.6f}")
        
        # Simple validation on a few samples
        if epoch % 2 == 0:
            model.eval()
            with torch.no_grad():
                sample_X = X_tensor[:5].to(device)
                sample_y = y_tensor[:5].to(device)
                sample_outputs = model(sample_X)
                sample_pred = sample_outputs[0].squeeze()  # Use logits
                
                print(f"Sample predictions vs labels:")
                for i in range(5):
                    print(f"  Pred: {sample_pred[i].item():.3f}, Label: {sample_y[i].item():.3f}")
            model.train()
    
    # Save model
    os.makedirs(model_dir, exist_ok=True)
    torch.save(model.state_dict(), os.path.join(model_dir, "ft_buy.pt"))
    
    # Save metadata
    model_meta = {
        "num_features": num_features,
        "seq_len": seq_len,
        "d_token": 192,
        "n_layers": 3,
        "feature_names": meta["feature_names"],
        "training_epochs": epochs,
        "training_samples": len(X)
    }
    
    with open(os.path.join(model_dir, "meta.json"), "w") as f:
        json.dump(model_meta, f, indent=2)
    
    print(f"Model saved to {model_dir}")
    return model

def main():
    parser = argparse.ArgumentParser(description="Train buy model on enhanced dataset")
    parser.add_argument("--data-dir", required=True, help="Directory containing X.npy, y.npy, meta.json")
    parser.add_argument("--model-dir", required=True, help="Directory to save trained model")
    parser.add_argument("--epochs", type=int, default=10, help="Number of training epochs")
    parser.add_argument("--batch-size", type=int, default=32, help="Batch size")
    parser.add_argument("--lr", type=float, default=0.001, help="Learning rate")
    
    args = parser.parse_args()
    
    train_model(args.data_dir, args.model_dir, args.epochs, args.batch_size, args.lr)

if __name__ == "__main__":
    main()