#!/usr/bin/env python3
"""Train binary classification buy model on progressive dataset."""

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset
import json
import os
import argparse
from sklearn.metrics import classification_report, confusion_matrix, precision_recall_curve, auc
from models.ft_transformer_buy_binary import FTBuyBinaryModel

def load_progressive_data(data_dir):
    """Load progressive training data."""
    X = np.load(os.path.join(data_dir, "X.npy"))
    y = np.load(os.path.join(data_dir, "y.npy"))
    
    with open(os.path.join(data_dir, "meta.json"), "r") as f:
        meta = json.load(f)
    
    print(f"Loaded data: X={X.shape}, y={y.shape}")
    print(f"Features: {meta['feature_names']}")
    print(f"Classes: {meta['class_names']}")
    print(f"Label distribution: {meta['label_distribution']}")
    
    return X, y, meta

def create_balanced_weights(y):
    """Create class weights for imbalanced dataset."""
    unique, counts = np.unique(y, return_counts=True)
    total = len(y)
    weights = torch.zeros(len(unique))
    
    for i, (cls, count) in enumerate(zip(unique, counts)):
        weights[cls] = total / (len(unique) * count)
    
    print(f"Class weights: WAIT={weights[0]:.3f}, BUY={weights[1]:.3f}")
    return weights

def train_binary_model(data_dir, model_dir, epochs=20, batch_size=256, lr=0.001, 
                      use_class_weights=True):
    """Train the binary buy model."""
    print("Loading progressive training data...")
    X, y, meta = load_progressive_data(data_dir)
    
    # Split into train/val
    n_train = int(0.8 * len(X))
    indices = np.random.permutation(len(X))
    train_idx, val_idx = indices[:n_train], indices[n_train:]
    
    X_train, X_val = X[train_idx], X[val_idx] 
    y_train, y_val = y[train_idx], y[val_idx]
    
    print(f"Train: {len(X_train)}, Val: {len(X_val)}")
    
    # Convert to tensors
    X_train_tensor = torch.FloatTensor(X_train)
    y_train_tensor = torch.LongTensor(y_train)
    X_val_tensor = torch.FloatTensor(X_val)
    y_val_tensor = torch.LongTensor(y_val)
    
    # Create datasets
    train_dataset = TensorDataset(X_train_tensor, y_train_tensor)
    val_dataset = TensorDataset(X_val_tensor, y_val_tensor)
    
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False)
    
    # Create model
    num_features = X.shape[2]
    seq_len = X.shape[1]
    
    print(f"Creating binary model: {num_features} features, seq_len={seq_len}")
    model = FTBuyBinaryModel(
        num_features=num_features,
        d_token=128,
        seq_len=seq_len,
        n_layers=4
    )
    
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = model.to(device)
    print(f"Using device: {device}")
    
    # Loss function with class weights for imbalanced data
    if use_class_weights:
        class_weights = create_balanced_weights(y_train).to(device)
        criterion = nn.CrossEntropyLoss(weight=class_weights)
    else:
        criterion = nn.CrossEntropyLoss()
    
    # Optimizer with weight decay
    optimizer = optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01)
    
    # Learning rate scheduler
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='min', patience=3, factor=0.5)
    
    best_val_loss = float('inf')
    patience_counter = 0
    
    # Training loop
    for epoch in range(epochs):
        model.train()
        train_loss = 0
        train_correct = 0
        train_total = 0
        
        for batch_X, batch_y in train_loader:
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
        
        # Validation
        model.eval()
        val_loss = 0
        val_correct = 0
        val_total = 0
        val_probs = []
        val_labels = []
        
        with torch.no_grad():
            for batch_X, batch_y in val_loader:
                batch_X = batch_X.to(device)
                batch_y = batch_y.to(device)
                
                logits = model(batch_X)
                loss = criterion(logits, batch_y)
                
                val_loss += loss.item()
                _, predicted = torch.max(logits.data, 1)
                val_total += batch_y.size(0)
                val_correct += (predicted == batch_y).sum().item()
                
                # Store probabilities for analysis
                probs = torch.softmax(logits, dim=1)
                val_probs.extend(probs[:, 1].cpu().numpy())  # BUY probabilities
                val_labels.extend(batch_y.cpu().numpy())
        
        # Calculate metrics
        train_loss /= len(train_loader)
        val_loss /= len(val_loader)
        train_acc = train_correct / train_total
        val_acc = val_correct / val_total
        
        # Learning rate scheduling
        scheduler.step(val_loss)
        
        print(f"Epoch {epoch+1}/{epochs}")
        print(f"  Train Loss: {train_loss:.4f}, Train Acc: {train_acc:.4f}")
        print(f"  Val Loss: {val_loss:.4f}, Val Acc: {val_acc:.4f}")
        
        # Calculate precision-recall AUC for BUY class
        precision, recall, _ = precision_recall_curve(val_labels, val_probs)
        pr_auc = auc(recall, precision)
        print(f"  Val PR-AUC: {pr_auc:.4f}")
        
        # Early stopping
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            patience_counter = 0
            
            # Save best model
            os.makedirs(model_dir, exist_ok=True)
            torch.save(model.state_dict(), os.path.join(model_dir, "best_model.pt"))
        else:
            patience_counter += 1
            if patience_counter >= 5:
                print("Early stopping triggered")
                break
        
        print()
    
    # Load best model for final evaluation
    model.load_state_dict(torch.load(os.path.join(model_dir, "best_model.pt")))
    model.eval()
    
    # Final evaluation
    print("=== FINAL EVALUATION ===")
    with torch.no_grad():
        val_preds = []
        val_probs = []
        val_true = []
        
        for batch_X, batch_y in val_loader:
            batch_X = batch_X.to(device)
            logits = model(batch_X)
            probs = torch.softmax(logits, dim=1)
            _, predicted = torch.max(logits, 1)
            
            val_preds.extend(predicted.cpu().numpy())
            val_probs.extend(probs[:, 1].cpu().numpy())
            val_true.extend(batch_y.cpu().numpy())
    
    # Classification report
    print("\\nClassification Report:")
    print(classification_report(val_true, val_preds, target_names=meta['class_names']))
    
    # Confusion matrix
    print("\\nConfusion Matrix:")
    cm = confusion_matrix(val_true, val_preds)
    print(cm)
    
    # Precision-Recall AUC
    precision, recall, _ = precision_recall_curve(val_true, val_probs)
    pr_auc = auc(recall, precision)
    print(f"\\nPrecision-Recall AUC: {pr_auc:.4f}")
    
    # Test different thresholds
    print("\\nPerformance at different thresholds:")
    for threshold in [0.3, 0.5, 0.7, 0.9]:
        thresh_preds = (np.array(val_probs) > threshold).astype(int)
        from sklearn.metrics import precision_score, recall_score
        prec = precision_score(val_true, thresh_preds)
        rec = recall_score(val_true, thresh_preds)
        f1 = 2 * (prec * rec) / (prec + rec) if (prec + rec) > 0 else 0
        print(f"  Threshold {threshold}: Precision={prec:.3f}, Recall={rec:.3f}, F1={f1:.3f}")
    
    # Save final model and metadata
    torch.save(model.state_dict(), os.path.join(model_dir, "final_model.pt"))
    
    model_meta = {
        "num_features": num_features,
        "seq_len": seq_len,
        "d_token": 128,
        "n_layers": 4,
        "feature_names": meta["feature_names"],
        "class_names": meta["class_names"],
        "training_epochs": epoch + 1,
        "training_samples": len(X_train),
        "val_samples": len(X_val),
        "best_val_loss": float(best_val_loss),
        "final_pr_auc": float(pr_auc)
    }
    
    with open(os.path.join(model_dir, "model_meta.json"), "w") as f:
        json.dump(model_meta, f, indent=2)
    
    print(f"\\nModel saved to {model_dir}")
    return model

def main():
    parser = argparse.ArgumentParser(description="Train binary buy model")
    parser.add_argument("--data-dir", required=True, help="Directory with progressive training data")
    parser.add_argument("--model-dir", required=True, help="Directory to save trained model")
    parser.add_argument("--epochs", type=int, default=20, help="Number of training epochs")
    parser.add_argument("--batch-size", type=int, default=256, help="Batch size")
    parser.add_argument("--lr", type=float, default=0.001, help="Learning rate")
    parser.add_argument("--no-class-weights", action="store_true", help="Disable class weighting")
    
    args = parser.parse_args()
    
    train_binary_model(
        args.data_dir, 
        args.model_dir, 
        args.epochs, 
        args.batch_size, 
        args.lr,
        use_class_weights=not args.no_class_weights
    )

if __name__ == "__main__":
    main()