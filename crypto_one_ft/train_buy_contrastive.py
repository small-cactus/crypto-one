#!/usr/bin/env python3
"""Train contrastive binary classification buy model with strict labeling."""

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset
import json
import os
import argparse
from sklearn.metrics import classification_report, confusion_matrix, precision_recall_curve, auc
from models.ft_transformer_buy_contrastive import ContrastiveFTBuyModel, ContrastiveLoss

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

def create_extreme_class_weights(y):
    """Create extreme class weights for highly imbalanced data."""
    unique, counts = np.unique(y, return_counts=True)
    total = len(y)
    
    # Use square root of inverse frequency for extreme imbalance
    weights = torch.zeros(len(unique))
    for i, (cls, count) in enumerate(zip(unique, counts)):
        inverse_freq = total / count
        weights[cls] = np.sqrt(inverse_freq)  # Less extreme than pure inverse
    
    print(f"Extreme class weights: WAIT={weights[0]:.3f}, BUY={weights[1]:.3f}")
    return weights

def train_contrastive_model(data_dir, model_dir, epochs=25, batch_size=128, lr=0.001, 
                           contrastive_weight=0.1):
    """Train the contrastive binary buy model."""
    print("Loading strict progressive training data...")
    X, y, meta = load_progressive_data(data_dir)
    
    # Balance the dataset - oversample BUY examples
    buy_indices = np.where(y == 1)[0]
    wait_indices = np.where(y == 0)[0]
    
    print(f"Original: BUY={len(buy_indices)}, WAIT={len(wait_indices)}")
    
    # Oversample BUY to reduce extreme imbalance (but not 50/50)
    oversample_factor = min(20, len(wait_indices) // len(buy_indices))  # Cap at 20x
    buy_indices_oversampled = np.tile(buy_indices, oversample_factor)
    
    # Combine indices
    balanced_indices = np.concatenate([wait_indices, buy_indices_oversampled])
    np.random.shuffle(balanced_indices)
    
    X_balanced = X[balanced_indices]
    y_balanced = y[balanced_indices]
    
    print(f"Balanced: total={len(y_balanced)}, BUY={np.sum(y_balanced)}, WAIT={np.sum(y_balanced==0)}")
    print(f"New distribution: BUY={np.mean(y_balanced==1)*100:.1f}%, WAIT={np.mean(y_balanced==0)*100:.1f}%")
    
    # Split into train/val
    n_train = int(0.8 * len(X_balanced))
    indices = np.random.permutation(len(X_balanced))
    train_idx, val_idx = indices[:n_train], indices[n_train:]
    
    X_train, X_val = X_balanced[train_idx], X_balanced[val_idx] 
    y_train, y_val = y_balanced[train_idx], y_balanced[val_idx]
    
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
    
    # Create contrastive model
    num_features = X.shape[2]
    seq_len = X.shape[1]
    
    print(f"Creating contrastive model: {num_features} features, seq_len={seq_len}")
    model = ContrastiveFTBuyModel(
        num_features=num_features,
        d_token=64,
        seq_len=seq_len,
        n_layers=3,
        embedding_dim=128
    )
    
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = model.to(device)
    print(f"Using device: {device}")
    
    # Loss functions
    class_weights = create_extreme_class_weights(y_train).to(device)
    classification_loss = nn.CrossEntropyLoss(weight=class_weights)
    contrastive_loss = ContrastiveLoss(temperature=0.3, margin=1.0)
    
    # Optimizer with weight decay
    optimizer = optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01)
    
    # Learning rate scheduler
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='min', patience=3, factor=0.5)
    
    best_val_loss = float('inf')
    patience_counter = 0
    
    print(f"Training with contrastive weight: {contrastive_weight}")
    
    # Training loop
    for epoch in range(epochs):
        model.train()
        train_class_loss = 0
        train_contrastive_loss = 0
        train_correct = 0
        train_total = 0
        
        for batch_X, batch_y in train_loader:
            batch_X = batch_X.to(device)
            batch_y = batch_y.to(device)
            
            optimizer.zero_grad()
            
            # Forward pass with embeddings
            logits, embeddings = model(batch_X, return_embedding=True)
            
            # Classification loss
            class_loss = classification_loss(logits, batch_y)
            
            # Contrastive loss (group similar market conditions)
            contrast_loss = contrastive_loss(embeddings, batch_y)
            
            # Combined loss
            total_loss = class_loss + contrastive_weight * contrast_loss
            
            total_loss.backward()
            optimizer.step()
            
            train_class_loss += class_loss.item()
            train_contrastive_loss += contrast_loss.item()
            
            _, predicted = torch.max(logits.data, 1)
            train_total += batch_y.size(0)
            train_correct += (predicted == batch_y).sum().item()
        
        # Validation
        model.eval()
        val_class_loss = 0
        val_contrastive_loss = 0
        val_correct = 0
        val_total = 0
        val_probs = []
        val_labels = []
        
        with torch.no_grad():
            for batch_X, batch_y in val_loader:
                batch_X = batch_X.to(device)
                batch_y = batch_y.to(device)
                
                logits, embeddings = model(batch_X, return_embedding=True)
                
                class_loss = classification_loss(logits, batch_y)
                contrast_loss = contrastive_loss(embeddings, batch_y)
                
                val_class_loss += class_loss.item()
                val_contrastive_loss += contrast_loss.item()
                
                _, predicted = torch.max(logits.data, 1)
                val_total += batch_y.size(0)
                val_correct += (predicted == batch_y).sum().item()
                
                # Store probabilities
                probs = torch.softmax(logits, dim=1)
                val_probs.extend(probs[:, 1].cpu().numpy())  # BUY probabilities
                val_labels.extend(batch_y.cpu().numpy())
        
        # Calculate metrics
        train_class_loss /= len(train_loader)
        train_contrastive_loss /= len(train_loader)
        val_class_loss /= len(val_loader)
        val_contrastive_loss /= len(val_loader)
        
        train_acc = train_correct / train_total
        val_acc = val_correct / val_total
        
        total_val_loss = val_class_loss + contrastive_weight * val_contrastive_loss
        scheduler.step(total_val_loss)
        
        print(f"Epoch {epoch+1}/{epochs}")
        print(f"  Train - Class: {train_class_loss:.4f}, Contrast: {train_contrastive_loss:.4f}, Acc: {train_acc:.4f}")
        print(f"  Val   - Class: {val_class_loss:.4f}, Contrast: {val_contrastive_loss:.4f}, Acc: {val_acc:.4f}")
        
        # Calculate precision-recall AUC
        if len(set(val_labels)) > 1:  # Only if we have both classes
            precision, recall, _ = precision_recall_curve(val_labels, val_probs)
            pr_auc = auc(recall, precision)
            print(f"  Val PR-AUC: {pr_auc:.4f}")
        
        # Early stopping
        if total_val_loss < best_val_loss:
            best_val_loss = total_val_loss
            patience_counter = 0
            
            # Save best model
            os.makedirs(model_dir, exist_ok=True)
            torch.save(model.state_dict(), os.path.join(model_dir, "best_model.pt"))
        else:
            patience_counter += 1
            if patience_counter >= 6:
                print("Early stopping triggered")
                break
        
        print()
    
    # Load best model for final evaluation
    model.load_state_dict(torch.load(os.path.join(model_dir, "best_model.pt"), weights_only=True))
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
    print("Classification Report:")
    print(classification_report(val_true, val_preds, target_names=meta['class_names']))
    
    # Test different thresholds
    print("Performance at different thresholds:")
    for threshold in [0.1, 0.3, 0.5, 0.7, 0.9]:
        thresh_preds = (np.array(val_probs) > threshold).astype(int)
        if np.sum(thresh_preds) > 0:  # Only if model predicts some BUY
            from sklearn.metrics import precision_score, recall_score
            prec = precision_score(val_true, thresh_preds, zero_division=0)
            rec = recall_score(val_true, thresh_preds)
            f1 = 2 * (prec * rec) / (prec + rec) if (prec + rec) > 0 else 0
            fire_rate = np.mean(thresh_preds)
            print(f"  Threshold {threshold}: Precision={prec:.3f}, Recall={rec:.3f}, F1={f1:.3f}, Fire Rate={fire_rate:.3f}")
        else:
            print(f"  Threshold {threshold}: No predictions above threshold")
    
    # Save final model and metadata
    torch.save(model.state_dict(), os.path.join(model_dir, "final_model.pt"))
    
    model_meta = {
        "num_features": num_features,
        "seq_len": seq_len,
        "d_token": 64,
        "n_layers": 3,
        "embedding_dim": 128,
        "feature_names": meta["feature_names"],
        "class_names": meta["class_names"],
        "training_epochs": epoch + 1,
        "training_samples": len(X_train),
        "val_samples": len(X_val),
        "best_val_loss": float(best_val_loss),
        "contrastive_weight": contrastive_weight
    }
    
    with open(os.path.join(model_dir, "model_meta.json"), "w") as f:
        json.dump(model_meta, f, indent=2)
    
    print(f"Contrastive model saved to {model_dir}")
    return model

def main():
    parser = argparse.ArgumentParser(description="Train contrastive binary buy model")
    parser.add_argument("--data-dir", required=True, help="Directory with strict progressive training data")
    parser.add_argument("--model-dir", required=True, help="Directory to save trained model")
    parser.add_argument("--epochs", type=int, default=25, help="Number of training epochs")
    parser.add_argument("--batch-size", type=int, default=128, help="Batch size")
    parser.add_argument("--lr", type=float, default=0.001, help="Learning rate")
    parser.add_argument("--contrastive-weight", type=float, default=0.1, help="Weight for contrastive loss")
    
    args = parser.parse_args()
    
    train_contrastive_model(
        args.data_dir, 
        args.model_dir, 
        args.epochs, 
        args.batch_size, 
        args.lr,
        args.contrastive_weight
    )

if __name__ == "__main__":
    main()