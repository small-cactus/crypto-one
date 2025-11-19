#!/usr/bin/env python3
"""
Training script for soft proximity scoring model with auxiliary prediction heads.
Implements the user's improvements:
1. Soft proximity scoring regression instead of binary classification
2. Improved contrastive sampling for same token trajectories  
3. Auxiliary prediction of price delta and drawdown risk
4. Hard negative mining
"""

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, Dataset, WeightedRandomSampler
import json
import os
from collections import defaultdict
from models.ft_transformer_buy_soft import SoftProximityFTBuyModel, ImprovedContrastiveLoss, SoftProximityLoss
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import precision_recall_curve, roc_curve, auc, confusion_matrix
import pandas as pd
from datetime import datetime

class SoftProximityDataset(Dataset):
    """Dataset for soft proximity scoring with auxiliary targets."""
    
    def __init__(self, jsonl_path: str, seq_len: int = 256, max_examples: int = None):
        self.seq_len = seq_len
        self.examples = []
        
        print(f"Loading soft proximity data from {jsonl_path}...")
        
        with open(jsonl_path, 'r') as f:
            for i, line in enumerate(f):
                if max_examples and i >= max_examples:
                    break
                    
                if line.strip():
                    data = json.loads(line)
                    
                    # Extract features and pad/truncate to seq_len
                    features = np.array(data['features'], dtype=np.float32)
                    if len(features) > seq_len:
                        # Use last seq_len timesteps (most recent)
                        features = features[-seq_len:]
                    else:
                        # Pad with zeros at the beginning
                        padded = np.zeros((seq_len, features.shape[1]), dtype=np.float32)
                        padded[-len(features):] = features
                        features = padded
                    
                    # Extract targets
                    proximity_score = float(data['proximity_score'])
                    price_delta = float(data['price_delta'])
                    drawdown_risk = float(data['drawdown_risk'])
                    lifecycle_position = float(data['lifecycle_position'])
                    trade_key = data['trade_key']
                    
                    # Generate binary label for close-to-min classification (≥0.05 proximity - expanded threshold)
                    close_to_min_label = 1 if proximity_score >= 0.05 else 0
                    
                    self.examples.append({
                        'features': features,
                        'proximity_score': proximity_score,
                        'close_to_min_label': close_to_min_label,
                        'price_delta': price_delta, 
                        'drawdown_risk': drawdown_risk,
                        'lifecycle_position': lifecycle_position,
                        'trade_key': trade_key
                    })
                    
                if (i + 1) % 50000 == 0:
                    print(f"Loaded {i + 1} examples...")
        
        print(f"Loaded {len(self.examples)} total examples")
        
        # Analyze label distribution
        proximity_scores = [ex['proximity_score'] for ex in self.examples]
        close_to_min_labels = [ex['close_to_min_label'] for ex in self.examples]
        
        print(f"Proximity score stats:")
        print(f"  Mean: {np.mean(proximity_scores):.6f}")
        print(f"  Std: {np.std(proximity_scores):.6f}") 
        print(f"  Min: {np.min(proximity_scores):.6f}")
        print(f"  Max: {np.max(proximity_scores):.6f}")
        print(f"  High proximity (>0.5): {np.sum(np.array(proximity_scores) > 0.5)} ({100*np.mean(np.array(proximity_scores) > 0.5):.2f}%)")
        print(f"  Medium proximity (0.1-0.5): {np.sum((np.array(proximity_scores) > 0.1) & (np.array(proximity_scores) <= 0.5))} ({100*np.mean((np.array(proximity_scores) > 0.1) & (np.array(proximity_scores) <= 0.5)):.2f}%)")
        
        print(f"Binary close-to-min stats (expanded threshold >=0.05):")
        print(f"  Close (>=0.05): {np.sum(close_to_min_labels)} ({100*np.mean(close_to_min_labels):.2f}%)")
        print(f"  Far (<0.05): {len(close_to_min_labels) - np.sum(close_to_min_labels)} ({100*(1-np.mean(close_to_min_labels)):.2f}%)")
        
    def __len__(self):
        return len(self.examples)
    
    def __getitem__(self, idx):
        example = self.examples[idx]
        return {
            'features': torch.FloatTensor(example['features']),
            'proximity_score': torch.FloatTensor([example['proximity_score']]),
            'close_to_min_label': torch.LongTensor([example['close_to_min_label']]),
            'price_delta': torch.FloatTensor([example['price_delta']]),
            'drawdown_risk': torch.FloatTensor([example['drawdown_risk']]),
            'lifecycle_position': torch.FloatTensor([example['lifecycle_position']]),
            'trade_key': example['trade_key']
        }

def collate_batch(batch):
    """Custom collate function for batching."""
    features = torch.stack([item['features'] for item in batch])
    proximity_scores = torch.cat([item['proximity_score'] for item in batch])
    close_to_min_labels = torch.cat([item['close_to_min_label'] for item in batch])
    price_deltas = torch.cat([item['price_delta'] for item in batch])
    drawdown_risks = torch.cat([item['drawdown_risk'] for item in batch])
    lifecycle_positions = torch.cat([item['lifecycle_position'] for item in batch])
    trade_keys = [item['trade_key'] for item in batch]
    
    return {
        'features': features,
        'targets': {
            'proximity_score': proximity_scores,
            'close_to_min_labels': close_to_min_labels,
            'price_delta': price_deltas,
            'drawdown_risk': drawdown_risks
        },
        'trade_keys': trade_keys,
        'lifecycle_positions': lifecycle_positions
    }

def create_debug_visualizations(epoch: int, val_proximity_scores: np.ndarray, 
                               val_proximity_targets: np.ndarray, 
                               val_binary_preds: np.ndarray, val_binary_targets: np.ndarray,
                               output_dir: str):
    """Create comprehensive visualizations for debugging model performance."""
    
    plt.style.use('seaborn-v0_8')
    fig_dir = os.path.join(output_dir, f"epoch_{epoch}_visualizations")
    os.makedirs(fig_dir, exist_ok=True)
    
    # 1. PROXIMITY SCORE DISTRIBUTION COMPARISON
    plt.figure(figsize=(12, 8))
    
    plt.subplot(2, 3, 1)
    plt.hist(val_proximity_targets, bins=50, alpha=0.7, label='True Proximity', color='green', density=True)
    plt.hist(val_proximity_scores, bins=50, alpha=0.7, label='Predicted Proximity', color='blue', density=True)
    plt.xlabel('Proximity Score')
    plt.ylabel('Density')
    plt.title('Proximity Score Distributions')
    plt.legend()
    plt.yscale('log')
    
    # 2. PREDICTIONS VS TARGETS SCATTER
    plt.subplot(2, 3, 2)
    plt.scatter(val_proximity_targets, val_proximity_scores, alpha=0.5, s=1)
    plt.plot([0, 1], [0, 1], 'r--', label='Perfect Prediction')
    plt.xlabel('True Proximity Score')
    plt.ylabel('Predicted Proximity Score')
    plt.title('Predictions vs Targets')
    plt.legend()
    
    # 3. PRECISION-RECALL CURVE
    plt.subplot(2, 3, 3)
    # Use 0.05 as positive class threshold
    y_true_binary = (val_proximity_targets >= 0.05).astype(int)
    precision, recall, thresholds = precision_recall_curve(y_true_binary, val_proximity_scores)
    pr_auc = auc(recall, precision)
    
    plt.plot(recall, precision, label=f'PR Curve (AUC = {pr_auc:.3f})')
    plt.xlabel('Recall')
    plt.ylabel('Precision')
    plt.title('Precision-Recall Curve')
    plt.legend()
    plt.grid(True, alpha=0.3)
    
    # 4. ROC CURVE
    plt.subplot(2, 3, 4)
    fpr, tpr, _ = roc_curve(y_true_binary, val_proximity_scores)
    roc_auc = auc(fpr, tpr)
    
    plt.plot(fpr, tpr, label=f'ROC Curve (AUC = {roc_auc:.3f})')
    plt.plot([0, 1], [0, 1], 'r--', label='Random')
    plt.xlabel('False Positive Rate')
    plt.ylabel('True Positive Rate')
    plt.title('ROC Curve')
    plt.legend()
    plt.grid(True, alpha=0.3)
    
    # 5. BINARY CLASSIFIER CONFUSION MATRIX
    plt.subplot(2, 3, 5)
    cm = confusion_matrix(val_binary_targets, val_binary_preds)
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues')
    plt.xlabel('Predicted')
    plt.ylabel('True')
    plt.title('Binary Classifier Confusion Matrix')
    
    # 6. THRESHOLD ANALYSIS
    plt.subplot(2, 3, 6)
    thresholds_test = np.linspace(0.01, 0.15, 50)
    precisions = []
    recalls = []
    f1_scores = []
    
    for thresh in thresholds_test:
        y_pred_thresh = (val_proximity_scores >= thresh).astype(int)
        if np.sum(y_pred_thresh) > 0:  # Avoid division by zero
            precision_thresh = np.sum((y_pred_thresh == 1) & (y_true_binary == 1)) / np.sum(y_pred_thresh)
            recall_thresh = np.sum((y_pred_thresh == 1) & (y_true_binary == 1)) / np.sum(y_true_binary)
            f1_thresh = 2 * precision_thresh * recall_thresh / (precision_thresh + recall_thresh) if (precision_thresh + recall_thresh) > 0 else 0
        else:
            precision_thresh = 0
            recall_thresh = 0
            f1_thresh = 0
        
        precisions.append(precision_thresh)
        recalls.append(recall_thresh)
        f1_scores.append(f1_thresh)
    
    plt.plot(thresholds_test, precisions, label='Precision', color='red')
    plt.plot(thresholds_test, recalls, label='Recall', color='blue')
    plt.plot(thresholds_test, f1_scores, label='F1-Score', color='green')
    plt.axvline(x=0.05, color='gray', linestyle='--', alpha=0.7, label='Binary Threshold')
    plt.xlabel('Prediction Threshold')
    plt.ylabel('Score')
    plt.title('Threshold Analysis')
    plt.legend()
    plt.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig(os.path.join(fig_dir, 'proximity_analysis.png'), dpi=150, bbox_inches='tight')
    plt.close()
    
    # DETAILED ERROR ANALYSIS
    plt.figure(figsize=(15, 5))
    
    # Error distribution
    plt.subplot(1, 3, 1)
    errors = val_proximity_scores - val_proximity_targets
    plt.hist(errors, bins=50, alpha=0.7, color='orange')
    plt.xlabel('Prediction Error (Pred - True)')
    plt.ylabel('Frequency')
    plt.title('Error Distribution')
    plt.axvline(x=0, color='red', linestyle='--', alpha=0.7)
    
    # High-value predictions analysis
    plt.subplot(1, 3, 2)
    high_pred_mask = val_proximity_scores >= 0.05
    high_true_mask = val_proximity_targets >= 0.05
    
    categories = ['True Neg', 'False Pos', 'False Neg', 'True Pos']
    counts = [
        np.sum(~high_pred_mask & ~high_true_mask),  # True Negative
        np.sum(high_pred_mask & ~high_true_mask),   # False Positive  
        np.sum(~high_pred_mask & high_true_mask),   # False Negative
        np.sum(high_pred_mask & high_true_mask)     # True Positive
    ]
    
    colors = ['lightgreen', 'lightcoral', 'orange', 'darkgreen']
    plt.pie(counts, labels=categories, colors=colors, autopct='%1.1f%%')
    plt.title('High-Proximity Prediction Analysis')
    
    # Score ranges analysis
    plt.subplot(1, 3, 3)
    score_ranges = [(0, 0.01), (0.01, 0.05), (0.05, 0.1), (0.1, 0.5), (0.5, 1.0)]
    range_labels = ['0-0.01', '0.01-0.05', '0.05-0.1', '0.1-0.5', '0.5-1.0']
    
    pred_counts = [np.sum((val_proximity_scores >= low) & (val_proximity_scores < high)) for low, high in score_ranges]
    true_counts = [np.sum((val_proximity_targets >= low) & (val_proximity_targets < high)) for low, high in score_ranges]
    
    x = np.arange(len(range_labels))
    width = 0.35
    
    plt.bar(x - width/2, pred_counts, width, label='Predicted', alpha=0.7)
    plt.bar(x + width/2, true_counts, width, label='True', alpha=0.7)
    plt.xlabel('Score Range')
    plt.ylabel('Count')
    plt.title('Score Range Distribution')
    plt.xticks(x, range_labels, rotation=45)
    plt.legend()
    plt.yscale('log')
    
    plt.tight_layout()
    plt.savefig(os.path.join(fig_dir, 'detailed_analysis.png'), dpi=150, bbox_inches='tight')
    plt.close()
    
    # SAMPLE PREDICTIONS VISUALIZATION
    plt.figure(figsize=(12, 8))
    
    # Show some example high and low predictions
    n_samples = 8
    high_indices = np.where(val_proximity_scores >= 0.05)[0][:n_samples//2] if len(np.where(val_proximity_scores >= 0.05)[0]) > 0 else []
    low_indices = np.where(val_proximity_scores < 0.01)[0][:n_samples//2]
    sample_indices = np.concatenate([high_indices, low_indices]) if len(high_indices) > 0 else low_indices[:n_samples]
    
    for i, idx in enumerate(sample_indices):
        if i >= 8:  # Limit to 8 samples
            break
        plt.subplot(2, 4, i+1)
        pred_score = val_proximity_scores[idx]
        true_score = val_proximity_targets[idx]
        
        plt.bar(['Predicted', 'True'], [pred_score, true_score], 
               color=['blue', 'green'], alpha=0.7)
        plt.title(f'Sample {i+1}\nPred: {pred_score:.3f}, True: {true_score:.3f}')
        plt.ylabel('Proximity Score')
        plt.ylim(0, max(0.1, max(pred_score, true_score) * 1.2))
    
    plt.tight_layout()
    plt.savefig(os.path.join(fig_dir, 'sample_predictions.png'), dpi=150, bbox_inches='tight')
    plt.close()
    
    print(f"📊 Visualizations saved to: {fig_dir}")
    print(f"   - proximity_analysis.png: Core performance metrics")  
    print(f"   - detailed_analysis.png: Error analysis and distributions")
    print(f"   - sample_predictions.png: Individual prediction examples")
    
    # Return path for potential opening
    return fig_dir

def train_soft_proximity_model():
    """Train the soft proximity model with improved architecture."""
    
    # Configuration
    data_path = "E:/crypto-one/progressive_soft_500.jsonl"
    output_dir = "E:/crypto-one/crypto_one_ft/features/soft_proximity_model"
    
    # Model hyperparameters
    seq_len = 256
    num_features = 6  # Based on the meaningful features in Rust processor
    d_token = 64
    n_layers = 3
    embedding_dim = 128
    
    # Training hyperparameters
    batch_size = 32
    learning_rate = 0.002
    num_epochs = 6  # Fewer epochs since using more batches per epoch
    max_examples = 20000  # Limit for quick testing
    
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")
    
    # Create dataset and dataloader
    dataset = SoftProximityDataset(data_path, seq_len=seq_len, max_examples=max_examples)
    
    # Train/val split
    train_size = int(0.8 * len(dataset))
    val_size = len(dataset) - train_size
    train_dataset, val_dataset = torch.utils.data.random_split(dataset, [train_size, val_size])
    
    # Create weighted sampler to oversample high-proximity examples
    train_proximity_scores = [dataset.examples[i]['proximity_score'] for i in train_dataset.indices]
    
    # Create sample weights with expanded thresholds for better precision
    sample_weights = []
    for score in train_proximity_scores:
        if score >= 0.1:
            sample_weights.append(15.0)  # Very high weight for highest-proximity examples
        elif score >= 0.05:  
            sample_weights.append(8.0)   # High weight for expanded threshold examples
        elif score >= 0.01:
            sample_weights.append(3.0)   # Medium weight for low-proximity examples
        else:
            sample_weights.append(1.0)   # Normal weight for very low-proximity examples
    
    weighted_sampler = WeightedRandomSampler(
        weights=sample_weights,
        num_samples=len(sample_weights),
        replacement=True
    )
    
    train_loader = DataLoader(train_dataset, batch_size=batch_size, sampler=weighted_sampler, 
                             collate_fn=collate_batch, num_workers=0)
    val_loader = DataLoader(val_dataset, batch_size=batch_size*2, shuffle=False, 
                           collate_fn=collate_batch, num_workers=0)
    
    print(f"Train examples: {train_size}, Validation examples: {val_size}")
    
    # Create model
    model = SoftProximityFTBuyModel(
        num_features=num_features,
        d_token=d_token,
        seq_len=seq_len,
        n_layers=n_layers,
        embedding_dim=embedding_dim
    ).to(device)
    
    print(f"Model created with {sum(p.numel() for p in model.parameters())} parameters")
    
    # Loss functions with enhanced precision improvements
    soft_proximity_loss = SoftProximityLoss(
        proximity_weight=1.0,      # Main proximity regression 
        binary_weight=0.8,         # Stronger auxiliary binary classifier with focal loss
        price_delta_weight=0.3,    # Price delta prediction
        drawdown_weight=0.3,       # Drawdown risk prediction
        temporal_weight=0.15,      # Enhanced temporal consistency
        binary_threshold=0.05      # Expanded threshold for wider gradient signal
    )
    
    contrastive_loss = ImprovedContrastiveLoss(temperature=0.5, margin=1.0)
    
    # Optimizer
    optimizer = optim.AdamW(model.parameters(), lr=learning_rate, weight_decay=0.01)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=num_epochs, eta_min=0.0001)
    
    # Training loop
    best_val_loss = float('inf')
    
    for epoch in range(num_epochs):
        # Training
        model.train()
        train_losses = []
        train_proximity_losses = []
        train_contrastive_losses = []
        
        for batch_idx, batch in enumerate(train_loader):
            if batch_idx > 300:  # Use more batches per epoch (300 out of ~500 total)
                break
                
            features = batch['features'].to(device)
            targets = {k: v.to(device) for k, v in batch['targets'].items()}
            trade_keys = batch['trade_keys']
            lifecycle_positions = batch['lifecycle_positions'].to(device)
            
            optimizer.zero_grad()
            
            # Forward pass
            predictions, embeddings = model(features, return_embedding=True)
            
            # Compute losses
            proximity_loss_dict = soft_proximity_loss(predictions, targets)
            contrastive_loss_val = contrastive_loss(embeddings, trade_keys, lifecycle_positions)
            
            # Combined loss
            total_loss = proximity_loss_dict['total_loss'] + 0.1 * contrastive_loss_val
            
            # Backward pass
            total_loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()
            
            train_losses.append(total_loss.item())
            train_proximity_losses.append(proximity_loss_dict['total_loss'].item())
            train_contrastive_losses.append(contrastive_loss_val.item())
            
            if batch_idx % 20 == 0:
                print(f"Epoch {epoch+1}/{num_epochs}, Batch {batch_idx}: "
                      f"Total={total_loss.item():.4f}, "
                      f"Proximity={proximity_loss_dict['proximity_loss'].item():.4f}, "
                      f"Binary={proximity_loss_dict['binary_loss'].item():.4f}, "
                      f"Contrastive={contrastive_loss_val.item():.4f}")
        
        # Validation
        model.eval()
        val_losses = []
        val_proximity_scores = []
        val_proximity_targets = []
        val_binary_preds = []
        val_binary_targets = []
        
        with torch.no_grad():
            for batch in val_loader:
                features = batch['features'].to(device)
                targets = {k: v.to(device) for k, v in batch['targets'].items()}
                trade_keys = batch['trade_keys']
                lifecycle_positions = batch['lifecycle_positions'].to(device)
                
                predictions, embeddings = model(features, return_embedding=True)
                
                # Compute losses
                proximity_loss_dict = soft_proximity_loss(predictions, targets)
                contrastive_loss_val = contrastive_loss(embeddings, trade_keys, lifecycle_positions)
                total_loss = proximity_loss_dict['total_loss'] + 0.1 * contrastive_loss_val
                
                val_losses.append(total_loss.item())
                val_proximity_scores.extend(predictions['proximity_score'].cpu().numpy())
                val_proximity_targets.extend(targets['proximity_score'].cpu().numpy())
                
                # Binary classifier predictions
                binary_probs = torch.softmax(predictions['close_to_min_logits'], dim=1)
                binary_preds = torch.argmax(binary_probs, dim=1)
                val_binary_preds.extend(binary_preds.cpu().numpy())
                val_binary_targets.extend(targets['close_to_min_labels'].cpu().numpy())
        
        # Metrics
        avg_train_loss = np.mean(train_losses)
        avg_val_loss = np.mean(val_losses)
        proximity_mae = np.mean(np.abs(np.array(val_proximity_scores) - np.array(val_proximity_targets)))
        binary_accuracy = np.mean(np.array(val_binary_preds) == np.array(val_binary_targets))
        
        # Proximity score analysis with expanded thresholds
        val_proximity_scores = np.array(val_proximity_scores)
        val_proximity_targets = np.array(val_proximity_targets)
        
        # Test multiple prediction thresholds
        pred_03_mask = val_proximity_scores >= 0.03  # Lower threshold
        pred_05_mask = val_proximity_scores >= 0.05  # Medium threshold  
        pred_08_mask = val_proximity_scores >= 0.08  # Higher threshold
        
        # Precision at different thresholds -> true >=0.05 (our expanded binary threshold)
        precision_03 = np.mean(val_proximity_targets[pred_03_mask] >= 0.05) if np.sum(pred_03_mask) > 0 else 0
        precision_05 = np.mean(val_proximity_targets[pred_05_mask] >= 0.05) if np.sum(pred_05_mask) > 0 else 0  
        precision_08 = np.mean(val_proximity_targets[pred_08_mask] >= 0.1) if np.sum(pred_08_mask) > 0 else 0
        
        print(f"Epoch {epoch+1}/{num_epochs} Summary:")
        print(f"  Train Loss: {avg_train_loss:.4f}")
        print(f"  Val Loss: {avg_val_loss:.4f}")
        print(f"  Proximity MAE: {proximity_mae:.6f}")
        print(f"  Binary Accuracy (>=0.05): {binary_accuracy:.3f}")
        print(f"  Val Proximity - Mean: {np.mean(val_proximity_scores):.6f}, "
              f"Max: {np.max(val_proximity_scores):.6f}")
        
        # Multi-threshold precision analysis
        print(f"  Precision Analysis:")
        print(f"    Pred>=0.03->True>=0.05: {precision_03:.3f} ({np.sum(pred_03_mask)} preds)")
        print(f"    Pred>=0.05->True>=0.05: {precision_05:.3f} ({np.sum(pred_05_mask)} preds)")  
        print(f"    Pred>=0.08->True>=0.1:  {precision_08:.3f} ({np.sum(pred_08_mask)} preds)")
        
        # Check if model is learning relative differences
        if np.std(val_proximity_scores) > 0.001:
            print(f"  Model shows variation (std={np.std(val_proximity_scores):.6f})")
        else:
            print(f"  Model outputs too uniform (std={np.std(val_proximity_scores):.6f})")
        
        # Create debug visualizations after each epoch
        try:
            viz_dir = create_debug_visualizations(
                epoch+1, 
                val_proximity_scores, 
                val_proximity_targets,
                val_binary_preds, 
                val_binary_targets,
                output_dir
            )
            
            # Try to open visualizations (works on Windows)
            if epoch == 0 or (epoch + 1) % 2 == 0:  # Open every 2 epochs to avoid spam
                try:
                    import subprocess
                    subprocess.run(['start', os.path.join(viz_dir, 'proximity_analysis.png')], shell=True, check=False)
                except:
                    pass  # Don't fail if can't open files
                    
        except Exception as e:
            print(f"Warning: Could not create visualizations: {e}")
        
        # Update learning rate
        scheduler.step()
        
        # Save best model
        if avg_val_loss < best_val_loss:
            best_val_loss = avg_val_loss
            os.makedirs(output_dir, exist_ok=True)
            torch.save(model.state_dict(), os.path.join(output_dir, "best_model.pt"))
            print(f"  🎯 New best model saved! Val Loss: {best_val_loss:.4f}")
        
        print("-" * 50)
    
    print(f"Training completed! Best validation loss: {best_val_loss:.4f}")
    print(f"Model saved to: {output_dir}")
    
    # Final evaluation and comprehensive visualization
    print("\n" + "="*60)
    print("FINAL MODEL EVALUATION")
    print("="*60)
    
    try:
        # Create final comprehensive visualization
        final_viz_dir = create_debug_visualizations(
            'FINAL', 
            val_proximity_scores, 
            val_proximity_targets,
            val_binary_preds, 
            val_binary_targets,
            output_dir
        )
        
        print(f"\n🎯 Final comprehensive visualizations created!")
        print(f"📁 Location: {final_viz_dir}")
        print("📊 Files created:")
        print("   - proximity_analysis.png: PR curves, ROC, threshold analysis")  
        print("   - detailed_analysis.png: Error distributions, score ranges")
        print("   - sample_predictions.png: Individual prediction examples")
        
        # Try to open the main analysis chart
        try:
            import subprocess
            subprocess.run(['start', os.path.join(final_viz_dir, 'proximity_analysis.png')], shell=True, check=False)
            print("📖 Opening proximity analysis chart...")
        except:
            print("💡 Manually open the charts to analyze model performance")
            
    except Exception as e:
        print(f"Warning: Could not create final visualizations: {e}")
    
    return model

if __name__ == "__main__":
    train_soft_proximity_model()