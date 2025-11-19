#!/usr/bin/env python3
"""
Enhanced training with calibration fixes and dynamic range improvements.
Implements:
1. Post-hoc calibration (Platt scaling/isotonic regression)
2. Variance regularization to force dynamic range usage
3. Label rescaling to amplify signal for rare high-proximity events
4. Token-level episodic training to prevent global averaging
"""

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, Dataset
import json
import os
from collections import defaultdict
from models.ft_transformer_buy_soft import SoftProximityFTBuyModel, ImprovedContrastiveLoss, SoftProximityLoss
from models.calibration_utils import ProximityCalibrator, VarianceRegularizationLoss, LabelRescaler, TokenLevelBatcher
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import precision_recall_curve, roc_curve, auc, confusion_matrix
import pandas as pd
from datetime import datetime

class EnhancedSoftProximityDataset(Dataset):
    """Enhanced dataset with calibration and rescaling improvements."""
    
    def __init__(self, jsonl_path: str, seq_len: int = 256, max_examples: int = None, use_label_rescaling: bool = True):
        self.seq_len = seq_len
        self.examples = []
        self.use_label_rescaling = use_label_rescaling
        
        print(f"Loading enhanced soft proximity data from {jsonl_path}...")
        
        if use_label_rescaling:
            self.label_rescaler = LabelRescaler(compress_threshold=0.1, stretch_factor=1.5)
        
        with open(jsonl_path, 'r') as f:
            for i, line in enumerate(f):
                if max_examples and i >= max_examples:
                    break
                    
                if line.strip():
                    data = json.loads(line)
                    
                    # Extract features and pad/truncate to seq_len
                    features = np.array(data['features'], dtype=np.float32)
                    if len(features) > seq_len:
                        features = features[-seq_len:]
                    else:
                        padded = np.zeros((seq_len, features.shape[1]), dtype=np.float32)
                        padded[-len(features):] = features
                        features = padded
                    
                    # Extract targets
                    proximity_score = float(data['proximity_score'])
                    price_delta = float(data['price_delta'])
                    drawdown_risk = float(data['drawdown_risk'])
                    lifecycle_position = float(data['lifecycle_position'])
                    trade_key = data['trade_key']
                    
                    self.examples.append({
                        'features': features,
                        'proximity_score': proximity_score,
                        'price_delta': price_delta, 
                        'drawdown_risk': drawdown_risk,
                        'lifecycle_position': lifecycle_position,
                        'trade_key': trade_key
                    })
                    
                if (i + 1) % 50000 == 0:
                    print(f"Loaded {i + 1} examples...")
        
        print(f"Loaded {len(self.examples)} total examples")
        
        # Apply label rescaling if enabled
        if use_label_rescaling:
            original_scores = [ex['proximity_score'] for ex in self.examples]
            rescaled_scores = self.label_rescaler.rescale_labels(np.array(original_scores))
            
            for i, rescaled_score in enumerate(rescaled_scores):
                self.examples[i]['rescaled_proximity_score'] = rescaled_score
            
            print(f"Label rescaling applied:")
            print(f"  Original: mean={np.mean(original_scores):.4f}, max={np.max(original_scores):.4f}")
            print(f"  Rescaled: mean={np.mean(rescaled_scores):.4f}, max={np.max(rescaled_scores):.4f}")
        
        # Analyze label distribution
        proximity_scores = [ex.get('rescaled_proximity_score', ex['proximity_score']) for ex in self.examples]
        close_to_min_labels = [1 if score >= 0.05 else 0 for score in proximity_scores]
        
        print(f"Enhanced proximity score stats:")
        print(f"  Mean: {np.mean(proximity_scores):.6f}")
        print(f"  Std: {np.std(proximity_scores):.6f}") 
        print(f"  Min: {np.min(proximity_scores):.6f}")
        print(f"  Max: {np.max(proximity_scores):.6f}")
        print(f"  High proximity (>0.5): {np.sum(np.array(proximity_scores) > 0.5)} ({100*np.mean(np.array(proximity_scores) > 0.5):.2f}%)")
        print(f"  Medium proximity (0.05-0.5): {np.sum((np.array(proximity_scores) > 0.05) & (np.array(proximity_scores) <= 0.5))} ({100*np.mean((np.array(proximity_scores) > 0.05) & (np.array(proximity_scores) <= 0.5)):.2f}%)")
        
        print(f"Binary close-to-min stats (expanded threshold >=0.05):")
        print(f"  Close (>=0.05): {np.sum(close_to_min_labels)} ({100*np.mean(close_to_min_labels):.2f}%)")
        print(f"  Far (<0.05): {len(close_to_min_labels) - np.sum(close_to_min_labels)} ({100*(1-np.mean(close_to_min_labels)):.2f}%)")
        
    def __len__(self):
        return len(self.examples)
    
    def __getitem__(self, idx):
        example = self.examples[idx]
        
        # Use rescaled proximity score if available
        proximity_score = example.get('rescaled_proximity_score', example['proximity_score'])
        close_to_min_label = 1 if proximity_score >= 0.05 else 0
        
        return {
            'features': torch.FloatTensor(example['features']),
            'proximity_score': torch.FloatTensor([proximity_score]),
            'original_proximity_score': torch.FloatTensor([example['proximity_score']]),
            'close_to_min_label': torch.LongTensor([close_to_min_label]),
            'price_delta': torch.FloatTensor([example['price_delta']]),
            'drawdown_risk': torch.FloatTensor([example['drawdown_risk']]),
            'lifecycle_position': torch.FloatTensor([example['lifecycle_position']]),
            'trade_key': example['trade_key']
        }

class EnhancedSoftProximityLoss(nn.Module):
    """Enhanced loss with variance regularization for dynamic range."""
    
    def __init__(self, proximity_weight: float = 1.0, binary_weight: float = 0.8,
                 price_delta_weight: float = 0.3, drawdown_weight: float = 0.3,
                 temporal_weight: float = 0.15, variance_weight: float = 0.05,
                 binary_threshold: float = 0.05):
        super().__init__()
        self.proximity_weight = proximity_weight
        self.binary_weight = binary_weight
        self.price_delta_weight = price_delta_weight
        self.drawdown_weight = drawdown_weight
        self.temporal_weight = temporal_weight
        self.variance_weight = variance_weight
        self.binary_threshold = binary_threshold
        
        # Import the components from the original loss
        from models.ft_transformer_buy_soft import FocalRegressionLoss, FocalLoss, EnhancedTemporalConsistencyLoss
        
        # Enhanced focal regression with stronger emphasis on rare events
        self.focal_regression = FocalRegressionLoss(alpha=8.0, gamma=3.0, threshold=self.binary_threshold)
        
        # Focal loss for binary classification  
        self.binary_criterion = FocalLoss(alpha=1.0, gamma=3.0, pos_weight=0.2)
        
        # Smooth L1 for auxiliary targets
        self.smooth_l1 = nn.SmoothL1Loss()
        
        # Enhanced temporal consistency
        self.temporal_loss = EnhancedTemporalConsistencyLoss(lambda_smooth=0.15)
        
        # NEW: Variance regularization to encourage dynamic range usage
        self.variance_regularizer = VarianceRegularizationLoss(lambda_var=0.02, target_std=0.15)
        
    def forward(self, predictions: dict, targets: dict) -> dict:
        """Enhanced loss computation with variance regularization."""
        
        # Main proximity loss - enhanced focal regression
        proximity_loss = self.focal_regression(predictions['proximity_score'], targets['proximity_score'])
        
        # Auxiliary binary classifier loss
        binary_loss = self.binary_criterion(predictions['close_to_min_logits'], targets['close_to_min_labels'])
        
        # Auxiliary regression losses
        price_delta_loss = self.smooth_l1(predictions['price_delta'], targets['price_delta'])
        drawdown_loss = self.smooth_l1(predictions['drawdown_risk'], targets['drawdown_risk'])
        
        # Enhanced temporal consistency with price context
        temporal_loss = self.temporal_loss(predictions['proximity_score'], targets.get('price_delta'))
        
        # NEW: Variance regularization to force dynamic range usage
        variance_loss = self.variance_regularizer(predictions['proximity_score'])
        
        # Combined loss with variance regularization
        total_loss = (self.proximity_weight * proximity_loss + 
                     self.binary_weight * binary_loss +
                     self.price_delta_weight * price_delta_loss +
                     self.drawdown_weight * drawdown_loss +
                     self.temporal_weight * temporal_loss +
                     self.variance_weight * variance_loss)
        
        return {
            'total_loss': total_loss,
            'proximity_loss': proximity_loss,
            'binary_loss': binary_loss,
            'price_delta_loss': price_delta_loss,
            'drawdown_loss': drawdown_loss,
            'temporal_loss': temporal_loss,
            'variance_loss': variance_loss
        }

def collate_batch(batch):
    """Custom collate function for enhanced batching."""
    features = torch.stack([item['features'] for item in batch])
    proximity_scores = torch.cat([item['proximity_score'] for item in batch])
    original_proximity_scores = torch.cat([item['original_proximity_score'] for item in batch])
    close_to_min_labels = torch.cat([item['close_to_min_label'] for item in batch])
    price_deltas = torch.cat([item['price_delta'] for item in batch])
    drawdown_risks = torch.cat([item['drawdown_risk'] for item in batch])
    lifecycle_positions = torch.cat([item['lifecycle_position'] for item in batch])
    trade_keys = [item['trade_key'] for item in batch]
    
    return {
        'features': features,
        'targets': {
            'proximity_score': proximity_scores,
            'original_proximity_score': original_proximity_scores,
            'close_to_min_labels': close_to_min_labels,
            'price_delta': price_deltas,
            'drawdown_risk': drawdown_risks
        },
        'trade_keys': trade_keys,
        'lifecycle_positions': lifecycle_positions
    }

def create_calibration_analysis(epoch: int, val_proximity_scores: np.ndarray, 
                               val_proximity_targets: np.ndarray, calibrator: ProximityCalibrator,
                               output_dir: str):
    """Create calibration-specific analysis charts."""
    
    fig_dir = os.path.join(output_dir, f"epoch_{epoch}_calibration")
    os.makedirs(fig_dir, exist_ok=True)
    
    plt.figure(figsize=(15, 5))
    
    # Before calibration
    plt.subplot(1, 3, 1)
    plt.scatter(val_proximity_targets, val_proximity_scores, alpha=0.5, s=1, label='Raw')
    plt.plot([0, 1], [0, 1], 'r--', label='Perfect')
    plt.xlabel('True Proximity')
    plt.ylabel('Predicted Proximity')
    plt.title('Before Calibration')
    plt.legend()
    
    # After calibration
    plt.subplot(1, 3, 2)
    calibrated_scores = calibrator.transform(val_proximity_scores)
    plt.scatter(val_proximity_targets, calibrated_scores, alpha=0.5, s=1, label='Calibrated', color='orange')
    plt.plot([0, 1], [0, 1], 'r--', label='Perfect')
    plt.xlabel('True Proximity')
    plt.ylabel('Calibrated Proximity')
    plt.title('After Calibration')
    plt.legend()
    
    # Distribution comparison
    plt.subplot(1, 3, 3)
    plt.hist(val_proximity_scores, bins=50, alpha=0.5, label='Raw', density=True)
    plt.hist(calibrated_scores, bins=50, alpha=0.5, label='Calibrated', density=True)
    plt.hist(val_proximity_targets, bins=50, alpha=0.5, label='True', density=True)
    plt.xlabel('Proximity Score')
    plt.ylabel('Density')
    plt.title('Score Distributions')
    plt.legend()
    plt.yscale('log')
    
    plt.tight_layout()
    plt.savefig(os.path.join(fig_dir, 'calibration_analysis.png'), dpi=150, bbox_inches='tight')
    plt.close()
    
    # Detailed calibration metrics
    plt.figure(figsize=(12, 4))
    
    # Calibration curve
    plt.subplot(1, 3, 1)
    # Bin predictions and compute mean target in each bin
    n_bins = 10
    bin_boundaries = np.linspace(0, max(val_proximity_scores.max(), calibrated_scores.max()), n_bins + 1)
    bin_lowers = bin_boundaries[:-1]
    bin_uppers = bin_boundaries[1:]
    
    raw_calibration = []
    calibrated_calibration = []
    bin_centers = []
    
    for bin_lower, bin_upper in zip(bin_lowers, bin_uppers):
        bin_center = (bin_lower + bin_upper) / 2
        bin_centers.append(bin_center)
        
        # Raw predictions
        in_bin = (val_proximity_scores >= bin_lower) & (val_proximity_scores < bin_upper)
        if np.sum(in_bin) > 0:
            raw_calibration.append(np.mean(val_proximity_targets[in_bin]))
        else:
            raw_calibration.append(bin_center)
        
        # Calibrated predictions
        in_bin_cal = (calibrated_scores >= bin_lower) & (calibrated_scores < bin_upper)
        if np.sum(in_bin_cal) > 0:
            calibrated_calibration.append(np.mean(val_proximity_targets[in_bin_cal]))
        else:
            calibrated_calibration.append(bin_center)
    
    plt.plot(bin_centers, raw_calibration, 'o-', label='Raw', alpha=0.7)
    plt.plot(bin_centers, calibrated_calibration, 's-', label='Calibrated', alpha=0.7)
    plt.plot([0, 1], [0, 1], 'r--', label='Perfect Calibration')
    plt.xlabel('Mean Predicted Proximity')
    plt.ylabel('Mean True Proximity')
    plt.title('Calibration Curve')
    plt.legend()
    plt.grid(True, alpha=0.3)
    
    # Dynamic range comparison
    plt.subplot(1, 3, 2)
    metrics = ['Mean', 'Std', 'Max', '95th percentile']
    raw_metrics = [np.mean(val_proximity_scores), np.std(val_proximity_scores), 
                   np.max(val_proximity_scores), np.percentile(val_proximity_scores, 95)]
    cal_metrics = [np.mean(calibrated_scores), np.std(calibrated_scores),
                   np.max(calibrated_scores), np.percentile(calibrated_scores, 95)]
    true_metrics = [np.mean(val_proximity_targets), np.std(val_proximity_targets),
                    np.max(val_proximity_targets), np.percentile(val_proximity_targets, 95)]
    
    x = np.arange(len(metrics))
    width = 0.25
    
    plt.bar(x - width, raw_metrics, width, label='Raw', alpha=0.7)
    plt.bar(x, cal_metrics, width, label='Calibrated', alpha=0.7)
    plt.bar(x + width, true_metrics, width, label='True', alpha=0.7)
    plt.xlabel('Metric')
    plt.ylabel('Value')
    plt.title('Dynamic Range Comparison')
    plt.xticks(x, metrics, rotation=45)
    plt.legend()
    
    # Error reduction
    plt.subplot(1, 3, 3)
    raw_mae = np.mean(np.abs(val_proximity_scores - val_proximity_targets))
    cal_mae = np.mean(np.abs(calibrated_scores - val_proximity_targets))
    
    improvement = (raw_mae - cal_mae) / raw_mae * 100
    
    plt.bar(['Raw MAE', 'Calibrated MAE'], [raw_mae, cal_mae], alpha=0.7)
    plt.ylabel('Mean Absolute Error')
    plt.title(f'Error Reduction\n{improvement:.1f}% improvement')
    
    plt.tight_layout()
    plt.savefig(os.path.join(fig_dir, 'calibration_metrics.png'), dpi=150, bbox_inches='tight')
    plt.close()
    
    print(f"📊 Calibration analysis saved to: {fig_dir}")
    return calibrated_scores

def train_enhanced_calibrated_model():
    """Train with all calibration and dynamic range enhancements."""
    
    # Configuration
    data_path = "E:/crypto-one/progressive_soft_500.jsonl"
    output_dir = "E:/crypto-one/crypto_one_ft/features/enhanced_calibrated_model"
    
    # Model hyperparameters
    seq_len = 256
    num_features = 6
    d_token = 64
    n_layers = 3
    embedding_dim = 128
    
    # Training hyperparameters
    batch_size = 32
    learning_rate = 0.002
    num_epochs = 8  # More epochs to see calibration improvements
    max_examples = 20000
    
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")
    
    # Create enhanced dataset with label rescaling
    dataset = EnhancedSoftProximityDataset(
        data_path, 
        seq_len=seq_len, 
        max_examples=max_examples,
        use_label_rescaling=True
    )
    
    # Train/val split
    train_size = int(0.8 * len(dataset))
    val_size = len(dataset) - train_size
    train_dataset, val_dataset = torch.utils.data.random_split(dataset, [train_size, val_size])
    
    # Create token-level batcher for episodic training
    token_batcher = TokenLevelBatcher([dataset.examples[i] for i in train_dataset.indices], batch_size)
    
    # Standard validation loader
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
    
    # Enhanced loss functions with variance regularization
    enhanced_loss = EnhancedSoftProximityLoss(
        proximity_weight=1.0,
        binary_weight=0.8,
        price_delta_weight=0.3,
        drawdown_weight=0.3,
        temporal_weight=0.15,
        variance_weight=0.05,  # NEW: variance regularization
        binary_threshold=0.05
    )
    
    from models.ft_transformer_buy_soft import ImprovedContrastiveLoss
    contrastive_loss = ImprovedContrastiveLoss(temperature=0.5, margin=1.0)
    
    # Optimizer with learning rate scheduling
    optimizer = optim.AdamW(model.parameters(), lr=learning_rate, weight_decay=0.01)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=num_epochs, eta_min=0.0001)
    
    # Initialize calibrator
    calibrator = ProximityCalibrator(method='platt')
    
    # Training loop with token-level episodic training
    best_val_loss = float('inf')
    
    for epoch in range(num_epochs):
        print(f"\n{'='*60}")
        print(f"EPOCH {epoch+1}/{num_epochs} - ENHANCED CALIBRATED TRAINING")
        print(f"{'='*60}")
        
        # Training with token-level batching
        model.train()
        train_losses = []
        variance_losses = []
        
        # Get token-specific batches for this epoch
        token_batches = token_batcher.create_token_batches(epoch)
        
        for batch_idx, token_batch_info in enumerate(token_batches):
            if batch_idx > 300:  # Limit for manageable training time
                break
                
            # Extract examples for this token-specific batch
            batch_examples = [dataset.examples[i] for i in token_batch_info['indices']]
            
            # Create batch tensors manually
            features = torch.stack([torch.FloatTensor(ex['features']) for ex in batch_examples]).to(device)
            proximity_scores = torch.FloatTensor([ex.get('rescaled_proximity_score', ex['proximity_score']) for ex in batch_examples]).to(device)
            close_to_min_labels = torch.LongTensor([1 if ex.get('rescaled_proximity_score', ex['proximity_score']) >= 0.05 else 0 for ex in batch_examples]).to(device)
            price_deltas = torch.FloatTensor([ex['price_delta'] for ex in batch_examples]).to(device)
            drawdown_risks = torch.FloatTensor([ex['drawdown_risk'] for ex in batch_examples]).to(device)
            lifecycle_positions = torch.FloatTensor([ex['lifecycle_position'] for ex in batch_examples]).to(device)
            trade_keys = [ex['trade_key'] for ex in batch_examples]
            
            targets = {
                'proximity_score': proximity_scores,
                'close_to_min_labels': close_to_min_labels,
                'price_delta': price_deltas,
                'drawdown_risk': drawdown_risks
            }
            
            optimizer.zero_grad()
            
            # Forward pass
            predictions, embeddings = model(features, return_embedding=True)
            
            # Compute enhanced losses
            loss_dict = enhanced_loss(predictions, targets)
            contrastive_loss_val = contrastive_loss(embeddings, trade_keys, lifecycle_positions)
            
            # Combined loss with contrastive learning
            total_loss = loss_dict['total_loss'] + 0.1 * contrastive_loss_val
            
            # Backward pass
            total_loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()
            
            train_losses.append(total_loss.item())
            variance_losses.append(loss_dict['variance_loss'].item())
            
            if batch_idx % 25 == 0:
                print(f"Epoch {epoch+1}, Batch {batch_idx} (Token: {token_batch_info['token'][:8]}...): "
                      f"Total={total_loss.item():.4f}, "
                      f"Prox={loss_dict['proximity_loss'].item():.4f}, "
                      f"Var={loss_dict['variance_loss'].item():.4f}, "
                      f"Binary={loss_dict['binary_loss'].item():.4f}")
        
        # Validation with calibration
        model.eval()
        val_losses = []
        val_proximity_scores = []
        val_proximity_targets = []
        val_original_targets = []  # For calibration fitting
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
                loss_dict = enhanced_loss(predictions, targets)
                contrastive_loss_val = contrastive_loss(embeddings, trade_keys, lifecycle_positions)
                total_loss = loss_dict['total_loss'] + 0.1 * contrastive_loss_val
                
                val_losses.append(total_loss.item())
                val_proximity_scores.extend(predictions['proximity_score'].cpu().numpy())
                val_proximity_targets.extend(targets['proximity_score'].cpu().numpy())
                val_original_targets.extend(targets['original_proximity_score'].cpu().numpy())
                
                # Binary classifier predictions
                binary_probs = torch.softmax(predictions['close_to_min_logits'], dim=1)
                binary_preds = torch.argmax(binary_probs, dim=1)
                val_binary_preds.extend(binary_preds.cpu().numpy())
                val_binary_targets.extend(targets['close_to_min_labels'].cpu().numpy())
        
        # Convert to numpy arrays
        val_proximity_scores = np.array(val_proximity_scores)
        val_proximity_targets = np.array(val_proximity_targets)  # These are rescaled
        val_original_targets = np.array(val_original_targets)  # Original scale
        
        # Fit and apply calibration
        try:
            calibrator.fit(val_proximity_scores, val_original_targets)  # Calibrate to original scale
            calibrated_scores = create_calibration_analysis(
                epoch+1, val_proximity_scores, val_original_targets, calibrator, output_dir
            )
        except Exception as e:
            print(f"Warning: Calibration failed: {e}")
            calibrated_scores = val_proximity_scores
        
        # Compute metrics
        avg_train_loss = np.mean(train_losses)
        avg_val_loss = np.mean(val_losses)
        avg_variance_loss = np.mean(variance_losses)
        
        # Original scale metrics for interpretability
        proximity_mae_original = np.mean(np.abs(val_proximity_scores - val_original_targets))
        calibrated_mae = np.mean(np.abs(calibrated_scores - val_original_targets))
        binary_accuracy = np.mean(np.array(val_binary_preds) == np.array(val_binary_targets))
        
        # Dynamic range analysis
        pred_std = np.std(val_proximity_scores)
        pred_max = np.max(val_proximity_scores)
        cal_std = np.std(calibrated_scores)
        cal_max = np.max(calibrated_scores)
        
        print(f"\nEpoch {epoch+1}/{num_epochs} Summary:")
        print(f"  Train Loss: {avg_train_loss:.4f}")
        print(f"  Val Loss: {avg_val_loss:.4f}")
        print(f"  Variance Loss: {avg_variance_loss:.6f}")
        print(f"  Binary Accuracy (>=0.05): {binary_accuracy:.3f}")
        
        print(f"  Original Scale Metrics:")
        print(f"    Raw MAE: {proximity_mae_original:.6f}")
        print(f"    Calibrated MAE: {calibrated_mae:.6f} ({((proximity_mae_original-calibrated_mae)/proximity_mae_original*100):.1f}% improvement)")
        
        print(f"  Dynamic Range Analysis:")
        print(f"    Raw: std={pred_std:.6f}, max={pred_max:.6f}")
        print(f"    Calibrated: std={cal_std:.6f}, max={cal_max:.6f}")
        
        # Check if model is learning to use more dynamic range
        if pred_std > 0.005:
            print(f"    ✅ Model using reasonable dynamic range")
        else:
            print(f"    ⚠ Model predictions still too uniform")
        
        # Update learning rate
        scheduler.step()
        
        # Save best model
        if avg_val_loss < best_val_loss:
            best_val_loss = avg_val_loss
            os.makedirs(output_dir, exist_ok=True)
            torch.save(model.state_dict(), os.path.join(output_dir, "best_model.pt"))
            
            # Save calibrator with best model
            calibrator.save(os.path.join(output_dir, "calibrator.pkl"))
            
            print(f"    🎯 New best model saved! Val Loss: {best_val_loss:.4f}")
        
        print("-" * 60)
    
    print(f"\n{'='*60}")
    print(f"TRAINING COMPLETED!")
    print(f"Best validation loss: {best_val_loss:.4f}")
    print(f"Model and calibrator saved to: {output_dir}")
    print(f"{'='*60}")
    
    return model, calibrator

if __name__ == "__main__":
    model, calibrator = train_enhanced_calibrated_model()