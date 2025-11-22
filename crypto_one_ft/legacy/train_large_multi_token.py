#!/usr/bin/env python3
"""
Large capacity model training with multi-token data and raw outputs.
Uses enhanced architecture with strong variance enforcement and no in-training calibration.
"""

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, Dataset
import json
import os
from collections import defaultdict
from models.ft_transformer_buy_large import LargeSoftProximityFTBuyModel, RawProximityLoss, create_large_proximity_model
from models.calibration_utils import ProximityCalibrator, TokenLevelBatcher
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import precision_recall_curve, auc, mean_absolute_error
from datetime import datetime

class MultiTokenProximityDataset(Dataset):
    """Dataset for multi-token proximity training with label rescaling."""
    
    def __init__(self, jsonl_path: str, seq_len: int = 256, max_examples: int = None, 
                 rescale_positives: bool = True):
        self.seq_len = seq_len
        self.examples = []
        self.rescale_positives = rescale_positives
        
        print(f"Loading multi-token proximity data from {jsonl_path}...")
        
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
                    
                    # RESCALE POSITIVES to wider range [0.2, 1.0] for stronger gradients
                    if rescale_positives and proximity_score > 0.05:
                        # Map (0.05, 1.0) -> (0.2, 1.0)
                        proximity_score = 0.2 + (proximity_score - 0.05) * (0.8 / 0.95)
                    
                    price_delta = float(data['price_delta'])
                    drawdown_risk = float(data['drawdown_risk'])
                    lifecycle_position = float(data['lifecycle_position'])
                    trade_key = data['trade_key']
                    current_price = float(data['current_price'])
                    
                    self.examples.append({
                        'features': features,
                        'proximity_score': proximity_score,
                        'original_proximity': float(data['proximity_score']),  # Keep original
                        'price_delta': price_delta, 
                        'drawdown_risk': drawdown_risk,
                        'lifecycle_position': lifecycle_position,
                        'trade_key': trade_key,
                        'current_price': current_price
                    })
                    
                if (i + 1) % 100000 == 0:
                    print(f"Loaded {i + 1} examples...")
        
        print(f"Loaded {len(self.examples)} total examples")
        
        # Analyze label distribution after rescaling
        proximity_scores = [ex['proximity_score'] for ex in self.examples]
        original_scores = [ex['original_proximity'] for ex in self.examples]
        close_to_min_labels = [1 if score >= 0.2 else 0 for score in proximity_scores]  # Adjusted threshold
        
        print(f"Multi-token proximity score stats:")
        print(f"  Mean: {np.mean(proximity_scores):.6f}")
        print(f"  Std: {np.std(proximity_scores):.6f}") 
        print(f"  Min: {np.min(proximity_scores):.6f}")
        print(f"  Max: {np.max(proximity_scores):.6f}")
        print(f"  High proximity (>0.5): {np.sum(np.array(proximity_scores) > 0.5)} ({100*np.mean(np.array(proximity_scores) > 0.5):.2f}%)")
        print(f"  Medium proximity (0.05-0.5): {np.sum((np.array(proximity_scores) > 0.05) & (np.array(proximity_scores) <= 0.5))} ({100*np.mean((np.array(proximity_scores) > 0.05) & (np.array(proximity_scores) <= 0.5)):.2f}%)")
        
        print(f"Binary close-to-min stats (threshold >=0.05):")
        print(f"  Close (>=0.05): {np.sum(close_to_min_labels)} ({100*np.mean(close_to_min_labels):.2f}%)")
        print(f"  Far (<0.05): {len(close_to_min_labels) - np.sum(close_to_min_labels)} ({100*(1-np.mean(close_to_min_labels)):.2f}%)")
        
        # Analyze token diversity
        token_counts = defaultdict(int)
        for ex in self.examples:
            token = ex['trade_key'].split('|')[1]
            token_counts[token] += 1
        
        print(f"Token diversity analysis:")
        print(f"  Unique tokens: {len(token_counts)}")
        sorted_tokens = sorted(token_counts.items(), key=lambda x: x[1], reverse=True)
        for i, (token, count) in enumerate(sorted_tokens[:10]):
            print(f"  {i+1}. {token[:8]}: {count} examples ({100*count/len(self.examples):.1f}%)")
        
    def __len__(self):
        return len(self.examples)
    
    def __getitem__(self, idx):
        example = self.examples[idx]
        
        proximity_score = example['proximity_score']
        close_to_min_label = 1 if proximity_score >= 0.2 else 0  # Adjusted for rescaled labels
        
        return {
            'features': torch.FloatTensor(example['features']),
            'proximity_score': torch.FloatTensor([proximity_score]),
            'close_to_min_label': torch.LongTensor([close_to_min_label]),
            'price_delta': torch.FloatTensor([example['price_delta']]),
            'drawdown_risk': torch.FloatTensor([example['drawdown_risk']]),
            'lifecycle_position': torch.FloatTensor([example['lifecycle_position']]),
            'trade_key': example['trade_key']
        }

def collate_batch(batch):
    """Custom collate function."""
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

class BalancedTokenBatcher:
    """Creates balanced batches with mix of positive and negative samples per token."""
    
    def __init__(self, examples: list, batch_size: int = 32, positive_threshold: float = 0.2):
        self.examples = examples
        self.batch_size = batch_size
        self.positive_threshold = positive_threshold
        
        # Group examples by token and positivity
        self.token_positives = defaultdict(list)
        self.token_negatives = defaultdict(list)
        
        for i, example in enumerate(examples):
            trade_key = example['trade_key']
            token = trade_key.split('|')[1]
            
            if example['proximity_score'] >= positive_threshold:
                self.token_positives[token].append(i)
            else:
                self.token_negatives[token].append(i)
        
        print(f"Balanced Batcher created:")
        print(f"  Tokens: {len(self.token_positives)} with positives, {len(self.token_negatives)} total")
        
        # Print token stats
        for token in list(self.token_positives.keys())[:5]:
            pos_count = len(self.token_positives[token])
            neg_count = len(self.token_negatives[token])
            print(f"  Token {token[:8]}: {pos_count} pos, {neg_count} neg")
    
    def create_balanced_batches(self, epoch: int):
        """Create batches with balanced positive/negative samples."""
        np.random.seed(epoch)
        
        batches = []
        
        for token in self.token_positives.keys():
            pos_indices = self.token_positives[token].copy()
            neg_indices = self.token_negatives[token].copy()
            
            if len(pos_indices) == 0 or len(neg_indices) == 0:
                continue  # Skip if no diversity
            
            np.random.shuffle(pos_indices)
            np.random.shuffle(neg_indices)
            
            # Create balanced batches - aim for 25% positive, 75% negative
            pos_per_batch = max(1, self.batch_size // 4)
            neg_per_batch = self.batch_size - pos_per_batch
            
            # Oversample positives if needed
            while len(pos_indices) < pos_per_batch * 2:  # Ensure at least 2 batches worth
                pos_indices.extend(self.token_positives[token].copy())
                np.random.shuffle(pos_indices)
            
            # Create batches
            max_batches = min(len(pos_indices) // pos_per_batch, len(neg_indices) // neg_per_batch)
            
            for i in range(max_batches):
                batch_pos = pos_indices[i*pos_per_batch:(i+1)*pos_per_batch]
                batch_neg = neg_indices[i*neg_per_batch:(i+1)*neg_per_batch]
                
                batch_indices = batch_pos + batch_neg
                np.random.shuffle(batch_indices)
                
                if len(batch_indices) >= 8:  # Minimum batch size
                    batches.append({
                        'token': token,
                        'indices': batch_indices,
                        'size': len(batch_indices),
                        'n_positives': len(batch_pos),
                        'n_negatives': len(batch_neg)
                    })
        
        np.random.shuffle(batches)
        print(f"Created {len(batches)} balanced batches for epoch {epoch}")
        return batches

def create_validation_analysis(epoch: int, val_raw_preds: np.ndarray, 
                              val_targets: np.ndarray, output_dir: str):
    """Create validation analysis charts."""
    
    fig_dir = os.path.join(output_dir, f"epoch_{epoch}_validation")
    os.makedirs(fig_dir, exist_ok=True)
    
    plt.figure(figsize=(15, 10))
    
    # 1. Predictions vs targets
    plt.subplot(2, 3, 1)
    plt.scatter(val_targets, val_raw_preds, alpha=0.3, s=1)
    plt.plot([0, 1], [0, 1], 'r--', label='Perfect')
    plt.xlabel('True Proximity')
    plt.ylabel('Raw Predictions')
    plt.title('Raw Predictions vs Truth')
    plt.legend()
    
    # 2. Distribution comparison
    plt.subplot(2, 3, 2)
    plt.hist(val_targets, bins=50, alpha=0.6, label='True', density=True)
    plt.hist(val_raw_preds, bins=50, alpha=0.6, label='Predicted', density=True)
    plt.xlabel('Proximity Score')
    plt.ylabel('Density')
    plt.title('Score Distributions')
    plt.legend()
    plt.yscale('log')
    
    # 3. High-value focus
    plt.subplot(2, 3, 3)
    high_mask = val_targets >= 0.05
    if np.sum(high_mask) > 0:
        plt.scatter(val_targets[high_mask], val_raw_preds[high_mask], alpha=0.6, s=2)
        plt.plot([0, 1], [0, 1], 'r--')
        plt.xlabel('True Proximity (>0.05)')
        plt.ylabel('Raw Predictions')
        plt.title('High-Value Predictions Focus')
    
    # 4. Dynamic range analysis
    plt.subplot(2, 3, 4)
    metrics = ['Mean', 'Std', 'Max', '95th pct']
    true_metrics = [np.mean(val_targets), np.std(val_targets),
                    np.max(val_targets), np.percentile(val_targets, 95)]
    pred_metrics = [np.mean(val_raw_preds), np.std(val_raw_preds),
                    np.max(val_raw_preds), np.percentile(val_raw_preds, 95)]
    
    x = np.arange(len(metrics))
    width = 0.35
    
    plt.bar(x - width/2, true_metrics, width, label='True', alpha=0.7)
    plt.bar(x + width/2, pred_metrics, width, label='Predicted', alpha=0.7)
    plt.xlabel('Metric')
    plt.ylabel('Value')
    plt.title('Dynamic Range Comparison')
    plt.xticks(x, metrics)
    plt.legend()
    
    # 5. Error analysis
    plt.subplot(2, 3, 5)
    errors = val_raw_preds - val_targets
    plt.hist(errors, bins=50, alpha=0.7)
    plt.axvline(x=0, color='red', linestyle='--', alpha=0.5)
    plt.xlabel('Prediction Error')
    plt.ylabel('Count')
    plt.title('Error Distribution')
    
    # 6. Precision-recall
    plt.subplot(2, 3, 6)
    binary_targets = (val_targets >= 0.05).astype(int)
    precision, recall, _ = precision_recall_curve(binary_targets, val_raw_preds)
    pr_auc = auc(recall, precision)
    
    plt.plot(recall, precision, label=f'PR-AUC={pr_auc:.3f}')
    plt.xlabel('Recall')
    plt.ylabel('Precision')
    plt.title('Precision-Recall Curve')
    plt.legend()
    plt.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig(os.path.join(fig_dir, 'validation_analysis.png'), dpi=150, bbox_inches='tight')
    plt.close()
    
    print(f"Validation analysis saved to: {fig_dir}")

def create_crypto_chart_analysis(model, dataset, epoch: int, output_dir: str, device, num_sequences: int = 3):
    """Create crypto chart-style visualizations showing where model decides to buy."""
    
    fig_dir = os.path.join(output_dir, f"epoch_{epoch}_crypto_charts")
    os.makedirs(fig_dir, exist_ok=True)
    
    # Group examples by trade sequence
    trade_sequences = defaultdict(list)
    for example in dataset.examples:
        trade_key = example['trade_key']
        trade_sequences[trade_key].append(example)
    
    # Filter sequences that have enough data points
    valid_sequences = {k: v for k, v in trade_sequences.items() if len(v) >= 50}
    
    if len(valid_sequences) < num_sequences:
        print(f"Warning: Only {len(valid_sequences)} sequences with enough data")
        num_sequences = len(valid_sequences)
    
    # Pick diverse sequences (different tokens)
    selected_sequences = []
    tokens_used = set()
    
    for trade_key, examples in valid_sequences.items():
        token = trade_key.split('|')[1]
        if token not in tokens_used and len(selected_sequences) < num_sequences:
            selected_sequences.append((trade_key, examples))
            tokens_used.add(token)
    
    # If we still need more, add any remaining
    for trade_key, examples in valid_sequences.items():
        if len(selected_sequences) >= num_sequences:
            break
        if trade_key not in [s[0] for s in selected_sequences]:
            selected_sequences.append((trade_key, examples))
    
    if not selected_sequences:
        print("Warning: No valid sequences found for crypto chart analysis")
        return
    
    fig, axes = plt.subplots(num_sequences, 1, figsize=(15, 4 * num_sequences))
    if num_sequences == 1:
        axes = [axes]
    
    model.eval()
    
    for idx, (trade_key, examples) in enumerate(selected_sequences):
        # Sort examples by lifecycle position to get chronological order
        examples.sort(key=lambda x: x['lifecycle_position'])
        
        # Extract prices and other data
        prices = [ex['current_price'] for ex in examples if 'current_price' in ex]
        lifecycle_positions = [ex['lifecycle_position'] for ex in examples]
        
        # If current_price not available, extract from features
        if not prices:
            prices = [ex['features'][-1][0] if len(ex['features']) > 0 and len(ex['features'][-1]) > 0 else 0 
                     for ex in examples]
        
        # Get model predictions for this sequence
        predictions = []
        proximity_scores = []
        
        with torch.no_grad():
            for example in examples:
                features_tensor = torch.FloatTensor(example['features']).unsqueeze(0).to(device)
                pred = model(features_tensor)
                raw_pred = pred['proximity_score'].item()
                sigmoid_pred = 1.0 / (1.0 + np.exp(-raw_pred))
                predictions.append(sigmoid_pred)
                proximity_scores.append(example['proximity_score'])
        
        # Create crypto-style chart
        ax = axes[idx]
        
        # Plot price line
        x_points = np.arange(len(prices))
        ax.plot(x_points, prices, 'b-', linewidth=1.5, label='Price', alpha=0.8)
        
        # Find buy signals (high model predictions)
        buy_threshold = 0.1  # Threshold for buy signal
        buy_signals = np.array(predictions) >= buy_threshold
        buy_indices = np.where(buy_signals)[0]
        
        # Plot buy signals as green triangles
        if len(buy_indices) > 0:
            ax.scatter(buy_indices, [prices[i] for i in buy_indices], 
                      marker='^', color='green', s=100, label='Model Buy Signal', 
                      alpha=0.8, zorder=5)
        
        # Find actual optimal points (high true proximity)
        optimal_threshold = 0.1
        optimal_signals = np.array(proximity_scores) >= optimal_threshold
        optimal_indices = np.where(optimal_signals)[0]
        
        # Plot optimal points as red stars
        if len(optimal_indices) > 0:
            ax.scatter(optimal_indices, [prices[i] for i in optimal_indices],
                      marker='*', color='red', s=150, label='True Optimal', 
                      alpha=0.8, zorder=6)
        
        # Add prediction heatmap background
        prediction_normalized = np.array(predictions) / max(np.max(predictions), 0.001)
        for i in range(len(x_points)-1):
            intensity = prediction_normalized[i]
            ax.axvspan(x_points[i], x_points[i+1], alpha=intensity*0.3, color='yellow')
        
        # Format chart
        token = trade_key.split('|')[1][:8]
        ax.set_title(f'Token {token} - Price Chart with Buy Signals\n'
                    f'({len(buy_indices)} model buys, {len(optimal_indices)} optimal points)', 
                    fontsize=12, fontweight='bold')
        ax.set_xlabel('Time Steps')
        ax.set_ylabel('Price')
        ax.legend(loc='upper left')
        ax.grid(True, alpha=0.3)
        
        # Add statistics text box
        stats_text = f"""Model Stats:
Max Pred: {np.max(predictions):.3f}
Avg Pred: {np.mean(predictions):.3f}
Buy Signals: {len(buy_indices)}
True Optimal: {len(optimal_indices)}"""
        
        ax.text(0.02, 0.98, stats_text, transform=ax.transAxes, 
               verticalalignment='top', bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.8),
               fontsize=9)
        
        # Format y-axis for crypto prices
        ax.ticklabel_format(style='scientific', axis='y', scilimits=(0,0))
    
    plt.tight_layout()
    plt.savefig(os.path.join(fig_dir, 'crypto_chart_analysis.png'), dpi=150, bbox_inches='tight')
    plt.close()
    
    print(f"Crypto chart analysis saved to: {fig_dir}")
    
    # Print summary
    print(f"Crypto Chart Analysis Summary:")
    for idx, (trade_key, examples) in enumerate(selected_sequences):
        token = trade_key.split('|')[1][:8]
        with torch.no_grad():
            predictions = []
            for example in examples:
                features_tensor = torch.FloatTensor(example['features']).unsqueeze(0).to(device)
                pred = model(features_tensor)
                raw_pred = pred['proximity_score'].item()
                sigmoid_pred = 1.0 / (1.0 + np.exp(-raw_pred))
                predictions.append(sigmoid_pred)
        
        buy_signals = np.sum(np.array(predictions) >= 0.1)
        print(f"  {idx+1}. Token {token}: {len(examples)} points, {buy_signals} buy signals")

class WeightedMSELoss(nn.Module):
    """Weighted MSE loss with 20x emphasis on positives."""
    
    def __init__(self, positive_weight: float = 20.0, positive_threshold: float = 0.2):
        super().__init__()
        self.positive_weight = positive_weight
        self.positive_threshold = positive_threshold
    
    def forward(self, predictions: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        # Create weights - 20x for positives, 1x for negatives
        weights = torch.where(targets >= self.positive_threshold, 
                            self.positive_weight, 
                            1.0)
        
        # Weighted MSE
        mse = (predictions - targets) ** 2
        weighted_mse = mse * weights
        
        return weighted_mse.mean()

class StrongVarianceRegularizer(nn.Module):
    """Strong variance regularizer to prevent collapse per token batch."""
    
    def __init__(self, target_variance: float = 0.01, lambda_var: float = 0.5):
        super().__init__()
        self.target_variance = target_variance
        self.lambda_var = lambda_var
    
    def forward(self, predictions: torch.Tensor) -> torch.Tensor:
        if len(predictions) <= 1:
            return torch.tensor(0.0, device=predictions.device)
        
        pred_var = torch.var(predictions)
        
        # Strong penalty if variance is below target
        variance_penalty = torch.relu(self.target_variance - pred_var) ** 2
        
        return self.lambda_var * variance_penalty

class ImbalanceAwareLoss(nn.Module):
    """Loss function designed for extreme imbalance with variance enforcement."""
    
    def __init__(self, positive_weight: float = 20.0, variance_weight: float = 0.5,
                 positive_threshold: float = 0.2):
        super().__init__()
        self.positive_weight = positive_weight
        self.variance_weight = variance_weight
        self.positive_threshold = positive_threshold
        
        # Main proximity loss - weighted MSE
        self.proximity_loss = WeightedMSELoss(positive_weight, positive_threshold)
        
        # Binary classification with class weights  
        self.positive_weight_tensor = positive_weight  # Store as scalar for later device transfer
        self.binary_loss = nn.BCEWithLogitsLoss()
        
        # Auxiliary losses
        self.smooth_l1 = nn.SmoothL1Loss()
        
        # STRONG variance regularization to prevent collapse
        self.variance_regularizer = StrongVarianceRegularizer(
            target_variance=0.01, 
            lambda_var=variance_weight
        )
    
    def forward(self, predictions: dict, targets: dict) -> dict:
        """
        Enhanced loss with extreme imbalance handling.
        
        predictions: {
            'proximity_score': [B] - RAW predictions (NO sigmoid during training)
            'close_to_min_logits': [B, 2],
            'price_delta': [B], 
            'drawdown_risk': [B]
        }
        """
        
        # Main proximity loss - weighted MSE on RAW predictions
        proximity_loss = self.proximity_loss(predictions['proximity_score'], targets['proximity_score'])
        
        # Binary classifier loss with class weights
        binary_targets = (targets['proximity_score'] >= self.positive_threshold).float()
        binary_targets = binary_targets.to(predictions['close_to_min_logits'].device)  # Fix device mismatch
        
        # Create pos_weight on the correct device
        pos_weight = torch.tensor([self.positive_weight_tensor], device=predictions['close_to_min_logits'].device)
        binary_loss_fn = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
        binary_loss = binary_loss_fn(predictions['close_to_min_logits'][:, 1], binary_targets)
        
        # Auxiliary regression losses
        price_delta_loss = self.smooth_l1(predictions['price_delta'], targets['price_delta'])
        drawdown_loss = self.smooth_l1(predictions['drawdown_risk'], targets['drawdown_risk'])
        
        # STRONG variance regularization on RAW predictions
        variance_loss = self.variance_regularizer(predictions['proximity_score'])
        
        # Combined loss
        total_loss = (proximity_loss + 
                     0.8 * binary_loss +
                     0.3 * price_delta_loss +
                     0.3 * drawdown_loss +
                     self.variance_weight * variance_loss)
        
        return {
            'total_loss': total_loss,
            'proximity_loss': proximity_loss,
            'binary_loss': binary_loss,
            'price_delta_loss': price_delta_loss,
            'drawdown_loss': drawdown_loss,
            'variance_loss': variance_loss
        }

def train_large_multi_token_model():
    """Train large capacity model with multi-token data."""
    
    # Configuration
    data_path = "E:/crypto-one/bottom_period_buy_signals_v2.jsonl"
    output_dir = "E:/crypto-one/crypto_one_ft/features/large_multi_token_model"
    
    # Model hyperparameters - LARGE CAPACITY
    seq_len = 256
    num_features = 6  # price, price_delta_pct, price_velocity_3s, price_accel, liquidity, drawdown_5s
    d_token = 256  # Large token dimension
    n_layers = 4   # More layers
    embedding_dim = 256  # Large embedding
    
    # Training hyperparameters
    batch_size = 16  # Smaller batch for large model
    learning_rate = 0.001  # Conservative learning rate
    num_epochs = 6
    max_examples = 50000  # Manageable subset for initial training
    
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")
    
    # Create multi-token dataset with label rescaling
    dataset = MultiTokenProximityDataset(
        data_path, 
        seq_len=seq_len, 
        max_examples=max_examples,
        rescale_positives=True  # Rescale positives to [0.2, 1.0] range
    )
    
    # Train/val split
    train_size = int(0.8 * len(dataset))
    val_size = len(dataset) - train_size
    train_dataset, val_dataset = torch.utils.data.random_split(dataset, [train_size, val_size])
    
    # Standard validation loader
    val_loader = DataLoader(val_dataset, batch_size=batch_size*2, shuffle=False, 
                           collate_fn=collate_batch, num_workers=0)
    
    print(f"Train examples: {train_size}, Validation examples: {val_size}")
    
    # Create LARGE capacity model
    model = create_large_proximity_model(
        num_features=num_features,
        d_token=d_token,
        seq_len=seq_len,
        n_layers=n_layers
    ).to(device)
    
    # IMBALANCE-AWARE loss with 20x positive weighting and strong variance enforcement
    imbalance_loss = ImbalanceAwareLoss(
        positive_weight=20.0,  # 20x emphasis on positives
        variance_weight=0.5,   # Strong variance enforcement
        positive_threshold=0.2  # Adjusted for rescaled labels
    )
    
    # Optimizer with weight decay
    optimizer = optim.AdamW(model.parameters(), lr=learning_rate, weight_decay=0.01)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=num_epochs, eta_min=0.0001)
    
    # Initialize calibrator for post-hoc calibration
    calibrator = ProximityCalibrator(method='platt')
    
    # Training loop
    best_val_loss = float('inf')
    
    for epoch in range(num_epochs):
        print(f"\n{'='*60}")
        print(f"EPOCH {epoch+1}/{num_epochs} - LARGE MULTI-TOKEN TRAINING")
        print(f"{'='*60}")
        
        # Create BALANCED token-level batcher for this epoch
        balanced_batcher = BalancedTokenBatcher(
            [dataset.examples[i] for i in train_dataset.indices], 
            batch_size, 
            positive_threshold=0.2  # Adjusted for rescaled labels
        )
        balanced_batches = balanced_batcher.create_balanced_batches(epoch)
        
        # Training with token-level batching
        model.train()
        train_losses = []
        variance_losses = []
        
        for batch_idx, batch_info in enumerate(balanced_batches):
            if batch_idx > 200:  # Limit for manageable training time
                break
                
            # Extract examples for this BALANCED batch
            batch_examples = [dataset.examples[i] for i in batch_info['indices']]
            
            # Create batch tensors manually
            features = torch.stack([torch.FloatTensor(ex['features']) for ex in batch_examples]).to(device)
            proximity_scores = torch.FloatTensor([ex['proximity_score'] for ex in batch_examples]).to(device)
            close_to_min_labels = torch.LongTensor([1 if ex['proximity_score'] >= 0.2 else 0 for ex in batch_examples]).to(device)
            price_deltas = torch.FloatTensor([ex['price_delta'] for ex in batch_examples]).to(device)
            drawdown_risks = torch.FloatTensor([ex['drawdown_risk'] for ex in batch_examples]).to(device)
            
            targets = {
                'proximity_score': proximity_scores,
                'close_to_min_labels': close_to_min_labels,
                'price_delta': price_deltas,
                'drawdown_risk': drawdown_risks
            }
            
            optimizer.zero_grad()
            
            # Forward pass with RAW outputs (NO SIGMOID)
            predictions = model(features)
            
            # Compute IMBALANCE-AWARE losses with 20x positive weighting
            loss_dict = imbalance_loss(predictions, targets)
            total_loss = loss_dict['total_loss']
            
            # Backward pass
            total_loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()
            
            train_losses.append(total_loss.item())
            variance_losses.append(loss_dict['variance_loss'].item())
            
            if batch_idx % 20 == 0:
                print(f"Epoch {epoch+1}, Batch {batch_idx} (Token: {batch_info['token'][:8]}..., "
                      f"Pos/Neg: {batch_info['n_positives']}/{batch_info['n_negatives']}): "
                      f"Total={total_loss.item():.4f}, "
                      f"Prox={loss_dict['proximity_loss'].item():.4f}, "
                      f"Var={loss_dict['variance_loss'].item():.4f}, "
                      f"Binary={loss_dict['binary_loss'].item():.4f}")
        
        # Validation
        model.eval()
        val_losses = []
        val_raw_preds = []
        val_targets = []
        val_binary_preds = []
        val_binary_targets = []
        
        with torch.no_grad():
            for batch in val_loader:
                features = batch['features'].to(device)
                targets = {k: v.to(device) for k, v in batch['targets'].items()}
                
                predictions = model(features)
                
                # Compute imbalance-aware losses
                loss_dict = imbalance_loss(predictions, targets)
                total_loss = loss_dict['total_loss']
                
                val_losses.append(total_loss.item())
                val_raw_preds.extend(predictions['proximity_score'].cpu().numpy())
                val_targets.extend(targets['proximity_score'].cpu().numpy())
                
                # Binary classifier predictions
                binary_probs = torch.softmax(predictions['close_to_min_logits'], dim=1)
                binary_preds = torch.argmax(binary_probs, dim=1)
                val_binary_preds.extend(binary_preds.cpu().numpy())
                val_binary_targets.extend(targets['close_to_min_labels'].cpu().numpy())
        
        # Convert to numpy arrays
        val_raw_preds = np.array(val_raw_preds)
        val_targets = np.array(val_targets)
        
        # Apply sigmoid to raw predictions for analysis
        val_sigmoid_preds = 1.0 / (1.0 + np.exp(-val_raw_preds))
        
        # NO CALIBRATION DURING TRAINING - only fit at the end
        # This prevents calibration from collapsing training dynamics
        calibrated_preds = val_sigmoid_preds  # Use sigmoid of raw for analysis
        
        # Create validation analysis
        create_validation_analysis(epoch+1, val_sigmoid_preds, val_targets, output_dir)
        
        # Create crypto chart analysis
        create_crypto_chart_analysis(model, dataset, epoch+1, output_dir, device)
        
        # Compute metrics
        avg_train_loss = np.mean(train_losses)
        avg_val_loss = np.mean(val_losses)
        avg_variance_loss = np.mean(variance_losses)
        
        # Analysis metrics
        raw_mae = np.mean(np.abs(val_sigmoid_preds - val_targets))
        calibrated_mae = np.mean(np.abs(calibrated_preds - val_targets))
        binary_accuracy = np.mean(np.array(val_binary_preds) == np.array(val_binary_targets))
        
        # Dynamic range analysis
        raw_std = np.std(val_sigmoid_preds)
        raw_max = np.max(val_sigmoid_preds)
        raw_range = raw_max - np.min(val_sigmoid_preds)
        
        print(f"\nEpoch {epoch+1}/{num_epochs} Summary:")
        print(f"  Train Loss: {avg_train_loss:.4f}")
        print(f"  Val Loss: {avg_val_loss:.4f}")
        print(f"  Variance Loss: {avg_variance_loss:.6f}")
        print(f"  Binary Accuracy (>=0.05): {binary_accuracy:.3f}")
        
        print(f"  Raw Sigmoid Metrics:")
        print(f"    MAE: {raw_mae:.6f}")
        print(f"    Std: {raw_std:.6f}")
        print(f"    Max: {raw_max:.6f}")
        print(f"    Range: {raw_range:.6f}")
        
        print(f"  Calibrated Metrics:")
        print(f"    MAE: {calibrated_mae:.6f} ({((raw_mae-calibrated_mae)/raw_mae*100):.1f}% improvement)")
        
        # Check if model is using dynamic range
        if raw_std > 0.01:
            print(f"    Model using good dynamic range")
        else:
            print(f"    Model predictions still too uniform")
        
        # Update learning rate
        scheduler.step()
        
        # Save best model
        if avg_val_loss < best_val_loss:
            best_val_loss = avg_val_loss
            os.makedirs(output_dir, exist_ok=True)
            torch.save(model.state_dict(), os.path.join(output_dir, "best_large_model.pt"))
            
            # Save calibrator with best model (if fitted)
            try:
                calibrator.save(os.path.join(output_dir, "large_calibrator.pkl"))
            except ValueError:
                print("    Calibrator not fitted yet, skipping save")
            
            print(f"    New best large model saved! Val Loss: {best_val_loss:.4f}")
        
        print("-" * 60)
    
    print(f"\n{'='*60}")
    print(f"LARGE MULTI-TOKEN TRAINING COMPLETED!")
    print(f"Best validation loss: {best_val_loss:.4f}")
    
    # NOW fit calibrator on final validation set (POST-HOC CALIBRATION)
    print("Fitting post-hoc calibrator on final validation predictions...")
    model.eval()
    final_val_raw_preds = []
    final_val_targets = []
    
    with torch.no_grad():
        for batch in val_loader:
            features = batch['features'].to(device)
            targets = {k: v.to(device) for k, v in batch['targets'].items()}
            
            predictions = model(features)
            final_val_raw_preds.extend(predictions['proximity_score'].cpu().numpy())
            final_val_targets.extend(targets['proximity_score'].cpu().numpy())
    
    final_val_raw_preds = np.array(final_val_raw_preds)
    final_val_targets = np.array(final_val_targets)
    final_val_sigmoid_preds = 1.0 / (1.0 + np.exp(-final_val_raw_preds))
    
    # Fit calibrator ONLY at the end
    try:
        calibrator.fit(final_val_sigmoid_preds, final_val_targets)
        final_calibrated_preds = calibrator.transform(final_val_sigmoid_preds)
        
        # Save calibrator with final model
        calibrator.save(os.path.join(output_dir, "final_calibrator.pkl"))
        
        print(f"Post-hoc calibration completed:")
        print(f"  Raw sigmoid MAE: {np.mean(np.abs(final_val_sigmoid_preds - final_val_targets)):.6f}")
        print(f"  Calibrated MAE: {np.mean(np.abs(final_calibrated_preds - final_val_targets)):.6f}")
        
    except Exception as e:
        print(f"Warning: Final calibration failed: {e}")
    
    print(f"Model and calibrator saved to: {output_dir}")
    print(f"{'='*60}")
    
    return model, calibrator

if __name__ == "__main__":
    model, calibrator = train_large_multi_token_model()