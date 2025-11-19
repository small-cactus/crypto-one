#!/usr/bin/env python3
"""
Comprehensive trading-focused model evaluation.
Tests multiple architectures and tracks practical trading metrics:
- Timing accuracy (how close to 2.5s target)
- ROI based on actual sell timing
- Over/under prediction rates
- Trading performance metrics
"""

import os
import sys
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import json
import hashlib
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import roc_auc_score, precision_recall_curve
from sklearn.preprocessing import StandardScaler
import xgboost as xgb
import warnings
warnings.filterwarnings('ignore')

# Add project root
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

print("=" * 80)
print("COMPREHENSIVE TRADING-FOCUSED MODEL EVALUATION")
print("=" * 80)

# Load data
features_dir = "/media/server/SSD/crypto-one/crypto_one_ft/features/sell_v4"
seq_dir = os.path.join(features_dir, "sequences")

with open(os.path.join(features_dir, "meta.json")) as f:
    meta = json.load(f)

print(f"Dataset: {meta['num_sequences']:,} sequences, {meta['seq_len']} timesteps, {meta['feature_dim']} features")

# Load all validation data (no train contamination)
def load_validation_data():
    all_seq, all_y_peak, all_y_sell, all_y_roi, all_elapsed, all_trade_id = [], [], [], [], [], []
    
    shards = sorted([s[4:-4] for s in os.listdir(seq_dir) if s.startswith("seq_") and s.endswith(".npy")])
    for shard in shards:
        seq = np.load(os.path.join(seq_dir, f"seq_{shard}.npy"))
        y_peak = np.load(os.path.join(seq_dir, f"y_peak_{shard}.npy"))
        y_sell = np.load(os.path.join(seq_dir, f"y_sell_{shard}.npy"))
        y_roi = np.load(os.path.join(seq_dir, f"y_roi_{shard}.npy"))
        elapsed = np.load(os.path.join(seq_dir, f"elapsed_{shard}.npy"))
        trade_id = np.load(os.path.join(seq_dir, f"trade_id_{shard}.npy"))
        
        all_seq.append(seq)
        all_y_peak.append(y_peak)
        all_y_sell.append(y_sell)
        all_y_roi.append(y_roi)
        all_elapsed.append(elapsed)
        all_trade_id.append(trade_id)
    
    return (np.concatenate(all_seq, axis=0).astype(np.float32),
            np.concatenate(all_y_peak, axis=0).astype(np.int32),
            np.concatenate(all_y_sell, axis=0).astype(np.float32),
            np.concatenate(all_y_roi, axis=0).astype(np.float32),
            np.concatenate(all_elapsed, axis=0).astype(np.float32),
            np.concatenate(all_trade_id, axis=0))

X, y_peak, y_sell, y_roi, elapsed, trade_ids = load_validation_data()

# Create train/validation split (validation set only for evaluation)
def create_splits():
    val_mask = np.zeros(len(trade_ids), dtype=bool)
    for i, tid in enumerate(trade_ids):
        h = hashlib.md5(str(int(tid)).encode()).hexdigest()
        val_mask[i] = (int(h[:8], 16) % 5) == 0  # 20% validation
    
    return ~val_mask, val_mask

train_idx, val_idx = create_splits()

# Use only validation set for all evaluations (no train contamination)
X_train, X_val = X[train_idx], X[val_idx]
y_peak_train, y_peak_val = y_peak[train_idx], y_peak[val_idx]
y_sell_train, y_sell_val = y_sell[train_idx], y_sell[val_idx]
y_roi_train, y_roi_val = y_roi[train_idx], y_roi[val_idx]
elapsed_train, elapsed_val = elapsed[train_idx], elapsed[val_idx]

print(f"Train: {len(X_train):,} samples")
print(f"Validation: {len(X_val):,} samples ({y_peak_val.mean():.1%} positive)")

# Trading evaluation metrics
def evaluate_trading_performance(predictions, y_true_peak, y_true_roi, elapsed_times, model_name, threshold=0.5):
    """
    Comprehensive trading evaluation focusing on practical metrics.
    
    Args:
        predictions: Model probability outputs
        y_true_peak: Binary peak labels (1 = should sell)
        y_true_roi: ROI if sold at each point
        elapsed_times: Seconds elapsed in trade
        model_name: Name for reporting
        threshold: Decision threshold for predictions
    """
    
    # Convert predictions to binary decisions
    pred_sell = (predictions >= threshold).astype(int)
    
    # Basic classification metrics
    tp = ((pred_sell == 1) & (y_true_peak == 1)).sum()
    fp = ((pred_sell == 1) & (y_true_peak == 0)).sum()
    tn = ((pred_sell == 0) & (y_true_peak == 0)).sum()
    fn = ((pred_sell == 0) & (y_true_peak == 1)).sum()
    
    precision = tp / (tp + fp) if (tp + fp) > 0 else 0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0
    accuracy = (tp + tn) / len(predictions)
    
    # AUC
    auc = roc_auc_score(y_true_peak, predictions) if len(np.unique(y_true_peak)) > 1 else 0.5
    
    # TIMING ACCURACY: How close to 2.5s target?
    TARGET_TIMING = 2.5  # seconds before sell
    
    # For sequences that should sell (y_true_peak == 1)
    should_sell_mask = y_true_peak == 1
    if should_sell_mask.sum() > 0:
        # Calculate timing error for true positives
        tp_mask = (pred_sell == 1) & (y_true_peak == 1)
        if tp_mask.sum() > 0:
            # Timing error: how far from 2.5s target?
            timing_errors = elapsed_times[tp_mask] - TARGET_TIMING
            mean_timing_error = timing_errors.mean()
            timing_std = timing_errors.std()
            
            # Count predictions within acceptable timing window (±1s)
            good_timing_count = ((np.abs(timing_errors) <= 1.0).sum())
            timing_accuracy = good_timing_count / tp_mask.sum() if tp_mask.sum() > 0 else 0
        else:
            mean_timing_error = np.nan
            timing_std = np.nan
            timing_accuracy = 0
    else:
        mean_timing_error = np.nan
        timing_std = np.nan
        timing_accuracy = 0
    
    # ROI PERFORMANCE: What's the ROI if we sold when predicted?
    if fp + tp > 0:  # If model made any sell predictions
        sell_predictions_mask = pred_sell == 1
        predicted_roi = y_true_roi[sell_predictions_mask]
        mean_predicted_roi = predicted_roi.mean()
        positive_roi_rate = (predicted_roi > 0).mean()
    else:
        mean_predicted_roi = 0
        positive_roi_rate = 0
    
    # MISSED OPPORTUNITIES: ROI we could have gotten from missed sells
    if fn > 0:
        missed_mask = (pred_sell == 0) & (y_true_peak == 1)
        missed_roi = y_true_roi[missed_mask]
        mean_missed_roi = missed_roi.mean()
    else:
        mean_missed_roi = 0
    
    # FALSE ALARM RATE: How often we predict sell when we shouldn't
    false_alarm_rate = fp / (fp + tn) if (fp + tn) > 0 else 0
    
    # COVERAGE: What fraction of profitable opportunities did we catch?
    profitable_opportunities = (y_true_peak == 1).sum()
    caught_opportunities = tp
    coverage = caught_opportunities / profitable_opportunities if profitable_opportunities > 0 else 0
    
    return {
        'model_name': model_name,
        'threshold': threshold,
        'auc': auc,
        'precision': precision,
        'recall': recall,
        'accuracy': accuracy,
        'tp': tp, 'fp': fp, 'tn': tn, 'fn': fn,
        
        # Timing metrics
        'mean_timing_error_s': mean_timing_error,
        'timing_std_s': timing_std,
        'timing_accuracy': timing_accuracy,  # % within ±1s of target
        
        # ROI metrics  
        'mean_predicted_roi': mean_predicted_roi,
        'positive_roi_rate': positive_roi_rate,
        'mean_missed_roi': mean_missed_roi,
        
        # Trading metrics
        'false_alarm_rate': false_alarm_rate,
        'coverage': coverage,
        
        # Overall score (higher = better)
        'trading_score': (precision * recall * coverage * positive_roi_rate * timing_accuracy * 
                         (1 - false_alarm_rate) * (mean_predicted_roi + 1))  # Composite score
    }

# Model definitions
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

class SimpleTransformer(nn.Module):
    def __init__(self, input_dim, d_model=64, n_heads=4, n_layers=2, lookback_steps=8):
        super().__init__()
        self.lookback_steps = lookback_steps
        self.input_proj = nn.Linear(input_dim, d_model)
        encoder_layer = nn.TransformerEncoderLayer(d_model, n_heads, batch_first=True, dropout=0.1)
        self.transformer = nn.TransformerEncoder(encoder_layer, n_layers)
        self.classifier = nn.Linear(d_model, 1)
        
    def forward(self, x):
        x = x[:, -self.lookback_steps:, :]  # Only last N timesteps
        x = self.transformer(self.input_proj(x))
        return torch.sigmoid(self.classifier(x.mean(dim=1)))

def train_and_evaluate_pytorch_model(model, X_train, y_train, X_val, y_val, model_name, epochs=15):
    from torch.utils.data import DataLoader, TensorDataset
    
    # Convert to tensors
    X_train_t = torch.FloatTensor(X_train).to(device)
    y_train_t = torch.FloatTensor(y_train).to(device)
    X_val_t = torch.FloatTensor(X_val).to(device)
    
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-2)
    criterion = nn.BCELoss()
    
    # Training with batches
    train_dataset = TensorDataset(X_train_t, y_train_t)
    train_loader = DataLoader(train_dataset, batch_size=512, shuffle=True)
    
    model.train()
    for epoch in range(epochs):
        for X_batch, y_batch in train_loader:
            optimizer.zero_grad()
            outputs = model(X_batch).squeeze()
            loss = criterion(outputs, y_batch)
            loss.backward()
            optimizer.step()
    
    # Evaluation
    model.eval()
    with torch.no_grad():
        val_preds = []
        val_dataset = TensorDataset(X_val_t, torch.zeros(len(X_val_t)))  # Dummy y for consistency
        val_loader = DataLoader(val_dataset, batch_size=512, shuffle=False)
        for X_batch, _ in val_loader:
            batch_preds = model(X_batch).squeeze()
            val_preds.append(batch_preds.cpu())
        val_preds = torch.cat(val_preds).numpy()
    
    return val_preds

# Test configurations (focused on most promising approaches)
test_configs = [
    # Tree-based models (fast baselines)
    {'name': 'XGBoost_LastStep', 'type': 'xgboost', 'use_sequence': False},
    {'name': 'RandomForest_LastStep', 'type': 'rf', 'use_sequence': False},
    
    # Transformer variants (most promising sizes)
    {'name': 'Transformer_Small_8steps', 'type': 'transformer', 'd_model': 32, 'n_heads': 2, 'n_layers': 1, 'lookback': 8},
    {'name': 'Transformer_Medium_8steps', 'type': 'transformer', 'd_model': 64, 'n_heads': 4, 'n_layers': 2, 'lookback': 8},
    {'name': 'Transformer_Large_16steps', 'type': 'transformer', 'd_model': 96, 'n_heads': 6, 'n_layers': 2, 'lookback': 16},
]

results = []

print("\nRunning comprehensive evaluation...")
print("=" * 80)

for config in test_configs:
    print(f"\nTesting: {config['name']}")
    print("-" * 40)
    
    if config['type'] == 'xgboost':
        if config['use_sequence'] == False:
            X_train_proc = X_train[:, -1, :]  # Last timestep
            X_val_proc = X_val[:, -1, :]
        else:  # mean
            X_train_proc = X_train.mean(axis=1)
            X_val_proc = X_val.mean(axis=1)
            
        model = xgb.XGBClassifier(n_estimators=200, max_depth=6, learning_rate=0.1, random_state=42)
        model.fit(X_train_proc, y_peak_train)
        predictions = model.predict_proba(X_val_proc)[:, 1]
        
    elif config['type'] == 'rf':
        X_train_proc = X_train[:, -1, :]  # Last timestep
        X_val_proc = X_val[:, -1, :]
        model = RandomForestClassifier(n_estimators=200, max_depth=10, random_state=42)
        model.fit(X_train_proc, y_peak_train)
        predictions = model.predict_proba(X_val_proc)[:, 1]
        
    elif config['type'] == 'transformer':
        model = SimpleTransformer(
            input_dim=X_train.shape[2],
            d_model=config['d_model'],
            n_heads=config['n_heads'], 
            n_layers=config['n_layers'],
            lookback_steps=config['lookback']
        ).to(device)
        
        predictions = train_and_evaluate_pytorch_model(
            model, X_train, y_peak_train, X_val, y_peak_val, config['name']
        )
    
    # Evaluate with multiple thresholds to find best trading performance
    best_score = -1
    best_threshold = 0.5
    best_results = None
    
    for threshold in [0.3, 0.4, 0.5, 0.6, 0.7]:
        eval_results = evaluate_trading_performance(
            predictions, y_peak_val, y_roi_val, elapsed_val, 
            config['name'], threshold
        )
        
        if eval_results['trading_score'] > best_score:
            best_score = eval_results['trading_score']
            best_threshold = threshold
            best_results = eval_results
    
    results.append(best_results)
    
    # Print key metrics
    r = best_results
    print(f"AUC: {r['auc']:.3f} | Precision: {r['precision']:.3f} | Recall: {r['recall']:.3f}")
    print(f"Best threshold: {best_threshold:.1f}")
    print(f"Timing accuracy (±1s): {r['timing_accuracy']:.1%}")
    print(f"Mean timing error: {r['mean_timing_error_s']:.1f}s")  
    print(f"Predicted ROI: {r['mean_predicted_roi']:.1%}")
    print(f"Coverage: {r['coverage']:.1%} | False alarms: {r['false_alarm_rate']:.1%}")
    print(f"Trading Score: {r['trading_score']:.3f}")

print("\n" + "=" * 80)
print("FINAL COMPREHENSIVE RESULTS")
print("=" * 80)

# Sort by trading score
results.sort(key=lambda x: x['trading_score'], reverse=True)

print(f"{'Rank':<4} {'Model':<25} {'AUC':<6} {'Precision':<9} {'Recall':<7} {'Coverage':<8} {'ROI':<8} {'Timing':<8} {'Score':<8}")
print("-" * 85)

for i, r in enumerate(results):
    print(f"{i+1:<4} {r['model_name']:<25} {r['auc']:.3f}  {r['precision']:.3f}     {r['recall']:.3f}   {r['coverage']:.3f}  {r['mean_predicted_roi']:+.2f}  {r['timing_accuracy']:.3f}  {r['trading_score']:.3f}")

print(f"\nBest Model: {results[0]['model_name']}")
print(f"Trading Score: {results[0]['trading_score']:.3f}")
print(f"This model achieves:")
print(f"  • {results[0]['auc']:.1%} AUC")
print(f"  • {results[0]['timing_accuracy']:.1%} timing accuracy (within ±1s of 2.5s target)")
print(f"  • {results[0]['mean_predicted_roi']:+.1%} average ROI when it predicts sell")
print(f"  • {results[0]['coverage']:.1%} coverage of profitable opportunities")
print(f"  • {results[0]['false_alarm_rate']:.1%} false alarm rate")