#!/usr/bin/env python3
"""
Training script for 1-second granularity transformer model:
- Loads 1-second sequence data [N, 1800, 5] for 30-minute windows
- Event-time (hazard) classification [1..H] + censor (main objective)
- Continuous percentile & graded relevance for returns (aux)
- Real-time gating utilities (EWMA + persistence)
- Memory optimizations for long sequences

Key Changes from Original:
• Load sequences_1s.npy instead of sequence_features.npy
• Input dimension = 5 features per second instead of 53
• Sequence length up to 1800 timesteps (30 minutes at 1-second resolution)
• Smaller batch sizes for memory efficiency
• Mixed precision training options
• Gradient accumulation for stable training

X is expected as [N, T, F] where T=1800 and F=5.
"""

import torch, torch.nn as nn, torch.nn.functional as F, torch.optim as optim
from torch.utils.data import Dataset, DataLoader
import numpy as np, pandas as pd
from pathlib import Path
import warnings; warnings.filterwarnings('ignore')
from concurrent.futures import ThreadPoolExecutor
import multiprocessing as mp
import gc
import psutil

from transformer_model import create_model  # Updated 1-second transformer


# ---------- Aux targets (unchanged core idea) ----------
def create_ranking_for_horizon(metadata, horizon):
    ret_col = f'return_{horizon}m'
    if ret_col not in metadata.columns: return None, None
    raw = metadata[ret_col].values
    n = len(raw)
    p1, p99 = np.percentile(raw, [1, 99])
    wins = np.clip(raw, p1, p99)

    # rank (stable)
    order = np.argsort(wins, kind="mergesort")
    ranks = np.empty(n, dtype=np.int32); ranks[order] = np.arange(n)
    pct = ranks.astype(np.float64) / max(1, (n - 1))

    pos = np.maximum(wins, 0.0)
    mx = pos.max()
    graded = np.sqrt(pos / mx) if mx > 0 else np.zeros_like(pos)

    stats = dict(n_total=n, n_winsorized=int(((raw < p1) | (raw > p99)).sum()))
    return pct, stats


# ---------- Memory management utilities ----------
def get_memory_usage():
    """Get current memory usage in GB"""
    process = psutil.Process()
    memory_mb = process.memory_info().rss / 1024 / 1024
    return memory_mb / 1024

def clear_cache():
    """Clear memory cache"""
    torch.cuda.empty_cache() if torch.cuda.is_available() else None
    gc.collect()

def print_memory_stats(stage=""):
    """Print memory usage stats"""
    if torch.cuda.is_available():
        allocated = torch.cuda.memory_allocated() / 1024**3
        cached = torch.cuda.memory_reserved() / 1024**3
        print(f"[MEMORY {stage}] GPU: {allocated:.2f}GB allocated, {cached:.2f}GB cached, CPU: {get_memory_usage():.2f}GB")
    else:
        print(f"[MEMORY {stage}] CPU: {get_memory_usage():.2f}GB")


# ---------- Dataset ----------
class CryptoSequenceDataset1s(Dataset):
    def __init__(self, X, A, M, split='train', create_ranking=True, hazard_horizon=30):
        self.X = X
        self.A = A
        self.M = M.copy()
        self.split = split
        self.H = int(hazard_horizon)

        print(f"[DATASET {split.upper()}] Input shapes - X: {X.shape}, A: {A.shape}")
        print(f"[DATASET {split.upper()}] Expected: X[N, {1800}, {5}] for 30min@1s, 5 features per second")
        
        # Validate input dimensions for 1-second data
        if len(X.shape) != 3 or X.shape[2] != 5:
            raise ValueError(f"Expected X.shape[N, T, 5] for 1-second data, got {X.shape}")
        if len(A.shape) != 2 or A.shape[1] != X.shape[1]:
            raise ValueError(f"Attention weights shape {A.shape} doesn't match sequence length {X.shape[1]}")

        uniq = self.M['mint'].unique()
        self.mint2id = {m:i for i,m in enumerate(uniq)}
        self.M['mint_id'] = self.M['mint'].map(self.mint2id)

        if create_ranking:
            self._create_ranking_targets()

        self.target_cols = {
            'ranking_scores': [c for c in self.M.columns if c.startswith('ranking_score_')],
            'graded_relevance': [c for c in self.M.columns if c.startswith('graded_relevance_')],
            'returns': [c for c in self.M.columns if c.startswith('return_')],
        }

        if 'hazard_event_index_30m' not in self.M.columns:
            raise ValueError("metadata missing 'hazard_event_index_30m'")

        self.hazard_index = self.M['hazard_event_index_30m'].astype(np.int64).values  # 0..H
        self.mint_ids_arr = self.M['mint_id'].values
        self.liquidity_arr = self.M['liquidity'].values if 'liquidity' in self.M.columns else np.zeros(len(self.M), np.float32)

        self.rank_arrs = {c: self.M[c].values for c in self.target_cols['ranking_scores']}
        self.grad_arrs = {c: self.M[c].values for c in self.target_cols['graded_relevance']}
        self.ret_arrs  = {c: self.M[c].values for c in self.target_cols['returns']}

        print(f"{split.upper()} dataset: {len(self.X)} sequences, {X.shape[1]} timesteps per sequence")

    def _create_ranking_targets(self):
        print("Creating continuous percentile + graded relevance targets (aux)...")
        horizons = [1, 5, 15, 25]
        with ThreadPoolExecutor(max_workers=mp.cpu_count()) as ex:
            futs = [(h, ex.submit(create_ranking_for_horizon, self.M, h)) for h in horizons]
            for h, f in futs:
                pct, stats = f.result()
                if pct is None: continue
                self.M[f'ranking_score_{h}m'] = pct
                ret = self.M[f'return_{h}m'].values
                p1, p99 = np.percentile(ret, [1, 99])
                wins = np.clip(ret, p1, p99)
                pos = np.maximum(wins, 0)
                mx = pos.max()
                graded = np.sqrt(pos / mx) if mx > 0 else np.zeros_like(pos)
                self.M[f'graded_relevance_{h}m'] = graded
                print(f"✓ {h}m target ready (winsorized {stats['n_winsorized']})")
                
        # Create ROI-optimized targets
        self._create_roi_targets()
        
    def _create_roi_targets(self, roi_horizon=10):
        """Create ROI-optimized training targets"""
        print(f"Creating ROI-optimized targets for {roi_horizon}-minute horizon...")
        
        # Get 10-minute returns (use existing 5m if 10m not available)
        roi_col = f'return_{roi_horizon}m'
        if roi_col not in self.M.columns:
            # Try using 5m returns as fallback 
            roi_col = 'return_5m'
            if roi_col not in self.M.columns:
                print(f"Warning: No return columns found in metadata, skipping ROI targets")
                return
            else:
                print(f"Using {roi_col} as fallback for ROI targets (no return_{roi_horizon}m found)")
            
        roi_values = self.M[roi_col].values
        
        # Create actual ROI targets (clip extreme values for training stability)
        actual_roi = np.clip(roi_values, -50.0, 100.0)  # Clip to reasonable range
        self.M['actual_roi_10m'] = actual_roi
        
        # Create binary "should enter" targets based on ROI profitability
        # More aggressive threshold - only enter on very profitable opportunities  
        profitable_threshold = 2.0  # Must expect >2% return to enter
        should_enter = (actual_roi > profitable_threshold).astype(np.float64)  # FULL PRECISION for training targets
        self.M['should_enter'] = should_enter
        
        # Create quality score for entry timing (higher = better entry point)
        # This helps the model learn to identify the best entry points within profitable periods
        quality_scores = np.zeros_like(actual_roi)
        
        # For each mint, rank the ROI opportunities  
        for mint in self.M['mint'].unique():
            mint_mask = (self.M['mint'] == mint)
            mint_rois = actual_roi[mint_mask]
            
            if len(mint_rois) > 1:
                # Percentile rank within this mint (0 = worst, 1 = best opportunity)
                percentile_ranks = np.zeros_like(mint_rois)
                for i, roi in enumerate(mint_rois):
                    percentile_ranks[i] = (mint_rois < roi).sum() / len(mint_rois)
                quality_scores[mint_mask] = percentile_ranks
            else:
                quality_scores[mint_mask] = 0.5  # Neutral if only one sample
        
        self.M['entry_quality'] = quality_scores
        
        # Store ROI targets in arrays for fast access
        self.roi_targets = {
            'actual_roi_10m': self.M['actual_roi_10m'].values,
            'should_enter': self.M['should_enter'].values,
            'entry_quality': self.M['entry_quality'].values
        }
        
        print(f"✓ ROI targets created:")
        print(f"  - Profitable entries: {should_enter.sum()}/{len(should_enter)} ({100*should_enter.mean():.1f}%)")
        print(f"  - Average ROI: {actual_roi.mean():.2f}% (std: {actual_roi.std():.2f}%)")
        print(f"  - ROI range: [{actual_roi.min():.1f}%, {actual_roi.max():.1f}%]")

    def __len__(self): return len(self.X)

    def __getitem__(self, idx):
        x = torch.tensor(self.X[idx], dtype=torch.float64)           # [T, F] - DOUBLE PRECISION
        a = torch.tensor(self.A[idx], dtype=torch.float64)           # [T] - DOUBLE PRECISION
        x = torch.nan_to_num(x, nan=0.0, posinf=1e10, neginf=-1e10)
        a = torch.nan_to_num(a, nan=0.1, posinf=10.0, neginf=0.1)

        rank_t = {c: torch.tensor([self.rank_arrs[c][idx]], dtype=torch.float64)  # DOUBLE PRECISION
                  for c in self.target_cols['ranking_scores']}
        grad_t = {c: torch.tensor([self.grad_arrs[c][idx]], dtype=torch.float64)  # DOUBLE PRECISION
                  for c in self.target_cols['graded_relevance']}
        ret_t  = {c: torch.tensor([self.ret_arrs[c][idx]], dtype=torch.float64)   # DOUBLE PRECISION
                  for c in self.target_cols['returns']}
        
        targets = {
            'ranking_scores': rank_t,
            'graded_relevance': grad_t,
            'returns': ret_t,
            'hazard_index': torch.tensor(self.hazard_index[idx], dtype=torch.long),
        }
        
        # Add ROI targets directly to targets dict if available
        if hasattr(self, 'roi_targets') and self.roi_targets:
            for key, values in self.roi_targets.items():
                targets[key] = torch.tensor([values[idx]], dtype=torch.float64)  # DOUBLE PRECISION for ROI targets

        return {
            'sequence': x,
            'attention_weights': a,
            'mint_id': int(self.mint_ids_arr[idx]),
            'targets': targets,
            'liquidity': float(self.liquidity_arr[idx])
        }


# ---------- Loss (unchanged from original) ----------
class TradingLoss(nn.Module):
    def __init__(self, horizons=[1,5,15,25], hazard_horizon=30, w_hazard=1.0, w_rank=0.2, w_ret=0.05):
        super().__init__()
        self.horizons = horizons
        self.H = int(hazard_horizon)
        self.w_hazard, self.w_rank, self.w_ret = w_hazard, w_rank, w_ret
        self.horizon_weights = {1:0.0, 5:0.5, 15:0.4, 25:0.1}

        # Better class balancing - inverse frequency weighting with smooth scaling
        w = torch.ones(self.H + 1, dtype=torch.float32)  # H+1 classes: [censor=0, t=1, ..., t=H]
        w[0] = 1.0  # censor baseline (class 0)
        
        # Exponential decay weights for time-based classes to handle extreme imbalance
        for t in range(1, self.H + 1):  # t=1 to t=H
            # Give higher weight to later time classes that have fewer samples
            # Early classes (t=1,2) get lower weights, later classes get much higher weights
            decay_factor = min(3.0, 1.0 + 0.15 * t)  # Gradually increase weight up to 3x
            w[t] = decay_factor
            
        self.register_buffer('hazard_class_weights', w)

    def hazard_loss(self, logits, target_idx):
        weight = self.hazard_class_weights
        if weight.device != logits.device:
            weight = weight.to(logits.device)
        return F.cross_entropy(logits, target_idx, weight=weight)

    def forward(self, predictions, targets, batch):
        total = 0.0; parts = {}

        if 'hazard_logits_30m' in predictions and 'hazard_index' in targets:
            hz_loss = self.hazard_loss(predictions['hazard_logits_30m'], targets['hazard_index'])
            total += self.w_hazard * hz_loss
            parts['hazard_ce'] = float(hz_loss.item())

        for h in self.horizons:
            rk = f'ranking_score_{h}m'; rt = f'return_{h}m'
            if rk in predictions and rk in targets:
                rank_loss = F.mse_loss(predictions[rk], targets[rk].squeeze())
                total += self.w_rank * self.horizon_weights.get(h, 0.25) * rank_loss
                parts[f'{h}m_rank'] = float(rank_loss.item())
            if rt in predictions and rt in targets:
                reg_loss = F.smooth_l1_loss(predictions[rt], targets[rt].squeeze(), beta=0.1)
                total += self.w_ret * self.horizon_weights.get(h, 0.25) * reg_loss
                parts[f'{h}m_ret'] = float(reg_loss.item())

        return total, parts


class ROIOptimizedLoss(nn.Module):
    """Loss function that directly optimizes for ROI prediction accuracy"""
    def __init__(self, roi_horizon=10, w_roi=1.0, w_entry=0.8, w_risk=0.3, w_confidence=0.1):
        super().__init__()
        self.roi_horizon = roi_horizon
        self.w_roi = w_roi
        self.w_entry = w_entry
        self.w_risk = w_risk
        self.w_confidence = w_confidence
        
    def roi_prediction_loss(self, predicted_roi, actual_roi):
        """Smooth L1 loss for ROI prediction with reasonable scaling"""
        # Use Huber loss (smooth L1) which is less sensitive to outliers than MSE
        diff = predicted_roi - actual_roi
        
        # Scale down the loss to prevent exploding gradients
        # Use Huber loss with beta=10.0 for ROI predictions
        huber_loss = torch.nn.functional.smooth_l1_loss(predicted_roi, actual_roi, beta=10.0)
        
        # Additional penalty for missing profitable opportunities (but smaller)
        penalty_weight = torch.where(
            (actual_roi > 2.0) & (diff < -5.0),  # Missing good opportunities by >5%
            1.5,  # 1.5x penalty (reduced from 2x)
            1.0   # Normal penalty otherwise
        )
        
        return huber_loss * torch.mean(penalty_weight)
    
    def entry_timing_loss(self, entry_confidence, should_enter):
        """Binary cross entropy for entry timing decisions"""
        # Ensure both tensors have the same dtype
        return F.binary_cross_entropy(entry_confidence, should_enter.to(entry_confidence.dtype))
    
    def risk_assessment_loss(self, risk_prob, actual_negative):
        """BCE for predicting probability of negative ROI"""
        # Ensure both tensors have the same dtype
        return F.binary_cross_entropy(risk_prob, actual_negative.to(risk_prob.dtype))
    
    def confidence_calibration_loss(self, pred_confidence, prediction_error):
        """Train confidence to correlate with prediction accuracy"""
        # Higher confidence should correlate with lower prediction error
        # Normalize prediction error to 0-1 range, then invert (1 = accurate = high confidence)
        max_error = 50.0  # Max expected ROI error
        normalized_accuracy = 1.0 - torch.clamp(prediction_error / max_error, 0.0, 1.0)
        return F.mse_loss(pred_confidence, normalized_accuracy)
        
    def forward(self, predictions, targets, batch):
        # Initialize total as a tensor on the correct device
        device = next(iter(predictions.values())).device if predictions else torch.device('cpu')
        total = torch.tensor(0.0, device=device, requires_grad=True, dtype=torch.float64)  # DOUBLE PRECISION
        parts = {}
        
        # Check if we have any ROI predictions from the model
        has_roi_predictions = any(key in predictions for key in ['roi_expected_return', 'roi_entry_confidence', 'roi_risk_probability', 'roi_prediction_confidence'])
        
        if not has_roi_predictions:
            # Fall back to traditional hazard-based loss if no ROI predictions available
            print("No ROI predictions found in model output, falling back to hazard-based loss")
            fallback_loss = TradingLoss(horizons=[1,5,15,25], hazard_horizon=30, w_hazard=1.0, w_rank=0.2, w_ret=0.05).to(device)
            return fallback_loss(predictions, targets, batch)
        
        # ROI prediction loss (main objective)
        if 'roi_expected_return' in predictions and 'actual_roi_10m' in targets:
            predicted_roi = predictions['roi_expected_return']
            actual_roi = targets['actual_roi_10m'].squeeze()
            
            roi_loss = self.roi_prediction_loss(predicted_roi, actual_roi)
            total = total + self.w_roi * roi_loss
            parts['roi_prediction'] = float(roi_loss.item())
            
        # Entry timing loss
        if 'roi_entry_confidence' in predictions and 'should_enter' in targets:
            entry_confidence = predictions['roi_entry_confidence']
            should_enter = targets['should_enter'].squeeze()
            
            entry_loss = self.entry_timing_loss(entry_confidence, should_enter)
            total = total + self.w_entry * entry_loss
            parts['entry_timing'] = float(entry_loss.item())
            
        # Risk assessment loss
        if 'roi_risk_probability' in predictions and 'actual_roi_10m' in targets:
            risk_prob = predictions['roi_risk_probability']
            actual_roi = targets['actual_roi_10m'].squeeze()
            actual_negative = (actual_roi < 0)
            
            risk_loss = self.risk_assessment_loss(risk_prob, actual_negative)
            total = total + self.w_risk * risk_loss
            parts['risk_assessment'] = float(risk_loss.item())
            
        # Confidence calibration loss
        if ('roi_prediction_confidence' in predictions and 
            'roi_expected_return' in predictions and 'actual_roi_10m' in targets):
            pred_confidence = predictions['roi_prediction_confidence']
            predicted_roi = predictions['roi_expected_return']
            actual_roi = targets['actual_roi_10m'].squeeze()
            prediction_error = torch.abs(predicted_roi - actual_roi)
            
            conf_loss = self.confidence_calibration_loss(pred_confidence, prediction_error)
            total = total + self.w_confidence * conf_loss
            parts['confidence_calibration'] = float(conf_loss.item())
        
        return total, parts


# ---------- Memory-Optimized Trainer ----------
class TrainingManager1s:
    def __init__(self, model, train_loader, val_loader, device='cuda', lr=1e-5, hazard_horizon=30, 
                 use_roi_training=True, gradient_accumulation_steps=1, use_mixed_precision=False):
        self.model = model.to(device)
        self.train_loader, self.val_loader = train_loader, val_loader
        self.device = device
        self.H = int(hazard_horizon)
        self.use_roi_training = use_roi_training
        self.gradient_accumulation_steps = gradient_accumulation_steps
        self.use_mixed_precision = use_mixed_precision

        # Use lower learning rate for 1-second sequences (more data, need stability)
        self.optimizer = optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4, eps=1e-8)
        self.warmup_epochs, self.total_epochs = 1, 8  # Shorter training for 1s data
        self.base_lr, self.min_lr = lr * 0.7, lr * 0.05
        
        # Mixed precision scaler for memory efficiency
        self.scaler = torch.cuda.amp.GradScaler() if use_mixed_precision else None
        
        # Use ROI-optimized loss or traditional loss
        if use_roi_training:
            print("Using ROI-optimized training loss")
            # Rebalanced weights: w_roi=0.3, w_entry=1.0, w_risk=0.1, w_confidence=0.05
            self.loss_fn = ROIOptimizedLoss(roi_horizon=10, w_roi=0.3, w_entry=1.0, w_risk=0.1, w_confidence=0.05).to(device)
        else:
            print("Using traditional hazard-based training loss") 
            self.loss_fn = TradingLoss(horizons=[1,5,15,25], hazard_horizon=self.H, w_hazard=1.0, w_rank=0.2, w_ret=0.05).to(device)
            
        self.best_val_score, self.patience, self.patience_ctr = -1e9, 3, 0  # Increased patience for 1s

    def update_lr(self, epoch):
        if epoch < self.warmup_epochs:
            lr = self.base_lr * (epoch + 1) / self.warmup_epochs
        else:
            prog = (epoch - self.warmup_epochs) / (self.total_epochs - self.warmup_epochs)
            lr = self.min_lr + (self.base_lr - self.min_lr) * 0.5 * (1 + np.cos(np.pi * prog))
        for g in self.optimizer.param_groups: g['lr'] = lr
        return lr

    def train_epoch(self, epoch):
        self.model.train()
        total, batches = 0.0, 0
        
        print_memory_stats("EPOCH_START")
        
        for b, batch in enumerate(self.train_loader):
            seq = batch['sequence'].to(self.device, non_blocking=True)          # [B, T, F]
            att = batch['attention_weights'].to(self.device, non_blocking=True) # [B, T]
            ids = torch.tensor(batch['mint_id'], device=self.device, dtype=torch.long)

            targets = {}
            
            if self.use_roi_training:
                # ROI-based training targets - get from batch targets
                batch_targets = batch['targets']
                
                roi_targets_found = False
                for key in ['actual_roi_10m', 'should_enter', 'entry_quality']:
                    if key in batch_targets:
                        targets[key] = batch_targets[key].to(self.device, non_blocking=True).squeeze()
                        roi_targets_found = True
                        
                # If no ROI targets found, fall back to traditional training for this batch
                if not roi_targets_found:
                    print("Warning: No ROI targets found in batch, using traditional hazard training")
                    for k, v in batch_targets['ranking_scores'].items(): targets[k] = v.to(self.device, non_blocking=True).squeeze()
                    for k, v in batch_targets['graded_relevance'].items(): targets[k] = v.to(self.device, non_blocking=True).squeeze()
                    for k, v in batch_targets['returns'].items(): targets[k] = v.to(self.device, non_blocking=True).squeeze()
                    targets['hazard_index'] = batch_targets['hazard_index'].to(self.device, non_blocking=True)
            else:
                # Traditional hazard-based training targets
                batch_targets = batch['targets']
                for k, v in batch_targets['ranking_scores'].items(): targets[k] = v.to(self.device, non_blocking=True).squeeze()
                for k, v in batch_targets['graded_relevance'].items(): targets[k] = v.to(self.device, non_blocking=True).squeeze()
                for k, v in batch_targets['returns'].items(): targets[k] = v.to(self.device, non_blocking=True).squeeze()
                targets['hazard_index'] = batch_targets['hazard_index'].to(self.device, non_blocking=True)

            # Mixed precision forward pass
            if self.use_mixed_precision and self.scaler:
                with torch.cuda.amp.autocast():
                    out = self.model(seq, attention_weights=att, token_ids=ids)
                    loss, parts = self.loss_fn(out['predictions'], targets, batch)
                    loss = loss / self.gradient_accumulation_steps
            else:
                out = self.model(seq, attention_weights=att, token_ids=ids)
                loss, parts = self.loss_fn(out['predictions'], targets, batch)
                loss = loss / self.gradient_accumulation_steps
                
            if torch.isnan(loss) or torch.isinf(loss): 
                print(f"Skipping batch {b} due to invalid loss")
                continue
            
            # Backward pass with gradient accumulation
            if self.use_mixed_precision and self.scaler:
                self.scaler.scale(loss).backward()
                if (b + 1) % self.gradient_accumulation_steps == 0:
                    self.scaler.unscale_(self.optimizer)
                    nn.utils.clip_grad_norm_(self.model.parameters(), 0.5)  # Lower clip for 1s data
                    self.scaler.step(self.optimizer)
                    self.scaler.update()
                    self.optimizer.zero_grad()
            else:
                loss.backward()
                if (b + 1) % self.gradient_accumulation_steps == 0:
                    nn.utils.clip_grad_norm_(self.model.parameters(), 0.5)  # Lower clip for 1s data
                    self.optimizer.step()
                    self.optimizer.zero_grad()

            total += float(loss.item() * self.gradient_accumulation_steps); batches += 1
            
            if b < 5 or b % 20 == 0:  # Less frequent logging
                loss_details = ", ".join([f"{k}={v:.4f}" for k, v in parts.items()])
                mem_gb = get_memory_usage()
                print(f"Train batch {b}: loss={float(loss.item() * self.gradient_accumulation_steps):.4f} ({loss_details}) [RAM: {mem_gb:.1f}GB]")
                
            # Clear memory periodically
            if b % 50 == 0:
                clear_cache()
                
        return (total / max(1, batches)), {}

    @staticmethod
    def brier(prob, y): return float(np.mean((prob - y) ** 2))

    def validate(self):
        self.model.eval()
        losses = []
        
        # Initialize all metrics regardless of training type
        roi_preds, roi_actuals = [], []
        entry_preds, entry_actuals = [], []
        p1_list, y1_list, p5_list, y5_list = [], [], [], []
        
        print_memory_stats("VALIDATION_START")
            
        with torch.no_grad():
            for batch in self.val_loader:
                seq = batch['sequence'].to(self.device, non_blocking=True); att = batch['attention_weights'].to(self.device, non_blocking=True)
                ids = torch.tensor(batch['mint_id'], device=self.device, dtype=torch.long)
                targets = {}
                
                if self.use_roi_training:
                    # ROI-based validation targets - get from batch targets
                    batch_targets = batch['targets']
                    roi_targets_found = False
                    for key in ['actual_roi_10m', 'should_enter', 'entry_quality']:
                        if key in batch_targets:
                            targets[key] = batch_targets[key].to(self.device, non_blocking=True).squeeze()
                            roi_targets_found = True
                            
                    # If no ROI targets found, fall back to traditional validation for this batch
                    if not roi_targets_found:
                        for k, v in batch_targets['ranking_scores'].items(): targets[k] = v.to(self.device, non_blocking=True).squeeze()
                        for k, v in batch_targets['graded_relevance'].items(): targets[k] = v.to(self.device, non_blocking=True).squeeze()
                        for k, v in batch_targets['returns'].items(): targets[k] = v.to(self.device, non_blocking=True).squeeze()
                        targets['hazard_index'] = batch_targets['hazard_index'].to(self.device, non_blocking=True)
                else:
                    # Traditional hazard-based validation targets
                    batch_targets = batch['targets']
                    for k, v in batch_targets['ranking_scores'].items(): targets[k] = v.to(self.device, non_blocking=True).squeeze()
                    for k, v in batch_targets['graded_relevance'].items(): targets[k] = v.to(self.device, non_blocking=True).squeeze()
                    for k, v in batch_targets['returns'].items(): targets[k] = v.to(self.device, non_blocking=True).squeeze()
                    targets['hazard_index'] = batch_targets['hazard_index'].to(self.device, non_blocking=True)

                # Mixed precision validation
                if self.use_mixed_precision:
                    with torch.cuda.amp.autocast():
                        out = self.model(seq, attention_weights=att, token_ids=ids)
                        loss, _ = self.loss_fn(out['predictions'], targets, batch)
                else:
                    out = self.model(seq, attention_weights=att, token_ids=ids)
                    loss, _ = self.loss_fn(out['predictions'], targets, batch)
                    
                if torch.isnan(loss) or torch.isinf(loss): continue
                losses.append(float(loss.item()))

                if self.use_roi_training:
                    # Collect ROI predictions vs actuals
                    if 'roi_expected_return' in out['predictions'] and 'actual_roi_10m' in targets:
                        roi_preds.append(out['predictions']['roi_expected_return'].cpu().numpy())
                        roi_actuals.append(targets['actual_roi_10m'].cpu().numpy())
                    if 'roi_entry_confidence' in out['predictions'] and 'should_enter' in targets:
                        entry_preds.append(out['predictions']['roi_entry_confidence'].cpu().numpy())
                        entry_actuals.append(targets['should_enter'].cpu().numpy())
                else:
                    # Traditional hazard-based metrics
                    hz_idx = targets['hazard_index'].cpu().numpy()
                    y1 = (hz_idx == 1).astype(np.float64)  # FULL PRECISION
                    y5 = ((hz_idx >= 1) & (hz_idx <= 5)).astype(np.float64)  # FULL PRECISION
                    p1 = out['predictions']['hazard_1m'].cpu().numpy()
                    p5 = out['predictions']['hazard_5m'].cpu().numpy()
                    p1_list.append(p1); y1_list.append(y1); p5_list.append(p5); y5_list.append(y5)

        if not losses: return float('inf'), {}
        
        metrics = {}
        if self.use_roi_training and roi_preds and roi_actuals:
            # ROI-based validation score
            roi_pred = np.concatenate(roi_preds)
            roi_actual = np.concatenate(roi_actuals)
            
            # ROI prediction accuracy (MSE)
            roi_mse = np.mean((roi_pred - roi_actual)**2)
            metrics['roi_mse'] = roi_mse
            
            # ROI correlation (higher is better)
            roi_corr = np.corrcoef(roi_pred, roi_actual)[0,1] if len(roi_pred) > 1 else 0.0
            metrics['roi_correlation'] = roi_corr
            
            # Entry timing accuracy
            if entry_preds and entry_actuals:
                entry_pred = np.concatenate(entry_preds)
                entry_actual = np.concatenate(entry_actuals)
                entry_acc = np.mean((entry_pred > 0.5) == entry_actual)
                metrics['entry_accuracy'] = entry_acc
            
            # Validation score: prioritize ROI correlation, penalize MSE
            score = roi_corr - 0.1 * np.sqrt(roi_mse)
            metrics['val_score'] = score
        else:
            # Traditional hazard-based metrics
            p1 = np.concatenate(p1_list); y1 = np.concatenate(y1_list)
            p5 = np.concatenate(p5_list); y5 = np.concatenate(y5_list)
            b1, b5 = self.brier(p1, y1), self.brier(p5, y5)
            score = -(0.7*b1 + 0.3*b5)
            metrics = dict(brier1=b1, brier5=b5, val_score=score)
            
        clear_cache()  # Clear after validation
        return float(np.mean(losses)), metrics

    def train(self, num_epochs=50, save_every=5):
        print(f"Training 1-second transformer for {num_epochs} epochs...")
        print(f"Memory optimizations: gradient_accumulation={self.gradient_accumulation_steps}, mixed_precision={self.use_mixed_precision}")
        
        for e in range(num_epochs):
            lr = self.update_lr(e)
            tl, _ = self.train_epoch(e)
            vl, m = self.validate()
            sc = m.get('val_score', -1e9)
            
            if self.use_roi_training:
                roi_corr = m.get('roi_correlation', 0)
                roi_mse = m.get('roi_mse', 0)
                entry_acc = m.get('entry_accuracy', 0)
                print(f"[Epoch {e+1}] train_loss={tl:.4f} val_loss={vl:.4f} roi_corr={roi_corr:.4f} roi_mse={roi_mse:.4f} entry_acc={entry_acc:.4f} score={sc:.4f} lr={lr:.2e}")
            else:
                print(f"[Epoch {e+1}] train_loss={tl:.4f} val_loss={vl:.4f} brier1={m.get('brier1',0):.4f} brier5={m.get('brier5',0):.4f} score={sc:.4f} lr={lr:.2e}")
                
            if sc > getattr(self, 'best_val_score', -1e9):
                self.best_val_score = sc
                torch.save(self.model.state_dict(), 'best_model_1s.pt')
                print("✓ Saved best_model_1s.pt")
                self.patience_ctr = 0
            else:
                self.patience_ctr += 1
                if self.patience_ctr >= self.patience:
                    print("Early stopping.")
                    break
                    
            if e % save_every == 0 and e > 0:
                torch.save(self.model.state_dict(), f'checkpoint_1s_epoch_{e}.pt')
                print(f"✓ Saved checkpoint_1s_epoch_{e}.pt")


# ---------- Data Loading for 1-second sequences ----------
def load_data_1s():
    """Load 1-second sequence data files"""
    # Try to load 1-second files first, fall back to original files if not found
    try:
        X = np.load('sequences_1s.npy')              # [N, T, 5] - 1-second sequences
        A = np.load('attention_weights_1s.npy')      # [N, T] - 1-second attention weights  
        M = pd.read_parquet('sequence_metadata_1s.parquet')  # Same metadata structure
        print(f"✓ Loaded 1-second data: X{X.shape}, A{A.shape}, meta={len(M)}")
    except FileNotFoundError as e:
        print(f"1-second data files not found: {e}")
        print("Falling back to original data files - THESE WILL NOT WORK with 1-second transformer!")
        print("Please run feature_builder_1s.py first to generate 1-second sequence data.")
        X = np.load('sequence_features.npy')         # [N, T, F] - original features
        A = np.load('attention_weights.npy')         # [N, T] - original attention weights
        M = pd.read_parquet('sequence_metadata.parquet')
        print(f"⚠ Loaded original data: X{X.shape}, A{A.shape}, meta={len(M)}")
        
        if X.shape[2] != 5:
            raise ValueError(f"Original data has {X.shape[2]} features, but 1-second transformer expects 5. Please run feature_builder_1s.py first.")

    # Auto-detect orientation (old sets were [N, F, T])
    if X.ndim == 3 and X.shape[1] != A.shape[1] and X.shape[2] == A.shape[1]:
        X = X.transpose(0, 2, 1)                  # -> [N, T, F]
        print(f"Auto-transposed X to [N,T,F]: {X.shape}")

    # Validate 1-second data expectations
    expected_features = 5  # price, volume_rate, trade_intensity, buy_sell_imbalance, liquidity
    if X.shape[2] != expected_features:
        raise ValueError(f"Expected {expected_features} features per timestep for 1-second data, got {X.shape[2]}")
    
    # Check sequence length is reasonable for 1-second data (should be multiple of 60)
    seq_len = X.shape[1]
    if seq_len < 60:
        print(f"⚠ Warning: Sequence length {seq_len} is very short for 1-second data")
    elif seq_len % 60 != 0:
        print(f"⚠ Warning: Sequence length {seq_len} is not a multiple of 60 (minutes)")
        
    minutes = seq_len // 60
    print(f"📊 1-second sequences: {seq_len} timesteps = {minutes} minutes of data")

    # Clean extreme values only (features should already be normalized by builder)
    # MAINTAIN FULL PRECISION - use float64 for financial data accuracy
    X = np.nan_to_num(X, nan=0.0, posinf=1e12, neginf=-1e12).astype(np.float64)  # DOUBLE PRECISION
    A = np.nan_to_num(A, nan=0.1, posinf=10.0, neginf=0.1).astype(np.float64)   # DOUBLE PRECISION
    
    print(f"Features loaded: X range [{np.min(X):.4f}, {np.max(X):.4f}], std={np.std(X):.4f}")
    return X, A, M


def main():
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    np.random.seed(42); torch.manual_seed(42)
    
    print("="*70)
    print("1-SECOND TRANSFORMER TRAINING")
    print("="*70)
    print_memory_stats("STARTUP")

    X, A, M = load_data_1s()
    
    # Determine optimal batch sizes based on sequence length and available memory
    seq_len = X.shape[1]
    if seq_len <= 600:      # 10 minutes
        train_batch = 32
        val_batch = 64
        grad_accum = 1
    elif seq_len <= 1200:   # 20 minutes
        train_batch = 16
        val_batch = 32
        grad_accum = 2
    else:                   # 30+ minutes
        train_batch = 8     # Smaller for 1800+ timestep sequences
        val_batch = 16
        grad_accum = 4      # Use gradient accumulation for effective batch size
        
    print(f"Batch sizes adapted for {seq_len} timesteps: train={train_batch}, val={val_batch}, grad_accum={grad_accum}")
    
    # forward-time split with purge
    M2 = M.copy(); M2['idx'] = np.arange(len(M2)); M2 = M2.sort_values('timestamp')
    n = len(M2); gap = int(0.05 * n); tr_end = int(0.6*n); va_start = tr_end + gap; va_end = int(0.8*n); te_start = va_end + gap
    tr_idx = M2.iloc[:tr_end]['idx'].values; va_idx = M2.iloc[va_start:va_end]['idx'].values

    train_ds = CryptoSequenceDataset1s(X[tr_idx], A[tr_idx], M.iloc[tr_idx].reset_index(drop=True), 'train', True, hazard_horizon=30)
    val_ds   = CryptoSequenceDataset1s(X[va_idx], A[va_idx], M.iloc[va_idx].reset_index(drop=True), 'val', True, hazard_horizon=30)
    
    # Memory-efficient data loaders for 1-second sequences
    train_loader = DataLoader(train_ds, batch_size=train_batch, shuffle=True, num_workers=4, pin_memory=True, persistent_workers=True)
    val_loader   = DataLoader(val_ds, batch_size=val_batch, shuffle=False, num_workers=2, pin_memory=True, persistent_workers=True)

    # Create 1-second transformer model
    model = create_model(
        input_dim=5,                        # 5 features per second
        hidden_dim=64,                      # Keep reasonable for long sequences
        num_layers=3,                       # Fewer layers for memory efficiency
        num_heads=4,                        # Fewer heads for memory efficiency
        num_groups=8, 
        hazard_horizon=30,
        use_checkpointing=True,             # Enable gradient checkpointing
        max_sequence_length=seq_len         # Match actual sequence length
    )
    print(f"Model params: {sum(p.numel() for p in model.parameters()):,}")
    print_memory_stats("MODEL_CREATED")

    # Use memory-optimized training with very low learning rate for 1-second stability
    trainer = TrainingManager1s(
        model, 
        train_loader, 
        val_loader, 
        device=device, 
        lr=5e-6,                           # Lower LR for 1-second sequences
        hazard_horizon=30, 
        use_roi_training=True,
        gradient_accumulation_steps=grad_accum,
        use_mixed_precision=torch.cuda.is_available()  # Enable mixed precision on GPU
    )
    
    # Shorter training for 1-second data (more data per epoch)
    trainer.train(num_epochs=30, save_every=3)


# ---------- Realtime helper (unchanged) ----------
class RealtimeDecider:
    def __init__(self, ema_alpha=0.4, threshold=0.6, persistence_k=2):
        self.alpha, self.th, self.k = float(ema_alpha), float(threshold), int(persistence_k)
        self.ema, self.streak = None, 0

    def update(self, hazard_5m: float) -> bool:
        p = float(hazard_5m)
        self.ema = p if self.ema is None else (self.alpha * p + (1 - self.alpha) * self.ema)
        self.streak = self.streak + 1 if self.ema >= self.th else 0
        return self.streak >= self.k


if __name__ == "__main__":
    main()