"""
Discrete time-to-event training for crypto buy signals.
Implements 3-stage training: pretraining -> supervised -> robustness.
"""

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader, WeightedRandomSampler, Sampler
import numpy as np
import json
import os
from typing import Dict, List, Tuple, Optional
from collections import defaultdict
import matplotlib.pyplot as plt
import seaborn as sns
from datetime import datetime
import random

from models.survival_tcn import TokenInvariantTCN, SurvivalLoss
from models.survival_labels import convert_proximity_to_survival_labels

class BucketedBatchSampler(Sampler):
    """Batch sampler that enforces exact bucket quotas per batch."""
    
    def __init__(self, buckets, counts, batch_size, drop_last=True, seed=1337, epoch_length=None):
        self.buckets = {k: v[:] for k, v in buckets.items()}
        self.counts = counts  # dict like {"target":6, "near":6, "far":20}
        self.batch_size = batch_size
        self.drop_last = drop_last
        self.rng = random.Random(seed)
        
        # Set reasonable epoch length based on data size
        total_examples = sum(len(v) for v in self.buckets.values())
        if epoch_length is None:
            # Default: one pass through the data with balanced sampling
            self.epoch_length = total_examples // batch_size
        else:
            self.epoch_length = epoch_length
        
        print(f"BucketedBatchSampler: {total_examples} examples, epoch_length={self.epoch_length} batches")

        # shuffle each bucket initially
        for k in self.buckets:
            self.rng.shuffle(self.buckets[k])
        self.ptr = {k: 0 for k in self.buckets}

    def __iter__(self):
        # Reset pointers at start of each epoch
        self.ptr = {k: 0 for k in self.buckets}
        for k in self.buckets:
            self.rng.shuffle(self.buckets[k])
            
        batches_yielded = 0
        while batches_yielded < self.epoch_length:
            batch = []
            for k, n in self.counts.items():
                need = n
                while need > 0:
                    # recycle if we run out
                    if self.ptr[k] >= len(self.buckets[k]):
                        self.rng.shuffle(self.buckets[k])
                        self.ptr[k] = 0
                    take = min(need, len(self.buckets[k]) - self.ptr[k])
                    batch.extend(self.buckets[k][self.ptr[k]: self.ptr[k]+take])
                    self.ptr[k] += take
                    need -= take
            
            if len(batch) == self.batch_size:
                self.rng.shuffle(batch)  # shuffle the final batch
                yield batch
                batches_yielded += 1
            elif not self.drop_last and len(batch) > 0:
                yield batch
                batches_yielded += 1
            else:
                # Skip incomplete batches when drop_last=True
                break

    def __len__(self):
        return self.epoch_length

class SurvivalDataset(Dataset):
    """Dataset for discrete time-to-event survival modeling."""
    
    def __init__(self, jsonl_path: str, seq_len: int = 256, max_examples: int = None, max_horizon: int = 60):
        self.seq_len = seq_len
        self.max_horizon = max_horizon
        self.examples = []
        self.token_to_id = {}
        self.id_to_token = {}
        
        print(f"Loading survival data from {jsonl_path}...")
        
        with open(jsonl_path, 'r') as f:
            for i, line in enumerate(f):
                if max_examples and i >= max_examples:
                    break
                    
                if line.strip():
                    data = json.loads(line)
                    
                    # Extract token ID
                    trade_key = data['trade_key']
                    token = trade_key.split('|')[1]  # Extract token from trade_key
                    
                    if token not in self.token_to_id:
                        token_id = len(self.token_to_id)
                        self.token_to_id[token] = token_id
                        self.id_to_token[token_id] = token
                    
                    # Extract and validate features
                    features = np.array(data['features'], dtype=np.float32)
                    
                    # Handle variable-length sequences by padding/truncating to seq_len
                    if len(features) < seq_len:
                        # Pad by repeating the last timestep
                        feature_dim = features.shape[1] if len(features) > 0 else 26
                        last_timestep = features[-1] if len(features) > 0 else np.zeros(feature_dim)
                        padding_needed = seq_len - len(features)
                        padding = np.tile(last_timestep.reshape(1, -1), (padding_needed, 1))
                        features = np.concatenate([features, padding], axis=0)
                    elif len(features) > seq_len:
                        # Truncate to last seq_len timesteps
                        features = features[-seq_len:]
                    
                    # Use real time-to-bottom labels from Rust processor
                    time_to_bottom = data.get('time_to_bottom', self.max_horizon + 1)
                    censored = data.get('censored', True)
                    is_action_time = data.get('is_action_time', False)
                    
                    # Clamp time_to_bottom to valid range for our model
                    if time_to_bottom > self.max_horizon:
                        time_to_bottom = self.max_horizon + 1
                        censored = True
                    
                    # Assign bucket_id using same logic as samplers
                    # 0=target, 1=near, 2=far
                    if censored or time_to_bottom > 12:
                        bucket_id = 2  # far
                    elif 4 <= time_to_bottom <= 7:
                        bucket_id = 0  # target
                    elif (1 <= time_to_bottom <= 3) or (8 <= time_to_bottom <= 12):
                        bucket_id = 1  # near
                    else:
                        bucket_id = 2  # far fallback
                    
                    self.examples.append({
                        'features': features,
                        'time_to_bottom': time_to_bottom,
                        'censored': censored,
                        'is_action_time': is_action_time,
                        'token_id': self.token_to_id[token],
                        'token': token,
                        'trade_key': data['trade_key'],
                        'current_price': data.get('current_price', 0.0),
                        'bucket_id': bucket_id
                    })
        
        print(f"Loaded {len(self.examples)} examples from {len(self.token_to_id)} tokens")
        
        # Debug: check bucket distribution
        if self.examples:
            bucket_counts = [0, 0, 0]  # target, near, far
            for ex in self.examples:
                bucket_counts[ex['bucket_id']] += 1
            total = len(self.examples)
            print(f"Dataset bucket distribution: target={bucket_counts[0]/total:.3f} ({bucket_counts[0]}), "
                  f"near={bucket_counts[1]/total:.3f} ({bucket_counts[1]}), "
                  f"far={bucket_counts[2]/total:.3f} ({bucket_counts[2]})")
            
            print(f"Sample time_to_bottom values: {[ex['time_to_bottom'] for ex in self.examples[:5]]}")
            print(f"Sample bucket_id values: {[ex['bucket_id'] for ex in self.examples[:5]]}")
            print(f"Sample censored values: {[ex['censored'] for ex in self.examples[:5]]}")
            print(f"Sample is_action_time values: {[ex['is_action_time'] for ex in self.examples[:5]]}")
            print(f"Max horizon used: {self.max_horizon}")
            
            # Show proximity score distribution
            if 'proximity_score' in self.examples[0]:
                proximity_scores = []
                with open(jsonl_path, 'r') as f:
                    for i, line in enumerate(f):
                        if i >= 10:  # Check first 10 examples
                            break
                        if line.strip():
                            data = json.loads(line)
                            proximity_scores.append(data.get('proximity_score', 0.0))
                print(f"Sample proximity scores: {proximity_scores}")
                print(f"Proximity score range: {min(proximity_scores):.3f} - {max(proximity_scores):.3f}")
        
        # Analyze dataset
        self._analyze_dataset()
    
    def _analyze_dataset(self):
        """Analyze dataset characteristics."""
        if not self.examples:
            return
        
        time_to_bottom = [ex['time_to_bottom'] for ex in self.examples]
        censored = [ex['censored'] for ex in self.examples]
        action_times = [ex['is_action_time'] for ex in self.examples]
        
        print(f"\nDataset Analysis:")
        print(f"  Total examples: {len(self.examples)}")
        print(f"  Unique tokens: {len(self.token_to_id)}")
        print(f"  Censored rate: {np.mean(censored):.3f}")
        print(f"  Action time rate: {np.mean(action_times):.3f}")
        
        # Time-to-bottom distribution
        valid_times = [t for t, c in zip(time_to_bottom, censored) if not c]
        if valid_times:
            print(f"  Time-to-bottom stats:")
            print(f"    Mean: {np.mean(valid_times):.2f}")
            print(f"    Median: {np.median(valid_times):.2f}")
            print(f"    Min: {np.min(valid_times)}")
            print(f"    Max: {np.max(valid_times)}")
        
        # Token distribution
        token_counts = defaultdict(int)
        for ex in self.examples:
            token_counts[ex['token']] += 1
        
        print(f"  Token distribution:")
        for token, count in sorted(token_counts.items(), key=lambda x: x[1], reverse=True)[:5]:
            print(f"    {token[:8]}: {count} examples")
    
    def __len__(self):
        return len(self.examples)
    
    def __getitem__(self, idx):
        example = self.examples[idx]
        
        return {
            'features': torch.FloatTensor(example['features']),
            'time_to_bottom': torch.LongTensor([example['time_to_bottom']]),
            'censored': torch.BoolTensor([example['censored']]),
            'is_action_time': torch.BoolTensor([example['is_action_time']]),
            'token_id': torch.LongTensor([example['token_id']]),
            'trade_key': example['trade_key'],
            'current_price': torch.FloatTensor([example['current_price']]),
            'bucket_id': torch.LongTensor([example['bucket_id']])
        }

class MaskedSpanDataset(Dataset):
    """Dataset for masked span pretraining."""
    
    def __init__(self, survival_dataset: SurvivalDataset, mask_prob: float = 0.15, 
                 min_span_length: int = 8, max_span_length: int = 32):
        self.survival_dataset = survival_dataset
        self.mask_prob = mask_prob
        self.min_span_length = min_span_length
        self.max_span_length = max_span_length
    
    def __len__(self):
        return len(self.survival_dataset)
    
    def __getitem__(self, idx):
        example = self.survival_dataset[idx]
        features = example['features']  # [T, D]
        T, D = features.shape
        
        # Create masked version
        masked_features = features.clone()
        mask = torch.zeros(T, dtype=torch.bool)
        
        # Sample spans to mask
        current_pos = 0
        while current_pos < T:
            if np.random.random() < self.mask_prob:
                # Sample span length
                span_length = np.random.randint(self.min_span_length, 
                                              min(self.max_span_length, T - current_pos) + 1)
                
                # Mask the span
                end_pos = min(current_pos + span_length, T)
                mask[current_pos:end_pos] = True
                masked_features[current_pos:end_pos] = 0.0  # Zero masking
                
                current_pos = end_pos
            else:
                current_pos += 1
        
        return {
            'original_features': features,
            'masked_features': masked_features,
            'mask': mask,
            'token_id': example['token_id']
        }

class SurvivalTrainer:
    """Three-stage trainer for discrete time-to-event modeling."""
    
    def __init__(self, 
                 data_path: str,
                 output_dir: str,
                 seq_len: int = 256,
                 d_model: int = 128,
                 n_blocks: int = 8,
                 max_horizon: int = 24,
                 target_offset: int = 5):
        
        self.data_path = data_path
        self.output_dir = output_dir
        self.seq_len = seq_len
        self.d_model = d_model
        self.n_blocks = n_blocks
        self.max_horizon = max_horizon
        self.target_offset = target_offset
        
        os.makedirs(output_dir, exist_ok=True)
        
        # Load dataset
        self.dataset = SurvivalDataset(data_path, seq_len=seq_len, max_horizon=max_horizon)
        self.n_tokens = len(self.dataset.token_to_id)
        self.input_dim = self.dataset.examples[0]['features'].shape[1]
        
        print(f"Dataset loaded: {len(self.dataset)} examples")
        print(f"Input dim: {self.input_dim}, Tokens: {self.n_tokens}")
        
        # Device
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        print(f"Using device: {self.device}")
        
        # Model
        self.model = TokenInvariantTCN(
            input_dim=self.input_dim,
            d_model=d_model,
            n_blocks=n_blocks,
            dropout=0.15,
            max_horizon=max_horizon,
            n_tokens=self.n_tokens
        ).to(self.device)
        
        print(f"Model created with {sum(p.numel() for p in self.model.parameters())} parameters")
        
        # Loss function
        self.survival_loss = SurvivalLoss(
            target_offset=target_offset,
            max_horizon=max_horizon,
            lambda_rank=0.5
        )
    
    def stage_0_pretrain(self, epochs: int = 5, lr: float = 3e-4):
        """Stage 0: Masked span modeling pretraining."""
        print(f"\n{'='*60}")
        print(f"STAGE 0: MASKED SPAN PRETRAINING")
        print(f"{'='*60}")
        
        # Create masked dataset
        masked_dataset = MaskedSpanDataset(self.dataset)
        train_size = int(0.9 * len(masked_dataset))
        val_size = len(masked_dataset) - train_size
        train_masked, val_masked = torch.utils.data.random_split(masked_dataset, [train_size, val_size])
        
        train_loader = DataLoader(train_masked, batch_size=32, shuffle=True, num_workers=0)
        val_loader = DataLoader(val_masked, batch_size=64, shuffle=False, num_workers=0)
        
        # Optimizer
        optimizer = optim.AdamW(self.model.parameters(), lr=lr, weight_decay=1e-2)
        scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs * len(train_loader))
        
        # Reconstruction loss
        reconstruction_loss = nn.MSELoss()
        
        best_val_loss = float('inf')
        
        for epoch in range(epochs):
            print(f"\nPretraining Epoch {epoch+1}/{epochs}")
            
            # Training
            self.model.train()
            train_losses = []
            
            for batch_idx, batch in enumerate(train_loader):
                optimizer.zero_grad()
                
                masked_features = batch['masked_features'].to(self.device)
                original_features = batch['original_features'].to(self.device)
                mask = batch['mask'].to(self.device)
                token_ids = batch['token_id'].squeeze(-1).to(self.device)
                
                # Forward pass (no survival head, just get representations)
                outputs = self.model(masked_features, token_ids=token_ids, lambda_adv=0.0)
                representations = outputs['representations']  # [B, T, D]
                
                # Reconstruct masked positions
                reconstruction_head = nn.Linear(self.d_model, self.input_dim).to(self.device)
                reconstructed = reconstruction_head(representations)
                
                # Loss only on masked positions
                mask_expanded = mask.unsqueeze(-1).expand_as(original_features)
                if mask_expanded.any():
                    loss = reconstruction_loss(
                        reconstructed[mask_expanded], 
                        original_features[mask_expanded]
                    )
                else:
                    loss = torch.tensor(0.0, device=self.device)
                
                loss.backward()
                torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=1.0)
                optimizer.step()
                scheduler.step()
                
                train_losses.append(loss.item())
                
                if batch_idx % 50 == 0:
                    print(f"  Batch {batch_idx}: Loss = {loss.item():.4f}")
            
            # Validation
            self.model.eval()
            val_losses = []
            
            with torch.no_grad():
                for batch in val_loader:
                    masked_features = batch['masked_features'].to(self.device)
                    original_features = batch['original_features'].to(self.device)
                    mask = batch['mask'].to(self.device)
                    token_ids = batch['token_id'].squeeze(-1).to(self.device)
                    
                    outputs = self.model(masked_features, token_ids=token_ids, lambda_adv=0.0)
                    representations = outputs['representations']
                    
                    reconstructed = reconstruction_head(representations)
                    
                    mask_expanded = mask.unsqueeze(-1).expand_as(original_features)
                    if mask_expanded.any():
                        loss = reconstruction_loss(
                            reconstructed[mask_expanded], 
                            original_features[mask_expanded]
                        )
                        val_losses.append(loss.item())
            
            # Restore training mode
            self.model.train()
            
            avg_train_loss = np.mean(train_losses)
            avg_val_loss = np.mean(val_losses) if val_losses else float('inf')
            
            print(f"  Train Loss: {avg_train_loss:.4f}")
            print(f"  Val Loss: {avg_val_loss:.4f}")
            
            # Save best model
            if avg_val_loss < best_val_loss:
                best_val_loss = avg_val_loss
                torch.save(self.model.state_dict(), 
                          os.path.join(self.output_dir, "pretrained_model.pt"))
                print(f"  New best pretrained model saved!")
        
        print(f"Pretraining completed. Best val loss: {best_val_loss:.4f}")
    
    def stage_1_supervised(self, epochs: int = 20, lr: float = 3e-4):
        """Stage 1: Supervised survival training."""
        print(f"\n{'='*60}")
        print(f"STAGE 1: SUPERVISED SURVIVAL TRAINING")
        print(f"{'='*60}")
        
        # Load pretrained weights if available
        pretrained_path = os.path.join(self.output_dir, "pretrained_model.pt")
        if os.path.exists(pretrained_path):
            self.model.load_state_dict(torch.load(pretrained_path, map_location=self.device))
            print("Loaded pretrained weights")
        
        # Token-held-out validation split
        train_dataset, val_dataset = self._create_token_split()
        
        # Create balanced batches (60% near bottoms, 40% negative)
        train_loader = self._create_balanced_loader(train_dataset, batch_size=16)
        val_loader = DataLoader(val_dataset, batch_size=32, shuffle=False, num_workers=0)
        
        # Optimizer with warmup and cosine annealing
        optimizer = optim.AdamW(self.model.parameters(), lr=lr, weight_decay=1e-2)
        
        # Calculate total training steps for warmup
        total_steps = epochs * len(train_loader)
        warmup_steps = 2000  # 2k warmup steps as requested
        
        # Warmup then cosine annealing scheduler
        from torch.optim.lr_scheduler import SequentialLR, LinearLR, CosineAnnealingLR
        
        warmup_scheduler = LinearLR(optimizer, start_factor=1e-3, total_iters=warmup_steps)
        cosine_scheduler = CosineAnnealingLR(optimizer, T_max=total_steps - warmup_steps, eta_min=3e-5)
        scheduler = SequentialLR(optimizer, [warmup_scheduler, cosine_scheduler], milestones=[warmup_steps])
        
        best_f1 = 0.0
        best_f1_at_5ffr = 0.0
        
        for epoch in range(epochs):
            print(f"\nSupervised Epoch {epoch+1}/{epochs}")
            
            # Training
            self.model.train()
            train_losses = []
            
            for batch_idx, batch in enumerate(train_loader):
                optimizer.zero_grad()
                
                features = batch['features'].to(self.device)
                time_to_bottom = batch['time_to_bottom'].squeeze(-1).to(self.device)
                censored = batch['censored'].squeeze(-1).to(self.device)
                token_ids = batch['token_id'].squeeze(-1).to(self.device)
                bucket_ids = batch['bucket_id'].squeeze(-1).to(self.device)
                
                # Forward pass
                outputs = self.model(features, token_ids=token_ids, lambda_adv=0.05)
                
                # Progressive loss schedule for supervised training
                # Epochs 1-8: Survival NLL only + entropy regularization (1-5)
                # Epochs 9-20: Add small ranking loss
                ranking_weight = 0.05 if epoch >= 8 else 0.0
                band_suppress_weight = 0.0  # No band suppress in supervised
                entropy_weight = 1e-3 if epoch < 5 else 0.0
                
                # Survival loss
                targets = {
                    'time_to_bottom': time_to_bottom,
                    'censored': censored,
                    'bucket_id': bucket_ids
                }
                
                loss_dict = self.survival_loss(outputs, targets, 
                                             ranking_weight=ranking_weight,
                                             band_suppress_weight=band_suppress_weight,
                                             entropy_weight=entropy_weight)
                total_loss = loss_dict['total_loss']
                
                # Skip backprop if loss is zero (all censored examples) or NaN
                if total_loss.item() > 0.0 and total_loss.requires_grad and not torch.isnan(total_loss):
                    total_loss.backward()
                    torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=1.0)
                    optimizer.step()
                    scheduler.step()
                else:
                    if torch.isnan(total_loss):
                        print(f"    Skipping batch {batch_idx}: NaN loss detected")
                    else:
                        print(f"    Skipping batch {batch_idx}: zero loss (all censored)")
                    continue
                
                train_losses.append(total_loss.item())
                
                if batch_idx % 20 == 0:
                    print(f"  Batch {batch_idx}: Total={total_loss.item():.4f}, "
                          f"Survival={loss_dict['survival_loss'].item():.4f}, "
                          f"Ranking={loss_dict['ranking_loss'].item():.4f} (w={ranking_weight:.3f}), "
                          f"Entropy={loss_dict['entropy_loss'].item():.4f} (w={entropy_weight:.4f})")
            
            # Validation and timing evaluation
            val_metrics = self._evaluate_comprehensive(val_loader)
            avg_train_loss = np.mean(train_losses)
            
            print(f"  Train Loss: {avg_train_loss:.4f}")
            print(f"  Validation Metrics:")
            print(f"    Exact Accuracy: {val_metrics['exact_accuracy']*100:.1f}%")
            print(f"    ±1 Accuracy: {val_metrics['plus_minus_1_accuracy']*100:.1f}%")
            print(f"    MAE: {val_metrics['mae']:.2f} timesteps")
            print(f"    Random Baseline: {val_metrics['rand_baseline']:.3f}")
            print(f"    Best tau: {val_metrics['best_tau']:.3f} (F1={val_metrics['best_f1']:.3f})")
            print(f"    Best: P={val_metrics['best_precision']*100:.1f}%, R={val_metrics['best_recall']*100:.1f}%, FFR={val_metrics['best_false_fire_rate']*100:.1f}%")
            print(f"    At 5% FFR: tau={val_metrics['tau_at_5pct_ffr']:.3f}, P={val_metrics['precision_at_5pct_ffr']*100:.1f}%, R={val_metrics['recall_at_5pct_ffr']*100:.1f}%, F1={val_metrics['f1_at_5pct_ffr']:.3f}")
            print(f"    At 1% FFR: tau={val_metrics['tau_at_1pct_ffr']:.3f}, P={val_metrics['precision_at_1pct_ffr']*100:.1f}%, R={val_metrics['recall_at_1pct_ffr']*100:.1f}%, F1={val_metrics['f1_at_1pct_ffr']:.3f}")
            
            # Log to file - convert all values to regular Python types for JSON serialization
            log_entry = {
                'epoch': epoch + 1,
                'train_loss': float(avg_train_loss),
                'val_exact_accuracy': float(val_metrics['exact_accuracy'] * 100),
                'val_plus_minus_1_accuracy': float(val_metrics['plus_minus_1_accuracy'] * 100),
                'val_mae': float(val_metrics['mae']),
                'best_tau': float(val_metrics['best_tau']),
                'best_f1': float(val_metrics['best_f1']),
                'best_precision': float(val_metrics['best_precision']),
                'best_recall': float(val_metrics['best_recall']),
                'false_fire_rate': float(val_metrics['best_false_fire_rate']),
                'valid_events_rate_pct': float(val_metrics['valid_events_rate'] * 100)
            }
            
            log_path = os.path.join(self.output_dir, "training_log.jsonl")
            with open(log_path, 'a') as f:
                import json
                f.write(json.dumps(log_entry) + '\n')
            
            # Save best models based on F1 scores
            f1_score = val_metrics['best_f1']
            f1_at_5ffr = val_metrics['f1_at_5pct_ffr']
            
            # Save best F1 model
            if f1_score > best_f1:
                best_f1 = f1_score
                torch.save(self.model.state_dict(), 
                          os.path.join(self.output_dir, "supervised_best.pt"))
                print(f"  [SAVED F1] Best F1 model saved! F1: {f1_score:.3f}, tau: {val_metrics['best_tau']:.3f}")
            
            # Save best F1@5%FFR model
            if f1_at_5ffr > best_f1_at_5ffr:
                best_f1_at_5ffr = f1_at_5ffr
                torch.save(self.model.state_dict(), 
                          os.path.join(self.output_dir, "supervised_ffr5_best.pt"))
                print(f"  [SAVED FFR5] Best F1@5%FFR model saved! F1@5%FFR: {f1_at_5ffr:.3f}, tau: {val_metrics['tau_at_5pct_ffr']:.3f}")
                
            # Always save final model
            if epoch == epochs - 1:
                torch.save(self.model.state_dict(), 
                          os.path.join(self.output_dir, "supervised_final.pt"))
                print(f"  [FINAL] Final supervised model saved!")
        
        print(f"Supervised training completed. Best F1: {best_f1:.3f}, Best F1@5%FFR: {best_f1_at_5ffr:.3f}")
    
    def stage_2_robustness(self, epochs: int = 10, lr: float = 1e-4):
        """Stage 2: Robustness fine-tuning with adversarial training."""
        print(f"\n{'='*60}")
        print(f"STAGE 2: ROBUSTNESS FINE-TUNING")
        print(f"{'='*60}")
        
        # Load best supervised weights (prefer F1@5%FFR, fallback to F1 best)
        supervised_ffr5_path = os.path.join(self.output_dir, "supervised_ffr5_best.pt")
        supervised_best_path = os.path.join(self.output_dir, "supervised_best.pt")
        
        if os.path.exists(supervised_ffr5_path):
            self.model.load_state_dict(torch.load(supervised_ffr5_path, map_location=self.device))
            print("Loaded FFR@5% constrained supervised weights (preferred)")
        elif os.path.exists(supervised_best_path):
            self.model.load_state_dict(torch.load(supervised_best_path, map_location=self.device))
            print("Loaded best F1 supervised weights (fallback)")
        else:
            print("Warning: No supervised weights found, starting from scratch")
        
        # Split dataset with group awareness
        train_size = int(0.8 * len(self.dataset))
        val_size = len(self.dataset) - train_size
        train_dataset, val_dataset = torch.utils.data.random_split(self.dataset, [train_size, val_size])
        
        train_loader = self._create_robustness_loader(train_dataset, batch_size=16)
        val_loader = DataLoader(val_dataset, batch_size=32, shuffle=False, num_workers=0)
        
        # Optimizer
        optimizer = optim.AdamW(self.model.parameters(), lr=lr, weight_decay=1e-2)
        
        best_f1 = 0.0
        best_f1_at_5ffr = 0.0
        # Disable token adversary when tokens=1
        lambda_adv = 0.0 if self.n_tokens < 2 else 0.03  # Reduced from 0.1
        
        for epoch in range(epochs):
            print(f"\nRobustness Epoch {epoch+1}/{epochs}")
            
            # Training with adversarial loss
            self.model.train()
            train_losses = []
            token_adv_losses = []
            
            for batch_idx, batch in enumerate(train_loader):
                optimizer.zero_grad()
                
                features = batch['features'].to(self.device)
                time_to_bottom = batch['time_to_bottom'].squeeze(-1).to(self.device)
                censored = batch['censored'].squeeze(-1).to(self.device)
                token_ids = batch['token_id'].squeeze(-1).to(self.device)
                bucket_ids = batch['bucket_id'].squeeze(-1).to(self.device)
                
                # Apply data augmentation
                features = self._apply_augmentation(features)
                
                # Forward pass with adversarial training
                outputs = self.model(features, token_ids=token_ids, lambda_adv=lambda_adv)
                
                # Robustness loss: survival + band suppression (no ranking)
                targets = {
                    'time_to_bottom': time_to_bottom,
                    'censored': censored,
                    'bucket_id': bucket_ids
                }
                
                ranking_weight = 0.0  # No ranking in robustness
                band_suppress_weight = 0.02  # Gentle band suppression weight (reduced to prevent bulldozing)
                entropy_weight = 0.0  # No entropy regularization
                kl_far_weight = 0.003  # Very light KL far loss weight (reduced further)
                temperature = 0.90  # Mild sharpening for losses
                
                loss_dict = self.survival_loss(outputs, targets,
                                             ranking_weight=ranking_weight,
                                             band_suppress_weight=band_suppress_weight,
                                             entropy_weight=entropy_weight,
                                             kl_far_weight=kl_far_weight,
                                             temperature=temperature)
                survival_loss = loss_dict['total_loss']
                token_adv_loss = outputs['token_adv_loss']
                
                # Adjust token_adv weight slightly as recommended
                token_adv_weight = 0.01  # Reduced from lambda_adv to prevent nudging distributions too hard
                total_loss = survival_loss + token_adv_weight * token_adv_loss
                
                # Check for NaN and skip if detected
                if torch.isnan(total_loss):
                    print(f"    Skipping batch {batch_idx}: NaN loss detected in robustness training")
                    continue
                    
                total_loss.backward()
                torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=0.5)
                optimizer.step()
                
                train_losses.append(survival_loss.item())
                if isinstance(token_adv_loss, torch.Tensor):
                    token_adv_losses.append(token_adv_loss.item())
                else:
                    token_adv_losses.append(float(token_adv_loss))
                
                if batch_idx % 20 == 0:
                    token_adv_val = token_adv_loss.item() if isinstance(token_adv_loss, torch.Tensor) else float(token_adv_loss)
                    print(f"  Batch {batch_idx}: Survival={loss_dict['survival_loss'].item():.4f}, "
                          f"BandSuppress={loss_dict['band_suppress_loss'].item():.4f}, "
                          f"KL_Far={loss_dict['kl_far_loss'].item():.4f}, "
                          f"TokenAdv={token_adv_val:.4f}")
                    
                    # Sanity check: band probabilities by mask
                    if batch_idx % 100 == 0:  # Less frequent for cleaner logs
                        with torch.no_grad():
                            # Use dataset bucket IDs instead of recomputing from ttb
                            bucket = bucket_ids.long()  # [B] - 0=target, 1=near, 2=far
                            cens = censored.float()    # [B]
                            
                            target_mask = (bucket == 0).float()
                            near_mask = (bucket == 1).float()
                            far_mask = ((bucket == 2) | (cens > 0)).float()  # treat censored as far
                            
                            # Per-batch bucket counts (should match quotas)
                            print(f"    [BUCKET COUNTS] target={int(target_mask.sum())}, "
                                  f"near={int(near_mask.sum())}, far={int(far_mask.sum())}")
                            
                            # Band probabilities by group
                            pmf_eval = outputs['pmf'][:, -1, :]  # [B, K] - natural softmax
                            band_idx = torch.tensor([3, 4, 5, 6], device=pmf_eval.device)
                            p_band = pmf_eval.index_select(1, band_idx).sum(1)  # [B]
                            
                            def mean_by_mask(mask, x):
                                m = (mask > 0).float()
                                return float((x * m).sum() / (m.sum() + 1e-6)) if m.sum() > 0 else 0.0
                            
                            print(f"    [SANITY] p_band by group: target={mean_by_mask(target_mask, p_band):.3f}, "
                                  f"near={mean_by_mask(near_mask, p_band):.3f}, "
                                  f"far={mean_by_mask(far_mask, p_band):.3f}")
            
            # Validation
            val_metrics = self._evaluate_comprehensive(val_loader)
            avg_train_loss = np.mean(train_losses)
            avg_token_adv = np.mean(token_adv_losses)
            
            print(f"  Train Loss: {avg_train_loss:.4f}")
            print(f"  Token Adv Loss: {avg_token_adv:.4f}")
            print(f"  Validation Metrics:")
            print(f"    Exact Accuracy: {val_metrics['exact_accuracy']*100:.1f}%")
            print(f"    ±1 Accuracy: {val_metrics['plus_minus_1_accuracy']*100:.1f}%")
            print(f"    MAE: {val_metrics['mae']:.2f} timesteps")
            print(f"    Random Baseline: {val_metrics['rand_baseline']:.3f}")
            print(f"    Best tau: {val_metrics['best_tau']:.3f} (F1={val_metrics['best_f1']:.3f})")
            print(f"    Best: P={val_metrics['best_precision']*100:.1f}%, R={val_metrics['best_recall']*100:.1f}%, FFR={val_metrics['best_false_fire_rate']*100:.1f}%")
            print(f"    At 5% FFR: tau={val_metrics['tau_at_5pct_ffr']:.3f}, P={val_metrics['precision_at_5pct_ffr']*100:.1f}%, R={val_metrics['recall_at_5pct_ffr']*100:.1f}%, F1={val_metrics['f1_at_5pct_ffr']:.3f}")
            print(f"    At 1% FFR: tau={val_metrics['tau_at_1pct_ffr']:.3f}, P={val_metrics['precision_at_1pct_ffr']*100:.1f}%, R={val_metrics['recall_at_1pct_ffr']*100:.1f}%, F1={val_metrics['f1_at_1pct_ffr']:.3f}")
            
            # Save best models from robustness stage
            f1_score = val_metrics['best_f1']
            f1_at_5ffr = val_metrics['f1_at_5pct_ffr']
            
            # Save best F1 model
            if f1_score > best_f1:
                best_f1 = f1_score
                torch.save(self.model.state_dict(), 
                          os.path.join(self.output_dir, "robustness_best.pt"))
                print(f"  [SAVED F1] Best robust F1 model saved! F1: {f1_score:.3f}, tau: {val_metrics['best_tau']:.3f}")
            
            # Save best F1@5%FFR model
            if f1_at_5ffr > best_f1_at_5ffr:
                best_f1_at_5ffr = f1_at_5ffr
                torch.save(self.model.state_dict(), 
                          os.path.join(self.output_dir, "robustness_ffr5_best.pt"))
                print(f"  [SAVED FFR5] Best robust F1@5%FFR model saved! F1@5%FFR: {f1_at_5ffr:.3f}, tau: {val_metrics['tau_at_5pct_ffr']:.3f}")
                
            # Always save final model
            if epoch == epochs - 1:
                torch.save(self.model.state_dict(), 
                          os.path.join(self.output_dir, "final_model.pt"))
                print(f"  [FINAL] Final model saved!")
        
        print(f"Robustness training completed. Best F1: {best_f1:.3f}, Best F1@5%FFR: {best_f1_at_5ffr:.3f}")
    
    def visualize_predictions(self, num_examples: int = 5):
        """Create price graphs showing model buy predictions and 2s after buy point."""
        import matplotlib.pyplot as plt
        
        # Load the best final model
        final_model_path = os.path.join(self.output_dir, "final_model.pt")
        if not os.path.exists(final_model_path):
            print("No final model found for visualization")
            return
        
        self.model.load_state_dict(torch.load(final_model_path, map_location=self.device))
        self.model.eval()
        
        # Get some validation examples with action times
        val_examples = []
        for ex in self.dataset.examples:
            if ex['is_action_time'] and len(val_examples) < num_examples:
                val_examples.append(ex)
        
        if not val_examples:
            print("No action time examples found for visualization")
            return
        
        plt.figure(figsize=(15, 3 * num_examples))
        
        for i, example in enumerate(val_examples):
            features = torch.FloatTensor(example['features']).unsqueeze(0).to(self.device)  # [1, T, D]
            token_id = torch.LongTensor([example['token_id']]).to(self.device)
            
            with torch.no_grad():
                outputs = self.model(features, token_ids=token_id, lambda_adv=0.0)
                pmf = outputs['pmf']  # [1, T, K]
                pmf_current = pmf[0, -1, :]  # [K] - prediction at current time
                
                # Get prediction (expected time to bottom)
                offsets = torch.arange(1, len(pmf_current)+1, device=self.device).float()
                predicted_ttb = (pmf_current * offsets).sum().item()
                
                # Extract price sequence from features and scale to meaningful values
                # Features are heavily normalized - let's scale them to a meaningful range
                raw_prices = features[0, :, 0].cpu().numpy()  # [T]
                
                # DEBUG: Print price data structure
                print(f"  [DEBUG] Example {i+1}:")
                print(f"    Raw price range: {raw_prices.min():.2e} to {raw_prices.max():.2e}")
                print(f"    Current price: {example['current_price']:.2e}")
                print(f"    Features shape: {features.shape}")
                print(f"    First 5 raw prices: {raw_prices[:5]}")
                print(f"    Last 5 raw prices: {raw_prices[-5:]}")
                
                # Check for flat/constant periods and find volatile region
                price_changes = np.abs(np.diff(raw_prices))
                constant_periods = np.sum(price_changes < 1e-12)
                print(f"    Constant periods: {constant_periods}/{len(price_changes)} ({100*constant_periods/len(price_changes):.1f}%)")
                
                # Find the last period with actual price movement (volatile region)
                change_threshold = price_changes.max() * 0.01 if price_changes.max() > 0 else 1e-10
                volatile_mask = price_changes > change_threshold
                
                if volatile_mask.any():
                    # Find the last volatile period before the action time
                    last_volatile_idx = np.where(volatile_mask)[0][-1] + 1  # +1 because diff reduces length by 1
                    # Show the volatile period plus a few timesteps before and after
                    start_idx = max(0, last_volatile_idx - 30)  # Show ~60s before volatile period
                    end_idx = len(raw_prices)  # Go to action time
                    
                    print(f"    Using volatile period: timesteps {start_idx}-{end_idx} (last {end_idx-start_idx} steps)")
                    crop_prices = raw_prices[start_idx:end_idx]
                    crop_start_time = start_idx
                else:
                    # No volatility detected, show last 32 timesteps
                    print(f"    WARNING: No volatility detected, showing last 32 timesteps")
                    crop_prices = raw_prices[-32:]
                    crop_start_time = len(raw_prices) - 32
                
                # Scale prices to a readable range relative to current price
                current_price = example['current_price'] 
                if current_price > 0:
                    # Normalize the cropped prices and scale around current price
                    price_range = crop_prices.max() - crop_prices.min()
                    if price_range > 0:
                        normalized_prices = (crop_prices - crop_prices.mean()) / price_range
                        # Scale to ±20% around current price for realistic visualization
                        prices = current_price * (1.0 + 0.2 * normalized_prices)
                    else:
                        prices = np.full_like(crop_prices, current_price)
                        print(f"    WARNING: No price variation in cropped region!")
                else:
                    # Fallback: just scale the raw values to a visible range
                    prices = crop_prices * 1e8  # Make it visible
                    print(f"    WARNING: Using fallback scaling!")
                
                # Create time axis (2-second timesteps, going backwards from action time)
                # The cropped region goes from -(len(prices)-1)*2 to 0 (action time)
                time_axis = np.arange(-(len(prices)-1)*2, 2, 2)  # End at t=0 (action time)
                
                plt.subplot(num_examples, 1, i+1)
                plt.plot(time_axis, prices, 'b-', linewidth=1, label='Price')
                
                # Mark model buy point (current time = t=0)
                buy_time = 0
                buy_price = prices[-1]
                plt.scatter([buy_time], [buy_price], color='red', s=100, marker='^', 
                           label=f'Model Buy (pred TTB: {predicted_ttb:.1f}s)', zorder=5)
                
                # Mark 2s after buy point
                after_buy_time = buy_time + 2
                plt.axvline(x=after_buy_time, color='green', linestyle='--', alpha=0.7, 
                           label='2s after buy')
                
                # Add actual time to bottom if available
                actual_ttb = example['time_to_bottom'] * 2  # Convert to seconds
                if not example['censored']:
                    actual_bottom_time = buy_time + actual_ttb
                    plt.axvline(x=actual_bottom_time, color='orange', linestyle=':', alpha=0.7,
                               label=f'Actual bottom ({actual_ttb}s)')
                
                plt.xlabel('Time relative to buy (seconds)')
                plt.ylabel('Price (scaled)')
                plt.title(f'Example {i+1}: {example["token"][:8]}... (Current: ${current_price:.2e})')
                plt.legend()
                plt.grid(True, alpha=0.3)
                
                # Set reasonable x-axis limits to show lead-up and aftermath
                plt.xlim(time_axis[0], max(after_buy_time + 10, actual_ttb + 5 if not example['censored'] else after_buy_time + 10))
        
        plt.tight_layout()
        viz_path = os.path.join(self.output_dir, "price_predictions.png")
        plt.savefig(viz_path, dpi=150, bbox_inches='tight')
        plt.close()  # Close the figure to free memory
        print(f"Price visualization saved to: {viz_path}")
    
    def _create_token_split(self):
        """Create token-held-out validation split for generalization testing."""
        # build indices once
        all_tokens = list(set([ex['token_id'].item() for ex in self.dataset]))
        rng = np.random.default_rng(0)
        val_tokens = set(rng.choice(all_tokens, size=max(2, len(all_tokens)//5), replace=False))

        train_idx = [i for i, ex in enumerate(self.dataset) if int(ex['token_id']) not in val_tokens]
        val_idx   = [i for i, ex in enumerate(self.dataset) if int(ex['token_id']) in val_tokens]

        train_dataset = torch.utils.data.Subset(self.dataset, train_idx)
        val_dataset   = torch.utils.data.Subset(self.dataset, val_idx)
        
        print(f"Token split: {len(all_tokens)} total tokens, {len(val_tokens)} in validation")
        print(f"Training: {len(train_dataset)} examples, Validation: {len(val_dataset)} examples")
        
        return train_dataset, val_dataset
    
    def _create_balanced_loader(self, dataset, batch_size: int):
        """Create balanced data loader with exact 20/20/60 target/near/far mix per batch."""
        # Step 1: Build per-token buckets
        token_buckets = defaultdict(lambda: {'target': [], 'near': [], 'far': []})
        
        for i in range(len(dataset)):
            ex = dataset[i]
            token_id = int(ex['token_id'].item())
            
            # Classify by time_to_bottom (Δ)
            y = int(ex['time_to_bottom'].item())
            censored = bool(ex['censored'].item())
            
            if censored or y > 12:
                bucket = 'far'
            elif 4 <= y <= 7:
                bucket = 'target'
            elif (1 <= y <= 3) or (8 <= y <= 12):
                bucket = 'near'
            else:
                bucket = 'far'  # fallback
            
            token_buckets[token_id][bucket].append(i)
        
        # Step 2: Interleave tokens to create balanced global buckets
        global_buckets = {'target': [], 'near': [], 'far': []}
        all_tokens = list(token_buckets.keys())
        token_ptrs = {token_id: {'target': 0, 'near': 0, 'far': 0} for token_id in all_tokens}
        
        # Round-robin token distribution for each bucket
        max_iterations = 10000  # prevent infinite loops
        
        for bucket_name in ['target', 'near', 'far']:
            for _ in range(max_iterations):
                added_this_round = False
                for token_id in all_tokens:
                    bucket_data = token_buckets[token_id][bucket_name]
                    ptr = token_ptrs[token_id][bucket_name]
                    
                    if ptr < len(bucket_data):
                        global_buckets[bucket_name].append(bucket_data[ptr])
                        token_ptrs[token_id][bucket_name] += 1
                        added_this_round = True
                
                if not added_this_round:
                    break
        
        # Step 3: Print distribution statistics
        total_examples = sum(len(bucket) for bucket in global_buckets.values())
        current_rates = {k: len(v)/total_examples for k, v in global_buckets.items()}
        
        print(f"Dataset bucket distribution: target={current_rates['target']:.3f}, "
              f"near={current_rates['near']:.3f}, far={current_rates['far']:.3f}")
        print(f"Bucket sizes: target={len(global_buckets['target'])}, "
              f"near={len(global_buckets['near'])}, far={len(global_buckets['far'])}")
        
        # Step 4: Create batch sampler with exact quotas
        # For batch_size=16: 3 target, 3 near, 8-10 far (adjust for stage)
        target_count = max(1, int(0.1875 * batch_size))  # ~3 for batch_size=16
        near_count = max(1, int(0.1875 * batch_size))    # ~3 for batch_size=16
        far_count = batch_size - target_count - near_count  # ~10 for batch_size=16
        
        bucket_counts = {'target': target_count, 'near': near_count, 'far': far_count}
        
        print(f"Per-batch quotas: target={target_count}, near={near_count}, far={far_count}")
        print(f"Effective rates: target={target_count/batch_size:.3f}, "
              f"near={near_count/batch_size:.3f}, far={far_count/batch_size:.3f}")
        
        # Verify buckets have enough data
        for bucket_name, count in bucket_counts.items():
            if len(global_buckets[bucket_name]) < count:
                print(f"WARNING: {bucket_name} bucket has only {len(global_buckets[bucket_name])} examples, need {count}")
        
        batch_sampler = BucketedBatchSampler(
            buckets=global_buckets,
            counts=bucket_counts,
            batch_size=batch_size,
            drop_last=True
        )
        
        return DataLoader(dataset, batch_sampler=batch_sampler, num_workers=0)
    
    def _create_robustness_loader(self, dataset, batch_size: int):
        """Create robustness data loader with adjusted quotas (target=3, near=3, far=8)."""
        # Step 1: Build per-token buckets (same as balanced loader)
        token_buckets = defaultdict(lambda: {'target': [], 'near': [], 'far': []})
        
        for i in range(len(dataset)):
            ex = dataset[i]
            token_id = int(ex['token_id'].item())
            
            # Classify by time_to_bottom (Δ)
            y = int(ex['time_to_bottom'].item())
            censored = bool(ex['censored'].item())
            
            if censored or y > 12:
                bucket = 'far'
            elif 4 <= y <= 7:
                bucket = 'target'
            elif (1 <= y <= 3) or (8 <= y <= 12):
                bucket = 'near'
            else:
                bucket = 'far'  # fallback
            
            token_buckets[token_id][bucket].append(i)
        
        # Step 2: Interleave tokens to create balanced global buckets
        global_buckets = {'target': [], 'near': [], 'far': []}
        all_tokens = list(token_buckets.keys())
        token_ptrs = {token_id: {'target': 0, 'near': 0, 'far': 0} for token_id in all_tokens}
        
        # Round-robin token distribution for each bucket
        max_iterations = 10000  # prevent infinite loops
        
        for bucket_name in ['target', 'near', 'far']:
            for _ in range(max_iterations):
                added_this_round = False
                for token_id in all_tokens:
                    bucket_data = token_buckets[token_id][bucket_name]
                    ptr = token_ptrs[token_id][bucket_name]
                    
                    if ptr < len(bucket_data):
                        global_buckets[bucket_name].append(bucket_data[ptr])
                        token_ptrs[token_id][bucket_name] += 1
                        added_this_round = True
                
                if not added_this_round:
                    break
        
        # Step 3: Print distribution statistics
        total_examples = sum(len(bucket) for bucket in global_buckets.values())
        current_rates = {k: len(v)/total_examples for k, v in global_buckets.items()}
        
        print(f"Robustness dataset bucket distribution: target={current_rates['target']:.3f}, "
              f"near={current_rates['near']:.3f}, far={current_rates['far']:.3f}")
        print(f"Bucket sizes: target={len(global_buckets['target'])}, "
              f"near={len(global_buckets['near'])}, far={len(global_buckets['far'])}")
        
        # Step 4: Create batch sampler with robustness-specific quotas
        # For batch_size=16: 3 target, 3 near, 8 far (reduces far dominance)
        target_count = 3
        near_count = 3  
        far_count = batch_size - target_count - near_count  # 8 for batch_size=16
        
        bucket_counts = {'target': target_count, 'near': near_count, 'far': far_count}
        
        print(f"Robustness per-batch quotas: target={target_count}, near={near_count}, far={far_count}")
        print(f"Robustness effective rates: target={target_count/batch_size:.3f}, "
              f"near={near_count/batch_size:.3f}, far={far_count/batch_size:.3f}")
        
        # Verify buckets have enough data
        for bucket_name, count in bucket_counts.items():
            if len(global_buckets[bucket_name]) < count:
                print(f"WARNING: {bucket_name} bucket has only {len(global_buckets[bucket_name])} examples, need {count}")
        
        batch_sampler = BucketedBatchSampler(
            buckets=global_buckets,
            counts=bucket_counts,
            batch_size=batch_size,
            drop_last=True
        )
        
        return DataLoader(dataset, batch_sampler=batch_sampler, num_workers=0)
    
    def _apply_augmentation(self, features):
        """Apply time warping and amplitude scaling augmentation."""
        # Simple augmentations - can be enhanced
        if np.random.random() < 0.3:
            # Small amplitude scaling
            scale = np.random.uniform(0.95, 1.05)
            features = features * scale
        
        return features
    
    def _evaluate_timing(self, val_loader):
        """Evaluate timing hit rate on validation set."""
        self.model.eval()
        hits = 0
        total_actions = 0
        
        with torch.no_grad():
            for batch in val_loader:
                features = batch['features'].to(self.device)
                time_to_bottom = batch['time_to_bottom'].squeeze(-1).to(self.device)
                is_action_time = batch['is_action_time'].squeeze(-1).to(self.device)
                token_ids = batch['token_id'].squeeze(-1).to(self.device)
                
                outputs = self.model(features, token_ids=token_ids, lambda_adv=0.0)
                pmf = outputs['pmf']  # [B, T, K]
                
                # Handle single prediction per example - use last timestep
                pmf_current = pmf[:, -1, :]  # [B, K] - predictions at current time
                
                # Find positions where we should take action
                action_positions = is_action_time.bool()
                
                if action_positions.any():
                    # Get predictions at action positions
                    action_pmf = pmf_current[action_positions]  # [N_actions, K]
                    
                    # Check if prediction is within ±1 of target offset (5)
                    target_region = torch.arange(4, 7, device=self.device)  # [4, 5, 6] (0-indexed)
                    target_prob = action_pmf[:, target_region].sum(dim=1)
                    
                    # Consider it a hit if target region has > 50% probability
                    threshold = 0.5
                    hits += (target_prob > threshold).sum().item()
                    total_actions += action_positions.sum().item()
        
        hit_rate = hits / max(total_actions, 1)
        return hit_rate
    
    def evaluate_pr(self, pmf_current, is_action_time, taus=None):
        """Evaluate precision, recall, F1 across multiple thresholds with baseline-aware calibration."""
        K = pmf_current.size(1)
        
        # Fixed band indices for target window [4,5,6,7] -> [3,4,5,6] (0-indexed)
        target_bins_t = [4, 5, 6, 7]  # time_to_bottom values
        band_idx = torch.tensor([t-1 for t in target_bins_t if 1 <= t <= K], 
                               device=self.device, dtype=torch.long)
        
        band_prob = pmf_current.index_select(1, band_idx).sum(dim=1)
        
        # Sanity check: PMF normalization
        assert torch.allclose(pmf_current.sum(dim=1), torch.ones(pmf_current.size(0), device=pmf_current.device), atol=1e-4), "PMF does not sum to 1"
        
        # Composite gate: band mass + mode in-band
        mode = pmf_current.argmax(dim=1)  # 0-indexed mode
        mode_in_band = torch.isin(mode, band_idx)  # Keep as boolean
        
        pos = is_action_time.bool()
        neg = ~pos
        
        # Calibrate tau above random baseline
        band_bins = len(band_idx)  # 4 for target window [4,5,6,7]
        rand_baseline = band_bins / K  # 4/24 = 0.167 for K=24
        
        if neg.any():
            neg_scores = band_prob[neg].detach().cpu().numpy()
            tau_at_5 = float(np.quantile(neg_scores, 0.95))  # 5% false fire rate
            tau_at_1 = float(np.quantile(neg_scores, 0.99))  # 1% false fire rate
        else:
            tau_at_5 = tau_at_1 = rand_baseline + 0.02
        
        if taus is None:
            # Never go below baseline
            taus = np.linspace(max(rand_baseline + 0.02, 0.20), 0.95, 16)
        
        out = []
        for t in taus:
            # Use composite condition: band_prob > tau AND mode_in_band
            fires_pos = ((band_prob[pos] > t) & mode_in_band[pos]).float().sum().item() if pos.any() else 0
            fires_neg = ((band_prob[neg] > t) & mode_in_band[neg]).float().sum().item() if neg.any() else 0
            
            P = fires_pos / max(fires_pos + fires_neg, 1)
            R = fires_pos / max(pos.sum().item(), 1)
            F1 = 2 * P * R / max(P + R, 1e-9)
            out.append({"tau": t, "precision": P, "recall": R, "f1": F1,
                        "false_fire_rate": fires_neg / max(neg.sum().item(), 1)})
        
        # Add calibrated operating points
        for tau_target, tau_val in [("5%_FFR", tau_at_5), ("1%_FFR", tau_at_1)]:
            fires_pos = ((band_prob[pos] > tau_val) & mode_in_band[pos]).float().sum().item() if pos.any() else 0
            fires_neg = ((band_prob[neg] > tau_val) & mode_in_band[neg]).float().sum().item() if neg.any() else 0
            
            P = fires_pos / max(fires_pos + fires_neg, 1)
            R = fires_pos / max(pos.sum().item(), 1)
            F1 = 2 * P * R / max(P + R, 1e-9)
            out.append({"tau": tau_val, "precision": P, "recall": R, "f1": F1,
                        "false_fire_rate": fires_neg / max(neg.sum().item(), 1),
                        "label": tau_target})
        
        return out, rand_baseline, tau_at_5, tau_at_1
    
    def _print_bucket_diagnostics(self, pmf_current, time_to_bottom, censored):
        """Print per-bucket diagnostics to verify bucket behaviors."""
        # Ensure we're in deterministic eval mode for diagnostics
        model_was_training = self.model.training
        self.model.eval()
        
        with torch.no_grad():
            # Fixed band indices for target window [4,5,6,7] -> [3,4,5,6] (0-indexed)
            target_bins_t = [4, 5, 6, 7]  # time_to_bottom values
            K = pmf_current.size(1)
            band_idx = torch.tensor([t-1 for t in target_bins_t if 1 <= t <= K], 
                                   device=pmf_current.device, dtype=torch.long)
            band_prob = pmf_current.index_select(1, band_idx).sum(dim=1)  # [B]
            
            pmax = pmf_current.max(dim=1).values  # [B] - max probability
            mode = pmf_current.argmax(dim=1)  # [B] - mode index (0-indexed)
            mode_in_band = torch.isin(mode, band_idx).float()  # [B] - convert to float for stats
            
            # Classify examples into buckets
            y = time_to_bottom  # [B]
            cens = censored     # [B]
            
            target_mask = (~cens) & (y >= 4) & (y <= 7)
            near_mask = (~cens) & ((y <= 3) | ((y >= 8) & (y <= 12)))
            far_mask = (cens) | (y > 12)
            
            # Convert to numpy for analysis
            bp = band_prob.cpu().numpy()
            pm = pmax.cpu().numpy()
            mib = mode_in_band.cpu().numpy()
            
            target_idx = target_mask.cpu().numpy()
            near_idx = near_mask.cpu().numpy()
            far_idx = far_mask.cpu().numpy()
        
        # Restore training mode if it was training
        if model_was_training:
            self.model.train()
        
        print("  [BUCKET DIAGNOSTICS]")
        for name, idx in [("target", target_idx), ("near", near_idx), ("far", far_idx)]:
            if idx.sum() > 0:
                print(f"    {name}: n={int(idx.sum())} band_prob={bp[idx].mean():.3f} "
                      f"pmax={pm[idx].mean():.3f} mode_in_band={mib[idx].mean():.3f}")
            else:
                print(f"    {name}: n=0 (no examples)")
        
        # Add percentile logging for overall sharpness visibility
        pmax_vals = torch.from_numpy(pm)
        if len(pmax_vals) > 0:
            q10, q50, q90 = torch.quantile(pmax_vals, torch.tensor([0.1, 0.5, 0.9])).tolist()
            print(f"    overall: band_prob={bp.mean():.3f} pmax={pm.mean():.3f} mode_in_band={mib.mean():.3f}")
            print(f"    pmax pct: 10%={q10:.3f}, 50%={q50:.3f}, 90%={q90:.3f}")
        else:
            print(f"    overall: band_prob={bp.mean():.3f} pmax={pm.mean():.3f} mode_in_band={mib.mean():.3f}")
    
    def _evaluate_comprehensive(self, val_loader):
        """Comprehensive evaluation with multiple metrics including precision/recall."""
        # Ensure model is in eval mode for deterministic predictions
        model_was_training = self.model.training
        self.model.eval()
        
        all_pmf_current = []
        all_is_action_time = []
        all_time_to_bottom = []
        all_censored = []
        prediction_errors = []
        valid_events = 0
        total_examples = 0
        correct_predictions = 0
        exact_predictions = 0
        
        with torch.no_grad():
            for batch in val_loader:
                features = batch['features'].to(self.device)
                time_to_bottom = batch['time_to_bottom'].squeeze(-1).to(self.device)
                censored = batch['censored'].squeeze(-1).to(self.device)
                is_action_time = batch['is_action_time'].squeeze(-1).to(self.device)
                token_ids = batch['token_id'].squeeze(-1).to(self.device)
                
                outputs = self.model(features, token_ids=token_ids, lambda_adv=0.0)
                pmf = outputs['pmf']  # [B, T, K]
                
                # Handle single prediction per example - use last timestep
                pmf_current = pmf[:, -1, :]  # [B, K] - predictions at current time
                
                all_pmf_current.append(pmf_current)
                all_is_action_time.append(is_action_time)
                all_time_to_bottom.append(time_to_bottom)
                all_censored.append(censored)
                
                B = pmf_current.size(0)
                total_examples += B
                
                # Calculate prediction accuracy for non-censored events
                valid_mask = ~censored & (time_to_bottom > 0) & (time_to_bottom <= pmf_current.size(1))
                valid_events += valid_mask.sum().item()
                
                if valid_mask.any():
                    # Get predicted time offsets using current time predictions
                    predicted_offsets = torch.argmax(pmf_current[valid_mask], dim=-1) + 1  # Convert to 1-indexed
                    actual_offsets = time_to_bottom[valid_mask]
                    
                    # Top-1 exact accuracy
                    exact_predictions += (predicted_offsets == actual_offsets).sum().item()
                    
                    # Calculate accuracy (within ±1 timesteps)
                    correct_predictions += (torch.abs(predicted_offsets - actual_offsets) <= 1).sum().item()
                    
                    # Calculate mean absolute error
                    errors = torch.abs(predicted_offsets.float() - actual_offsets.float())
                    prediction_errors.extend(errors.cpu().numpy())
        
        # Concatenate all batches
        all_pmf_current = torch.cat(all_pmf_current, dim=0)
        all_is_action_time = torch.cat(all_is_action_time, dim=0)
        all_time_to_bottom = torch.cat(all_time_to_bottom, dim=0)
        all_censored = torch.cat(all_censored, dim=0)
        
        # Per-bucket validation diagnostics
        self._print_bucket_diagnostics(all_pmf_current, all_time_to_bottom, all_censored)
        
        # Evaluate precision/recall at multiple thresholds
        pr_results, rand_baseline, tau_at_5, tau_at_1 = self.evaluate_pr(all_pmf_current, all_is_action_time)
        
        # Find best F1 threshold (exclude labeled calibration points)
        sweep_results = [r for r in pr_results if 'label' not in r]
        best_f1_result = max(sweep_results, key=lambda x: x['f1'])
        
        # Extract calibrated operating points
        tau_5_result = next((r for r in pr_results if r.get('label') == '5%_FFR'), best_f1_result)
        tau_1_result = next((r for r in pr_results if r.get('label') == '1%_FFR'), best_f1_result)
        
        exact_accuracy = exact_predictions / max(valid_events, 1)
        plus_minus_1_accuracy = correct_predictions / max(valid_events, 1)
        mae = np.mean(prediction_errors) if prediction_errors else 0.0
        valid_events_rate = valid_events / max(total_examples, 1)
        
        # Restore original training mode
        if model_was_training:
            self.model.train()
        
        return {
            'exact_accuracy': float(exact_accuracy),
            'plus_minus_1_accuracy': float(plus_minus_1_accuracy),
            'mae': float(mae),
            'valid_events_rate': float(valid_events_rate),
            'best_tau': float(best_f1_result['tau']),
            'best_precision': float(best_f1_result['precision']),
            'best_recall': float(best_f1_result['recall']),
            'best_f1': float(best_f1_result['f1']),
            'best_false_fire_rate': float(best_f1_result['false_fire_rate']),
            'rand_baseline': float(rand_baseline),
            'tau_at_5pct_ffr': float(tau_at_5),
            'tau_at_1pct_ffr': float(tau_at_1),
            'precision_at_5pct_ffr': float(tau_5_result['precision']),
            'recall_at_5pct_ffr': float(tau_5_result['recall']),
            'f1_at_5pct_ffr': float(tau_5_result['f1']),
            'precision_at_1pct_ffr': float(tau_1_result['precision']),
            'recall_at_1pct_ffr': float(tau_1_result['recall']),
            'f1_at_1pct_ffr': float(tau_1_result['f1']),
            'pr_curve': pr_results
        }

def main():
    """Main training pipeline."""
    
    # Use existing bottom period data directly (skip conversion to avoid hanging)
    survival_path = "/media/server/SSD/crypto-one/multi_token_survival_full.jsonl"
    
    if not os.path.exists(survival_path):
        print(f"Training data not found: {survival_path}")
        return
    
    # Initialize trainer
    trainer = SurvivalTrainer(
        data_path=survival_path,
        output_dir="/media/server/SSD/crypto-one/crypto_one_ft/features/survival_tcn_model",
        d_model=96,
        n_blocks=8,
        max_horizon=24,  # Reduced for better resolution as actual max Δ is 18
        target_offset=5
    )
    
    # Three-stage training
    print(f"\nStarting 3-stage survival training pipeline...")
    
    # Stage 0: Pretraining (optional, comment out to skip)
    # trainer.stage_0_pretrain(epochs=3, lr=3e-4)
    
    # Stage 1: Supervised training (improved training schedule)
    trainer.stage_1_supervised(epochs=20, lr=3e-4)
    
    # Stage 2: Robustness fine-tuning
    trainer.stage_2_robustness(epochs=10, lr=1e-4)
    
    print(f"\n{'='*60}")
    print(f"SURVIVAL TCN TRAINING COMPLETED!")
    print(f"Final model saved to: {trainer.output_dir}")
    print(f"{'='*60}")
    
    # Create price visualization
    print(f"\nCreating price prediction visualizations...")
    trainer.visualize_predictions(num_examples=5)

if __name__ == "__main__":
    main()