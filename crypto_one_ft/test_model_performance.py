#!/usr/bin/env python3
"""
Continuous model performance testing for action timing models.
Supports sell model, buy model, or both. Uses generic action terms in
output (no buy/sell markers) and can run both models on the same
sequenced data for side-by-side evaluation.
"""

import os
import sys
import time
import random
import numpy as np
import torch
import json
from datetime import datetime
from typing import Dict, Optional, List
import argparse
from collections import defaultdict

# Add project root to path
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from models.ft_transformer_sell import FTSellModel
try:
    from models.ft_transformer_buy import FTBuyModel
except Exception:
    FTBuyModel = None  # Buy model optional until created
from models.feature_defs import NUMERIC_FEATURES, SEQ_LEN, DYNAMIC_FEATURES
import pandas as pd

def _find_latest_features_dir(base_dir: str, prefix: str) -> str | None:
    if not os.path.isdir(base_dir):
        return None
    cands = []
    for d in os.listdir(base_dir):
        if d.startswith(prefix) and os.path.isdir(os.path.join(base_dir, d)):
            try:
                ver = int(d.split(prefix)[-1])
            except Exception:
                continue
            cands.append((ver, os.path.join(base_dir, d)))
    if not cands:
        return None
    cands.sort(key=lambda x: x[0], reverse=True)
    return cands[0][1]


class ModelTester:
    def __init__(self,
                 log_file: str = "model_performance_log.jsonl",
                 test_features_dir: Optional[str] = None,
                 model_path: Optional[str] = None,
                 mode: str = "sell",
                 per_trade: bool = False,
                 num_trades: int = 50,
                 roi_filter: str = "all"):
        self.log_file = log_file
        self.per_trade = per_trade
        self.num_trades = num_trades
        self.roi_filter = roi_filter
        self.mode = mode  # 'sell' or 'buy'
        # Use CUDA with RTX 5070 support via PyTorch 2.9 + CUDA 12.8
        if torch.cuda.is_available():
            gpu_name = torch.cuda.get_device_name(0)
            compute_cap = torch.cuda.get_device_capability(0)
            compute_cap_str = f"sm_{compute_cap[0]}{compute_cap[1]}"
            pytorch_version = torch.__version__
            
            print(f"🔍 GPU detected: {gpu_name}")
            print(f"   Compute capability: {compute_cap_str}")
            print(f"   PyTorch version: {pytorch_version}")
            
            try:
                # Test CUDA functionality
                test_tensor = torch.randn(4, 4, device='cuda')
                result = torch.matmul(test_tensor, test_tensor)
                _ = result.cpu()
                
                self.device = torch.device("cuda")
                print(f"✅ CUDA working successfully with {gpu_name}!")
                
            except Exception as cuda_error:
                print(f"❌ CUDA failed: {str(cuda_error)}")
                print("   Falling back to CPU mode")
                self.device = torch.device("cpu")
                
        else:
            print("❌ CUDA not available - using CPU")
            self.device = torch.device("cpu")
        
        print(f"🚀 Model Performance Tester")
        print(f"📱 Device: {self.device}")
        print(f"📝 Log: {log_file}")
        
        # Load features and model
        self.load_features_and_model(test_features_dir=test_features_dir, model_path=model_path)
        
        # Performance tracking
        self.test_count = 0
        self.session_stats = {
            'started_at': datetime.now().isoformat(),
            'total_tests': 0,
            'correct_predictions': 0,
            'total_model_roi': 0.0,
            'total_actual_roi': 0.0,
            'sell_decisions': 0,
            'profitable_trades': 0,
            'timing_accurate': 0,
            'total_timing_error': 0.0,
            'feature_importance_sum': defaultdict(float),
            'feature_importance_count': defaultdict(int),
            # Scenario-based tracking
            'scenarios': {
                'big_wins': {
                    'count': 0,
                    'feature_importance_sum': defaultdict(float),
                    'feature_importance_count': defaultdict(int),
                    'description': 'Model execution ROI > +10%'
                },
                'big_losses': {
                    'count': 0,
                    'feature_importance_sum': defaultdict(float),
                    'feature_importance_count': defaultdict(int),
                    'description': 'Model execution ROI < -5%'
                },
                'model_wins_data_loses': {
                    'count': 0,
                    'feature_importance_sum': defaultdict(float),
                    'feature_importance_count': defaultdict(int),
                    'description': 'Model ROI > +2% AND actual trade ROI < +2%'
                },
                'model_loses_data_wins': {
                    'count': 0,
                    'feature_importance_sum': defaultdict(float),
                    'feature_importance_count': defaultdict(int),
                    'description': 'Model ROI < +2% AND actual trade ROI > +10%'
                }
            }
        }
        
    def load_features_and_model(self, test_features_dir: Optional[str] = None, model_path: Optional[str] = None):
        """Load features and model."""
        # Defaults: pick latest features dir based on mode
        base_features = os.path.join(os.path.dirname(os.path.abspath(__file__)), "features")
        prefix = "sell_v" if self.mode == "sell" else "buy_v"
        default_test_dir = _find_latest_features_dir(base_features, prefix) or base_features
        test_features_dir = test_features_dir or default_test_dir
        print(f"📂 Testing on features: {os.path.basename(test_features_dir)} [{self.mode}]")
        
        # Load test features metadata
        meta_path = os.path.join(test_features_dir, "meta.json")
        if os.path.exists(meta_path):
            with open(meta_path) as f:
                self.features_meta = json.load(f)
                print(f"📋 Loaded test metadata from: {meta_path}")
        else:
            print(f"⚠️  No meta.json found, will infer from sequence data")
            # We'll generate meta after loading sequences
            self.features_meta = None
        
        # Load sequences and metadata from test features - load ALL shards
        sequences_dir = os.path.join(test_features_dir, "sequences")
        
        # Find all shard files
        shard_files = sorted([f for f in os.listdir(sequences_dir) if f.startswith("seq_") and f.endswith(".npy")])
        if not shard_files:
            raise ValueError(f"No sequence shards found in {sequences_dir}")
        
        # Load and concatenate all shards
        all_sequences = []
        all_trade_ids = []
        all_trade_rois = []
        all_elapsed_times = []
        all_y_sell = []
        
        for shard_file in shard_files:
            shard_num = shard_file.replace("seq_", "").replace(".npy", "")
            
            # Load all arrays for this shard
            seq = np.load(os.path.join(sequences_dir, f"seq_{shard_num}.npy"))
            trade_id = np.load(os.path.join(sequences_dir, f"trade_id_{shard_num}.npy"))
            trade_roi = np.load(os.path.join(sequences_dir, f"trade_roi_{shard_num}.npy"))
            elapsed = np.load(os.path.join(sequences_dir, f"elapsed_{shard_num}.npy"))
            y_sell = np.load(os.path.join(sequences_dir, f"y_sell_{shard_num}.npy"))
            
            all_sequences.append(seq)
            all_trade_ids.append(trade_id)
            all_trade_rois.append(trade_roi)
            all_elapsed_times.append(elapsed)
            all_y_sell.append(y_sell)
        
        # Concatenate all shards
        self.sequences = np.concatenate(all_sequences, axis=0)
        self.trade_ids = np.concatenate(all_trade_ids, axis=0)
        self.trade_rois = np.concatenate(all_trade_rois, axis=0)
        self.elapsed_times = np.concatenate(all_elapsed_times, axis=0)
        self.y_sell = np.concatenate(all_y_sell, axis=0)
        
        print(f"📚 Loaded {len(shard_files)} shards with {len(self.sequences):,} total sequences")
        
        # Analyze feature characteristics
        self._analyze_feature_characteristics()

        # Try to load scaler to de-normalize features for ROI-at-fire
        self.scaler_mean = None
        self.scaler_std = None
        try:
            mean_path = os.path.join(test_features_dir, "scaler_mean.npy")
            std_path = os.path.join(test_features_dir, "scaler_std.npy")
            if os.path.exists(mean_path) and os.path.exists(std_path):
                self.scaler_mean = np.load(mean_path)
                self.scaler_std = np.maximum(np.load(std_path), 1e-6)
                print(f"✅ Loaded normalization stats: mean shape={self.scaler_mean.shape}, std shape={self.scaler_std.shape}")
            else:
                print(f"⚠️  No normalization stats found at {mean_path} or {std_path}")
        except Exception as e:
            print(f"⚠️  Failed to load normalization stats: {e}")
            self.scaler_mean, self.scaler_std = None, None
        
        # Get feature indices for ROI calculation
        feature_names = self.features_meta.get('feature_names', [])
        if 'price' in feature_names:
            self.price_idx = feature_names.index('price')
            if 'buy_price' in feature_names:
                self.buy_price_idx = feature_names.index('buy_price')
                print(f"📊 Found price features: price={self.price_idx}, buy_price={self.buy_price_idx}")
            else:
                # For buy model, we don't need buy_price - we'll use timing-based metrics
                self.buy_price_idx = None
                print(f"📊 Found price feature: price={self.price_idx} (buy_price not needed for buy model)")
        else:
            print(f"⚠️  Warning: price feature not found in {feature_names[:5]}...")
            self.price_idx = None
            self.buy_price_idx = None
        
        # Generate metadata if missing
        if self.features_meta is None:
            self.features_meta = {
                'feature_dim': self.sequences.shape[2],
                'seq_len': self.sequences.shape[1],
                'num_sequences': len(self.sequences),
                'dtype': str(self.sequences.dtype)
            }
            print(f"📊 Generated metadata from sequences: {self.features_meta['num_sequences']} sequences, {self.features_meta['feature_dim']} features")
        else:
            print(f"✅ Loaded {len(self.sequences)} sequences, {self.features_meta['feature_dim']} features")
        
        # Load model path (explicit or default directory)
        if model_path is None:
            model_basename = "ft_sell.pt" if self.mode == "sell" else "ft_buy.pt"
            model_path = os.path.join(test_features_dir, model_basename)
        if not os.path.exists(model_path):
            raise FileNotFoundError(f"Trained model not found at: {model_path}")
        print(f"📁 Using trained model: {model_path}")
            
        checkpoint = torch.load(model_path, map_location=self.device, weights_only=False)
        # Preserve any calibrated thresholds saved by the trainer
        self.calibrated_threshold = None
        self.use_calibrated_threshold = False
        if isinstance(checkpoint, dict):
            self.calibrated_threshold = checkpoint.get('roi_calibrated_threshold', checkpoint.get('threshold'))
            self.use_calibrated_threshold = self.calibrated_threshold is not None
        state_dict = checkpoint['state_dict'] if isinstance(checkpoint, dict) and 'state_dict' in checkpoint else checkpoint
        
        # Create model using architecture from checkpoint (not current features)
        d_token = state_dict['enc.num_linear.weight'].shape[0]
        n_layers = max([int(k.split('.')[3]) for k in state_dict.keys() if k.startswith('enc.encoder.layers.')]) + 1
        
        # Detect model architecture: NEW buy model vs sell model vs legacy
        if 'ctx_mlp.0.weight' in state_dict:
            # FiLM architecture with context features (sell model or old buy model)
            num_context = state_dict['ctx_mlp.0.weight'].shape[1]  # Context features
            num_dynamic = state_dict['enc.num_linear.weight'].shape[1]  # Dynamic features
            model_feature_dim = num_dynamic + num_context  # Total features
            print(f"📊 Model architecture (FiLM): {num_dynamic} dynamic + {num_context} context = {model_feature_dim} total, {d_token} d_token, {n_layers} layers")
        else:
            # NEW buy model or legacy architecture - only dynamic features
            model_feature_dim = state_dict['enc.num_linear.weight'].shape[1]
            num_dynamic = model_feature_dim
            num_context = 0
            if self.mode == "buy":
                print(f"📊 NEW Buy Model architecture: {model_feature_dim} dynamic features only, {d_token} d_token, {n_layers} layers")
            else:
                print(f"📊 Model architecture (legacy): {model_feature_dim} features, {d_token} d_token, {n_layers} layers")
        
        # Check if current features match model features
        current_feature_dim = self.features_meta['feature_dim']
        if current_feature_dim != model_feature_dim:
            print(f"⚠️  Feature dimension mismatch: model={model_feature_dim}, features={current_feature_dim}")
            print(f"📝 Will adjust features during inference")
        
        if self.mode == "sell":
            self.model = FTSellModel(
                num_dynamic=num_dynamic,
                num_context=num_context,
                d_token=d_token,
                n_layers=n_layers,
                seq_len=SEQ_LEN
            ).to(self.device)
        else:
            if FTBuyModel is None:
                raise RuntimeError("FTBuyModel not available. Ensure ft_transformer_buy.py exists.")
            # NEW Buy model: Uses only dynamic features, num_context should be set to 0 for new architecture
            # The new buy model doesn't use context features - it processes dynamic features only
            actual_num_context = 0 if num_context == num_dynamic else num_context
            self.model = FTBuyModel(
                num_dynamic=num_dynamic,
                num_context=actual_num_context,  # Set to 0 for new buy model architecture 
                d_token=d_token,
                n_layers=n_layers,
                seq_len=SEQ_LEN
            ).to(self.device)
        
        # Store for later use in inference
        # For NEW buy model, we only need dynamic features as input (no context features)
        # For sell model, we use all features (dynamic + context)
        if self.mode == "buy":
            # NEW buy model architecture: only dynamic features, no context
            self.model_feature_dim = num_dynamic
            self.num_dynamic_features = num_dynamic
            self.num_context_features = 0
        else:
            # Sell model: uses both dynamic and context features
            self.model_feature_dim = model_feature_dim
            self.num_dynamic_features = num_dynamic
            self.num_context_features = num_context
        
        # Load state dict with optional timing head for backward compatibility
        try:
            self.model.load_state_dict(state_dict)
        except RuntimeError as e:
            msg = str(e)
            # Handle head name mismatch (sell_head vs buy_head)
            if ("sell_head" in msg and any(k.startswith("buy_head") for k in state_dict)) or \
               ("buy_head" in msg and any(k.startswith("sell_head") for k in state_dict)):
                mapped = {}
                for k, v in state_dict.items():
                    if self.mode == "sell" and k.startswith("buy_head"):
                        mapped[k.replace("buy_head", "sell_head", 1)] = v
                    elif self.mode == "buy" and k.startswith("sell_head"):
                        mapped[k.replace("sell_head", "buy_head", 1)] = v
                    else:
                        mapped[k] = v
                self.model.load_state_dict(mapped, strict=False)
            elif "timing_head" in msg:
                print(f"⚠️  Loading model without timing head (older model version)")
                filtered = {k: v for k, v in state_dict.items() if not k.startswith('timing_head')}
                self.model.load_state_dict(filtered, strict=False)
            else:
                raise e
        self.model.eval()
        if self.mode == "buy" and num_context == 0:
            print(f"✅ NEW Buy Model loaded: {model_feature_dim} dynamic features only, {d_token} d_token, {n_layers} layers")
            print(f"🎯 NEW Buy model ready for growing sequence inference with timestep logging")
        else:
            print(f"✅ Model loaded: {model_feature_dim} features, {d_token} d_token, {n_layers} layers")

        # Optional: quick threshold calibration for BUY mode to optimize Δbuy when no calibrated value saved
        try:
            if self.mode == 'buy' and not getattr(self, 'use_calibrated_threshold', False):
                self._calibrate_threshold_if_needed()
        except Exception as e:
            print(f"⚠️  Threshold pre-calibration skipped: {e}")

        # BUY mode: build mapping from trade_id -> baseline human buy price using JSONL + matched_trades.csv
        if self.mode == 'buy':
            try:
                self._build_baseline_buy_price_map(test_features_dir)
            except Exception as e:
                print(f"⚠️  Baseline buy price map unavailable: {e}")

    def _calibrate_threshold_if_needed(self, sample_size: int = 20) -> None:
        """Calibrate a fixed threshold for BUY mode by maximizing negative Δbuy on a small sample.

        We scan a small grid of thresholds and pick the one with the lowest mean
        price_improvement_pct (more negative = better / lower entry price).
        """
        import numpy as _np
        rng = _np.random.default_rng()
        unique_ids = _np.unique(self.trade_ids.astype(_np.int64))
        if unique_ids.size == 0:
            return
        pick_n = min(sample_size, unique_ids.size)
        sample_ids = rng.choice(unique_ids, size=pick_n, replace=False)

        # Small grid; avoid extremes
        # Wider, more permissive grid for BUY mode where probabilities can be low
        grid = _np.linspace(0.05, 0.35, num=13)
        best_thr = None
        best_score = None
        for thr in grid:
            self.calibrated_threshold = float(thr)
            self.use_calibrated_threshold = True
            improvs = []
            for tid in sample_ids:
                res = self.evaluate_single_trade_progressive(int(tid))
                if res and res.get('price_improvement_pct') is not None:
                    improvs.append(float(res['price_improvement_pct']))
            if improvs:
                avg = float(_np.mean(improvs))
                # Lower (more negative) is better
                if best_score is None or avg < best_score:
                    best_score = avg
                    best_thr = float(thr)
        if best_thr is not None:
            self.calibrated_threshold = best_thr
            self.use_calibrated_threshold = True
            print(f"🎯 Calibrated BUY threshold by Δbuy: {best_thr:.3f} (avg Δbuy={best_score:+.2f}%)")
    
    def _denormalize_price(self, normalized_price: float, feature_idx: int) -> float:
        """Denormalize a single price value using loaded scaler stats."""
        # Only denormalize if features were normalized during build
        if not getattr(self.features_meta, 'get', lambda k, d=None: None)('normalized', False):
            return float(normalized_price)
        if self.scaler_mean is None or self.scaler_std is None:
            return normalized_price  # Return as-is if no scaler available
        
        if feature_idx >= len(self.scaler_mean) or feature_idx >= len(self.scaler_std):
            return normalized_price  # Return as-is if index out of bounds
        
        # Denormalize: original = normalized * std + mean
        denormalized = normalized_price * self.scaler_std[feature_idx] + self.scaler_mean[feature_idx]
        return float(denormalized)

    def _build_baseline_buy_price_map(self, features_dir: str) -> None:
        """Map hashed trade_id -> baseline (human) buy_price from matched_trades.csv.

        Uses sell_snapshots.jsonl to recover user|mint|buy_tx and reproduces the
        same hash used in feature building, then joins with matched_trades.csv.
        """
        import json as _json
        import os as _os
        jsonl_path = _os.path.join(features_dir, "sell_snapshots.jsonl")
        proj_root = _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))
        trades_csv = _os.path.join(proj_root, "raw-data", "matched_trades.csv")
        if not (_os.path.exists(jsonl_path) and _os.path.exists(trades_csv)):
            return
        # Load buy prices from summary
        df = pd.read_csv(trades_csv)
        df['key'] = df[['user', 'mint', 'buy_tx']].astype(str).agg('|'.join, axis=1)
        buy_price_map = dict(zip(df['key'], df.get('buy_price', df.get('entry_price', 0))))
        # Build key->trade_id via JSONL (first occurrence per trade)
        key_to_tid = {}
        with open(jsonl_path, 'r') as f:
            for line in f:
                try:
                    row = _json.loads(line)
                    key = f"{row.get('user','')}|{row.get('mint','')}|{row.get('buy_tx','')}"
                    if key and key not in key_to_tid:
                        # Reproduce hash used in builder
                        tid = pd.util.hash_pandas_object(pd.Series([key])).astype('int64').iloc[0]
                        key_to_tid[key] = int(tid)
                except Exception:
                    continue
        # Create final mapping trade_id->baseline price
        self._baseline_buy_price_by_tid = {}
        for key, tid in key_to_tid.items():
            try:
                bp = float(buy_price_map.get(key, 0))
                if bp and bp > 0:
                    self._baseline_buy_price_by_tid[int(tid)] = bp
            except Exception:
                continue
    
    def test_random_sequence(self) -> Optional[Dict]:
        """Test model on a random sequence."""
        # Select random sequence
        seq_idx = random.randint(0, len(self.sequences) - 1)
        
        # Get data
        sequence_data = self.sequences[seq_idx]  # [seq_len, features]
        
        # Adjust features to match the model and mode semantics
        feature_names = self.features_meta.get('feature_names', []) if hasattr(self, 'features_meta') else []
        if self.mode == 'buy' and feature_names:
            # NEW Buy model: extract only dynamic features (26 features, no context)
            # The NEW buy model processes dynamic features only - no buy_* context features
            name_to_idx = {n: i for i, n in enumerate(feature_names)}
            dyn_idxs = [name_to_idx[n] for n in DYNAMIC_FEATURES if n in name_to_idx]
            if len(dyn_idxs) >= len(DYNAMIC_FEATURES):
                # Extract exactly the 26 dynamic features for the NEW buy model
                sequence_data = sequence_data[:, dyn_idxs[:len(DYNAMIC_FEATURES)]]
            else:
                # Fallback: take first 26 features as dynamic features
                sequence_data = sequence_data[:, :len(DYNAMIC_FEATURES)]
        elif sequence_data.shape[1] != self.model_feature_dim:
            if sequence_data.shape[1] > self.model_feature_dim:
                sequence_data = sequence_data[:, :self.model_feature_dim]
            else:
                padding = np.zeros((sequence_data.shape[0], self.model_feature_dim - sequence_data.shape[1]))
                sequence_data = np.hstack([sequence_data, padding])
        
        sequence = torch.FloatTensor(sequence_data).unsqueeze(0).to(self.device)
        actual_roi = float(self.trade_rois[seq_idx])
        elapsed_time = float(self.elapsed_times[seq_idx])
        trade_id = int(self.trade_ids[seq_idx])
        y_target = float(self.y_sell[seq_idx])
        
        # Run inference
        try:
            with torch.no_grad():
                elapsed_tensor = torch.tensor([elapsed_time], dtype=torch.float32, device=self.device)
                prob_action, threshold, pred_roi, pred_auc, temperature, timing_pred, _ = self.model(
                    sequence, 
                    elapsed_seconds=elapsed_tensor,
                    apply_confirmation=False
                )
        except Exception as e:
            print(f"❌ Error testing sequence {seq_idx}: {e}")
            return None
        
        # Calculate metrics
        prob_action_val = prob_action.item()
        threshold_val = threshold.item()
        model_roi_prediction = pred_roi.item()  # Model's ROI prediction (not actual)
        
        # Force threshold to 0.7 for sell model testing
        if self.mode == 'sell':
            threshold_val = 0.7
            
        should_act = prob_action_val >= threshold_val
        was_profitable = actual_roi > 0.01  # for sell mode only; ignored for buy
        prediction_correct = False
        
        # Calculate immediate ROI for sell display (single sequence context)
        model_roi_if_sold = 0.0
        if self.price_idx is not None and self.buy_price_idx is not None:
            # CRITICAL FIX: Denormalize prices before calculation
            normalized_current_price = float(sequence_data[-1, self.price_idx])
            normalized_buy_price = float(sequence_data[-1, self.buy_price_idx])
            
            current_price = self._denormalize_price(normalized_current_price, self.price_idx)
            buy_price = self._denormalize_price(normalized_buy_price, self.buy_price_idx)
            
            if buy_price > 0:
                raw_roi = ((current_price - buy_price) / buy_price) * 100.0
                model_roi_if_sold = max(raw_roi - 0.2, -100.0)
            else:
                model_roi_if_sold = -0.2
        elif getattr(self, 'mode', 'sell') == 'buy':
            # For buy mode, use actual_roi directly
            model_roi_if_sold = actual_roi
        
        # Mode-specific scoring
        realized_roi = None
        price_improvement_pct = None
        predicted_buy_price = None
        actual_buy_price = None
        if self.mode == 'sell':
            if should_act:
                realized_roi = max(min(actual_roi, 500.0), -100.0)
            else:
                realized_roi = -100.0 if actual_roi > 1.0 else max(min(actual_roi, 500.0), -100.0)
            prediction_correct = (should_act and was_profitable) or (not should_act and not was_profitable)
        else:
            if should_act and self.price_idx is not None:
                # For buy model without buy_price feature, use first sequence as baseline
                # This is a simplified version - full comparison needs trade context
                predicted_buy_price = self._denormalize_price(float(sequence_data[-1, self.price_idx]), self.price_idx)
                # Use a simple approximation for single sequence evaluation
                price_improvement_pct = 0.0  # Will be calculated properly in progressive mode
                prediction_correct = True  # Simplified for single sequence mode
        
        # Common target/timing diagnostics
        target_expected = y_target > 0.5
        target_correct = (should_act and target_expected) or (not should_act and not target_expected)
        seconds_before_sell = abs(elapsed_time)
        target_timing = 2.5
        timing_error = abs(seconds_before_sell - target_timing)
        timing_accuracy = timing_error <= 1.0
        
        result = {
            'timestamp': datetime.now().isoformat(),
            'test_id': self.test_count,
            'seq_idx': seq_idx,
            'trade_id': trade_id,
            'actual_roi': actual_roi if self.mode != 'buy' else None,
            'model_roi_if_sold': model_roi_if_sold if self.mode != 'buy' else None,
            'realized_roi': realized_roi,
            'model_roi_prediction': model_roi_prediction,  # Model's ROI prediction
            'prob_action': prob_action_val,
            'threshold': threshold_val,
            'should_act': should_act,
            'was_profitable': was_profitable if self.mode != 'buy' else None,
            'prediction_correct': prediction_correct,
            'y_target': y_target,
            'target_correct': target_correct,
            'elapsed_time': elapsed_time,
            'seconds_before_sell': seconds_before_sell,
            'target_timing': target_timing,
            'timing_error': timing_error,
            'timing_accuracy': timing_accuracy,
            'temperature': temperature.item(),
            # Buy mode extras
            'predicted_buy_price': float(predicted_buy_price) if self.mode == 'buy' and predicted_buy_price is not None else None,
            'actual_buy_price': float(actual_buy_price) if self.mode == 'buy' and actual_buy_price is not None else None,
            'price_improvement_pct': float(price_improvement_pct) if self.mode == 'buy' and price_improvement_pct is not None else None,
        }
        
        return result
    
    def log_result(self, result: Dict):
        """Log result to file and update stats."""
        # Update stats
        self.session_stats['total_tests'] += 1
        if result.get('prediction_correct'):
            self.session_stats['correct_predictions'] += 1
        if result.get('should_act'):
            self.session_stats['sell_decisions'] += 1
        if result.get('was_profitable'):
            self.session_stats['profitable_trades'] += 1
        if result.get('timing_accuracy'):
            self.session_stats['timing_accurate'] += 1
        # Mode-specific: only accumulate ROI for sell/both; buy uses price improvement
        if getattr(self, 'mode', 'sell') == 'buy':
            imp = result.get('price_improvement_pct')
            if imp is not None:
                self.session_stats.setdefault('total_buy_improvement', 0.0)
                self.session_stats['total_buy_improvement'] += float(imp)
                self.session_stats.setdefault('buy_improvement_count', 0)
                self.session_stats['buy_improvement_count'] += 1
        else:
            if result.get('realized_roi') is not None:
                self.session_stats['total_model_roi'] += result['realized_roi']
            if result.get('actual_roi') is not None:
                self.session_stats['total_actual_roi'] += result['actual_roi']
        # Only add numeric timing errors
        te = result.get('timing_error')
        try:
            import math
            if te is not None and not (isinstance(te, float) and math.isnan(te)):
                self.session_stats['total_timing_error'] += float(te)
        except Exception:
            pass
        
        # Aggregate feature importance if available
        if 'feature_importance' in result and result['feature_importance']:
            for feature, importance in result['feature_importance'].items():
                self.session_stats['feature_importance_sum'][feature] += importance
                self.session_stats['feature_importance_count'][feature] += 1
        
        # Categorize into ROI-based scenarios (skip for buy mode which uses Δbuy)
        if getattr(self, 'mode', 'sell') != 'buy':
            self._categorize_and_track_scenario(result)
        
        # Write to log
        with open(self.log_file, 'a') as f:
            f.write(json.dumps(result) + '\\n')
    
    def _categorize_and_track_scenario(self, result: Dict):
        """Categorize result into scenarios and track feature importance for each."""
        if not result['should_act'] or 'feature_importance' not in result or not result['feature_importance']:
            return  # Only track scenarios where model fired and we have feature importance
        
        # Extract relevant metrics
        model_roi = result.get('model_roi_if_sold', 0.0)  # Model execution ROI
        actual_roi = result.get('actual_roi', 0.0)  # Final trade ROI
        feature_importance = result['feature_importance']
        
        # Categorize into scenarios
        scenarios_matched = []
        
        # Big wins: Model execution ROI > +10%
        if model_roi > 10.0:
            scenarios_matched.append('big_wins')
        
        # Big losses: Model execution ROI < -5%
        if model_roi < -5.0:
            scenarios_matched.append('big_losses')
        
        # Model wins, data loses: Model ROI > +2% AND actual trade ROI < +2%
        if model_roi > 2.0 and actual_roi < 2.0:
            scenarios_matched.append('model_wins_data_loses')
        
        # Model loses, data wins: Model ROI < +2% AND actual trade ROI > +10%
        if model_roi < 2.0 and actual_roi > 10.0:
            scenarios_matched.append('model_loses_data_wins')
        
        # Track feature importance for matched scenarios
        for scenario in scenarios_matched:
            self.session_stats['scenarios'][scenario]['count'] += 1
            for feature, importance in feature_importance.items():
                self.session_stats['scenarios'][scenario]['feature_importance_sum'][feature] += importance
                self.session_stats['scenarios'][scenario]['feature_importance_count'][feature] += 1
    
    def print_session_stats(self):
        """Print session statistics with colors."""
        stats = self.session_stats
        if stats['total_tests'] == 0:
            return
        
        # ANSI color codes
        GREEN = '\033[92m'
        RED = '\033[91m'
        BLUE = '\033[94m'
        YELLOW = '\033[93m'
        CYAN = '\033[96m'
        RESET = '\033[0m'
        BOLD = '\033[1m'
        
        accuracy = stats['correct_predictions'] / stats['total_tests']
        avg_model_roi = stats['total_model_roi'] / stats['total_tests']
        avg_actual_roi = stats['total_actual_roi'] / stats['total_tests']
        sell_rate = stats['sell_decisions'] / stats['total_tests']
        profit_rate = stats['profitable_trades'] / stats['total_tests']
        timing_accuracy = stats['timing_accurate'] / stats['total_tests']
        avg_timing_error = stats['total_timing_error'] / stats['total_tests']
        
        # Buy mode: print Δbuy and fire rate instead of ROI stats
        if getattr(self, 'mode', 'sell') == 'buy':
            print(f"\n{BOLD}{CYAN}📊 SESSION STATISTICS{RESET} {BLUE}(Tests: {stats['total_tests']}){RESET}")
            accuracy_color = GREEN if accuracy > 0.6 else YELLOW if accuracy > 0.4 else RED
            print(f"{accuracy_color}🎯 Prediction Accuracy: {accuracy:.1%}{RESET}")
            total_imp = stats.get('total_buy_improvement', 0.0)
            count_imp = max(1, stats.get('buy_improvement_count', 0))
            avg_imp = total_imp / count_imp
            imp_color = GREEN if avg_imp > 0 else RED
            fire_rate = stats['sell_decisions'] / stats['total_tests']
            fire_color = GREEN if fire_rate > 0.5 else YELLOW if fire_rate > 0.1 else RED
            print(f"{imp_color}🔻 Avg Δbuy (exec vs actual): {avg_imp:+.2f}%{RESET}")
            print(f"{fire_color}🚦 Fire Rate: {fire_rate:.1%}{RESET}")
            timing_color = GREEN if timing_accuracy > 0.7 else YELLOW if timing_accuracy > 0.4 else RED
            print(f"{timing_color}⏰ Timing Accuracy: {timing_accuracy:.1%}{RESET} {BLUE}(avg error: {avg_timing_error:.1f}s){RESET}")
            print(f"{CYAN}" + "-" * 60 + f"{RESET}")
            return
        
        # Color coding based on performance
        accuracy_color = GREEN if accuracy > 0.6 else YELLOW if accuracy > 0.4 else RED
        model_roi_color = GREEN if avg_model_roi > 0 else RED
        actual_roi_color = GREEN if avg_actual_roi > 0 else RED
        sell_rate_color = GREEN if sell_rate > 0.5 else YELLOW if sell_rate > 0.1 else RED
        profit_rate_color = GREEN if profit_rate > 0.5 else YELLOW if profit_rate > 0.3 else RED
        timing_color = GREEN if timing_accuracy > 0.7 else YELLOW if timing_accuracy > 0.4 else RED
        
        print(f"\\n{BOLD}{CYAN}📊 SESSION STATISTICS{RESET} {BLUE}(Tests: {stats['total_tests']}){RESET}")
        print(f"{accuracy_color}🎯 Prediction Accuracy: {accuracy:.1%}{RESET}")
        print(f"{model_roi_color}💰 Avg Model ROI: {avg_model_roi:+.2f}%{RESET}")
        print(f"{actual_roi_color}💰 Avg Actual ROI: {avg_actual_roi:+.2f}%{RESET}")
        print(f"{sell_rate_color}📈 Sell Rate: {sell_rate:.1%}{RESET}")
        print(f"{profit_rate_color}💵 Profit Rate: {profit_rate:.1%}{RESET}")
        print(f"{timing_color}⏰ Timing Accuracy: {timing_accuracy:.1%}{RESET} {BLUE}(avg error: {avg_timing_error:.1f}s){RESET}")
        
        # Comprehensive feature importance ranking
        self._print_comprehensive_feature_ranking(stats)
        
        # Scenario-based feature analysis
        self._print_scenario_analysis(stats['scenarios'])
        
        print(f"{CYAN}" + "-" * 60 + f"{RESET}")
    
    def _print_comprehensive_feature_ranking(self, stats):
        """Print comprehensive feature importance ranking for all features."""
        # ANSI color codes
        GREEN = '\033[92m'
        RED = '\033[91m'
        BLUE = '\033[94m'
        YELLOW = '\033[93m'
        CYAN = '\033[96m'
        RESET = '\033[0m'
        BOLD = '\033[1m'
        
        if not stats['feature_importance_sum']:
            return
        
        # Calculate average importance for all features
        feature_averages = {}
        for feature, total_importance in stats['feature_importance_sum'].items():
            count = stats['feature_importance_count'][feature]
            if count > 0:
                feature_averages[feature] = total_importance / count
        
        if not feature_averages:
            return
        
        # Sort all features by importance
        all_features = sorted(feature_averages.items(), key=lambda x: x[1], reverse=True)
        
        print(f"\\n{BOLD}{YELLOW}📊 COMPLETE FEATURE IMPORTANCE RANKING{RESET} {BLUE}(All {len(all_features)} features){RESET}")
        print(f"{CYAN}Ranked by average importance across all {stats['total_tests']} trades:{RESET}")
        
        # Show top 3 prominently
        top_3 = all_features[:3]
        if top_3:
            top_strs = [f"{feature}={avg:.2e}" for feature, avg in top_3]
            print(f"{GREEN}🏆 TOP 3: {', '.join(top_strs)}{RESET}")
        
        # Show complete ranking in a compact format
        print(f"\\n{BOLD}Complete Rankings:{RESET}")
        
        # Group features into tiers for better readability
        total_features = len(all_features)
        tier_size = max(1, total_features // 4)  # Split into 4 tiers
        
        tier_colors = [GREEN, YELLOW, CYAN, BLUE]
        tier_names = ["🥇 TIER 1 (Most Important)", "🥈 TIER 2 (High)", "🥉 TIER 3 (Medium)", "📊 TIER 4 (Lower)"]
        
        for tier_idx in range(4):
            start_idx = tier_idx * tier_size
            if tier_idx == 3:  # Last tier gets remaining features
                end_idx = total_features
            else:
                end_idx = min((tier_idx + 1) * tier_size, total_features)
            
            if start_idx >= total_features:
                break
                
            tier_features = all_features[start_idx:end_idx]
            if not tier_features:
                continue
            
            color = tier_colors[tier_idx]
            print(f"\\n{color}{tier_names[tier_idx]}{RESET}")
            
            # Show features in rows of 3 for compact display
            for i in range(0, len(tier_features), 3):
                row_features = tier_features[i:i+3]
                row_strs = []
                for rank, (feature, avg) in enumerate(row_features, start=start_idx + i + 1):
                    row_strs.append(f"{rank:2d}. {feature}={avg:.1e}")
                print(f"   {' | '.join(row_strs)}")
    
    def _print_scenario_analysis(self, scenarios):
        """Print scenario-based feature analysis in an easy-to-understand format."""
        # ANSI color codes
        GREEN = '\033[92m'
        RED = '\033[91m'
        BLUE = '\033[94m'
        YELLOW = '\033[93m'
        CYAN = '\033[96m'
        MAGENTA = '\033[95m'
        RESET = '\033[0m'
        BOLD = '\033[1m'
        
        # Define scenario emojis and colors for easy understanding
        scenario_display = {
            'big_wins': {'emoji': '🚀', 'color': GREEN, 'name': 'BIG WINS'},
            'big_losses': {'emoji': '💥', 'color': RED, 'name': 'BIG LOSSES'}, 
            'model_wins_data_loses': {'emoji': '🎯', 'color': BLUE, 'name': 'MODEL BEATS DATA'},
            'model_loses_data_wins': {'emoji': '❌', 'color': MAGENTA, 'name': 'MODEL MISSES OPPORTUNITY'}
        }
        
        print(f"\\n{BOLD}{CYAN}📈 DETAILED SCENARIO ANALYSIS - WHY MODEL MAKES DECISIONS{RESET}")
        
        has_any_scenario = False
        for scenario_name, scenario_data in scenarios.items():
            if scenario_data['count'] > 0:
                has_any_scenario = True
                display = scenario_display[scenario_name]
                
                # Calculate ALL features for this scenario, ranked
                feature_averages = {}
                for feature, total_importance in scenario_data['feature_importance_sum'].items():
                    count = scenario_data['feature_importance_count'][feature]
                    if count > 0:
                        feature_averages[feature] = total_importance / count
                
                if feature_averages:
                    all_scenario_features = sorted(feature_averages.items(), key=lambda x: x[1], reverse=True)
                    top_5 = all_scenario_features[:5]
                    
                    print(f"{display['color']}{display['emoji']} {display['name']}{RESET} "
                          f"{YELLOW}({scenario_data['count']} cases){RESET}")
                    print(f"   {CYAN}📋 Condition: {scenario_data['description']}{RESET}")
                    
                    # Show top 5 features for this scenario
                    print(f"   {YELLOW}🔑 Top 5 Decision Factors:{RESET}")
                    for rank, (feature, avg) in enumerate(top_5, 1):
                        indicator = "🥇" if rank == 1 else "🥈" if rank == 2 else "🥉" if rank == 3 else f"{rank}."
                        print(f"      {indicator} {feature} = {avg:.2e}")
                    
                    # Show additional context if there are more features
                    if len(all_scenario_features) > 5:
                        remaining = len(all_scenario_features) - 5
                        next_5 = all_scenario_features[5:10]
                        if next_5:
                            next_strs = [f"{feature}={avg:.1e}" for feature, avg in next_5]
                            print(f"   {CYAN}📊 Next important: {', '.join(next_strs)}{RESET}")
                            if remaining > 5:
                                print(f"   {BLUE}📈 Plus {remaining - 5} more features...{RESET}")
                    
                    print()
        
        if not has_any_scenario:
            print(f"{YELLOW}   🔍 No distinct scenarios detected yet. Run more tests to see decision patterns.{RESET}")
            print(f"{CYAN}   💡 Scenarios will appear when model shows clear win/loss patterns.{RESET}")
            print()
    
    def run_continuous_testing(self, interval_seconds: float = 2.0, max_tests: Optional[int] = None):
        """Run continuous testing."""
        if self.per_trade:
            print(f"🔄 Starting per-trade evaluation (will test EXACTLY {self.num_trades} trades)")
            self.evaluate_per_trade(self.num_trades)
            self.print_session_stats()
            print(f"✅ Results saved to: {self.log_file}")
            return
        else:
            print(f"🔄 Starting continuous testing (interval: {interval_seconds}s)")
            if max_tests:
                print(f"📊 Max tests: {max_tests}")
            print("Press Ctrl+C to stop")
            print("-" * 100)
        
        try:
            while True:
                result = self.test_random_sequence()
                if result:
                    self.test_count += 1
                    self.log_result(result)
                    
                    # Print result
                    target_icon = ""
                    if result['target_correct'] is not None:
                        target_icon = f" | Target: {'✅' if result['target_correct'] else '❌'}"
                    
                    # Timing information
                    timing_icon = "✅" if result['timing_accuracy'] else "❌"
                    timing_info = f"T-{result['seconds_before_sell']:4.1f}s"
                    
                    if getattr(self, 'mode', 'sell') == 'buy':
                        imp = result.get('price_improvement_pct')
                        imp_str = f"{imp:+6.1f}%" if imp is not None else "   N/A "
                        print(f"Test #{self.test_count:3d} | "
                              f"Seq: {result['seq_idx']:6d} | "
                              f"Trade: {result['trade_id']:8d} | "
                              f"Δbuy: {imp_str} | "
                              f"P(fire): {result['prob_action']:5.2f} | "
                              f"Act: {str(result['should_act']):5s} | "
                              f"Timing: {timing_info} {timing_icon} | "
                              f"Buy✓: {'✅' if result['prediction_correct'] else '❌'}"
                              f"{target_icon}")
                    else:
                        print(f"Test #{self.test_count:3d} | "
                              f"Seq: {result['seq_idx']:6d} | "
                              f"Trade: {result['trade_id']:8d} | "
                              f"Final: {result['actual_roi']:+6.1f}% | "
                              f"Real: {result['realized_roi']:+6.1f}% | "
                              f"P(fire): {result['prob_action']:5.2f} | "
                              f"Act: {str(result['should_act']):5s} | "
                              f"Timing: {timing_info} {timing_icon} | "
                              f"ROI✓: {'✅' if result['prediction_correct'] else '❌'}"
                              f"{target_icon}")
                    
                    # Print stats every 25 tests
                    if self.test_count % 25 == 0:
                        self.print_session_stats()
                    
                    # Check max tests
                    if max_tests and self.test_count >= max_tests:
                        break
                
                # Wait
                time.sleep(interval_seconds)
                
        except KeyboardInterrupt:
            print("\\n\\n🛑 Testing stopped by user")
        except Exception as e:
            print(f"\\n❌ Error during testing: {e}")
        finally:
            self.print_session_stats()
            print(f"✅ Results saved to: {self.log_file}")

    def evaluate_per_trade(self, num_trades: int = 50) -> None:
        """Evaluate trades using progressive sequence building methodology."""
        all_trade_ids = self.trade_ids.astype(np.int64)
        unique_ids = np.unique(all_trade_ids)
        rng = np.random.default_rng()
        
        GREEN = '\033[92m'
        RED = '\033[91m'
        BLUE = '\033[94m'
        YELLOW = '\033[93m'
        CYAN = '\033[96m'
        RESET = '\033[0m'
        BOLD = '\033[1m'
        
        mode_label = 'BUY' if self.mode == 'buy' else 'SELL'
        print(f"{BOLD}{BLUE}📊 Trade Selection Summary ({mode_label} mode):{RESET}")
        print(f"   {CYAN}Requested trades: {num_trades}{RESET}")
        print(f"   {CYAN}Available unique trades: {len(unique_ids)}{RESET}")
        
        if len(unique_ids) < num_trades:
            print(f"{RED}❌ ERROR: Not enough unique trades available!{RESET}")
            print(f"   {RED}Requested: {num_trades}, Available: {len(unique_ids)}{RESET}")
            print(f"   {RED}Cannot test exactly {num_trades} trades as requested.{RESET}")
            print(f"   {YELLOW}Please reduce --trades argument to {len(unique_ids)} or fewer.{RESET}")
            return
        
        # Balanced selection when no ROI filter is specified
        if self.roi_filter == "all":
            # Group trades by profitability
            profitable_trades = []
            losing_trades = []
            
            for trade_id in unique_ids:
                # Get final ROI for this trade (use last sequence in trade)
                trade_mask = all_trade_ids == trade_id
                trade_rois = self.trade_rois[trade_mask]
                if len(trade_rois) > 0:
                    final_roi = trade_rois[-1]  # Use final ROI of the trade
                    if final_roi > 0:
                        profitable_trades.append(trade_id)
                    else:
                        losing_trades.append(trade_id)
            
            print(f"   {GREEN}Profitable trades available: {len(profitable_trades)}{RESET}")
            print(f"   {RED}Losing trades available: {len(losing_trades)}{RESET}")
            
            # Calculate how many of each type to pick
            half_trades = num_trades // 2
            remainder = num_trades % 2
            
            profitable_needed = half_trades + remainder  # If odd number, give extra to profitable
            losing_needed = half_trades
            
            # Check if we have enough of each type
            if len(profitable_trades) < profitable_needed:
                print(f"{RED}❌ ERROR: Not enough profitable trades available!{RESET}")
                print(f"   {RED}Need: {profitable_needed}, Available: {len(profitable_trades)}{RESET}")
                return
            if len(losing_trades) < losing_needed:
                print(f"{RED}❌ ERROR: Not enough losing trades available!{RESET}")
                print(f"   {RED}Need: {losing_needed}, Available: {len(losing_trades)}{RESET}")
                return
            
            # Pick balanced selection
            profitable_pick = rng.choice(profitable_trades, size=profitable_needed, replace=False)
            losing_pick = rng.choice(losing_trades, size=losing_needed, replace=False)
            pick = np.concatenate([profitable_pick, losing_pick])
            
            print(f"   {YELLOW}Balanced selection: {profitable_needed} profitable + {losing_needed} losing = {len(pick)} total{RESET}")
        else:
            # Standard random selection when ROI filter is applied
            pick = rng.choice(unique_ids, size=num_trades, replace=False)
        
        print(f"{GREEN}✅ Testing EXACTLY {len(pick)} trades (as requested){RESET}")
        print(f"{BLUE}Progressive methodology: build sequences slot by slot until model fires{RESET}")
        print("-" * 80)

        coverage = 0
        leads = []
        execution_rois = []  # Track execution ROIs (sell mode)
        buy_improvements = []  # Track Δbuy (buy mode)
        
        for trade_id in pick:
            result = self.evaluate_single_trade_progressive(trade_id)
            if result is not None:
                self.test_count += 1
                self.log_result(result)
                
                if result.get('should_act', result.get('should_sell', False)):
                    coverage += 1
                    leads.append(result.get('seconds_before_sell', 0.0))
                    if getattr(self, 'mode', 'sell') == 'buy':
                        if result.get('price_improvement_pct') is not None:
                            buy_improvements.append(result.get('price_improvement_pct'))
                    else:
                        execution_rois.append(result.get('model_roi_if_sold', 0.0))
                
                # Print detailed results for ALL trades
                self._print_progressive_result(result)
        
        # Always show final summary, even if no model fires
        GREEN = '\033[92m'
        RED = '\033[91m'
        BLUE = '\033[94m'
        YELLOW = '\033[93m'
        CYAN = '\033[96m'
        RESET = '\033[0m'
        BOLD = '\033[1m'
        
        print(f"\n{BOLD}{CYAN}📊 FINAL TESTING SUMMARY:{RESET}")
        print(f"{GREEN}✅ Trades tested: {len(pick)} (exactly as requested){RESET}")
        
        coverage_pct = coverage/len(pick)
        coverage_color = GREEN if coverage_pct > 0.5 else YELLOW if coverage_pct > 0.1 else RED
        print(f"{coverage_color}📈 Model fired on: {coverage}/{len(pick)} trades ({coverage_pct:.1%}){RESET}")
        
        if leads:
            print(f"{BLUE}⏰ Median lead time: {np.median(leads):.1f}s{RESET}")
            if getattr(self, 'mode', 'sell') == 'buy':
                if buy_improvements:
                    avg_imp = float(np.mean(buy_improvements))
                    imp_color = GREEN if avg_imp > 0 else RED
                    print(f"{imp_color}🔻 Average Δbuy (exec vs actual): {avg_imp:+.2f}%{RESET}")
            else:
                if execution_rois:  # Use pre-computed execution ROIs
                    avg_execution_roi = np.mean(execution_rois)
                    roi_color = GREEN if avg_execution_roi > 0 else RED
                    print(f"{roi_color}💰 Average execution ROI: {avg_execution_roi:+.2f}%{RESET}")
        else:
            print(f"{RED}❌ Model never fired on any of the {len(pick)} trades tested{RESET}")

    def evaluate_single_trade_progressive(self, trade_id: int, start_elapsed: float | None = None) -> dict:
        """Evaluate a single trade using progressive sequence building.

        SELL mode: aims 2s before highest price; ROI uses price 2s after fire.
        BUY mode: aims 2s before lowest price; ROI uses predicted buy vs final trade sell.
        If start_elapsed is provided, scanning starts at/after that elapsed time (for chaining sell after buy).
        """
        # Ensure test counter exists when called early (e.g., during calibration in __init__)
        if not hasattr(self, 'test_count'):
            self.test_count = 0

        # Get all sequences for this trade
        all_trade_ids = self.trade_ids.astype(np.int64)
        idxs = np.where(all_trade_ids == trade_id)[0]
        if idxs.size == 0:
            return None
            
        # Sort by elapsed time (descending = earliest to latest in trade)
        trade_elapsed = self.elapsed_times[idxs]
        order = np.argsort(-trade_elapsed)  # Most negative (earliest) to least negative (latest)
        idxs = idxs[order]
        
        # Find ground truth: 2s before highest price in full trade sequence
        ground_truth = self._find_ground_truth_optimal_timing(idxs)
        
        # Progressive sequence building
        min_seq_len = 5  # Start with at least 5 timesteps for model stability
        fired = False
        fire_timestep = None
        fire_prob = 0.0
        fire_threshold = 0.0
        execution_roi = 0.0
        
        # Initialize feature importance
        feature_importance = {}
        
        # Determine starting index based on start_elapsed if provided
        start_i = min_seq_len - 1
        if start_elapsed is not None:
            trade_elapsed_times_local = self.elapsed_times[idxs]
            cand = np.where(trade_elapsed_times_local >= start_elapsed)[0]
            if cand.size:
                start_i = max(start_i, int(cand[0]))

        # Build sequences progressively
        for i in range(start_i, len(idxs)):
            # Current sequence: from trade start to current timestep
            current_seq_idxs = idxs[:i+1]
            latest_idx = current_seq_idxs[-1]
            
            # Build sequence from accumulated timesteps
            current_sequence = self._build_progressive_sequence(current_seq_idxs)
            if current_sequence is None:
                continue
                
            # Test model at this timestep
            elapsed_time = float(self.elapsed_times[latest_idx])
            
            with torch.no_grad():
                sequence_tensor = torch.tensor(current_sequence, dtype=torch.float32, device=self.device).unsqueeze(0)
                p, thr, _, _, _, timing_pred, _ = self.model(
                    sequence_tensor, 
                    elapsed_seconds=torch.tensor([elapsed_time], device=self.device),
                    apply_confirmation=(self.mode == 'buy')
                )
                if self.device.type == 'cuda':
                    torch.cuda.synchronize()
                
            prob_val = float(p.item())
            thr_val = float(thr.item())
            # If a calibrated threshold was saved with the model, prefer it
            if getattr(self, 'use_calibrated_threshold', False) and getattr(self, 'calibrated_threshold', None) is not None:
                thr_val = float(self.calibrated_threshold)
            
            # Force threshold to 0.7 for sell model testing
            if self.mode == 'sell':
                thr_val = 0.7
            
            # DEBUG: Print probability and threshold values for early timesteps
            if i <= 10:  # Debug first 10 timesteps
                print(f"[debug] Step {i}: elapsed={elapsed_time:.1f}s, prob={prob_val:.4f}, thr={thr_val:.4f}, fires={prob_val >= thr_val}")
            
            # Check if model fires
            if prob_val >= thr_val:
                fired = True
                fire_timestep = i
                fire_prob = prob_val
                fire_threshold = thr_val
                
                # Calculate feature importance at firing moment
                feature_importance = self._calculate_feature_importance(sequence_tensor, elapsed_time)
                
                # Calculate execution ROI based on mode
                if self.mode == 'buy':
                    execution_roi = self._calculate_buy_execution_roi(current_seq_idxs, latest_idx, elapsed_time, idxs)
                else:
                    execution_roi = self._calculate_execution_roi(current_seq_idxs, latest_idx, elapsed_time, idxs)
                break
        
        # Calculate metrics and timeline position
        trade_elapsed_times = self.elapsed_times[idxs]
        min_elapsed = float(np.min(trade_elapsed_times))
        max_elapsed = float(np.max(trade_elapsed_times))
        total_trade_duration = max_elapsed - min_elapsed
        
        if fired:
            fire_elapsed = float(self.elapsed_times[idxs[fire_timestep]])
            timeline_position = (fire_elapsed - min_elapsed) / total_trade_duration if total_trade_duration > 0 else 0.0
            timeline_position = max(0.0, min(1.0, timeline_position))
            seconds_before_sell = abs(fire_elapsed)
        else:
            timeline_position = 0.0
            seconds_before_sell = 0.0
        
        # Calculate distance from optimal timing
        seconds_from_optimal = None
        if fired and ground_truth['optimal_elapsed'] is not None:
            fire_elapsed = float(self.elapsed_times[idxs[fire_timestep]])
            seconds_from_optimal = fire_elapsed - ground_truth['optimal_elapsed']
        
        # Final ROI from trade end
        final_roi = float(self.trade_rois[idxs[-1]]) if idxs.size else 0.0

        # Buy-mode executed vs initial price comparison (Δbuy)
        predicted_buy_price_exec = None
        initial_buy_price_val = None
        price_improvement_pct = None
        if getattr(self, 'mode', 'sell') == 'buy' and fired and self.price_idx is not None:
            fire_elapsed_local = float(self.elapsed_times[idxs[fire_timestep]])
            execution_elapsed = fire_elapsed_local - 2.0
            # Find closest index to execution time within this trade
            exec_local_idx = int(np.argmin(np.abs(trade_elapsed_times - execution_elapsed)))
            exec_abs_idx = idxs[exec_local_idx]
            exec_seq = self.sequences[exec_abs_idx]
            if exec_seq.shape[1] > self.price_idx:
                # Denormalize if needed
                normalized_exec_price = float(exec_seq[-1, self.price_idx])
                predicted_buy_price_exec = self._denormalize_price(normalized_exec_price, self.price_idx)
                # Baseline: human buy price from matched_trades (if available)
                if hasattr(self, '_baseline_buy_price_by_tid'):
                    initial_buy_price_val = self._baseline_buy_price_by_tid.get(int(trade_id), None)
                # Fallback to earliest sequence price if mapping unavailable
                if initial_buy_price_val is None:
                    first_seq = self.sequences[idxs[0]]
                    normalized_initial_price = float(first_seq[-1, self.price_idx])
                    initial_buy_price_val = self._denormalize_price(normalized_initial_price, self.price_idx)
                
                if initial_buy_price_val and initial_buy_price_val > 0:
                    # Calculate improvement: negative = model found better (lower) entry price
                    price_improvement_pct = (predicted_buy_price_exec - initial_buy_price_val) / initial_buy_price_val * 100.0
        
        return {
            'timestamp': datetime.now().isoformat(),
            'test_id': self.test_count,
            'seq_idx': int(idxs[0]),
            'trade_id': int(trade_id),
            'actual_roi': final_roi if getattr(self, 'mode', 'sell') != 'buy' else None,
            'model_roi_if_sold': execution_roi if getattr(self, 'mode', 'sell') != 'buy' else None,
            'realized_roi': (execution_roi if fired else -100.0) if getattr(self, 'mode', 'sell') != 'buy' else None,
            'model_roi_prediction': 0.0,
            'prob_action': fire_prob,
            'threshold': fire_threshold,
            'should_act': fired,
            'was_profitable': (final_roi > 0.01) if getattr(self, 'mode', 'sell') != 'buy' else None,
            'prediction_correct': (fired and final_roi > 0.01) if getattr(self, 'mode', 'sell') != 'buy' else (price_improvement_pct is not None and price_improvement_pct > 0),
            'y_target': 0.0,
            'target_correct': None,
            'elapsed_time': float(self.elapsed_times[idxs[fire_timestep]]) if fired else float(np.median(trade_elapsed_times)),
            'seconds_before_sell': seconds_before_sell,
            'target_timing': 2.5,
            'timing_error': abs(seconds_before_sell - 2.5) if fired else None,
            'timing_accuracy': abs(seconds_before_sell - 2.5) <= 1.0 if fired else False,
            'temperature': 0.0,
            'total_trade_duration_seconds': total_trade_duration,
            'timeline_position': timeline_position,
            'peak_roi_value': ground_truth['peak_roi'],
            'peak_roi_elapsed': ground_truth['peak_elapsed'],
            'peak_timeline_position': ground_truth['peak_timeline_position'],
            'seconds_from_peak': ground_truth['peak_elapsed'] - float(self.elapsed_times[idxs[fire_timestep]]) if fired else None,
            'optimal_timing_elapsed': ground_truth['optimal_elapsed'],
            'optimal_timing_roi': ground_truth['optimal_roi'],
            'seconds_from_optimal': seconds_from_optimal,
            'fire_timestep': fire_timestep,
            'total_timesteps': len(idxs),
            'feature_importance': feature_importance,
            # Buy mode extras
            'predicted_buy_price': predicted_buy_price_exec,
            'actual_buy_price': initial_buy_price_val,
            'price_improvement_pct': price_improvement_pct
        }
    
    def _find_ground_truth_optimal_timing(self, idxs: np.ndarray) -> dict:
        """Find optimal timing target for summary:
        - SELL: 2s before highest price
        - BUY: 2s before lowest price
        """
        if self.price_idx is None:
            return {
                'peak_roi': 0.0, 'peak_elapsed': 0.0, 'peak_timeline_position': 0.0,
                'optimal_elapsed': None, 'optimal_roi': 0.0
            }
        
        trade_elapsed_times = self.elapsed_times[idxs]
        trade_rois = self.trade_rois[idxs]
        
        # Find peak ROI
        peak_roi_idx = np.argmax(trade_rois)
        peak_roi_value = float(trade_rois[peak_roi_idx])
        peak_roi_elapsed = float(trade_elapsed_times[peak_roi_idx])
        
        # Timeline calculations
        min_elapsed = float(np.min(trade_elapsed_times))
        max_elapsed = float(np.max(trade_elapsed_times))
        total_duration = max_elapsed - min_elapsed
        peak_timeline_position = (peak_roi_elapsed - min_elapsed) / total_duration if total_duration > 0 else 0.0
        peak_timeline_position = max(0.0, min(1.0, peak_timeline_position))
        
        # Find price extrema and optimal timing window
        # CRITICAL FIX: Look at ALL prices in ALL timesteps, not just last timestep of each sequence
        all_prices = []
        price_sequence_map = []  # Track which sequence each price comes from
        
        for seq_idx, idx in enumerate(idxs):
            seq = self.sequences[idx]
            if seq.shape[1] > self.price_idx:
                # Extract prices from ALL timesteps in this sequence
                seq_prices = seq[:, self.price_idx]
                for timestep, price in enumerate(seq_prices):
                    # Include ALL prices, even zero/negative ones for now to debug
                    all_prices.append(float(price))
                    price_sequence_map.append((seq_idx, timestep))
            
        if not all_prices:
            # Fallback to old method if no valid prices found
            prices = []
            for idx in idxs:
                seq = self.sequences[idx]
                if seq.shape[1] > self.price_idx:
                    price = float(seq[-1, self.price_idx])  # Price at last timestep
                    prices.append(price)
                else:
                    prices.append(0.0)
            peak_price_idx = np.argmax(prices)
            print(f"[DEBUG] Fallback: Using last-timestep method, peak at sequence {peak_price_idx}")
        else:
            # Find extrema across all timesteps
            true_peak_idx = (np.argmin(all_prices) if self.mode == 'buy' else np.argmax(all_prices))
            peak_seq_idx, peak_timestep = price_sequence_map[true_peak_idx]
            peak_price_idx = peak_seq_idx  # Map back to sequence index
            
            # Debug output to show the difference
            old_method_prices = []
            for idx in idxs:
                seq = self.sequences[idx]
                if seq.shape[1] > self.price_idx:
                    old_method_prices.append(float(seq[-1, self.price_idx]))
                else:
                    old_method_prices.append(0.0)
            if self.mode == 'buy':
                old_peak_price = min(old_method_prices) if old_method_prices else 0
                true_peak_price = min(all_prices)
            else:
                old_peak_price = max(old_method_prices) if old_method_prices else 0
                true_peak_price = max(all_prices)
            
        
        # Use true peak method if we found valid prices, otherwise fallback to old method
        if all_prices:
            # Use the true extrema across all timesteps
            true_peak_idx = (np.argmin(all_prices) if self.mode == 'buy' else np.argmax(all_prices))
            peak_seq_idx, peak_timestep = price_sequence_map[true_peak_idx]
            peak_price_idx = peak_seq_idx  # Map back to sequence index
            peak_price_elapsed = float(trade_elapsed_times[peak_price_idx])
        else:
            # Fallback to old method
            prices = []
            for idx in idxs:
                seq = self.sequences[idx]
                if seq.shape[1] > self.price_idx:
                    price = float(seq[-1, self.price_idx])  # Price at last timestep
                    prices.append(price)
                else:
                    prices.append(0.0)
            peak_price_idx = (int(np.argmin(prices)) if self.mode == 'buy' else int(np.argmax(prices)))
            peak_price_elapsed = float(trade_elapsed_times[peak_price_idx])
        
        # Optimal timing: 2s before peak price
        optimal_elapsed = peak_price_elapsed + 2.0  # elapsed_time is time remaining, so +2s = 2s earlier
        
        # Find closest sequence to optimal timing
        optimal_roi = 0.0
        if len(idxs) > 0:
            time_diffs = np.abs(trade_elapsed_times - optimal_elapsed)
            closest_idx = idxs[np.argmin(time_diffs)]
            
            # Calculate ROI at optimal timing with execution delay and fees
            seq = self.sequences[closest_idx]
            min_required_features = self.price_idx + 1
            if self.buy_price_idx is not None:
                min_required_features = max(min_required_features, self.buy_price_idx + 1)
                
            if seq.shape[1] >= min_required_features:
                # Get price 2s after optimal timing
                execution_elapsed = optimal_elapsed - 2.0
                execution_time_diffs = np.abs(trade_elapsed_times - execution_elapsed)
                execution_idx = idxs[np.argmin(execution_time_diffs)]
                execution_seq = self.sequences[execution_idx]
                
                if execution_seq.shape[1] >= min_required_features:
                    if self.mode == 'sell' and self.buy_price_idx is not None:
                        # CRITICAL FIX: Denormalize prices before calculation
                        normalized_execution_price = float(execution_seq[-1, self.price_idx])
                        normalized_buy_price = float(execution_seq[-1, self.buy_price_idx])
                        
                        execution_price = self._denormalize_price(normalized_execution_price, self.price_idx)
                        buy_price = self._denormalize_price(normalized_buy_price, self.buy_price_idx)
                        
                        if buy_price > 0:
                            raw_roi = (execution_price / buy_price - 1.0) * 100.0
                            optimal_roi = raw_roi - 0.2
                    else:
                        # Buy mode: use final trade ROI directly
                        final_idx = idxs[-1]
                        final_trade_roi = float(self.trade_rois[final_idx])
                        optimal_roi = final_trade_roi - 0.2
        
        return {
            'peak_roi': peak_roi_value,
            'peak_elapsed': peak_roi_elapsed,
            'peak_timeline_position': peak_timeline_position,
            'optimal_elapsed': optimal_elapsed,
            'optimal_roi': optimal_roi
        }
    
    def _build_progressive_sequence(self, seq_idxs: np.ndarray) -> np.ndarray:
        """Build sequence from accumulated timesteps."""
        if len(seq_idxs) == 0:
            return None
            
        # Take the latest sequence and truncate to current timestep
        latest_seq = self.sequences[seq_idxs[-1]]
        
        # Adjust feature dimensions for NEW buy model
        feature_names = self.features_meta.get('feature_names', []) if hasattr(self, 'features_meta') else []
        if self.mode == 'buy' and feature_names:
            # NEW Buy model: extract only dynamic features (26 features, no context)
            # The NEW buy model processes dynamic features only - no buy_* context features
            name_to_idx = {n: i for i, n in enumerate(feature_names)}
            dyn_idxs = [name_to_idx[n] for n in DYNAMIC_FEATURES if n in name_to_idx]
            if len(dyn_idxs) >= len(DYNAMIC_FEATURES):
                # Extract exactly the 26 dynamic features for the NEW buy model
                latest_seq = latest_seq[:, dyn_idxs[:len(DYNAMIC_FEATURES)]]
            else:
                # Fallback: take first 26 features as dynamic features
                latest_seq = latest_seq[:, :len(DYNAMIC_FEATURES)]
        elif latest_seq.shape[1] != self.model_feature_dim:
            if latest_seq.shape[1] > self.model_feature_dim:
                latest_seq = latest_seq[:, :self.model_feature_dim]
            else:
                pad = np.zeros((latest_seq.shape[0], self.model_feature_dim - latest_seq.shape[1]))
                latest_seq = np.hstack([latest_seq, pad])
        
        # For progressive evaluation, we use the current sequence state
        # In a real system, this would be built timestep by timestep
        return latest_seq
    
    def _calculate_execution_roi(self, current_seq_idxs: np.ndarray, fire_idx: int, fire_elapsed: float, all_idxs: np.ndarray) -> float:
        """Calculate ROI from execution 2s after model fires with 0.2% network fees."""
        if self.price_idx is None or (getattr(self, 'mode', 'sell') == 'sell' and self.buy_price_idx is None):
            return -0.2  # Just network fees if can't calculate
        
        # Find sequence 2s after fire (elapsed_time is time remaining, so subtract 2s)
        execution_elapsed = fire_elapsed - 2.0
        
        # Find closest sequence to execution time
        all_elapsed_times = self.elapsed_times[all_idxs]
        time_diffs = np.abs(all_elapsed_times - execution_elapsed)
        closest_idx = all_idxs[np.argmin(time_diffs)]
        
        execution_seq = self.sequences[closest_idx]
        
        # Adjust dimensions if needed
        if execution_seq.shape[1] != self.model_feature_dim:
            if execution_seq.shape[1] > self.model_feature_dim:
                execution_seq = execution_seq[:, :self.model_feature_dim]
            else:
                pad = np.zeros((execution_seq.shape[0], self.model_feature_dim - execution_seq.shape[1]))
                execution_seq = np.hstack([execution_seq, pad])
        
        # Calculate ROI with network fees
        if execution_seq.shape[1] > max(self.price_idx, self.buy_price_idx):
            # CRITICAL FIX: Denormalize prices before calculation
            normalized_execution_price = float(execution_seq[-1, self.price_idx])
            normalized_buy_price = float(execution_seq[-1, self.buy_price_idx])
            
            execution_price = self._denormalize_price(normalized_execution_price, self.price_idx)
            buy_price = self._denormalize_price(normalized_buy_price, self.buy_price_idx)
            
            if buy_price > 0:
                raw_roi = (execution_price / buy_price - 1.0) * 100.0
                return raw_roi - 0.2  # Subtract 0.2% network fees
        
        return -0.2  # Just network fees if calculation fails

    def _calculate_buy_execution_roi(self, current_seq_idxs: np.ndarray, fire_idx: int, fire_elapsed: float, all_idxs: np.ndarray) -> float:
        """Calculate ROI for buy: predicted buy vs final trade sell (minus 0.2%)."""
        if self.price_idx is None:
            return -0.2
        # Buy execution at 2s after fire
        execution_elapsed = fire_elapsed - 2.0
        all_elapsed_times = self.elapsed_times[all_idxs]
        closest_idx = all_idxs[np.argmin(np.abs(all_elapsed_times - execution_elapsed))]
        # For buy model without buy_price feature, use trade ROI directly
        final_idx = all_idxs[-1]
        final_trade_roi = float(self.trade_rois[final_idx])
        # Subtract fees from the final trade ROI
        return final_trade_roi - 0.2
    
    def _calculate_feature_importance(self, sequence: torch.Tensor, elapsed_time: float, top_k: int = 5) -> Dict[str, float]:
        """Calculate feature importance using gradient-based attribution."""
        if not hasattr(self, 'features_meta') or 'feature_names' not in self.features_meta:
            return {}
        
        feature_names = self.features_meta['feature_names']
        if len(feature_names) != sequence.shape[-1]:
            return {}
        
        # Store original model mode
        original_mode = self.model.training
        
        try:
            # CRITICAL FIX: Proper gradient computation setup
            # Store and restore model state properly
            was_training = self.model.training
            self.model.eval()  # Set to eval but enable gradients manually
            
            # Create fresh sequence tensor with proper gradient setup
            # Convert from float16 to float32 for gradient computation
            if sequence.dtype == torch.float16:
                sequence_float32 = sequence.float()
            else:
                sequence_float32 = sequence
                
            sequence_copy = sequence_float32.clone().detach().requires_grad_(True)
            elapsed_tensor = torch.tensor([elapsed_time], dtype=torch.float32, device=self.device)
            
            # Enable gradients for the model parameters temporarily
            for param in self.model.parameters():
                param.requires_grad_(True)
            
            # Forward pass with gradient tracking - use torch.enable_grad to override eval mode
            with torch.enable_grad():
                # Ensure model is in the right mode for gradient computation
                self.model.train()  # Temporarily enable training mode for gradients
                
                # Fix tensor dimensions - sequence_copy should be [1, seq_len, features]
                if sequence_copy.dim() == 2:  # [seq_len, features]
                    model_input = sequence_copy.unsqueeze(0)  # [1, seq_len, features]
                elif sequence_copy.dim() == 3:  # Already [batch, seq_len, features]
                    model_input = sequence_copy
                else:
                    raise ValueError(f"Unexpected sequence dimensions: {sequence_copy.shape}")
                
                p, thr, roi_pred, _, _, _, _ = self.model(model_input, elapsed_seconds=elapsed_tensor)
                
                # Ensure we have a scalar output for backward pass
                if p.dim() > 0:
                    p = p.squeeze()
                
                # Create a meaningful loss for gradient computation
                # Use the prediction probability as the target to maximize
                loss = p.sum() if p.numel() > 1 else p
                
                # Clear any existing gradients
                if sequence_copy.grad is not None:
                    sequence_copy.grad.zero_()
                
                # Calculate gradients with respect to input features
                loss.backward(retain_graph=False)
            
            # Get gradients and calculate importance
            if sequence_copy.grad is not None:
                gradients = sequence_copy.grad.abs()
                
                # Handle different gradient dimensions properly
                if model_input.dim() == 3 and sequence_copy.dim() == 2:
                    # We expanded dims for model input, so gradients might need adjustment
                    if gradients.dim() == 3:  # [1, seq_len, features] 
                        gradients = gradients.squeeze(0)  # Remove batch dimension -> [seq_len, features]
                
                # DEBUG: Check if gradients are non-zero
                total_grad_magnitude = gradients.sum().item()
                if total_grad_magnitude < 1e-12:
                    print(f"⚠️  [debug] Very small gradients detected: {total_grad_magnitude:.2e}")
                    # Try alternative: use input * gradient for attribution
                    input_for_grad = sequence_copy if sequence_copy.dim() == gradients.dim() else sequence_copy.unsqueeze(0)
                    if input_for_grad.shape == gradients.shape:
                        gradients = (input_for_grad * gradients).abs()
                        total_grad_magnitude = gradients.sum().item()
                        if total_grad_magnitude < 1e-12:
                            print(f"⚠️  [debug] Still very small gradients after input*grad: {total_grad_magnitude:.2e}")
                            return {}
                    else:
                        print(f"⚠️  [debug] Shape mismatch for input*grad: input={input_for_grad.shape}, grad={gradients.shape}")
                        return {}
                
                # Average importance across sequence timesteps for each feature
                if gradients.dim() == 3:  # [batch, seq_len, features]
                    feature_importance = gradients.mean(dim=(0, 1)).cpu().numpy()  # Average over batch and sequence
                elif gradients.dim() == 2:  # [seq_len, features]
                    feature_importance = gradients.mean(dim=0).cpu().numpy()
                else:
                    feature_importance = gradients.cpu().numpy()
                
                # Ensure it's 1D
                if feature_importance.ndim > 1:
                    feature_importance = feature_importance.flatten()
                
                # Normalize importance values to make them more interpretable
                max_importance = np.max(feature_importance) if len(feature_importance) > 0 else 1.0
                if max_importance > 0:
                    feature_importance = feature_importance / max_importance
                
                # Create importance dict with feature names
                importance_dict = {}
                for i, importance in enumerate(feature_importance):
                    if i < len(feature_names) and importance > 1e-12:  # Only include non-zero importance
                        importance_dict[feature_names[i]] = float(importance)
                
                # Sort by importance and return top_k
                if importance_dict:
                    sorted_features = sorted(importance_dict.items(), key=lambda x: x[1], reverse=True)
                    return dict(sorted_features[:top_k])
                else:
                    print(f"⚠️  [debug] No non-zero feature importance found")
                    return {}
            else:
                print(f"⚠️  [debug] No gradients computed for sequence")
                return {}
            
        except Exception as e:
            print(f"⚠️  [debug] Feature importance calculation failed: {e}")
            return {}
        finally:
            # Restore original model mode
            self.model.train(original_mode)
            
            # Clean up gradients
            if 'sequence_copy' in locals() and sequence_copy.grad is not None:
                sequence_copy.grad.zero_()
            if 'elapsed_tensor' in locals() and elapsed_tensor.grad is not None:
                elapsed_tensor.grad.zero_()
    
    def _analyze_feature_characteristics(self):
        """Analyze the decimal precision, range, and data characteristics of features."""
        if self.sequences is None or len(self.sequences) == 0:
            return
        
        print(f"🔬 FEATURE DATA ANALYSIS")
        print(f"📊 Sequence shape: {self.sequences.shape}")
        print(f"🔢 Data type: {self.sequences.dtype}")
        
        # Sample a few sequences for analysis
        sample_size = min(1000, len(self.sequences))
        sample_sequences = self.sequences[:sample_size]
        
        # Analyze each feature
        if hasattr(self, 'features_meta') and 'feature_names' in self.features_meta:
            feature_names = self.features_meta['feature_names']
            print(f"📋 Analyzing {len(feature_names)} features:")
            
            # Overall statistics
            all_values = sample_sequences.reshape(-1, sample_sequences.shape[-1])  # Flatten to [samples*timesteps, features]
            
            print(f"\n🎯 FEATURE PRECISION & RANGE ANALYSIS:")
            print(f"{'Feature':<20} {'Min':<12} {'Max':<12} {'Mean':<12} {'Std':<12} {'Precision':<10}")
            print("-" * 80)
            
            for i, feature_name in enumerate(feature_names):
                if i < all_values.shape[1]:
                    feature_values = all_values[:, i]
                    
                    # Basic statistics
                    min_val = float(np.min(feature_values))
                    max_val = float(np.max(feature_values))
                    mean_val = float(np.mean(feature_values))
                    std_val = float(np.std(feature_values))
                    
                    # Analyze decimal precision
                    # Find the smallest non-zero difference to estimate precision
                    unique_vals = np.unique(feature_values)
                    if len(unique_vals) > 1:
                        sorted_unique = np.sort(unique_vals)
                        diffs = np.diff(sorted_unique)
                        min_diff = np.min(diffs[diffs > 0]) if np.any(diffs > 0) else 0
                        
                        # Estimate decimal places
                        if min_diff > 0:
                            decimal_places = max(0, -int(np.floor(np.log10(min_diff))))
                            precision = f"~{decimal_places}dp"
                        else:
                            precision = "constant"
                    else:
                        precision = "constant"
                    
                    print(f"{feature_name:<20} {min_val:<12.2e} {max_val:<12.2e} {mean_val:<12.2e} {std_val:<12.2e} {precision:<10}")
            
            # Check for potential normalization
            print(f"\n🔍 NORMALIZATION ANALYSIS:")
            
            # Look for features that might be normalized (mean near 0, std near 1)
            normalized_features = []
            raw_features = []
            
            for i, feature_name in enumerate(feature_names):
                if i < all_values.shape[1]:
                    feature_values = all_values[:, i]
                    mean_val = float(np.mean(feature_values))
                    std_val = float(np.std(feature_values))
                    
                    if abs(mean_val) < 0.1 and abs(std_val - 1.0) < 0.1:
                        normalized_features.append(feature_name)
                    elif abs(mean_val) > 1.0 or std_val > 10.0 or feature_values.max() > 100:
                        raw_features.append(feature_name)
            
            if normalized_features:
                print(f"✅ Likely normalized features ({len(normalized_features)}): {', '.join(normalized_features[:5])}{'...' if len(normalized_features) > 5 else ''}")
            
            if raw_features:
                print(f"📊 Likely raw/unnormalized features ({len(raw_features)}): {', '.join(raw_features[:5])}{'...' if len(raw_features) > 5 else ''}")
            
            # Data type and memory analysis
            print(f"\n💾 MEMORY & STORAGE:")
            total_values = self.sequences.size
            memory_mb = (self.sequences.nbytes) / (1024 * 1024)
            print(f"📦 Total values: {total_values:,}")
            print(f"🗄️  Memory usage: {memory_mb:.1f} MB")
            print(f"🔢 Bytes per value: {self.sequences.itemsize}")
            
            # Check for any inf/nan values
            has_inf = np.isinf(self.sequences).any()
            has_nan = np.isnan(self.sequences).any()
            if has_inf or has_nan:
                print(f"⚠️  Data quality issues: inf={has_inf}, nan={has_nan}")
            else:
                print(f"✅ Data quality: No inf/nan values detected")
                
        else:
            print("❌ No feature names available for detailed analysis")
        
        print()
    
    def _print_progressive_result(self, result: dict):
        """Print detailed result for progressive evaluation with colors."""
        # ANSI color codes
        GREEN = '\033[92m'
        RED = '\033[91m'
        BLUE = '\033[94m'
        YELLOW = '\033[93m'
        CYAN = '\033[96m'
        RESET = '\033[0m'
        BOLD = '\033[1m'
        
        fired = result.get('should_act', result.get('should_sell', False))
        trade_id = result['trade_id']
        timeline_pct = f"{result['timeline_position']*100:.1f}%" if fired else "N/A"
        duration = f"{result['total_trade_duration_seconds']:.1f}s"
        
        is_buy_mode = getattr(self, 'mode', 'sell') == 'buy'

        # Buy-mode improvement metric and neutral optimal info
        if is_buy_mode:
            if fired and result.get('price_improvement_pct') is not None:
                imp = float(result['price_improvement_pct'])
                exec_metric = f"{GREEN}{imp:+.2f}%{RESET}" if imp > 0 else f"{RED}{imp:+.2f}%{RESET}"
            else:
                exec_metric = "N/A"
            # Optimal timing display: only show timing distance for buy mode
            if result['optimal_timing_elapsed'] is not None and result.get('seconds_from_optimal') is not None:
                optimal_info = f"{CYAN}{result['seconds_from_optimal']:+.1f}s_from_opt{RESET}"
            else:
                optimal_info = "N/A"
        else:
            # Color exec_roi based on value
            if fired:
                exec_roi_val = result['model_roi_if_sold']
                if exec_roi_val > 0:
                    exec_metric = f"{GREEN}{exec_roi_val:+.2f}%{RESET}"
                else:
                    exec_metric = f"{RED}{exec_roi_val:+.2f}%{RESET}"
            else:
                exec_metric = "N/A"
            # Color optimal info (sell mode prints ROI at optimal)
            optimal_info = "N/A"
            if result['optimal_timing_elapsed'] is not None:
                optimal_roi = result['optimal_timing_roi']
                from_optimal = result['seconds_from_optimal']
                roi_color = GREEN if optimal_roi > 0 else RED
                optimal_info = f"opt_ROI={roi_color}{optimal_roi:+.2f}%{RESET}, {CYAN}{from_optimal:+.1f}s_from_opt{RESET}" if from_optimal is not None else f"opt_ROI={roi_color}{optimal_roi:+.2f}%{RESET}"
        
        # Color fire info
        if fired:
            fire_info = f"{YELLOW}fired@step_{result['fire_timestep']}/{result['total_timesteps']}{RESET}"
        else:
            fire_info = f"{RED}no_fire{RESET}                "
        
        if is_buy_mode:
            print(f"{BLUE}Trade {trade_id:6d}{RESET} | {fire_info:30s} | timeline={timeline_pct:6s} | duration={duration:8s} | Δbuy={exec_metric:15s} | {optimal_info}")
        else:
            # Color final_roi based on value
            final_roi_val = result['actual_roi']
            final_roi = f"{GREEN}{final_roi_val:+.2f}%{RESET}" if final_roi_val > 0 else f"{RED}{final_roi_val:+.2f}%{RESET}"
            print(f"{BLUE}Trade {trade_id:6d}{RESET} | {fire_info:30s} | timeline={timeline_pct:6s} | duration={duration:8s} | exec_ROI={exec_metric:15s} | final={final_roi:15s} | {optimal_info}")
        
        # Print feature importance if available
        if fired and 'feature_importance' in result and result['feature_importance']:
            importance_items = []
            for feature, importance in result['feature_importance'].items():
                importance_items.append(f"{feature}={importance:.2e}")
            importance_str = ", ".join(importance_items)
            print(f"   {CYAN}Key features: {importance_str}{RESET}")


def main():
    parser = argparse.ArgumentParser(description="Model performance testing")
    parser.add_argument("--log", default="model_performance_log.jsonl", help="Log file")
    parser.add_argument("--interval", type=float, default=2.0, help="Interval between tests")
    parser.add_argument("--max-tests", type=int, help="Maximum tests to run")
    parser.add_argument("--features-dir", type=str, help="Features directory to test on (default: latest for inferred mode)")
    parser.add_argument("--sell-features-dir", type=str, help="Features directory for sell model (when testing both)")
    parser.add_argument("--buy-features-dir", type=str, help="Features directory for buy model (when testing both)")
    parser.add_argument("--model", type=str, help="Path to trained model checkpoint (single mode)")
    parser.add_argument("--sell-model", type=str, help="Path to sell model checkpoint (when testing both)")
    parser.add_argument("--buy-model", type=str, help="Path to buy model checkpoint (single mode auto-switches to buy; also used when testing both)")
    parser.add_argument("--mode", type=str, choices=["sell", "buy"], default="sell", help="Single-model mode (auto=buy if --buy-model provided)")
    parser.add_argument("--test-both", action="store_true", help="Test both buy and sell models on progressive trade sequences")
    parser.add_argument("--per-trade", action="store_true", help="Run per-trade sliding evaluation")
    parser.add_argument("--trades", type=int, default=50, help="Number of trades for per-trade evaluation")
    parser.add_argument("--roi-filter", type=str, choices=["all", "positive", "negative"], default="all",
                       help="Filter trades by final ROI: 'all' (default), 'positive' (>0%), 'negative' (<0%)")
    parser.add_argument("--build-features", action="store_true", help="Build features before testing")
    parser.add_argument("--csv", type=str, help="CSV file path for building features (required if --build-features)")
    parser.add_argument("--max-trades-build", type=int, default=100, help="Max trades for feature building (when --build-features)")
    
    args = parser.parse_args()
    
    # Handle feature building if requested
    features_dir = args.features_dir
    if args.build_features:
        if not args.csv:
            print("❌ --csv is required when using --build-features")
            return
        if not os.path.isabs(args.csv):
            print("❌ --csv must be an absolute path")
            return
            
        print(f"🔧 Building features with ROI filter: {args.roi_filter}")
        from models.build_features_sell import build_features
        
        project_root = os.path.dirname(os.path.abspath(__file__))
        features_dir = build_features(
            csv_path=args.csv,
            out_root=os.path.join(project_root, "features"),
            force_new=True,  # Always create new version for filtered features
            max_rows=None,
            project_root=project_root,
            max_trades=args.max_trades_build,
            roi_filter=args.roi_filter,
        )
        print(f"✅ Built features: {features_dir}")
    elif args.roi_filter != "all":
        print("⚠️  ROI filter specified but no feature building - filter will be ignored during testing")
    
    # Auto-select buy mode if a buy model path is provided (unless testing both)
    effective_mode = args.mode
    if args.test_both:
        effective_mode = None
    else:
        if args.buy_model and not args.mode:
            effective_mode = "buy"
        elif args.buy_model and args.mode != "buy":
            effective_mode = "buy"
        elif args.model and os.path.basename(args.model).startswith("ft_buy"):
            effective_mode = "buy"

    if not args.test_both:
        tester = ModelTester(
            log_file=args.log,
            test_features_dir=features_dir,
            model_path=(args.buy_model if effective_mode == "buy" and args.buy_model else args.model),
            mode=(effective_mode or "sell"),
            per_trade=args.per_trade,
            num_trades=args.trades,
            roi_filter=args.roi_filter,
        )
        tester.run_continuous_testing(interval_seconds=args.interval, max_tests=args.max_tests)
    else:
        # Test both models on progressive trade sequences
        features_sell = args.sell_features_dir or features_dir or _find_latest_features_dir(os.path.join(os.path.dirname(os.path.abspath(__file__)), "features"), "sell_v")
        features_buy = args.buy_features_dir or features_dir or _find_latest_features_dir(os.path.join(os.path.dirname(os.path.abspath(__file__)), "features"), "buy_v")
        log_sell = args.log.replace('.jsonl', '_sell.jsonl')
        log_buy = args.log.replace('.jsonl', '_buy.jsonl')
        tester_sell = ModelTester(
            log_file=log_sell,
            test_features_dir=features_sell,
            model_path=(args.sell_model or args.model),
            mode="sell",
            per_trade=args.per_trade,
            num_trades=args.trades,
            roi_filter=args.roi_filter,
        )
        tester_buy = ModelTester(
            log_file=log_buy,
            test_features_dir=features_buy,
            model_path=(args.buy_model or args.model),
            mode="buy",
            per_trade=args.per_trade,
            num_trades=args.trades,
            roi_filter=args.roi_filter,
        )
        # Force progressive per-trade evaluation on the same selected trades
        tester_sell.per_trade = True
        tester_buy.per_trade = True

        # Build a common balanced trade selection from the buy tester dataset by default
        trade_ids = tester_buy.trade_ids.astype(np.int64)
        unique_ids = np.unique(trade_ids)
        rng = np.random.default_rng()
        # Balanced pick (half profitable, half losing)
        profitable, losing = [], []
        for tid in unique_ids:
            mask = trade_ids == tid
            rois = tester_buy.trade_rois[mask]
            if len(rois) == 0:
                continue
            (profitable if rois[-1] > 0 else losing).append(tid)
        half = args.trades // 2
        rem = args.trades % 2
        if len(profitable) >= half + rem and len(losing) >= half:
            pick = np.concatenate([
                rng.choice(profitable, size=half + rem, replace=False),
                rng.choice(losing, size=half, replace=False),
            ])
        else:
            # Fallback to random
            pick = rng.choice(unique_ids, size=min(args.trades, len(unique_ids)), replace=False)

        print("-" * 60)
        print("Testing BOTH models on the same progressive trade set…")
        for tid in pick:
            res_b = tester_buy.evaluate_single_trade_progressive(int(tid))
            # Chain: run sell after predicted buy (if buy fired)
            start_elapsed = res_b['elapsed_time'] if res_b and res_b.get('should_act', False) else None
            res_s = tester_sell.evaluate_single_trade_progressive(int(tid), start_elapsed=start_elapsed)
            if res_b:
                tester_buy.test_count += 1
                tester_buy.log_result(res_b)
            if res_s:
                tester_sell.test_count += 1
                tester_sell.log_result(res_s)
            # Print compact combined summary per trade
            def fmt(res):
                if not res:
                    return "no_fire"
                fired = res.get('should_act', False)
                p = res.get('prob_action', 0.0)
                thr = res.get('threshold', 0.0)
                exec_roi = res.get('model_roi_if_sold', 0.0)
                return f"fire={fired} p={p:.2f}/{thr:.2f} execROI={exec_roi:+.2f}%"
            print(f"Trade {int(tid)} | BUY: {fmt(res_b)} | SELL: {fmt(res_s)}")

        print("\nSummary — BUY model:")
        tester_buy.print_session_stats()
        print("\nSummary — SELL model:")
        tester_sell.print_session_stats()

if __name__ == "__main__":
    main()
