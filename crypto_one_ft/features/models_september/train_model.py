#!/usr/bin/env python3
"""
Training with:
- Event-time (hazard) classification [1..H] + censor (main objective)
- Continuous percentile & graded relevance for returns (aux)
- Real-time gating utilities (EWMA + persistence)

X is expected as [N, T, F]. If older files are [N, F, T], we auto-fix.
"""

# Set CUDA memory management for better fragmentation handling
import os
os.environ['PYTORCH_CUDA_ALLOC_CONF'] = 'expandable_segments:True'

import argparse
import torch, torch.nn as nn, torch.nn.functional as F, torch.optim as optim
from torch.utils.data import Dataset, DataLoader
import numpy as np, pandas as pd, math, json
from typing import Tuple, Optional
from pathlib import Path
import warnings; warnings.filterwarnings('ignore')
from concurrent.futures import ThreadPoolExecutor
import multiprocessing as mp

from transformer_model import create_model  # event-time head + spotlight prior
from augmentation_config import ACTIVE_CONFIG  # Configurable data augmentation


# Window configuration (aligned with 15-minute aggregated dataset)
WINDOW_HISTORY_CANDLES = 60
WINDOW_FUTURE_CANDLES = 60
STEP_MINUTES = 15

BUY_MODEL_HIDDEN_DIM = 16
BUY_MODEL_NUM_LAYERS = 2
BUY_MODEL_NUM_HEADS = 4
BUY_MODEL_NUM_GROUPS = 32
ROOT_DIR = Path(__file__).resolve().parent
DATASET_FILENAMES = [
    "SOLUSDT_15m_Aug-Sep_2025.csv",
    "SOLUSDT_15m_full.parquet",
    "SOLUSDT_15m.parquet",
    "new_candles_15m.parquet",
]
DEFAULT_DATASET = ROOT_DIR / "SOLUSDT_15m_Aug-Sep_2025.csv"
DOCS_DIR_CANDIDATES = [
    Path.home() / "Documents",
    Path("/home/server/Documents"),
    Path("/home/sol/Documents"),
]

_PRECISION_CHOICES = ("fp16", "fp32", "fp64")


def _env_precision_default(env_key: str, fallback: str = "fp32") -> str:
    raw = os.environ.get(env_key, fallback)
    if not raw:
        return fallback
    candidate = raw.strip().lower()
    if candidate not in _PRECISION_CHOICES:
        print(f"⚠️  Unknown {env_key} value '{raw}', defaulting to {fallback}.")
        return fallback
    return candidate


def _resolve_dataset_path(env_var: str = "TRAIN_BUY_DATASET") -> Path:
    """Locate the raw 15m dataset used to rebuild features before training."""
    env_value = os.environ.get(env_var, "").strip()
    if env_value:
        override = Path(env_value).expanduser()
        if override.exists():
            return override
        raise FileNotFoundError(f"TRAIN_BUY_DATASET set to {override}, but file was not found.")

    if DEFAULT_DATASET.exists():
        return DEFAULT_DATASET

    raise FileNotFoundError(
        f"Expected BUY dataset at {DEFAULT_DATASET}, but it was not found. "
        "Set TRAIN_BUY_DATASET to override."
    )


def _invoke_builder_module(module, argv) -> None:
    """Run a feature builder module with a synthetic argv vector."""
    import sys

    prev_argv = sys.argv
    try:
        sys.argv = list(argv)
        module.main()
    finally:
        sys.argv = prev_argv


def _rebuild_buy_feature_bundles() -> Path:
    """Regenerate BUY feature tensors from the full raw dataset."""
    dataset_path = _resolve_dataset_path()
    ROOT_DIR.mkdir(parents=True, exist_ok=True)
    print(f"♻️  Rebuilding BUY feature bundles from {dataset_path}")

    import feature_builder_15m_buy as fb_buy  # noqa: WPF001

    builder_entry = getattr(fb_buy, "__file__", "feature_builder_15m_buy.py")
    argv = [
        str(builder_entry),
        "--src",
        str(dataset_path),
        "--out",
        str(ROOT_DIR),
    ]
    _invoke_builder_module(fb_buy, argv)
    return dataset_path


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
    pct = ranks.astype(np.float32) / max(1, (n - 1))

    pos = np.maximum(wins, 0.0)
    mx = pos.max()
    graded = np.sqrt(pos / mx) if mx > 0 else np.zeros_like(pos)

    stats = dict(n_total=n, n_winsorized=int(((raw < p1) | (raw > p99)).sum()))
    return pct, stats


# ---------- Dataset ----------
class CryptoSequenceDataset(Dataset):
    def __init__(self, X, A, M, split='train', create_ranking=True, hazard_horizon=30,
                 horizon_minutes=None, setup_info=None, entry_target: str | None = None,
                 context_minutes: int | None = None, F: np.ndarray | None = None):
        self.X = np.asarray(X, dtype=np.float32)
        self.A = np.asarray(A, dtype=np.float32)
        self.F = np.asarray(F, dtype=np.float32) if F is not None else None
        if self.F is not None and len(self.F) != len(self.X):
            print(f"⚠️  Future tensor length {len(self.F)} != X length {len(self.X)}; dropping future features for this split.")
            self.F = None
        self.M = M.copy()
        self.split = split
        self.H = int(hazard_horizon)
        self.horizon_minutes = sorted(horizon_minutes or [])
        self.setup_info = setup_info or {}
        self.entry_target = entry_target
        total_minutes = self.X.shape[1] if self.X.ndim >= 3 else 0
        self.context_minutes = int(context_minutes) if context_minutes is not None else total_minutes
        self.context_minutes = max(1, min(self.context_minutes, total_minutes))
        if self.F is not None and self.F.ndim >= 3:
            self.future_minutes = int(self.F.shape[1])
        else:
            self.future_minutes = max(0, total_minutes - self.context_minutes)

        self.return_cols = sorted([c for c in self.M.columns if c.startswith('return_')])
        if not self.horizon_minutes:
            def _parse_minutes(col):
                try:
                    return int(col.split('_')[1].rstrip('m'))
                except Exception:
                    return None
            minutes = [_parse_minutes(c) for c in self.return_cols]
            self.horizon_minutes = sorted([m for m in minutes if m is not None])

        uniq = self.M['mint'].unique()
        self.mint2id = {m:i for i,m in enumerate(uniq)}
        self.M['mint_id'] = self.M['mint'].map(self.mint2id)

        hazard_col = 'hazard_event_index_window' if 'hazard_event_index_window' in self.M.columns else 'hazard_event_index_30m'
        if hazard_col not in self.M.columns:
            raise ValueError("metadata missing hazard event index column")
        self.hazard_col = hazard_col
        self.hazard_index = self.M[hazard_col].astype(np.int64).values  # 0..H
        self.mint_ids_arr = self.M['mint_id'].values
        self.liquidity_arr = self.M['liquidity'].values if 'liquidity' in self.M.columns else np.zeros(len(self.M), np.float32)

        if create_ranking:
            self._create_ranking_targets()

        self.target_cols = {
            'ranking_scores': [c for c in self.M.columns if c.startswith('ranking_score_')],
            'graded_relevance': [c for c in self.M.columns if c.startswith('graded_relevance_')],
            'returns': self.return_cols,
        }

        self.rank_arrs = {c: self.M[c].values for c in self.target_cols['ranking_scores']}
        self.grad_arrs = {c: self.M[c].values for c in self.target_cols['graded_relevance']}
        self.ret_arrs  = {c: self.M[c].values for c in self.target_cols['returns']}
        
        # Auxiliary setup targets (binary + continuous)
        self.setup_bin_cols = [c for c in self.setup_info.get('bin_columns', []) if c in self.M.columns]
        self.setup_cont_cols = [c for c in self.setup_info.get('cont_columns', []) if c in self.M.columns]
        self.setup_bin_targets = (
            self.M[self.setup_bin_cols].fillna(0.0).to_numpy(dtype=np.float32)
            if self.setup_bin_cols else None
        )
        if self.setup_cont_cols:
            cont_values = self.M[self.setup_cont_cols].copy().fillna(0.0).to_numpy(dtype=np.float32)
            mean_from_info = self.setup_info.get('cont_mean') if isinstance(self.setup_info, dict) else None
            std_from_info = self.setup_info.get('cont_std') if isinstance(self.setup_info, dict) else None

            if mean_from_info is not None and std_from_info is not None:
                cont_mean = np.asarray(mean_from_info, dtype=np.float32)
                cont_std = np.asarray(std_from_info, dtype=np.float32)
            else:
                cont_mean = np.mean(cont_values, axis=0)
                cont_std = np.std(cont_values, axis=0)
                self.setup_cont_stats = {
                    'mean': cont_mean.tolist(),
                    'std': cont_std.tolist(),
                }
            cont_std = np.where(np.abs(cont_std) < 1e-6, 1.0, cont_std)
            cont_values = (cont_values - cont_mean) / cont_std
            cont_values = np.clip(cont_values, -10.0, 10.0)
            self.setup_cont_targets = cont_values
            print("✓ Normalised setup_cont targets (z-score, clipped to ±10)")
        else:
            self.setup_cont_targets = None

        if self.setup_cont_targets is not None:
            self._append_setup_features(self.setup_cont_targets)

        # Quantile risk targets
        default_levels = [0.05, 0.25, 0.5, 0.75]
        self.quantile_levels = self.setup_info.get('quantile_levels', default_levels)
        def _col_for_level(level: float) -> str:
            return f"risk_quantile_{int(round(level * 100)):02d}"

        ordered_cols = []
        for level in self.quantile_levels:
            col_name = _col_for_level(level)
            if col_name in self.M.columns:
                ordered_cols.append(col_name)
        self.quantile_cols = ordered_cols
        self.quantile_targets = (
            self.M[self.quantile_cols].fillna(0.0).to_numpy(dtype=np.float32)
            if self.quantile_cols else None
        )

        # Entry price for cheap-vs-expensive ranking within positives
        self.entry_price_arr = (
            self.M['entry_price'].astype(np.float32).values
            if 'entry_price' in self.M.columns else np.zeros(len(self.M), dtype=np.float32)
        )

        # ROI target arrays - don't initialize as empty dict, will be set by _create_roi_targets
        # self.roi_targets = {}  # Don't override here - it's set in _create_roi_targets

        print(f"{split.upper()} dataset: {len(self.X)} sequences (context={self.context_minutes}m, future={self.future_minutes}m)")

    def _create_ranking_targets(self):
        print("Creating continuous percentile + graded relevance targets (aux)...")
        horizons = self.horizon_minutes if self.horizon_minutes else []
        with ThreadPoolExecutor(max_workers=mp.cpu_count()) as ex:
            futs = [(h, ex.submit(create_ranking_for_horizon, self.M, h)) for h in horizons]
            for h, f in futs:
                pct, stats = f.result()
                if pct is None: continue
                col = f'return_{h}m'
                rank_col = f'ranking_score_{h}m'
                grad_col = f'graded_relevance_{h}m'
                self.M[rank_col] = pct
                ret = self.M[col].values if col in self.M.columns else np.zeros(len(self.M))
                p1, p99 = np.percentile(ret, [1, 99])
                wins = np.clip(ret, p1, p99)
                pos = np.maximum(wins, 0)
                mx = pos.max()
                graded = np.sqrt(pos / mx) if mx > 0 else np.zeros_like(pos)
                self.M[grad_col] = graded
                print(f"✓ {h}m target ready (winsorized {stats['n_winsorized']})")

        # Create ROI-optimized targets
        self._create_roi_targets()
        
    def _create_roi_targets(self, roi_horizon=1, balance_dataset=True):
        """
        Create ROI-optimized training targets with CONFIGURABLE data augmentation
        Uses settings from augmentation_config.py for easy customization
        
        Args:
            roi_horizon: Horizon for ROI calculation (minutes)
            balance_dataset: Whether to apply augmentation
        """
        # Load configuration from config file
        config = ACTIVE_CONFIG
        
        print(f"Creating CONFIGURABLE BALANCED dataset using {config.__name__}:")
        config.print_config()
        
        # Use the best future return if available, otherwise fall back to the shortest-horizon return
        if 'best_future_return_pct' in self.M.columns:
            roi_col = 'best_future_return_pct'
        elif self.return_cols:
            roi_col = self.return_cols[0]
        else:
            roi_col = None

        if roi_col is None or roi_col not in self.M.columns:
            print("ERROR: No suitable ROI column found in metadata, cannot create ROI targets")
            return
            
        roi_values = self.M[roi_col].values
        
        # Clean extreme values using config parameters
        actual_roi = np.clip(roi_values, config.ROI_CLIP_MIN, config.ROI_CLIP_MAX)
        
        # Create binary "should enter" targets using preferred entry label
        preferred = (self.entry_target or "auto").lower()
        if preferred == "trough_safe" and 'trough_safe_label' in self.M.columns:
            should_enter = self.M['trough_safe_label'].astype(np.float32).values
            label_used = "trough_safe_label"
        elif preferred in {"should_enter", "legacy"} and 'should_enter_label' in self.M.columns:
            should_enter = self.M['should_enter_label'].astype(np.float32).values
            label_used = "should_enter_label"
        elif preferred == "trough_safe":
            # fallback if requested label missing
            profitable_threshold = config.PROFITABLE_THRESHOLD
            should_enter = (actual_roi > profitable_threshold).astype(np.float32)
            label_used = f"profit_{config.PROFITABLE_THRESHOLD}"
        else:
            # auto: prefer trough_safe when present, else should_enter, else ROI threshold
            if 'trough_safe_label' in self.M.columns:
                should_enter = self.M['trough_safe_label'].astype(np.float32).values
                label_used = "trough_safe_label"
            elif 'should_enter_label' in self.M.columns:
                should_enter = self.M['should_enter_label'].astype(np.float32).values
                label_used = "should_enter_label"
            else:
                profitable_threshold = config.PROFITABLE_THRESHOLD
                should_enter = (actual_roi > profitable_threshold).astype(np.float32)
                label_used = f"profit_{config.PROFITABLE_THRESHOLD}"
        
        # Store original counts for later reference
        original_positive_count = int(should_enter.sum())
        original_negative_count = len(should_enter) - original_positive_count
        original_total_count = len(should_enter)
        self.original_size = original_total_count  # Store for later printing
        original_positive_rate = original_positive_count / original_total_count
        
        print(f"Original dataset ({label_used}): {original_positive_count} pos, {original_negative_count} neg ({original_positive_rate*100:.1f}% positive)")
        
        # DATA AUGMENTATION HAS BEEN MOVED TO FEATURE BUILDER
        # The feature builder now handles 50/50 balanced oversampling during dataset creation
        if balance_dataset and self.split == 'train':
            print("ℹ️ Data augmentation has been moved to feature builder for better label consistency")
            print("  Use --augment flag in feature_builder_1s_candles.py to create balanced datasets")
            actual_roi, should_enter = self._rebalance_entry_targets(actual_roi, should_enter, config)

        # Store both legacy and new ROI labels for downstream consumers
        self.M['actual_roi_window'] = actual_roi
        self.M['actual_roi_1m'] = actual_roi
        self.M['should_enter'] = should_enter
        self.profit_threshold = float(config.PROFITABLE_THRESHOLD)
        
        # Create quality score for entry timing
        quality_scores = np.zeros_like(actual_roi)
        for mint in self.M['mint'].unique():
            mint_mask = (self.M['mint'] == mint)
            mint_rois = actual_roi[mint_mask]
            
            if len(mint_rois) > 1:
                percentile_ranks = np.zeros_like(mint_rois)
                for i, roi in enumerate(mint_rois):
                    percentile_ranks[i] = (mint_rois < roi).sum() / len(mint_rois)
                quality_scores[mint_mask] = percentile_ranks
            else:
                quality_scores[mint_mask] = 0.5
        
        self.M['entry_quality'] = quality_scores
        
        # Update arrays and indices after augmentation
        if hasattr(self, 'mint2id'):
            # Update mint mappings for new data
            uniq = self.M['mint'].unique()
            self.mint2id = {m:i for i,m in enumerate(uniq)}
            self.M['mint_id'] = self.M['mint'].map(self.mint2id)
            
        # Update array references
        self.hazard_index = self.M[self.hazard_col].astype(np.int64).values if self.hazard_col in self.M.columns else np.zeros(len(self.M), np.int64)
        self.mint_ids_arr = self.M['mint_id'].values
        self.liquidity_arr = self.M['liquidity'].values if 'liquidity' in self.M.columns else np.zeros(len(self.M), np.float32)
        
        # Store ROI targets in arrays for fast access
        self.roi_targets = {
            'actual_roi_window': self.M['actual_roi_window'].values,
            'actual_roi_1m': self.M['actual_roi_1m'].values,
            'should_enter': self.M['should_enter'].values,
            'entry_quality': self.M['entry_quality'].values
        }

    def _rebalance_entry_targets(self, actual_roi, should_enter, config):
        """Balance positive/negative entry labels by resampling sequences."""
        pos_idx = np.flatnonzero(should_enter >= 0.5)
        neg_idx = np.flatnonzero(should_enter < 0.5)
        total = len(should_enter)

        if total == 0 or pos_idx.size == 0 or neg_idx.size == 0:
            print("⚠️ Skipping rebalancing (insufficient class diversity)")
            return actual_roi, should_enter

        target_total = max(total, int(math.ceil(total * getattr(config, 'AUGMENTATION_FACTOR', 1.0))))
        target_pos = int(round(target_total * getattr(config, 'TARGET_POSITIVE_RATIO', 0.5)))
        target_neg = target_total - target_pos
        target_pos = max(target_pos, 1)
        target_neg = max(target_neg, 1)

        pos_sel = np.random.choice(pos_idx, size=target_pos, replace=target_pos > pos_idx.size)
        neg_sel = np.random.choice(neg_idx, size=target_neg, replace=target_neg > neg_idx.size)
        new_idx = np.concatenate([pos_sel, neg_sel])
        np.random.shuffle(new_idx)

        self.X = self.X[new_idx].copy()
        self.A = self.A[new_idx].copy()
        if self.F is not None:
            self.F = self.F[new_idx].copy()
        self.M = self.M.iloc[new_idx].reset_index(drop=True)

        rebalanced_roi = actual_roi[new_idx]
        rebalanced_should_enter = should_enter[new_idx]

        feature_noise = getattr(config, 'FEATURE_NOISE_STD', 0.0) or 0.0
        if feature_noise > 0:
            noise = np.random.normal(0.0, feature_noise, size=self.X.shape)
            self.X = self.X + noise

        achieved_pos = float(rebalanced_should_enter.mean()) * 100.0
        pos_count = int(rebalanced_should_enter.sum())
        neg_count = len(rebalanced_should_enter) - pos_count
        print("============================================================")
        print("📊 FINAL DATASET SIZE AFTER REBALANCING (TRAIN):")
        print(f"  Original dataset: {total} sequences")
        print(f"  Final dataset: {len(rebalanced_should_enter)} sequences")
        print(f"  Positives: {pos_count} ({achieved_pos:.1f}%)")
        print(f"  Negatives: {neg_count} ({100.0 - achieved_pos:.1f}%)")
        print(f"  Oversample factor: {len(rebalanced_should_enter) / max(total,1):.2f}x")
        print(f"  Target ratio: {config.TARGET_POSITIVE_RATIO*100:.1f}% / {config.TARGET_NEGATIVE_RATIO*100:.1f}%")
        print("============================================================")

        return rebalanced_roi, rebalanced_should_enter
        
        print(f"✓ Final ROI targets created:")
        print(f"  - Profitable entries: {should_enter.sum()}/{len(should_enter)} ({100*should_enter.mean():.1f}%)")
        print(f"  - Average ROI: {actual_roi.mean():.2f}% (std: {actual_roi.std():.2f}%)")
        print(f"  - ROI range: [{actual_roi.min():.1f}%, {actual_roi.max():.1f}%]")
        
        # Print final dataset size clearly
        print(f"\n{'='*60}")
        print(f"📊 FINAL DATASET SIZE AFTER AUGMENTATION ({self.split.upper()}):")
        print(f"  Original dataset: {self.original_size} sequences")
        print(f"  Final dataset: {len(self.X)} sequences")
        if len(self.X) != self.original_size:
            print(f"  Multiplier: {len(self.X)/self.original_size:.2f}x")
            print(f"  Total added: {len(self.X) - self.original_size} sequences")
        else:
            print(f"  No augmentation (validation/test set)")
        print(f"{'='*60}\n")

    def __len__(self): return len(self.X)

    def __getitem__(self, idx):
        x = torch.tensor(self.X[idx], dtype=torch.float32)           # [M, S, F] - single-precision hierarchical
        a = torch.tensor(self.A[idx], dtype=torch.float32)           # [M, S] - single-precision hierarchical
        x_future = torch.tensor(self.F[idx], dtype=torch.float32) if self.F is not None else None
        x = torch.nan_to_num(x, nan=0.0, posinf=1e10, neginf=-1e10)
        a = torch.nan_to_num(a, nan=0.1, posinf=10.0, neginf=0.1)
        if x_future is not None:
            x_future = torch.nan_to_num(x_future, nan=0.0, posinf=1e10, neginf=-1e10)
        else:
            # Use empty tensor so DataLoader collate works; model ignores zero-length future
            x_future = torch.tensor([], dtype=torch.float32)

        rank_t = {c: torch.tensor([self.rank_arrs[c][idx]], dtype=torch.float32)  # single precision
                  for c in self.target_cols['ranking_scores']}
        grad_t = {c: torch.tensor([self.grad_arrs[c][idx]], dtype=torch.float32)  # single precision
                  for c in self.target_cols['graded_relevance']}
        ret_t  = {c: torch.tensor([self.ret_arrs[c][idx]], dtype=torch.float32)   # single precision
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
                targets[key] = torch.tensor([values[idx]], dtype=torch.float32)  # single precision for ROI targets

        if self.setup_bin_targets is not None:
            targets['setup_bin'] = torch.tensor(self.setup_bin_targets[idx], dtype=torch.float32)
        if self.setup_cont_targets is not None:
            targets['setup_cont'] = torch.tensor(self.setup_cont_targets[idx], dtype=torch.float32)
        if self.quantile_targets is not None:
            targets['roi_quantiles'] = torch.tensor(self.quantile_targets[idx], dtype=torch.float32)

        # Add entry_price for intra-positive ranking (used only in loss, not fed to model)
        targets['entry_price'] = torch.tensor([self.entry_price_arr[idx]], dtype=torch.float32)

        # Add best_future_return_pct for price-aware ranking and walk-forward consistency
        if 'best_future_return_pct' in self.M.columns:
            targets['best_future_return_pct'] = torch.tensor([self.M.at[idx, 'best_future_return_pct']], dtype=torch.float32)

        # Add timestamp index to order samples within batch for walk-forward consistency
        targets['timestamp_idx'] = torch.tensor([idx], dtype=torch.float32)

        return {
            'sequence': x,
            'future_sequence': x_future,
            'attention_weights': a,
            'mint_id': int(self.mint_ids_arr[idx]),
            'targets': targets,
            'liquidity': float(self.liquidity_arr[idx])
        }

    def _append_setup_features(self, normalized_features: np.ndarray) -> None:
        if normalized_features is None:
            return
        N, T, S, F = self.X.shape
        setup_feat = normalized_features[:, None, None, :]
        setup_feat = np.repeat(setup_feat, T, axis=1)
        if S > 1:
            setup_feat = np.repeat(setup_feat, S, axis=2)
        self.X = np.concatenate([self.X, setup_feat.astype(self.X.dtype)], axis=-1)


# ---------- Loss ----------
class TradingLoss(nn.Module):
    def __init__(self, horizons=None, hazard_horizon=30, w_hazard=1.0, w_rank=0.2, w_ret=0.05):
        super().__init__()
        self.horizons = horizons or [1, 5, 15, 25]
        self.H = int(hazard_horizon)
        self.w_hazard, self.w_rank, self.w_ret = w_hazard, w_rank, w_ret
        if self.horizons:
            base_weight = 1.0 / len(self.horizons)
            self.horizon_weights = {h: base_weight for h in self.horizons}
        else:
            self.horizon_weights = {}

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
                total += self.w_rank * self.horizon_weights.get(h, 1.0) * rank_loss
                parts[f'{h}m_rank'] = float(rank_loss.item())
            if rt in predictions and rt in targets:
                reg_loss = F.smooth_l1_loss(predictions[rt], targets[rt].squeeze(), beta=0.1)
                total += self.w_ret * self.horizon_weights.get(h, 1.0) * reg_loss
                parts[f'{h}m_ret'] = float(reg_loss.item())

        return total, parts


def pairwise_rank_loss(scores, labels, k=5, margin=0.2):
    """Pairwise ranking loss to better separate positive and negative examples"""
    pos_idx = torch.nonzero(labels > 0.5, as_tuple=False).flatten()
    if len(pos_idx) == 0: 
        return torch.zeros((), device=scores.device, dtype=scores.dtype)
    neg_idx = torch.nonzero(labels <= 0.5, as_tuple=False).flatten()
    
    with torch.no_grad():
        hard_neg = neg_idx[torch.topk(scores[neg_idx], k=min(k, len(neg_idx))).indices]
    s_pos = scores[pos_idx][:, None]
    s_neg = scores[hard_neg][None, :]
    return F.relu(margin - (s_pos - s_neg)).mean()


def cheap_positive_margin_loss(entry_logits, should_enter, entry_price, margin: float = 0.05):
    """
    Simple intra-positive ranking: among positives, cheaper entries should score at least `margin` higher.
    Uses the cheapest and priciest positives in the batch.
    """
    pos_mask = (should_enter > 0.5).squeeze(-1)
    if pos_mask.sum() < 2:
        return torch.zeros((), device=entry_logits.device, dtype=entry_logits.dtype)

    prices = entry_price[pos_mask]
    logits = entry_logits[pos_mask]

    # Identify cheapest and most expensive positive
    cheap_idx = torch.argmin(prices)
    rich_idx = torch.argmax(prices)

    logit_cheap = logits[cheap_idx]
    logit_rich = logits[rich_idx]

    return F.relu(margin - (logit_cheap - logit_rich)).mean()


def price_aware_wait_loss(entry_logits, entry_price, bfr, should_enter, ts_index, window=20,
                          gain_margin=0.5, price_cap=0.3, lambda_price=1.0, base_margin=0.05):
    """
    Encourage waiting only when a clearly better, not-much-more-expensive opportunity exists within `window`.
    - entry_logits: [B]
    - entry_price: [B]
    - bfr: best_future_return_pct [B]
    - should_enter: labels [B]
    - ts_index: sortable index (timestamp order) [B]
    """
    device = entry_logits.device
    # Group by mint if provided in batch; fallback to single group
    # We infer groups from ts_index sort order alone here; caller should pre-filter per mint.
    order = torch.argsort(ts_index)
    logits_o = entry_logits[order]
    price_o = entry_price[order]
    bfr_o = bfr[order]
    labels_o = should_enter[order]
    n = len(order)
    if n < 2:
        return torch.zeros((), device=device, dtype=entry_logits.dtype)

    total = torch.tensor(0.0, device=device, dtype=entry_logits.dtype)
    count = 0
    for i in range(n):
        # skip negatives; focus on candidate entries
        if labels_o[i] <= 0.5:
            continue
        end = min(n, i + window + 1)
        if end <= i + 1:
            continue
        seg_bfr = bfr_o[i+1:end]
        seg_price = price_o[i+1:end]
        seg_logits = logits_o[i+1:end]
        if len(seg_bfr) == 0:
            continue
        j_rel = torch.argmax(seg_bfr)
        j = i + 1 + int(j_rel)
        return_gap = seg_bfr[j_rel] - bfr_o[i]
        price_gap = (seg_price[j_rel] / price_o[i] - 1.0) * 100.0
        if price_gap > price_cap:
            continue
        if return_gap < gain_margin:
            continue
        net_adv = return_gap - lambda_price * max(price_gap, 0.0)
        if net_adv <= 0:
            continue
        margin = base_margin * float(net_adv) / (abs(float(bfr_o[i])) + 1.0)
        loss = F.relu(margin - (logits_o[j] - logits_o[i]))
        total = total + loss
        count += 1
    if count == 0:
        return torch.zeros((), device=device, dtype=entry_logits.dtype)
    return total / count


def walk_consistency_loss(entry_logits, should_enter, ts_index, eps=0.02):
    """
    Encourage small changes between adjacent timesteps when labels are stable or improving.
    If label worsens, skip (do not penalize correct flips).
    """
    order = torch.argsort(ts_index)
    logits_o = entry_logits[order]
    labels_o = should_enter[order]
    if len(order) < 2:
        return torch.zeros((), device=entry_logits.device, dtype=entry_logits.dtype)
    diffs = logits_o[1:] - logits_o[:-1]
    same = (labels_o[1:] == labels_o[:-1])
    better = (labels_o[1:] > labels_o[:-1])
    loss = torch.tensor(0.0, device=entry_logits.device, dtype=entry_logits.dtype)
    count = 0
    # small smooth penalty when labels equal
    if same.any():
        loss = loss + torch.abs(diffs[same]).mean()
        count += 1
    # hinge when label improves: later logit should not be lower by more than eps
    if better.any():
        hinge = F.relu(eps - diffs[better]).mean()
        loss = loss + hinge
        count += 1
    if count == 0:
        return torch.zeros((), device=entry_logits.device, dtype=entry_logits.dtype)
    return loss / count


class ROIOptimizedLoss(nn.Module):
    """Multi-task loss combining ROI, entry timing, risk, setup forecasting, and quantile risk."""
    def __init__(
        self,
        roi_horizon=1,
        w_roi=0.0,
        w_entry=1.0,
        w_risk=0.2,
        w_confidence=0.0,
        w_setup=0.0,
        w_qr=0.5,
        monotonicity_weight=0.0,
        base_rate=0.02,
        roi_mu=None,
        roi_sigma=None,
        target_prior=None,
        horizons=None,
        hazard_horizon=30,
        quantile_levels=None,
        profit_threshold=0.5,
        *,
        focal_gamma_init=1.5,
        focal_gamma_min=0.5,
        focal_gamma_max=3.5,
        focal_adapt_rate=0.4,
        focal_recall_target=0.55,
        focal_posrate_target=0.25,
        tversky_alpha: float = 0.7,
        tversky_beta: float = 0.3,
        tversky_gamma: float = 1.50,
    ):
        super().__init__()
        self.roi_horizon = roi_horizon
        self.horizons = horizons or []
        self.hazard_horizon = hazard_horizon

        # Preserve base weights so phases can adjust dynamically
        self.base_w_roi = w_roi
        self.base_w_entry = w_entry
        self.base_w_risk = w_risk
        self.base_w_conf = w_confidence
        self.base_w_setup = w_setup
        self.base_w_qr = w_qr
        self.mono_weight = monotonicity_weight
        self.phase = "joint"
        self.setup_scale = 1.0
        # Adaptive focal parameters (AdaFocal-inspired)
        self._gamma = float(focal_gamma_init)
        self._gamma_min = float(focal_gamma_min)
        self._gamma_max = float(focal_gamma_max)
        self._gamma_delta = float(focal_adapt_rate)
        self._recall_target = float(focal_recall_target)
        self._posrate_target = float(focal_posrate_target)
        self._ema_recall = None
        self._ema_posrate = None
        # Balanced precision/recall control (Focal Tversky)
        self.tversky_alpha = float(tversky_alpha)  # FP weight (precision)
        self.tversky_beta = float(tversky_beta)    # FN weight (recall)
        self.tversky_gamma = float(tversky_gamma)  # focal exponent

        # Imbalance handling for entry classification (precision-leaning via base-rate clamp)
        eps = 1e-6
        base_rate = float(np.clip(base_rate, 0.10, 0.30))
        self.register_buffer(
            "pos_weight", torch.tensor([(1.0 - base_rate) / max(base_rate, eps)], dtype=torch.float32)
        )

        # Quantile levels buffer for pinball loss
        levels = quantile_levels or [0.05, 0.25, 0.5, 0.75]
        self.register_buffer("quantile_levels", torch.tensor(levels, dtype=torch.float32), persistent=False)

        # Batch-prior regularization target (prevent constant predictions)
        self.target_prior = target_prior if target_prior is not None else base_rate

        # Dataset-level ROI standardization parameters (to fix ROI head collapse)
        if roi_mu is not None and roi_sigma is not None:
            self.register_buffer("roi_mu", torch.tensor(float(roi_mu), dtype=torch.float32))
            self.register_buffer("roi_sigma", torch.tensor(float(roi_sigma), dtype=torch.float32))
        else:
            self.roi_mu = None
            self.roi_sigma = None

        self.register_buffer("profit_threshold", torch.tensor(float(profit_threshold), dtype=torch.float32))

    def set_phase(self, phase: str, setup_scale: float = 0.2):
        """Adjust loss weighting phase. `setup_scale` is relative weight for setup loss during joint training."""
        self.phase = phase
        if phase == "setup":
            self.setup_scale = 1.0
        else:
            self.setup_scale = setup_scale
        
    def roi_prediction_loss(self, predicted_roi, actual_roi):
        """Smooth L1 loss for ROI prediction with dataset-level standardized targets"""
        # CRITICAL FIX: Use dataset-level standardization to prevent ROI head collapse
        if self.roi_mu is not None and self.roi_sigma is not None:
            # Use fixed dataset-level statistics
            mu = self.roi_mu.to(predicted_roi.device, predicted_roi.dtype)
            sigma = self.roi_sigma.to(predicted_roi.device, predicted_roi.dtype)
        else:
            # Fallback to batch-level (old behavior - causes collapse)
            mu = actual_roi.mean()
            sigma = actual_roi.std().clamp_min(1.0)
        
        pred_z = (predicted_roi - mu) / sigma
        actual_z = (actual_roi - mu) / sigma
        
        # Use standardized Huber loss
        huber = F.smooth_l1_loss(pred_z, actual_z, beta=0.2)
        
        return huber
    
    def entry_timing_loss(self, entry_confidence, should_enter):
        """
        Balanced focal entry loss:
        - BCE with modest class weighting for calibration
        - Focal Tversky term to penalise FP and FN simultaneously (precision + recall)
        """
        target = should_enter.to(dtype=entry_confidence.dtype, device=entry_confidence.device)
        if target.dim() != entry_confidence.dim():
            target = target.view_as(entry_confidence)

        pos_weight = self.pos_weight.to(entry_confidence.device, entry_confidence.dtype)
        bce = F.binary_cross_entropy_with_logits(
            entry_confidence, target, reduction='mean', pos_weight=pos_weight
        )

        probs = torch.sigmoid(entry_confidence)
        tp = (probs * target).sum()
        fp = (probs * (1 - target)).sum()
        fn = ((1 - probs) * target).sum()
        denom = tp + self.tversky_alpha * fp + self.tversky_beta * fn + 1e-8
        tversky = tp / denom
        focal_tversky = (1.0 - tversky) ** self.tversky_gamma

        return 0.5 * bce + 0.5 * focal_tversky
    
    def risk_assessment_loss(self, risk_logits, actual_negative):
        """BCE with logits for predicting probability of negative ROI"""
        # Match dtype to the input tensor (single precision by default)
        target = actual_negative.to(dtype=risk_logits.dtype, device=risk_logits.device)

        # Handle shape mismatches - squeeze or expand as needed
        if risk_logits.dim() > target.dim():
            risk_logits = risk_logits.squeeze(-1)
        elif target.dim() > risk_logits.dim():
            target = target.squeeze(-1)
            
        return F.binary_cross_entropy_with_logits(risk_logits, target)
    
    def confidence_calibration_loss(self, pred_confidence, prediction_error):
        """Train confidence to correlate with prediction accuracy"""
        # Higher confidence should correlate with lower prediction error
        # Normalize prediction error to 0-1 range, then invert (1 = accurate = high confidence)
        max_error = 50.0  # Max expected ROI error
        normalized_accuracy = 1.0 - torch.clamp(prediction_error / max_error, 0.0, 1.0)
        # Ensure matching dtype and shape
        normalized_accuracy = normalized_accuracy.to(dtype=pred_confidence.dtype)
        
        # Ensure shapes match
        if normalized_accuracy.dim() != pred_confidence.dim():
            normalized_accuracy = normalized_accuracy.view_as(pred_confidence)
        
        return F.mse_loss(pred_confidence, normalized_accuracy)
        
    def update_focal_schedule(self, recall: float | None, pos_rate: float | None) -> None:
        """Adapt the focal focusing parameter using validation feedback (AdaFocal-inspired)."""
        if recall is None or pos_rate is None:
            return
        # Exponential moving averages smooth noisy validation stats.
        if self._ema_recall is None:
            self._ema_recall = recall
        else:
            self._ema_recall = 0.6 * self._ema_recall + 0.4 * recall
        if self._ema_posrate is None:
            self._ema_posrate = pos_rate
        else:
            self._ema_posrate = 0.6 * self._ema_posrate + 0.4 * pos_rate

        recall_gap = self._recall_target - self._ema_recall
        pos_gap = self._posrate_target - self._ema_posrate
        adjust = self._gamma - self._gamma_delta * (0.7 * recall_gap + 0.3 * pos_gap)
        self._gamma = float(np.clip(adjust, self._gamma_min, self._gamma_max))

    @property
    def focal_gamma(self) -> float:
        return float(self._gamma)

    def forward(self, predictions, targets, batch, epoch=0):
        # Store current epoch for annealing schedule
        self.current_epoch = epoch
        
        # Initialize total as a tensor on the correct device and dtype
        if predictions:
            first_pred = next(iter(predictions.values()))
            device = first_pred.device
            dtype = first_pred.dtype  # Match the dtype of the model's outputs
        else:
            device = torch.device('cpu')
            dtype = torch.float32  # Default to single precision
        
        total = torch.tensor(0.0, device=device, requires_grad=True, dtype=dtype)
        parts = {}
        if self.phase == "setup":
            w_roi = w_entry = w_risk = w_conf = w_qr = 0.0
            w_setup = self.base_w_setup
        else:
            w_roi = self.base_w_roi
            w_entry = self.base_w_entry
            w_risk = self.base_w_risk
            w_conf = self.base_w_conf
            w_qr = self.base_w_qr
            w_setup = self.base_w_setup * self.setup_scale
        
        # Check if we have any ROI predictions from the model
        has_roi_predictions = any(key in predictions for key in ['roi_expected_return', 'roi_entry_confidence', 'roi_risk_probability', 'roi_prediction_confidence'])
        
        if not has_roi_predictions:
            # Fall back to traditional hazard-based loss if no ROI predictions available
            print("No ROI predictions found in model output, falling back to hazard-based loss")
            fallback_loss = TradingLoss(horizons=self.horizons, hazard_horizon=self.hazard_horizon,
                                        w_hazard=0.02, w_rank=0.2, w_ret=0.05).to(device)
            return fallback_loss(predictions, targets, batch)
        
        roi_key = 'actual_roi_window' if 'actual_roi_window' in targets else 'actual_roi_1m' if 'actual_roi_1m' in targets else None

        # ROI prediction loss (main objective)
        if 'roi_expected_return' in predictions and roi_key is not None:
            predicted_roi = predictions['roi_expected_return']
            actual_roi = targets[roi_key].squeeze()
            
            roi_loss = self.roi_prediction_loss(predicted_roi, actual_roi)
            total = total + w_roi * roi_loss
            parts['roi_prediction'] = float(roi_loss.item())
            
        # Entry timing loss
        if 'roi_entry_confidence' in predictions and 'should_enter' in targets:
            entry_confidence = predictions['roi_entry_confidence']
            should_enter = targets['should_enter'].squeeze()
            
            entry_loss = self.entry_timing_loss(entry_confidence, should_enter)
            total = total + w_entry * entry_loss
            parts['entry_timing'] = float(entry_loss.item())

            # Intra-positive cheap-vs-expensive margin (steers entries toward cheaper bars)
            if 'entry_price' in targets:
                entry_price = targets['entry_price'].squeeze().to(entry_confidence.device, entry_confidence.dtype)
                cheap_loss = cheap_positive_margin_loss(entry_confidence, should_enter, entry_price, margin=0.05)
                total = total + 0.02 * cheap_loss  # small weight to avoid destabilizing main loss
                parts['cheap_rank'] = float(cheap_loss.item())

            # Price-aware wait-for-better hinge (training-only) and walk consistency
            if self.training and 'entry_price' in targets and 'best_future_return_pct' in targets and 'timestamp_idx' in targets:
                entry_price = targets['entry_price'].squeeze().to(entry_confidence.device, entry_confidence.dtype)
                bfr = targets['best_future_return_pct'].squeeze().to(entry_confidence.device, entry_confidence.dtype)
                ts_idx = targets['timestamp_idx'].squeeze().to(entry_confidence.device, entry_confidence.dtype)

                wait_loss = price_aware_wait_loss(
                    entry_confidence, entry_price, bfr, should_enter, ts_idx,
                    window=20, gain_margin=0.5, price_cap=0.3, lambda_price=1.0, base_margin=0.05
                )
                total = total + 0.02 * wait_loss
                parts['wait_rank'] = float(wait_loss.item())

                consist_loss = walk_consistency_loss(entry_confidence, should_enter, ts_idx, eps=0.02)
                total = total + 0.01 * consist_loss
                parts['consistency'] = float(consist_loss.item())
            
        # Risk assessment loss
        if 'roi_risk_probability' in predictions and roi_key is not None:
            risk_logits = predictions['roi_risk_probability']  # Now contains logits, not probabilities
            actual_roi = targets[roi_key].squeeze()
            actual_negative = (actual_roi < 0).to(dtype=risk_logits.dtype)
            
            risk_loss = self.risk_assessment_loss(risk_logits, actual_negative)
            total = total + w_risk * risk_loss
            parts['risk_assessment'] = float(risk_loss.item())
            
        # Confidence calibration (optional – disabled if weight is zero)
        if w_conf > 0 and ('roi_prediction_confidence' in predictions) and roi_key is not None:
            pred_confidence = predictions['roi_prediction_confidence']
            predicted_roi = predictions['roi_expected_return']
            actual_roi = targets[roi_key].squeeze()
            prediction_error = torch.abs(predicted_roi - actual_roi)
            conf_loss = self.confidence_calibration_loss(pred_confidence, prediction_error)
            total = total + w_conf * conf_loss
            parts['confidence_calibration'] = float(conf_loss.item())
        
        if 'roi_entry_confidence' in predictions and 'should_enter' in targets:
            entry_confidence = predictions['roi_entry_confidence']
            should_enter = targets['should_enter'].squeeze()
            pairwise_loss = pairwise_rank_loss(entry_confidence, should_enter, k=5, margin=0.2)
            total = total + 0.05 * pairwise_loss
            parts['pairwise_rank'] = float(pairwise_loss.item())
        
        # Add auxiliary hazard CE loss for supervised signal (minimal weight)
        if 'hazard_logits_30m' in predictions and 'hazard_index' in targets:
            hz_ce = F.cross_entropy(predictions['hazard_logits_30m'], targets['hazard_index'])
            total = total + 0.01 * hz_ce  # Further reduced to minimize interference
            parts['hazard_aux'] = float(hz_ce.item())

        # Setup prediction auxiliary loss
        setup_losses = []
        if w_setup > 0:
            if 'setup_bin_logits' in predictions and 'setup_bin' in targets:
                setup_bin_target = targets['setup_bin'].to(device, dtype=dtype)
                bin_loss = F.binary_cross_entropy_with_logits(predictions['setup_bin_logits'], setup_bin_target)
                setup_losses.append(bin_loss)
                parts['setup_bce'] = float(bin_loss.item())
            if 'setup_cont' in predictions and 'setup_cont' in targets:
                setup_cont_target = targets['setup_cont'].to(device, dtype=dtype)
                cont_loss = F.smooth_l1_loss(predictions['setup_cont'], setup_cont_target, beta=0.2)
                setup_losses.append(cont_loss)
                parts['setup_cont'] = float(cont_loss.item())
            if setup_losses:
                setup_total = torch.stack(setup_losses).mean()
                total = total + w_setup * setup_total

        # Quantile pinball loss for conditional ROI distribution
        if w_qr > 0 and 'roi_quantiles' in predictions and 'roi_quantiles' in targets:
            pred_q = predictions['roi_quantiles']
            target_q = targets['roi_quantiles'].to(device, dtype=dtype)
            levels = self.quantile_levels.to(device=device, dtype=dtype).unsqueeze(0)
            diff = target_q - pred_q
            pinball = torch.maximum(levels * diff, (levels - 1.0) * diff)
            quantile_loss = pinball.mean()
            total = total + w_qr * quantile_loss
            parts['quantile_pinball'] = float(quantile_loss.item())

            if self.mono_weight > 0 and pred_q.shape[-1] > 1:
                monotonic_pen = F.relu(pred_q[:, :-1] - pred_q[:, 1:]).mean()
                total = total + self.mono_weight * monotonic_pen
                parts['quantile_mono'] = float(monotonic_pen.item())
        
        # Mild collapse prevention: monitor variance/entropy without forcing saturation
        if 'roi_entry_confidence' in predictions:
            z = predictions['roi_entry_confidence']
            var = torch.var(z)
            probs = torch.sigmoid(z)
            probs = torch.clamp(probs, 1e-6, 1 - 1e-6)  # prevent log(0) → NaN
            entropy = -torch.mean(
                probs * torch.log(probs) + (1 - probs) * torch.log(1 - probs)
            )

            # Stronger anti-collapse regularizers (mirrors sell-side)
            var_floor = torch.tensor(0.15, dtype=z.dtype, device=z.device)
            entropy_floor = torch.tensor(0.30, dtype=z.dtype, device=z.device)
            var_pen = F.relu(var_floor - var)
            entropy_pen = F.relu(entropy_floor - entropy)
            epoch_factor = max(1.0, 6.0 - (self.current_epoch * 5.0 / 40.0)) if hasattr(self, 'current_epoch') else 3.0
            var_weight = 2.0 * epoch_factor
            entropy_weight = 1.0 * epoch_factor
            total = total + var_weight * var_pen + entropy_weight * entropy_pen

            parts['logit_var'] = float(var.item())
            parts['entropy'] = float(entropy.item())
            parts['var_penalty'] = float((var_weight * var_pen).item())
            parts['entropy_penalty'] = float((entropy_weight * entropy_pen).item())

            # Batch-prior regularizer to prevent constant predictions
            batch_probs = torch.sigmoid(z)
            batch_mean_prior = torch.mean(batch_probs)
            target_prior_tensor = torch.tensor(self.target_prior, dtype=z.dtype, device=z.device)
            prior_penalty = F.mse_loss(batch_mean_prior, target_prior_tensor)
            total = total + 0.02 * prior_penalty

            parts['batch_prior_penalty'] = float(prior_penalty.item())
            parts['batch_mean_prior'] = float(batch_mean_prior.item())
            parts['target_prior'] = float(self.target_prior)
        
        return total, parts


# ---------- Trainer ----------
class TrainingManager:
    def __init__(self, model, train_loader, val_loader, device='cuda', lr=3e-4,
                 hazard_horizon=30, use_roi_training=True, horizon_minutes=None,
                 context_minutes: int | None = None,
                 future_minutes: int = 0,
                 bidir_train_minutes: bool = False,
                 bidir_train_seconds: bool = False,
                 use_flat_bidir: bool = False):
        self.model = model.to(device)
        self.horizon_minutes = horizon_minutes or []
        self.context_minutes = context_minutes
        self.future_minutes = max(0, int(future_minutes))
        self.bidir_train_minutes = bidir_train_minutes
        self.bidir_train_seconds = bidir_train_seconds
        self.use_flat_bidir = use_flat_bidir
        if self.context_minutes is None and hasattr(train_loader.dataset, "context_minutes"):
            self.context_minutes = int(train_loader.dataset.context_minutes)
        if self.future_minutes == 0 and hasattr(train_loader.dataset, "future_minutes"):
            self.future_minutes = int(train_loader.dataset.future_minutes)
        
        # Collapse detection and recovery system
        self.collapse_detection_window = 10  # Check over last 10 batches
        self.variance_history = []  # Track logit variance over recent batches
        self.collapse_threshold = 0.01  # Consider collapsed if var < 0.01
        self.recovery_attempts = 0  # Track how many times we've reset
        self.max_recovery_attempts = 5  # Limit recovery attempts per epoch
        self.train_loader, self.val_loader = train_loader, val_loader
        self.device = device
        self.H = int(hazard_horizon)
        self.use_roi_training = use_roi_training
        self.setup_warmup_epochs = 0
        self.setup_phase_active = False

        # Give entry head zero weight decay and higher LR to prevent shrinking
        head_params = list(model.roi_head.entry_timing_head.parameters())  # Removed _s parameter
        base_params = [p for n,p in model.named_parameters() if p.requires_grad and p not in set(head_params)]
        self.optimizer = optim.AdamW([
            {"params": base_params, "lr": lr, "weight_decay": 1e-4},
            {"params": head_params, "lr": lr*1.5, "weight_decay": 0.0},
        ], eps=1e-8)
        self.warmup_epochs, self.total_epochs = 2, 12  # Train entry head first for 2 epochs
        self.base_lr, self.min_lr = lr * 0.7, lr * 0.05
        
        # FIXED: No entry warmup (prevents collapse on random features)
        self.entry_warmup_epochs = 0  # was 2
        self.warmup_applied = False
        
        # Collapse recovery methods  
        self._setup_collapse_recovery()
        
        # Use ROI-optimized loss or traditional loss
        if use_roi_training:
            print("Using ROI-optimized training loss with dataset-level ROI standardization")
            
            # Compute dataset-level ROI statistics to fix head collapse
            print("Computing dataset-level ROI statistics...")
            
            # Get train dataset directly from the data loader
            train_dataset = train_loader.dataset
            
            # CRITICAL FIX: Compute from same distribution used by targets (clipped)
            roi_train = None
            target_prior = None
            
            if hasattr(train_dataset, 'M'):
                if 'actual_roi_window' in train_dataset.M.columns:
                    roi_train = train_dataset.M['actual_roi_window'].astype(np.float32).values
                elif 'actual_roi_1m' in train_dataset.M.columns:
                    roi_train = train_dataset.M['actual_roi_1m'].astype(np.float32).values
                elif getattr(train_dataset, 'return_cols', None):
                    base_col = train_dataset.return_cols[0]
                    from augmentation_config import ACTIVE_CONFIG
                    roi_train = np.clip(
                        train_dataset.M[base_col].astype(np.float32).values,
                        ACTIVE_CONFIG.ROI_CLIP_MIN, ACTIVE_CONFIG.ROI_CLIP_MAX
                    )
                
                # Compute target prior for batch-prior regularizer
                if 'should_enter' in train_dataset.M.columns:
                    target_prior = float(train_dataset.M['should_enter'].mean())
                    print(f"Computed training prior for batch regularizer: {target_prior:.3f}")

            if roi_train is not None:
                roi_mu = float(np.mean(roi_train))
                roi_sigma = float(np.std(roi_train) + 1e-8)
                print(f"Dataset ROI stats (clipped) from {len(roi_train)} samples: μ={roi_mu:.4f}, σ={roi_sigma:.4f}")
                roi_values = True
            else:
                print("Warning: Could not access training dataset ROI statistics")
                roi_values = False
            
            # Fallback if target_prior couldn't be computed
            if target_prior is None:
                from augmentation_config import ACTIVE_CONFIG
                target_prior = ACTIVE_CONFIG.TARGET_POSITIVE_RATIO
                print(f"Using config target prior for batch regularizer: {target_prior:.3f}")

            # Ensure ROI loss class weighting matches the final target prior.
            # Previously we relied on the ROIOptimizedLoss default base_rate=0.02,
            # which kept the positive-class weight near 50× even after rebalancing
            # the training set to ~50% positives. That forced the model to predict
            # extremely high confidences for nearly every sample (poor separation),
            # which in turn crushed recall when using ROI-optimised thresholds.
            # Aligning base_rate with the actual prior restores a sensible
            # pos_weight (~1×) and lets the classifier spread probabilities.
            if target_prior is not None:
                base_rate_for_loss = float(np.clip(target_prior, 0.10, 0.30))
            else:
                base_rate_for_loss = float(np.clip(train_dataset.M['should_enter'].mean(), 0.10, 0.30))
            print(f"ROI loss base_rate set to {base_rate_for_loss:.3f} (pos_weight={(1-base_rate_for_loss)/base_rate_for_loss:.2f})")
                
            # Create loss function based on whether we have ROI statistics
            profit_threshold = getattr(train_dataset, 'profit_threshold', 0.5)
            if roi_values:
                self.loss_fn = ROIOptimizedLoss(
                    roi_horizon=1,
                    w_roi=0.0,
                    w_entry=1.0,
                    w_risk=0.2,
                    w_confidence=0.0,
                    roi_mu=roi_mu,
                    roi_sigma=roi_sigma,
                    target_prior=target_prior,
                    horizons=self.horizon_minutes,
                    hazard_horizon=self.H,
                    profit_threshold=profit_threshold,
                    base_rate=base_rate_for_loss,
                    focal_recall_target=float(min(max(target_prior + 0.05, 0.45), 0.75)),
                    focal_posrate_target=float(target_prior),
                ).to(device)
            else:
                print("Warning: Could not compute dataset ROI stats, falling back to batch-level")
                self.loss_fn = ROIOptimizedLoss(
                    roi_horizon=1,
                    w_roi=0.0,
                    w_entry=1.0,
                    w_risk=0.2,
                    w_confidence=0.0,
                    target_prior=target_prior,
                    horizons=self.horizon_minutes,
                    hazard_horizon=self.H,
                    profit_threshold=profit_threshold,
                    base_rate=base_rate_for_loss,
                    focal_recall_target=float(min(max(target_prior + 0.05, 0.45), 0.75)),
                    focal_posrate_target=float(target_prior),
                ).to(device)
        else:
            print("Using traditional hazard-based training loss") 
            self.loss_fn = TradingLoss(horizons=self.horizon_minutes, hazard_horizon=self.H,
                                       w_hazard=0.02, w_rank=0.2, w_ret=0.05).to(device)
            
        self.best_val_score, self.patience, self.patience_ctr = -1e9, 15, 0  # increased patience to 15 for longer training

    def _precision_target(self, base_rate: float) -> float:
        if base_rate <= 0.0:
            return 0.0
        if base_rate >= 0.80:
            target = base_rate + 0.02
        elif base_rate >= 0.50:
            target = base_rate + 0.05
        else:
            target = base_rate * 1.25
        return float(min(0.98, max(base_rate + 0.01, target)))

    def _setup_collapse_recovery(self):
        """Set up collapse detection and recovery system"""
        # Store initial weights for the entry head for emergency reset
        self.initial_entry_head_state = {}
        if hasattr(self.model, 'roi_head') and hasattr(self.model.roi_head, 'entry_timing_head'):
            for name, param in self.model.roi_head.entry_timing_head.named_parameters():
                self.initial_entry_head_state[name] = param.data.clone()

    def _freeze_roi_branch(self):
        for p in self.model.parameters():
            p.requires_grad = True
        if hasattr(self.model, 'roi_head'):
            for p in self.model.roi_head.parameters():
                p.requires_grad = False
        if hasattr(self.model, 'quantile_head') and getattr(self.model, 'quantile_head', None) is not None:
            for p in self.model.quantile_head.parameters():
                p.requires_grad = False
        self.setup_phase_active = True

    def _unfreeze_all(self):
        for p in self.model.parameters():
            p.requires_grad = True
        self.setup_phase_active = False
            
    def _detect_collapse(self, logit_variance):
        """Detect if model is collapsed based on variance history"""
        self.variance_history.append(float(logit_variance))
        
        # Keep only recent history
        if len(self.variance_history) > self.collapse_detection_window:
            self.variance_history.pop(0)
            
        # Check if consistently collapsed over recent batches
        if len(self.variance_history) >= self.collapse_detection_window:
            recent_max_var = max(self.variance_history)
            if recent_max_var < self.collapse_threshold:
                return True
        return False
        
    def _reset_entry_head(self):
        """Reset entry head weights and optimizer state when collapsed"""
        if not hasattr(self.model, 'roi_head') or not hasattr(self.model.roi_head, 'entry_timing_head'):
            return False
            
        print("🚨 COLLAPSE DETECTED: Resetting entry head weights and optimizer state...")
        
        # Method 1: Reset to Xavier/He initialization
        entry_head = self.model.roi_head.entry_timing_head
        for module in entry_head.modules():
            if isinstance(module, (nn.Linear, nn.Conv1d, nn.Conv2d)):
                # Use He initialization for ReLU-like activations
                nn.init.kaiming_normal_(module.weight, mode='fan_out', nonlinearity='relu')
                if module.bias is not None:
                    nn.init.constant_(module.bias, 0)
                    
        # Method 2: Add some random noise to break symmetry  
        with torch.no_grad():
            for param in entry_head.parameters():
                noise = torch.randn_like(param) * 0.1
                param.add_(noise)
                
        # CRITICAL: Reset optimizer state for entry head parameters
        # This prevents Adam momentum from immediately recreating the collapse
        entry_head_params = set(entry_head.parameters())
        for group in self.optimizer.param_groups:
            for p in group['params']:
                if p in entry_head_params and p in self.optimizer.state:
                    # Reset Adam state (exp_avg, exp_avg_sq, step)
                    self.optimizer.state[p] = {}
                    
        # Reset variance history to give model a fresh start
        self.variance_history = []
        self.recovery_attempts += 1
        
        print(f"✅ Entry head reset complete (attempt {self.recovery_attempts}/{self.max_recovery_attempts})")
        return True

    def update_lr(self, epoch):
        if epoch < self.warmup_epochs:
            lr = self.base_lr * (epoch + 1) / self.warmup_epochs
        else:
            prog = (epoch - self.warmup_epochs) / (self.total_epochs - self.warmup_epochs)
            lr = self.min_lr + (self.base_lr - self.min_lr) * 0.5 * (1 + np.cos(np.pi * prog))
        for g in self.optimizer.param_groups: g['lr'] = lr
        return lr

    @staticmethod
    def _build_future_mask(ctx_minutes: int, fut_minutes: int, seconds: int, device, dtype):
        """
        Create a flat attention mask that:
        - Keeps context tokens strictly causal (no peeking at future minutes).
        - Allows future tokens to see the full sequence (bidirectional) so they can learn with teacher forcing.
        The mask is additive (0 allowed, -inf blocked) to match the flat-attention codepath.
        """
        ctx_tokens = ctx_minutes * seconds
        fut_tokens = fut_minutes * seconds
        total = ctx_tokens + fut_tokens
        mask = torch.zeros((total, total), device=device, dtype=dtype)
        if ctx_tokens > 0:
            causal = torch.triu(torch.ones((ctx_tokens, ctx_tokens), device=device, dtype=dtype), diagonal=1)
            mask[:ctx_tokens, :ctx_tokens] = causal * float("-inf")
            if fut_tokens > 0:
                mask[:ctx_tokens, ctx_tokens:] = float("-inf")
        # Future rows remain zero (fully bidirectional)
        return mask

    def train_epoch(self, epoch):
        self.model.train()

        if hasattr(self.loss_fn, 'set_phase') and self.use_roi_training:
            if epoch < self.setup_warmup_epochs:
                self.loss_fn.set_phase('setup')
                if not self.setup_phase_active:
                    self._freeze_roi_branch()
            else:
                self.loss_fn.set_phase('joint', setup_scale=0.2)
                if self.setup_phase_active:
                    self._unfreeze_all()

        # Reset recovery attempts at start of each epoch
        self.recovery_attempts = 0
        
        # WARMUP STRATEGY: Train entry head first, then unfreeze everything
        if epoch < self.entry_warmup_epochs and not self.warmup_applied:
            print(f"🔥 WARMUP EPOCH {epoch+1}: Training only entry head")
            # Freeze everything except entry head
            for p in self.model.parameters(): 
                p.requires_grad = False
            for p in self.model.roi_head.entry_timing_head.parameters():
                p.requires_grad = True
            self.model.roi_head._s.requires_grad = True
            self.warmup_applied = True
        elif epoch >= self.entry_warmup_epochs and self.warmup_applied:
            print(f"🔓 UNFREEZE EPOCH {epoch+1}: Training full model")
            # Unfreeze everything
            for p in self.model.parameters():
                p.requires_grad = True
            self.warmup_applied = False
        
        total, batches = 0.0, 0
        
        # Get model's dtype (float32 now that training runs in single precision)
        model_dtype = next(self.model.parameters()).dtype
        
        for b, batch in enumerate(self.train_loader):
            seq = batch['sequence'].to(self.device, dtype=model_dtype)          # [B, T, F] - match model dtype
            att = batch['attention_weights'].to(self.device, dtype=model_dtype) # [B, T] - match model dtype
            fut = batch.get('future_sequence')
            # Disable future concat for stability (train/infer symmetry)
            fut = None
            ids = torch.tensor(batch['mint_id'], device=self.device, dtype=torch.long)
            
            # OPTIONAL: Add tiny train-time jitter to break duplicate ties
            if self.use_roi_training and epoch < 8:
                noise = torch.randn_like(seq) * 0.003
                seq = seq * (1.0 + noise)

            targets = {}
            
            if self.use_roi_training:
                # ROI-based training targets - get from batch targets
                batch_targets = batch['targets']
                
                roi_targets_found = False
                for key in ['actual_roi_window', 'actual_roi_1m', 'should_enter', 'entry_quality']:
                    if key in batch_targets:
                        # Ensure targets match model's dtype for consistency
                        targets[key] = batch_targets[key].to(self.device, dtype=model_dtype).squeeze()
                        roi_targets_found = True
                        
                # Always attach hazard_index to targets in the ROI branch
                targets['hazard_index'] = batch_targets['hazard_index'].to(self.device)
                        
                # If no ROI targets found, fall back to traditional training for this batch
                if not roi_targets_found:
                    print("Warning: No ROI targets found in batch, using traditional hazard training")
                    for k, v in batch_targets['ranking_scores'].items(): targets[k] = v.to(self.device).squeeze()
                    for k, v in batch_targets['graded_relevance'].items(): targets[k] = v.to(self.device).squeeze()
                    for k, v in batch_targets['returns'].items(): targets[k] = v.to(self.device).squeeze()
                    targets['hazard_index'] = batch_targets['hazard_index'].to(self.device)
            else:
                # Traditional hazard-based training targets
                batch_targets = batch['targets']
                for k, v in batch_targets['ranking_scores'].items(): targets[k] = v.to(self.device).squeeze()
                for k, v in batch_targets['graded_relevance'].items(): targets[k] = v.to(self.device).squeeze()
                for k, v in batch_targets['returns'].items(): targets[k] = v.to(self.device).squeeze()
                targets['hazard_index'] = batch_targets['hazard_index'].to(self.device)

            if 'setup_bin' in batch_targets:
                targets['setup_bin'] = batch_targets['setup_bin'].to(self.device, dtype=model_dtype)
            if 'setup_cont' in batch_targets:
                targets['setup_cont'] = batch_targets['setup_cont'].to(self.device, dtype=model_dtype)
            if 'roi_quantiles' in batch_targets:
                targets['roi_quantiles'] = batch_targets['roi_quantiles'].to(self.device, dtype=model_dtype)

            self.optimizer.zero_grad()
            ctx_minutes = self.context_minutes or seq.shape[1]
            attn_mask_flat = None
            if fut is not None and fut.numel() > 0:
                attn_mask_flat = self._build_future_mask(
                    ctx_minutes,
                    fut.shape[1],
                    seq.shape[2] if seq.dim() >= 3 else 1,
                    device=self.device,
                    dtype=model_dtype,
                )
            out = self.model(
                seq,
                x_future=fut,
                attention_weights=att,
                token_ids=ids,
                context_minutes=ctx_minutes,
                bidir_minutes=self.bidir_train_minutes,
                bidir_seconds=self.bidir_train_seconds,
                attn_mask_flat=attn_mask_flat,
            )
            loss, parts = self.loss_fn(out['predictions'], targets, batch, epoch=epoch)
            if torch.isnan(loss) or torch.isinf(loss): continue
            
            # COLLAPSE DETECTION AND RECOVERY
            if 'logit_var' in parts and self.recovery_attempts < self.max_recovery_attempts:
                logit_variance = parts['logit_var']
                if self._detect_collapse(logit_variance):
                    print(f"🚨 Collapse detected at batch {b} (var={logit_variance:.6f})")
                    if self._reset_entry_head():
                        print("🔄 Continuing training with reset entry head...")
                        # Skip this batch to let the reset take effect
                        continue
            loss.backward(); nn.utils.clip_grad_norm_(self.model.parameters(), 0.5)
            # Guard against NaN/Inf gradients
            for p in self.model.parameters():
                if p.grad is not None:
                    if torch.isnan(p.grad).any() or torch.isinf(p.grad).any():
                        p.grad = torch.nan_to_num(p.grad, nan=0.0, posinf=0.0, neginf=0.0)
            self.optimizer.step()
            # Guard against NaN/Inf parameters after step
            for p in self.model.parameters():
                if torch.isnan(p).any() or torch.isinf(p).any():
                    p.data = torch.nan_to_num(p.data, nan=0.0, posinf=0.0, neginf=0.0)

            total += float(loss.item()); batches += 1
            if b < 10 or b % 50 == 0:
                loss_details = ", ".join([f"{k}={v:.4f}" for k, v in parts.items()])
                print(f"Train batch {b}: loss={float(loss.item()):.4f} ({loss_details})")
        return (total / max(1, batches)), {}

    @staticmethod
    def brier(prob, y): return float(np.mean((prob - y) ** 2))

    def validate(self):
        self.model.eval()
        losses = []
        
        # Get model's dtype (float32 now that training runs in single precision)
        model_dtype = next(self.model.parameters()).dtype
        
        # Initialize all metrics regardless of training type
        roi_preds, roi_actuals = [], []
        entry_preds, entry_actuals = [], []
        roi_for_policy = []  # ROI predictions for policy evaluation
        p1_list, y1_list, p5_list, y5_list = [], [], [], []
            
        with torch.no_grad():
            for batch in self.val_loader:
                seq = batch['sequence'].to(self.device, dtype=model_dtype)
                att = batch['attention_weights'].to(self.device, dtype=model_dtype)
                fut = batch.get('future_sequence')
                fut = fut.to(self.device, dtype=model_dtype) if fut is not None else None
                if fut is not None and fut.numel() == 0:
                    fut = None
                ids = torch.tensor(batch['mint_id'], device=self.device, dtype=torch.long)
                targets = {}
                
                if self.use_roi_training:
                    # ROI-based validation targets - get from batch targets
                    batch_targets = batch['targets']
                    roi_targets_found = False
                    for key in ['actual_roi_window', 'actual_roi_1m', 'should_enter', 'entry_quality']:
                        if key in batch_targets:
                            targets[key] = batch_targets[key].to(self.device, dtype=model_dtype).squeeze()
                            roi_targets_found = True
                            
                    # Always attach hazard_index to targets in the ROI branch
                    targets['hazard_index'] = batch_targets['hazard_index'].to(self.device)
                            
                    # If no ROI targets found, fall back to traditional validation for this batch
                    if not roi_targets_found:
                        for k, v in batch_targets['ranking_scores'].items(): targets[k] = v.to(self.device).squeeze()
                        for k, v in batch_targets['graded_relevance'].items(): targets[k] = v.to(self.device).squeeze()
                        for k, v in batch_targets['returns'].items(): targets[k] = v.to(self.device).squeeze()
                        targets['hazard_index'] = batch_targets['hazard_index'].to(self.device)
                else:
                    # Traditional hazard-based validation targets
                    batch_targets = batch['targets']
                    for k, v in batch_targets['ranking_scores'].items(): targets[k] = v.to(self.device).squeeze()
                    for k, v in batch_targets['graded_relevance'].items(): targets[k] = v.to(self.device).squeeze()
                    for k, v in batch_targets['returns'].items(): targets[k] = v.to(self.device).squeeze()
                    targets['hazard_index'] = batch_targets['hazard_index'].to(self.device)

                if 'setup_bin' in batch_targets:
                    targets['setup_bin'] = batch_targets['setup_bin'].to(self.device, dtype=model_dtype)
                if 'setup_cont' in batch_targets:
                    targets['setup_cont'] = batch_targets['setup_cont'].to(self.device, dtype=model_dtype)
                if 'roi_quantiles' in batch_targets:
                    targets['roi_quantiles'] = batch_targets['roi_quantiles'].to(self.device, dtype=model_dtype)

                ctx_minutes = self.context_minutes or seq.shape[1]
                out = self.model(
                    seq,
                    x_future=fut,
                    attention_weights=att,
                    token_ids=ids,
                    context_minutes=ctx_minutes,
                    bidir_minutes=False,
                    bidir_seconds=False,
                    attn_mask_flat=None,
                )
                loss, _ = self.loss_fn(out['predictions'], targets, batch, epoch=0)  # No annealing during validation
                if torch.isnan(loss) or torch.isinf(loss): continue
                losses.append(float(loss.item()))

                if self.use_roi_training:
                    roi_target_key = 'actual_roi_window' if 'actual_roi_window' in targets else 'actual_roi_1m' if 'actual_roi_1m' in targets else None
                    if 'roi_expected_return' in out['predictions'] and roi_target_key is not None:
                        roi_preds.append(out['predictions']['roi_expected_return'].detach().cpu().numpy().ravel())
                        roi_actuals.append(targets[roi_target_key].detach().cpu().numpy().ravel())
                    if 'roi_entry_confidence' in out['predictions'] and 'should_enter' in targets:
                        entry_preds.append(out['predictions']['roi_entry_confidence'].detach().cpu().numpy().ravel())
                        entry_actuals.append(targets['should_enter'].detach().cpu().numpy().ravel())
                        # Collect ROI predictions for policy evaluation
                        if 'roi_expected_return' in out['predictions']:
                            roi_for_policy.append(out['predictions']['roi_expected_return'].detach().cpu().numpy().ravel())
                else:
                    # Traditional hazard-based metrics
                    hz_idx = targets['hazard_index'].cpu().numpy()
                    y1 = (hz_idx == 1).astype(np.float32)  # FULL PRECISION
                    y5 = ((hz_idx >= 1) & (hz_idx <= 5)).astype(np.float32)  # FULL PRECISION
                    p1 = out['predictions']['hazard_1m'].cpu().numpy()
                    p5 = out['predictions']['hazard_5m'].cpu().numpy()
                    p1_list.append(p1); y1_list.append(y1); p5_list.append(p5); y5_list.append(y5)

        if not losses: return float('inf'), {}
        
        metrics = {}
        if self.use_roi_training and roi_preds and roi_actuals:
            # ROI-based validation score
            roi_pred = np.concatenate([np.atleast_1d(x) for x in roi_preds])
            roi_actual = np.concatenate([np.atleast_1d(x) for x in roi_actuals])
            
            # ROI prediction accuracy (MSE)
            roi_mse = np.mean((roi_pred - roi_actual)**2)
            metrics['roi_mse'] = roi_mse
            
            # ROI correlation (higher is better)
            roi_corr = np.corrcoef(roi_pred, roi_actual)[0,1] if len(roi_pred) > 1 else 0.0
            metrics['roi_correlation'] = roi_corr
            metrics['roi_pred_mean'] = float(np.mean(roi_pred))
            metrics['roi_pred_std'] = float(np.std(roi_pred))
            metrics['roi_actual_mean'] = float(np.mean(roi_actual))
            metrics['roi_actual_std'] = float(np.std(roi_actual))
            
            # Entry timing accuracy (convert logits to probabilities first)
            if entry_preds and entry_actuals:
                entry_logits = np.concatenate([np.atleast_1d(x) for x in entry_preds])
                entry_probs = 1.0 / (1.0 + np.exp(-entry_logits))  # sigmoid
                entry_actual = np.concatenate([np.atleast_1d(x) for x in entry_actuals])
                entry_acc = np.mean((entry_probs > 0.5) == entry_actual)
                metrics['entry_accuracy'] = entry_acc
                metrics['entry_prob_mean'] = float(entry_probs.mean())
                metrics['entry_prob_std'] = float(entry_probs.std())
                
                # CRITICAL METRICS FOR COLLAPSE DETECTION
                metrics['entry_logit_std'] = float(entry_logits.std())
                metrics['base_rate'] = float(entry_actual.mean())
                
                # SANITY CHECK: Log average sigmoid values to detect saturation
                avg_sigmoid = float(np.mean(entry_probs))
                print(f"🔍 SANITY CHECK: Average sigmoid(entry_logits) = {avg_sigmoid:.3f}")
                print(f"🔍 DEBUG entry logits mean/std: {entry_logits.mean():.4f}, {entry_logits.std():.4f}")
                print(f"🔍 DEBUG entry probs  mean/std: {entry_probs.mean():.4f}, {entry_probs.std():.4f}")
                print(f"🔍 COLLAPSE CHECK: logit_std={entry_logits.std():.4f}")
                if avg_sigmoid > 0.8:
                    print(f"⚠️ WARNING: High average sigmoid {avg_sigmoid:.3f} indicates entry head saturation")
                
                # Classification metrics at operative thresholds
                labels_bool = entry_actual >= 0.5
                def _metrics_for_threshold(prob_threshold: float) -> Tuple[float, float, float, float, float]:
                    pred_mask = entry_probs >= prob_threshold
                    tp = float(np.sum(pred_mask & labels_bool))
                    fp = float(np.sum(pred_mask & ~labels_bool))
                    fn = float(np.sum(~pred_mask & labels_bool))
                    tn = float(np.sum(~pred_mask & ~labels_bool))
                    precision = tp / (tp + fp) if (tp + fp) else float("nan")
                    recall = tp / (tp + fn) if (tp + fn) else float("nan")
                    accuracy = (tp + tn) / (tp + fp + fn + tn) if (tp + fp + fn + tn) else float("nan")
                    coverage = (tp + fp) / max(1.0, (tp + fp + fn + tn))
                    return precision, recall, accuracy, coverage, tp
                
                base_precision, base_recall, base_accuracy, base_cover, base_tp = _metrics_for_threshold(0.5)
                metrics['precision@050'] = base_precision
                metrics['recall@050'] = base_recall
                metrics['coverage@050'] = base_cover
                metrics['tp@050'] = base_tp
                metrics['pred_pos_rate'] = base_cover
                print(
                    f"🔍 Threshold p>=0.50 → precision {base_precision:.3f}, recall {base_recall:.3f}, "
                    f"accuracy {base_accuracy:.3f}, coverage {base_cover*100:.2f}%, TP {int(base_tp)}"
                )
                if hasattr(self.loss_fn, "update_focal_schedule"):
                    self.loss_fn.update_focal_schedule(base_recall, base_cover)
                    metrics['focal_gamma'] = getattr(self.loss_fn, "focal_gamma", float("nan"))
                    print(f"🎯 Adaptive focal gamma set to {metrics['focal_gamma']:.3f}")
                
                quantile_levels = [0.995, 0.99, 0.975, 0.95]
                for q in quantile_levels:
                    thr = float(np.quantile(entry_probs, q))
                    precision, recall, accuracy, coverage, tp = _metrics_for_threshold(thr)
                    fp = float(np.sum((entry_probs >= thr) & ~labels_bool))
                    print(
                        f"🔎 Tail q{int(q*1000):03d} (prob ≥ {thr:.3f}) → precision {precision:.3f}, "
                        f"recall {recall:.3f}, accuracy {accuracy:.3f}, coverage {coverage*100:.2f}%, "
                        f"TP {int(tp)}, FP {int(fp)}"
                    )
                    metrics[f'precision_q{int(q*1000)}'] = precision
                    metrics[f'recall_q{int(q*1000)}'] = recall
                    metrics[f'coverage_q{int(q*1000)}'] = coverage
                
                # Summarise recall vs coverage for quick glance
                print(
                    "🧭 Coverage summary: base_rate {:.3f}, "
                    "q995 coverage {:.2f}%, q990 coverage {:.2f}%, q975 coverage {:.2f}%, q950 coverage {:.2f}%".format(
                        float(labels_bool.mean()),
                        metrics['coverage_q995']*100 if 'coverage_q995' in metrics else float('nan'),
                        metrics['coverage_q990']*100 if 'coverage_q990' in metrics else float('nan'),
                        metrics['coverage_q975']*100 if 'coverage_q975' in metrics else float('nan'),
                        metrics['coverage_q950']*100 if 'coverage_q950' in metrics else float('nan'),
                    )
                )
                
                # Add ranking metrics for entry timing - FOCUS ON RATE-CONTROLLED METRICS ONLY
                scores = entry_logits
                y = entry_actual

                def precision_at_q(scores, y, q):
                    k = max(1, int(np.ceil(q * len(scores))))
                    top = np.argpartition(scores, -k)[-k:]
                    return float((y[top] == 1).mean())
                
                # Focus on these metrics, ignore 0.5 threshold
                for q in [0.005, 0.01]:  # 5 and 10 permil 
                    prec = precision_at_q(scores, y, q)
                    metrics[f'prec@{int(q*1000)}permil'] = prec
                    print(f"🔍 precision@{int(q*1000)}permil: {prec:.3f}")
                
                # Base rate for comparison
                base_rate = float(y.mean())
                print(f"🔍 Base rate (random precision): {base_rate:.3f}")
                
                # Check if precision above base rate
                prec_10_permil = precision_at_q(scores, y, 0.01)
                prec_target = self._precision_target(base_rate)
                if prec_10_permil >= prec_target:
                    print(f"✅ Signal detected: precision@10permil {prec_10_permil:.3f} ≥ target {prec_target:.3f}")
                else:
                    print(f"❌ Weak signal: precision@10permil {prec_10_permil:.3f} < target {prec_target:.3f}")

                # Simple PR AUC
                ordr = np.argsort(scores)[::-1]
                y_sorted = y[ordr]
                cum_tp = np.cumsum(y_sorted)
                cum_fp = np.cumsum(1 - y_sorted)
                precision = cum_tp / np.maximum(1, cum_tp + cum_fp)
                recall = cum_tp / max(1, y.sum())
                prauc = float(np.trapz(precision, recall))
                metrics['pr_auc'] = prauc
                
                # Rate-controlled policy evaluation
                def threshold_for_rate(scores, target_rate):
                    return float(np.quantile(scores, 1.0 - target_rate))

                # Two-gate policy
                if roi_for_policy:
                    scores = entry_logits
                    t1 = threshold_for_rate(scores, target_rate=0.01)  # 1% fire rate
                    roi = np.concatenate(roi_for_policy)
                    t2 = np.percentile(roi, 60)  # top 40% ROI

                    picks = (scores >= t1) & (roi >= t2)
                    precision = np.mean(entry_actual[picks] == 1) if picks.any() else 0.0
                    metrics['policy_precision'] = precision
                else:
                    metrics['policy_precision'] = 0.0
            
            # Balanced precision/recall validation score (F1 at 0.5 plus tail precision)
            precision_050 = metrics.get('precision@050', 0.0)
            recall_050 = metrics.get('recall@050', 0.0)
            f1_050 = (2 * precision_050 * recall_050) / (precision_050 + recall_050 + 1e-8)
            tail_prec = metrics.get('precision_q990', 0.0)
            metrics['f1@050'] = f1_050
            metrics['val_score'] = 0.7 * f1_050 + 0.3 * tail_prec
        else:
            # Traditional hazard-based metrics
            p1 = np.concatenate(p1_list); y1 = np.concatenate(y1_list)
            p5 = np.concatenate(p5_list); y5 = np.concatenate(y5_list)
            b1, b5 = self.brier(p1, y1), self.brier(p5, y5)
            score = -(0.7*b1 + 0.3*b5)
            metrics = dict(brier1=b1, brier5=b5, val_score=score)
            
        return float(np.mean(losses)), metrics

    def train(self, num_epochs=100, save_every=3):
        print(f"Training for {num_epochs} epochs with collapse detection and recovery...")
        
        # Initialize collapse recovery variables
        collapse_counter = 0
        last_good_state = None
        recovery_attempts = 0
        max_recovery_attempts = 3
        
        for e in range(num_epochs):
            lr = self.update_lr(e)
            tl, _ = self.train_epoch(e)
            vl, m = self.validate()
            sc = m.get('val_score', -1e9)
            if self.use_roi_training:
                roi_corr = m.get('roi_correlation', 0)
                roi_mse = m.get('roi_mse', 0)
                entry_acc = m.get('entry_accuracy', 0)
                roi_pred_mean = m.get('roi_pred_mean', 0)
                roi_pred_std = m.get('roi_pred_std', 0)
                val_prec = m.get('precision@050', float("nan"))
                val_recall = m.get('recall@050', float("nan"))
                val_f1 = m.get('f1@050', float("nan"))
                tail_prec = m.get('precision_q990', float("nan"))
                pred_rate = m.get('pred_pos_rate', float("nan"))
                focal_gamma = m.get('focal_gamma', getattr(self.loss_fn, "focal_gamma", float("nan")))
                print(
                    f"[Epoch {e+1}] train_loss={tl:.4f} val_loss={vl:.4f} "
                    f"prec@0.5={val_prec:.3f} rec@0.5={val_recall:.3f} f1@0.5={val_f1:.3f} "
                    f"tail_prec_q990={tail_prec:.3f} pred_rate@0.5={pred_rate*100:.2f}% "
                    f"gamma={focal_gamma:.3f} roi_corr={roi_corr:.4f} roi_mse={roi_mse:.4f} "
                    f"roi_pred_mean={roi_pred_mean:.3f} roi_pred_std={roi_pred_std:.3f} "
                    f"score={sc:.4f} lr={lr:.2e}"
                )
            else:
                print(f"[Epoch {e+1}] train_loss={tl:.4f} val_loss={vl:.4f} brier1={m.get('brier1',0):.4f} brier5={m.get('brier5',0):.4f} score={sc:.4f} lr={lr:.2e}")
            # ALWAYS save latest model
            torch.save(self.model.state_dict(), 'last_model.pt')
            ckpt_path = Path(f"checkpoint_epoch_{e+1:03d}.pt")
            torch.save(self.model.state_dict(), ckpt_path)
            
            # Extract collapse detection metrics
            elog_std = m.get('entry_logit_std', 0.0)
            entropy = m.get('entropy', 0.0)  # From enhanced loss function
            prec10 = m.get('prec@10permil', 0.0)
            base = m.get('base_rate', 0.0)
            
            # CRITICAL: Enhanced collapse detection
            severe_collapse = (elog_std < 0.001)  # Almost zero variance
            moderate_collapse = (elog_std < 0.01 and entropy < 0.2)  # Low variance + low entropy
            
            if severe_collapse or moderate_collapse:
                collapse_counter += 1
                collapse_type = "SEVERE" if severe_collapse else "MODERATE"
                print(f"⚠️ {collapse_type} COLLAPSE: logit_std={elog_std:.6f}, entropy={entropy:.4f} (count: {collapse_counter})")
                
                # Attempt recovery after 2 consecutive collapses
                if collapse_counter >= 2 and recovery_attempts < max_recovery_attempts:
                    print(f"🚑 ATTEMPTING RECOVERY #{recovery_attempts + 1}...")
                    
                    # Strategy 1: Restore last good state if available
                    if last_good_state is not None:
                        print("📦 Restoring last good model state")
                        self.model.load_state_dict(last_good_state)
                    
                    # Strategy 2: Dramatic learning rate reduction
                    for g in self.optimizer.param_groups:
                        g['lr'] *= 0.2  # 5x reduction
                        print(f"🔄 Reduced LR to {g['lr']:.2e}")
                    
                    # Strategy 3: Add noise to break symmetry
                    with torch.no_grad():
                        for name, layer in self.model.roi_head.entry_timing_head.named_children():
                            if isinstance(layer, nn.Linear):
                                # Add stronger noise for severe collapse
                                noise_scale = 0.02 if severe_collapse else 0.01
                                weight_noise = torch.randn_like(layer.weight) * noise_scale
                                layer.weight.add_(weight_noise)
                                
                                if layer.bias is not None:
                                    bias_noise = torch.randn_like(layer.bias) * noise_scale
                                    layer.bias.add_(bias_noise)
                                
                                print(f"🎲 Added {noise_scale:.3f} noise to {name}")
                                break
                    
                    recovery_attempts += 1
                    collapse_counter = 0
                    print(f"Recovery attempt {recovery_attempts}/{max_recovery_attempts} complete")
                    continue
                    
                elif recovery_attempts >= max_recovery_attempts:
                    print(f"❌ STOPPING: Maximum recovery attempts ({max_recovery_attempts}) reached")
                    print("Model appears to be fundamentally unstable - check data/architecture")
                    break
            else:
                # Reset collapse counter on good epoch
                collapse_counter = 0
                
                # Save good state for potential recovery (only if really good)
                if elog_std > 0.05 and entropy > 0.3:
                    last_good_state = {k: v.cpu().clone() for k, v in self.model.state_dict().items()}
                    recovery_attempts = 0  # Reset recovery counter
            
            # Collapse detection thresholds for saving
            min_logit_std_for_save = 0.02
            target_prec = self._precision_target(base) if base > 0 else 0.0
            
            noncollapsed = (elog_std >= min_logit_std_for_save)
            good_prec = (prec10 >= target_prec) if base > 0 else False
            weak_signal = (base > 0 and not good_prec)

            if weak_signal:
                print(f"⚠️ Weak signal detected: prec@10permil={prec10:.3f} (target={target_prec:.3f}, base={base:.3f})")
                if self._reset_entry_head():
                    print("🔁 Entry head reset due to weak signal")
                    continue

            # Save best only if not collapsed
            if noncollapsed and sc > getattr(self, 'best_val_score', -1e9):
                self.best_val_score = sc
                torch.save(self.model.state_dict(), 'best_model.pt')
                print(f"✓ Saved best_model.pt (score={sc:.4f}, logit_std={elog_std:.4f}, non-collapsed)")
                
                # SAVE TRAINING METADATA FOR EVALUATOR
                import json
                meta = {
                    "train_prior": float(np.mean(self.train_loader.dataset.M['should_enter'])),
                    "roi_mu": float(getattr(self.loss_fn, 'roi_mu', torch.tensor(0.)).item() if hasattr(self.loss_fn, 'roi_mu') and self.loss_fn.roi_mu is not None else 0.0),
                    "roi_sigma": float(getattr(self.loss_fn, 'roi_sigma', torch.tensor(1.)).item() if hasattr(self.loss_fn, 'roi_sigma') and self.loss_fn.roi_sigma is not None else 1.0),
                    "epoch": e + 1,
                    "val_score": float(sc)
                }
                with open('best_model.meta.json', 'w') as f:
                    json.dump(meta, f, indent=2)
                print(f"  Saved metadata: train_prior={meta['train_prior']:.3f}")
                
                self.patience_ctr = 0
            elif not noncollapsed:
                print(f"❌ Not saving: collapsed model (logit_std={elog_std:.4f} < {min_logit_std_for_save:.3f})")
                self.patience_ctr += 1
                
            # Policy-oriented checkpoint: Save best precision model separately
            if good_prec and prec10 > getattr(self, 'best_prec10', -1.0):
                self.best_prec10 = prec10
                torch.save(self.model.state_dict(), 'best_by_prec.pt')
                print(f"✓ Saved best_by_prec.pt (prec@10permil={prec10:.3f}, {prec10/base:.1f}x base rate)")
            else:
                self.patience_ctr += 1
                if self.patience_ctr >= self.patience:
                    print("Early stopping.")
                    break


# ---------- Data ----------
def _load_bundle(feat_path: str, att_path: str, meta_path: str, tag: str, future_path: str | None = None):
    X = np.load(feat_path)
    A = np.load(att_path)
    metadata = pd.read_parquet(meta_path)
    print(f"Loaded {tag} hierarchical data bundle: X={feat_path}, A={att_path}, meta={meta_path}")

    if X.ndim == 3:
        X = X[:, :, np.newaxis, :]
    if A.ndim == 2:
        A = A[:, :, np.newaxis]

    if X.ndim != 4 or A.ndim != 3:
        raise ValueError(f"{tag} bundle has wrong shape: X{X.shape}, A{A.shape}")

    X = np.nan_to_num(X, nan=0.0, posinf=1e12, neginf=-1e12).astype(np.float32)
    A = np.nan_to_num(A, nan=0.1, posinf=10.0, neginf=0.1).astype(np.float32)

    F = None
    if future_path is not None and Path(future_path).exists():
        F = np.load(future_path)
        if F.ndim == 3:
            F = F[:, :, np.newaxis, :]
        F = np.nan_to_num(F, nan=0.0, posinf=1e12, neginf=-1e12).astype(np.float32)

    return X, A, F, metadata


def load_data():
    def try_load(specs):
        for spec in specs:
            if len(spec) == 4:
                feat_path, att_path, meta_path, tag = spec
                future_path = None
            elif len(spec) == 5:
                feat_path, att_path, meta_path, future_path, tag = spec
            else:
                raise ValueError(f"Unexpected spec tuple length {len(spec)} for dataset bundle")
            try:
                bundle = _load_bundle(feat_path, att_path, meta_path, tag, future_path=future_path)
                return bundle, (feat_path, att_path, meta_path, future_path, tag)
            except FileNotFoundError:
                continue
        return None, None

    base_specs = [
        (
            ROOT_DIR / "sequence_features_15m_buy_base.npy",
            ROOT_DIR / "attention_weights_15m_buy_base.npy",
            ROOT_DIR / "sequence_metadata_15m_buy_base.parquet",
            ROOT_DIR / "sequence_future_15m_buy_base.npy",
            "15m-base",
        ),
        (
            ROOT_DIR / "new_sequence_features_1s_base.npy",
            ROOT_DIR / "new_attention_weights_1s_base.npy",
            ROOT_DIR / "new_sequence_metadata_1s_base.parquet",
            "new-base",
        ),
        (
            ROOT_DIR / "new_sequence_features_1s.npy",
            ROOT_DIR / "new_attention_weights_1s.npy",
            ROOT_DIR / "new_sequence_metadata_1s.parquet",
            "new-base-fallback",
        ),
        (
            ROOT_DIR / "sequence_features_1s.npy",
            ROOT_DIR / "attention_weights_1s.npy",
            ROOT_DIR / "sequence_metadata_1s.parquet",
            "legacy-base",
        ),
    ]
    aug_specs = [
        (
            ROOT_DIR / "sequence_features_15m_buy.npy",
            ROOT_DIR / "attention_weights_15m_buy.npy",
            ROOT_DIR / "sequence_metadata_15m_buy.parquet",
            ROOT_DIR / "sequence_future_15m_buy.npy",
            "15m-aug",
        ),
        (
            ROOT_DIR / "new_sequence_features_1s.npy",
            ROOT_DIR / "new_attention_weights_1s.npy",
            ROOT_DIR / "new_sequence_metadata_1s.parquet",
            "new-aug",
        ),
    ]

    import json

    base_bundle, base_spec = try_load(base_specs)
    if base_bundle is None:
        raise FileNotFoundError("Unable to load base (deduplicated) dataset bundle.")

    aug_bundle, aug_spec = try_load(aug_specs)
    if aug_bundle is None:
        print("⚠️ Could not load augmented bundle; training will use base dataset only.")
        aug_bundle, aug_spec = base_bundle, base_spec

    X_base, A_base, F_base, meta_base = base_bundle
    X_aug, A_aug, F_aug, meta_aug = aug_bundle

    N, n_periods, n_steps, n_features = X_base.shape
    print(f"Base hierarchical structure: X{X_base.shape}, A{A_base.shape}, F{None if F_base is None else F_base.shape}")
    print(f"Augmented structure: X{X_aug.shape}, A{A_aug.shape}, F{None if F_aug is None else F_aug.shape}")
    print(f"Feature value range (base): [{np.min(X_base):.4f}, {np.max(X_base):.4f}], std={np.std(X_base):.4f}")

    return_cols = sorted([c for c in meta_base.columns if c.startswith('return_')])

    def _parse_minutes(col):
        try:
            return int(col.split('_')[1].rstrip('m'))
        except Exception:
            return None

    horizon_minutes = sorted([m for m in (_parse_minutes(c) for c in return_cols) if m is not None])

    setup_info = {}
    if base_spec is not None:
        meta_path = Path(base_spec[2])
        setup_json = meta_path.with_name("setup_vector_info_buy.json")
        if setup_json.exists():
            with open(setup_json, "r", encoding="utf-8") as fh:
                setup_info = json.load(fh)
        else:
            print(f"⚠️ Setup vector info not found at {setup_json}; proceeding without auxiliary metadata.")

    return (X_base, A_base, F_base, meta_base), (X_aug, A_aug, F_aug, meta_aug), horizon_minutes, setup_info


def main(argv=None):
    parser = argparse.ArgumentParser(description="Train the BUY-side hierarchical transformer.")
    parser.add_argument(
        "--precision",
        choices=_PRECISION_CHOICES,
        default=_env_precision_default("TRAIN_BUY_PRECISION"),
        help="Numeric precision for model weights/activations (default: fp32).",
    )
    parser.add_argument(
        "--context-minutes",
        type=int,
        default=None,
        help="Context bars (15m each) kept for inference; heads run on this prefix (default: auto = total - future).",
    )
    parser.add_argument(
        "--future-minutes",
        type=int,
        default=60,
        help="Extra future bars (15m each) appended during training only (default: 60 bars ≈ 15h).",
    )
    parser.add_argument(
        "--bidir-train-minutes",
        dest="bidir_train_minutes",
        action="store_true",
        default=False,
        help="Use bidirectional attention across minutes during training (default: disabled to match causal inference).",
    )
    parser.add_argument(
        "--no-bidir-train-minutes",
        dest="bidir_train_minutes",
        action="store_false",
        help="Disable bidirectional attention across minutes during training.",
    )
    parser.add_argument(
        "--bidir-train-seconds",
        dest="bidir_train_seconds",
        action="store_true",
        default=False,
        help="Use bidirectional attention within minutes during training (default: disabled to match causal inference).",
    )
    parser.add_argument(
        "--no-bidir-train-seconds",
        dest="bidir_train_seconds",
        action="store_false",
        help="Disable bidirectional attention within minutes during training.",
    )
    parser.add_argument(
        "--flat-bidir-mask",
        dest="flat_bidir_mask",
        action="store_true",
        default=False,
        help="(Deprecated) Use flattened fully-open attention during training. Disabled by default to keep training/inference attention paths aligned.",
    )
    parser.add_argument(
        "--no-flat-bidir-mask",
        dest="flat_bidir_mask",
        action="store_false",
        help="Disable flattened fully-open attention mask during training.",
    )
    parser.add_argument(
        "--entry-target",
        choices=("auto", "trough_safe", "legacy", "should_enter"),
        default="trough_safe",
        help="Which entry label to train on. Default now uses the path-aware trough_safe label.",
    )
    parser.add_argument(
        "--no-rebuild",
        action="store_true",
        help="Skip rebuilding feature bundles; use previously saved datasets.",
    )
    parser.add_argument(
        "--balanced",
        action="store_true",
        help="Force a 50/50 positive/negative split in the training set via resampling.",
    )
    args = parser.parse_args(argv)
    precision = args.precision
    entry_target = args.entry_target

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    if device.type != 'cuda' and precision == 'fp16':
        print("⚠️  No CUDA device detected; falling back to fp32 precision for CPU training.")
        precision = 'fp32'
    print(f"🧮 Training precision set to {precision} on {device}.")
    np.random.seed(42); torch.manual_seed(42)

    if args.no_rebuild:
        print("⏩ Skipping feature rebuild (using existing bundles).")
    else:
        dataset_path = _rebuild_buy_feature_bundles()
        print(f"✓ BUY features refreshed from {dataset_path}")

    (X_base, A_base, F_base, metadata_base), (X_aug, A_aug, F_aug, metadata_aug), horizon_minutes, setup_info = load_data()
    if not horizon_minutes:
        print("WARNING: No return horizons detected; defaulting to 60-candle window (15m increments)")
        horizon_minutes = [STEP_MINUTES * k for k in range(1, WINDOW_FUTURE_CANDLES + 1)]
    # Random validation split across the full dataset; keep holdout rows out of training
    n_samples = len(metadata_base)
    perm = np.random.permutation(n_samples)
    val_size = max(1, int(round(0.2 * n_samples)))
    if n_samples > 1:
        val_size = min(val_size, n_samples - 1)
    val_idx = np.sort(perm[:val_size])
    train_idx = np.sort(perm[val_size:])

    def _base_ids(frame, idx):
        if 'base_row_id' in frame.columns:
            return set(frame.iloc[idx]['base_row_id'].values)
        return set(frame.index[idx])

    train_base_ids = _base_ids(metadata_base, train_idx)
    val_base_ids = _base_ids(metadata_base, val_idx)
    print(f"Random split → train={len(train_idx)}, val={len(val_idx)} (seeded)")

    train_prior_base = None
    if 'should_enter_label' in metadata_base.columns:
        train_prior_base = float(metadata_base.iloc[train_idx]['should_enter_label'].mean())

    if 'base_row_id' in metadata_aug.columns:
        train_mask_series = metadata_aug['base_row_id'].isin(train_base_ids)
        train_mask_series &= ~metadata_aug['base_row_id'].isin(val_base_ids)
    else:
        train_mask_series = metadata_aug.index.isin(train_idx)
        train_mask_series &= ~metadata_aug.index.isin(val_idx)
    train_mask_aug = np.asarray(train_mask_series, dtype=bool)
    X_train_full = X_aug[train_mask_aug]
    A_train_full = A_aug[train_mask_aug]
    F_train_full = F_aug[train_mask_aug] if F_aug is not None else None
    M_train_full = metadata_aug.loc[train_mask_aug].reset_index(drop=True)

    # Determine context/future lengths
    total_minutes = X_train_full.shape[1]
    default_future = F_train_full.shape[1] if F_train_full is not None else args.future_minutes
    ctx_minutes = args.context_minutes if args.context_minutes is not None else total_minutes
    ctx_minutes = max(1, min(ctx_minutes, total_minutes))
    fut_minutes = max(0, int(default_future))

    train_ds = CryptoSequenceDataset(
        X_train_full, A_train_full, M_train_full,
        'train', True, hazard_horizon=WINDOW_FUTURE_CANDLES, horizon_minutes=horizon_minutes,
        setup_info=setup_info, entry_target=entry_target, context_minutes=ctx_minutes, F=F_train_full
    )
    if args.balanced:
        pos_idx = np.flatnonzero(train_ds.M['should_enter'] >= 0.5)
        neg_idx = np.flatnonzero(train_ds.M['should_enter'] < 0.5)
        if len(pos_idx) == 0 or len(neg_idx) == 0:
            print("⚠️  Cannot balance: insufficient class diversity in training set.")
        else:
            target = max(len(pos_idx), len(neg_idx))
            sel_pos = np.random.choice(pos_idx, size=target, replace=len(pos_idx) < target)
            sel_neg = np.random.choice(neg_idx, size=target, replace=len(neg_idx) < target)
            new_idx = np.concatenate([sel_pos, sel_neg])
            np.random.shuffle(new_idx)
            train_ds.X = train_ds.X[new_idx]
            train_ds.A = train_ds.A[new_idx]
            if train_ds.F is not None:
                train_ds.F = train_ds.F[new_idx]
            train_ds.M = train_ds.M.iloc[new_idx].reset_index(drop=True)
            train_ds.hazard_index = train_ds.M[train_ds.hazard_col].astype(np.int64).values
            if train_ds.setup_bin_targets is not None:
                train_ds.setup_bin_targets = train_ds.setup_bin_targets[new_idx]
            if train_ds.setup_cont_targets is not None:
                train_ds.setup_cont_targets = train_ds.setup_cont_targets[new_idx]
            print(f"✓ Balanced train set to 50/50 → {len(train_ds.M)} samples "
                  f"(pos={int((train_ds.M['should_enter']>=0.5).sum())}, "
                  f"neg={int((train_ds.M['should_enter']<0.5).sum())})")

    stats = getattr(train_ds, 'setup_cont_stats', None)
    if stats:
        setup_info = dict(setup_info)
        setup_info['cont_mean'] = stats['mean']
        setup_info['cont_std'] = stats['std']
        info_path = ROOT_DIR / 'setup_vector_info_buy.json'
        try:
            with info_path.open('w', encoding='utf-8') as fh:
                json.dump(setup_info, fh, indent=2)
            print(f"✓ Updated {info_path.name} with setup_cont normalisation stats")
        except Exception as exc:  # noqa: BLE001
            print(f"⚠️ Failed to update {info_path}: {exc}")

    # Validation/inference should not see future tokens; keep it causal
    F_val = None
    val_ds   = CryptoSequenceDataset(
        X_base[val_idx], A_base[val_idx], metadata_base.iloc[val_idx].reset_index(drop=True),
        'val', True, hazard_horizon=WINDOW_FUTURE_CANDLES, horizon_minutes=horizon_minutes,
        setup_info=setup_info, entry_target=entry_target, context_minutes=ctx_minutes, F=F_val
    )
    
    # SANITY CHECK: Print training positive rate after augmentation
    train_pos_rate = float(train_ds.M['should_enter'].mean()) * 100
    print(f"🔍 SANITY CHECK: Training positive rate: {train_pos_rate:.1f}%")
    if train_pos_rate > 30:
        print(f"⚠️ WARNING: Training positive rate {train_pos_rate:.1f}% is very high - consider removing pos_weight")
    # Reduced batch sizes for hierarchical attention to avoid GPU memory issues  
    # Use single-worker loaders to avoid worker crashes with variable-length future tensors
    train_loader = DataLoader(train_ds, batch_size=256, shuffle=True, num_workers=0, pin_memory=False, persistent_workers=False)
    val_loader   = DataLoader(val_ds, batch_size=128, shuffle=False, num_workers=0, pin_memory=False, persistent_workers=False)

    # X.shape is now [N, M, S, F] so features are at index 3
    n_minutes = train_ds.X.shape[1]
    n_seconds = train_ds.X.shape[2]
    n_features = train_ds.X.shape[-1]
    setup_bin_dim = len(setup_info.get('bin_columns', []))
    setup_cont_dim = len(setup_info.get('cont_columns', []))
    quant_levels = setup_info.get('quantile_levels', [0.05, 0.25, 0.5, 0.75])
    model = create_model(
        input_dim=n_features,
        hidden_dim=BUY_MODEL_HIDDEN_DIM,
        num_layers=BUY_MODEL_NUM_LAYERS,
        num_heads=BUY_MODEL_NUM_HEADS,
        num_groups=BUY_MODEL_NUM_GROUPS,
        hazard_horizon=WINDOW_FUTURE_CANDLES,
        max_minutes=n_minutes + fut_minutes,
        seconds_per_minute=n_seconds,  # Use actual seconds dimension from data
        target_horizons=horizon_minutes,
        setup_bin_dim=setup_bin_dim,
        setup_cont_dim=setup_cont_dim,
        quantile_levels=quant_levels,
        precision=precision,
    )
    print(
        f"Model params: {sum(p.numel() for p in model.parameters()):,} "
        f"(hidden_dim={BUY_MODEL_HIDDEN_DIM}, layers={BUY_MODEL_NUM_LAYERS})"
    )
    
    # REMOVED: Conflicting bias initialization that overwrites model's proper initialization
    # The model's transformer already initializes biases appropriately
    train_base = float(train_ds.M['should_enter'].mean())  # after oversampling  
    print(f"🎯 Training positive rate: {train_base:.1%} (letting model initialize bias naturally)")

    # Use ROI-optimized training with lower learning rate for stability
    trainer = TrainingManager(
        model,
        train_loader,
        val_loader,
        device=device,
        lr=3e-4,
        hazard_horizon=WINDOW_FUTURE_CANDLES,
        use_roi_training=True,
        horizon_minutes=horizon_minutes,
        context_minutes=ctx_minutes,
        future_minutes=fut_minutes,
        bidir_train_minutes=args.bidir_train_minutes,
        bidir_train_seconds=args.bidir_train_seconds,
        use_flat_bidir=args.flat_bidir_mask,
    )

    # Allow quick experimentation by overriding epochs via environment variables.
    num_epochs = int(os.environ.get("TRAIN_EPOCHS", "100"))
    save_every = int(os.environ.get("TRAIN_SAVE_EVERY", "3"))
    save_every = max(1, min(save_every, max(1, num_epochs)))
    print(f"Training epochs override → epochs={num_epochs}, save_every={save_every}")
    trainer.train(num_epochs=num_epochs, save_every=save_every)


# ---------- Realtime helper ----------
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
