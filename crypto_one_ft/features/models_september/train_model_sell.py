#!/usr/bin/env python3
"""
Sell/Exit Timing Training with:
- Event-time (hazard) classification [1..H] + censor (aux)
- ROI-oriented supervision for exit (negative forward return is harmful)
- Per-step positive mask for drawdown, setup-vector aux, quantile risk head
"""

# Set CUDA memory management for better fragmentation handling
import os
os.environ['PYTORCH_CUDA_ALLOC_CONF'] = 'expandable_segments:True'

import argparse
import torch, torch.nn as nn, torch.nn.functional as F, torch.optim as optim
from torch.utils.data import Dataset, DataLoader
import numpy as np, pandas as pd, math, json
from typing import Dict, Tuple, Optional
from pathlib import Path
import warnings; warnings.filterwarnings('ignore')
from concurrent.futures import ThreadPoolExecutor
import multiprocessing as mp

from transformer_sell import create_model  # event-time head + spotlight prior for SELL timing
from augmentation_config import ACTIVE_CONFIG  # Configurable data augmentation

# Window configuration aligned with 15-minute aggregated dataset
WINDOW_HISTORY_CANDLES = 60
WINDOW_FUTURE_CANDLES = 60
STEP_MINUTES = 15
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

# Take-profit shaping (Option A)
TP_ALPHA_PROFIT = 1.0
TP_BETA_REGRET = 0.001
TP_GAMMA_TIME = 0.0005
TP_TAU = 1.0


def _env_precision_default(env_key: str, fallback: str = "fp32") -> str:
    raw = os.environ.get(env_key, fallback)
    if not raw:
        return fallback
    candidate = raw.strip().lower()
    if candidate not in _PRECISION_CHOICES:
        print(f"⚠️  Unknown {env_key} value '{raw}', defaulting to {fallback}.")
        return fallback
    return candidate


def _resolve_dataset_path(env_var: str = "TRAIN_SELL_DATASET") -> Path:
    env_value = os.environ.get(env_var, "").strip()
    if env_value:
        override = Path(env_value).expanduser()
        if override.exists():
            return override
        raise FileNotFoundError(f"TRAIN_SELL_DATASET set to {override}, but file was not found.")

    if DEFAULT_DATASET.exists():
        return DEFAULT_DATASET

    raise FileNotFoundError(
        f"Expected SELL dataset at {DEFAULT_DATASET}, but it was not found. "
        "Set TRAIN_SELL_DATASET to override."
    )


def _invoke_builder_module(module, argv) -> None:
    import sys
    prev_argv = sys.argv
    try:
        sys.argv = list(argv)
        module.main()
    finally:
        sys.argv = prev_argv


def _rebuild_sell_feature_bundles() -> Path:
    dataset_path = _resolve_dataset_path()
    ROOT_DIR.mkdir(parents=True, exist_ok=True)
    print(f"♻️  Rebuilding SELL feature bundles from {dataset_path}")

    import feature_builder_15m_sell as fb_sell  # noqa: WPF001
    builder_entry = getattr(fb_sell, "__file__", "feature_builder_15m_sell.py")
    argv = [
        str(builder_entry),
        "--src", str(dataset_path),
        "--out", str(ROOT_DIR),
    ]
    _invoke_builder_module(fb_sell, argv)
    return dataset_path


# ---------- Aux targets ----------
def create_ranking_for_horizon(metadata, horizon):
    ret_col = f'return_{horizon}m'
    if ret_col not in metadata.columns: return None, None
    raw = metadata[ret_col].values
    n = len(raw)
    p1, p99 = np.percentile(raw, [1, 99])
    wins = np.clip(raw, p1, p99)

    order = np.argsort(wins, kind="mergesort")
    ranks = np.empty(n, dtype=np.int32); ranks[order] = np.arange(n)
    pct = ranks.astype(np.float32) / max(1, (n - 1))

    pos = np.maximum(wins, 0.0)
    mx = pos.max()
    graded = np.sqrt(pos / mx) if mx > 0 else np.zeros_like(pos)

    stats = dict(n_total=n, n_winsorized=int(((raw < p1) | (raw > p99)).sum()))
    return pct, stats


def _equal_profit_delay(roi_path: np.ndarray, start_idx: int, bar_minutes: int) -> float:
    cur = float(roi_path[start_idx])
    for j in range(start_idx + 1, len(roi_path)):
        if roi_path[j] >= cur - 1e-9:
            return float((j - start_idx) * bar_minutes)
    return float((len(roi_path) - start_idx) * bar_minutes)


def build_take_profit_distribution(
    roi_path: np.ndarray,
    should_exit: bool,
    *,
    bar_minutes: int = STEP_MINUTES,
    alpha: float = TP_ALPHA_PROFIT,
    beta: float = TP_BETA_REGRET,
    gamma: float = TP_GAMMA_TIME,
    tau: float = TP_TAU,
) -> Tuple[np.ndarray, int, float]:
    """
    Compute Option-A take-profit soft targets.

    Returns:
      dist: [num_steps+1] with index 0=censor, 1..H=step probabilities
      best_step: int step index (1-based, 0=censor)
      best_score: float score of best step
    """
    num_steps = int(len(roi_path))
    dist = np.zeros(num_steps + 1, dtype=np.float32)
    if num_steps == 0:
        dist[0] = 1.0
        return dist, 0, 0.0

    roi_clean = np.nan_to_num(roi_path.astype(np.float32), nan=0.0, posinf=0.0, neginf=0.0)
    if not should_exit:
        dist[0] = 1.0
        return dist, 0, 0.0

    scores = np.zeros(num_steps, dtype=np.float32)
    for k in range(num_steps):
        regret = _equal_profit_delay(roi_clean, k, bar_minutes)
        time_term = (k + 1) * bar_minutes
        scores[k] = alpha * roi_clean[k] - beta * regret - gamma * time_term

    scores = scores - scores.max()
    probs = np.exp(scores / max(tau, 1e-6))
    denom = probs.sum()
    if denom <= 0:
        probs = np.full_like(probs, fill_value=1.0 / len(probs))
    else:
        probs = probs / denom

    dist[1 : num_steps + 1] = probs
    dist[0] = 0.0
    best_step = int(np.argmax(probs) + 1)
    best_score = float(scores[np.argmax(probs)])
    return dist, best_step, best_score


# ---------- Dataset ----------
class CryptoSequenceDataset(Dataset):
    def __init__(self, X, A, M, split='train', create_ranking=True, hazard_horizon=30,
                 horizon_minutes=None, setup_info=None, context_bars: int | None = None,
                 F: np.ndarray | None = None):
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
        total_bars = self.X.shape[1] if self.X.ndim >= 3 else 0
        self.context_bars = int(context_bars) if context_bars is not None else total_bars
        self.context_bars = max(1, min(self.context_bars, total_bars))
        if self.F is not None and self.F.ndim >= 3:
            self.future_bars = int(self.F.shape[1])
        else:
            self.future_bars = max(0, total_bars - self.context_bars)

        all_return_cols = [c for c in self.M.columns if c.startswith('return_')]
        if not self.horizon_minutes:
            def _parse_minutes(col):
                try:
                    return int(col.split('_')[1].rstrip('m'))
                except Exception:
                    return None
            minutes = [_parse_minutes(c) for c in all_return_cols]
            self.horizon_minutes = sorted([m for m in minutes if m is not None])

        self.return_cols = [f'return_{m}m' for m in self.horizon_minutes if f'return_{m}m' in self.M.columns]
        if not self.return_cols and all_return_cols:
            self.return_cols = sorted(all_return_cols)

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

        self.setup_bin_cols = [c for c in self.setup_info.get('bin_columns', []) if c in self.M.columns]
        self.setup_cont_cols = [c for c in self.setup_info.get('cont_columns', []) if c in self.M.columns]
        self.setup_bin_targets = (
            self.M[self.setup_bin_cols].fillna(0.0).to_numpy(dtype=np.float32)
            if self.setup_bin_cols else None
        )

        self.setup_cont_stats = None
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
                self.setup_cont_stats = {'mean': cont_mean.tolist(), 'std': cont_std.tolist()}

            if self.setup_cont_stats is None:
                self.setup_cont_stats = {'mean': cont_mean.tolist(), 'std': cont_std.tolist()}

            cont_std = np.where(np.abs(cont_std) < 1e-6, 1.0, cont_std)
            cont_values = (cont_values - cont_mean) / cont_std
            cont_values = np.clip(cont_values, -10.0, 10.0)
            self.setup_cont_targets = cont_values
        else:
            self.setup_cont_targets = None

        default_levels = [0.05, 0.25, 0.5, 0.75]
        self.quantile_levels = self.setup_info.get('drawdown_quantile_levels', default_levels)

        def _col_for_level(level: float) -> str:
            return f"drawdown_quantile_{int(round(level * 100)):02d}"

        ordered_cols = []
        for level in self.quantile_levels:
            col_name = _col_for_level(level)
            if col_name in self.M.columns:
                ordered_cols.append(col_name)
        if not ordered_cols:
            ordered_cols = sorted([c for c in self.M.columns if c.startswith('drawdown_quantile_')])
        self.quantile_cols = ordered_cols
        self.quantile_targets = (
            self.M[self.quantile_cols].fillna(0.0).to_numpy(dtype=np.float32)
            if self.quantile_cols else None
        )

        # Build ROI and step supervision targets (handles internal rebalancing)
        self._create_roi_targets()

        # Append setup features (bin + cont) to the input stream so the model sees
        # exactly setup_bin_dim + setup_cont_dim as intended.
        combined_setup = None
        if self.setup_bin_targets is not None and self.setup_cont_targets is not None:
            combined_setup = np.concatenate([self.setup_bin_targets, self.setup_cont_targets], axis=1)
        elif self.setup_cont_targets is not None:
            combined_setup = self.setup_cont_targets
        elif self.setup_bin_targets is not None:
            combined_setup = self.setup_bin_targets

        if combined_setup is not None:
            self._append_setup_features(combined_setup)

        print(f"{split.upper()} dataset: {len(self.X)} sequences (context={self.context_bars}, future={self.future_bars})")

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

    def _create_roi_targets(self, roi_horizon=1, balance_dataset=True):
        """
        ROI and supervision targets for SELL:
          - actual_roi_* are negative when harmful (drawdown) for a long.
          - should_exit is taken from metadata labels if present.
          - exit_step_classes map minutes to classes [0..H].
        """
        config = ACTIVE_CONFIG
        print(f"Creating CONFIGURABLE SELL dataset using {config.__name__}:")
        if hasattr(config, "print_config"):
            config.print_config()

        # Choose ROI column from metadata (prefer swing profit-taking if available)
        if 'buy_to_sell_return_pct' in self.M.columns:
            roi_col = 'buy_to_sell_return_pct'
        elif 'swing_exit_return_pct' in self.M.columns:
            roi_col = 'swing_exit_return_pct'
        elif 'best_exit_return_pct' in self.M.columns:
            roi_col = 'best_exit_return_pct'
        elif 'stability_exit_return_pct' in self.M.columns:
            roi_col = 'stability_exit_return_pct'
        elif self.return_cols:
            roi_col = self.return_cols[0]
        else:
            roi_col = None

        if roi_col is None or roi_col not in self.M.columns:
            print("ERROR: No suitable ROI column found in metadata, cannot create ROI targets")
            self.roi_targets = {}
            return

        # Compute arrays from current M
        roi_values = self.M[roi_col].values.astype(np.float32)
        actual_roi = np.clip(roi_values, config.ROI_CLIP_MIN, config.ROI_CLIP_MAX)
        self.profit_is_positive = bool(np.nanmean(actual_roi) >= 0)

        if 'swing_should_exit_label' in self.M.columns:
            should_exit = self.M['swing_should_exit_label'].astype(np.float32).values
        elif 'should_exit_label' in self.M.columns:
            should_exit = self.M['should_exit_label'].astype(np.float32).values
        else:
            profitable_threshold = float(config.PROFITABLE_THRESHOLD)
            if self.profit_is_positive:
                should_exit = (actual_roi >= profitable_threshold).astype(np.float32)
            else:
                should_exit = (actual_roi <= -profitable_threshold).astype(np.float32)

        # Save base stats
        original_total_count = len(should_exit)
        original_positive_rate = float(should_exit.mean())
        print(f"Original dataset size: {original_total_count}, positive rate={original_positive_rate*100:.1f}%")

        # Store for downstream
        self.profit_threshold = float(config.PROFITABLE_THRESHOLD)

        # Optional oversampling already done in builder; allow a second pass for train
        if balance_dataset and self.split == 'train':
            self._rebalance_exit_targets(actual_roi, should_exit, config)
            # RECOMPUTE arrays from updated self.M to maintain alignment
            roi_values = self.M[roi_col].values.astype(np.float32)
            actual_roi = np.clip(roi_values, config.ROI_CLIP_MIN, config.ROI_CLIP_MAX)
            self.profit_is_positive = bool(np.nanmean(actual_roi) >= 0)
            if 'swing_should_exit_label' in self.M.columns:
                should_exit = self.M['swing_should_exit_label'].astype(np.float32).values
            elif 'should_exit_label' in self.M.columns:
                should_exit = self.M['should_exit_label'].astype(np.float32).values
            else:
                if self.profit_is_positive:
                    should_exit = (actual_roi >= self.profit_threshold).astype(np.float32)
                else:
                    should_exit = (actual_roi <= -self.profit_threshold).astype(np.float32)

        # Persist final arrays
        self.M['actual_roi_window'] = actual_roi
        self.M['actual_roi_1m'] = actual_roi
        self.M['should_exit'] = should_exit

        # Exit quality: within-mint percentile of (more negative is worse)
        quality_scores = np.zeros_like(actual_roi, dtype=np.float32)
        for mint in self.M['mint'].unique():
            mint_mask = (self.M['mint'] == mint).values
            vals = actual_roi[mint_mask]
            if vals.size > 1:
                if getattr(self, "profit_is_positive", False):
                    ranks = np.argsort(np.argsort(vals))  # ascending; higher ROI => higher quality
                else:
                    ranks = np.argsort(np.argsort(-vals))  # more negative => higher quality (drawdown severity)
                quality_scores[mint_mask] = ranks / max(1, (vals.size - 1))
            else:
                quality_scores[mint_mask] = 0.5
        self.M['exit_quality'] = quality_scores

        # --------- Step supervision (classification/regression over horizon) ---------
        total_samples = len(self.M)
        # minutes grid
        if self.horizon_minutes:
            minute_to_class = {m: idx + 1 for idx, m in enumerate(self.horizon_minutes)}
            if len(self.horizon_minutes) > 1:
                step_diffs = np.diff(np.asarray(self.horizon_minutes, dtype=np.int64))
                step_gcd = int(np.gcd.reduce(step_diffs))
                step_gcd = max(step_gcd, 1)
            else:
                step_gcd = int(self.horizon_minutes[0])
        else:
            minute_to_class = {}
            step_gcd = 1

        # exit step class from swing minute if present (profit-taking), else stability/best minute
        if 'swing_exit_minutes' in self.M.columns:
            minutes_series = self.M['swing_exit_minutes'].fillna(0).astype(np.int64).values
        elif 'stability_exit_minutes' in self.M.columns:
            minutes_series = self.M['stability_exit_minutes'].fillna(0).astype(np.int64).values
        elif 'best_exit_minutes' in self.M.columns:
            minutes_series = self.M['best_exit_minutes'].fillna(0).astype(np.int64).values
        else:
            minutes_series = np.zeros(total_samples, dtype=np.int64)

        exit_classes = np.zeros(total_samples, dtype=np.int64)
        for i, minute in enumerate(minutes_series):
            if int(should_exit[i]) == 0 or minute <= 0:
                exit_classes[i] = 0
                continue
            cls = minute_to_class.get(int(minute))
            if cls is None:
                approx_cls = int(round(minute / step_gcd))
                cls = max(1, min(approx_cls, len(self.horizon_minutes)))
            exit_classes[i] = cls

        # Per-step returns matrix
        if self.return_cols:
            step_returns = np.stack([self.M[col].astype(np.float32).values for col in self.return_cols], axis=1)
        else:
            step_returns = np.zeros((total_samples, len(self.horizon_minutes) or 1), dtype=np.float32)

        # Positive mask = hit target direction at each step
        if self.profit_is_positive:
            positive_mask = (step_returns >= self.profit_threshold).astype(np.float32)
        else:
            positive_mask = (step_returns <= -self.profit_threshold).astype(np.float32)

        # Take-profit soft targets (Option A)
        tp_distributions = np.zeros((total_samples, step_returns.shape[1] + 1), dtype=np.float32)
        tp_best_steps = np.zeros(total_samples, dtype=np.int64)
        tp_best_scores = np.zeros(total_samples, dtype=np.float32)
        bar_minutes = int(step_gcd) if step_gcd > 0 else STEP_MINUTES
        for i in range(total_samples):
            dist, best_step, best_score = build_take_profit_distribution(
                step_returns[i],
                bool(should_exit[i]) if i < len(should_exit) else True,
                bar_minutes=bar_minutes,
                alpha=TP_ALPHA_PROFIT,
                beta=TP_BETA_REGRET,
                gamma=TP_GAMMA_TIME,
                tau=TP_TAU,
            )
            tp_distributions[i, : dist.shape[0]] = dist
            tp_best_steps[i] = best_step
            tp_best_scores[i] = best_score

        # Store arrays for loader
        self.best_exit_minutes = minutes_series
        self.exit_step_classes = exit_classes
        self.exit_step_minutes = np.array(self.horizon_minutes, dtype=np.int64)
        self.exit_step_minutes_gcd = step_gcd
        self.step_return_matrix = step_returns
        self.step_positive_matrix = positive_mask
        self.tp_distributions = tp_distributions
        self.tp_best_steps = tp_best_steps
        self.tp_best_scores = tp_best_scores
        self.M["tp_best_step"] = tp_best_steps
        self.M["tp_best_minutes"] = tp_best_steps * bar_minutes

        # First-10-bar forward returns for weighted pairwise ranking
        first10 = min(10, step_returns.shape[1])
        if first10 > 0:
            self.first10_returns = step_returns[:, :first10]
        else:
            self.first10_returns = np.zeros((total_samples, 0), dtype=np.float32)

        # Store ROI arrays dict
        self.roi_targets = {
            'actual_roi_window': self.M['actual_roi_window'].values,
            'actual_roi_1m': self.M['actual_roi_1m'].values,
            'should_exit': self.M['should_exit'].values,
            'exit_quality': self.M['exit_quality'].values
        }

        # Update basic arrays after possible rebalancing in _rebalance_exit_targets
        self.hazard_index = self.M[self.hazard_col].astype(np.int64).values if self.hazard_col in self.M.columns else np.zeros(len(self.M), np.int64)
        self.mint_ids_arr = self.M['mint_id'].values
        self.liquidity_arr = self.M['liquidity'].values if 'liquidity' in self.M.columns else np.zeros(len(self.M), np.float32)
        self.timestamp_idx = np.arange(len(self.M), dtype=np.int64)

    def _rebalance_exit_targets(self, actual_roi, should_exit, config):
        """Balance positive/negative exit labels by resampling sequences."""
        pos_idx = np.flatnonzero(should_exit >= 0.5)
        neg_idx = np.flatnonzero(should_exit < 0.5)
        total = len(should_exit)

        if total == 0 or pos_idx.size == 0 or neg_idx.size == 0:
            print("⚠️ Skipping rebalancing (insufficient class diversity)")
            return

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
        if self.setup_bin_targets is not None:
            self.setup_bin_targets = self.setup_bin_targets[new_idx]
        if self.setup_cont_targets is not None:
            self.setup_cont_targets = self.setup_cont_targets[new_idx]
        if self.quantile_targets is not None:
            self.quantile_targets = self.quantile_targets[new_idx]
        if hasattr(self, 'rank_arrs') and self.rank_arrs:
            self.rank_arrs = {c: arr[new_idx] for c, arr in self.rank_arrs.items()}
        if hasattr(self, 'grad_arrs') and self.grad_arrs:
            self.grad_arrs = {c: arr[new_idx] for c, arr in self.grad_arrs.items()}
        if hasattr(self, 'ret_arrs') and self.ret_arrs:
            self.ret_arrs = {c: arr[new_idx] for c, arr in self.ret_arrs.items()}

        feature_noise = getattr(config, 'FEATURE_NOISE_STD', 0.0) or 0.0
        if feature_noise > 0:
            noise = np.random.normal(0.0, feature_noise, size=self.X.shape)
            self.X = self.X + noise

        pos_count = int((self.M['should_exit_label'] if 'should_exit_label' in self.M.columns else np.ones(len(self.M))*-1).sum()) if 'should_exit_label' in self.M.columns else int((should_exit[new_idx] >= 0.5).sum())
        print("============================================================")
        print("📊 FINAL DATASET SIZE AFTER REBALANCING (TRAIN):")
        print(f"  Final dataset: {len(self.M)} sequences")
        print(f"  Positives: {pos_count} ({100.0*pos_count/len(self.M):.1f}%)")
        print(f"  Target ratio: {config.TARGET_POSITIVE_RATIO*100:.1f}% / {getattr(config,'TARGET_NEGATIVE_RATIO',1-config.TARGET_POSITIVE_RATIO)*100:.1f}%")
        print("============================================================")

    def __len__(self): return len(self.X)

    def __getitem__(self, idx):
        x = torch.tensor(self.X[idx], dtype=torch.float32)           # [T, S, F] with S=1 here
        a = torch.tensor(self.A[idx], dtype=torch.float32)
        x_future = torch.tensor(self.F[idx], dtype=torch.float32) if self.F is not None else None
        x = torch.nan_to_num(x, nan=0.0, posinf=1e10, neginf=-1e10)
        a = torch.nan_to_num(a, nan=0.1, posinf=10.0, neginf=0.1)
        if x_future is not None:
            x_future = torch.nan_to_num(x_future, nan=0.0, posinf=1e10, neginf=-1e10)

        rank_t = {c: torch.tensor([self.rank_arrs[c][idx]], dtype=torch.float32)
                  for c in self.target_cols['ranking_scores']}
        grad_t = {c: torch.tensor([self.grad_arrs[c][idx]], dtype=torch.float32)
                  for c in self.target_cols['graded_relevance']}
        ret_t  = {c: torch.tensor([self.ret_arrs[c][idx]], dtype=torch.float32)
                  for c in self.target_cols['returns']}
        
        targets = {
            'ranking_scores': rank_t,
            'graded_relevance': grad_t,
            'returns': ret_t,
            'hazard_index': torch.tensor(int(self.hazard_index[idx]), dtype=torch.long),
        }

        # Exit timing supervision
        targets['exit_step_class'] = torch.tensor(int(self.exit_step_classes[idx]), dtype=torch.long)
        targets['roi_step_returns'] = torch.tensor(self.step_return_matrix[idx], dtype=torch.float32)
        targets['roi_step_positive'] = torch.tensor(self.step_positive_matrix[idx], dtype=torch.float32)
        targets['best_exit_minutes'] = torch.tensor(float(self.best_exit_minutes[idx]), dtype=torch.float32)
        targets['first10_returns'] = torch.tensor(self.first10_returns[idx], dtype=torch.float32)
        targets['timestamp_idx'] = torch.tensor([self.timestamp_idx[idx]], dtype=torch.float32)
        if hasattr(self, 'tp_distributions'):
            targets['tp_distribution'] = torch.tensor(self.tp_distributions[idx], dtype=torch.float32)
            targets['tp_best_step'] = torch.tensor(int(self.tp_best_steps[idx]), dtype=torch.long)

        # ROI targets
        for key, arr in getattr(self, 'roi_targets', {}).items():
            targets[key] = torch.tensor([arr[idx]], dtype=torch.float32)

        if self.setup_bin_targets is not None:
            targets['setup_bin'] = torch.tensor(self.setup_bin_targets[idx], dtype=torch.float32)
        if self.setup_cont_targets is not None:
            targets['setup_cont'] = torch.tensor(self.setup_cont_targets[idx], dtype=torch.float32)
        if self.quantile_targets is not None:
            targets['roi_quantiles'] = torch.tensor(self.quantile_targets[idx], dtype=torch.float32)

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
        N, T, S, _ = self.X.shape
        setup_feat = normalized_features[:, None, None, :]  # [N,1,1,Fs]
        setup_feat = np.repeat(setup_feat, T, axis=1)
        if S > 1:
            setup_feat = np.repeat(setup_feat, S, axis=2)
        self.X = np.concatenate([self.X, setup_feat.astype(self.X.dtype)], axis=-1)


# ---------- Base loss for fallback ----------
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

        w = torch.ones(self.H + 1, dtype=torch.float32)  # class 0..H
        w[0] = 1.0
        for t in range(1, self.H + 1):
            decay = min(3.0, 1.0 + 0.15 * t)  # mild up-weight for later classes
            w[t] = decay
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


# ---------- Optional helpers ----------
def pairwise_rank_loss(scores, labels, k=5, margin=0.2):
    pos_idx = torch.nonzero(labels > 0.5, as_tuple=False).flatten()
    if len(pos_idx) == 0:
        return torch.zeros((), device=scores.device, dtype=scores.dtype)
    neg_idx = torch.nonzero(labels <= 0.5, as_tuple=False).flatten()
    with torch.no_grad():
        hard_neg = neg_idx[torch.topk(scores[neg_idx], k=min(k, len(neg_idx))).indices]
    s_pos = scores[pos_idx][:, None]
    s_neg = scores[hard_neg][None, :]
    return F.relu(margin - (s_pos - s_neg)).mean()


# ---------- Legacy composite loss (compile-safe) ----------
class LegacySellROILoss(nn.Module):
    def __init__(
        self,
        roi_horizon=1,
        w_roi=2.0,
        w_entry=0.8,
        w_risk=0.2,
        w_confidence=0.0,
        w_setup=1.0,
        w_qr=1.0,
        monotonicity_weight=0.0,
        base_rate=0.02,
        roi_mu=None,
        roi_sigma=None,
        target_prior=None,
        horizons=None,
        hazard_horizon=30,
        exit_class_weights=None,
        step_positive_pos_weight=None,
        w_positive=0.3,
        exit_step_minutes=None,
        w_timing=0.1,
        quantile_levels=None,
        profit_threshold=0.5,
    ):
        super().__init__()
        # kept for API compatibility in older scripts
        self.register_buffer("pos_weight", torch.tensor([(1.0 - base_rate) / max(base_rate, 1e-6)], dtype=torch.float32))

    def forward(self, predictions, targets, batch, epoch=0):
        total = torch.tensor(0.0, device=next(iter(predictions.values())).device if predictions else 'cpu', requires_grad=True)
        parts = {}
        return total, parts


# ---------- ROI-optimized loss ----------
class ROIOptimizedLoss(nn.Module):
    def __init__(
        self,
        roi_horizon=1,
        w_roi=2.0,
        w_entry=0.3,
        w_take_profit=1.0,
        w_exit_conf=0.4,
        w_early=0.6,
        w_return_policy=0.8,
        w_risk=0.2,
        w_confidence=0.0,
        w_setup=1.0,
        w_qr=1.0,
        w_pairwise=0.3,
        monotonicity_weight=0.0,
        base_rate=0.02,
        roi_mu=None,
        roi_sigma=None,
        target_prior=None,
        horizons=None,
        hazard_horizon=30,
        exit_class_weights=None,
        step_positive_pos_weight=None,
        w_positive=0.3,
        exit_step_minutes=None,
        w_timing=1.0,
        quantile_levels=None,
        profit_threshold=0.5,
        profit_is_positive: bool = False,
    ):
        super().__init__()
        self.roi_horizon = roi_horizon
        self.horizons = horizons or []
        self.hazard_horizon = hazard_horizon
        self.profit_is_positive = bool(profit_is_positive)

        self.base_w_roi = w_roi
        self.base_w_exit = w_entry
        self.base_w_take_profit = w_take_profit
        self.base_w_exit_conf = w_exit_conf
        self.base_w_early_penalty = w_early
        self.base_w_return_policy = w_return_policy
        self.base_w_risk = w_risk
        self.base_w_conf = w_confidence
        self.base_w_setup = w_setup
        self.base_w_qr = w_qr
        self.base_w_pairwise = w_pairwise
        self.base_w_positive = w_positive
        self.base_w_timing = w_timing
        self.mono_weight = monotonicity_weight
        self.phase = "joint"
        self.setup_scale = 1.0

        eps = 1e-6
        self.register_buffer("pos_weight", torch.tensor([(1.0 - base_rate) / max(base_rate, eps)], dtype=torch.float32))

        levels = quantile_levels or [0.05, 0.25, 0.5, 0.75]
        self.register_buffer("quantile_levels", torch.tensor(levels, dtype=torch.float32), persistent=False)

        self.target_prior = target_prior if target_prior is not None else base_rate

        if exit_class_weights is not None:
            self.register_buffer("exit_class_weights", torch.tensor(exit_class_weights, dtype=torch.float32))
        else:
            self.exit_class_weights = None

        if step_positive_pos_weight is not None:
            self.register_buffer("step_positive_pos_weight", torch.tensor(step_positive_pos_weight, dtype=torch.float32))
        else:
            self.step_positive_pos_weight = None

        if exit_step_minutes is not None:
            minutes = [0.0] + [float(m) for m in exit_step_minutes]
            self.register_buffer("exit_step_minutes", torch.tensor(minutes, dtype=torch.float32))
        else:
            self.exit_step_minutes = None

        if roi_mu is not None and roi_sigma is not None:
            self.register_buffer("roi_mu", torch.tensor(float(roi_mu), dtype=torch.float32))
            self.register_buffer("roi_sigma", torch.tensor(float(roi_sigma), dtype=torch.float32))
        else:
            self.roi_mu = None
            self.roi_sigma = None

        # Needed by policy loss
        self.register_buffer("profit_threshold", torch.tensor(float(profit_threshold), dtype=torch.float32))

    def set_phase(self, phase: str, setup_scale: float = 0.2):
        self.phase = phase
        self.setup_scale = 1.0 if phase == "setup" else setup_scale

    def roi_prediction_loss(self, predicted_roi, actual_roi):
        if self.roi_mu is not None and self.roi_sigma is not None:
            mu = self.roi_mu.to(predicted_roi.device, predicted_roi.dtype)
            sigma = self.roi_sigma.to(predicted_roi.device, predicted_roi.dtype)
        else:
            mu = actual_roi.mean()
            sigma = actual_roi.std().clamp_min(1.0)
        pred_z = (predicted_roi - mu) / sigma
        actual_z = (actual_roi - mu) / sigma
        return F.smooth_l1_loss(pred_z, actual_z, beta=0.2)

    def entry_timing_loss(self, exit_confidence, should_exit):
        target = should_exit.to(dtype=exit_confidence.dtype, device=exit_confidence.device)
        if target.dim() != exit_confidence.dim():
            target = target.view_as(exit_confidence)
        alpha = 0.25
        gamma = 2.0
        bce = F.binary_cross_entropy_with_logits(exit_confidence, target, reduction='none')
        p_t = torch.where(target == 1, torch.sigmoid(exit_confidence), 1 - torch.sigmoid(exit_confidence))
        focal_weight = (1 - p_t) ** gamma
        alpha_weight = torch.where(target == 1, alpha, 1 - alpha)
        return (alpha_weight * focal_weight * bce).mean()

    def exit_pairwise_loss(
        self,
        exit_confidence: torch.Tensor,
        first10_returns: torch.Tensor,
        timestamp_idx: torch.Tensor,
        mint_ids: torch.Tensor,
        base_margin: float = 0.05,
        margin_scale: float = 0.02,
    ) -> torch.Tensor:
        """
        Weighted pairwise hinge: rank earlier exits higher when the next 10 bars are worse.
        Weight per sample = sum_k (depth_weight * signed_return_k), negatives increase weight, positives reduce.
        """
        if first10_returns.numel() == 0 or exit_confidence.numel() == 0:
            return torch.zeros((), device=exit_confidence.device, dtype=exit_confidence.dtype)

        # Ensure shapes
        if exit_confidence.dim() > 1:
            exit_conf = exit_confidence.squeeze(-1)
        else:
            exit_conf = exit_confidence

        n_steps = first10_returns.shape[-1]
        device = exit_conf.device
        weights = torch.zeros_like(exit_conf)
        for k in range(n_steps):
            depth = float(11 - (k + 1))  # 10->1 weighting
            r = first10_returns[:, k].to(device)
            weights = weights + torch.where(r < 0, torch.abs(r) * depth, -r * depth)

        pos_weights = torch.clamp(weights, min=0.0)
        if torch.all(pos_weights == 0):
            return torch.zeros((), device=device, dtype=exit_conf.dtype)

        # Sort by time within each mint to form valid earlier/later pairs
        order = torch.argsort(timestamp_idx.to(device).squeeze())
        exit_conf = exit_conf[order]
        pos_weights = pos_weights[order]
        mint_ids = mint_ids.to(device)[order]

        loss = torch.tensor(0.0, device=device, dtype=exit_conf.dtype)
        count = 0
        B = exit_conf.shape[0]
        for i in range(B):
            wi = pos_weights[i]
            if wi <= 0:
                continue
            for j in range(i + 1, B):
                if mint_ids[j] != mint_ids[i]:
                    continue
                wj = pos_weights[j]
                if wi <= wj:
                    continue
                margin = base_margin + margin_scale * wi
                diff = exit_conf[i] - exit_conf[j]
                loss = loss + F.relu(margin - diff)
                count += 1

        if count == 0:
            return torch.zeros((), device=device, dtype=exit_conf.dtype)
        return loss / count

    def risk_assessment_loss(self, risk_logits, actual_negative):
        target = actual_negative.to(dtype=risk_logits.dtype, device=risk_logits.device)
        if risk_logits.dim() > target.dim():
            risk_logits = risk_logits.squeeze(-1)
        elif target.dim() > risk_logits.dim():
            target = target.squeeze(-1)
        return F.binary_cross_entropy_with_logits(risk_logits, target)

    def forward(self, predictions, targets, batch, epoch=0):
        self.current_epoch = epoch

        if predictions:
            first_pred = next(iter(predictions.values()))
            device = first_pred.device
            dtype = first_pred.dtype
        else:
            device = torch.device('cpu')
            dtype = torch.float32

        total = torch.tensor(0.0, device=device, requires_grad=True, dtype=dtype)
        parts: Dict[str, float] = {}

        if self.phase == "setup":
            w_roi = w_exit = w_exit_conf = w_early = w_return_policy = w_risk = w_conf = w_qr = w_positive = w_timing = w_pair = w_tp = 0.0
            w_setup = self.base_w_setup
        else:
            w_roi = self.base_w_roi
            w_exit = self.base_w_exit
            w_tp = self.base_w_take_profit
            w_exit_conf = self.base_w_exit_conf
            w_early = self.base_w_early_penalty
            w_return_policy = self.base_w_return_policy
            w_risk = self.base_w_risk
            w_conf = self.base_w_conf
            w_qr = self.base_w_qr
            w_pair = self.base_w_pairwise
            w_positive = self.base_w_positive
            w_timing = self.base_w_timing
            w_setup = self.base_w_setup * self.setup_scale

        has_roi_predictions = any(key in predictions for key in ['roi_expected_return', 'roi_exit_confidence', 'roi_risk_probability', 'roi_prediction_confidence', 'tp_exit_logits'])
        if not has_roi_predictions:
            fallback_loss = TradingLoss(horizons=self.horizons, hazard_horizon=self.hazard_horizon,
                                        w_hazard=0.02, w_rank=0.2, w_ret=0.05).to(device)
            return fallback_loss(predictions, targets, batch)

        roi_key = 'actual_roi_window' if 'actual_roi_window' in targets else 'actual_roi_1m' if 'actual_roi_1m' in targets else None

        # ROI regression
        if w_roi > 0 and 'roi_expected_return' in predictions and roi_key is not None:
            predicted_roi = predictions['roi_expected_return']
            actual_roi = targets[roi_key].squeeze()
            roi_loss = self.roi_prediction_loss(predicted_roi, actual_roi)
            total = total + w_roi * roi_loss
            parts['roi_prediction'] = float(roi_loss.item())

        exit_probs = None
        if w_exit > 0 and 'exit_step_logits' in predictions and 'exit_step_class' in targets:
            exit_logits = predictions['exit_step_logits']
            exit_target = targets['exit_step_class']
            weight = getattr(self, 'exit_class_weights', None)
            if weight is not None and weight.device != exit_logits.device:
                weight = weight.to(exit_logits.device)
            exit_loss = F.cross_entropy(exit_logits, exit_target, weight=weight)
            total = total + w_exit * exit_loss
            parts['exit_step_ce'] = float(exit_loss.item())
            exit_probs = torch.softmax(exit_logits, dim=-1)

            # Penalize mass before labeled exit minute
            if (w_early > 0 and exit_probs is not None):
                num_classes = exit_probs.size(1)
                shifted = exit_probs[:, 1:]  # drop censor
                tgt_shifted = (exit_target - 1).clamp(min=0, max=num_classes - 2)
                positive_mask = exit_target > 1
                if positive_mask.any():
                    cumulative = torch.cumsum(shifted, dim=1)
                    early_mass = torch.zeros_like(exit_probs[:, 0])
                    early_mass[positive_mask] = cumulative[positive_mask, tgt_shifted[positive_mask] - 1]
                    total = total + w_early * early_mass.mean()
                    parts['early_exit_penalty'] = float(early_mass.mean().item())

            if (w_timing > 0 and self.exit_step_minutes is not None and 'best_exit_minutes' in targets):
                steps_tensor = self.exit_step_minutes.to(exit_logits.device, exit_logits.dtype)
                expected_minutes = (exit_probs * steps_tensor).sum(dim=1)
                target_minutes = targets['best_exit_minutes'].squeeze().to(exit_logits.device, exit_logits.dtype)
                mask = target_minutes > 0
                if mask.any():
                    timing_penalty = (expected_minutes[mask] - target_minutes[mask]).pow(2).mean()
                    total = total + w_timing * timing_penalty
                    parts['exit_timing_penalty'] = float(timing_penalty.item())

        tp_probs = None
        if (w_tp > 0 and 'tp_exit_logits' in predictions and 'tp_distribution' in targets):
            tp_logits = predictions['tp_exit_logits']
            tp_target = targets['tp_distribution'].to(tp_logits.device, tp_logits.dtype)
            log_probs = torch.log_softmax(tp_logits, dim=-1)
            tp_loss = -(tp_target * log_probs).sum(dim=1).mean()
            total = total + w_tp * tp_loss
            parts['tp_take_profit'] = float(tp_loss.item())
            tp_probs = torch.softmax(tp_logits, dim=-1)

        if (w_exit_conf > 0 and 'roi_exit_confidence' in predictions and 'should_exit' in targets):
            exit_conf = predictions['roi_exit_confidence']
            should_exit = targets['should_exit'].to(exit_conf.device, exit_conf.dtype)
            exit_conf_loss = self.entry_timing_loss(exit_conf, should_exit)
            total = total + w_exit_conf * exit_conf_loss
            parts['exit_conf_focal'] = float(exit_conf_loss.item())

            # Pairwise ranking to favor earlier exits when next 10 bars look worse
            if w_pair > 0 and 'first10_returns' in targets and 'timestamp_idx' in targets and 'mint_id' in batch:
                pw_loss = self.exit_pairwise_loss(
                    exit_confidence=exit_conf,
                    first10_returns=targets['first10_returns'],
                    timestamp_idx=targets['timestamp_idx'],
                    mint_ids=batch['mint_id'],
                )
                total = total + w_pair * pw_loss
                parts['exit_pairwise'] = float(pw_loss.item())

        if (w_return_policy > 0 and exit_probs is not None and 'roi_step_returns' in targets):
            step_returns = targets['roi_step_returns'].to(exit_probs.device, exit_probs.dtype)
            step_returns = torch.nan_to_num(step_returns, nan=0.0)
            profit_thr = self.profit_threshold.to(step_returns.device, step_returns.dtype)

            if self.profit_is_positive:
                has_positive = (step_returns >= profit_thr).any(dim=1)
                temp = 5.0
                centered = step_returns - step_returns.max(dim=1, keepdim=True)[0]
                target_probs = torch.softmax(centered / temp, dim=1)  # favor larger positives
            else:
                has_positive = (step_returns <= -profit_thr).any(dim=1)  # any drawdown breach
                temp = 5.0
                centered = step_returns - step_returns.max(dim=1, keepdim=True)[0]
                target_probs = torch.softmax(-centered / temp, dim=1)  # favor larger negatives

            full_target = torch.zeros_like(exit_probs)
            if (~has_positive).any():
                full_target[~has_positive, 0] = 1.0  # censor
            if has_positive.any():
                full_target[has_positive, 1:] = target_probs[has_positive]
                full_target[has_positive, 0] = 0.0

            full_target = torch.clamp(full_target, 1e-8, 1.0)
            full_target = full_target / full_target.sum(dim=1, keepdim=True)

            pred = torch.clamp(exit_probs, 1e-8, 1.0)
            policy_loss = torch.sum(full_target * (torch.log(full_target) - torch.log(pred)), dim=1).mean()
            total = total + w_return_policy * policy_loss
            parts['exit_return_policy'] = float(policy_loss.item())

        if w_positive > 0 and 'exit_step_positive_logits' in predictions and 'roi_step_positive' in targets:
            positive_logits = predictions['exit_step_positive_logits']
            positive_target = targets['roi_step_positive']
            pos_weight = getattr(self, 'step_positive_pos_weight', None)
            if pos_weight is not None and pos_weight.device != positive_logits.device:
                pos_weight = pos_weight.to(positive_logits.device)
            positive_loss = F.binary_cross_entropy_with_logits(positive_logits, positive_target, pos_weight=pos_weight)
            total = total + w_positive * positive_loss
            parts['exit_positive_bce'] = float(positive_loss.item())

        if w_risk > 0 and 'roi_risk_probability' in predictions and roi_key is not None:
            risk_logits = predictions['roi_risk_probability']
            actual_roi = targets[roi_key].squeeze()
            if self.profit_is_positive:
                actual_negative = (actual_roi < 0).to(dtype=risk_logits.dtype)
            else:
                actual_negative = (actual_roi < 0).to(dtype=risk_logits.dtype)
            risk_loss = self.risk_assessment_loss(risk_logits, actual_negative)
            total = total + w_risk * risk_loss
            parts['risk_assessment'] = float(risk_loss.item())

        # Optional setup/quantile aux
        if w_setup > 0:
            if 'setup_bin_logits' in predictions and 'setup_bin' in targets:
                setup_bin_target = targets['setup_bin'].to(device, dtype=dtype)
                bin_loss = F.binary_cross_entropy_with_logits(predictions['setup_bin_logits'], setup_bin_target)
                total = total + w_setup * bin_loss
                parts['setup_bce'] = float(bin_loss.item())
            if 'setup_cont' in predictions and 'setup_cont' in targets:
                setup_cont_target = targets['setup_cont'].to(device, dtype=dtype)
                cont_loss = F.smooth_l1_loss(predictions['setup_cont'], setup_cont_target, beta=0.2)
                total = total + w_setup * cont_loss
                parts['setup_cont'] = float(cont_loss.item())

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

        if 'hazard_logits_30m' in predictions and 'hazard_index' in targets:
            hz_ce = F.cross_entropy(predictions['hazard_logits_30m'], targets['hazard_index'])
            total = total + 0.01 * hz_ce
            parts['hazard_aux'] = float(hz_ce.item())

        # Collapse guards on exit confidence head if present
        if 'roi_exit_confidence' in predictions:
            z = predictions['roi_exit_confidence']
            var = torch.var(z)
            probs = torch.sigmoid(z)
            entropy = -torch.mean(probs * torch.log(probs + 1e-8) + (1-probs) * torch.log(1-probs + 1e-8))
            var_floor = torch.tensor(0.15, dtype=z.dtype, device=z.device)
            entropy_floor = torch.tensor(0.30, dtype=z.dtype, device=z.device)
            var_pen = F.relu(var_floor - var)
            entropy_pen = F.relu(entropy_floor - entropy)
            epoch_factor = max(1.0, 6.0 - (self.current_epoch * 5.0 / 40.0)) if hasattr(self, 'current_epoch') else 3.0
            var_weight = 2.0 * epoch_factor
            entropy_weight = 1.0 * epoch_factor
            total = total + var_weight * var_pen + entropy_weight * entropy_pen
            parts['logit_var'] = float(var.item()); parts['entropy'] = float(entropy.item())
            parts['var_penalty'] = float((var_weight * var_pen).item())
            parts['entropy_penalty'] = float((entropy_weight * entropy_pen).item())
            # Prior regularizer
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
                 target_prior_override=None,
                 context_bars: int | None = None,
                 future_bars: int = 0,
                 bidir_train_minutes: bool = False):
        self.model = model.to(device)
        self.horizon_minutes = horizon_minutes or []
        self.context_bars = context_bars
        self.future_bars = max(0, int(future_bars))
        self.bidir_train_minutes = bidir_train_minutes
        if self.context_bars is None and hasattr(train_loader.dataset, "context_bars"):
            self.context_bars = int(train_loader.dataset.context_bars)
        if self.future_bars == 0 and hasattr(train_loader.dataset, "future_bars"):
            self.future_bars = int(train_loader.dataset.future_bars)
        self.collapse_detection_window = 10
        self.variance_history = []
        self.collapse_threshold = 0.01
        self.recovery_attempts = 0
        self.max_recovery_attempts = 5
        self.train_loader, self.val_loader = train_loader, val_loader
        self.device = device
        self.H = int(hazard_horizon)
        self.use_roi_training = use_roi_training
        self.setup_warmup_epochs = 3
        self.setup_phase_active = False

        head_params = list(model.roi_head.exit_timing_head.parameters())
        if hasattr(model.roi_head, 'exit_positive_head'):
            head_params += list(model.roi_head.exit_positive_head.parameters())
        head_param_set = set([p for p in head_params])
        base_params = [p for p in model.parameters() if p.requires_grad and (p not in head_param_set)]
        self.optimizer = optim.AdamW([
            {"params": base_params, "lr": lr, "weight_decay": 1e-4},
            {"params": list(head_param_set), "lr": lr*1.5, "weight_decay": 0.0},
        ], eps=1e-8)
        self.warmup_epochs, self.total_epochs = 2, 12
        self.base_lr, self.min_lr = lr * 0.7, lr * 0.05
        self.exit_warmup_epochs = 0
        self.warmup_applied = False
        self._setup_collapse_recovery()

        if use_roi_training:
            print("Using ROI-optimized training loss with dataset-level ROI standardization")
            # dataset-level ROI stats and prior
            train_dataset = train_loader.dataset
            roi_train = None
            target_prior = None

            if hasattr(train_dataset, 'M'):
                if 'actual_roi_window' in train_dataset.M.columns:
                    roi_train = train_dataset.M['actual_roi_window'].astype(np.float32).values
                elif 'actual_roi_1m' in train_dataset.M.columns:
                    roi_train = train_dataset.M['actual_roi_1m'].astype(np.float32).values
                elif getattr(train_dataset, 'return_cols', None):
                    base_col = train_dataset.return_cols[0]
                    roi_train = np.clip(
                        train_dataset.M[base_col].astype(np.float32).values,
                        ACTIVE_CONFIG.ROI_CLIP_MIN, ACTIVE_CONFIG.ROI_CLIP_MAX
                    )

                if 'should_exit' in train_dataset.M.columns:
                    target_prior = float(train_dataset.M['should_exit'].mean())
                    print(f"Computed training prior for batch regularizer: {target_prior:.3f}")

            if target_prior_override is not None:
                target_prior = float(target_prior_override)
                print(f"Overriding EXIT training prior with base distribution: {target_prior:.3f}")

            if roi_train is not None:
                roi_mu = float(np.mean(roi_train))
                roi_sigma = float(np.std(roi_train) + 1e-8)
                print(f"Dataset ROI stats (clipped): μ={roi_mu:.4f}, σ={roi_sigma:.4f} from {len(roi_train)} samples")
                roi_values = True
            else:
                print("Warning: Could not access training dataset ROI statistics")
                roi_values = False

            if target_prior is None:
                target_prior = ACTIVE_CONFIG.TARGET_POSITIVE_RATIO
                print(f"Using config target prior for batch regularizer: {target_prior:.3f}")

            exit_class_weights = None
            step_positive_pos_weight = None
            if hasattr(train_dataset, 'exit_step_classes'):
                class_array = np.asarray(train_dataset.exit_step_classes, dtype=np.int64)
                if class_array.size:
                    num_classes = int(class_array.max()) + 1
                    counts = np.bincount(class_array, minlength=num_classes).astype(np.float32)
                    counts = np.clip(counts, 1.0, None)
                    inv = 1.0 / counts
                    inv /= inv.mean()
                    exit_class_weights = inv
                    print(f"Exit class weights range: {inv.min():.3f}..{inv.max():.3f}")
            if hasattr(train_dataset, 'step_positive_matrix'):
                pm = np.asarray(train_dataset.step_positive_matrix, dtype=np.float32)
                if pm.size:
                    pos_counts = pm.sum(axis=0)
                    neg_counts = pm.shape[0] - pos_counts
                    pos_counts = np.clip(pos_counts, 1.0, None)
                    step_positive_pos_weight = (neg_counts / pos_counts).astype(np.float32)
                    print(f"Step positive pos_weight range: {step_positive_pos_weight.min():.3f}-{step_positive_pos_weight.max():.3f}")

            exit_step_minutes = list(getattr(train_dataset, 'exit_step_minutes', []))
            quantile_levels = getattr(train_dataset, 'quantile_levels', [0.05, 0.25, 0.5, 0.75])
            profit_threshold = getattr(train_dataset, 'profit_threshold', 0.5)

            if roi_values:
                self.loss_fn = ROIOptimizedLoss(
                    roi_horizon=1, w_roi=2.0, w_entry=0.3,
                    w_exit_conf=0.4, w_early=0.6, w_return_policy=0.8,
                    w_risk=0.2, w_confidence=0.0,
                    roi_mu=roi_mu, roi_sigma=roi_sigma, target_prior=target_prior,
                    horizons=self.horizon_minutes, hazard_horizon=self.H,
                    exit_class_weights=exit_class_weights,
                    step_positive_pos_weight=step_positive_pos_weight,
                    w_positive=0.3,
                    exit_step_minutes=exit_step_minutes,
                    w_timing=1.0,
                    quantile_levels=quantile_levels,
                    profit_threshold=profit_threshold,
                    profit_is_positive=getattr(train_dataset, 'profit_is_positive', False),
                ).to(device)
            else:
                self.loss_fn = ROIOptimizedLoss(
                    roi_horizon=1, w_roi=2.0, w_entry=0.3,
                    w_exit_conf=0.4, w_early=0.6, w_return_policy=0.8,
                    w_risk=0.2, w_confidence=0.0,
                    target_prior=target_prior, horizons=self.horizon_minutes,
                    hazard_horizon=self.H,
                    exit_class_weights=exit_class_weights,
                    step_positive_pos_weight=step_positive_pos_weight,
                    w_positive=0.3,
                    exit_step_minutes=exit_step_minutes,
                    w_timing=1.0,
                    quantile_levels=quantile_levels,
                    profit_threshold=profit_threshold,
                    profit_is_positive=getattr(train_dataset, 'profit_is_positive', False),
                ).to(device)
        else:
            print("Using traditional hazard-based training loss")
            self.loss_fn = TradingLoss(horizons=self.horizon_minutes, hazard_horizon=self.H,
                                       w_hazard=0.02, w_rank=0.2, w_ret=0.05).to(device)

        self.best_val_score, self.patience, self.patience_ctr = -1e9, 15, 0

    def _precision_target(self, base_rate: float) -> float:
        if base_rate <= 0.0: return 0.0
        if base_rate >= 0.85: target = base_rate + 0.02
        elif base_rate >= 0.65: target = base_rate + 0.05
        else: target = base_rate * 1.25
        target = max(base_rate + 0.01, target)
        return float(min(0.98, target))

    def _setup_collapse_recovery(self):
        self.initial_exit_head_state = {}
        self.initial_exit_positive_state = {}
        if hasattr(self.model, 'roi_head') and hasattr(self.model.roi_head, 'exit_timing_head'):
            for name, p in self.model.roi_head.exit_timing_head.named_parameters():
                self.initial_exit_head_state[name] = p.data.clone()
        if hasattr(self.model, 'roi_head') and hasattr(self.model.roi_head, 'exit_positive_head'):
            for name, p in self.model.roi_head.exit_positive_head.named_parameters():
                self.initial_exit_positive_state[name] = p.data.clone()
        self.weak_signal_resets = 0
        self.max_weak_signal_resets = 20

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
        self.variance_history.append(float(logit_variance))
        if len(self.variance_history) > self.collapse_detection_window:
            self.variance_history.pop(0)
        if len(self.variance_history) >= self.collapse_detection_window:
            if max(self.variance_history) < self.collapse_threshold:
                return True
        return False

    def _reset_exit_head(self):
        if not hasattr(self.model, 'roi_head') or not hasattr(self.model.roi_head, 'exit_timing_head'):
            return False
        print("🚨 COLLAPSE DETECTED: Resetting exit head weights and optimizer state...")
        exit_head = self.model.roi_head.exit_timing_head
        with torch.no_grad():
            for module in exit_head.modules():
                if isinstance(module, (nn.Linear, nn.Conv1d, nn.Conv2d)):
                    nn.init.kaiming_normal_(module.weight, mode='fan_out', nonlinearity='relu')
                    if module.bias is not None:
                        nn.init.constant_(module.bias, 0)
            for param in exit_head.parameters():
                param.add_(torch.randn_like(param) * 0.02)
            if hasattr(self.model.roi_head, 'exit_positive_head'):
                positive_head = self.model.roi_head.exit_positive_head
                for module in positive_head.modules():
                    if isinstance(module, nn.Linear):
                        nn.init.kaiming_normal_(module.weight, mode='fan_out', nonlinearity='relu')
                        if module.bias is not None:
                            nn.init.constant_(module.bias, 0)
                for param in positive_head.parameters():
                    param.add_(torch.randn_like(param) * 0.02)

        exit_head_params = set(exit_head.parameters())
        positive_params = set(self.model.roi_head.exit_positive_head.parameters()) if hasattr(self.model.roi_head, 'exit_positive_head') else set()
        for group in self.optimizer.param_groups:
            for p in group['params']:
                if (p in exit_head_params or p in positive_params) and p in self.optimizer.state:
                    self.optimizer.state[p] = {}
        self.variance_history = []
        self.recovery_attempts += 1
        print(f"✅ Exit head reset complete (attempt {self.recovery_attempts}/{self.max_recovery_attempts})")
        return True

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

        if hasattr(self.loss_fn, 'set_phase') and self.use_roi_training:
            if epoch < self.setup_warmup_epochs:
                self.loss_fn.set_phase('setup')
                if not self.setup_phase_active:
                    self._freeze_roi_branch()
            else:
                self.loss_fn.set_phase('joint', setup_scale=0.2)
                if self.setup_phase_active:
                    self._unfreeze_all()

        self.recovery_attempts = 0

        if epoch < self.exit_warmup_epochs and not self.warmup_applied:
            print(f"🔥 WARMUP EPOCH {epoch+1}: Training only exit head")
            for p in self.model.parameters(): 
                p.requires_grad = False
            for p in self.model.roi_head.exit_timing_head.parameters():
                p.requires_grad = True
            if hasattr(self.model.roi_head, 'exit_positive_head'):
                for p in self.model.roi_head.exit_positive_head.parameters():
                    p.requires_grad = True
            self.warmup_applied = True
        elif epoch >= self.exit_warmup_epochs and self.warmup_applied:
            print(f"🔓 UNFREEZE EPOCH {epoch+1}: Training full model")
            for p in self.model.parameters():
                p.requires_grad = True
            self.warmup_applied = False

        total, batches = 0.0, 0
        model_dtype = next(self.model.parameters()).dtype

        for b, batch in enumerate(self.train_loader):
            seq = batch['sequence'].to(self.device, dtype=model_dtype)
            att = batch['attention_weights'].to(self.device, dtype=model_dtype)
            fut = batch.get('future_sequence')
            fut = fut.to(self.device, dtype=model_dtype) if fut is not None else None
            ids = torch.tensor(batch['mint_id'], device=self.device, dtype=torch.long)

            # light feature jitter
            if self.use_roi_training and epoch < 8:
                noise = torch.randn_like(seq) * 0.003
                seq = seq * (1.0 + noise)

            batch_targets = batch['targets']
            targets = {}

            if self.use_roi_training:
                for key in ['actual_roi_window', 'actual_roi_1m', 'should_exit', 'exit_quality']:
                    if key in batch_targets:
                        targets[key] = batch_targets[key].to(self.device, dtype=model_dtype).squeeze()
                targets['hazard_index'] = batch_targets['hazard_index'].to(self.device)
            else:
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
            if 'exit_step_class' in batch_targets:
                targets['exit_step_class'] = batch_targets['exit_step_class'].to(self.device)
            if 'roi_step_returns' in batch_targets:
                targets['roi_step_returns'] = batch_targets['roi_step_returns'].to(self.device, dtype=model_dtype)
            if 'roi_step_positive' in batch_targets:
                targets['roi_step_positive'] = batch_targets['roi_step_positive'].to(self.device, dtype=model_dtype)
            if 'best_exit_minutes' in batch_targets:
                targets['best_exit_minutes'] = batch_targets['best_exit_minutes'].to(self.device, dtype=model_dtype)
            if 'tp_distribution' in batch_targets:
                targets['tp_distribution'] = batch_targets['tp_distribution'].to(self.device, dtype=model_dtype)
            if 'tp_best_step' in batch_targets:
                targets['tp_best_step'] = batch_targets['tp_best_step'].to(self.device)

            self.optimizer.zero_grad()
            ctx_bars_eff = self.context_bars or seq.shape[1]
            out = self.model(
                seq,
                x_future=fut,
                attention_weights=att,
                token_ids=ids,
                context_bars=ctx_bars_eff,
                bidir_minutes=self.bidir_train_minutes,
            )
            loss, parts = self.loss_fn(out['predictions'], targets, batch, epoch=epoch)
            if torch.isnan(loss) or torch.isinf(loss):
                continue

            if 'logit_var' in parts and self.recovery_attempts < self.max_recovery_attempts:
                logit_variance = parts['logit_var']
                if self._detect_collapse(logit_variance):
                    print(f"🚨 Collapse detected at batch {b} (var={logit_variance:.6f})")
                    if self._reset_exit_head():
                        print("🔄 Continuing training with reset exit head...")
                        continue

            loss.backward()
            nn.utils.clip_grad_norm_(self.model.parameters(), 0.5)
            self.optimizer.step()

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
        model_dtype = next(self.model.parameters()).dtype

        roi_preds, roi_actuals = [], []
        exit_preds, exit_actuals = [], []
        roi_for_policy = []
        p1_list, y1_list, p5_list, y5_list = [], [], [], []

        with torch.no_grad():
            for batch in self.val_loader:
                seq = batch['sequence'].to(self.device, dtype=model_dtype)
                att = batch['attention_weights'].to(self.device, dtype=model_dtype)
                fut = batch.get('future_sequence')
                fut = fut.to(self.device, dtype=model_dtype) if fut is not None else None
                ids = torch.tensor(batch['mint_id'], device=self.device, dtype=torch.long)
                batch_targets = batch['targets']
                targets = {}

                if self.use_roi_training:
                    for key in ['actual_roi_window', 'actual_roi_1m', 'should_exit', 'exit_quality']:
                        if key in batch_targets:
                            targets[key] = batch_targets[key].to(self.device, dtype=model_dtype).squeeze()
                    targets['hazard_index'] = batch_targets['hazard_index'].to(self.device)
                else:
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
                if 'exit_step_class' in batch_targets:
                    targets['exit_step_class'] = batch_targets['exit_step_class'].to(self.device)
                if 'roi_step_returns' in batch_targets:
                    targets['roi_step_returns'] = batch_targets['roi_step_returns'].to(self.device, dtype=model_dtype)
                if 'roi_step_positive' in batch_targets:
                    targets['roi_step_positive'] = batch_targets['roi_step_positive'].to(self.device, dtype=model_dtype)
                if 'best_exit_minutes' in batch_targets:
                    targets['best_exit_minutes'] = batch_targets['best_exit_minutes'].to(self.device, dtype=model_dtype)
                if 'tp_distribution' in batch_targets:
                    targets['tp_distribution'] = batch_targets['tp_distribution'].to(self.device, dtype=model_dtype)
                if 'tp_best_step' in batch_targets:
                    targets['tp_best_step'] = batch_targets['tp_best_step'].to(self.device)

                ctx_bars_eff = self.context_bars or seq.shape[1]
                out = self.model(
                    seq,
                    x_future=fut,
                    attention_weights=att,
                    token_ids=ids,
                    context_bars=ctx_bars_eff,
                    bidir_minutes=False,
                )
                loss, _ = self.loss_fn(out['predictions'], targets, batch, epoch=0)
                if torch.isnan(loss) or torch.isinf(loss): continue
                losses.append(float(loss.item()))

                if self.use_roi_training:
                    roi_target_key = 'actual_roi_window' if 'actual_roi_window' in targets else 'actual_roi_1m' if 'actual_roi_1m' in targets else None
                    if 'roi_expected_return' in out['predictions'] and roi_target_key is not None:
                        roi_preds.append(out['predictions']['roi_expected_return'].cpu().numpy())
                        roi_actuals.append(targets[roi_target_key].cpu().numpy())
                    if 'roi_exit_confidence' in out['predictions'] and 'should_exit' in targets:
                        exit_preds.append(out['predictions']['roi_exit_confidence'].cpu().numpy())
                        exit_actuals.append(targets['should_exit'].cpu().numpy())
                        if 'roi_expected_return' in out['predictions']:
                            roi_for_policy.append(out['predictions']['roi_expected_return'].cpu().numpy())
                else:
                    hz_idx = targets['hazard_index'].cpu().numpy()
                    y1 = (hz_idx == 1).astype(np.float32)
                    y5 = ((hz_idx >= 1) & (hz_idx <= 5)).astype(np.float32)
                    p1 = out['predictions']['hazard_1m'].cpu().numpy()
                    p5 = out['predictions']['hazard_5m'].cpu().numpy()
                    p1_list.append(p1); y1_list.append(y1); p5_list.append(p5); y5_list.append(y5)

        if not losses: return float('inf'), {}
        metrics = {}
        if self.use_roi_training and roi_preds and roi_actuals:
            roi_pred = np.concatenate(roi_preds)
            roi_actual = np.concatenate(roi_actuals)
            roi_mse = np.mean((roi_pred - roi_actual)**2); metrics['roi_mse'] = roi_mse
            roi_corr = np.corrcoef(roi_pred, roi_actual)[0,1] if len(roi_pred) > 1 else 0.0
            metrics['roi_correlation'] = roi_corr
            metrics['roi_pred_mean'] = float(np.mean(roi_pred)); metrics['roi_pred_std'] = float(np.std(roi_pred))
            metrics['roi_actual_mean'] = float(np.mean(roi_actual)); metrics['roi_actual_std'] = float(np.std(roi_actual))

            if exit_preds and exit_actuals:
                exit_logits = np.concatenate(exit_preds)
                exit_probs = 1.0 / (1.0 + np.exp(-exit_logits))
                exit_actual = np.concatenate(exit_actuals)
                exit_acc = np.mean((exit_probs > 0.5) == exit_actual)
                metrics['exit_accuracy'] = float(exit_acc)
                metrics['exit_logit_std'] = float(exit_logits.std())
                metrics['base_rate'] = float(exit_actual.mean())

                def precision_at_q(scores, y, q):
                    k = max(1, int(np.ceil(q * len(scores))))
                    top = np.argpartition(scores, -k)[-k:]
                    return float((y[top] == 1).mean())

                for q in [0.005, 0.01]:
                    metrics[f'prec@{int(q*1000)}permil'] = precision_at_q(exit_logits, exit_actual, q)

                pr_ord = np.argsort(exit_logits)[::-1]
                y_sorted = exit_actual[pr_ord]
                cum_tp = np.cumsum(y_sorted)
                cum_fp = np.cumsum(1 - y_sorted)
                precision = cum_tp / np.maximum(1, cum_tp + cum_fp)
                recall = cum_tp / max(1, y_sorted.sum())
                pr_auc = float(np.trapz(precision, recall))
                metrics['pr_auc'] = pr_auc

                # Two-gate policy eval (rate + ROI)
                if roi_for_policy:
                    scores = exit_logits
                    t1 = float(np.quantile(scores, 0.99))  # 1% fire rate
                    roi = np.concatenate(roi_for_policy)
                    t2 = float(np.percentile(roi, 60))     # top 40% predicted ROI (less negative)
                    picks = (scores >= t1) & (roi >= t2)
                    precision = np.mean(exit_actual[picks] == 1) if picks.any() else 0.0
                    metrics['policy_precision'] = float(precision)
                else:
                    metrics['policy_precision'] = 0.0

            prec_10_permil = metrics.get('prec@10permil', 0.0)
            policy_prec = metrics.get('policy_precision', 0.0)
            pr_auc = metrics.get('pr_auc', 0.0)
            score = (
                0.5 * policy_prec
                + 0.3 * pr_auc
                + 0.2 * roi_corr
                - 0.05 * np.sqrt(max(roi_mse, 1e-12))
            )
            metrics['val_score'] = float(score)
        else:
            p1 = np.concatenate(p1_list); y1 = np.concatenate(y1_list)
            p5 = np.concatenate(p5_list); y5 = np.concatenate(y5_list)
            b1, b5 = self.brier(p1, y1), self.brier(p5, y5)
            score = -(0.7*b1 + 0.3*b5)
            metrics = dict(brier1=b1, brier5=b5, val_score=score)

        return float(np.mean(losses)), metrics

    def train(self, num_epochs=100, save_every=3):
        print(f"Training for {num_epochs} epochs with collapse detection and recovery...")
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
                print(
                    f"[Epoch {e+1}] train_loss={tl:.4f} val_loss={vl:.4f} "
                    f"roi_corr={m.get('roi_correlation',0):.4f} roi_mse={m.get('roi_mse',0):.4f} "
                    f"exit_acc={m.get('exit_accuracy',0):.4f} pr_auc={m.get('pr_auc',0):.4f} "
                    f"policy_prec={m.get('policy_precision',0):.4f} score={sc:.4f} lr={lr:.2e}"
                )
            else:
                print(f"[Epoch {e+1}] train_loss={tl:.4f} val_loss={vl:.4f} score={sc:.4f} lr={lr:.2e}")

            torch.save(self.model.state_dict(), 'last_model_sell.pt')
            ckpt_path = Path(f"checkpoint_epoch_{e+1:03d}.pt")
            torch.save(self.model.state_dict(), ckpt_path)

            elog_std = m.get('exit_logit_std', 0.0)
            entropy = m.get('entropy', 0.0)
            prec10 = m.get('prec@10permil', 0.0)
            base = m.get('base_rate', 0.0)

            severe_collapse = (elog_std < 0.001)
            moderate_collapse = (elog_std < 0.01 and entropy < 0.2)

            if severe_collapse or moderate_collapse:
                collapse_counter += 1
                if collapse_counter >= 2 and recovery_attempts < max_recovery_attempts:
                    print(f"🚑 ATTEMPTING RECOVERY #{recovery_attempts + 1}...")
                    if last_good_state is not None:
                        print("📦 Restoring last good model state")
                        self.model.load_state_dict(last_good_state)
                    for g in self.optimizer.param_groups:
                        g['lr'] *= 0.2
                        print(f"🔄 Reduced LR to {g['lr']:.2e}")
                    with torch.no_grad():
                        for name, layer in self.model.roi_head.exit_timing_head.named_children():
                            if isinstance(layer, nn.Linear):
                                noise_scale = 0.02 if severe_collapse else 0.01
                                layer.weight.add_(torch.randn_like(layer.weight) * noise_scale)
                                if layer.bias is not None:
                                    layer.bias.add_(torch.randn_like(layer.bias) * noise_scale)
                                print(f"🎲 Added {noise_scale:.3f} noise to {name}")
                                break
                    recovery_attempts += 1
                    collapse_counter = 0
                    continue
                elif recovery_attempts >= max_recovery_attempts:
                    print(f"❌ STOPPING: Maximum recovery attempts ({max_recovery_attempts}) reached")
                    break
            else:
                collapse_counter = 0
                if elog_std > 0.05 and entropy > 0.3:
                    last_good_state = {k: v.cpu().clone() for k, v in self.model.state_dict().items()}
                    recovery_attempts = 0

            min_logit_std_for_save = 0.02
            target_prec = m.get('precision_target', self._precision_target(base) if base > 0 else 0.0)
            noncollapsed = (elog_std >= min_logit_std_for_save)
            good_prec = True if base <= 0 else (prec10 >= target_prec)
            weak_signal = (base > 0 and not good_prec)

            if weak_signal:
                print(f"⚠️ Weak signal: prec@10permil={prec10:.3f} (target={target_prec:.3f}, base={base:.3f})")
                if self.weak_signal_resets < self.max_weak_signal_resets:
                    self.weak_signal_resets += 1
                    print(f"🔁 Resetting exit heads (attempt {self.weak_signal_resets}/{self.max_weak_signal_resets})")
                    if self._reset_exit_head():
                        collapse_counter = 0
                        self.patience_ctr = max(0, self.patience_ctr - 1)
                        continue
                else:
                    print("❌ Weak signal persists but reset budget exhausted")

            if noncollapsed and sc > getattr(self, 'best_val_score', -1e9):
                self.best_val_score = sc
                torch.save(self.model.state_dict(), 'best_model_sell.pt')
                print(f"✓ Saved best_model_sell.pt (score={sc:.4f}, logit_std={elog_std:.4f})")
                self.weak_signal_resets = 0

                meta = {
                    "train_prior": float(np.mean(self.train_loader.dataset.M['should_exit'])),
                    "roi_mu": float(getattr(self.loss_fn, 'roi_mu', torch.tensor(0.)).item() if hasattr(self.loss_fn, 'roi_mu') and self.loss_fn.roi_mu is not None else 0.0),
                    "roi_sigma": float(getattr(self.loss_fn, 'roi_sigma', torch.tensor(1.)).item() if hasattr(self.loss_fn, 'roi_sigma') and self.loss_fn.roi_sigma is not None else 1.0),
                    "epoch": e + 1,
                    "val_score": float(sc)
                }
                with open('best_model_sell.meta.json', 'w') as f:
                    json.dump(meta, f, indent=2)
                self.patience_ctr = 0
            elif not noncollapsed:
                print(f"❌ Not saving: collapsed model (logit_std={elog_std:.4f} < {min_logit_std_for_save:.3f})")
                self.patience_ctr += 1

            if good_prec and prec10 > getattr(self, 'best_prec10', -1.0):
                self.best_prec10 = prec10
                torch.save(self.model.state_dict(), 'best_by_prec_sell.pt')
                print(f"✓ Saved best_by_prec_sell.pt (prec@10permil={prec10:.3f}, {prec10/max(base,1e-9):.1f}x base)")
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
    print(f"Loaded {tag} EXIT data bundle: X={feat_path}, A={att_path}, meta={meta_path}")

    if X.ndim == 3:
        X = X[:, :, np.newaxis, :]
    if A.ndim == 2:
        A = A[:, :, np.newaxis]

    if X.ndim != 4 or A.ndim != 3:
        raise ValueError(f"{tag} EXIT bundle has wrong shape: X{X.shape}, A{A.shape}")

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
            ROOT_DIR / "sequence_features_15m_sell_base.npy",
            ROOT_DIR / "attention_weights_15m_sell_base.npy",
            ROOT_DIR / "sequence_metadata_15m_sell_base.parquet",
            ROOT_DIR / "sequence_future_15m_sell_base.npy",
            "15m-base",
        ),
        (ROOT_DIR / "new_sequence_features_1s_sell_base.npy", ROOT_DIR / "new_attention_weights_1s_sell_base.npy", ROOT_DIR / "new_sequence_metadata_1s_sell_base.parquet", "new-base"),
        (ROOT_DIR / "new_sequence_features_1s_sell.npy", ROOT_DIR / "new_attention_weights_1s_sell.npy", ROOT_DIR / "new_sequence_metadata_1s_sell.parquet", "new-base-fallback"),
        (ROOT_DIR / "sequence_features_1s_sell.npy", ROOT_DIR / "attention_weights_1s_sell.npy", ROOT_DIR / "sequence_metadata_1s_sell.parquet", "legacy-base"),
    ]
    aug_specs = [
        (
            ROOT_DIR / "sequence_features_15m_sell.npy",
            ROOT_DIR / "attention_weights_15m_sell.npy",
            ROOT_DIR / "sequence_metadata_15m_sell.parquet",
            ROOT_DIR / "sequence_future_15m_sell.npy",
            "15m-aug",
        ),
        (ROOT_DIR / "new_sequence_features_1s_sell.npy", ROOT_DIR / "new_attention_weights_1s_sell.npy", ROOT_DIR / "new_sequence_metadata_1s_sell.parquet", "new-aug"),
    ]

    base_bundle, base_spec = try_load(base_specs)
    if base_bundle is None:
        raise FileNotFoundError("Unable to load base EXIT dataset bundle.")

    aug_bundle, aug_spec = try_load(aug_specs)
    if aug_bundle is None:
        print("⚠️ Could not load augmented EXIT bundle; training will use base dataset only.")
        aug_bundle, aug_spec = base_bundle, base_spec

    X_base, A_base, F_base, meta_base = base_bundle
    X_aug, A_aug, F_aug, meta_aug = aug_bundle

    print(f"Base EXIT structure: X{X_base.shape}, A{A_base.shape}, F{None if F_base is None else F_base.shape}")
    print(f"Augmented EXIT structure: X{X_aug.shape}, A{A_aug.shape}, F{None if F_aug is None else F_aug.shape}")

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
        setup_json = meta_path.with_name("setup_vector_info_sell.json")
        if setup_json.exists():
            with open(setup_json, "r", encoding="utf-8") as fh:
                setup_info = json.load(fh)
        else:
            print(f"⚠️ Setup vector info not found at {setup_json}; proceeding without auxiliary metadata.")

    return (X_base, A_base, F_base, meta_base), (X_aug, A_aug, F_aug, meta_aug), horizon_minutes, setup_info


def main(argv=None):
    parser = argparse.ArgumentParser(description="Train the SELL-side hierarchical transformer.")
    parser.add_argument(
        "--precision",
        choices=_PRECISION_CHOICES,
        default=_env_precision_default("TRAIN_SELL_PRECISION"),
        help="Numeric precision for model weights/activations (default: fp32).",
    )
    parser.add_argument(
        "--context-bars",
        type=int,
        default=None,
        help="Context bars (15m each) kept for inference/validation (default: auto = total - future).",
    )
    parser.add_argument(
        "--future-bars",
        type=int,
        default=60,
        help="Extra future bars appended during training only (default: 60 bars ≈ 15h).",
    )
    parser.add_argument(
        "--bidir-train-minutes",
        dest="bidir_train_minutes",
        action="store_true",
        default=True,
        help="Use bidirectional attention across bars during training (default: enabled; inference stays causal).",
    )
    parser.add_argument(
        "--no-bidir-train-minutes",
        dest="bidir_train_minutes",
        action="store_false",
        help="Disable bidirectional attention across bars during training.",
    )
    parser.add_argument(
        "--no-rebuild",
        action="store_true",
        help="Skip rebuilding feature bundles; use previously saved datasets.",
    )
    args = parser.parse_args(argv)
    precision = args.precision

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    if device.type != 'cuda' and precision == 'fp16':
        print("⚠️  No CUDA device detected; falling back to fp32 precision for CPU training.")
        precision = 'fp32'
    print(f"🧮 Training precision set to {precision} on {device}.")
    np.random.seed(42); torch.manual_seed(42)

    if args.no_rebuild:
        print("⏩ Skipping feature rebuild (using existing bundles).")
    else:
        dataset_path = _rebuild_sell_feature_bundles()
        print(f"✓ SELL features refreshed from {dataset_path}")

    (X_base, A_base, F_base, metadata_base), (X_aug, A_aug, F_aug, metadata_aug), horizon_minutes, setup_info = load_data()
    if not horizon_minutes:
        print("WARNING: No return horizons detected for EXIT model; defaulting to 60-candle window (15m increments)")
        horizon_minutes = [STEP_MINUTES * k for k in range(1, WINDOW_FUTURE_CANDLES + 1)]

    # forward-time split with purge
    metadata2 = metadata_base.copy(); metadata2['idx'] = np.arange(len(metadata2)); metadata2 = metadata2.sort_values('timestamp')
    n = len(metadata2); gap = int(0.05 * n); tr_end = int(0.6*n); va_start = tr_end + gap; va_end = int(0.8*n)
    tr_idx = metadata2.iloc[:tr_end]['idx'].values; va_idx = metadata2.iloc[va_start:va_end]['idx'].values

    train_base_ids = set(metadata_base.iloc[tr_idx]['base_row_id'].values if 'base_row_id' in metadata_base.columns else metadata_base.index[tr_idx])
    train_prior_base = None
    if 'should_exit_label' in metadata_base.columns:
        train_prior_base = float(metadata_base.iloc[tr_idx]['should_exit_label'].mean())
    if 'base_row_id' in metadata_aug.columns:
        train_mask_series = metadata_aug['base_row_id'].isin(train_base_ids)
    else:
        train_mask_series = metadata_aug.index.isin(tr_idx)
    train_mask_aug = np.asarray(train_mask_series, dtype=bool)

    X_train_full = X_aug[train_mask_aug]
    A_train_full = A_aug[train_mask_aug]
    F_train_full = F_aug[train_mask_aug] if F_aug is not None else None
    M_train_full = metadata_aug.loc[train_mask_aug].reset_index(drop=True)

    total_bars = X_train_full.shape[1]
    ctx_bars = args.context_bars if args.context_bars is not None else total_bars
    ctx_bars = max(1, min(ctx_bars, total_bars))
    fut_bars = F_train_full.shape[1] if F_train_full is not None else max(0, args.future_bars)

    train_ds = CryptoSequenceDataset(
        X_train_full, A_train_full, M_train_full,
        'train', True, hazard_horizon=WINDOW_FUTURE_CANDLES, horizon_minutes=horizon_minutes,
        setup_info=setup_info, context_bars=ctx_bars, F=F_train_full
    )

    stats = getattr(train_ds, 'setup_cont_stats', None)
    if stats:
        setup_info = dict(setup_info)
        setup_info['cont_mean'] = stats['mean']
        setup_info['cont_std'] = stats['std']
        info_path = ROOT_DIR / 'setup_vector_info_sell.json'
        try:
            with info_path.open('w', encoding='utf-8') as fh:
                json.dump(setup_info, fh, indent=2)
            print(f"✓ Updated {info_path.name} with setup_cont normalisation stats")
        except Exception as exc:  # noqa: BLE001
            print(f"⚠️ Failed to update {info_path}: {exc}")

    F_val = F_base[va_idx] if F_base is not None else None
    val_ds   = CryptoSequenceDataset(
        X_base[va_idx], A_base[va_idx], metadata_base.iloc[va_idx].reset_index(drop=True),
        'val', True, hazard_horizon=WINDOW_FUTURE_CANDLES, horizon_minutes=horizon_minutes,
        setup_info=setup_info, context_bars=ctx_bars, F=F_val
    )
    
    # SANITY CHECK: Training positive rate
    train_pos_rate = float(train_ds.M['should_exit'].mean()) * 100.0 if 'should_exit' in train_ds.M.columns else 0.0
    print(f"🔍 SANITY CHECK: Training positive rate: {train_pos_rate:.1f}%")

    train_loader = DataLoader(train_ds, batch_size=512, shuffle=True, num_workers=2, pin_memory=True, persistent_workers=True)
    val_loader   = DataLoader(val_ds, batch_size=256, shuffle=False, num_workers=2, pin_memory=True, persistent_workers=True)

    n_minutes = train_ds.X.shape[1]
    n_seconds = train_ds.X.shape[2]
    n_features = train_ds.X.shape[-1]
    setup_bin_dim = len(setup_info.get('bin_columns', []))
    setup_cont_dim = len(setup_info.get('cont_columns', []))
    quant_levels = setup_info.get('drawdown_quantile_levels', [0.05, 0.25, 0.5, 0.75])
    # Dynamic features = everything except the setup tail
    dynamic_dim = max(1, n_features - (setup_bin_dim + setup_cont_dim))

    # NEW: make each dynamic scalar its own feature-group token
    feature_group_dims = [1] * dynamic_dim

    model = create_model(
        input_dim=n_features,
        hidden_dim=64,
        num_layers=4,
        num_heads=4,
        num_groups=64,
        hazard_horizon=WINDOW_FUTURE_CANDLES,
        max_minutes=n_minutes,
        # Use dynamic_dim here so positional second-embeddings line up with S = dynamic_dim
        seconds_per_minute=dynamic_dim,
        target_horizons=horizon_minutes,
        setup_bin_dim=setup_bin_dim,
        setup_cont_dim=setup_cont_dim,
        quantile_levels=quant_levels,
        precision=precision,
        setup_dim=setup_bin_dim + setup_cont_dim,
        dynamic_dim=dynamic_dim,
        feature_group_dims=feature_group_dims,
    )
    print(f"Model params: {sum(p.numel() for p in model.parameters()):,}")

    train_base = float(train_ds.M['should_exit'].mean()) if 'should_exit' in train_ds.M.columns else 0.5
    print(f"🎯 Training positive rate: {train_base:.1%}")

    prior_override = train_prior_base
    if prior_override is not None and abs(prior_override - train_base) > 0.05:
        print(f"ℹ️ Overriding base prior {prior_override:.3f} with balanced dataset prior {train_base:.3f}")
        prior_override = train_base

    trainer = TrainingManager(model, train_loader, val_loader, device=device, lr=3e-4,
                              hazard_horizon=WINDOW_FUTURE_CANDLES, use_roi_training=True,
                              horizon_minutes=horizon_minutes, target_prior_override=prior_override,
                              context_bars=ctx_bars, future_bars=fut_bars,
                              bidir_train_minutes=args.bidir_train_minutes)
    trainer.train(num_epochs=100, save_every=3)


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
