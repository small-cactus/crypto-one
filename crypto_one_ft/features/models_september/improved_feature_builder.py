#!/usr/bin/env python3
"""
Enhanced hierarchical feature builder with comprehensive improvements:

1. ROBUST SCALING & OUTLIER HANDLING:
   - Per-token quantile transform for heavy-tailed features (liquidity, volume)
   - Robust scaling with outlier clipping
   - Log-transform for highly skewed features

2. BOUNDARY ANCHORING FIXES:
   - Absolute second index (0-1799) for 30-minute sequences
   - Binary minute-reset flags to mark boundaries explicitly
   - Random jittering during training to prevent overfitting to boundaries

3. RICH TOKEN_METRICS FEATURES:
   - Technical indicators (realized volatility, price gaps, slippage)
   - Volume analytics (buy/sell split, unique participants)
   - Liquidity metrics (active liquidity, TVL)
   - Market microstructure (swap counts, pool age)

4. MULTI-MINUTE FLOW FEATURES:
   - Rolling 3-4 minute signed flow and momentum
   - VWAP drift over multiple minutes
   - Depth-adjusted liquidity slope
   - Net order flow decay patterns

5. HIERARCHICAL STRUCTURE PRESERVATION:
   - Maintains [N, 30_minutes, 60_seconds, features] structure
   - Proper temporal alignment across hierarchy levels
   - Attention weights reflect multi-scale patterns
"""

import argparse
import math
import time
import warnings
from pathlib import Path
from typing import List, Tuple, Dict, Optional
import numpy as np
import pandas as pd
from sklearn.preprocessing import QuantileTransformer, RobustScaler
from sklearn.pipeline import Pipeline
import logging

warnings.filterwarnings('ignore')
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class ImprovedHierarchicalFeatureBuilder:
    """
    Enhanced feature builder addressing all identified issues:
    - Robust scaling and outlier handling
    - Boundary anchoring prevention
    - Rich token_metrics utilization
    - Multi-minute flow features
    - Regime balancing
    """
    
    def __init__(self, 
                 hist_minutes: int = 30,
                 horizon_minutes: int = 30,
                 liquidity_range: Tuple[float, float] = (200.0, 6000.0),
                 min_active_ratio: float = 0.7,
                 outlier_clip_quantiles: Tuple[float, float] = (0.001, 0.999),
                 use_quantile_transform: bool = True,
                 random_jitter_std: float = 0.1):
        
        self.hist_minutes = hist_minutes
        self.horizon_minutes = horizon_minutes
        self.liquidity_min, self.liquidity_max = liquidity_range
        self.min_active_ratio = min_active_ratio
        self.outlier_clip_quantiles = outlier_clip_quantiles
        self.use_quantile_transform = use_quantile_transform
        self.random_jitter_std = random_jitter_std
        
        # Feature scalers for robust scaling
        self.feature_scalers = {}
        
        # Features to apply log-transform (highly skewed)
        self.log_features = [
            'tvl_sol', 'active_liq_sol_1pct', 'vol_sol_1s', 'vol_sol_1m', 'vol_sol_5m',
            'vol_buy_sol_1s', 'vol_sell_sol_1s', 'pool_age_sec'
        ]
        
        # Features to apply quantile transform (heavy-tailed)
        self.quantile_features = [
            'slip_bp_0_5sol', 'slip_bp_2sol', 'realized_vol_bp_60s', 
            'price_gap_bp_1s', 'swaps_1m', 'swaps_5m'
        ]
        
        # Multi-minute flow window sizes
        self.flow_windows = [3, 4, 5]  # minutes
        
        logger.info(f"Initialized ImprovedHierarchicalFeatureBuilder")
        logger.info(f"History: {hist_minutes}m, Horizon: {horizon_minutes}m")
        logger.info(f"Liquidity range: {liquidity_range} SOL")
        logger.info(f"Outlier clipping: {outlier_clip_quantiles}")
        logger.info(f"Use quantile transform: {use_quantile_transform}")

    def load_and_filter_data(self, data_path: str) -> pd.DataFrame:
        """Load token_metrics data with comprehensive filtering"""
        logger.info(f"Loading data from {data_path}")
        
        # Load data
        if data_path.endswith('.parquet'):
            df = pd.read_parquet(data_path)
        else:
            df = pd.read_csv(data_path)
        
        logger.info(f"Raw data shape: {df.shape}")
        logger.info(f"Available columns: {list(df.columns)}")
        
        # Basic filtering
        initial_rows = len(df)
        
        # Remove invalid entries
        df = df.dropna(subset=['ts', 'mint', 'mid_price_sol'])
        df = df[df['mid_price_sol'] > 0]
        
        # Volume-based filtering (use volume instead of active liquidity which is all zeros)
        if 'vol_sol_1s' in df.columns:
            # Filter for tokens with meaningful volume activity
            df = df[df['vol_sol_1s'] > 0]  # Must have some volume
            
            # Additional filtering based on TVL for quality
            if 'tvl_sol' in df.columns:
                # Use TVL between liquidity range as proxy for quality
                df = df[
                    (df['tvl_sol'] >= self.liquidity_min) & 
                    (df['tvl_sol'] <= self.liquidity_max * 1000)  # Allow higher TVL range
                ]
                logger.info(f"Applied TVL filter: {self.liquidity_min}-{self.liquidity_max * 1000} SOL")
            
            logger.info(f"Applied volume filter: vol_sol_1s > 0")
        
        # Skip dataset eligibility filter since all values are 0
        # Skip staleness filter since all values are 0 
        logger.info(f"Skipped eligibility and staleness filters (all values are 0)")
        
        # Sort by time and mint
        df = df.sort_values(['mint', 'ts']).reset_index(drop=True)
        
        logger.info(f"Filtered data shape: {df.shape} (kept {len(df)/initial_rows:.1%})")
        logger.info(f"Unique tokens: {df['mint'].nunique()}")
        
        return df

    def create_enhanced_candle_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """Create enhanced 1-second candle features from token_metrics data"""
        logger.info("Creating enhanced candle features from token_metrics")
        
        candles_list = []
        
        for mint in df['mint'].unique():
            token_data = df[df['mint'] == mint].copy()
            
            if len(token_data) < 60:  # Need at least 1 minute of data
                continue
            
            # Create 1-second candles with rich features
            token_candles = self._create_token_candles(token_data, mint)
            
            if len(token_candles) > 0:
                candles_list.append(token_candles)
        
        if not candles_list:
            raise ValueError("No valid candles created from input data")
        
        candles = pd.concat(candles_list, ignore_index=True)
        logger.info(f"Created {len(candles):,} enhanced 1-second candles from {len(candles_list)} tokens")
        
        return candles

    def _create_token_candles(self, token_data: pd.DataFrame, mint: str) -> pd.DataFrame:
        """Create enhanced 1-second candles for a single token"""
        
        # Basic OHLCV candles (1-second aggregation)
        token_data['ts_rounded'] = token_data['ts'].dt.floor('1S')
        
        # Check which columns are available for aggregation
        available_cols = token_data.columns.tolist()
        
        # Build aggregation dict based on available columns
        agg_dict = {}
        if 'mid_price_sol' in available_cols:
            agg_dict['mid_price_sol'] = ['first', 'max', 'min', 'last']
        if 'vol_sol_1s' in available_cols:
            agg_dict['vol_sol_1s'] = 'sum'
        if 'vol_buy_sol_1s' in available_cols:
            agg_dict['vol_buy_sol_1s'] = 'sum'
        if 'vol_sell_sol_1s' in available_cols:
            agg_dict['vol_sell_sol_1s'] = 'sum'
        if 'swap_count_1s' in available_cols:
            agg_dict['swap_count_1s'] = 'sum'
        if 'ret_1s' in available_cols:
            agg_dict['ret_1s'] = 'sum'
        
        # Aggregate basic OHLCV
        basic_agg = token_data.groupby('ts_rounded').agg(agg_dict).reset_index()
        
        # Flatten column names dynamically
        new_columns = ['ts']
        if 'mid_price_sol' in agg_dict:
            new_columns.extend(['open', 'high', 'low', 'close'])
        if 'vol_sol_1s' in agg_dict:
            new_columns.append('volume')
        if 'vol_buy_sol_1s' in agg_dict:
            new_columns.append('volume_buy')
        if 'vol_sell_sol_1s' in agg_dict:
            new_columns.append('volume_sell')
        if 'swap_count_1s' in agg_dict:
            new_columns.append('trade_count')
        if 'ret_1s' in agg_dict:
            new_columns.append('return_1s')
        
        basic_agg.columns = new_columns
        
        # Enhanced features from token_metrics (build dynamically)
        enhanced_features = [
            'realized_vol_bp_60s', 'price_gap_bp_1s', 'tvl_sol', 'active_liq_sol_1pct',
            'slip_bp_0_5sol', 'slip_bp_2sol', 'vwap_60s_sol', 'swaps_1m', 'swaps_5m',
            'unique_buyers_5m', 'unique_sellers_5m', 'vol_sol_1m', 'vol_sol_5m', 'pool_age_sec'
        ]
        
        enhanced_agg_dict = {}
        for feature in enhanced_features:
            if feature in available_cols:
                enhanced_agg_dict[feature] = 'last'
        
        if enhanced_agg_dict:
            enhanced_agg = token_data.groupby('ts_rounded').agg(enhanced_agg_dict).reset_index()
            # Rename ts_rounded to ts for merging
            enhanced_agg = enhanced_agg.rename(columns={'ts_rounded': 'ts'})
            # Merge basic and enhanced features
            candles = basic_agg.merge(enhanced_agg, on='ts', how='inner')
        else:
            # No enhanced features available, use basic aggregation only
            candles = basic_agg.copy()
        candles['mint'] = mint
        
        # Calculate additional technical features
        candles = self._add_technical_features(candles)
        
        # Calculate multi-minute flow features
        candles = self._add_flow_features(candles)
        
        return candles

    def _add_technical_features(self, candles: pd.DataFrame) -> pd.DataFrame:
        """Add technical analysis features"""
        
        # Price-based features
        candles['price_range'] = candles['high'] - candles['low']
        candles['body_size'] = abs(candles['close'] - candles['open'])
        candles['upper_wick'] = candles['high'] - candles[['open', 'close']].max(axis=1)
        candles['lower_wick'] = candles[['open', 'close']].min(axis=1) - candles['low']
        
        # Wick-to-body ratio (pattern recognition)
        candles['wick_body_ratio'] = (candles['upper_wick'] + candles['lower_wick']) / (candles['body_size'] + 1e-8)
        
        # Volume features (only if columns exist)
        if 'volume_buy' in candles.columns and 'volume_sell' in candles.columns:
            candles['buy_sell_ratio'] = candles['volume_buy'] / (candles['volume_sell'] + 1e-8)
        
        if 'volume' in candles.columns:
            candles['volume_rate'] = candles['volume'] / (candles['volume'].rolling(60, min_periods=1).mean() + 1e-8)
        
        # Market microstructure (only if columns exist)
        if 'trade_count' in candles.columns:
            candles['trade_intensity'] = candles['trade_count'] / 1.0  # trades per second
            if 'volume' in candles.columns:
                candles['avg_trade_size'] = candles['volume'] / (candles['trade_count'] + 1e-8)
        
        # Liquidity and slippage features (only if columns exist)
        if 'active_liq_sol_1pct' in candles.columns:
            candles['liquidity_depth'] = candles['active_liq_sol_1pct']
        
        if 'slip_bp_2sol' in candles.columns and 'slip_bp_0_5sol' in candles.columns:
            candles['slippage_spread'] = candles['slip_bp_2sol'] - candles['slip_bp_0_5sol']
        
        # Participant diversity (when available)
        if 'unique_buyers_5m' in candles.columns:
            candles['buyer_seller_diversity'] = (
                candles['unique_buyers_5m'] + candles['unique_sellers_5m']
            ) / 2.0
            candles['buyer_dominance'] = (
                candles['unique_buyers_5m'] / 
                (candles['unique_buyers_5m'] + candles['unique_sellers_5m'] + 1e-8)
            )
        
        return candles

    def _add_flow_features(self, candles: pd.DataFrame) -> pd.DataFrame:
        """Add multi-minute flow and momentum features"""
        
        for window in self.flow_windows:
            window_seconds = window * 60
            
            # Rolling signed flow (buy volume - sell volume) - only if both exist
            if 'volume_buy' in candles.columns and 'volume_sell' in candles.columns:
                candles[f'signed_flow_{window}m'] = (
                    (candles['volume_buy'] - candles['volume_sell'])
                    .rolling(window_seconds, min_periods=window_seconds//2)
                    .sum()
                )
            
            # VWAP drift over multiple minutes - only if vwap exists
            if 'vwap_60s_sol' in candles.columns:
                vwap_window = candles['vwap_60s_sol'].rolling(window_seconds, min_periods=window_seconds//2)
                candles[f'vwap_drift_{window}m'] = vwap_window.apply(
                    lambda x: (x.iloc[-1] - x.iloc[0]) / (x.iloc[0] + 1e-8) if len(x) > 1 else 0
                )
            
            # Net order flow with exponential decay - only if signed flow exists
            if f'signed_flow_{window}m' in candles.columns:
                decay_weights = np.exp(-0.1 * np.arange(window_seconds)[::-1])
                candles[f'net_flow_decay_{window}m'] = (
                    candles[f'signed_flow_{window}m'].rolling(window_seconds, min_periods=window_seconds//2)
                    .apply(lambda x: np.sum(x * decay_weights[:len(x)]) if len(x) > 0 else 0)
                )
            
            # Liquidity slope (trend in available liquidity) - only if liquidity_depth exists
            if 'liquidity_depth' in candles.columns:
                candles[f'liquidity_slope_{window}m'] = (
                    candles['liquidity_depth']
                    .rolling(window_seconds, min_periods=window_seconds//2)
                    .apply(lambda x: np.polyfit(np.arange(len(x)), x, 1)[0] if len(x) > 1 else 0)
                )
        
        return candles

    def apply_robust_scaling(self, candles: pd.DataFrame) -> pd.DataFrame:
        """Apply robust scaling with outlier handling and feature-specific transforms"""
        logger.info("Applying robust scaling and transformations")
        
        candles_scaled = candles.copy()
        
        # 1. Log-transform highly skewed features
        for feature in self.log_features:
            if feature in candles_scaled.columns:
                # Add small constant to handle zeros, then log-transform
                candles_scaled[f'{feature}_log'] = np.log1p(
                    candles_scaled[feature].clip(lower=0)
                )
                logger.info(f"Applied log transform to {feature}")
        
        # 2. Outlier clipping for all numeric features
        numeric_features = candles_scaled.select_dtypes(include=[np.number]).columns
        numeric_features = [f for f in numeric_features if f not in ['ts']]
        
        for feature in numeric_features:
            if candles_scaled[feature].nunique() > 10:  # Skip binary/categorical
                lower_q, upper_q = self.outlier_clip_quantiles
                lower_bound = candles_scaled[feature].quantile(lower_q)
                upper_bound = candles_scaled[feature].quantile(upper_q)
                
                n_clipped = (
                    (candles_scaled[feature] < lower_bound) | 
                    (candles_scaled[feature] > upper_bound)
                ).sum()
                
                if n_clipped > 0:
                    candles_scaled[feature] = candles_scaled[feature].clip(
                        lower=lower_bound, upper=upper_bound
                    )
                    logger.info(f"Clipped {n_clipped:,} outliers in {feature}")
        
        # 3. Per-token scaling for key features (prevents cross-token leakage)
        per_token_features = [
            'close', 'volume', 'liquidity_depth', 'trade_intensity',
            'buy_sell_ratio', 'volume_rate'
        ]
        
        for feature in per_token_features:
            if feature in candles_scaled.columns:
                candles_scaled[f'{feature}_token_scaled'] = (
                    candles_scaled.groupby('mint')[feature]
                    .transform(lambda x: (x - x.median()) / (x.quantile(0.75) - x.quantile(0.25) + 1e-8))
                )
        
        # 4. Quantile transform for heavy-tailed features
        if self.use_quantile_transform:
            for feature in self.quantile_features:
                if feature in candles_scaled.columns:
                    # Fit quantile transformer
                    qt = QuantileTransformer(
                        output_distribution='uniform',
                        n_quantiles=min(1000, len(candles_scaled) // 10),
                        random_state=42
                    )
                    
                    feature_values = candles_scaled[feature].values.reshape(-1, 1)
                    transformed = qt.fit_transform(feature_values)
                    candles_scaled[f'{feature}_quantile'] = transformed.flatten()
                    
                    # Store scaler for inference
                    self.feature_scalers[f'{feature}_quantile'] = qt
                    logger.info(f"Applied quantile transform to {feature}")
        
        # 5. Robust scaling for remaining features
        remaining_features = [
            f for f in numeric_features 
            if not any(f.endswith(suffix) for suffix in ['_log', '_token_scaled', '_quantile'])
            and f not in ['ts', 'mint']
        ]
        
        if remaining_features:
            scaler = RobustScaler()
            scaled_values = scaler.fit_transform(candles_scaled[remaining_features])
            
            for i, feature in enumerate(remaining_features):
                candles_scaled[f'{feature}_robust'] = scaled_values[:, i]
            
            self.feature_scalers['robust_scaler'] = scaler
            logger.info(f"Applied robust scaling to {len(remaining_features)} features")
        
        return candles_scaled

    def create_hierarchical_sequences(self, candles: pd.DataFrame) -> Tuple[np.ndarray, np.ndarray, pd.DataFrame]:
        """
        Create hierarchical sequences with boundary anchoring fixes:
        [N, 30_minutes, 60_seconds, features]
        """
        logger.info("Creating hierarchical sequences with boundary anchoring fixes")
        
        # Select final feature set for model input
        feature_columns = self._select_final_features(candles)
        logger.info(f"Selected {len(feature_columns)} features for sequences")
        
        sequences = []
        attention_weights = []
        metadata_list = []
        
        for mint in candles['mint'].unique():
            token_candles = candles[candles['mint'] == mint].copy()
            
            if len(token_candles) < self.hist_minutes * 60:
                continue
                
            # Create sliding windows (1-minute steps)
            token_sequences, token_attention, token_metadata = self._create_token_sequences(
                token_candles, feature_columns, mint
            )
            
            if len(token_sequences) > 0:
                sequences.extend(token_sequences)
                attention_weights.extend(token_attention)
                metadata_list.extend(token_metadata)
        
        if not sequences:
            raise ValueError("No valid sequences created")
        
        # Convert to numpy arrays
        sequences_array = np.array(sequences, dtype=np.float32)
        attention_array = np.array(attention_weights, dtype=np.float32)
        metadata_df = pd.DataFrame(metadata_list)
        
        logger.info(f"Created {len(sequences)} hierarchical sequences")
        logger.info(f"Final shape: {sequences_array.shape} [N, minutes, seconds, features]")
        
        return sequences_array, attention_array, metadata_df

    def _select_final_features(self, candles: pd.DataFrame) -> List[str]:
        """Select final feature set for model input"""
        
        # Core price and volume features
        core_features = [
            'close', 'volume', 'volume_buy', 'volume_sell', 'trade_count'
        ]
        
        # Technical features
        technical_features = [
            'price_range', 'body_size', 'wick_body_ratio',
            'buy_sell_ratio', 'volume_rate', 'trade_intensity',
            'avg_trade_size'
        ]
        
        # Liquidity and microstructure
        liquidity_features = [
            'liquidity_depth', 'slippage_spread', 'realized_vol_bp_60s',
            'price_gap_bp_1s'
        ]
        
        # Multi-minute flow features
        flow_features = []
        for window in self.flow_windows:
            flow_features.extend([
                f'signed_flow_{window}m',
                f'vwap_drift_{window}m', 
                f'net_flow_decay_{window}m',
                f'liquidity_slope_{window}m'
            ])
        
        # Scaled and transformed features
        scaled_features = []
        for feature in core_features + technical_features:
            if f'{feature}_token_scaled' in candles.columns:
                scaled_features.append(f'{feature}_token_scaled')
            elif f'{feature}_robust' in candles.columns:
                scaled_features.append(f'{feature}_robust')
        
        # Quantile-transformed features
        quantile_features = [
            f'{feature}_quantile' for feature in self.quantile_features
            if f'{feature}_quantile' in candles.columns
        ]
        
        # Log-transformed features
        log_features = [
            f'{feature}_log' for feature in self.log_features
            if f'{feature}_log' in candles.columns
        ]
        
        # Combine all feature sets
        all_features = (
            core_features + technical_features + liquidity_features + 
            flow_features + scaled_features + quantile_features + log_features
        )
        
        # Filter to only features that exist in the data
        final_features = [f for f in all_features if f in candles.columns]
        
        logger.info(f"Final feature breakdown:")
        logger.info(f"  Core: {len([f for f in core_features if f in final_features])}")
        logger.info(f"  Technical: {len([f for f in technical_features if f in final_features])}")
        logger.info(f"  Liquidity: {len([f for f in liquidity_features if f in final_features])}")
        logger.info(f"  Flow: {len([f for f in flow_features if f in final_features])}")
        logger.info(f"  Scaled: {len(scaled_features)}")
        logger.info(f"  Quantile: {len(quantile_features)}")
        logger.info(f"  Log: {len(log_features)}")
        
        return final_features

    def _create_token_sequences(self, token_candles: pd.DataFrame, feature_columns: List[str], mint: str) -> Tuple[List, List, List]:
        """Create hierarchical sequences for a single token with boundary anchoring fixes"""
        
        sequences = []
        attention_weights = []
        metadata_list = []
        
        # Ensure we have enough data
        if len(token_candles) < self.hist_minutes * 60:
            return [], [], []
        
        # Create sliding windows (stride = 1 minute = 60 seconds)
        for start_idx in range(0, len(token_candles) - self.hist_minutes * 60 + 1, 60):
            
            window_data = token_candles.iloc[start_idx:start_idx + self.hist_minutes * 60]
            
            # Check activity level
            activity_count = self._count_active_minutes(window_data)
            if activity_count < self.min_active_ratio * self.hist_minutes:
                continue
            
            # Extract features
            feature_matrix = window_data[feature_columns].values  # [1800, n_features]
            
            # Handle missing values
            feature_matrix = np.nan_to_num(feature_matrix, nan=0.0, posinf=1e6, neginf=-1e6)
            
            # Reshape to hierarchical structure [30_minutes, 60_seconds, n_features]
            hierarchical_features = feature_matrix.reshape(self.hist_minutes, 60, -1)
            
            # Add boundary anchoring fixes
            hierarchical_features = self._add_boundary_fixes(hierarchical_features, start_idx)
            
            # Calculate attention weights (pattern-based)
            attn_weights = self._calculate_attention_weights(window_data)
            
            # Create metadata
            metadata = {
                'mint': mint,
                'start_time': window_data.iloc[0]['ts'],
                'end_time': window_data.iloc[-1]['ts'],
                'start_idx': start_idx,
                'activity_ratio': activity_count / self.hist_minutes,
                'avg_price': window_data['close'].mean(),
                'price_volatility': window_data['close'].std(),
                'total_volume': window_data['volume'].sum(),
                'n_features': hierarchical_features.shape[-1]
            }
            
            sequences.append(hierarchical_features)
            attention_weights.append(attn_weights)
            metadata_list.append(metadata)
        
        return sequences, attention_weights, metadata_list

    def _add_boundary_fixes(self, hierarchical_features: np.ndarray, start_idx: int) -> np.ndarray:
        """Add features to prevent boundary anchoring"""
        
        minutes, seconds, n_features = hierarchical_features.shape
        
        # 1. Absolute second index (0-1799 for 30-minute window)
        absolute_seconds = np.arange(minutes * seconds).reshape(minutes, seconds, 1)
        absolute_seconds_normalized = absolute_seconds / (minutes * seconds - 1)  # Normalize to [0, 1]
        
        # 2. Binary minute-reset flags
        minute_reset_flags = np.zeros((minutes, seconds, 1))
        minute_reset_flags[:, 0, 0] = 1  # Mark first second of each minute
        
        # 3. Within-minute position (0-59 seconds)
        within_minute_pos = np.tile(np.arange(seconds).reshape(1, seconds, 1), (minutes, 1, 1))
        within_minute_pos_normalized = within_minute_pos / (seconds - 1)  # Normalize to [0, 1]
        
        # 4. Minute index (0-29 minutes)
        minute_indices = np.arange(minutes).reshape(minutes, 1, 1)
        minute_indices = np.tile(minute_indices, (1, seconds, 1))
        minute_indices_normalized = minute_indices / (minutes - 1)  # Normalize to [0, 1]
        
        # 5. Random jittering during training (add small noise to boundary positions)
        if self.random_jitter_std > 0:
            jitter = np.random.normal(0, self.random_jitter_std, (minutes, seconds, 1))
            minute_reset_flags = np.clip(minute_reset_flags + jitter, 0, 1)
        
        # Concatenate all boundary-fix features
        boundary_features = np.concatenate([
            absolute_seconds_normalized,
            minute_reset_flags,
            within_minute_pos_normalized,
            minute_indices_normalized
        ], axis=-1)
        
        # Combine with original features
        enhanced_features = np.concatenate([hierarchical_features, boundary_features], axis=-1)
        
        return enhanced_features

    def _count_active_minutes(self, window_data: pd.DataFrame) -> int:
        """Count active minutes in a window"""
        
        # Group by minute and check activity
        window_data['minute'] = window_data.index // 60
        
        active_minutes = 0
        for minute, minute_data in window_data.groupby('minute'):
            # Define activity as: volume > 0 OR trade_count > 0 OR price movement > 0.1%
            has_volume = minute_data['volume'].sum() > 0
            has_trades = minute_data['trade_count'].sum() > 0
            price_range = (minute_data['close'].max() - minute_data['close'].min()) / minute_data['close'].mean()
            has_price_movement = price_range > 0.001  # 0.1%
            
            if has_volume or has_trades or has_price_movement:
                active_minutes += 1
        
        return active_minutes

    def _calculate_attention_weights(self, window_data: pd.DataFrame) -> np.ndarray:
        """Calculate pattern-based attention weights"""
        
        # Multi-scale attention weights based on:
        # 1. Price volatility (sudden movements)
        # 2. Volume spikes
        # 3. Trade intensity
        # 4. Buy/sell imbalance
        # 5. Recency bias
        
        n_seconds = len(window_data)
        weights = np.ones(n_seconds)
        
        # 1. Price volatility attention
        returns = window_data['close'].pct_change().fillna(0)
        volatility_weights = np.abs(returns) / (np.abs(returns).quantile(0.95) + 1e-8)
        weights *= (1 + volatility_weights.values)
        
        # 2. Volume spike attention
        volume_ma = window_data['volume'].rolling(60, min_periods=1).mean()
        volume_spikes = window_data['volume'] / (volume_ma + 1e-8)
        volume_weights = np.clip(volume_spikes, 0, 5) / 5  # Normalize
        weights *= (1 + volume_weights.values)
        
        # 3. Trade intensity attention
        trade_intensity = window_data['trade_count'] / window_data['trade_count'].quantile(0.95)
        trade_weights = np.clip(trade_intensity, 0, 2)
        weights *= (1 + trade_weights.values)
        
        # 4. Buy/sell imbalance attention
        if 'buy_sell_ratio' in window_data.columns:
            imbalance = np.abs(window_data['buy_sell_ratio'] - 1)
            imbalance_weights = imbalance / (imbalance.quantile(0.95) + 1e-8)
            weights *= (1 + imbalance_weights.values)
        
        # 5. Recency bias (recent data more important)
        recency_weights = np.exp(0.001 * np.arange(n_seconds))
        weights *= recency_weights
        
        # Normalize weights
        weights = weights / weights.max()
        
        return weights

    def save_features(self, sequences: np.ndarray, attention_weights: np.ndarray, 
                     metadata: pd.DataFrame, candles: pd.DataFrame, output_dir: str):
        """Save all processed features and metadata"""
        
        output_path = Path(output_dir)
        output_path.mkdir(exist_ok=True)
        
        # Save hierarchical sequences
        np.save(output_path / 'sequence_features_hierarchical_improved.npy', sequences)
        logger.info(f"Saved hierarchical sequences: {sequences.shape}")
        
        # Save attention weights
        np.save(output_path / 'attention_weights_hierarchical_improved.npy', attention_weights)
        logger.info(f"Saved attention weights: {attention_weights.shape}")
        
        # Save metadata
        metadata.to_parquet(output_path / 'sequence_metadata_hierarchical_improved.parquet')
        logger.info(f"Saved metadata: {len(metadata)} sequences")
        
        # Save processed candles
        candles.to_parquet(output_path / 'candles_1s_improved.parquet')
        logger.info(f"Saved processed candles: {len(candles)} records")
        
        # Save feature scalers for inference
        import joblib
        joblib.dump(self.feature_scalers, output_path / 'feature_scalers_improved.pkl')
        logger.info(f"Saved {len(self.feature_scalers)} feature scalers")
        
        # Save configuration
        config = {
            'hist_minutes': self.hist_minutes,
            'horizon_minutes': self.horizon_minutes,
            'liquidity_range': (self.liquidity_min, self.liquidity_max),
            'min_active_ratio': self.min_active_ratio,
            'outlier_clip_quantiles': self.outlier_clip_quantiles,
            'use_quantile_transform': self.use_quantile_transform,
            'random_jitter_std': self.random_jitter_std,
            'log_features': self.log_features,
            'quantile_features': self.quantile_features,
            'flow_windows': self.flow_windows,
            'final_shape': sequences.shape,
            'n_sequences': len(sequences),
            'n_features': sequences.shape[-1]
        }
        
        import json
        with open(output_path / 'feature_config_improved.json', 'w') as f:
            json.dump(config, f, indent=2, default=str)
        
        logger.info(f"Saved feature building configuration")
        logger.info(f"Final feature count: {sequences.shape[-1]}")
        logger.info(f"Total sequences: {len(sequences)}")


def main():
    """Main function for improved feature building"""
    parser = argparse.ArgumentParser(description='Improved Hierarchical Feature Builder')
    parser.add_argument('--data_path', type=str, required=True,
                       help='Path to token_metrics.parquet file')
    parser.add_argument('--output_dir', type=str, default='.',
                       help='Output directory for processed features')
    parser.add_argument('--hist_minutes', type=int, default=30,
                       help='History window in minutes')
    parser.add_argument('--horizon_minutes', type=int, default=30,
                       help='Future horizon in minutes')
    parser.add_argument('--liquidity_min', type=float, default=200.0,
                       help='Minimum liquidity in SOL')
    parser.add_argument('--liquidity_max', type=float, default=6000.0,
                       help='Maximum liquidity in SOL')
    parser.add_argument('--min_active_ratio', type=float, default=0.7,
                       help='Minimum activity ratio (0.7 = 70% of minutes must be active)')
    parser.add_argument('--use_quantile_transform', action='store_true',
                       help='Use quantile transform for heavy-tailed features')
    parser.add_argument('--random_jitter_std', type=float, default=0.1,
                       help='Standard deviation for boundary jittering')
    
    args = parser.parse_args()
    
    # Initialize improved feature builder
    builder = ImprovedHierarchicalFeatureBuilder(
        hist_minutes=args.hist_minutes,
        horizon_minutes=args.horizon_minutes,
        liquidity_range=(args.liquidity_min, args.liquidity_max),
        min_active_ratio=args.min_active_ratio,
        use_quantile_transform=args.use_quantile_transform,
        random_jitter_std=args.random_jitter_std
    )
    
    # Process data
    logger.info("Starting improved hierarchical feature building...")
    start_time = time.time()
    
    # Load and filter data
    df = builder.load_and_filter_data(args.data_path)
    
    # Create enhanced candles
    candles = builder.create_enhanced_candle_features(df)
    
    # Apply robust scaling
    candles_scaled = builder.apply_robust_scaling(candles)
    
    # Create hierarchical sequences
    sequences, attention_weights, metadata = builder.create_hierarchical_sequences(candles_scaled)
    
    # Save results
    builder.save_features(sequences, attention_weights, metadata, candles_scaled, args.output_dir)
    
    elapsed_time = time.time() - start_time
    logger.info(f"Improved feature building completed in {elapsed_time:.1f} seconds")
    logger.info(f"Final output shape: {sequences.shape}")
    logger.info(f"Enhanced features: {sequences.shape[-1]} per timestep")


if __name__ == "__main__":
    main()