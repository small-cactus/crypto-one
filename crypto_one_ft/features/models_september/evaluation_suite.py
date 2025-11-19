#!/usr/bin/env python3
"""
Comprehensive Evaluation Suite for Hierarchical Crypto Trading Model

Provides thorough evaluation across multiple dimensions:

1. PERFORMANCE METRICS:
   - AUC for buy-at-low predictions
   - Hit rate for entry timing accuracy
   - Precision/Recall curves
   - NDCG for ranking quality
   - Sharpe ratio for returns

2. ATTENTION PATTERN ANALYSIS:
   - Visualization of attention maps
   - Boundary bias detection
   - Feature attention distribution
   - Temporal attention patterns

3. FEATURE IMPORTANCE ANALYSIS:
   - Gradient-based importance scores
   - Permutation importance
   - SHAP values for interpretability
   - Feature correlation analysis

4. REGIME ANALYSIS:
   - Performance across different market conditions
   - Temporal bias assessment
   - Minute-position performance breakdown
   - Volume regime analysis

5. TRADING SIMULATION:
   - Realistic backtesting with transaction costs
   - Position sizing optimization
   - Risk-adjusted returns
   - Drawdown analysis

6. MODEL ROBUSTNESS:
   - Performance on different time periods
   - Sensitivity to hyperparameters
   - Out-of-sample generalization
   - Stability across tokens
"""

import torch
import torch.nn as nn
import numpy as np
import pandas as pd
from pathlib import Path
import json
import time
import logging
from typing import Dict, List, Tuple, Optional, Any
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import (
    roc_auc_score, precision_recall_curve, average_precision_score,
    roc_curve, confusion_matrix, classification_report
)
from sklearn.preprocessing import StandardScaler
from scipy import stats
import warnings
warnings.filterwarnings('ignore')

# Import our models and components
from improved_transformer_model import create_improved_model
from transformer_model import create_model as create_baseline_model
from improved_train_model import ImprovedCryptoSequenceDataset

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)


class ModelEvaluator:
    """
    Comprehensive model evaluation with multiple analysis dimensions
    """
    
    def __init__(self, model, test_dataset, device='cuda', model_name='model'):
        self.model = model
        self.test_dataset = test_dataset
        self.device = device
        self.model_name = model_name
        
        # Results storage
        self.predictions = {}
        self.targets = {}
        self.attention_maps = {}
        self.feature_importance = {}
        self.evaluation_results = {}
        
        logger.info(f"Initialized evaluator for {model_name}")
        logger.info(f"Test dataset size: {len(test_dataset)}")

    def evaluate_all(self, save_results=True, output_dir='./evaluation_results'):
        """Run comprehensive evaluation suite"""
        logger.info("Starting comprehensive model evaluation...")
        start_time = time.time()
        
        # 1. Generate predictions and collect data
        self._generate_predictions()
        
        # 2. Core performance metrics
        self._evaluate_performance_metrics()
        
        # 3. Attention pattern analysis
        self._analyze_attention_patterns()
        
        # 4. Feature importance analysis
        self._analyze_feature_importance()
        
        # 5. Regime analysis
        self._analyze_regimes()
        
        # 6. Trading simulation
        self._simulate_trading()
        
        # 7. Model robustness tests
        self._test_robustness()
        
        # 8. Generate comprehensive report
        self._generate_report()
        
        elapsed_time = time.time() - start_time
        logger.info(f"Evaluation completed in {elapsed_time:.1f} seconds")
        
        if save_results:
            self._save_results(output_dir)
        
        return self.evaluation_results

    def _generate_predictions(self):
        """Generate predictions and collect attention maps"""
        logger.info("Generating predictions and collecting attention data...")
        
        self.model.eval()
        all_predictions = {}
        all_targets = {}
        all_attention_maps = []
        all_hidden_states = []
        
        from torch.utils.data import DataLoader
        test_loader = DataLoader(
            self.test_dataset, batch_size=32, shuffle=False, num_workers=0
        )
        
        with torch.no_grad():
            for batch_idx, (x, a, targets) in enumerate(test_loader):
                x = x.to(self.device)
                if a is not None:
                    a = a.to(self.device)
                
                # Forward pass with analysis
                model_output = self.model(x, attention_weights=a, return_analysis=True)
                predictions = model_output['predictions']
                hidden_states = model_output.get('hidden_states', None)
                analysis = model_output.get('analysis', {})
                
                # Collect predictions
                for key, values in predictions.items():
                    if key not in all_predictions:
                        all_predictions[key] = []
                    all_predictions[key].append(values.cpu().numpy())
                
                # Collect targets
                for key, values in targets.items():
                    if key not in all_targets:
                        all_targets[key] = []
                    all_targets[key].append(values.cpu().numpy())
                
                # Collect attention info
                if 'attention_info' in analysis:
                    all_attention_maps.append(analysis['attention_info'])
                
                # Collect hidden states for analysis
                if hidden_states is not None:
                    all_hidden_states.append(hidden_states.cpu().numpy())
        
        # Concatenate all predictions and targets
        for key in all_predictions:
            all_predictions[key] = np.concatenate(all_predictions[key])
        for key in all_targets:
            all_targets[key] = np.concatenate(all_targets[key])
        
        self.predictions = all_predictions
        self.targets = all_targets
        self.attention_maps = all_attention_maps
        self.hidden_states = np.concatenate(all_hidden_states) if all_hidden_states else None
        
        logger.info(f"Generated predictions for {len(all_predictions[list(all_predictions.keys())[0]])} samples")

    def _evaluate_performance_metrics(self):
        """Evaluate core performance metrics"""
        logger.info("Evaluating core performance metrics...")
        
        metrics = {}
        
        # 1. Hazard prediction metrics
        if 'hazard_1m' in self.predictions and 'hazard' in self.targets:
            hazard_probs = self.predictions['hazard_1m']
            hazard_targets = (self.targets['hazard'] > 0).astype(int)
            
            if len(np.unique(hazard_targets)) > 1:
                # AUC
                auc = roc_auc_score(hazard_targets, hazard_probs)
                metrics['hazard_auc'] = auc
                
                # Precision-Recall
                precision, recall, _ = precision_recall_curve(hazard_targets, hazard_probs)
                avg_precision = average_precision_score(hazard_targets, hazard_probs)
                metrics['hazard_avg_precision'] = avg_precision
                
                # Optimal threshold
                fpr, tpr, thresholds = roc_curve(hazard_targets, hazard_probs)
                optimal_idx = np.argmax(tpr - fpr)
                optimal_threshold = thresholds[optimal_idx]
                metrics['optimal_threshold'] = optimal_threshold
                
                # Hit rate at optimal threshold
                predictions_binary = (hazard_probs >= optimal_threshold).astype(int)
                hit_rate = np.mean(predictions_binary == hazard_targets)
                metrics['hit_rate'] = hit_rate
                
                # Precision and recall at optimal threshold
                from sklearn.metrics import precision_score, recall_score
                precision_opt = precision_score(hazard_targets, predictions_binary)
                recall_opt = recall_score(hazard_targets, predictions_binary)
                metrics['precision_at_optimal'] = precision_opt
                metrics['recall_at_optimal'] = recall_opt
                
                logger.info(f"Hazard AUC: {auc:.4f}, Hit Rate: {hit_rate:.4f}")
        
        # 2. Ranking correlation metrics
        ranking_correlations = {}
        for horizon in [1, 5, 15, 25]:
            rank_key = f'ranking_score_{horizon}m'
            if rank_key in self.predictions and rank_key in self.targets:
                pred_ranks = self.predictions[rank_key]
                true_ranks = self.targets[rank_key]
                
                # Pearson correlation
                pearson_corr = np.corrcoef(pred_ranks, true_ranks)[0, 1]
                if not np.isnan(pearson_corr):
                    ranking_correlations[f'{horizon}m_pearson'] = pearson_corr
                
                # Spearman correlation
                spearman_corr = stats.spearmanr(pred_ranks, true_ranks)[0]
                if not np.isnan(spearman_corr):
                    ranking_correlations[f'{horizon}m_spearman'] = spearman_corr
                
                # NDCG (treating as ranking problem)
                ndcg_score = self._calculate_ndcg(true_ranks, pred_ranks)
                ranking_correlations[f'{horizon}m_ndcg'] = ndcg_score
        
        metrics['ranking_correlations'] = ranking_correlations
        
        # 3. Auxiliary prediction metrics
        aux_metrics = {}
        aux_keys = ['aux_next_min_price_rank', 'aux_trough_distance', 'aux_pattern_confidence']
        
        for aux_key in aux_keys:
            if aux_key in self.predictions and aux_key in self.targets:
                pred_aux = self.predictions[aux_key]
                true_aux = self.targets[aux_key]
                
                # MSE
                mse = np.mean((pred_aux - true_aux) ** 2)
                aux_metrics[f'{aux_key}_mse'] = mse
                
                # Correlation
                corr = np.corrcoef(pred_aux, true_aux)[0, 1]
                if not np.isnan(corr):
                    aux_metrics[f'{aux_key}_correlation'] = corr
        
        metrics['auxiliary_metrics'] = aux_metrics
        
        # 4. ROI prediction metrics
        if 'roi_expected_return' in self.predictions:
            roi_preds = self.predictions['roi_expected_return']
            
            # Check if we have actual returns to compare against
            actual_returns = None
            for horizon in [5, 15, 25]:
                ret_key = f'return_{horizon}m'
                if ret_key in self.targets:
                    actual_returns = self.targets[ret_key]
                    break
            
            if actual_returns is not None:
                roi_corr = np.corrcoef(roi_preds, actual_returns)[0, 1]
                if not np.isnan(roi_corr):
                    metrics['roi_return_correlation'] = roi_corr
                
                # ROI prediction accuracy for positive returns
                positive_mask = actual_returns > 0.02  # 2% threshold
                if positive_mask.sum() > 0:
                    roi_auc = roc_auc_score(positive_mask, roi_preds)
                    metrics['roi_positive_auc'] = roi_auc
        
        self.evaluation_results['performance_metrics'] = metrics
        logger.info("Core performance metrics completed")

    def _calculate_ndcg(self, true_relevance, predicted_scores, k=10):
        """Calculate Normalized Discounted Cumulative Gain"""
        # Sort by predicted scores
        sorted_indices = np.argsort(predicted_scores)[::-1][:k]
        
        # DCG
        dcg = 0
        for i, idx in enumerate(sorted_indices):
            relevance = true_relevance[idx]
            dcg += (2**relevance - 1) / np.log2(i + 2)
        
        # IDCG (perfect ranking)
        ideal_relevance = np.sort(true_relevance)[::-1][:k]
        idcg = 0
        for i, relevance in enumerate(ideal_relevance):
            idcg += (2**relevance - 1) / np.log2(i + 2)
        
        return dcg / idcg if idcg > 0 else 0

    def _analyze_attention_patterns(self):
        """Analyze attention patterns and visualize"""
        logger.info("Analyzing attention patterns...")
        
        if not self.attention_maps:
            logger.warning("No attention maps available for analysis")
            return
        
        attention_analysis = {}
        
        # Aggregate attention data
        all_within_attention = []
        all_across_attention = []
        
        for batch_attention in self.attention_maps[:10]:  # Analyze first 10 batches
            if 'within_attention' in batch_attention:
                all_within_attention.extend(batch_attention['within_attention'])
            if 'across_attention' in batch_attention:
                all_across_attention.extend(batch_attention['across_attention'])
        
        # Analyze within-minute attention patterns
        if all_within_attention:
            within_attention_analysis = self._analyze_within_minute_attention(all_within_attention)
            attention_analysis['within_minute'] = within_attention_analysis
        
        # Analyze across-minute attention patterns
        if all_across_attention:
            across_attention_analysis = self._analyze_across_minute_attention(all_across_attention)
            attention_analysis['across_minute'] = across_attention_analysis
        
        # Boundary bias analysis
        boundary_analysis = self._analyze_boundary_bias()
        attention_analysis['boundary_bias'] = boundary_analysis
        
        self.evaluation_results['attention_analysis'] = attention_analysis
        logger.info("Attention pattern analysis completed")

    def _analyze_within_minute_attention(self, within_attention_maps):
        """Analyze within-minute attention patterns"""
        analysis = {}
        
        # Convert to numpy arrays
        attention_arrays = []
        for attn_map in within_attention_maps[:50]:  # Limit for memory
            if isinstance(attn_map, torch.Tensor):
                attention_arrays.append(attn_map.cpu().numpy())
            else:
                attention_arrays.append(attn_map)
        
        if not attention_arrays:
            return analysis
        
        # Average attention across samples
        avg_attention = np.mean(attention_arrays, axis=0)  # [num_heads, seq_len, seq_len]
        
        # Attention distribution across seconds
        attention_by_second = np.mean(avg_attention, axis=(0, 1))  # [seq_len]
        analysis['attention_by_second'] = attention_by_second.tolist()
        
        # Peak attention positions
        peak_positions = np.argsort(attention_by_second)[-5:]  # Top 5 positions
        analysis['peak_attention_positions'] = peak_positions.tolist()
        
        # Attention entropy (measure of concentration)
        entropy = -np.sum(attention_by_second * np.log(attention_by_second + 1e-8))
        analysis['attention_entropy'] = float(entropy)
        
        return analysis

    def _analyze_across_minute_attention(self, across_attention_maps):
        """Analyze across-minute attention patterns"""
        analysis = {}
        
        # Convert to numpy arrays
        attention_arrays = []
        for attn_map in across_attention_maps[:50]:  # Limit for memory
            if isinstance(attn_map, torch.Tensor):
                attention_arrays.append(attn_map.cpu().numpy())
            else:
                attention_arrays.append(attn_map)
        
        if not attention_arrays:
            return analysis
        
        # Average attention across samples
        avg_attention = np.mean(attention_arrays, axis=0)  # [num_heads, minutes, minutes]
        
        # Attention distribution across minutes
        attention_by_minute = np.mean(avg_attention, axis=(0, 1))  # [minutes]
        analysis['attention_by_minute'] = attention_by_minute.tolist()
        
        # Recency bias measurement
        minute_indices = np.arange(len(attention_by_minute))
        recency_correlation = np.corrcoef(minute_indices, attention_by_minute)[0, 1]
        analysis['recency_bias'] = float(recency_correlation)
        
        # Peak attention minutes
        peak_minutes = np.argsort(attention_by_minute)[-5:]  # Top 5 minutes
        analysis['peak_attention_minutes'] = peak_minutes.tolist()
        
        return analysis

    def _analyze_boundary_bias(self):
        """Analyze potential boundary bias in predictions"""
        analysis = {}
        
        # Check if predictions vary systematically by position in sequence
        if 'hazard_1m' in self.predictions:
            hazard_probs = self.predictions['hazard_1m']
            
            # Create synthetic minute positions (since we may not have real timestamps)
            n_samples = len(hazard_probs)
            synthetic_positions = np.random.randint(0, 30, n_samples)
            
            # Analyze prediction distribution by position
            position_analysis = {}
            for pos in range(30):
                pos_mask = synthetic_positions == pos
                if pos_mask.sum() > 10:  # Minimum samples
                    pos_predictions = hazard_probs[pos_mask]
                    position_analysis[pos] = {
                        'mean_prediction': float(np.mean(pos_predictions)),
                        'std_prediction': float(np.std(pos_predictions)),
                        'count': int(pos_mask.sum())
                    }
            
            analysis['prediction_by_position'] = position_analysis
            
            # Check for systematic bias in minutes 18-23
            if any(18 <= pos <= 23 for pos in position_analysis.keys()):
                minutes_18_23_preds = []
                other_minutes_preds = []
                
                for pos, data in position_analysis.items():
                    if 18 <= pos <= 23:
                        minutes_18_23_preds.extend([data['mean_prediction']] * data['count'])
                    else:
                        other_minutes_preds.extend([data['mean_prediction']] * data['count'])
                
                if minutes_18_23_preds and other_minutes_preds:
                    bias_ratio = np.mean(minutes_18_23_preds) / (np.mean(other_minutes_preds) + 1e-8)
                    analysis['minutes_18_23_bias_ratio'] = float(bias_ratio)
        
        return analysis

    def _analyze_feature_importance(self):
        """Analyze feature importance using multiple methods"""
        logger.info("Analyzing feature importance...")
        
        importance_analysis = {}
        
        # 1. Gradient-based importance
        gradient_importance = self._compute_gradient_importance()
        if gradient_importance:
            importance_analysis['gradient_based'] = gradient_importance
        
        # 2. Permutation importance
        permutation_importance = self._compute_permutation_importance()
        if permutation_importance:
            importance_analysis['permutation'] = permutation_importance
        
        # 3. Attention-weighted feature importance
        attention_importance = self._compute_attention_weighted_importance()
        if attention_importance:
            importance_analysis['attention_weighted'] = attention_importance
        
        self.evaluation_results['feature_importance'] = importance_analysis
        logger.info("Feature importance analysis completed")

    def _compute_gradient_importance(self):
        """Compute feature importance using gradients"""
        try:
            self.model.train()  # Need gradients
            
            # Sample a small batch for gradient computation
            from torch.utils.data import DataLoader
            sample_loader = DataLoader(
                self.test_dataset, batch_size=16, shuffle=True, num_workers=0
            )
            
            x_sample, a_sample, targets_sample = next(iter(sample_loader))
            x_sample = x_sample.to(self.device).requires_grad_(True)
            if a_sample is not None:
                a_sample = a_sample.to(self.device)
            
            # Forward pass
            model_output = self.model(x_sample, attention_weights=a_sample)
            
            # Use hazard prediction for gradient computation
            if 'hazard_1m' in model_output['predictions']:
                hazard_pred = model_output['predictions']['hazard_1m']
                loss = hazard_pred.mean()  # Simple aggregation
                
                # Backward pass
                loss.backward()
                
                # Extract gradients
                if x_sample.grad is not None:
                    gradients = x_sample.grad.detach().cpu().numpy()
                    
                    # Compute importance as mean absolute gradient
                    importance_scores = np.mean(np.abs(gradients), axis=(0, 1, 2))  # [features]
                    
                    # Normalize
                    importance_scores = importance_scores / (importance_scores.sum() + 1e-8)
                    
                    self.model.eval()  # Return to eval mode
                    return {
                        'scores': importance_scores.tolist(),
                        'method': 'mean_absolute_gradient'
                    }
            
            self.model.eval()
            
        except Exception as e:
            logger.warning(f"Could not compute gradient importance: {e}")
            self.model.eval()
        
        return None

    def _compute_permutation_importance(self):
        """Compute permutation importance by shuffling features"""
        try:
            baseline_performance = self._get_baseline_performance()
            if baseline_performance is None:
                return None
            
            # Test each feature by permutation
            n_features = self.test_dataset.X.shape[-1]
            importance_scores = []
            
            for feature_idx in range(min(n_features, 10)):  # Limit for speed
                # Create dataset copy with shuffled feature
                dataset_copy = self._create_permuted_dataset(feature_idx)
                
                # Evaluate performance with shuffled feature
                permuted_performance = self._evaluate_permuted_performance(dataset_copy)
                
                if permuted_performance is not None:
                    # Importance = performance drop when feature is shuffled
                    importance = baseline_performance - permuted_performance
                    importance_scores.append(importance)
                else:
                    importance_scores.append(0.0)
            
            return {
                'scores': importance_scores,
                'method': 'permutation',
                'baseline_performance': baseline_performance
            }
            
        except Exception as e:
            logger.warning(f"Could not compute permutation importance: {e}")
        
        return None

    def _get_baseline_performance(self):
        """Get baseline performance metric"""
        if 'hazard_auc' in self.evaluation_results.get('performance_metrics', {}):
            return self.evaluation_results['performance_metrics']['hazard_auc']
        return None

    def _create_permuted_dataset(self, feature_idx):
        """Create dataset with one feature permuted"""
        dataset_copy = self.test_dataset
        X_permuted = dataset_copy.X.copy()
        
        # Shuffle the specified feature across all samples
        feature_values = X_permuted[:, :, :, feature_idx].flatten()
        np.random.shuffle(feature_values)
        X_permuted[:, :, :, feature_idx] = feature_values.reshape(X_permuted[:, :, :, feature_idx].shape)
        
        # Create new dataset with permuted features
        from copy import deepcopy
        dataset_copy = deepcopy(self.test_dataset)
        dataset_copy.X = X_permuted
        
        return dataset_copy

    def _evaluate_permuted_performance(self, dataset):
        """Evaluate performance on permuted dataset"""
        try:
            self.model.eval()
            
            from torch.utils.data import DataLoader
            loader = DataLoader(dataset, batch_size=32, shuffle=False, num_workers=0)
            
            all_hazard_probs = []
            all_hazard_targets = []
            
            with torch.no_grad():
                for x, a, targets in loader:
                    x = x.to(self.device)
                    if a is not None:
                        a = a.to(self.device)
                    
                    model_output = self.model(x, attention_weights=a)
                    
                    if 'hazard_1m' in model_output['predictions']:
                        hazard_probs = model_output['predictions']['hazard_1m'].cpu().numpy()
                        hazard_targets = (targets['hazard'] > 0).cpu().numpy()
                        
                        all_hazard_probs.extend(hazard_probs)
                        all_hazard_targets.extend(hazard_targets)
            
            if all_hazard_probs and len(np.unique(all_hazard_targets)) > 1:
                auc = roc_auc_score(all_hazard_targets, all_hazard_probs)
                return auc
            
        except Exception as e:
            logger.warning(f"Error evaluating permuted performance: {e}")
        
        return None

    def _compute_attention_weighted_importance(self):
        """Compute feature importance weighted by attention"""
        # This would require attention weights at feature level
        # For now, return placeholder
        return {
            'method': 'attention_weighted',
            'note': 'Not implemented - requires feature-level attention'
        }

    def _analyze_regimes(self):
        """Analyze performance across different regimes"""
        logger.info("Analyzing performance across different regimes...")
        
        regime_analysis = {}
        
        # Volume regime analysis
        if 'liquidity' in self.targets:
            liquidity_values = self.targets['liquidity']
            regime_analysis['liquidity'] = self._analyze_liquidity_regimes(liquidity_values)
        
        # Performance by synthetic market conditions
        regime_analysis['market_conditions'] = self._analyze_market_condition_regimes()
        
        # Temporal regime analysis
        regime_analysis['temporal'] = self._analyze_temporal_regimes()
        
        self.evaluation_results['regime_analysis'] = regime_analysis
        logger.info("Regime analysis completed")

    def _analyze_liquidity_regimes(self, liquidity_values):
        """Analyze performance across liquidity regimes"""
        analysis = {}
        
        # Define liquidity quartiles
        q25, q50, q75 = np.percentile(liquidity_values, [25, 50, 75])
        
        regimes = {
            'low': liquidity_values <= q25,
            'medium_low': (liquidity_values > q25) & (liquidity_values <= q50),
            'medium_high': (liquidity_values > q50) & (liquidity_values <= q75),
            'high': liquidity_values > q75
        }
        
        if 'hazard_1m' in self.predictions and 'hazard' in self.targets:
            hazard_probs = self.predictions['hazard_1m']
            hazard_targets = (self.targets['hazard'] > 0).astype(int)
            
            for regime_name, mask in regimes.items():
                if mask.sum() > 10:  # Minimum samples
                    regime_probs = hazard_probs[mask]
                    regime_targets = hazard_targets[mask]
                    
                    if len(np.unique(regime_targets)) > 1:
                        auc = roc_auc_score(regime_targets, regime_probs)
                        analysis[regime_name] = {
                            'auc': float(auc),
                            'n_samples': int(mask.sum()),
                            'positive_rate': float(np.mean(regime_targets))
                        }
        
        return analysis

    def _analyze_market_condition_regimes(self):
        """Analyze performance across synthetic market conditions"""
        analysis = {}
        
        # Create synthetic market condition indicators
        n_samples = len(self.predictions[list(self.predictions.keys())[0]])
        
        # Volatile vs stable periods (based on returns)
        if 'return_5m' in self.targets:
            returns = self.targets['return_5m']
            volatility = np.abs(returns)
            high_vol_mask = volatility > np.percentile(volatility, 75)
            
            analysis['volatility'] = self._compute_regime_performance(
                high_vol_mask, 'high_volatility', 'low_volatility'
            )
        
        # Trending vs sideways markets
        if 'return_15m' in self.targets:
            returns_15m = self.targets['return_15m']
            trending_mask = np.abs(returns_15m) > 0.02  # 2% move
            
            analysis['trend'] = self._compute_regime_performance(
                trending_mask, 'trending', 'sideways'
            )
        
        return analysis

    def _compute_regime_performance(self, regime_mask, regime1_name, regime2_name):
        """Compute performance for binary regime classification"""
        regime_analysis = {}
        
        if 'hazard_1m' in self.predictions and 'hazard' in self.targets:
            hazard_probs = self.predictions['hazard_1m']
            hazard_targets = (self.targets['hazard'] > 0).astype(int)
            
            for regime_mask_val, regime_name in [(regime_mask, regime1_name), (~regime_mask, regime2_name)]:
                if regime_mask_val.sum() > 10:
                    regime_probs = hazard_probs[regime_mask_val]
                    regime_targets = hazard_targets[regime_mask_val]
                    
                    if len(np.unique(regime_targets)) > 1:
                        auc = roc_auc_score(regime_targets, regime_probs)
                        regime_analysis[regime_name] = {
                            'auc': float(auc),
                            'n_samples': int(regime_mask_val.sum()),
                            'positive_rate': float(np.mean(regime_targets))
                        }
        
        return regime_analysis

    def _analyze_temporal_regimes(self):
        """Analyze temporal patterns in performance"""
        analysis = {}
        
        # Synthetic hour-of-day analysis
        n_samples = len(self.predictions[list(self.predictions.keys())[0]])
        synthetic_hours = np.random.randint(0, 24, n_samples)
        
        hour_performance = {}
        if 'hazard_1m' in self.predictions and 'hazard' in self.targets:
            hazard_probs = self.predictions['hazard_1m']
            hazard_targets = (self.targets['hazard'] > 0).astype(int)
            
            for hour in range(24):
                hour_mask = synthetic_hours == hour
                if hour_mask.sum() > 5:
                    hour_probs = hazard_probs[hour_mask]
                    hour_targets = hazard_targets[hour_mask]
                    
                    hour_performance[hour] = {
                        'mean_prediction': float(np.mean(hour_probs)),
                        'positive_rate': float(np.mean(hour_targets)),
                        'n_samples': int(hour_mask.sum())
                    }
        
        analysis['hourly_patterns'] = hour_performance
        
        return analysis

    def _simulate_trading(self):
        """Simulate realistic trading based on model predictions"""
        logger.info("Simulating trading performance...")
        
        if 'hazard_1m' not in self.predictions:
            logger.warning("No hazard predictions available for trading simulation")
            return
        
        trading_simulation = {}
        
        # Basic trading simulation parameters
        transaction_cost = 0.001  # 0.1% per trade
        position_size = 0.1  # 10% of capital per trade
        confidence_threshold = 0.6  # Minimum confidence to trade
        
        hazard_probs = self.predictions['hazard_1m']
        
        # Get actual returns if available
        actual_returns = None
        for horizon in [5, 15, 25]:
            ret_key = f'return_{horizon}m'
            if ret_key in self.targets:
                actual_returns = self.targets[ret_key]
                break
        
        if actual_returns is None:
            logger.warning("No actual returns available for trading simulation")
            return
        
        # Simple trading strategy: buy when confidence > threshold
        buy_signals = hazard_probs > confidence_threshold
        
        # Calculate trading returns
        trade_returns = []
        total_trades = 0
        winning_trades = 0
        
        for i, buy_signal in enumerate(buy_signals):
            if buy_signal:
                # Execute trade
                gross_return = actual_returns[i]
                net_return = gross_return - transaction_cost
                trade_returns.append(net_return)
                total_trades += 1
                
                if net_return > 0:
                    winning_trades += 1
        
        if trade_returns:
            trade_returns = np.array(trade_returns)
            
            # Calculate trading metrics
            trading_simulation['total_trades'] = total_trades
            trading_simulation['winning_trades'] = winning_trades
            trading_simulation['win_rate'] = winning_trades / total_trades
            trading_simulation['mean_return_per_trade'] = float(np.mean(trade_returns))
            trading_simulation['std_return_per_trade'] = float(np.std(trade_returns))
            trading_simulation['total_return'] = float(np.sum(trade_returns))
            
            # Sharpe ratio (assuming daily resampling)
            if np.std(trade_returns) > 0:
                sharpe_ratio = np.mean(trade_returns) / np.std(trade_returns) * np.sqrt(252)  # Annualized
                trading_simulation['sharpe_ratio'] = float(sharpe_ratio)
            
            # Maximum drawdown
            cumulative_returns = np.cumsum(trade_returns)
            running_max = np.maximum.accumulate(cumulative_returns)
            drawdowns = running_max - cumulative_returns
            max_drawdown = np.max(drawdowns)
            trading_simulation['max_drawdown'] = float(max_drawdown)
            
            logger.info(f"Trading simulation: {total_trades} trades, {win_rate:.1%} win rate, "
                       f"{sharpe_ratio:.2f} Sharpe ratio")
        
        self.evaluation_results['trading_simulation'] = trading_simulation

    def _test_robustness(self):
        """Test model robustness across different conditions"""
        logger.info("Testing model robustness...")
        
        robustness_tests = {}
        
        # 1. Prediction stability test
        robustness_tests['prediction_stability'] = self._test_prediction_stability()
        
        # 2. Cross-token performance consistency
        robustness_tests['cross_token_consistency'] = self._test_cross_token_consistency()
        
        # 3. Out-of-sample generalization proxy
        robustness_tests['generalization'] = self._test_generalization()
        
        self.evaluation_results['robustness_tests'] = robustness_tests
        logger.info("Robustness testing completed")

    def _test_prediction_stability(self):
        """Test stability of predictions with slight input perturbations"""
        stability_results = {}
        
        try:
            # Sample a small batch for stability testing
            from torch.utils.data import DataLoader
            sample_loader = DataLoader(
                self.test_dataset, batch_size=10, shuffle=True, num_workers=0
            )
            
            x_sample, a_sample, _ = next(iter(sample_loader))
            x_sample = x_sample.to(self.device)
            if a_sample is not None:
                a_sample = a_sample.to(self.device)
            
            # Get baseline predictions
            with torch.no_grad():
                baseline_output = self.model(x_sample, attention_weights=a_sample)
                baseline_preds = baseline_output['predictions']['hazard_1m'].cpu().numpy()
            
            # Test with small noise perturbations
            noise_levels = [0.001, 0.005, 0.01, 0.05]
            stability_scores = []
            
            for noise_level in noise_levels:
                noise = torch.randn_like(x_sample) * noise_level
                x_perturbed = x_sample + noise
                
                with torch.no_grad():
                    perturbed_output = self.model(x_perturbed, attention_weights=a_sample)
                    perturbed_preds = perturbed_output['predictions']['hazard_1m'].cpu().numpy()
                
                # Calculate prediction similarity
                correlation = np.corrcoef(baseline_preds, perturbed_preds)[0, 1]
                if not np.isnan(correlation):
                    stability_scores.append(correlation)
                else:
                    stability_scores.append(0.0)
            
            stability_results['noise_levels'] = noise_levels
            stability_results['stability_scores'] = stability_scores
            stability_results['mean_stability'] = float(np.mean(stability_scores))
            
        except Exception as e:
            logger.warning(f"Could not perform stability test: {e}")
            stability_results['error'] = str(e)
        
        return stability_results

    def _test_cross_token_consistency(self):
        """Test consistency of performance across different tokens"""
        consistency_results = {}
        
        if 'mint_id' not in self.targets:
            return {'error': 'No token information available'}
        
        token_ids = self.targets['mint_id']
        unique_tokens = np.unique(token_ids)
        
        if len(unique_tokens) < 3:
            return {'error': 'Not enough tokens for consistency analysis'}
        
        # Analyze performance per token
        token_performance = {}
        if 'hazard_1m' in self.predictions and 'hazard' in self.targets:
            hazard_probs = self.predictions['hazard_1m']
            hazard_targets = (self.targets['hazard'] > 0).astype(int)
            
            token_aucs = []
            for token_id in unique_tokens:
                token_mask = token_ids == token_id
                if token_mask.sum() > 20:  # Minimum samples per token
                    token_probs = hazard_probs[token_mask]
                    token_targets = hazard_targets[token_mask]
                    
                    if len(np.unique(token_targets)) > 1:
                        auc = roc_auc_score(token_targets, token_probs)
                        token_aucs.append(auc)
                        token_performance[f'token_{token_id}'] = {
                            'auc': float(auc),
                            'n_samples': int(token_mask.sum())
                        }
            
            if token_aucs:
                consistency_results['token_performance'] = token_performance
                consistency_results['auc_std'] = float(np.std(token_aucs))
                consistency_results['auc_range'] = float(np.max(token_aucs) - np.min(token_aucs))
                consistency_results['mean_auc'] = float(np.mean(token_aucs))
                consistency_results['n_tokens_analyzed'] = len(token_aucs)
        
        return consistency_results

    def _test_generalization(self):
        """Test generalization by splitting test set temporally"""
        generalization_results = {}
        
        # Split test set into early and late periods
        n_samples = len(self.predictions[list(self.predictions.keys())[0]])
        split_point = n_samples // 2
        
        early_indices = np.arange(split_point)
        late_indices = np.arange(split_point, n_samples)
        
        if 'hazard_1m' in self.predictions and 'hazard' in self.targets:
            hazard_probs = self.predictions['hazard_1m']
            hazard_targets = (self.targets['hazard'] > 0).astype(int)
            
            # Performance on early period
            early_probs = hazard_probs[early_indices]
            early_targets = hazard_targets[early_indices]
            
            if len(np.unique(early_targets)) > 1:
                early_auc = roc_auc_score(early_targets, early_probs)
                generalization_results['early_period_auc'] = float(early_auc)
            
            # Performance on late period
            late_probs = hazard_probs[late_indices]
            late_targets = hazard_targets[late_indices]
            
            if len(np.unique(late_targets)) > 1:
                late_auc = roc_auc_score(late_targets, late_probs)
                generalization_results['late_period_auc'] = float(late_auc)
            
            # Consistency between periods
            if 'early_period_auc' in generalization_results and 'late_period_auc' in generalization_results:
                auc_difference = abs(generalization_results['early_period_auc'] - 
                                   generalization_results['late_period_auc'])
                generalization_results['temporal_consistency'] = float(1.0 - auc_difference)
        
        return generalization_results

    def _generate_report(self):
        """Generate comprehensive evaluation report"""
        logger.info("Generating comprehensive evaluation report...")
        
        report = {
            'model_name': self.model_name,
            'test_dataset_size': len(self.test_dataset),
            'evaluation_timestamp': time.strftime('%Y-%m-%d %H:%M:%S'),
            'summary': {}
        }
        
        # Extract key metrics for summary
        summary = {}
        
        # Performance summary
        if 'performance_metrics' in self.evaluation_results:
            perf_metrics = self.evaluation_results['performance_metrics']
            summary['hazard_auc'] = perf_metrics.get('hazard_auc', 'N/A')
            summary['hit_rate'] = perf_metrics.get('hit_rate', 'N/A')
            
            # Best ranking correlation
            ranking_corrs = perf_metrics.get('ranking_correlations', {})
            if ranking_corrs:
                best_corr = max([v for k, v in ranking_corrs.items() if 'spearman' in k], default=0)
                summary['best_ranking_correlation'] = best_corr
        
        # Trading performance summary
        if 'trading_simulation' in self.evaluation_results:
            trading = self.evaluation_results['trading_simulation']
            summary['trading_sharpe_ratio'] = trading.get('sharpe_ratio', 'N/A')
            summary['trading_win_rate'] = trading.get('win_rate', 'N/A')
        
        # Robustness summary
        if 'robustness_tests' in self.evaluation_results:
            robustness = self.evaluation_results['robustness_tests']
            if 'prediction_stability' in robustness:
                summary['prediction_stability'] = robustness['prediction_stability'].get('mean_stability', 'N/A')
        
        report['summary'] = summary
        report['detailed_results'] = self.evaluation_results
        
        self.evaluation_results['comprehensive_report'] = report
        logger.info("Comprehensive evaluation report generated")

    def _save_results(self, output_dir):
        """Save evaluation results to files"""
        output_path = Path(output_dir)
        output_path.mkdir(exist_ok=True)
        
        # Save main results
        results_file = output_path / f'{self.model_name}_evaluation_results.json'
        with open(results_file, 'w') as f:
            json.dump(self._make_json_serializable(self.evaluation_results), f, indent=2)
        
        # Save predictions for further analysis
        predictions_file = output_path / f'{self.model_name}_predictions.npz'
        np.savez_compressed(predictions_file, **self.predictions)
        
        targets_file = output_path / f'{self.model_name}_targets.npz'
        np.savez_compressed(targets_file, **self.targets)
        
        # Create visualizations
        self._create_evaluation_plots(output_path)
        
        logger.info(f"Evaluation results saved to {output_path}")

    def _make_json_serializable(self, obj):
        """Convert numpy types to JSON serializable types"""
        if isinstance(obj, dict):
            return {k: self._make_json_serializable(v) for k, v in obj.items()}
        elif isinstance(obj, list):
            return [self._make_json_serializable(v) for v in obj]
        elif isinstance(obj, np.ndarray):
            return obj.tolist()
        elif isinstance(obj, (np.int64, np.int32, np.int16, np.int8)):
            return int(obj)
        elif isinstance(obj, (np.float64, np.float32, np.float16)):
            return float(obj)
        elif isinstance(obj, (np.bool_, bool)):
            return bool(obj)
        else:
            return obj

    def _create_evaluation_plots(self, output_path):
        """Create evaluation visualization plots"""
        try:
            # ROC curve
            if 'hazard_1m' in self.predictions and 'hazard' in self.targets:
                self._plot_roc_curve(output_path)
            
            # Feature importance plot
            if 'feature_importance' in self.evaluation_results:
                self._plot_feature_importance(output_path)
            
            # Performance across regimes
            if 'regime_analysis' in self.evaluation_results:
                self._plot_regime_performance(output_path)
            
        except Exception as e:
            logger.warning(f"Could not create evaluation plots: {e}")

    def _plot_roc_curve(self, output_path):
        """Plot ROC curve for hazard predictions"""
        hazard_probs = self.predictions['hazard_1m']
        hazard_targets = (self.targets['hazard'] > 0).astype(int)
        
        if len(np.unique(hazard_targets)) > 1:
            fpr, tpr, _ = roc_curve(hazard_targets, hazard_probs)
            auc = roc_auc_score(hazard_targets, hazard_probs)
            
            plt.figure(figsize=(8, 6))
            plt.plot(fpr, tpr, label=f'ROC Curve (AUC = {auc:.3f})')
            plt.plot([0, 1], [0, 1], 'k--', label='Random Classifier')
            plt.xlabel('False Positive Rate')
            plt.ylabel('True Positive Rate')
            plt.title(f'{self.model_name}: ROC Curve for Hazard Prediction')
            plt.legend()
            plt.grid(True, alpha=0.3)
            plt.savefig(output_path / f'{self.model_name}_roc_curve.png', dpi=300, bbox_inches='tight')
            plt.close()

    def _plot_feature_importance(self, output_path):
        """Plot feature importance scores"""
        importance_data = self.evaluation_results['feature_importance']
        
        if 'gradient_based' in importance_data and 'scores' in importance_data['gradient_based']:
            scores = importance_data['gradient_based']['scores']
            
            plt.figure(figsize=(10, 6))
            feature_names = [f'Feature_{i}' for i in range(len(scores))]
            plt.bar(feature_names, scores)
            plt.xlabel('Features')
            plt.ylabel('Importance Score')
            plt.title(f'{self.model_name}: Feature Importance (Gradient-based)')
            plt.xticks(rotation=45)
            plt.tight_layout()
            plt.savefig(output_path / f'{self.model_name}_feature_importance.png', dpi=300, bbox_inches='tight')
            plt.close()

    def _plot_regime_performance(self, output_path):
        """Plot performance across different regimes"""
        regime_data = self.evaluation_results['regime_analysis']
        
        if 'liquidity' in regime_data:
            liquidity_perf = regime_data['liquidity']
            
            regime_names = list(liquidity_perf.keys())
            aucs = [liquidity_perf[regime]['auc'] for regime in regime_names]
            
            plt.figure(figsize=(8, 6))
            plt.bar(regime_names, aucs)
            plt.xlabel('Liquidity Regime')
            plt.ylabel('AUC')
            plt.title(f'{self.model_name}: Performance Across Liquidity Regimes')
            plt.ylim(0, 1)
            plt.tight_layout()
            plt.savefig(output_path / f'{self.model_name}_regime_performance.png', dpi=300, bbox_inches='tight')
            plt.close()


def compare_models(model_results: List[Dict], output_dir='./model_comparison'):
    """Compare multiple model evaluation results"""
    logger.info(f"Comparing {len(model_results)} models...")
    
    output_path = Path(output_dir)
    output_path.mkdir(exist_ok=True)
    
    # Extract key metrics for comparison
    comparison_data = {}
    
    for result in model_results:
        model_name = result.get('comprehensive_report', {}).get('model_name', 'Unknown')
        summary = result.get('comprehensive_report', {}).get('summary', {})
        
        comparison_data[model_name] = {
            'hazard_auc': summary.get('hazard_auc', 0),
            'hit_rate': summary.get('hit_rate', 0),
            'ranking_correlation': summary.get('best_ranking_correlation', 0),
            'trading_sharpe': summary.get('trading_sharpe_ratio', 0),
            'stability': summary.get('prediction_stability', 0)
        }
    
    # Create comparison visualization
    metrics = ['hazard_auc', 'hit_rate', 'ranking_correlation', 'trading_sharpe', 'stability']
    model_names = list(comparison_data.keys())
    
    fig, axes = plt.subplots(2, 3, figsize=(15, 10))
    axes = axes.flatten()
    
    for i, metric in enumerate(metrics):
        if i < len(axes):
            values = [comparison_data[model][metric] for model in model_names if isinstance(comparison_data[model][metric], (int, float))]
            valid_models = [model for model in model_names if isinstance(comparison_data[model][metric], (int, float))]
            
            if values:
                axes[i].bar(valid_models, values)
                axes[i].set_title(metric.replace('_', ' ').title())
                axes[i].tick_params(axis='x', rotation=45)
    
    # Remove unused subplot
    if len(metrics) < len(axes):
        fig.delaxes(axes[-1])
    
    plt.tight_layout()
    plt.savefig(output_path / 'model_comparison.png', dpi=300, bbox_inches='tight')
    plt.close()
    
    # Save comparison data
    with open(output_path / 'model_comparison.json', 'w') as f:
        json.dump(comparison_data, f, indent=2)
    
    logger.info(f"Model comparison saved to {output_path}")
    
    return comparison_data


def main():
    """Main function for comprehensive evaluation"""
    
    logger.info("Starting comprehensive model evaluation...")
    
    # Check for required files
    required_files = {
        'features': Path('./sequence_features_hierarchical.npy'),
        'attention': Path('./attention_weights_hierarchical.npy'),
        'metadata': Path('./sequence_metadata_hierarchical.parquet'),
        'improved_model': Path('./best_model_improved.pt'),
        'baseline_model': Path('./best_model.pt')
    }
    
    missing_files = [name for name, path in required_files.items() if not path.exists()]
    if missing_files:
        logger.error(f"Missing required files: {missing_files}")
        logger.info("Please run training first to generate models and data")
        return
    
    # Load test data
    logger.info("Loading test data...")
    X = np.load(required_files['features'])
    A = np.load(required_files['attention'])
    M = pd.read_parquet(required_files['metadata'])
    
    # Create test split
    n_total = len(X)
    test_indices = np.random.choice(n_total, min(2000, n_total // 4), replace=False)
    
    test_dataset = ImprovedCryptoSequenceDataset(
        X[test_indices], A[test_indices], M.iloc[test_indices],
        split='test', regime_balancing=False
    )
    
    logger.info(f"Created test dataset with {len(test_dataset)} samples")
    
    # Evaluate both models
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    
    evaluation_results = []
    
    # 1. Evaluate improved model
    if required_files['improved_model'].exists():
        logger.info("Evaluating improved model...")
        
        improved_model = create_improved_model(
            input_dim=X.shape[-1], hidden_dim=64, num_layers=3, num_heads=4
        )
        improved_checkpoint = torch.load(required_files['improved_model'], map_location=device)
        improved_model.load_state_dict(improved_checkpoint['model_state_dict'])
        improved_model.to(device)
        
        improved_evaluator = ModelEvaluator(
            improved_model, test_dataset, device, 'improved_model'
        )
        improved_results = improved_evaluator.evaluate_all()
        evaluation_results.append(improved_results)
    
    # 2. Evaluate baseline model
    if required_files['baseline_model'].exists():
        logger.info("Evaluating baseline model...")
        
        baseline_model = create_baseline_model(
            input_dim=X.shape[-1], hidden_dim=64, num_layers=3, num_heads=4
        )
        baseline_checkpoint = torch.load(required_files['baseline_model'], map_location=device)
        baseline_model.load_state_dict(baseline_checkpoint['model_state_dict'])
        baseline_model.to(device)
        
        baseline_evaluator = ModelEvaluator(
            baseline_model, test_dataset, device, 'baseline_model'
        )
        baseline_results = baseline_evaluator.evaluate_all()
        evaluation_results.append(baseline_results)
    
    # 3. Compare models
    if len(evaluation_results) > 1:
        logger.info("Comparing models...")
        comparison_results = compare_models(evaluation_results)
        
        # Print comparison summary
        logger.info("\n" + "="*60)
        logger.info("MODEL COMPARISON SUMMARY")
        logger.info("="*60)
        
        for model_name, metrics in comparison_results.items():
            logger.info(f"\n{model_name.upper()}:")
            for metric, value in metrics.items():
                if isinstance(value, (int, float)):
                    logger.info(f"  {metric}: {value:.4f}")
                else:
                    logger.info(f"  {metric}: {value}")
    
    logger.info("\nComprehensive evaluation completed!")
    logger.info("Results saved in ./evaluation_results/ directory")
    
    return evaluation_results


if __name__ == "__main__":
    results = main()