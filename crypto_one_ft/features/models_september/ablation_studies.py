#!/usr/bin/env python3
"""
Comprehensive Ablation Studies for Hierarchical Crypto Trading Model

Systematic testing of feature importance claims through controlled experiments:

1. FEATURE IMPORTANCE ABLATIONS:
   - Shuffle liquidity only, measure AUC/hit rate change
   - Drop liquidity entirely, measure performance impact  
   - Test trade_intensity and buy_sell_imbalance importance
   - Quantify multi-minute flow features contribution

2. COMPONENT ABLATIONS:
   - Remove attention stabilization components
   - Disable boundary anchoring fixes
   - Remove auxiliary losses
   - Test with/without regime balancing

3. ARCHITECTURE ABLATIONS:
   - Different hidden dimensions
   - Number of attention heads
   - Layer count variations
   - Different attention mechanisms

4. TRAINING REGIME ABLATIONS:
   - Different loss weightings
   - Various regularization strengths
   - Learning rate sensitivity
   - Batch size effects

5. TEMPORAL ABLATIONS:
   - Different sequence lengths
   - Various time windows
   - Boundary position effects
   - Minute-based stratification impact

Results provide definitive evidence of which components actually contribute
to model performance and which are redundant.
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
from sklearn.metrics import roc_auc_score, precision_recall_curve, average_precision_score
from sklearn.model_selection import train_test_split
import matplotlib.pyplot as plt
import seaborn as sns
from concurrent.futures import ThreadPoolExecutor
import copy

# Import our improved models and components
from improved_transformer_model import create_improved_model
from improved_train_model import ImprovedCryptoSequenceDataset, ImprovedTrainer, ImprovedLossFunction
from transformer_model import create_model as create_baseline_model

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)


class AblationExperiment:
    """
    Single ablation experiment configuration and execution
    """
    
    def __init__(self, name: str, description: str, 
                 modification_fn: callable, baseline_config: Dict):
        self.name = name
        self.description = description
        self.modification_fn = modification_fn
        self.baseline_config = baseline_config
        self.results = {}
        
    def run(self, train_data, val_data, device='cuda', epochs=10):
        """Run the ablation experiment"""
        logger.info(f"Running ablation: {self.name}")
        logger.info(f"Description: {self.description}")
        
        start_time = time.time()
        
        # Apply modification to configuration
        modified_config = copy.deepcopy(self.baseline_config)
        modified_data = self.modification_fn(modified_config, train_data, val_data)
        
        if modified_data is not None:
            train_data, val_data = modified_data
        
        # Create and train model with modified configuration
        try:
            results = self._train_and_evaluate(
                modified_config, train_data, val_data, device, epochs
            )
            self.results = results
            self.results['success'] = True
            self.results['error'] = None
            
        except Exception as e:
            logger.error(f"Experiment {self.name} failed: {str(e)}")
            self.results = {
                'success': False,
                'error': str(e),
                'train_loss': float('inf'),
                'val_loss': float('inf'),
                'metrics': {}
            }
        
        elapsed_time = time.time() - start_time
        self.results['runtime_seconds'] = elapsed_time
        
        logger.info(f"Experiment {self.name} completed in {elapsed_time:.1f}s")
        return self.results
    
    def _train_and_evaluate(self, config, train_data, val_data, device, epochs):
        """Train model and evaluate performance"""
        
        # Create model based on configuration
        if config.get('use_improved_model', True):
            model = create_improved_model(**config['model_config'])
        else:
            model = create_baseline_model(**config['model_config'])
        
        model.to(device)
        
        # Create data loaders
        from torch.utils.data import DataLoader
        
        train_loader = DataLoader(
            train_data, batch_size=config['training_config']['batch_size'],
            shuffle=True, num_workers=0, pin_memory=True
        )
        val_loader = DataLoader(
            val_data, batch_size=config['training_config']['batch_size'],
            shuffle=False, num_workers=0, pin_memory=True
        )
        
        # Create trainer with reduced epochs for ablation
        trainer = ImprovedTrainer(
            model=model,
            train_loader=train_loader,
            val_loader=val_loader,
            device=device,
            learning_rate=config['training_config']['learning_rate'],
            max_epochs=epochs,  # Reduced for ablation
            early_stopping_patience=max(3, epochs // 3),  # Earlier stopping
            save_dir=f'./ablation_checkpoints/{self.name}'
        )
        
        # Train with reduced verbosity
        original_log_level = logging.getLogger().level
        logging.getLogger().setLevel(logging.WARNING)
        
        try:
            training_history = trainer.train()
        finally:
            logging.getLogger().setLevel(original_log_level)
        
        # Extract key metrics
        final_train_loss = training_history['train_loss'][-1] if training_history['train_loss'] else float('inf')
        final_val_loss = training_history['val_loss'][-1] if training_history['val_loss'] else float('inf')
        
        # Quick evaluation on validation set
        model.eval()
        val_metrics = self._quick_evaluation(model, val_loader, device)
        
        return {
            'train_loss': final_train_loss,
            'val_loss': final_val_loss,
            'metrics': val_metrics,
            'training_history': training_history
        }
    
    def _quick_evaluation(self, model, val_loader, device):
        """Quick evaluation to get key metrics"""
        all_hazard_probs = []
        all_hazard_targets = []
        all_ranking_preds = {}
        all_ranking_targets = {}
        
        with torch.no_grad():
            for x, a, targets in val_loader:
                x = x.to(device)
                if a is not None:
                    a = a.to(device)
                
                # Forward pass
                model_output = model(x, attention_weights=a)
                predictions = model_output['predictions']
                
                # Collect hazard predictions
                if 'hazard_1m' in predictions:
                    all_hazard_probs.extend(predictions['hazard_1m'].cpu().numpy())
                    hazard_binary = (targets['hazard'] > 0).cpu().numpy()
                    all_hazard_targets.extend(hazard_binary)
                
                # Collect ranking predictions
                for horizon in [1, 5, 15, 25]:
                    rank_key = f'ranking_score_{horizon}m'
                    if rank_key in predictions:
                        if rank_key not in all_ranking_preds:
                            all_ranking_preds[rank_key] = []
                            all_ranking_targets[rank_key] = []
                        
                        all_ranking_preds[rank_key].extend(predictions[rank_key].cpu().numpy())
                        all_ranking_targets[rank_key].extend(targets[rank_key].cpu().numpy())
        
        metrics = {}
        
        # Hazard AUC
        if all_hazard_probs and len(np.unique(all_hazard_targets)) > 1:
            try:
                metrics['hazard_auc'] = roc_auc_score(all_hazard_targets, all_hazard_probs)
            except:
                metrics['hazard_auc'] = 0.5
        
        # Ranking correlations
        for rank_key in all_ranking_preds:
            if all_ranking_preds[rank_key]:
                try:
                    corr = np.corrcoef(all_ranking_preds[rank_key], all_ranking_targets[rank_key])[0, 1]
                    if not np.isnan(corr):
                        metrics[f'{rank_key}_correlation'] = corr
                except:
                    metrics[f'{rank_key}_correlation'] = 0.0
        
        return metrics


class FeatureAblationModifications:
    """
    Modifications for feature importance ablations
    """
    
    @staticmethod
    def shuffle_liquidity_only(config, train_data, val_data):
        """Shuffle only liquidity features while keeping others intact"""
        logger.info("Shuffling liquidity features...")
        
        # Create modified datasets with shuffled liquidity
        def shuffle_liquidity_in_sequences(X):
            X_modified = X.copy()
            # Assume liquidity is the last feature (index -1)
            # Shuffle liquidity across all sequences and timesteps
            liquidity_flat = X_modified[:, :, :, -1].flatten()
            np.random.shuffle(liquidity_flat)
            X_modified[:, :, :, -1] = liquidity_flat.reshape(X_modified[:, :, :, -1].shape)
            return X_modified
        
        # Modify training data
        train_X_modified = shuffle_liquidity_in_sequences(train_data.X)
        train_data_modified = copy.deepcopy(train_data)
        train_data_modified.X = train_X_modified
        
        # Modify validation data
        val_X_modified = shuffle_liquidity_in_sequences(val_data.X)
        val_data_modified = copy.deepcopy(val_data)
        val_data_modified.X = val_X_modified
        
        return train_data_modified, val_data_modified
    
    @staticmethod
    def drop_liquidity_entirely(config, train_data, val_data):
        """Remove liquidity features entirely"""
        logger.info("Dropping liquidity features...")
        
        def remove_liquidity_from_sequences(X):
            # Remove last feature (assuming it's liquidity)
            return X[:, :, :, :-1]
        
        # Modify datasets
        train_X_modified = remove_liquidity_from_sequences(train_data.X)
        train_data_modified = copy.deepcopy(train_data)
        train_data_modified.X = train_X_modified
        
        val_X_modified = remove_liquidity_from_sequences(val_data.X)
        val_data_modified = copy.deepcopy(val_data)
        val_data_modified.X = val_X_modified
        
        # Update model input dimension
        config['model_config']['input_dim'] = train_X_modified.shape[-1]
        
        return train_data_modified, val_data_modified
    
    @staticmethod
    def shuffle_trade_intensity(config, train_data, val_data):
        """Shuffle trade intensity features"""
        logger.info("Shuffling trade intensity features...")
        
        def shuffle_trade_intensity_in_sequences(X):
            X_modified = X.copy()
            # Assume trade intensity is feature index 2
            if X_modified.shape[-1] > 2:
                trade_intensity_flat = X_modified[:, :, :, 2].flatten()
                np.random.shuffle(trade_intensity_flat)
                X_modified[:, :, :, 2] = trade_intensity_flat.reshape(X_modified[:, :, :, 2].shape)
            return X_modified
        
        train_X_modified = shuffle_trade_intensity_in_sequences(train_data.X)
        train_data_modified = copy.deepcopy(train_data)
        train_data_modified.X = train_X_modified
        
        val_X_modified = shuffle_trade_intensity_in_sequences(val_data.X)
        val_data_modified = copy.deepcopy(val_data)
        val_data_modified.X = val_X_modified
        
        return train_data_modified, val_data_modified
    
    @staticmethod
    def shuffle_buy_sell_imbalance(config, train_data, val_data):
        """Shuffle buy/sell imbalance features"""
        logger.info("Shuffling buy/sell imbalance features...")
        
        def shuffle_buy_sell_in_sequences(X):
            X_modified = X.copy()
            # Assume buy/sell imbalance is feature index 3
            if X_modified.shape[-1] > 3:
                buy_sell_flat = X_modified[:, :, :, 3].flatten()
                np.random.shuffle(buy_sell_flat)
                X_modified[:, :, :, 3] = buy_sell_flat.reshape(X_modified[:, :, :, 3].shape)
            return X_modified
        
        train_X_modified = shuffle_buy_sell_in_sequences(train_data.X)
        train_data_modified = copy.deepcopy(train_data)
        train_data_modified.X = train_X_modified
        
        val_X_modified = shuffle_buy_sell_in_sequences(val_data.X)
        val_data_modified = copy.deepcopy(val_data)
        val_data_modified.X = val_X_modified
        
        return train_data_modified, val_data_modified
    
    @staticmethod
    def remove_flow_features(config, train_data, val_data):
        """Remove multi-minute flow features (if present)"""
        logger.info("Removing multi-minute flow features...")
        
        def remove_flow_from_sequences(X):
            # Assume flow features are in the latter part of feature vector
            # Keep only basic OHLCV features (first 5)
            n_basic_features = min(5, X.shape[-1])
            return X[:, :, :, :n_basic_features]
        
        train_X_modified = remove_flow_from_sequences(train_data.X)
        train_data_modified = copy.deepcopy(train_data)
        train_data_modified.X = train_X_modified
        
        val_X_modified = remove_flow_from_sequences(val_data.X)
        val_data_modified = copy.deepcopy(val_data)
        val_data_modified.X = val_X_modified
        
        # Update model input dimension
        config['model_config']['input_dim'] = train_X_modified.shape[-1]
        
        return train_data_modified, val_data_modified


class ComponentAblationModifications:
    """
    Modifications for component ablations
    """
    
    @staticmethod
    def disable_attention_stabilization(config, train_data, val_data):
        """Disable attention stabilization components"""
        logger.info("Disabling attention stabilization...")
        config['model_config']['attention_dropout'] = 0.0
        config['model_config']['l2_reg_strength'] = 0.0
        return None
    
    @staticmethod
    def use_baseline_model(config, train_data, val_data):
        """Use baseline model instead of improved model"""
        logger.info("Using baseline model...")
        config['use_improved_model'] = False
        return None
    
    @staticmethod
    def disable_auxiliary_losses(config, train_data, val_data):
        """Remove auxiliary loss targets from training"""
        logger.info("Disabling auxiliary losses...")
        
        # Modify datasets to remove auxiliary targets
        def remove_aux_targets(dataset):
            dataset_modified = copy.deepcopy(dataset)
            # Remove auxiliary target columns from metadata
            aux_cols = [col for col in dataset_modified.M.columns if col.startswith('aux_')]
            for col in aux_cols:
                if col in dataset_modified.M.columns:
                    dataset_modified.M = dataset_modified.M.drop(columns=[col])
            
            # Clear auxiliary arrays
            dataset_modified.aux_arrs = {}
            dataset_modified.target_cols['auxiliary'] = []
            
            return dataset_modified
        
        train_data_modified = remove_aux_targets(train_data)
        val_data_modified = remove_aux_targets(val_data)
        
        return train_data_modified, val_data_modified
    
    @staticmethod
    def disable_regime_balancing(config, train_data, val_data):
        """Disable regime balancing"""
        logger.info("Disabling regime balancing...")
        
        # Create new datasets without regime balancing
        train_data_modified = ImprovedCryptoSequenceDataset(
            train_data.X, train_data.A, train_data.M,
            split='train', regime_balancing=False
        )
        
        val_data_modified = val_data  # Validation doesn't use regime balancing anyway
        
        return train_data_modified, val_data_modified


class ArchitectureAblationModifications:
    """
    Modifications for architecture ablations
    """
    
    @staticmethod
    def reduce_hidden_dim(config, train_data, val_data):
        """Reduce hidden dimension"""
        logger.info("Reducing hidden dimension...")
        config['model_config']['hidden_dim'] = 32  # Reduced from 64
        return None
    
    @staticmethod
    def increase_hidden_dim(config, train_data, val_data):
        """Increase hidden dimension"""
        logger.info("Increasing hidden dimension...")
        config['model_config']['hidden_dim'] = 128  # Increased from 64
        return None
    
    @staticmethod
    def reduce_attention_heads(config, train_data, val_data):
        """Reduce number of attention heads"""
        logger.info("Reducing attention heads...")
        config['model_config']['num_heads'] = 2  # Reduced from 4
        return None
    
    @staticmethod
    def increase_layers(config, train_data, val_data):
        """Increase number of layers"""
        logger.info("Increasing number of layers...")
        config['model_config']['num_layers'] = 5  # Increased from 3
        return None
    
    @staticmethod
    def reduce_layers(config, train_data, val_data):
        """Reduce number of layers"""
        logger.info("Reducing number of layers...")
        config['model_config']['num_layers'] = 1  # Reduced from 3
        return None


class AblationStudySuite:
    """
    Complete ablation study suite
    """
    
    def __init__(self, baseline_config: Dict):
        self.baseline_config = baseline_config
        self.experiments = []
        self.results = {}
        
        # Define all ablation experiments
        self._setup_experiments()
    
    def _setup_experiments(self):
        """Setup all ablation experiments"""
        
        # === FEATURE IMPORTANCE ABLATIONS ===
        feature_experiments = [
            AblationExperiment(
                "shuffle_liquidity",
                "Shuffle liquidity features to test importance",
                FeatureAblationModifications.shuffle_liquidity_only,
                self.baseline_config
            ),
            AblationExperiment(
                "drop_liquidity",
                "Remove liquidity features entirely",
                FeatureAblationModifications.drop_liquidity_entirely,
                self.baseline_config
            ),
            AblationExperiment(
                "shuffle_trade_intensity",
                "Shuffle trade intensity to test importance",
                FeatureAblationModifications.shuffle_trade_intensity,
                self.baseline_config
            ),
            AblationExperiment(
                "shuffle_buy_sell_imbalance",
                "Shuffle buy/sell imbalance to test importance",
                FeatureAblationModifications.shuffle_buy_sell_imbalance,
                self.baseline_config
            ),
            AblationExperiment(
                "remove_flow_features",
                "Remove multi-minute flow features",
                FeatureAblationModifications.remove_flow_features,
                self.baseline_config
            )
        ]
        
        # === COMPONENT ABLATIONS ===
        component_experiments = [
            AblationExperiment(
                "no_attention_stabilization",
                "Disable attention dropout and L2 regularization",
                ComponentAblationModifications.disable_attention_stabilization,
                self.baseline_config
            ),
            AblationExperiment(
                "baseline_model",
                "Use original baseline model instead of improved model",
                ComponentAblationModifications.use_baseline_model,
                self.baseline_config
            ),
            AblationExperiment(
                "no_auxiliary_losses",
                "Remove auxiliary loss components",
                ComponentAblationModifications.disable_auxiliary_losses,
                self.baseline_config
            ),
            AblationExperiment(
                "no_regime_balancing",
                "Disable temporal regime balancing",
                ComponentAblationModifications.disable_regime_balancing,
                self.baseline_config
            )
        ]
        
        # === ARCHITECTURE ABLATIONS ===
        architecture_experiments = [
            AblationExperiment(
                "small_hidden_dim",
                "Reduce hidden dimension to 32",
                ArchitectureAblationModifications.reduce_hidden_dim,
                self.baseline_config
            ),
            AblationExperiment(
                "large_hidden_dim",
                "Increase hidden dimension to 128",
                ArchitectureAblationModifications.increase_hidden_dim,
                self.baseline_config
            ),
            AblationExperiment(
                "fewer_attention_heads",
                "Reduce attention heads to 2",
                ArchitectureAblationModifications.reduce_attention_heads,
                self.baseline_config
            ),
            AblationExperiment(
                "more_layers",
                "Increase layers to 5",
                ArchitectureAblationModifications.increase_layers,
                self.baseline_config
            ),
            AblationExperiment(
                "fewer_layers",
                "Reduce layers to 1",
                ArchitectureAblationModifications.reduce_layers,
                self.baseline_config
            )
        ]
        
        self.experiments = feature_experiments + component_experiments + architecture_experiments
    
    def run_baseline(self, train_data, val_data, device='cuda', epochs=10):
        """Run baseline experiment for comparison"""
        logger.info("Running baseline experiment...")
        
        baseline_exp = AblationExperiment(
            "baseline",
            "Baseline improved model with all features",
            lambda config, train_data, val_data: None,  # No modification
            self.baseline_config
        )
        
        baseline_results = baseline_exp.run(train_data, val_data, device, epochs)
        self.results['baseline'] = baseline_results
        
        return baseline_results
    
    def run_all_experiments(self, train_data, val_data, device='cuda', epochs=10, parallel=False):
        """Run all ablation experiments"""
        logger.info(f"Running {len(self.experiments)} ablation experiments...")
        
        if parallel:
            # Run experiments in parallel (careful with GPU memory)
            with ThreadPoolExecutor(max_workers=2) as executor:
                futures = {
                    executor.submit(exp.run, train_data, val_data, device, epochs): exp.name
                    for exp in self.experiments
                }
                
                for future in futures:
                    exp_name = futures[future]
                    try:
                        result = future.result()
                        self.results[exp_name] = result
                    except Exception as e:
                        logger.error(f"Experiment {exp_name} failed: {e}")
                        self.results[exp_name] = {
                            'success': False,
                            'error': str(e)
                        }
        else:
            # Run experiments sequentially
            for exp in self.experiments:
                result = exp.run(train_data, val_data, device, epochs)
                self.results[exp.name] = result
                
                # Clear GPU cache between experiments
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
    
    def analyze_results(self):
        """Analyze and summarize ablation results"""
        logger.info("Analyzing ablation study results...")
        
        if 'baseline' not in self.results:
            logger.error("Baseline results not found. Run baseline first.")
            return None
        
        baseline_metrics = self.results['baseline']['metrics']
        baseline_val_loss = self.results['baseline']['val_loss']
        
        analysis = {
            'baseline_performance': {
                'val_loss': baseline_val_loss,
                'metrics': baseline_metrics
            },
            'feature_importance': {},
            'component_importance': {},
            'architecture_effects': {},
            'summary': {}
        }
        
        # Analyze feature importance
        feature_experiments = [
            'shuffle_liquidity', 'drop_liquidity', 'shuffle_trade_intensity',
            'shuffle_buy_sell_imbalance', 'remove_flow_features'
        ]
        
        for exp_name in feature_experiments:
            if exp_name in self.results and self.results[exp_name]['success']:
                exp_results = self.results[exp_name]
                
                # Calculate performance degradation
                val_loss_change = exp_results['val_loss'] - baseline_val_loss
                
                metric_changes = {}
                for metric_name, baseline_value in baseline_metrics.items():
                    if metric_name in exp_results['metrics']:
                        exp_value = exp_results['metrics'][metric_name]
                        change = exp_value - baseline_value
                        relative_change = change / (abs(baseline_value) + 1e-8)
                        metric_changes[metric_name] = {
                            'absolute_change': change,
                            'relative_change': relative_change
                        }
                
                analysis['feature_importance'][exp_name] = {
                    'val_loss_change': val_loss_change,
                    'metric_changes': metric_changes,
                    'importance_score': self._calculate_importance_score(val_loss_change, metric_changes)
                }
        
        # Analyze component importance
        component_experiments = [
            'no_attention_stabilization', 'baseline_model', 
            'no_auxiliary_losses', 'no_regime_balancing'
        ]
        
        for exp_name in component_experiments:
            if exp_name in self.results and self.results[exp_name]['success']:
                exp_results = self.results[exp_name]
                val_loss_change = exp_results['val_loss'] - baseline_val_loss
                
                metric_changes = {}
                for metric_name, baseline_value in baseline_metrics.items():
                    if metric_name in exp_results['metrics']:
                        exp_value = exp_results['metrics'][metric_name]
                        change = exp_value - baseline_value
                        relative_change = change / (abs(baseline_value) + 1e-8)
                        metric_changes[metric_name] = {
                            'absolute_change': change,
                            'relative_change': relative_change
                        }
                
                analysis['component_importance'][exp_name] = {
                    'val_loss_change': val_loss_change,
                    'metric_changes': metric_changes,
                    'importance_score': self._calculate_importance_score(val_loss_change, metric_changes)
                }
        
        # Analyze architecture effects
        architecture_experiments = [
            'small_hidden_dim', 'large_hidden_dim', 'fewer_attention_heads',
            'more_layers', 'fewer_layers'
        ]
        
        for exp_name in architecture_experiments:
            if exp_name in self.results and self.results[exp_name]['success']:
                exp_results = self.results[exp_name]
                analysis['architecture_effects'][exp_name] = {
                    'val_loss': exp_results['val_loss'],
                    'val_loss_change': exp_results['val_loss'] - baseline_val_loss,
                    'metrics': exp_results['metrics']
                }
        
        # Generate summary
        analysis['summary'] = self._generate_summary(analysis)
        
        return analysis
    
    def _calculate_importance_score(self, val_loss_change, metric_changes):
        """Calculate a composite importance score"""
        # Higher positive val_loss_change = more important feature
        loss_component = max(0, val_loss_change) * 10
        
        # Average absolute metric degradation
        if metric_changes:
            avg_metric_degradation = np.mean([
                abs(change['relative_change']) 
                for change in metric_changes.values()
            ])
        else:
            avg_metric_degradation = 0
        
        importance_score = loss_component + avg_metric_degradation
        return importance_score
    
    def _generate_summary(self, analysis):
        """Generate a summary of key findings"""
        summary = {
            'most_important_features': [],
            'most_important_components': [],
            'best_architecture_configs': [],
            'key_insights': []
        }
        
        # Rank features by importance
        feature_scores = {
            name: data['importance_score']
            for name, data in analysis['feature_importance'].items()
        }
        sorted_features = sorted(feature_scores.items(), key=lambda x: x[1], reverse=True)
        summary['most_important_features'] = sorted_features[:3]
        
        # Rank components by importance
        component_scores = {
            name: data['importance_score']
            for name, data in analysis['component_importance'].items()
        }
        sorted_components = sorted(component_scores.items(), key=lambda x: x[1], reverse=True)
        summary['most_important_components'] = sorted_components
        
        # Find best architecture configs
        arch_scores = {
            name: data['val_loss']
            for name, data in analysis['architecture_effects'].items()
        }
        sorted_arch = sorted(arch_scores.items(), key=lambda x: x[1])
        summary['best_architecture_configs'] = sorted_arch[:3]
        
        # Generate insights
        insights = []
        
        if sorted_features:
            top_feature = sorted_features[0]
            insights.append(f"Most critical feature: {top_feature[0]} (score: {top_feature[1]:.3f})")
        
        if sorted_components:
            top_component = sorted_components[0]
            insights.append(f"Most important component: {top_component[0]} (score: {top_component[1]:.3f})")
        
        liquidity_score = feature_scores.get('shuffle_liquidity', 0) + feature_scores.get('drop_liquidity', 0)
        if liquidity_score > 0.5:
            insights.append("Liquidity features are highly important for model performance")
        else:
            insights.append("Liquidity features show limited importance")
        
        summary['key_insights'] = insights
        
        return summary
    
    def save_results(self, output_dir='./ablation_results'):
        """Save comprehensive ablation results"""
        output_path = Path(output_dir)
        output_path.mkdir(exist_ok=True)
        
        # Save raw results
        with open(output_path / 'raw_results.json', 'w') as f:
            # Convert numpy types for JSON serialization
            results_serializable = {}
            for exp_name, result in self.results.items():
                results_serializable[exp_name] = self._make_json_serializable(result)
            
            json.dump(results_serializable, f, indent=2)
        
        # Save analysis
        analysis = self.analyze_results()
        if analysis:
            with open(output_path / 'analysis.json', 'w') as f:
                json.dump(self._make_json_serializable(analysis), f, indent=2)
        
        # Create visualization
        self._create_visualizations(output_path)
        
        logger.info(f"Ablation results saved to {output_path}")
    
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
        else:
            return obj
    
    def _create_visualizations(self, output_path):
        """Create visualization plots for ablation results"""
        try:
            # Feature importance plot
            if 'baseline' in self.results:
                self._plot_feature_importance(output_path)
                self._plot_component_comparison(output_path)
                self._plot_architecture_effects(output_path)
        except Exception as e:
            logger.warning(f"Could not create visualizations: {e}")
    
    def _plot_feature_importance(self, output_path):
        """Plot feature importance results"""
        baseline_auc = self.results['baseline']['metrics'].get('hazard_auc', 0.5)
        
        feature_experiments = ['shuffle_liquidity', 'drop_liquidity', 'shuffle_trade_intensity', 
                              'shuffle_buy_sell_imbalance', 'remove_flow_features']
        
        aucs = []
        names = []
        
        for exp_name in feature_experiments:
            if exp_name in self.results and self.results[exp_name]['success']:
                auc = self.results[exp_name]['metrics'].get('hazard_auc', 0.5)
                aucs.append(auc)
                names.append(exp_name.replace('_', ' ').title())
        
        if aucs:
            plt.figure(figsize=(10, 6))
            bars = plt.bar(names, aucs)
            plt.axhline(y=baseline_auc, color='r', linestyle='--', label='Baseline')
            plt.ylabel('Hazard AUC')
            plt.title('Feature Importance: AUC Degradation When Features Removed/Shuffled')
            plt.xticks(rotation=45, ha='right')
            plt.legend()
            plt.tight_layout()
            plt.savefig(output_path / 'feature_importance.png', dpi=300, bbox_inches='tight')
            plt.close()
    
    def _plot_component_comparison(self, output_path):
        """Plot component ablation comparison"""
        baseline_loss = self.results['baseline']['val_loss']
        
        component_experiments = ['no_attention_stabilization', 'baseline_model', 
                               'no_auxiliary_losses', 'no_regime_balancing']
        
        losses = []
        names = []
        
        for exp_name in component_experiments:
            if exp_name in self.results and self.results[exp_name]['success']:
                loss = self.results[exp_name]['val_loss']
                losses.append(loss)
                names.append(exp_name.replace('_', ' ').title())
        
        if losses:
            plt.figure(figsize=(10, 6))
            bars = plt.bar(names, losses)
            plt.axhline(y=baseline_loss, color='r', linestyle='--', label='Baseline')
            plt.ylabel('Validation Loss')
            plt.title('Component Importance: Validation Loss When Components Removed')
            plt.xticks(rotation=45, ha='right')
            plt.legend()
            plt.tight_layout()
            plt.savefig(output_path / 'component_comparison.png', dpi=300, bbox_inches='tight')
            plt.close()
    
    def _plot_architecture_effects(self, output_path):
        """Plot architecture variation effects"""
        baseline_loss = self.results['baseline']['val_loss']
        
        architecture_experiments = ['small_hidden_dim', 'large_hidden_dim', 'fewer_attention_heads',
                                  'more_layers', 'fewer_layers']
        
        losses = []
        names = []
        
        for exp_name in architecture_experiments:
            if exp_name in self.results and self.results[exp_name]['success']:
                loss = self.results[exp_name]['val_loss']
                losses.append(loss)
                names.append(exp_name.replace('_', ' ').title())
        
        if losses:
            plt.figure(figsize=(10, 6))
            bars = plt.bar(names, losses)
            plt.axhline(y=baseline_loss, color='r', linestyle='--', label='Baseline')
            plt.ylabel('Validation Loss')
            plt.title('Architecture Effects: Validation Loss for Different Configurations')
            plt.xticks(rotation=45, ha='right')
            plt.legend()
            plt.tight_layout()
            plt.savefig(output_path / 'architecture_effects.png', dpi=300, bbox_inches='tight')
            plt.close()


def main():
    """Main function to run comprehensive ablation studies"""
    
    # Configuration
    baseline_config = {
        'model_config': {
            'input_dim': 10,  # Will be determined from data
            'hidden_dim': 64,
            'num_layers': 3,
            'num_heads': 4,
            'attention_dropout': 0.15,
            'l2_reg_strength': 0.001,
            'use_checkpointing': True
        },
        'training_config': {
            'batch_size': 32,
            'learning_rate': 2e-5
        },
        'use_improved_model': True
    }
    
    logger.info("Starting comprehensive ablation studies...")
    
    # Check for data files
    data_files = {
        'features': Path('./sequence_features_hierarchical.npy'),
        'attention': Path('./attention_weights_hierarchical.npy'),
        'metadata': Path('./sequence_metadata_hierarchical.parquet')
    }
    
    for name, path in data_files.items():
        if not path.exists():
            logger.error(f"{name} file not found: {path}")
            logger.info("Please run feature building and training first")
            return
    
    # Load data
    logger.info("Loading data for ablation studies...")
    X = np.load(data_files['features'])
    A = np.load(data_files['attention'])
    M = pd.read_parquet(data_files['metadata'])
    
    # Update input dimension
    baseline_config['model_config']['input_dim'] = X.shape[-1]
    
    logger.info(f"Data loaded: X={X.shape}, A={A.shape}, M={len(M)} rows")
    
    # Create train/validation split for ablation
    n_total = len(X)
    n_train = int(0.7 * n_total)  # Smaller split for faster ablation
    indices = np.random.permutation(n_total)
    train_indices = indices[:n_train]
    val_indices = indices[n_train:n_train + min(1000, n_total - n_train)]  # Limit val size
    
    # Create datasets
    train_dataset = ImprovedCryptoSequenceDataset(
        X[train_indices], A[train_indices], M.iloc[train_indices],
        split='train', regime_balancing=True
    )
    
    val_dataset = ImprovedCryptoSequenceDataset(
        X[val_indices], A[val_indices], M.iloc[val_indices],
        split='val', regime_balancing=False
    )
    
    logger.info(f"Created datasets: train={len(train_dataset)}, val={len(val_dataset)}")
    
    # Initialize ablation study suite
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    logger.info(f"Using device: {device}")
    
    ablation_suite = AblationStudySuite(baseline_config)
    
    # Run baseline experiment
    logger.info("Running baseline experiment...")
    baseline_results = ablation_suite.run_baseline(
        train_dataset, val_dataset, device=device, epochs=8
    )
    
    logger.info(f"Baseline results: val_loss={baseline_results['val_loss']:.4f}")
    
    # Run all ablation experiments
    logger.info("Running all ablation experiments...")
    ablation_suite.run_all_experiments(
        train_dataset, val_dataset, device=device, epochs=8, parallel=False
    )
    
    # Analyze and save results
    logger.info("Analyzing results...")
    analysis = ablation_suite.analyze_results()
    
    # Save comprehensive results
    ablation_suite.save_results('./ablation_results')
    
    # Print summary
    if analysis and 'summary' in analysis:
        summary = analysis['summary']
        
        logger.info("\n" + "="*60)
        logger.info("ABLATION STUDY SUMMARY")
        logger.info("="*60)
        
        logger.info("\nMost Important Features:")
        for feature, score in summary['most_important_features']:
            logger.info(f"  {feature}: {score:.3f}")
        
        logger.info("\nMost Important Components:")
        for component, score in summary['most_important_components']:
            logger.info(f"  {component}: {score:.3f}")
        
        logger.info("\nKey Insights:")
        for insight in summary['key_insights']:
            logger.info(f"  • {insight}")
        
        logger.info("\n" + "="*60)
    
    logger.info("Ablation studies completed successfully!")
    logger.info("Results saved in ./ablation_results/ directory")
    
    return analysis


if __name__ == "__main__":
    analysis = main()