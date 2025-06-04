#!/usr/bin/env python3
"""
Model Overfitting Diagnosis and Testing Script

This script performs comprehensive testing to identify and resolve overfitting issues:
1. Analyzes training data distribution and quality
2. Tests model performance on validation vs training data
3. Fetches fresh data from Helius API for out-of-sample testing
4. Identifies potential data leakage and feature issues
5. Provides solutions for overfitting
"""

import os
import sys
import logging
import asyncio
from datetime import datetime, timedelta
import warnings
warnings.filterwarnings('ignore')

# Data processing imports
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import (
    accuracy_score, precision_recall_fscore_support, 
    confusion_matrix, classification_report, roc_auc_score
)
from sklearn.model_selection import cross_val_score, StratifiedKFold
import joblib

# PyTorch imports
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

# Configuration imports
from dotenv import load_dotenv
import yaml

# Import our modules
sys.path.append(os.path.dirname(os.path.abspath(__file__)))
from scripts.train_model import CryptoTradeClassifier, TradingDataset, ModelTrainer
from scripts.inference import ModelInference
from scripts.feature_builder import FeatureBuilder
from token_investment_analyzer import TokenInvestmentAnalyzer

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
    handlers=[
        logging.FileHandler('overfitting_diagnosis.log'),
        logging.StreamHandler()
    ]
)
logger = logging.getLogger(__name__)

# Type hints
from typing import Dict, List, Optional, Tuple, Any


class OverfittingDiagnostics:
    """
    Comprehensive class for diagnosing and fixing overfitting issues.
    """
    
    def __init__(self, config_path: str = "config.yaml"):
        """Initialize the diagnostics system."""
        logger.info("Initializing Overfitting Diagnostics...")
        
        # Load configuration
        load_dotenv()
        with open(config_path, 'r') as f:
            self.config = yaml.safe_load(f)
        
        # Set device
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        logger.info(f"Using device: {self.device}")
        
        # Initialize components
        self.model = None
        self.scaler = None
        self.feature_columns = None
        self.training_data = None
        self.validation_data = None
        
        # Initialize token analyzer for fresh data
        self.token_analyzer = TokenInvestmentAnalyzer()
        
        # Results storage
        self.results = {
            'training_analysis': {},
            'validation_analysis': {},
            'fresh_data_analysis': {},
            'feature_analysis': {},
            'recommendations': []
        }
        
        logger.info("Overfitting Diagnostics initialized")
    
    async def load_model_and_data(self):
        """Load the trained model and training data."""
        logger.info("Loading trained model and data...")
        
        try:
            # Load model checkpoint
            model_path = self.config['inference']['model_path']
            checkpoint = torch.load(model_path, map_location=self.device, weights_only=False)
            
            # Load feature columns
            feature_list_path = self.config['features']['output']['scaler_file'].replace(
                'scaler.pkl', 'feature_list.pkl'
            )
            self.feature_columns = joblib.load(feature_list_path)
            
            # Create model
            model_config = checkpoint['config']['training']['model']
            self.model = CryptoTradeClassifier(
                input_dim=len(self.feature_columns),
                hidden_layers=model_config['hidden_layers'],
                dropout_rate=model_config['dropout_rate'],
                activation=model_config['activation'],
                use_residual=model_config.get('use_residual', False)
            ).to(self.device)
            
            # Load weights
            self.model.load_state_dict(checkpoint['model_state_dict'])
            self.model.eval()
            
            # Load scaler
            scaler_path = self.config['features']['output']['scaler_file']
            self.scaler = joblib.load(scaler_path)
            
            # Load training data
            features_path = self.config['features']['output']['features_file']
            if os.path.exists(features_path):
                data = pd.read_csv(features_path)
                logger.info(f"Loaded training data: {len(data)} samples, {len(data.columns)} columns")
                
                # Split into training and validation (same as training script)
                if self.config['features']['output']['split_method'] == 'chronological':
                    val_split = self.config['features']['output']['validation_split']
                    split_idx = int(len(data) * (1 - val_split))
                    self.training_data = data.iloc[:split_idx]
                    self.validation_data = data.iloc[split_idx:]
                else:
                    # For random split, we'll use the whole dataset for analysis
                    self.training_data = data
                    self.validation_data = data.sample(frac=0.2, random_state=42)
                
                logger.info(f"Training set: {len(self.training_data)} samples")
                logger.info(f"Validation set: {len(self.validation_data)} samples")
            else:
                logger.error(f"Training data file not found: {features_path}")
                
        except Exception as e:
            logger.error(f"Failed to load model and data: {e}")
            raise
    
    def analyze_training_data_quality(self):
        """Analyze the quality and distribution of training data."""
        logger.info("Analyzing training data quality...")
        
        if self.training_data is None:
            logger.error("No training data loaded")
            return
        
        analysis = {}
        
        # Basic statistics
        analysis['total_samples'] = len(self.training_data)
        analysis['feature_count'] = len(self.feature_columns)
        
        # Class distribution
        if 'label_3cls' in self.training_data.columns:
            class_dist = self.training_data['label_3cls'].value_counts()
            analysis['class_distribution'] = class_dist.to_dict()
            analysis['class_imbalance_ratio'] = class_dist.max() / class_dist.min()
            
            logger.info(f"Class distribution: {class_dist.to_dict()}")
            logger.info(f"Class imbalance ratio: {analysis['class_imbalance_ratio']:.2f}")
        
        # Feature statistics
        feature_data = self.training_data[self.feature_columns]
        
        # Check for constant features
        constant_features = []
        for col in self.feature_columns:
            if feature_data[col].nunique() <= 1:
                constant_features.append(col)
        
        analysis['constant_features'] = constant_features
        logger.info(f"Found {len(constant_features)} constant features")
        
        # Check for highly correlated features
        correlation_matrix = feature_data.corr().abs()
        high_corr_pairs = []
        
        for i in range(len(correlation_matrix.columns)):
            for j in range(i+1, len(correlation_matrix.columns)):
                if correlation_matrix.iloc[i, j] > 0.95:
                    high_corr_pairs.append((
                        correlation_matrix.columns[i],
                        correlation_matrix.columns[j],
                        correlation_matrix.iloc[i, j]
                    ))
        
        analysis['high_correlation_pairs'] = high_corr_pairs
        logger.info(f"Found {len(high_corr_pairs)} highly correlated feature pairs (>0.95)")
        
        # Check for missing values
        missing_stats = feature_data.isnull().sum()
        analysis['missing_values'] = missing_stats[missing_stats > 0].to_dict()
        
        # Check for outliers (using IQR method)
        outlier_counts = {}
        for col in self.feature_columns:
            Q1 = feature_data[col].quantile(0.25)
            Q3 = feature_data[col].quantile(0.75)
            IQR = Q3 - Q1
            lower_bound = Q1 - 1.5 * IQR
            upper_bound = Q3 + 1.5 * IQR
            outliers = ((feature_data[col] < lower_bound) | (feature_data[col] > upper_bound)).sum()
            if outliers > 0:
                outlier_counts[col] = outliers
        
        analysis['outlier_counts'] = outlier_counts
        logger.info(f"Features with outliers: {len(outlier_counts)}")
        
        # Check for potential data leakage (features that shouldn't be available at entry time)
        suspicious_features = []
        for col in self.feature_columns:
            # Look for features that might contain future information
            if any(keyword in col.lower() for keyword in ['exit', 'sell', 'outcome', 'result', 'roi']):
                suspicious_features.append(col)
        
        analysis['suspicious_features'] = suspicious_features
        logger.warning(f"Found {len(suspicious_features)} potentially leaky features: {suspicious_features}")
        
        # Temporal analysis if we have timestamp data
        if 'entry_timestamp' in self.training_data.columns:
            timestamps = pd.to_datetime(self.training_data['entry_timestamp'])
            analysis['data_time_range'] = {
                'start': timestamps.min().isoformat(),
                'end': timestamps.max().isoformat(),
                'span_days': (timestamps.max() - timestamps.min()).days
            }
            
            # Check for temporal clustering
            timestamps_sorted = timestamps.sort_values()
            time_gaps = timestamps_sorted.diff().dt.total_seconds() / 3600  # Hours
            large_gaps = time_gaps[time_gaps > 24].count()  # Gaps > 24 hours
            analysis['temporal_gaps'] = {'large_gaps_24h': large_gaps}
            
            logger.info(f"Data time range: {analysis['data_time_range']['start']} to {analysis['data_time_range']['end']}")
            logger.info(f"Time span: {analysis['data_time_range']['span_days']} days")
            logger.info(f"Large gaps (>24h): {large_gaps}")
        
        self.results['training_analysis'] = analysis
        return analysis
    
    def evaluate_model_performance(self):
        """Evaluate model performance on training and validation sets."""
        logger.info("Evaluating model performance on training and validation sets...")
        
        if self.model is None or self.training_data is None:
            logger.error("Model or data not loaded")
            return
        
        # Prepare training data
        train_features = self.training_data[self.feature_columns].values
        train_labels = self.training_data['label_3cls'].values
        
        # Prepare validation data
        val_features = self.validation_data[self.feature_columns].values
        val_labels = self.validation_data['label_3cls'].values
        
        # Create datasets
        train_dataset = TradingDataset(train_features, train_labels)
        val_dataset = TradingDataset(val_features, val_labels)
        
        batch_size = 64
        train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=False)
        val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False)
        
        # Evaluate on training set
        train_metrics = self._evaluate_on_dataset(train_loader, "Training")
        self.results['training_analysis']['performance'] = train_metrics
        
        # Evaluate on validation set
        val_metrics = self._evaluate_on_dataset(val_loader, "Validation")
        self.results['validation_analysis']['performance'] = val_metrics
        
        # Calculate overfitting indicators
        overfitting_analysis = {
            'accuracy_gap': train_metrics['accuracy'] - val_metrics['accuracy'],
            'f1_gap': train_metrics['f1_macro'] - val_metrics['f1_macro'],
            'loss_gap': val_metrics['loss'] - train_metrics['loss'],
            'is_overfitting': False
        }
        
        # Determine if overfitting is occurring
        if (overfitting_analysis['accuracy_gap'] > 0.1 or 
            overfitting_analysis['f1_gap'] > 0.1 or
            overfitting_analysis['loss_gap'] > 0.5):
            overfitting_analysis['is_overfitting'] = True
            
        self.results['overfitting_indicators'] = overfitting_analysis
        
        logger.info(f"Performance Gap Analysis:")
        logger.info(f"  Accuracy gap (train - val): {overfitting_analysis['accuracy_gap']:.4f}")
        logger.info(f"  F1 gap (train - val): {overfitting_analysis['f1_gap']:.4f}")
        logger.info(f"  Loss gap (val - train): {overfitting_analysis['loss_gap']:.4f}")
        logger.info(f"  Overfitting detected: {overfitting_analysis['is_overfitting']}")
        
        return train_metrics, val_metrics, overfitting_analysis
    
    def _evaluate_on_dataset(self, data_loader, dataset_name):
        """Evaluate model on a specific dataset."""
        self.model.eval()
        
        total_loss = 0
        all_predictions = []
        all_labels = []
        all_probabilities = []
        
        criterion = nn.CrossEntropyLoss()
        
        with torch.no_grad():
            for batch_features, batch_labels in data_loader:
                batch_features = batch_features.to(self.device)
                batch_labels = batch_labels.to(self.device)
                
                outputs = self.model(batch_features)
                loss = criterion(outputs, batch_labels)
                
                total_loss += loss.item() * batch_features.size(0)
                
                probabilities = torch.softmax(outputs, dim=1)
                _, predicted = torch.max(outputs, 1)
                
                all_predictions.extend(predicted.cpu().numpy())
                all_labels.extend(batch_labels.cpu().numpy())
                all_probabilities.extend(probabilities.cpu().numpy())
        
        # Calculate metrics
        avg_loss = total_loss / len(all_labels)
        accuracy = accuracy_score(all_labels, all_predictions)
        precision, recall, f1, _ = precision_recall_fscore_support(
            all_labels, all_predictions, average='macro', zero_division=0
        )
        
        # Calculate per-class metrics
        per_class_metrics = classification_report(
            all_labels, all_predictions, output_dict=True, zero_division=0
        )
        
        # Calculate confusion matrix
        cm = confusion_matrix(all_labels, all_predictions)
        
        metrics = {
            'loss': avg_loss,
            'accuracy': accuracy,
            'precision': precision,
            'recall': recall,
            'f1_macro': f1,
            'per_class_metrics': per_class_metrics,
            'confusion_matrix': cm.tolist(),
            'prediction_distribution': np.bincount(all_predictions).tolist()
        }
        
        logger.info(f"{dataset_name} Metrics:")
        logger.info(f"  Loss: {avg_loss:.4f}")
        logger.info(f"  Accuracy: {accuracy:.4f}")
        logger.info(f"  F1 Macro: {f1:.4f}")
        logger.info(f"  Precision: {precision:.4f}")
        logger.info(f"  Recall: {recall:.4f}")
        
        return metrics
    
    async def test_on_fresh_helius_data(self, num_tokens: int = 10):
        """Test the model on fresh data pulled from Helius API."""
        logger.info(f"Testing model on {num_tokens} fresh tokens from Helius...")
        
        try:
            await self.token_analyzer.ensure_session()
            
            # Get recent tokens from our database that we can test on
            fresh_results = []
            
            # For now, let's test with some known tokens
            test_tokens = [
                "So11111111111111111111111111111111111111112",  # WSOL
                "EPjFWdd5AufqSSqeM2qN1xzybapC8G4wEGGkZwyTDt1v",  # USDC
                "Es9vMFrzaCERmJfrF4H2FYD4KCoNkY11McCe8BenwNYB",  # USDT
            ]
            
            for i, token_mint in enumerate(test_tokens[:num_tokens]):
                logger.info(f"Testing token {i+1}/{min(num_tokens, len(test_tokens))}: {token_mint[:8]}...")
                
                try:
                    # Get current confidence prediction
                    confidence, prediction_details = await self.token_analyzer.get_investment_confidence(
                        token_mint, show_details=False
                    )
                    
                    # Get current price and swap data
                    price_result = await self.token_analyzer.get_current_price(token_mint)
                    if not price_result:
                        logger.warning(f"No price data for {token_mint[:8]}")
                        continue
                    
                    current_price, swap_data = price_result
                    
                    # Get comprehensive token history
                    swaps = await self.token_analyzer.fetch_comprehensive_token_history(token_mint, hours=24)
                    
                    if len(swaps) == 0:
                        logger.warning(f"No swap history for {token_mint[:8]}")
                        continue
                    
                    # Create a test result
                    test_result = {
                        'token_mint': token_mint,
                        'current_price': current_price,
                        'confidence': confidence,
                        'prediction_details': prediction_details,
                        'num_swaps': len(swaps),
                        'data_quality': self._assess_data_quality(swaps),
                        'timestamp': datetime.now().isoformat()
                    }
                    
                    # Assess prediction quality
                    if prediction_details.get('ml_based_decision'):
                        test_result['model_used'] = True
                        test_result['features_available'] = prediction_details.get('features_count', 0)
                    else:
                        test_result['model_used'] = False
                        test_result['fallback_reason'] = prediction_details.get('reason', 'Unknown')
                    
                    fresh_results.append(test_result)
                    
                    logger.info(f"  Confidence: {confidence:.2%}")
                    logger.info(f"  Price: {current_price:.8f} SOL")
                    logger.info(f"  ML Used: {test_result['model_used']}")
                    logger.info(f"  Swaps: {len(swaps)}")
                    
                except Exception as e:
                    logger.error(f"Error testing token {token_mint[:8]}: {e}")
                    continue
            
            # Analyze fresh data results
            analysis = self._analyze_fresh_data_results(fresh_results)
            self.results['fresh_data_analysis'] = analysis
            
            logger.info(f"Fresh data testing complete. Tested {len(fresh_results)} tokens")
            
            return fresh_results
            
        except Exception as e:
            logger.error(f"Failed to test on fresh data: {e}")
            return []
    
    def _assess_data_quality(self, swaps: List[Dict]) -> Dict:
        """Assess the quality of swap data for a token."""
        if not swaps:
            return {'quality_score': 0.0, 'issues': ['No data']}
        
        # Convert to DataFrame for analysis
        df = pd.DataFrame(swaps)
        issues = []
        quality_score = 1.0
        
        # Check time span
        if 'block_time' in df.columns:
            time_span = (df['block_time'].max() - df['block_time'].min()).total_seconds() / 3600
            if time_span < 1:
                issues.append('Insufficient time span (<1 hour)')
                quality_score -= 0.3
        
        # Check data completeness
        if 'price_sol' not in df.columns or df['price_sol'].isnull().any():
            issues.append('Missing price data')
            quality_score -= 0.4
        
        # Check for price volatility (too little indicates stale data)
        if 'price_sol' in df.columns:
            price_cv = df['price_sol'].std() / df['price_sol'].mean()
            if price_cv < 0.01:  # Less than 1% coefficient of variation
                issues.append('Low price volatility (potentially stale)')
                quality_score -= 0.2
        
        # Check number of swaps
        if len(swaps) < 5:
            issues.append('Insufficient swap count (<5)')
            quality_score -= 0.3
        
        return {
            'quality_score': max(0.0, quality_score),
            'issues': issues,
            'swap_count': len(swaps),
            'time_span_hours': time_span if 'block_time' in df.columns else 0
        }
    
    def _analyze_fresh_data_results(self, results: List[Dict]) -> Dict:
        """Analyze the results from fresh data testing."""
        if not results:
            return {'error': 'No results to analyze'}
        
        analysis = {
            'total_tokens_tested': len(results),
            'ml_predictions_count': sum(1 for r in results if r['model_used']),
            'fallback_predictions_count': sum(1 for r in results if not r['model_used']),
            'average_confidence': np.mean([r['confidence'] for r in results]),
            'confidence_distribution': {},
            'common_fallback_reasons': {},
            'data_quality_stats': {}
        }
        
        # Analyze confidence distribution
        confidences = [r['confidence'] for r in results]
        analysis['confidence_distribution'] = {
            'mean': np.mean(confidences),
            'std': np.std(confidences),
            'min': np.min(confidences),
            'max': np.max(confidences),
            'high_confidence_count': sum(1 for c in confidences if c > 0.7),
            'low_confidence_count': sum(1 for c in confidences if c < 0.3)
        }
        
        # Analyze fallback reasons
        fallback_reasons = [r.get('fallback_reason', 'Unknown') 
                           for r in results if not r['model_used']]
        if fallback_reasons:
            from collections import Counter
            analysis['common_fallback_reasons'] = dict(Counter(fallback_reasons))
        
        # Analyze data quality
        quality_scores = [r['data_quality']['quality_score'] for r in results]
        analysis['data_quality_stats'] = {
            'average_quality': np.mean(quality_scores),
            'poor_quality_count': sum(1 for q in quality_scores if q < 0.5),
            'good_quality_count': sum(1 for q in quality_scores if q > 0.8)
        }
        
        # ML usage rate
        analysis['ml_usage_rate'] = analysis['ml_predictions_count'] / analysis['total_tokens_tested']
        
        logger.info(f"Fresh Data Analysis:")
        logger.info(f"  ML Usage Rate: {analysis['ml_usage_rate']:.2%}")
        logger.info(f"  Average Confidence: {analysis['average_confidence']:.2%}")
        logger.info(f"  Average Data Quality: {analysis['data_quality_stats']['average_quality']:.2f}")
        
        return analysis
    
    def analyze_feature_importance(self):
        """Analyze feature importance and identify potential issues."""
        logger.info("Analyzing feature importance...")
        
        if self.training_data is None:
            logger.error("No training data loaded")
            return
        
        # Get feature data
        feature_data = self.training_data[self.feature_columns]
        labels = self.training_data['label_3cls']
        
        # Calculate correlation with target
        feature_correlations = {}
        for col in self.feature_columns:
            try:
                corr = feature_data[col].corr(labels)
                if not np.isnan(corr):
                    feature_correlations[col] = abs(corr)
            except:
                feature_correlations[col] = 0.0
        
        # Sort by importance
        sorted_features = sorted(feature_correlations.items(), key=lambda x: x[1], reverse=True)
        
        # Identify suspicious high-correlation features
        suspicious_high_corr = [(feat, corr) for feat, corr in sorted_features if corr > 0.8]
        
        analysis = {
            'feature_correlations': dict(sorted_features),
            'top_10_features': sorted_features[:10],
            'bottom_10_features': sorted_features[-10:],
            'suspicious_high_correlation': suspicious_high_corr,
            'zero_correlation_count': sum(1 for _, corr in sorted_features if corr == 0.0)
        }
        
        logger.info(f"Feature Importance Analysis:")
        logger.info(f"  Top 3 features: {[f'{feat}: {corr:.3f}' for feat, corr in sorted_features[:3]]}")
        logger.info(f"  Suspicious high correlations: {len(suspicious_high_corr)}")
        logger.info(f"  Zero correlation features: {analysis['zero_correlation_count']}")
        
        # Check for potential data leakage
        leakage_suspects = []
        for feat, corr in suspicious_high_corr:
            if any(keyword in feat.lower() for keyword in ['exit', 'sell', 'outcome', 'roi', 'pnl']):
                leakage_suspects.append((feat, corr))
        
        analysis['potential_leakage'] = leakage_suspects
        if leakage_suspects:
            logger.warning(f"Potential data leakage detected in {len(leakage_suspects)} features:")
            for feat, corr in leakage_suspects:
                logger.warning(f"  {feat}: {corr:.3f}")
        
        self.results['feature_analysis'] = analysis
        return analysis
    
    def generate_recommendations(self):
        """Generate recommendations to fix overfitting and improve model performance."""
        logger.info("Generating recommendations...")
        
        recommendations = []
        
        # Check training data issues
        training_analysis = self.results.get('training_analysis', {})
        
        # Class imbalance
        if training_analysis.get('class_imbalance_ratio', 1) > 3:
            recommendations.append({
                'issue': 'Class Imbalance',
                'severity': 'High',
                'description': f"Class imbalance ratio: {training_analysis['class_imbalance_ratio']:.2f}",
                'solution': "Use class weights, SMOTE, or collect more data for minority classes"
            })
        
        # Constant features
        constant_features = training_analysis.get('constant_features', [])
        if constant_features:
            recommendations.append({
                'issue': 'Constant Features',
                'severity': 'Medium',
                'description': f"{len(constant_features)} features have no variance",
                'solution': f"Remove constant features: {constant_features[:5]}..."
            })
        
        # High correlation features
        high_corr_pairs = training_analysis.get('high_correlation_pairs', [])
        if high_corr_pairs:
            recommendations.append({
                'issue': 'Feature Multicollinearity',
                'severity': 'Medium',
                'description': f"{len(high_corr_pairs)} highly correlated feature pairs",
                'solution': "Remove redundant features or use PCA for dimensionality reduction"
            })
        
        # Data leakage
        feature_analysis = self.results.get('feature_analysis', {})
        potential_leakage = feature_analysis.get('potential_leakage', [])
        if potential_leakage:
            recommendations.append({
                'issue': 'Data Leakage',
                'severity': 'Critical',
                'description': f"{len(potential_leakage)} features may contain future information",
                'solution': f"Remove leaky features: {[f for f, _ in potential_leakage]}"
            })
        
        # Overfitting indicators
        overfitting = self.results.get('overfitting_indicators', {})
        if overfitting.get('is_overfitting'):
            recommendations.append({
                'issue': 'Model Overfitting',
                'severity': 'Critical',
                'description': f"Large performance gap between training and validation",
                'solution': "Reduce model complexity, add regularization, or collect more data"
            })
        
        # Fresh data performance
        fresh_analysis = self.results.get('fresh_data_analysis', {})
        ml_usage_rate = fresh_analysis.get('ml_usage_rate', 0)
        if ml_usage_rate < 0.5:
            recommendations.append({
                'issue': 'Poor Fresh Data Performance',
                'severity': 'High',
                'description': f"ML model only used {ml_usage_rate:.1%} of the time on fresh data",
                'solution': "Improve data pipeline robustness and feature engineering"
            })
        
        # Data quality issues
        data_quality = fresh_analysis.get('data_quality_stats', {})
        if data_quality.get('average_quality', 1.0) < 0.6:
            recommendations.append({
                'issue': 'Poor Data Quality',
                'severity': 'High',
                'description': f"Average data quality: {data_quality['average_quality']:.2f}",
                'solution': "Improve data collection and preprocessing pipeline"
            })
        
        # Sort by severity
        severity_order = {'Critical': 0, 'High': 1, 'Medium': 2, 'Low': 3}
        recommendations.sort(key=lambda x: severity_order.get(x['severity'], 3))
        
        self.results['recommendations'] = recommendations
        
        logger.info(f"Generated {len(recommendations)} recommendations:")
        for i, rec in enumerate(recommendations, 1):
            logger.info(f"  {i}. [{rec['severity']}] {rec['issue']}: {rec['solution']}")
        
        return recommendations
    
    def save_diagnostic_report(self):
        """Save comprehensive diagnostic report."""
        timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
        report_path = f'overfitting_diagnosis_report_{timestamp}.json'
        
        # Add metadata
        self.results['metadata'] = {
            'timestamp': timestamp,
            'model_path': self.config['inference']['model_path'],
            'data_path': self.config['features']['output']['features_file'],
            'device': str(self.device)
        }
        
        # Save results
        import json
        with open(report_path, 'w') as f:
            json.dump(self.results, f, indent=2, default=str)
        
        logger.info(f"Diagnostic report saved to: {report_path}")
        return report_path
    
    async def run_full_diagnosis(self):
        """Run the complete overfitting diagnosis."""
        logger.info("="*60)
        logger.info("STARTING COMPREHENSIVE OVERFITTING DIAGNOSIS")
        logger.info("="*60)
        
        try:
            # Step 1: Load model and data
            logger.info("\n1. Loading model and training data...")
            await self.load_model_and_data()
            
            # Step 2: Analyze training data quality
            logger.info("\n2. Analyzing training data quality...")
            self.analyze_training_data_quality()
            
            # Step 3: Evaluate model performance
            logger.info("\n3. Evaluating model performance...")
            self.evaluate_model_performance()
            
            # Step 4: Test on fresh data
            logger.info("\n4. Testing on fresh Helius data...")
            await self.test_on_fresh_helius_data(num_tokens=5)
            
            # Step 5: Analyze feature importance
            logger.info("\n5. Analyzing feature importance...")
            self.analyze_feature_importance()
            
            # Step 6: Generate recommendations
            logger.info("\n6. Generating recommendations...")
            self.generate_recommendations()
            
            # Step 7: Save report
            logger.info("\n7. Saving diagnostic report...")
            report_path = self.save_diagnostic_report()
            
            logger.info("\n" + "="*60)
            logger.info("DIAGNOSIS COMPLETE!")
            logger.info(f"Report saved to: {report_path}")
            logger.info("="*60)
            
            return self.results
            
        except Exception as e:
            logger.error(f"Diagnosis failed: {e}")
            raise
        finally:
            await self.token_analyzer.cleanup()


async def main():
    """Main entry point."""
    try:
        diagnostics = OverfittingDiagnostics()
        results = await diagnostics.run_full_diagnosis()
        
        # Print summary
        print("\n" + "="*60)
        print("DIAGNOSIS SUMMARY")
        print("="*60)
        
        # Print key findings
        if 'overfitting_indicators' in results:
            overfitting = results['overfitting_indicators']
            print(f"🔍 Overfitting Detected: {overfitting.get('is_overfitting', 'Unknown')}")
            if overfitting.get('is_overfitting'):
                print(f"   - Accuracy Gap: {overfitting.get('accuracy_gap', 0):.3f}")
                print(f"   - F1 Gap: {overfitting.get('f1_gap', 0):.3f}")
        
        # Print top recommendations
        recommendations = results.get('recommendations', [])
        print(f"\n📋 Top Recommendations ({len(recommendations)} total):")
        for i, rec in enumerate(recommendations[:3], 1):
            print(f"   {i}. [{rec['severity']}] {rec['issue']}")
            print(f"      Solution: {rec['solution']}")
        
        # Print fresh data performance
        fresh_analysis = results.get('fresh_data_analysis', {})
        if fresh_analysis:
            print(f"\n🔄 Fresh Data Performance:")
            print(f"   - ML Usage Rate: {fresh_analysis.get('ml_usage_rate', 0):.1%}")
            print(f"   - Average Confidence: {fresh_analysis.get('average_confidence', 0):.1%}")
            print(f"   - Data Quality: {fresh_analysis.get('data_quality_stats', {}).get('average_quality', 0):.2f}")
        
    except Exception as e:
        logger.error(f"Main execution failed: {e}")
        return 1
    
    return 0


if __name__ == "__main__":
    asyncio.run(main()) 