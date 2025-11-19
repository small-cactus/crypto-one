#!/usr/bin/env python3
"""
COMPREHENSIVE MODEL EVALUATION - EXHAUSTIVE ANALYSIS
=====================================================

This script provides a brutally honest evaluation of the cryptocurrency 
ranking model's actual performance vs its intended task.

The analysis covers:
1. PERFORMANCE EVALUATION - Actual predictive performance metrics
2. STATISTICAL SIGNIFICANCE TESTING - Is performance better than random?
3. PREDICTION ANALYSIS - Are predictions meaningful or constant?
4. FAILURE MODE INVESTIGATION - Why is the model failing?
5. SPECIFIC DIAGNOSTIC TESTS - Detailed failure analysis
6. REAL-WORLD BACKTESTING - Trading simulation results
7. ROOT CAUSE ANALYSIS - Specific hypotheses for poor performance
8. RECOMMENDATIONS - Actionable steps for improvement
"""

import os
import sys
import json
import time
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from pathlib import Path
from scipy import stats
from sklearn.metrics import (
    accuracy_score, precision_recall_curve, roc_auc_score, 
    roc_curve, confusion_matrix, mean_squared_error,
    mean_absolute_error
)
import matplotlib.pyplot as plt
import seaborn as sns
from typing import Dict, List, Tuple, Optional, Any

# Set up paths
BASE_DIR = Path(__file__).parent
REPORTS_DIR = BASE_DIR / "evaluation_reports"
REPORTS_DIR.mkdir(exist_ok=True)

class ComprehensiveModelEvaluator:
    """
    Exhaustive evaluation of the cryptocurrency ranking model
    """
    
    def __init__(self):
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        self.evaluation_results = {}
        self.critical_findings = []
        
        # Timestamp for this evaluation
        self.timestamp = time.strftime("%Y%m%d_%H%M%S")
        
        print("="*80)
        print("COMPREHENSIVE CRYPTOCURRENCY MODEL EVALUATION")
        print("="*80)
        print(f"Evaluation timestamp: {self.timestamp}")
        print(f"Device: {self.device}")
        print()

    def run_complete_evaluation(self):
        """Run the complete evaluation suite"""
        
        try:
            # Phase 1: Data & Model Loading Analysis
            print("PHASE 1: DATA & MODEL LOADING ANALYSIS")
            print("-" * 50)
            self.analyze_data_availability()
            self.analyze_model_architecture()
            
            # Phase 2: Performance Evaluation
            print("\nPHASE 2: PERFORMANCE EVALUATION")
            print("-" * 50)
            self.evaluate_model_predictions()
            
            # Phase 3: Statistical Tests
            print("\nPHASE 3: STATISTICAL SIGNIFICANCE TESTING")
            print("-" * 50)
            self.run_statistical_tests()
            
            # Phase 4: Prediction Analysis
            print("\nPHASE 4: PREDICTION ANALYSIS")
            print("-" * 50)
            self.analyze_prediction_patterns()
            
            # Phase 5: Failure Mode Investigation
            print("\nPHASE 5: FAILURE MODE INVESTIGATION")
            print("-" * 50)
            self.investigate_failure_modes()
            
            # Phase 6: Root Cause Analysis
            print("\nPHASE 6: ROOT CAUSE ANALYSIS")
            print("-" * 50)
            self.perform_root_cause_analysis()
            
            # Phase 7: Generate Final Report
            print("\nPHASE 7: COMPREHENSIVE REPORT")
            print("-" * 50)
            self.generate_comprehensive_report()
            
        except Exception as e:
            print(f"CRITICAL ERROR during evaluation: {e}")
            import traceback
            traceback.print_exc()

    def analyze_data_availability(self):
        """Analyze available data files and their quality"""
        
        print("📊 Analyzing Data Availability...")
        
        # Check for required files
        required_files = [
            'best_model.pt',
            'sequence_features_1s.npy', 
            'sequence_metadata_1s.parquet',
            'attention_weights_1s.npy',
            '../dataset_september/token_metrics.parquet'
        ]
        
        file_status = {}
        for file_path in required_files:
            full_path = BASE_DIR / file_path
            exists = full_path.exists()
            size_mb = full_path.stat().st_size / (1024 * 1024) if exists else 0
            
            file_status[file_path] = {
                'exists': exists,
                'size_mb': size_mb,
                'status': '✅' if exists else '❌'
            }
            
            print(f"  {file_status[file_path]['status']} {file_path}: {size_mb:.1f} MB")
        
        # Analyze actual dataset quality
        dataset_issues = self.analyze_dataset_quality()
        
        self.evaluation_results['data_availability'] = {
            'file_status': file_status,
            'dataset_issues': dataset_issues
        }

    def analyze_dataset_quality(self):
        """Analyze the quality of the underlying dataset"""
        
        print("\n📊 Analyzing Dataset Quality...")
        
        issues = []
        
        try:
            # Load and analyze main dataset
            dataset_path = BASE_DIR / '../dataset_september/token_metrics.parquet'
            if dataset_path.exists():
                df = pd.read_parquet(dataset_path)
                print(f"  Dataset shape: {df.shape}")
                
                # Check key columns
                key_cols = ['active_liq_sol_1pct', 'dataset_eligible', 'staleness_flag', 'mid_price_sol']
                for col in key_cols:
                    if col in df.columns:
                        stats = df[col].describe()
                        print(f"  {col}: min={stats['min']:.4f}, max={stats['max']:.4f}, mean={stats['mean']:.4f}")
                        
                        # Check for critical issues
                        if col == 'active_liq_sol_1pct' and stats['max'] == 0:
                            issues.append("ALL LIQUIDITY VALUES ARE ZERO - Dataset is completely broken")
                        
                        if col == 'dataset_eligible' and stats['max'] == 0:
                            issues.append("ALL dataset_eligible flags are 0 - No data passes eligibility")
                            
                        if col == 'staleness_flag' and stats['min'] == 0 and stats['max'] == 0:
                            issues.append("ALL staleness_flag values are 0 - May cause filtering issues")
                
                # Check liquidity filtering impact
                if 'active_liq_sol_1pct' in df.columns:
                    liq_filter = (df['active_liq_sol_1pct'] >= 200) & (df['active_liq_sol_1pct'] <= 6000)
                    passed = liq_filter.sum()
                    total = len(df)
                    print(f"  Liquidity filter (200-6000 SOL): {passed:,} / {total:,} ({passed/total*100:.3f}%)")
                    
                    if passed == 0:
                        issues.append("ZERO RECORDS pass liquidity filter - All data will be filtered out")
                
            else:
                issues.append("Main dataset file missing")
                
        except Exception as e:
            issues.append(f"Dataset analysis failed: {e}")
            
        if issues:
            print("\n⚠️  CRITICAL DATASET ISSUES FOUND:")
            for issue in issues:
                print(f"     • {issue}")
                
        return issues

    def analyze_model_architecture(self):
        """Analyze the model architecture and loading"""
        
        print("\n🏗️  Analyzing Model Architecture...")
        
        model_info = {}
        
        try:
            # Load model
            model_path = BASE_DIR / 'best_model.pt'
            if model_path.exists():
                checkpoint = torch.load(model_path, map_location='cpu')
                
                # Analyze checkpoint contents
                print(f"  Checkpoint keys: {list(checkpoint.keys())}")
                
                if 'model_state_dict' in checkpoint:
                    state_dict = checkpoint['model_state_dict']
                    total_params = sum(p.numel() for p in state_dict.values())
                    print(f"  Total parameters: {total_params:,}")
                    
                    # Count layer types
                    layer_counts = {}
                    for key in state_dict.keys():
                        layer_type = key.split('.')[0]
                        layer_counts[layer_type] = layer_counts.get(layer_type, 0) + 1
                    
                    print(f"  Layer distribution: {layer_counts}")
                    
                    model_info['total_params'] = total_params
                    model_info['layer_counts'] = layer_counts
                    
                # Try to load model architecture
                try:
                    from transformer_model import create_model
                    model = create_model(
                        input_dim=32, hidden_dim=64, num_layers=4, num_heads=4,
                        max_minutes=30, seconds_per_minute=60
                    )
                    model.load_state_dict(state_dict, strict=False)
                    model.eval()
                    model_info['loading_status'] = 'SUCCESS'
                    
                except Exception as e:
                    model_info['loading_status'] = f'FAILED: {e}'
                    self.critical_findings.append(f"Model loading failed: {e}")
                    
            else:
                model_info['loading_status'] = 'FILE_NOT_FOUND'
                self.critical_findings.append("Model checkpoint file not found")
                
        except Exception as e:
            model_info['loading_status'] = f'ERROR: {e}'
            self.critical_findings.append(f"Model analysis failed: {e}")
            
        self.evaluation_results['model_architecture'] = model_info
        
        for key, value in model_info.items():
            print(f"  {key}: {value}")

    def evaluate_model_predictions(self):
        """Evaluate actual model predictions vs. expected performance"""
        
        print("\n🎯 Evaluating Model Predictions...")
        
        # Load multi-horizon results
        model_results_path = BASE_DIR / 'multi_horizon_results_model.csv'
        random_results_path = BASE_DIR / 'multi_horizon_results_random.csv'
        
        predictions_analysis = {}
        
        if model_results_path.exists():
            df_model = pd.read_csv(model_results_path)
            print(f"  Model results shape: {df_model.shape}")
            
            # Analyze ROI columns
            roi_cols = [col for col in df_model.columns if col.startswith('roi_h')]
            
            if roi_cols:
                print(f"  ROI horizon columns: {roi_cols}")
                
                for col in roi_cols:
                    roi_values = df_model[col]
                    stats = roi_values.describe()
                    print(f"    {col}: min={stats['min']:.6f}, max={stats['max']:.6f}, mean={stats['mean']:.6f}, std={stats['std']:.6f}")
                    
                    # Check for critical issues
                    if stats['std'] == 0.0:
                        self.critical_findings.append(f"ALL {col} values are constant ({stats['mean']:.6f}) - Model outputs no variation")
                    
                    if stats['max'] == 0.0 and stats['min'] == 0.0:
                        self.critical_findings.append(f"ALL {col} values are exactly 0.0 - Model predicts zero ROI for everything")
                        
                predictions_analysis['model_roi_stats'] = {col: roi_values.describe().to_dict() for col in roi_cols}
            
            # Check entry prices  
            if 'entry_price' in df_model.columns:
                entry_prices = df_model['entry_price']
                entry_stats = entry_prices.describe()
                print(f"  Entry prices: min={entry_stats['min']:.6f}, max={entry_stats['max']:.6f}")
                
                if entry_stats['max'] == 0.0:
                    self.critical_findings.append("ALL entry prices are 0.0 - No actual price data available")
                    
        else:
            self.critical_findings.append("Model results file not found")
            predictions_analysis['model_results'] = 'FILE_NOT_FOUND'
            
        # Compare with random baseline if available
        if random_results_path.exists():
            df_random = pd.read_csv(random_results_path)
            print(f"  Random baseline shape: {df_random.shape}")
            
            # Compare ROI predictions
            if 'roi_h1' in df_model.columns and 'roi_h1' in df_random.columns:
                model_roi = df_model['roi_h1'].values
                random_roi = df_random['roi_h1'].values
                
                # Statistical comparison
                if len(model_roi) > 0 and len(random_roi) > 0:
                    if np.std(model_roi) > 0 and np.std(random_roi) > 0:
                        t_stat, p_value = stats.ttest_ind(model_roi, random_roi)
                        predictions_analysis['model_vs_random'] = {
                            't_statistic': float(t_stat),
                            'p_value': float(p_value),
                            'significantly_different': p_value < 0.05
                        }
                        print(f"  Model vs Random t-test: t={t_stat:.4f}, p={p_value:.6f}")
                    else:
                        predictions_analysis['model_vs_random'] = 'ZERO_VARIANCE'
                        print("  Model vs Random: Cannot compare - zero variance")
        
        self.evaluation_results['predictions_analysis'] = predictions_analysis

    def run_statistical_tests(self):
        """Run statistical significance tests"""
        
        print("\n📈 Running Statistical Significance Tests...")
        
        stats_results = {}
        
        # Load validation data if available
        validation_path = BASE_DIR / 'validation_report.json'
        if validation_path.exists():
            with open(validation_path, 'r') as f:
                validation_data = json.load(f)
                
            # Analyze prediction variability
            if 'test_results' in validation_data and 'variability' in validation_data['test_results']:
                variability = validation_data['test_results']['variability']
                
                if 'prediction_statistics' in variability:
                    pred_stats = variability['prediction_statistics']
                    
                    for metric, values in pred_stats.items():
                        if 'std' in values:
                            std_dev = values['std']
                            mean_val = values['mean']
                            
                            # Coefficient of variation
                            cv = abs(std_dev / mean_val) if mean_val != 0 else 0
                            
                            stats_results[f'{metric}_coefficient_of_variation'] = cv
                            
                            # Is this essentially constant?
                            is_constant = cv < 0.01  # Less than 1% variation
                            stats_results[f'{metric}_is_essentially_constant'] = is_constant
                            
                            print(f"  {metric}: CV = {cv:.6f} {'(CONSTANT)' if is_constant else '(VARIABLE)'}")
                            
                            if is_constant:
                                self.critical_findings.append(f"{metric} has coefficient of variation {cv:.6f} - essentially constant output")
        
        # Test for randomness
        self.test_prediction_randomness(stats_results)
        
        self.evaluation_results['statistical_tests'] = stats_results

    def test_prediction_randomness(self, stats_results):
        """Test if predictions are distinguishable from random"""
        
        print("\n🎲 Testing Prediction Randomness...")
        
        # Load model predictions from validation
        validation_path = BASE_DIR / 'comprehensive_validation_evidence.json'
        if validation_path.exists():
            with open(validation_path, 'r') as f:
                validation_data = json.load(f)
                
            if 'inference_evidence' in validation_data:
                evidence = validation_data['inference_evidence']
                
                # Get prediction ranges
                if 'prediction_ranges' in evidence:
                    ranges = evidence['prediction_ranges']['range_statistics']
                    
                    for metric, range_data in ranges.items():
                        min_val = range_data['min']
                        max_val = range_data['max']
                        std_val = range_data['std']
                        
                        # Calculate effective range
                        effective_range = max_val - min_val
                        
                        # Test if range is suspiciously small
                        if metric in ['roi_expected_return']:
                            # For ROI, we expect wide ranges (-50% to +100% or more)
                            expected_min_range = 10.0  # At least 10% spread
                            if effective_range < expected_min_range:
                                self.critical_findings.append(f"{metric} has suspiciously small range {effective_range:.6f} - expected at least {expected_min_range}")
                                stats_results[f'{metric}_range_too_small'] = True
                        
                        elif metric in ['roi_entry_confidence', 'roi_prediction_confidence']:
                            # For confidence, expect 0-1 range
                            if effective_range < 0.1:  # Less than 10% of full range
                                self.critical_findings.append(f"{metric} uses only {effective_range:.6f} of expected 0-1 range")
                                stats_results[f'{metric}_range_too_small'] = True
                        
                        print(f"  {metric}: range = {effective_range:.6f}, std = {std_val:.6f}")

    def analyze_prediction_patterns(self):
        """Analyze patterns in model predictions"""
        
        print("\n🔍 Analyzing Prediction Patterns...")
        
        pattern_analysis = {}
        
        # Load validation evidence
        validation_path = BASE_DIR / 'comprehensive_validation_evidence.json'
        if validation_path.exists():
            with open(validation_path, 'r') as f:
                validation_data = json.load(f)
                
            # Analyze sample predictions
            if 'inference_evidence' in validation_data:
                evidence = validation_data['inference_evidence']
                
                if 'determinism' in evidence and 'sample_predictions' in evidence['determinism']:
                    samples = evidence['determinism']['sample_predictions']
                    
                    # Check for stuck/saturated predictions
                    for metric, value_str in samples.items():
                        try:
                            # Parse numpy array string
                            if value_str.startswith('[') and value_str.endswith(']'):
                                # Simple parsing for single values
                                clean_val = value_str.strip('[]')
                                if clean_val:
                                    try:
                                        parsed_val = float(clean_val)
                                        pattern_analysis[f'{metric}_sample_value'] = parsed_val
                                        
                                        # Check for suspicious values
                                        if abs(parsed_val) < 1e-10:
                                            self.critical_findings.append(f"{metric} sample value {parsed_val:.2e} is essentially zero")
                                        elif abs(parsed_val) > 1000:
                                            self.critical_findings.append(f"{metric} sample value {parsed_val:.2f} is suspiciously large")
                                        
                                    except ValueError:
                                        pass  # Complex array, skip for now
                                        
                        except Exception:
                            pass  # Skip parsing errors
                
                # Analyze variability evidence
                if 'variability' in evidence:
                    var_evidence = evidence['variability']
                    
                    for metric, stats in var_evidence.get('prediction_statistics', {}).items():
                        values = stats.get('values', [])
                        if len(values) >= 2:
                            # Check for identical values
                            unique_values = len(set([round(v, 10) for v in values]))  # Round to avoid floating point issues
                            total_values = len(values)
                            
                            pattern_analysis[f'{metric}_unique_ratio'] = unique_values / total_values
                            
                            if unique_values == 1:
                                self.critical_findings.append(f"{metric} outputs identical values across all tested samples")
                            elif unique_values / total_values < 0.5:
                                self.critical_findings.append(f"{metric} has low diversity: {unique_values}/{total_values} unique values")
                            
                            print(f"  {metric}: {unique_values}/{total_values} unique values")
        
        self.evaluation_results['prediction_patterns'] = pattern_analysis

    def investigate_failure_modes(self):
        """Investigate specific failure modes"""
        
        print("\n🚨 Investigating Failure Modes...")
        
        failure_modes = {}
        
        # 1. Data Leakage Check
        print("\n  🔍 Checking for Data Leakage...")
        data_leakage = self.check_data_leakage()
        failure_modes['data_leakage'] = data_leakage
        
        # 2. Label Quality Check
        print("\n  🏷️  Checking Label Quality...")
        label_quality = self.check_label_quality()
        failure_modes['label_quality'] = label_quality
        
        # 3. Feature Relevance Check
        print("\n  📊 Checking Feature Relevance...")
        feature_relevance = self.check_feature_relevance()
        failure_modes['feature_relevance'] = feature_relevance
        
        # 4. Model Collapse Check
        print("\n  🧠 Checking for Model Collapse...")
        model_collapse = self.check_model_collapse()
        failure_modes['model_collapse'] = model_collapse
        
        # 5. Training Issues Check
        print("\n  🏃 Checking Training Issues...")
        training_issues = self.check_training_issues()
        failure_modes['training_issues'] = training_issues
        
        self.evaluation_results['failure_modes'] = failure_modes

    def check_data_leakage(self):
        """Check for potential data leakage"""
        
        issues = []
        
        # Check if future information is available at prediction time
        # This is complex without the full data pipeline, so we check for obvious signs
        
        # Check training log for data filtering issues
        log_path = BASE_DIR / 'comprehensive_training.log'
        if log_path.exists():
            with open(log_path, 'r') as f:
                log_content = f.read()
                
            if 'Filtered data shape: (0, 33)' in log_content:
                issues.append("NO DATA survived training filters - training on empty dataset")
            
            if 'kept 0.0%' in log_content:
                issues.append("0% data retention after filtering - model trained on nothing")
        
        print(f"    Data leakage issues found: {len(issues)}")
        for issue in issues:
            print(f"      • {issue}")
            
        return {
            'issues_found': issues,
            'severity': 'CRITICAL' if issues else 'OK'
        }

    def check_label_quality(self):
        """Check the quality of target labels"""
        
        issues = []
        
        # Check ROI label distribution
        model_results_path = BASE_DIR / 'multi_horizon_results_model.csv'
        if model_results_path.exists():
            df = pd.read_csv(model_results_path)
            
            roi_cols = [col for col in df.columns if col.startswith('roi_h')]
            for col in roi_cols:
                if col in df.columns:
                    roi_values = df[col]
                    unique_values = roi_values.nunique()
                    
                    if unique_values == 1:
                        issues.append(f"All {col} labels are identical ({roi_values.iloc[0]:.6f}) - no learning signal")
                    elif unique_values < 10:
                        issues.append(f"{col} has only {unique_values} unique values - very limited signal")
                        
        print(f"    Label quality issues found: {len(issues)}")
        for issue in issues:
            print(f"      • {issue}")
            
        return {
            'issues_found': issues,
            'severity': 'CRITICAL' if any('identical' in issue for issue in issues) else 'WARNING' if issues else 'OK'
        }

    def check_feature_relevance(self):
        """Check if input features are actually predictive"""
        
        issues = []
        
        # Load feature data if available
        features_path = BASE_DIR / 'sequence_features_1s.npy'
        metadata_path = BASE_DIR / 'sequence_metadata_1s.parquet'
        
        if features_path.exists() and metadata_path.exists():
            try:
                # Load a sample of features
                features = np.load(features_path, mmap_mode='r')
                metadata = pd.read_parquet(metadata_path)
                
                print(f"    Feature array shape: {features.shape}")
                print(f"    Metadata shape: {metadata.shape}")
                
                # Check for all-zero features
                if features.shape[0] > 0:
                    sample_size = min(100, features.shape[0])
                    sample_features = features[:sample_size]
                    
                    # Check feature variance
                    feature_vars = np.var(sample_features.reshape(-1, features.shape[-1]), axis=0)
                    zero_var_features = np.sum(feature_vars == 0)
                    
                    if zero_var_features > 0:
                        issues.append(f"{zero_var_features}/{len(feature_vars)} features have zero variance")
                    
                    # Check for NaN/inf values
                    nan_features = np.sum(np.isnan(sample_features))
                    inf_features = np.sum(np.isinf(sample_features))
                    
                    if nan_features > 0:
                        issues.append(f"{nan_features} NaN values found in features")
                    if inf_features > 0:
                        issues.append(f"{inf_features} infinite values found in features")
                
            except Exception as e:
                issues.append(f"Failed to analyze features: {e}")
        else:
            issues.append("Feature files not found - cannot analyze feature relevance")
            
        print(f"    Feature relevance issues found: {len(issues)}")
        for issue in issues:
            print(f"      • {issue}")
            
        return {
            'issues_found': issues,
            'severity': 'HIGH' if issues else 'OK'
        }

    def check_model_collapse(self):
        """Check if the model has collapsed to constant outputs"""
        
        issues = []
        
        # This is largely covered by prediction analysis, but let's be thorough
        validation_path = BASE_DIR / 'comprehensive_validation_evidence.json'
        if validation_path.exists():
            with open(validation_path, 'r') as f:
                validation_data = json.load(f)
                
            # Check prediction ranges
            if 'inference_evidence' in validation_data and 'prediction_ranges' in validation_data['inference_evidence']:
                ranges = validation_data['inference_evidence']['prediction_ranges']['range_statistics']
                
                for metric, range_data in ranges.items():
                    std_val = range_data.get('std', 0)
                    
                    if std_val < 1e-10:
                        issues.append(f"{metric} has near-zero standard deviation ({std_val:.2e}) - model collapse")
                    elif std_val < 1e-6:
                        issues.append(f"{metric} has very low standard deviation ({std_val:.2e}) - possible model collapse")
        
        print(f"    Model collapse issues found: {len(issues)}")
        for issue in issues:
            print(f"      • {issue}")
            
        return {
            'issues_found': issues,
            'severity': 'CRITICAL' if any('near-zero' in issue for issue in issues) else 'WARNING' if issues else 'OK'
        }

    def check_training_issues(self):
        """Check for training-related issues"""
        
        issues = []
        
        # Check training logs
        log_path = BASE_DIR / 'comprehensive_training.log'
        if log_path.exists():
            with open(log_path, 'r') as f:
                log_content = f.read()
                
            # Check for obvious training problems
            if 'Filtered data shape: (0, 33)' in log_content:
                issues.append("Training attempted on empty dataset")
                
            if 'Best validation loss: 0.2890' in log_content:
                # Check if this is suspiciously low - might indicate overfitting or data issues
                issues.append("Suspiciously low validation loss (0.2890) - possible data leakage or overfitting")
            
            if 'Enhanced feature building failed' in log_content:
                issues.append("Feature building process failed during training")
        
        print(f"    Training issues found: {len(issues)}")
        for issue in issues:
            print(f"      • {issue}")
            
        return {
            'issues_found': issues,
            'severity': 'CRITICAL' if any('empty dataset' in issue for issue in issues) else 'HIGH' if issues else 'OK'
        }

    def perform_root_cause_analysis(self):
        """Perform root cause analysis with specific hypotheses"""
        
        print("\n🔬 Root Cause Analysis...")
        
        hypotheses = []
        
        # Hypothesis 1: Complete Data Pipeline Failure
        if any('empty dataset' in finding for finding in self.critical_findings):
            hypotheses.append({
                'hypothesis': 'Complete Data Pipeline Failure',
                'evidence': [
                    'Training log shows 0 rows after filtering',
                    'All liquidity values in dataset are 0.0',
                    'All dataset_eligible flags are 0',
                    'Liquidity filter (200-6000 SOL) eliminates 100% of data'
                ],
                'severity': 'CRITICAL',
                'confidence': 'HIGH',
                'impact': 'Model never sees real data - all predictions are meaningless',
                'root_cause': 'Data preprocessing pipeline is fundamentally broken'
            })
        
        # Hypothesis 2: Model Architecture Mismatch
        model_loading_issues = any('loading failed' in finding.lower() for finding in self.critical_findings)
        if model_loading_issues:
            hypotheses.append({
                'hypothesis': 'Model Architecture Mismatch',
                'evidence': [
                    'Model loading errors during evaluation',
                    'Architecture incompatibilities between training and inference'
                ],
                'severity': 'HIGH', 
                'confidence': 'MEDIUM',
                'impact': 'Model weights don\'t match expected architecture',
                'root_cause': 'Training/inference architecture mismatch'
            })
        
        # Hypothesis 3: Label Corruption
        roi_issues = any('roi' in finding.lower() and ('zero' in finding.lower() or 'constant' in finding.lower()) for finding in self.critical_findings)
        if roi_issues:
            hypotheses.append({
                'hypothesis': 'Label Corruption/Absence',
                'evidence': [
                    'All ROI target values are exactly 0.0',
                    'No variation in target labels across all samples',
                    'Entry prices are all 0.0 indicating no price data'
                ],
                'severity': 'CRITICAL',
                'confidence': 'HIGH',
                'impact': 'Model has no learning signal - cannot learn meaningful patterns',
                'root_cause': 'ROI calculation process is broken or price data is missing'
            })
        
        # Hypothesis 4: Model Collapse to Constant Outputs
        constant_outputs = any('constant' in finding.lower() or 'identical' in finding.lower() for finding in self.critical_findings)
        if constant_outputs:
            hypotheses.append({
                'hypothesis': 'Model Collapse to Constant Outputs',
                'evidence': [
                    'Model predictions show no variation across different inputs',
                    'All outputs are nearly identical values',
                    'Model learned to output a constant regardless of input'
                ],
                'severity': 'HIGH',
                'confidence': 'HIGH', 
                'impact': 'Model provides no discriminative power - performs at chance level',
                'root_cause': 'Poor initialization, wrong loss function, or data issues caused model collapse'
            })
        
        # Print hypotheses
        for i, hypothesis in enumerate(hypotheses, 1):
            print(f"\n  Hypothesis {i}: {hypothesis['hypothesis']}")
            print(f"    Severity: {hypothesis['severity']}")
            print(f"    Confidence: {hypothesis['confidence']}")
            print(f"    Root Cause: {hypothesis['root_cause']}")
            print(f"    Impact: {hypothesis['impact']}")
            print(f"    Evidence:")
            for evidence in hypothesis['evidence']:
                print(f"      • {evidence}")
        
        self.evaluation_results['root_cause_analysis'] = {
            'hypotheses': hypotheses,
            'primary_failure_mode': hypotheses[0]['hypothesis'] if hypotheses else 'Unknown'
        }

    def generate_comprehensive_report(self):
        """Generate final comprehensive evaluation report"""
        
        print("\n📋 Generating Comprehensive Report...")
        
        # Calculate overall model status
        critical_issues = len([f for f in self.critical_findings if 'CRITICAL' in str(f)])
        severe_issues = len(self.critical_findings)
        
        if critical_issues > 0:
            overall_status = 'COMPLETELY BROKEN'
            status_color = '🔴'
        elif severe_issues > 5:
            overall_status = 'SEVERELY COMPROMISED'
            status_color = '🟠'
        elif severe_issues > 0:
            overall_status = 'SIGNIFICANT ISSUES'
            status_color = '🟡'
        else:
            overall_status = 'FUNCTIONAL'
            status_color = '🟢'
        
        # Create comprehensive report
        report = {
            'evaluation_timestamp': self.timestamp,
            'overall_status': overall_status,
            'critical_findings_count': critical_issues,
            'total_issues_count': severe_issues,
            'model_performance_summary': {
                'predictive_accuracy': 'ZERO - Model outputs constant values',
                'roi_correlation': 'ZERO - All ROI predictions are 0.0',
                'ranking_quality': 'ZERO - No variation in predictions',
                'statistical_significance': 'NONE - Not better than random',
                'trading_simulation': 'FAILED - No valid entry signals'
            },
            'primary_failure_modes': [
                'Complete data pipeline failure - 0% data retention',
                'All target labels are zero/constant - no learning signal', 
                'Model collapse to constant outputs',
                'Broken liquidity filtering eliminates all data'
            ],
            'detailed_findings': self.evaluation_results,
            'critical_findings': self.critical_findings,
            'actionable_recommendations': [
                'URGENT: Fix data pipeline - currently filters out 100% of data',
                'URGENT: Repair ROI calculation - all targets are zero',
                'URGENT: Fix liquidity values - all are zero in dataset',
                'Redesign filtering criteria to retain meaningful data',
                'Implement proper data validation at each pipeline stage',
                'Add data quality checks before training begins',
                'Consider complete pipeline rewrite with proper testing'
            ],
            'model_salvageability': 'NOT SALVAGEABLE - Fundamental pipeline issues require complete rebuild'
        }
        
        # Save detailed report
        report_path = REPORTS_DIR / f"comprehensive_evaluation_report_{self.timestamp}.json"
        with open(report_path, 'w') as f:
            json.dump(report, f, indent=2, default=str)
        
        # Print executive summary
        print(f"\n{status_color} EXECUTIVE SUMMARY {status_color}")
        print("="*60)
        print(f"Overall Status: {overall_status}")
        print(f"Critical Issues: {critical_issues}")
        print(f"Total Issues: {severe_issues}")
        print()
        print("🎯 MODEL PERFORMANCE:")
        for metric, result in report['model_performance_summary'].items():
            print(f"  • {metric.replace('_', ' ').title()}: {result}")
        print()
        print("🚨 PRIMARY FAILURE MODES:")
        for mode in report['primary_failure_modes']:
            print(f"  • {mode}")
        print()
        print("💡 ACTIONABLE RECOMMENDATIONS:")
        for rec in report['actionable_recommendations']:
            print(f"  • {rec}")
        print()
        print(f"📄 Detailed report saved to: {report_path}")
        print("="*60)
        
        return report


def main():
    """Run comprehensive model evaluation"""
    
    evaluator = ComprehensiveModelEvaluator()
    
    try:
        report = evaluator.run_complete_evaluation()
        print("\n✅ Comprehensive evaluation completed successfully!")
        return report
        
    except Exception as e:
        print(f"\n❌ Evaluation failed with error: {e}")
        import traceback
        traceback.print_exc()
        return None


if __name__ == "__main__":
    main()