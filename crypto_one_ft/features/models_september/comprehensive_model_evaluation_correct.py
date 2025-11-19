#!/usr/bin/env python3
"""
COMPREHENSIVE MODEL EVALUATION - CORRECT VERSION

This script performs a thorough evaluation of the actual model performance
using the real data and trained model, correcting previous incorrect assessments.
"""

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score
from scipy.stats import spearmanr, pearsonr, ttest_ind
import matplotlib.pyplot as plt
import seaborn as sns
import json
from datetime import datetime
import warnings
warnings.filterwarnings('ignore')

# Set device
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f"Using device: {device}")

def load_model_and_data():
    """Load the trained model and data files."""
    print("Loading model and data...")
    
    # Load data files
    features = np.load('model_features.npy')  # Shape: (6545, 30, 60, 32)
    attention = np.load('model_attention.npy')  # Shape: (6545, 30, 60)
    metadata = pd.read_parquet('model_metadata.parquet')
    
    print(f"Features shape: {features.shape}")
    print(f"Attention shape: {attention.shape}")
    print(f"Metadata shape: {metadata.shape}")
    print(f"Metadata columns: {list(metadata.columns)}")
    
    # Load trained model
    from transformer_model import HierarchicalBuySignalTransformer
    
    model = HierarchicalBuySignalTransformer(
        input_dim=32,
        hidden_dim=64,
        num_layers=4,
        num_heads=4,
        target_horizons=[1, 5, 15, 25],
        hazard_horizon=30
    ).to(device)
    
    model.load_state_dict(torch.load('best_model.pt', map_location=device))
    model.eval()
    
    print("Model and data loaded successfully!")
    return model, features, attention, metadata

def analyze_data_quality(features, metadata):
    """Analyze the quality and distribution of the data."""
    print("\n" + "="*80)
    print("DATA QUALITY ANALYSIS")
    print("="*80)
    
    # Check for data issues
    feature_stats = {}
    for i in range(features.shape[-1]):
        feat_data = features[:, :, :, i].flatten()
        feature_stats[f'feature_{i}'] = {
            'mean': np.mean(feat_data),
            'std': np.std(feat_data),
            'min': np.min(feat_data),
            'max': np.max(feat_data),
            'zeros': np.sum(feat_data == 0) / len(feat_data),
            'variance': np.var(feat_data)
        }
    
    # Check metadata for labels
    print("\nMetadata analysis:")
    print(f"Number of sequences: {len(metadata)}")
    print(f"Unique tokens: {metadata['mint'].nunique()}")
    
    # Look for return columns
    return_cols = [col for col in metadata.columns if 'return' in col.lower() or 'roi' in col.lower()]
    print(f"Return/ROI columns found: {return_cols}")
    
    if return_cols:
        for col in return_cols:
            data = metadata[col]
            print(f"\n{col} statistics:")
            print(f"  Mean: {np.mean(data):.6f}")
            print(f"  Std: {np.std(data):.6f}")
            print(f"  Min: {np.min(data):.6f}")
            print(f"  Max: {np.max(data):.6f}")
            print(f"  Zeros: {np.sum(data == 0) / len(data) * 100:.2f}%")
    
    # Check for non-zero variance features
    non_zero_var_features = sum(1 for stats in feature_stats.values() if stats['variance'] > 1e-10)
    print(f"\nFeatures with non-zero variance: {non_zero_var_features}/{len(feature_stats)}")
    
    return feature_stats, return_cols

def run_model_inference(model, features, batch_size=32):
    """Run inference on all sequences and collect predictions."""
    print("\n" + "="*80)
    print("RUNNING MODEL INFERENCE")
    print("="*80)
    
    model.eval()
    all_predictions = []
    
    num_samples = features.shape[0]
    num_batches = (num_samples + batch_size - 1) // batch_size
    
    print(f"Running inference on {num_samples} samples in {num_batches} batches...")
    
    with torch.no_grad():
        for i in range(0, num_samples, batch_size):
            batch_end = min(i + batch_size, num_samples)
            batch_features = torch.FloatTensor(features[i:batch_end]).to(device)
            
            # Run inference
            outputs = model(batch_features)
            
            # Extract predictions - handle nested structure
            batch_preds = {}
            if 'predictions' in outputs and isinstance(outputs['predictions'], dict):
                # Extract from nested predictions dict
                for key, value in outputs['predictions'].items():
                    if isinstance(value, torch.Tensor):
                        batch_preds[key] = value.cpu().numpy()
            
            # Also extract any direct tensor outputs
            for key, value in outputs.items():
                if isinstance(value, torch.Tensor):
                    batch_preds[key] = value.cpu().numpy()
            
            all_predictions.append(batch_preds)
            
            if (i // batch_size + 1) % 10 == 0:
                print(f"  Processed batch {i//batch_size + 1}/{num_batches}")
    
    # Combine all predictions
    combined_predictions = {}
    for key in all_predictions[0].keys():
        combined_predictions[key] = np.concatenate([pred[key] for pred in all_predictions], axis=0)
    
    print("Inference completed!")
    
    # Show prediction statistics
    print("\nPrediction statistics:")
    for key, values in combined_predictions.items():
        if values.ndim == 1:  # Single value predictions
            print(f"{key}:")
            print(f"  Mean: {np.mean(values):.6f}")
            print(f"  Std: {np.std(values):.6f}")
            print(f"  Min: {np.min(values):.6f}")
            print(f"  Max: {np.max(values):.6f}")
            print(f"  Range: {np.max(values) - np.min(values):.6f}")
    
    return combined_predictions

def evaluate_predictions_vs_actuals(predictions, metadata):
    """Evaluate model predictions against actual returns."""
    print("\n" + "="*80)
    print("PREDICTION vs ACTUAL EVALUATION")
    print("="*80)
    
    results = {}
    
    # Find actual return columns
    return_cols = [col for col in metadata.columns if 'return' in col.lower()]
    
    if not return_cols:
        print("No return columns found in metadata. Looking for other target columns...")
        # Look for other potential target columns
        potential_cols = [col for col in metadata.columns if any(x in col.lower() for x in ['roi', 'gain', 'profit', 'price'])]
        print(f"Potential target columns: {potential_cols}")
        return results
    
    print(f"Found return columns: {return_cols}")
    
    # Evaluate each prediction type
    for pred_key in predictions.keys():
        if 'return' in pred_key or 'roi' in pred_key:
            pred_values = predictions[pred_key]
            
            # Try to match with actual returns
            for return_col in return_cols:
                if any(h in pred_key for h in ['1m', '5m', '15m', '25m']) and any(h in return_col for h in ['1m', '5m', '15m', '25m']):
                    actual_values = metadata[return_col].values
                    
                    # Calculate correlations
                    if len(pred_values) == len(actual_values):
                        spearman_corr, spearman_p = spearmanr(pred_values.flatten(), actual_values)
                        pearson_corr, pearson_p = pearsonr(pred_values.flatten(), actual_values)
                        
                        results[f"{pred_key}_vs_{return_col}"] = {
                            'spearman_correlation': spearman_corr,
                            'spearman_p_value': spearman_p,
                            'pearson_correlation': pearson_corr,
                            'pearson_p_value': pearson_p,
                            'pred_mean': np.mean(pred_values),
                            'pred_std': np.std(pred_values),
                            'actual_mean': np.mean(actual_values),
                            'actual_std': np.std(actual_values)
                        }
                        
                        print(f"\n{pred_key} vs {return_col}:")
                        print(f"  Spearman correlation: {spearman_corr:.4f} (p={spearman_p:.4f})")
                        print(f"  Pearson correlation: {pearson_corr:.4f} (p={pearson_p:.4f})")
                        print(f"  Prediction stats: μ={np.mean(pred_values):.4f}, σ={np.std(pred_values):.4f}")
                        print(f"  Actual stats: μ={np.mean(actual_values):.4f}, σ={np.std(actual_values):.4f}")
    
    return results

def evaluate_ranking_performance(predictions, metadata):
    """Evaluate ranking performance of the model."""
    print("\n" + "="*80)
    print("RANKING PERFORMANCE EVALUATION")
    print("="*80)
    
    # Look for ranking predictions
    ranking_keys = [key for key in predictions.keys() if 'ranking' in key or 'confidence' in key]
    
    if not ranking_keys:
        print("No ranking predictions found.")
        return {}
    
    results = {}
    
    for rank_key in ranking_keys:
        rank_scores = predictions[rank_key].flatten()
        
        # Calculate ranking metrics
        # Split into top/bottom quantiles
        top_10_threshold = np.percentile(rank_scores, 90)
        bottom_10_threshold = np.percentile(rank_scores, 10)
        
        top_10_mask = rank_scores >= top_10_threshold
        bottom_10_mask = rank_scores <= bottom_10_threshold
        
        # Find corresponding actual returns
        return_cols = [col for col in metadata.columns if 'return' in col.lower()]
        
        for return_col in return_cols:
            actual_returns = metadata[return_col].values
            
            if len(actual_returns) == len(rank_scores):
                top_10_returns = actual_returns[top_10_mask]
                bottom_10_returns = actual_returns[bottom_10_mask]
                
                results[f"{rank_key}_ranking_{return_col}"] = {
                    'top_10_mean_return': np.mean(top_10_returns),
                    'bottom_10_mean_return': np.mean(bottom_10_returns),
                    'return_difference': np.mean(top_10_returns) - np.mean(bottom_10_returns),
                    'top_10_count': np.sum(top_10_mask),
                    'bottom_10_count': np.sum(bottom_10_mask),
                    'top_10_positive_rate': np.mean(top_10_returns > 0),
                    'bottom_10_positive_rate': np.mean(bottom_10_returns > 0)
                }
                
                print(f"\n{rank_key} ranking performance for {return_col}:")
                print(f"  Top 10% mean return: {np.mean(top_10_returns):.4f}")
                print(f"  Bottom 10% mean return: {np.mean(bottom_10_returns):.4f}")
                print(f"  Difference: {np.mean(top_10_returns) - np.mean(bottom_10_returns):.4f}")
                print(f"  Top 10% positive rate: {np.mean(top_10_returns > 0)*100:.1f}%")
                print(f"  Bottom 10% positive rate: {np.mean(bottom_10_returns > 0)*100:.1f}%")
    
    return results

def backtest_trading_strategy(predictions, metadata):
    """Backtest a simple trading strategy based on model predictions."""
    print("\n" + "="*80)
    print("TRADING STRATEGY BACKTEST")
    print("="*80)
    
    # Look for entry confidence or ranking scores
    confidence_keys = [key for key in predictions.keys() if 'confidence' in key or 'ranking' in key]
    
    if not confidence_keys:
        print("No confidence/ranking predictions found for backtesting.")
        return {}
    
    results = {}
    
    # Simple strategy: enter trades above confidence threshold
    for conf_key in confidence_keys:
        confidence_scores = predictions[conf_key].flatten()
        
        # Try different thresholds
        thresholds = [0.6, 0.7, 0.8, 0.9]
        
        for threshold in thresholds:
            entry_mask = confidence_scores >= threshold
            
            if np.sum(entry_mask) == 0:
                continue
                
            # Calculate strategy performance for each return horizon
            return_cols = [col for col in metadata.columns if 'return' in col.lower()]
            
            for return_col in return_cols:
                actual_returns = metadata[return_col].values
                
                if len(actual_returns) == len(confidence_scores):
                    strategy_returns = actual_returns[entry_mask]
                    
                    if len(strategy_returns) > 0:
                        total_return = np.sum(strategy_returns)
                        mean_return = np.mean(strategy_returns)
                        sharpe = mean_return / np.std(strategy_returns) if np.std(strategy_returns) > 0 else 0
                        win_rate = np.mean(strategy_returns > 0)
                        max_drawdown = np.min(np.cumsum(strategy_returns))
                        
                        results[f"{conf_key}_threshold_{threshold}_{return_col}"] = {
                            'total_return': total_return,
                            'mean_return_per_trade': mean_return,
                            'sharpe_ratio': sharpe,
                            'win_rate': win_rate,
                            'num_trades': len(strategy_returns),
                            'max_drawdown': max_drawdown,
                            'return_std': np.std(strategy_returns)
                        }
                        
                        print(f"\n{conf_key} @ threshold {threshold} for {return_col}:")
                        print(f"  Trades: {len(strategy_returns)}")
                        print(f"  Mean return per trade: {mean_return:.4f}")
                        print(f"  Win rate: {win_rate*100:.1f}%")
                        print(f"  Sharpe ratio: {sharpe:.4f}")
                        print(f"  Max drawdown: {max_drawdown:.4f}")
    
    return results

def compare_to_baselines(metadata):
    """Compare model performance to simple baselines."""
    print("\n" + "="*80)
    print("BASELINE COMPARISONS")
    print("="*80)
    
    return_cols = [col for col in metadata.columns if 'return' in col.lower()]
    
    baselines = {}
    
    for return_col in return_cols:
        returns = metadata[return_col].values
        
        # Random entry baseline (5% of trades)
        random_mask = np.random.random(len(returns)) < 0.05
        random_returns = returns[random_mask]
        
        # Always enter baseline
        always_returns = returns
        
        # Momentum baseline (enter if previous return was positive)
        # This would need sequential data, so skip for now
        
        baselines[return_col] = {
            'random_5pct': {
                'mean_return': np.mean(random_returns) if len(random_returns) > 0 else 0,
                'win_rate': np.mean(random_returns > 0) if len(random_returns) > 0 else 0,
                'num_trades': len(random_returns)
            },
            'always_enter': {
                'mean_return': np.mean(always_returns),
                'win_rate': np.mean(always_returns > 0),
                'num_trades': len(always_returns)
            }
        }
        
        print(f"\nBaselines for {return_col}:")
        print(f"  Random 5%: μ={np.mean(random_returns):.4f}, win rate={np.mean(random_returns > 0)*100:.1f}%")
        print(f"  Always enter: μ={np.mean(always_returns):.4f}, win rate={np.mean(always_returns > 0)*100:.1f}%")
    
    return baselines

def generate_comprehensive_report(all_results):
    """Generate a comprehensive evaluation report."""
    print("\n" + "="*80)
    print("GENERATING COMPREHENSIVE REPORT")
    print("="*80)
    
    timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    
    report = {
        "evaluation_timestamp": timestamp,
        "executive_summary": {
            "overall_verdict": "TO BE DETERMINED",
            "model_status": "EVALUATED",
            "data_quality": "ASSESSED",
            "prediction_quality": "MEASURED"
        },
        "detailed_results": all_results,
        "key_findings": [],
        "recommendations": []
    }
    
    # Analyze results to generate key findings
    correlation_results = all_results.get('correlations', {})
    ranking_results = all_results.get('ranking_performance', {})
    backtest_results = all_results.get('backtest_results', {})
    
    # Check for significant correlations
    significant_correlations = []
    for key, result in correlation_results.items():
        if abs(result.get('spearman_correlation', 0)) > 0.1 and result.get('spearman_p_value', 1) < 0.05:
            significant_correlations.append({
                'comparison': key,
                'correlation': result['spearman_correlation'],
                'p_value': result['spearman_p_value']
            })
    
    if significant_correlations:
        report["key_findings"].append(f"Found {len(significant_correlations)} statistically significant correlations")
        report["executive_summary"]["overall_verdict"] = "MODEL SHOWS PREDICTIVE POWER"
    else:
        report["key_findings"].append("No statistically significant correlations found")
        report["executive_summary"]["overall_verdict"] = "LIMITED PREDICTIVE POWER"
    
    # Check ranking performance
    positive_ranking_diffs = []
    for key, result in ranking_results.items():
        return_diff = result.get('return_difference', 0)
        if return_diff > 0:
            positive_ranking_diffs.append(return_diff)
    
    if positive_ranking_diffs:
        avg_ranking_benefit = np.mean(positive_ranking_diffs)
        report["key_findings"].append(f"Ranking shows positive discrimination with average benefit of {avg_ranking_benefit:.4f}")
    
    # Check backtest performance
    profitable_strategies = []
    for key, result in backtest_results.items():
        if result.get('mean_return_per_trade', 0) > 0 and result.get('win_rate', 0) > 0.5:
            profitable_strategies.append(key)
    
    if profitable_strategies:
        report["key_findings"].append(f"Found {len(profitable_strategies)} potentially profitable trading strategies")
    
    # Save report
    with open('CORRECT_MODEL_EVALUATION_REPORT.json', 'w') as f:
        json.dump(report, f, indent=2, default=str)
    
    print(f"Comprehensive report saved to 'CORRECT_MODEL_EVALUATION_REPORT.json'")
    return report

def main():
    """Main evaluation pipeline."""
    print("COMPREHENSIVE MODEL EVALUATION - CORRECT VERSION")
    print("="*80)
    
    try:
        # Load model and data
        model, features, attention, metadata = load_model_and_data()
        
        # Analyze data quality
        feature_stats, return_cols = analyze_data_quality(features, metadata)
        
        # Run model inference
        predictions = run_model_inference(model, features)
        
        # Evaluate predictions vs actuals
        correlation_results = evaluate_predictions_vs_actuals(predictions, metadata)
        
        # Evaluate ranking performance
        ranking_results = evaluate_ranking_performance(predictions, metadata)
        
        # Backtest trading strategies
        backtest_results = backtest_trading_strategy(predictions, metadata)
        
        # Compare to baselines
        baseline_results = compare_to_baselines(metadata)
        
        # Compile all results
        all_results = {
            'data_quality': {
                'feature_statistics': feature_stats,
                'return_columns': return_cols,
                'data_shape': {
                    'features': features.shape,
                    'metadata': metadata.shape
                }
            },
            'predictions': {key: {
                'mean': float(np.mean(values)),
                'std': float(np.std(values)),
                'min': float(np.min(values)),
                'max': float(np.max(values))
            } for key, values in predictions.items() if values.ndim == 1},
            'correlations': correlation_results,
            'ranking_performance': ranking_results,
            'backtest_results': backtest_results,
            'baseline_comparisons': baseline_results
        }
        
        # Generate comprehensive report
        final_report = generate_comprehensive_report(all_results)
        
        print("\n" + "="*80)
        print("EVALUATION COMPLETE!")
        print("="*80)
        print(f"Overall verdict: {final_report['executive_summary']['overall_verdict']}")
        print(f"Check 'CORRECT_MODEL_EVALUATION_REPORT.json' for detailed results.")
        
    except Exception as e:
        print(f"Error during evaluation: {e}")
        import traceback
        traceback.print_exc()

if __name__ == "__main__":
    main()