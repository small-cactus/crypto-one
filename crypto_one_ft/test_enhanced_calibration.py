#!/usr/bin/env python3
"""
Test enhanced calibrated model performance and demonstrate improvements.
Shows before/after calibration results and dynamic range improvements.
"""

import numpy as np
import torch
import json
import os
from models.ft_transformer_buy_soft import SoftProximityFTBuyModel
from models.calibration_utils import ProximityCalibrator, LabelRescaler
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import precision_recall_curve, auc, mean_absolute_error
from collections import defaultdict

def load_and_test_calibrated_model():
    """Load calibrated model and demonstrate improvements."""
    
    model_dir = "E:/crypto-one/crypto_one_ft/features/enhanced_calibrated_model"
    data_path = "E:/crypto-one/progressive_soft_500.jsonl"
    
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")
    
    # Load model
    model = SoftProximityFTBuyModel(
        num_features=6,
        d_token=64,
        seq_len=256,
        n_layers=3,
        embedding_dim=128
    ).to(device)
    
    model_path = os.path.join(model_dir, "best_model.pt")
    if not os.path.exists(model_path):
        print(f"Model not found at {model_path}")
        return None
    
    model.load_state_dict(torch.load(model_path, map_location=device))
    model.eval()
    print("✅ Model loaded successfully")
    
    # Load calibrator
    calibrator_path = os.path.join(model_dir, "calibrator.pkl")
    calibrator = ProximityCalibrator(method='platt')
    
    if os.path.exists(calibrator_path):
        calibrator.load(calibrator_path)
        print("✅ Calibrator loaded successfully")
    else:
        print("⚠ Calibrator not found, will create new one")
        calibrator = None
    
    # Load test data
    print("Loading test data...")
    test_examples = []
    trade_sequences = defaultdict(list)
    
    with open(data_path, 'r') as f:
        for i, line in enumerate(f):
            if i >= 5000:  # Limit for testing
                break
            if line.strip():
                data = json.loads(line)
                
                # Extract features
                features = np.array(data['features'], dtype=np.float32)
                if len(features) > 256:
                    features = features[-256:]
                else:
                    padded = np.zeros((256, features.shape[1]), dtype=np.float32)
                    padded[-len(features):] = features
                    features = padded
                
                test_example = {
                    'features': features,
                    'proximity_score': data['proximity_score'],
                    'trade_key': data['trade_key'],
                    'lifecycle_position': data['lifecycle_position']
                }
                
                test_examples.append(test_example)
                trade_sequences[data['trade_key']].append(test_example)
    
    print(f"Loaded {len(test_examples)} test examples from {len(trade_sequences)} trades")
    
    # Run inference
    print("Running inference...")
    raw_predictions = []
    true_targets = []
    
    with torch.no_grad():
        for example in test_examples:
            features_tensor = torch.FloatTensor(example['features']).unsqueeze(0).to(device)
            predictions = model(features_tensor)
            
            raw_predictions.append(predictions['proximity_score'].item())
            true_targets.append(example['proximity_score'])
    
    raw_predictions = np.array(raw_predictions)
    true_targets = np.array(true_targets)
    
    print(f"Inference completed on {len(raw_predictions)} examples")
    
    # Apply calibration if available
    if calibrator and calibrator.is_fitted:
        calibrated_predictions = calibrator.transform(raw_predictions)
        print("✅ Calibration applied")
    else:
        # Fit new calibrator for demonstration
        print("Fitting new calibrator...")
        calibrator = ProximityCalibrator(method='platt')
        calibrated_predictions = calibrator.fit_transform(raw_predictions, true_targets)
        print("✅ New calibrator fitted and applied")
    
    # Comprehensive analysis
    print("\n" + "="*80)
    print("ENHANCED CALIBRATION ANALYSIS")
    print("="*80)
    
    # Basic statistics
    print(f"\nBASIC STATISTICS:")
    print(f"True targets:")
    print(f"  Mean: {np.mean(true_targets):.6f}")
    print(f"  Std:  {np.std(true_targets):.6f}")
    print(f"  Max:  {np.max(true_targets):.6f}")
    print(f"  >0.05: {np.sum(true_targets >= 0.05)} ({100*np.mean(true_targets >= 0.05):.1f}%)")
    print(f"  >0.1:  {np.sum(true_targets >= 0.1)} ({100*np.mean(true_targets >= 0.1):.1f}%)")
    
    print(f"\nRaw model predictions:")
    print(f"  Mean: {np.mean(raw_predictions):.6f}")
    print(f"  Std:  {np.std(raw_predictions):.6f}")
    print(f"  Max:  {np.max(raw_predictions):.6f}")
    print(f"  >0.05: {np.sum(raw_predictions >= 0.05)} ({100*np.mean(raw_predictions >= 0.05):.1f}%)")
    print(f"  >0.1:  {np.sum(raw_predictions >= 0.1)} ({100*np.mean(raw_predictions >= 0.1):.1f}%)")
    
    print(f"\nCalibrated predictions:")
    print(f"  Mean: {np.mean(calibrated_predictions):.6f}")
    print(f"  Std:  {np.std(calibrated_predictions):.6f}")
    print(f"  Max:  {np.max(calibrated_predictions):.6f}")
    print(f"  >0.05: {np.sum(calibrated_predictions >= 0.05)} ({100*np.mean(calibrated_predictions >= 0.05):.1f}%)")
    print(f"  >0.1:  {np.sum(calibrated_predictions >= 0.1)} ({100*np.mean(calibrated_predictions >= 0.1):.1f}%)")
    
    # Error metrics
    raw_mae = mean_absolute_error(true_targets, raw_predictions)
    cal_mae = mean_absolute_error(true_targets, calibrated_predictions)
    improvement = (raw_mae - cal_mae) / raw_mae * 100
    
    print(f"\nERROR ANALYSIS:")
    print(f"  Raw MAE: {raw_mae:.6f}")
    print(f"  Calibrated MAE: {cal_mae:.6f}")
    print(f"  Improvement: {improvement:.1f}%")
    
    # Dynamic range analysis
    raw_range = np.max(raw_predictions) - np.min(raw_predictions)
    cal_range = np.max(calibrated_predictions) - np.min(calibrated_predictions)
    true_range = np.max(true_targets) - np.min(true_targets)
    
    print(f"\nDYNAMIC RANGE ANALYSIS:")
    print(f"  True range: {true_range:.6f}")
    print(f"  Raw range: {raw_range:.6f} ({raw_range/true_range*100:.1f}% of true range)")
    print(f"  Calibrated range: {cal_range:.6f} ({cal_range/true_range*100:.1f}% of true range)")
    
    # Precision-recall analysis
    binary_targets = (true_targets >= 0.05).astype(int)
    
    # Raw predictions
    precision_raw, recall_raw, _ = precision_recall_curve(binary_targets, raw_predictions)
    pr_auc_raw = auc(recall_raw, precision_raw)
    
    # Calibrated predictions
    precision_cal, recall_cal, _ = precision_recall_curve(binary_targets, calibrated_predictions)
    pr_auc_cal = auc(recall_cal, precision_cal)
    
    print(f"\nPRECISION-RECALL ANALYSIS (threshold >=0.05):")
    print(f"  Raw PR-AUC: {pr_auc_raw:.3f}")
    print(f"  Calibrated PR-AUC: {pr_auc_cal:.3f}")
    print(f"  Improvement: {((pr_auc_cal - pr_auc_raw) / pr_auc_raw * 100):.1f}%")
    
    # Create comprehensive visualization
    create_comprehensive_calibration_viz(raw_predictions, calibrated_predictions, true_targets, model_dir)
    
    # Test burst aggregation with calibrated scores
    print(f"\nTESTING BURST AGGREGATION:")
    test_burst_aggregation_on_sequences(trade_sequences, model, calibrator, device)
    
    return {
        'raw_predictions': raw_predictions,
        'calibrated_predictions': calibrated_predictions,
        'true_targets': true_targets,
        'raw_mae': raw_mae,
        'calibrated_mae': cal_mae,
        'improvement_pct': improvement,
        'pr_auc_raw': pr_auc_raw,
        'pr_auc_calibrated': pr_auc_cal
    }

def create_comprehensive_calibration_viz(raw_preds, cal_preds, targets, output_dir):
    """Create comprehensive visualization of calibration improvements."""
    
    plt.style.use('seaborn-v0_8')
    plt.figure(figsize=(18, 12))
    
    # 1. Distribution comparison
    plt.subplot(3, 4, 1)
    plt.hist(targets, bins=50, alpha=0.6, label='True', color='green', density=True)
    plt.hist(raw_preds, bins=50, alpha=0.6, label='Raw', color='blue', density=True)
    plt.hist(cal_preds, bins=50, alpha=0.6, label='Calibrated', color='orange', density=True)
    plt.xlabel('Proximity Score')
    plt.ylabel('Density')
    plt.title('Score Distributions')
    plt.legend()
    plt.yscale('log')
    
    # 2. Raw predictions vs targets
    plt.subplot(3, 4, 2)
    plt.scatter(targets, raw_preds, alpha=0.3, s=1)
    plt.plot([0, 1], [0, 1], 'r--')
    plt.xlabel('True Proximity')
    plt.ylabel('Raw Predictions')
    plt.title('Raw Predictions vs Truth')
    
    # 3. Calibrated predictions vs targets
    plt.subplot(3, 4, 3)
    plt.scatter(targets, cal_preds, alpha=0.3, s=1, color='orange')
    plt.plot([0, 1], [0, 1], 'r--')
    plt.xlabel('True Proximity')
    plt.ylabel('Calibrated Predictions')
    plt.title('Calibrated Predictions vs Truth')
    
    # 4. Calibration curve
    plt.subplot(3, 4, 4)
    n_bins = 15
    bin_boundaries = np.linspace(0, max(raw_preds.max(), cal_preds.max()), n_bins + 1)
    bin_centers = (bin_boundaries[:-1] + bin_boundaries[1:]) / 2
    
    raw_calibration = []
    cal_calibration = []
    
    for i in range(len(bin_centers)):
        bin_lower, bin_upper = bin_boundaries[i], bin_boundaries[i + 1]
        
        # Raw
        in_bin = (raw_preds >= bin_lower) & (raw_preds < bin_upper)
        if np.sum(in_bin) > 0:
            raw_calibration.append(np.mean(targets[in_bin]))
        else:
            raw_calibration.append(bin_centers[i])
        
        # Calibrated
        in_bin = (cal_preds >= bin_lower) & (cal_preds < bin_upper)
        if np.sum(in_bin) > 0:
            cal_calibration.append(np.mean(targets[in_bin]))
        else:
            cal_calibration.append(bin_centers[i])
    
    plt.plot(bin_centers, raw_calibration, 'o-', label='Raw', alpha=0.7)
    plt.plot(bin_centers, cal_calibration, 's-', label='Calibrated', alpha=0.7)
    plt.plot([0, 1], [0, 1], 'r--', label='Perfect')
    plt.xlabel('Mean Predicted')
    plt.ylabel('Mean Observed')
    plt.title('Calibration Curve')
    plt.legend()
    plt.grid(True, alpha=0.3)
    
    # 5. Error distribution
    plt.subplot(3, 4, 5)
    raw_errors = raw_preds - targets
    cal_errors = cal_preds - targets
    plt.hist(raw_errors, bins=50, alpha=0.6, label='Raw', density=True)
    plt.hist(cal_errors, bins=50, alpha=0.6, label='Calibrated', density=True)
    plt.xlabel('Prediction Error')
    plt.ylabel('Density')
    plt.title('Error Distributions')
    plt.axvline(x=0, color='red', linestyle='--', alpha=0.5)
    plt.legend()
    
    # 6. High-value precision analysis
    plt.subplot(3, 4, 6)
    thresholds = np.linspace(0.01, 0.2, 30)
    raw_precisions = []
    cal_precisions = []
    
    for thresh in thresholds:
        # Raw
        raw_pred_high = raw_preds >= thresh
        if np.sum(raw_pred_high) > 0:
            raw_precision = np.sum((raw_pred_high) & (targets >= 0.05)) / np.sum(raw_pred_high)
        else:
            raw_precision = 0
        raw_precisions.append(raw_precision)
        
        # Calibrated
        cal_pred_high = cal_preds >= thresh
        if np.sum(cal_pred_high) > 0:
            cal_precision = np.sum((cal_pred_high) & (targets >= 0.05)) / np.sum(cal_pred_high)
        else:
            cal_precision = 0
        cal_precisions.append(cal_precision)
    
    plt.plot(thresholds, raw_precisions, label='Raw', alpha=0.7)
    plt.plot(thresholds, cal_precisions, label='Calibrated', alpha=0.7)
    plt.xlabel('Prediction Threshold')
    plt.ylabel('Precision (True >=0.05)')
    plt.title('Precision vs Threshold')
    plt.legend()
    plt.grid(True, alpha=0.3)
    
    # 7. PR curves
    plt.subplot(3, 4, 7)
    binary_targets = (targets >= 0.05).astype(int)
    
    from sklearn.metrics import precision_recall_curve, auc
    precision_raw, recall_raw, _ = precision_recall_curve(binary_targets, raw_preds)
    precision_cal, recall_cal, _ = precision_recall_curve(binary_targets, cal_preds)
    
    pr_auc_raw = auc(recall_raw, precision_raw)
    pr_auc_cal = auc(recall_cal, precision_cal)
    
    plt.plot(recall_raw, precision_raw, label=f'Raw (AUC={pr_auc_raw:.3f})')
    plt.plot(recall_cal, precision_cal, label=f'Calibrated (AUC={pr_auc_cal:.3f})')
    plt.xlabel('Recall')
    plt.ylabel('Precision')
    plt.title('Precision-Recall Curves')
    plt.legend()
    plt.grid(True, alpha=0.3)
    
    # 8. Score range analysis
    plt.subplot(3, 4, 8)
    ranges = ['0-0.01', '0.01-0.05', '0.05-0.1', '0.1-0.5', '0.5-1.0']
    range_bounds = [(0, 0.01), (0.01, 0.05), (0.05, 0.1), (0.1, 0.5), (0.5, 1.0)]
    
    raw_counts = []
    cal_counts = []
    true_counts = []
    
    for low, high in range_bounds:
        raw_counts.append(np.sum((raw_preds >= low) & (raw_preds < high)))
        cal_counts.append(np.sum((cal_preds >= low) & (cal_preds < high)))
        true_counts.append(np.sum((targets >= low) & (targets < high)))
    
    x = np.arange(len(ranges))
    width = 0.25
    
    plt.bar(x - width, raw_counts, width, label='Raw', alpha=0.7)
    plt.bar(x, cal_counts, width, label='Calibrated', alpha=0.7)
    plt.bar(x + width, true_counts, width, label='True', alpha=0.7)
    plt.xlabel('Score Range')
    plt.ylabel('Count')
    plt.title('Score Range Distributions')
    plt.xticks(x, ranges, rotation=45)
    plt.legend()
    plt.yscale('log')
    
    # 9-12. Individual example comparisons
    for i in range(4):
        plt.subplot(3, 4, 9 + i)
        
        # Find examples in different ranges
        if i == 0:  # Very low predictions
            mask = raw_preds < 0.01
            title = "Very Low Raw Preds"
        elif i == 1:  # Low predictions
            mask = (raw_preds >= 0.01) & (raw_preds < 0.05)
            title = "Low Raw Preds"
        elif i == 2:  # Medium predictions
            mask = (raw_preds >= 0.05) & (raw_preds < 0.1)
            title = "Medium Raw Preds"
        else:  # High predictions
            mask = raw_preds >= 0.1
            title = "High Raw Preds"
        
        if np.sum(mask) > 0:
            sample_indices = np.where(mask)[0][:100]  # Sample 100
            
            plt.scatter(targets[sample_indices], raw_preds[sample_indices], 
                       alpha=0.5, s=10, label='Raw')
            plt.scatter(targets[sample_indices], cal_preds[sample_indices], 
                       alpha=0.5, s=10, label='Calibrated')
            plt.plot([0, 1], [0, 1], 'r--', alpha=0.5)
            plt.xlabel('True')
            plt.ylabel('Predicted')
            plt.title(f'{title} (n={len(sample_indices)})')
            plt.legend()
    
    plt.tight_layout()
    
    # Save visualization
    viz_path = os.path.join(output_dir, 'comprehensive_calibration_analysis.png')
    plt.savefig(viz_path, dpi=150, bbox_inches='tight')
    plt.close()
    
    print(f"📊 Comprehensive calibration visualization saved to:")
    print(f"   {viz_path}")
    
    # Try to open the visualization
    try:
        import subprocess
        subprocess.run(['start', viz_path], shell=True, check=False)
        print("📖 Opening calibration analysis...")
    except:
        print("💡 Manually open the chart to see calibration improvements")

def test_burst_aggregation_on_sequences(trade_sequences, model, calibrator, device):
    """Test burst aggregation with calibrated predictions."""
    
    sequence_results = []
    
    # Test on a sample of trade sequences
    for i, (trade_key, examples) in enumerate(list(trade_sequences.items())[:20]):
        if len(examples) < 10:
            continue
            
        # Sort by lifecycle position
        examples.sort(key=lambda x: x['lifecycle_position'])
        
        # Get predictions for entire sequence
        raw_sequence_preds = []
        calibrated_sequence_preds = []
        
        with torch.no_grad():
            for example in examples:
                features_tensor = torch.FloatTensor(example['features']).unsqueeze(0).to(device)
                predictions = model(features_tensor)
                raw_pred = predictions['proximity_score'].item()
                raw_sequence_preds.append(raw_pred)
                
                if calibrator and calibrator.is_fitted:
                    cal_pred = calibrator.transform(np.array([raw_pred]))[0]
                    calibrated_sequence_preds.append(cal_pred)
                else:
                    calibrated_sequence_preds.append(raw_pred)
        
        raw_sequence_preds = np.array(raw_sequence_preds)
        calibrated_sequence_preds = np.array(calibrated_sequence_preds)
        
        # Apply burst aggregation
        burst_signals_raw = apply_burst_aggregation(raw_sequence_preds, threshold=0.03, burst_length=3, min_burst_score=0.05)
        burst_signals_cal = apply_burst_aggregation(calibrated_sequence_preds, threshold=0.05, burst_length=3, min_burst_score=0.1)
        
        sequence_results.append({
            'trade_key': trade_key,
            'length': len(examples),
            'raw_max': np.max(raw_sequence_preds),
            'cal_max': np.max(calibrated_sequence_preds),
            'raw_bursts': np.sum(burst_signals_raw),
            'cal_bursts': np.sum(burst_signals_cal)
        })
    
    # Analyze burst results
    if sequence_results:
        total_sequences = len(sequence_results)
        raw_burst_rate = np.mean([r['raw_bursts'] > 0 for r in sequence_results])
        cal_burst_rate = np.mean([r['cal_bursts'] > 0 for r in sequence_results])
        
        print(f"  Tested on {total_sequences} trade sequences")
        print(f"  Raw burst detection rate: {raw_burst_rate:.3f}")
        print(f"  Calibrated burst detection rate: {cal_burst_rate:.3f}")
        
        avg_raw_bursts = np.mean([r['raw_bursts'] for r in sequence_results if r['raw_bursts'] > 0])
        avg_cal_bursts = np.mean([r['cal_bursts'] for r in sequence_results if r['cal_bursts'] > 0])
        
        if not np.isnan(avg_raw_bursts):
            print(f"  Average bursts per firing sequence: Raw={avg_raw_bursts:.2f}, Calibrated={avg_cal_bursts:.2f}")

def apply_burst_aggregation(predictions, threshold=0.05, burst_length=3, min_burst_score=0.1):
    """Simple burst aggregation implementation."""
    if len(predictions) < burst_length:
        return np.zeros_like(predictions)
    
    buy_signals = np.zeros_like(predictions)
    high_scores = predictions >= threshold
    
    for i in range(len(predictions) - burst_length + 1):
        window = high_scores[i:i+burst_length]
        window_scores = predictions[i:i+burst_length]
        
        if window.all() and window_scores.max() >= min_burst_score:
            peak_idx = i + np.argmax(window_scores)
            buy_signals[peak_idx] = 1.0
    
    return buy_signals

if __name__ == "__main__":
    results = load_and_test_calibrated_model()
    if results:
        print(f"\n🎯 CALIBRATION TEST COMPLETED!")
        print(f"📈 MAE improvement: {results['improvement_pct']:.1f}%")
        print(f"📊 PR-AUC improvement: {((results['pr_auc_calibrated'] - results['pr_auc_raw']) / results['pr_auc_raw'] * 100):.1f}%")