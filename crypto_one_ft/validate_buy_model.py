#!/usr/bin/env python3
"""Validate buy model's optimal timing prediction accuracy."""

import numpy as np
import torch
import json
import os
from models.ft_transformer_buy import FTBuyModel
import matplotlib.pyplot as plt

def load_model(model_dir):
    """Load trained model."""
    # Load metadata
    with open(os.path.join(model_dir, "meta.json"), "r") as f:
        meta = json.load(f)
    
    # Create model with same architecture
    model = FTBuyModel(
        num_dynamic=meta["num_features"],
        num_context=meta["num_features"],
        d_token=meta["d_token"],
        seq_len=meta["seq_len"],
        n_layers=meta["n_layers"]
    )
    
    # Load weights
    model.load_state_dict(torch.load(os.path.join(model_dir, "ft_buy.pt"), map_location='cpu'))
    model.eval()
    
    return model, meta

def load_enhanced_sequences(jsonl_path):
    """Load enhanced sequences from JSONL for detailed analysis."""
    print(f"Loading enhanced sequences from {jsonl_path}...")
    
    records = []
    with open(jsonl_path, 'r') as f:
        for line in f:
            if line.strip():
                records.append(json.loads(line))
    
    print(f"Loaded {len(records)} records")
    
    # Group by trade
    from collections import defaultdict
    trades = defaultdict(list)
    for record in records:
        trades[record['trade_key']].append(record)
    
    # Sort each trade by timestep
    for trade_key in trades:
        trades[trade_key].sort(key=lambda x: x['timestep'])
    
    return trades

def analyze_optimal_timing(trades):
    """Analyze where optimal buy points actually occur in trades."""
    optimal_positions = []
    optimal_labels = []
    
    for trade_key, records in trades.items():
        if len(records) < 5:
            continue
            
        # Find where the highest labels are (optimal timing)
        labels = [r['label'] for r in records]
        prices = [r['price'] for r in records]
        
        max_label = max(labels)
        optimal_idx = labels.index(max_label)
        optimal_position = optimal_idx / len(records)
        
        # Find actual minimum price position
        min_price = min(prices)
        min_price_idx = prices.index(min_price)
        min_price_position = min_price_idx / len(records)
        
        optimal_positions.append(optimal_position)
        optimal_labels.append(max_label)
        
        if len(optimal_positions) <= 5:  # Print first few examples
            print(f"Trade {len(optimal_positions)}: optimal at {optimal_position:.3f}, "
                  f"min price at {min_price_position:.3f}, label={max_label:.3f}")
    
    print(f"\nOptimal timing analysis:")
    print(f"  Average optimal position: {np.mean(optimal_positions):.3f}")
    print(f"  Std of optimal positions: {np.std(optimal_positions):.3f}")
    print(f"  Average optimal label: {np.mean(optimal_labels):.3f}")
    
    return optimal_positions, optimal_labels

def validate_model_predictions(model, data_dir, trades, device='cuda'):
    """Validate model predictions against optimal timing."""
    print("Running model validation...")
    
    # Load training data
    X = np.load(os.path.join(data_dir, "X.npy"))
    y = np.load(os.path.join(data_dir, "y.npy"))
    
    # Convert to tensors
    X_tensor = torch.FloatTensor(X).to(device)
    model = model.to(device)
    
    # Get model predictions
    with torch.no_grad():
        outputs = model(X_tensor)
        predictions = outputs[0].squeeze().cpu().numpy()  # logits
    
    # Calculate metrics
    mse = np.mean((predictions - y) ** 2)
    mae = np.mean(np.abs(predictions - y))
    correlation = np.corrcoef(predictions, y)[0, 1]
    
    print(f"\nModel Performance Metrics:")
    print(f"  MSE: {mse:.6f}")
    print(f"  MAE: {mae:.6f}")
    print(f"  Correlation: {correlation:.6f}")
    
    # Show prediction vs label distribution
    print(f"\nPrediction vs Label Statistics:")
    print(f"  Predictions - mean: {predictions.mean():.3f}, std: {predictions.std():.3f}")
    print(f"  Labels - mean: {y.mean():.3f}, std: {y.std():.3f}")
    
    return predictions, mse, mae, correlation

def analyze_sequence_level_predictions(model, trades, device='cuda', fire_threshold=0.7):
    """Analyze model predictions at sequence level vs optimal timing."""
    print(f"Analyzing sequence-level predictions (threshold={fire_threshold})...")
    
    model_probs = []
    optimal_labels = []
    min_price_positions = []
    sequence_lengths = []
    
    trade_count = 0
    for trade_key, records in list(trades.items())[:100]:  # Analyze first 100 trades
        if len(records) < 10:  # Skip very short trades
            continue
        
        trade_count += 1
        
        # Create sequence tensor
        features = np.array([r['features'] for r in records], dtype=np.float32)
        labels = np.array([r['label'] for r in records], dtype=np.float32)
        prices = np.array([r['price'] for r in records], dtype=np.float32)
        
        # Pad to model's expected length
        seq_len = 256
        original_len = len(features)
        if len(features) > seq_len:
            features = features[:seq_len]
            labels = labels[:seq_len]
            prices = prices[:seq_len]
            original_len = seq_len
        
        padded_features = np.zeros((seq_len, 6), dtype=np.float32)
        padded_features[:len(features)] = features
        
        # Get model prediction for entire sequence
        seq_tensor = torch.FloatTensor(padded_features).unsqueeze(0).to(device)
        
        with torch.no_grad():
            outputs = model(seq_tensor)
            seq_prob = torch.sigmoid(outputs[0]).squeeze().cpu().numpy()
        
        # Get optimal label (average of sequence)
        avg_label = np.mean(labels)
        
        # Find minimum price position in sequence
        min_price_idx = np.argmin(prices)
        min_price_position = min_price_idx / original_len
        
        model_probs.append(seq_prob)
        optimal_labels.append(avg_label)
        min_price_positions.append(min_price_position)
        sequence_lengths.append(original_len)
        
        if trade_count <= 10:  # Show first 10 examples
            would_fire = "YES" if seq_prob >= fire_threshold else "NO"
            print(f"Trade {trade_count}: Model={seq_prob:.3f}, "
                  f"Optimal_label={avg_label:.3f}, "
                  f"Min_price_pos={min_price_position:.3f}, "
                  f"Fire={would_fire}")
    
    model_probs = np.array(model_probs)
    optimal_labels = np.array(optimal_labels)
    min_price_positions = np.array(min_price_positions)
    
    # Calculate correlation
    correlation = np.corrcoef(model_probs, optimal_labels)[0, 1]
    
    # Calculate firing accuracy
    fires = model_probs >= fire_threshold
    fire_rate = np.mean(fires)
    
    # For trades where model fires, how good are they?
    firing_quality = np.mean(optimal_labels[fires]) if np.any(fires) else 0.0
    non_firing_quality = np.mean(optimal_labels[~fires]) if np.any(~fires) else 0.0
    
    print(f"\nSequence-Level Analysis Results:")
    print(f"  Model-Label Correlation: {correlation:.3f}")
    print(f"  Fire rate: {fire_rate:.3f} ({np.sum(fires)}/{len(fires)} sequences)")
    print(f"  Quality when firing: {firing_quality:.3f}")
    print(f"  Quality when not firing: {non_firing_quality:.3f}")
    print(f"  Quality difference: {firing_quality - non_firing_quality:.3f}")
    
    return model_probs, optimal_labels, min_price_positions

def detailed_sequence_analysis(model, trades, device='cuda', num_examples=5):
    """Show detailed analysis of specific sequences."""
    print(f"\nDetailed Analysis of {num_examples} Example Sequences:")
    
    example_count = 0
    for trade_key, records in trades.items():
        if len(records) < 20 or example_count >= num_examples:
            if example_count >= num_examples:
                break
            continue
        
        example_count += 1
        print(f"\n--- Example {example_count}: {trade_key[:50]}... ---")
        
        # Get sequence data
        features = np.array([r['features'] for r in records], dtype=np.float32)
        labels = np.array([r['label'] for r in records], dtype=np.float32)
        prices = np.array([r['price'] for r in records], dtype=np.float32)
        
        # Truncate if too long
        max_len = min(len(features), 100)  # Show first 100 timesteps
        features = features[:max_len]
        labels = labels[:max_len]
        prices = prices[:max_len]
        
        # Pad for model
        seq_len = 256
        padded_features = np.zeros((seq_len, 6), dtype=np.float32)
        padded_features[:len(features)] = features
        
        # Get model predictions (single prediction per sequence)
        seq_tensor = torch.FloatTensor(padded_features).unsqueeze(0).to(device)
        
        with torch.no_grad():
            outputs = model(seq_tensor)
            seq_prob = torch.sigmoid(outputs[0]).squeeze().cpu().numpy()
        
        # Model gives single prediction for entire sequence
        
        # Find key positions
        min_price_idx = np.argmin(prices)
        max_label_idx = np.argmax(labels)
        avg_label = np.mean(labels)
        
        print(f"  Sequence length: {max_len}")
        print(f"  Min price at timestep {min_price_idx} ({min_price_idx/max_len:.3f}): {prices[min_price_idx]:.10f}")
        print(f"  Max label at timestep {max_label_idx} ({max_label_idx/max_len:.3f}): {labels[max_label_idx]:.3f}")
        print(f"  Average sequence label: {avg_label:.3f}")
        print(f"  Model prediction: {seq_prob:.3f}")
        print(f"  Would model fire (>0.7): {'YES' if seq_prob > 0.7 else 'NO'}")
        
        # Show first few timesteps
        print("  First 10 timesteps:")
        print("    Step | Price        | Label")
        for i in range(min(10, max_len)):
            marker = ""
            if i == min_price_idx:
                marker += " <-- MIN_PRICE"
            if i == max_label_idx:
                marker += " <-- MAX_LABEL"
            
            print(f"    {i:4d} | {prices[i]:.10f} | {labels[i]:.3f}{marker}")

def main():
    # Paths
    model_dir = "E:/crypto-one/crypto_one_ft/features/buy_model_500_enhanced"
    data_dir = "E:/crypto-one/crypto_one_ft/features/buy_sequences_500_enhanced"
    jsonl_path = "E:/crypto-one/buy_sequences_500_enhanced.jsonl"
    
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")
    
    # Load model
    print("Loading trained model...")
    model, meta = load_model(model_dir)
    print(f"Model loaded: {meta['num_features']} features, {meta['training_samples']} training samples")
    
    # Load detailed sequence data
    trades = load_enhanced_sequences(jsonl_path)
    
    # Analyze optimal timing patterns
    optimal_positions, optimal_labels = analyze_optimal_timing(trades)
    
    # Validate model predictions
    predictions, mse, mae, correlation = validate_model_predictions(model, data_dir, trades, device)
    
    # Analyze sequence-level predictions
    model_probs, optimal_labels_seq, min_price_positions = analyze_sequence_level_predictions(
        model, trades, device, fire_threshold=0.7
    )
    
    # Detailed sequence analysis
    detailed_sequence_analysis(model, trades, device, num_examples=3)
    
    print(f"\n=== VALIDATION SUMMARY ===")
    print(f"Model Performance:")
    print(f"  - MSE: {mse:.6f}")
    print(f"  - Correlation with labels: {correlation:.6f}")
    
    # Calculate sequence-level correlation
    seq_correlation = np.corrcoef(model_probs, optimal_labels_seq)[0, 1]
    print(f"  - Sequence-level correlation: {seq_correlation:.6f}")
    
    # Quality assessment
    fires = model_probs >= 0.7
    fire_quality = np.mean(optimal_labels_seq[fires]) if np.any(fires) else 0.0
    
    print(f"  - Quality when firing: {fire_quality:.3f}")
    print(f"  - Model learns optimal timing: {'YES' if seq_correlation > 0.4 and fire_quality > 0.6 else 'NEEDS IMPROVEMENT'}")

if __name__ == "__main__":
    main()