#!/usr/bin/env python3
"""
Test script for burst aggregation inference to reduce false positives.
This implements the inference-time logic that requires consecutive high scores.
"""

import numpy as np
import torch
import json
import os
from models.ft_transformer_buy_soft import SoftProximityFTBuyModel

def load_test_data(jsonl_path: str, max_examples: int = 1000):
    """Load test sequences from soft proximity data."""
    print(f"Loading test data from {jsonl_path}...")
    
    trade_sequences = {}
    
    with open(jsonl_path, 'r') as f:
        for i, line in enumerate(f):
            if i >= max_examples:
                break
                
            if line.strip():
                data = json.loads(line)
                trade_key = data['trade_key']
                
                if trade_key not in trade_sequences:
                    trade_sequences[trade_key] = []
                
                trade_sequences[trade_key].append({
                    'end_timestep': data['end_timestep'],
                    'features': np.array(data['features'], dtype=np.float32),
                    'proximity_score': data['proximity_score'],
                    'current_price': data['current_price'],
                    'min_price': data['min_price'],
                    'min_price_idx': data['min_price_idx'],
                    'lifecycle_position': data['lifecycle_position']
                })
    
    # Sort sequences by timestep and keep only trades with enough data
    filtered_sequences = {}
    for trade_key, sequence in trade_sequences.items():
        if len(sequence) >= 10:  # Minimum sequence length
            sequence.sort(key=lambda x: x['end_timestep'])
            filtered_sequences[trade_key] = sequence
    
    print(f"Loaded {len(filtered_sequences)} trade sequences with sufficient data")
    return filtered_sequences

def test_burst_vs_single_predictions(model_path: str, test_data_path: str):
    """Compare single-step vs burst aggregation predictions."""
    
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
    
    model.load_state_dict(torch.load(model_path, map_location=device))
    model.eval()
    print("Model loaded successfully")
    
    # Load test sequences
    sequences = load_test_data(test_data_path, max_examples=5000)
    
    # Test different inference strategies
    single_results = []
    burst_results = []
    
    print("Testing inference strategies...")
    
    with torch.no_grad():
        for trade_idx, (trade_key, sequence) in enumerate(sequences.items()):
            if trade_idx >= 50:  # Limit for quick testing
                break
                
            if trade_idx % 10 == 0:
                print(f"Processing trade {trade_idx+1}/50...")
            
            # Extract proximity predictions for this sequence
            proximity_scores = []
            true_positions = []
            optimal_position = None
            
            for step in sequence:
                # Get features and pad/truncate to model's expected length
                features = step['features']
                if len(features) > 256:
                    features = features[-256:]  # Use recent timesteps
                else:
                    padded = np.zeros((256, features.shape[1]), dtype=np.float32)
                    padded[-len(features):] = features
                    features = padded
                
                # Get model prediction
                features_tensor = torch.FloatTensor(features).unsqueeze(0).to(device)
                predictions = model(features_tensor)
                proximity_score = predictions['proximity_score'].item()
                
                proximity_scores.append(proximity_score)
                true_positions.append(step['lifecycle_position'])
                
                # Track optimal position (closest to minimum price)
                if step['end_timestep'] - 1 == step['min_price_idx']:
                    optimal_position = len(proximity_scores) - 1
            
            if len(proximity_scores) < 3:
                continue
                
            proximity_tensor = torch.tensor(proximity_scores)
            
            # STRATEGY 1: Single-step threshold
            single_threshold = 0.05
            single_triggers = proximity_tensor >= single_threshold
            single_trigger_positions = torch.nonzero(single_triggers).flatten().tolist()
            
            # STRATEGY 2: Burst aggregation  
            burst_triggers = model.predict_buy_with_burst_aggregation(
                proximity_tensor, 
                threshold=0.03,      # Lower threshold for burst detection
                burst_length=3,      # Require 3 consecutive high scores
                min_burst_score=0.05 # At least one score must be >= 0.05
            )
            burst_trigger_positions = torch.nonzero(burst_triggers).flatten().tolist()
            
            # Evaluate both strategies
            if optimal_position is not None:
                # Distance from optimal timing
                single_distances = [abs(pos - optimal_position) for pos in single_trigger_positions]
                burst_distances = [abs(pos - optimal_position) for pos in burst_trigger_positions]
                
                single_best_distance = min(single_distances) if single_distances else float('inf')
                burst_best_distance = min(burst_distances) if burst_distances else float('inf')
                
                single_results.append({
                    'trade_key': trade_key,
                    'triggers': len(single_trigger_positions),
                    'best_distance': single_best_distance,
                    'triggered': len(single_trigger_positions) > 0
                })
                
                burst_results.append({
                    'trade_key': trade_key,
                    'triggers': len(burst_trigger_positions), 
                    'best_distance': burst_best_distance,
                    'triggered': len(burst_trigger_positions) > 0
                })
    
    # Analyze results
    print("\n" + "="*60)
    print("INFERENCE STRATEGY COMPARISON")
    print("="*60)
    
    single_trigger_rate = np.mean([r['triggered'] for r in single_results])
    burst_trigger_rate = np.mean([r['triggered'] for r in burst_results])
    
    single_avg_triggers = np.mean([r['triggers'] for r in single_results])
    burst_avg_triggers = np.mean([r['triggers'] for r in burst_results])
    
    # For trades that triggered, how close to optimal?
    single_triggered = [r for r in single_results if r['triggered']]
    burst_triggered = [r for r in burst_results if r['triggered']]
    
    single_avg_distance = np.mean([r['best_distance'] for r in single_triggered]) if single_triggered else 0
    burst_avg_distance = np.mean([r['best_distance'] for r in burst_triggered]) if burst_triggered else 0
    
    print(f"SINGLE-STEP THRESHOLD (>={single_threshold}):")
    print(f"  Trigger rate: {single_trigger_rate:.3f} ({len(single_triggered)}/{len(single_results)} trades)")
    print(f"  Avg triggers per trade: {single_avg_triggers:.2f}")
    print(f"  Avg distance from optimal: {single_avg_distance:.2f} timesteps")
    
    print(f"\nBURST AGGREGATION (3 consecutive, peak >=0.05):")
    print(f"  Trigger rate: {burst_trigger_rate:.3f} ({len(burst_triggered)}/{len(burst_results)} trades)")  
    print(f"  Avg triggers per trade: {burst_avg_triggers:.2f}")
    print(f"  Avg distance from optimal: {burst_avg_distance:.2f} timesteps")
    
    print(f"\nIMPROVEMENT:")
    precision_improvement = (burst_avg_triggers / single_avg_triggers) if single_avg_triggers > 0 else 1
    print(f"  False positive reduction: {(1 - precision_improvement)*100:.1f}%")
    print(f"  Trigger rate change: {(burst_trigger_rate - single_trigger_rate)*100:.1f} percentage points")
    
    if burst_avg_distance < single_avg_distance and len(burst_triggered) > 0:
        print(f"  ✓ Burst aggregation is more precise (closer to optimal)")
    elif len(burst_triggered) == 0:
        print(f"  ⚠ Burst aggregation too conservative (no triggers)")
    else:
        print(f"  ⚠ Single threshold performs better")
    
    return {
        'single_results': single_results,
        'burst_results': burst_results,
        'summary': {
            'single_trigger_rate': single_trigger_rate,
            'burst_trigger_rate': burst_trigger_rate,
            'single_avg_triggers': single_avg_triggers,
            'burst_avg_triggers': burst_avg_triggers,
            'single_avg_distance': single_avg_distance,
            'burst_avg_distance': burst_avg_distance
        }
    }

if __name__ == "__main__":
    model_path = "E:/crypto-one/crypto_one_ft/features/soft_proximity_model/best_model.pt"
    test_data_path = "E:/crypto-one/progressive_soft_500.jsonl"
    
    if not os.path.exists(model_path):
        print(f"Model not found at {model_path}")
        print("Please train the soft proximity model first")
    else:
        results = test_burst_vs_single_predictions(model_path, test_data_path)