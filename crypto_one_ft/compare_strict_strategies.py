#!/usr/bin/env python3
"""Compare strict model vs baseline human buy timing."""

import json
import numpy as np
import torch
import os
from collections import defaultdict
from models.ft_transformer_buy_contrastive import ContrastiveFTBuyModel

def load_strict_model(model_dir):
    """Load the strict trained model."""
    model = ContrastiveFTBuyModel(
        num_features=6,
        d_token=64,
        seq_len=256,
        n_layers=2,
        embedding_dim=64
    )
    
    model.load_state_dict(torch.load(os.path.join(model_dir, "model.pt"), map_location='cpu'))
    model.eval()
    
    return model

def simulate_model_strategy_strict(trade_records, model, device, fire_threshold=0.5, min_seq_len=10):
    """Simulate strict model strategy."""
    
    # Convert trade to progressive sequences
    for end_timestep in range(min_seq_len, len(trade_records)):
        current_timestep = end_timestep - 1
        current_price = trade_records[current_timestep]['price']
        
        # Create sliding window features (max 256)
        window_start = max(0, end_timestep - 256)
        sequence_features = []
        
        for i in range(window_start, end_timestep):
            sequence_features.append(trade_records[i]['features'])
        
        # Pad sequence to 256
        seq_array = np.array(sequence_features, dtype=np.float32)
        padded_seq = np.zeros((256, 6), dtype=np.float32)
        seq_len = min(len(seq_array), 256)
        padded_seq[:seq_len, :] = seq_array[:seq_len, :]
        
        # Run model
        seq_tensor = torch.FloatTensor(padded_seq).unsqueeze(0).to(device)
        with torch.no_grad():
            probs = model.predict_proba(seq_tensor)
            buy_prob = probs[0, 1].item()
        
        # Check if model fires
        if buy_prob >= fire_threshold:
            sell_price = trade_records[-1]['price']
            roi = (sell_price - current_price) / current_price
            
            return {
                'buy_timestep': current_timestep,
                'buy_price': current_price,
                'sell_price': sell_price,
                'roi': roi,
                'fired': True,
                'fire_prob': buy_prob,
                'sequence_position': current_timestep / len(trade_records)
            }
    
    # Model never fired
    return {
        'buy_timestep': -1,
        'buy_price': None,
        'sell_price': None,
        'roi': 0.0,
        'fired': False,
        'fire_prob': 0.0,
        'sequence_position': None
    }

def load_enhanced_sequences(jsonl_path, max_trades=100):
    """Load sequences for testing."""
    print(f"Loading sequences from {jsonl_path}...")
    
    records = []
    with open(jsonl_path, 'r') as f:
        for line in f:
            if line.strip():
                records.append(json.loads(line))
    
    # Group by trade
    trades = defaultdict(list)
    for record in records:
        trades[record['trade_key']].append(record)
    
    # Sort and limit trades
    trade_list = []
    for trade_key, trade_records in list(trades.items())[:max_trades]:
        trade_records.sort(key=lambda x: x['timestep'])
        if len(trade_records) >= 10:
            trade_list.append((trade_key, trade_records))
    
    print(f"Using {len(trade_list)} trades for comparison")
    return trade_list

def analyze_strict_results(baseline_results, model_results, threshold):
    """Analyze results of strict model."""
    print(f"STRICT MODEL COMPARISON (Threshold: {threshold})")
    
    # Baseline stats
    baseline_rois = [r['roi'] for r in baseline_results]
    baseline_mean_roi = np.mean(baseline_rois)
    baseline_positive_rate = np.mean([roi > 0 for roi in baseline_rois])
    
    print(f"BASELINE (Human Buy Timing):")
    print(f"  Mean ROI: {baseline_mean_roi:.4f} ({baseline_mean_roi*100:.2f}%)")
    print(f"  Positive rate: {baseline_positive_rate:.3f} ({baseline_positive_rate*100:.1f}%)")
    
    # Model stats
    model_fired = [r for r in model_results if r['fired']]
    model_not_fired = [r for r in model_results if not r['fired']]
    
    print(f"STRICT MODEL:")
    print(f"  Trades executed: {len(model_fired)} / {len(model_results)} ({len(model_fired)/len(model_results)*100:.1f}%)")
    print(f"  Trades skipped: {len(model_not_fired)}")
    
    if model_fired:
        model_rois = [r['roi'] for r in model_fired]
        model_mean_roi = np.mean(model_rois)
        model_positive_rate = np.mean([roi > 0 for roi in model_rois])
        
        print(f"  Mean ROI (executed): {model_mean_roi:.4f} ({model_mean_roi*100:.2f}%)")
        print(f"  Positive rate: {model_positive_rate:.3f} ({model_positive_rate*100:.1f}%)")
        
        # Compare executed trades
        improvement = model_mean_roi - baseline_mean_roi
        print(f"PERFORMANCE:")
        print(f"  ROI Improvement: {improvement:.4f} ({improvement*100:.2f} percentage points)")
        
        if model_mean_roi > baseline_mean_roi:
            print(f"  STRICT MODEL WINS! {improvement*100:.2f}% better ROI")
        else:
            print(f"  Baseline wins by {abs(improvement)*100:.2f}%")
        
        # Timing analysis
        fire_positions = [r['sequence_position'] for r in model_fired]
        avg_fire_position = np.mean(fire_positions)
        print(f"  Average firing position: {avg_fire_position:.3f} ({avg_fire_position*100:.1f}% into sequence)")
        
        # Best trades
        if model_rois:
            print(f"  Best model trade: {max(model_rois)*100:.2f}% ROI")
            print(f"  Worst model trade: {min(model_rois)*100:.2f}% ROI")
            
    else:
        print(f"  No trades executed - too conservative")

def main():
    """Main comparison."""
    model_dir = "E:/crypto-one/crypto_one_ft/features/buy_simple_strict_test"
    jsonl_path = "E:/crypto-one/buy_sequences_500_enhanced.jsonl"
    
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")
    
    # Load strict model
    print("Loading strict trained model...")
    model = load_strict_model(model_dir)
    model = model.to(device)
    
    # Load trades
    trades = load_enhanced_sequences(jsonl_path, max_trades=50)
    
    # Test different thresholds
    thresholds = [0.1, 0.3, 0.5, 0.7]
    
    for threshold in thresholds:
        print("="*60)
        
        baseline_results = []
        model_results = []
        
        for trade_key, trade_records in trades:
            # Baseline: buy at first timestep
            buy_price = trade_records[0]['price']
            sell_price = trade_records[-1]['price']
            baseline_roi = (sell_price - buy_price) / buy_price
            baseline_results.append({'roi': baseline_roi})
            
            # Model strategy
            model_result = simulate_model_strategy_strict(trade_records, model, device, threshold)
            model_results.append(model_result)
        
        analyze_strict_results(baseline_results, model_results, threshold)
        print()

if __name__ == "__main__":
    main()