#!/usr/bin/env python3
"""Compare model buy decisions vs baseline human buy timing."""

import json
import numpy as np
import torch
import os
from collections import defaultdict
from models.ft_transformer_buy_binary import FTBuyBinaryModel

def load_trained_model(model_dir):
    """Load the trained binary model."""
    with open(os.path.join(model_dir, "model_meta.json"), "r") as f:
        meta = json.load(f)
    
    model = FTBuyBinaryModel(
        num_features=meta["num_features"],
        d_token=128,
        seq_len=meta["seq_len"],
        n_layers=4
    )
    
    model.load_state_dict(torch.load(os.path.join(model_dir, "best_model.pt"), map_location='cpu'))
    model.eval()
    
    return model, meta

def load_enhanced_sequences(jsonl_path, max_trades=100):
    """Load enhanced sequences and group by trade."""
    print(f"Loading sequences from {jsonl_path}...")
    
    records = []
    with open(jsonl_path, 'r') as f:
        for line in f:
            if line.strip():
                records.append(json.loads(line))
    
    print(f"Loaded {len(records)} records")
    
    # Group by trade
    trades = defaultdict(list)
    for record in records:
        trades[record['trade_key']].append(record)
    
    # Sort each trade by timestep and limit trades
    trade_list = []
    for trade_key, trade_records in list(trades.items())[:max_trades]:
        trade_records.sort(key=lambda x: x['timestep'])
        if len(trade_records) >= 10:  # Only trades with sufficient data
            trade_list.append((trade_key, trade_records))
    
    print(f"Using {len(trade_list)} trades for comparison")
    return trade_list

def simulate_baseline_strategy(trade_records):
    """Simulate baseline: buy at first timestep, sell at last."""
    buy_price = trade_records[0]['price']
    sell_price = trade_records[-1]['price']
    
    roi = (sell_price - buy_price) / buy_price
    return {
        'buy_timestep': 0,
        'buy_price': buy_price,
        'sell_price': sell_price,
        'roi': roi,
        'fired': True
    }

def simulate_model_strategy(trade_records, model, device, fire_threshold=0.5, min_seq_len=10):
    """Simulate model strategy: buy when model fires, sell at last."""
    
    # Convert trade to progressive sequences (like in training)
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
            buy_prob = probs[0, 1].item()  # BUY probability
        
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
        'roi': 0.0,  # No trade = no gain/loss
        'fired': False,
        'fire_prob': 0.0,
        'sequence_position': None
    }

def compare_strategies(trades, model, device, fire_threshold=0.5):
    """Compare baseline vs model strategies."""
    print(f"Comparing strategies with fire threshold {fire_threshold}...")
    
    baseline_results = []
    model_results = []
    
    for i, (trade_key, trade_records) in enumerate(trades):
        if i % 10 == 0:
            print(f"Processing trade {i+1}/{len(trades)}...")
        
        # Baseline strategy
        baseline_result = simulate_baseline_strategy(trade_records)
        baseline_results.append(baseline_result)
        
        # Model strategy
        model_result = simulate_model_strategy(trade_records, model, device, fire_threshold)
        model_results.append(model_result)
    
    return baseline_results, model_results

def analyze_results(baseline_results, model_results, fire_threshold):
    """Analyze and compare strategy results."""
    print(f"\n=== STRATEGY COMPARISON (Threshold: {fire_threshold}) ===")
    
    # Baseline stats
    baseline_rois = [r['roi'] for r in baseline_results]
    baseline_mean_roi = np.mean(baseline_rois)
    baseline_median_roi = np.median(baseline_rois)
    baseline_positive_rate = np.mean([roi > 0 for roi in baseline_rois])
    
    print(f"BASELINE (Human Buy Timing):")
    print(f"  Trades executed: {len(baseline_results)}")
    print(f"  Mean ROI: {baseline_mean_roi:.4f} ({baseline_mean_roi*100:.2f}%)")
    print(f"  Median ROI: {baseline_median_roi:.4f} ({baseline_median_roi*100:.2f}%)")
    print(f"  Positive ROI rate: {baseline_positive_rate:.3f} ({baseline_positive_rate*100:.1f}%)")
    
    # Model stats
    model_fired = [r for r in model_results if r['fired']]
    model_not_fired = [r for r in model_results if not r['fired']]
    
    print(f"\nMODEL (AI Buy Timing):")
    print(f"  Trades executed: {len(model_fired)} / {len(model_results)} ({len(model_fired)/len(model_results)*100:.1f}%)")
    print(f"  Trades skipped: {len(model_not_fired)}")
    
    if model_fired:
        model_rois = [r['roi'] for r in model_fired]
        model_mean_roi = np.mean(model_rois)
        model_median_roi = np.median(model_rois)
        model_positive_rate = np.mean([roi > 0 for roi in model_rois])
        
        print(f"  Mean ROI (executed trades): {model_mean_roi:.4f} ({model_mean_roi*100:.2f}%)")
        print(f"  Median ROI (executed trades): {model_median_roi:.4f} ({model_median_roi*100:.2f}%)")
        print(f"  Positive ROI rate: {model_positive_rate:.3f} ({model_positive_rate*100:.1f}%)")
        
        # Compare executed trades
        improvement = model_mean_roi - baseline_mean_roi
        print(f"\nPERFORMANCE COMPARISON:")
        print(f"  ROI Improvement: {improvement:.4f} ({improvement*100:.2f} percentage points)")
        print(f"  Baseline avg: {baseline_mean_roi*100:.2f}% -> Model avg: {model_mean_roi*100:.2f}%")
        
        if model_mean_roi > baseline_mean_roi:
            print(f"  MODEL WINS! {improvement*100:.2f}% better ROI")
        else:
            print(f"  Baseline wins by {abs(improvement)*100:.2f}%")
        
        # Win rate comparison
        model_wins = sum(1 for m, b in zip(model_fired, [baseline_results[i] for i, r in enumerate(model_results) if r['fired']]) 
                        if m['roi'] > b['roi'])
        win_rate = model_wins / len(model_fired)
        print(f"  Model wins {model_wins}/{len(model_fired)} trades ({win_rate*100:.1f}%)")
        
        # Timing analysis
        fire_positions = [r['sequence_position'] for r in model_fired]
        avg_fire_position = np.mean(fire_positions)
        print(f"  Average firing position: {avg_fire_position:.3f} ({avg_fire_position*100:.1f}% into sequence)")
        
    else:
        print(f"  No trades executed - model too conservative")
    
    # ROI distribution analysis
    if model_fired:
        print(f"\nROI DISTRIBUTION:")
        print(f"  Baseline: min={min(baseline_rois):.3f}, max={max(baseline_rois):.3f}, std={np.std(baseline_rois):.3f}")
        print(f"  Model:    min={min(model_rois):.3f}, max={max(model_rois):.3f}, std={np.std(model_rois):.3f}")
        
        # Show best and worst trades for each
        baseline_sorted = sorted(enumerate(baseline_rois), key=lambda x: x[1], reverse=True)
        model_sorted = sorted(enumerate([r['roi'] for r in model_fired]), key=lambda x: x[1], reverse=True)
        
        print(f"\nBEST TRADES:")
        print(f"  Baseline best: {baseline_sorted[0][1]*100:.2f}% ROI")
        print(f"  Model best:    {model_sorted[0][1]*100:.2f}% ROI")
        
        print(f"\nWORST TRADES:")
        print(f"  Baseline worst: {baseline_sorted[-1][1]*100:.2f}% ROI")
        print(f"  Model worst:    {model_sorted[-1][1]*100:.2f}% ROI")

def main():
    """Main comparison function."""
    # Paths
    model_dir = "E:/crypto-one/crypto_one_ft/features/buy_binary_model_test"
    jsonl_path = "E:/crypto-one/buy_sequences_500_enhanced.jsonl"
    
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")
    
    # Load trained model
    print("Loading trained binary model...")
    model, meta = load_trained_model(model_dir)
    model = model.to(device)
    print(f"Model loaded: {meta['final_pr_auc']:.4f} PR-AUC")
    
    # Load trade sequences
    trades = load_enhanced_sequences(jsonl_path, max_trades=50)
    
    # Test different thresholds
    thresholds = [0.3, 0.5, 0.7]
    
    for threshold in thresholds:
        baseline_results, model_results = compare_strategies(trades, model, device, threshold)
        analyze_results(baseline_results, model_results, threshold)
        print("\n" + "="*60 + "\n")

if __name__ == "__main__":
    main()