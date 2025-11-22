#!/usr/bin/env python3
"""Create progressive training dataset - sequences grow 1 timestep at a time like real trading."""

import json
import numpy as np
import os
from collections import defaultdict

def create_progressive_training_data(jsonl_path, output_dir, min_seq_len=10, max_window=256):
    """
    Create progressive training dataset with floating window.
    
    For each trade, we create multiple training examples:
    - [0:5] -> decision at timestep 4
    - [0:6] -> decision at timestep 5  
    - [0:7] -> decision at timestep 6
    - ...
    - [0:256] -> decision at timestep 255
    - [1:257] -> decision at timestep 256 (floating window)
    - [2:258] -> decision at timestep 257 (floating window)
    
    This simulates real trading with a recent data window.
    """
    print(f"Creating progressive training dataset from {jsonl_path}...")
    
    # Load all records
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
    
    # Sort each trade by timestep
    for trade_key in trades:
        trades[trade_key].sort(key=lambda x: x['timestep'])
    
    print(f"Found {len(trades)} unique trades")
    
    # Features from enhanced dataset
    feature_names = [
        'price', 'price_delta_pct', 'price_velocity_3s', 
        'price_accel', 'liquidity', 'drawdown_5s'
    ]
    
    # Create progressive sequences
    sequences = []
    labels = []
    sequence_info = []  # For debugging/analysis
    
    total_examples = 0
    
    for trade_key, trade_records in trades.items():
        if len(trade_records) < min_seq_len:
            continue
        
        # Get trade data
        prices = [r['price'] for r in trade_records]
        features_list = [r['features'] for r in trade_records]
        
        # Find minimum price (optimal buy point) in entire trade
        min_price = min(prices)
        min_price_idx = prices.index(min_price)
        
        # Create progressive sequences with sliding window
        for end_timestep in range(min_seq_len, len(trade_records)):
            current_timestep = end_timestep - 1  # Decision timestep (0-indexed)
            current_price = prices[current_timestep]
            
            # Calculate window start (sliding window logic)
            if end_timestep <= max_window:
                # Growing window: [0:end_timestep]
                window_start = 0
                seq_features = features_list[:end_timestep]
                seq_prices = prices[:end_timestep]
            else:
                # Sliding window: [end_timestep-max_window:end_timestep]
                window_start = end_timestep - max_window
                seq_features = features_list[window_start:end_timestep]
                seq_prices = prices[window_start:end_timestep]
            
            # Create binary label: should we BUY at current_timestep?
            # BUY if we're close to the optimal (minimum) price point
            distance_from_min = abs(current_price - min_price) / min_price if min_price > 0 else 1.0
            
            # Binary labeling logic
            if distance_from_min <= 0.02:  # Within 2% of minimum price
                label = 1  # BUY
            elif distance_from_min <= 0.05 and current_timestep <= min_price_idx + 2:  # Within 5% and near optimal timing
                label = 1  # BUY  
            elif current_timestep > min_price_idx and distance_from_min > 0.10:  # Missed the optimal point by >10%
                label = 0  # WAIT (too late)
            elif distance_from_min > 0.20:  # Too far from optimal price
                label = 0  # WAIT
            else:
                label = 0  # WAIT (default conservative)
            
            # Convert features to numpy array
            seq_array = np.array(seq_features, dtype=np.float32)
            
            sequences.append(seq_array)
            labels.append(label)
            
            # Store info for analysis
            sequence_info.append({
                'trade_key': trade_key,
                'end_timestep': end_timestep,
                'window_start': window_start,
                'window_size': len(seq_features),
                'current_price': current_price,
                'min_price': min_price,
                'distance_from_min': distance_from_min,
                'min_price_idx': min_price_idx,
                'label': label
            })
            
            total_examples += 1
    
    print(f"Created {total_examples} progressive training examples")
    
    # Analyze label distribution
    buy_count = sum(labels)
    wait_count = len(labels) - buy_count
    print(f"Label distribution: BUY={buy_count} ({buy_count/len(labels)*100:.1f}%), WAIT={wait_count} ({wait_count/len(labels)*100:.1f}%)")
    
    # Max sequence length is our window size
    actual_max_len = max(len(seq) for seq in sequences) if sequences else max_window
    max_len = min(actual_max_len, max_window)
    
    print(f"Max sequence length: {max_len} (window size: {max_window})")
    
    # Pad sequences
    num_features = len(feature_names)
    X = np.zeros((len(sequences), max_len, num_features), dtype=np.float32)
    y = np.array(labels, dtype=np.int64)  # Integer labels for classification
    
    for i, seq in enumerate(sequences):
        seq_len = min(len(seq), max_len)
        X[i, :seq_len, :] = seq[:seq_len, :]
    
    print(f"Final shapes: X={X.shape}, y={y.shape}")
    
    # Save data
    os.makedirs(output_dir, exist_ok=True)
    
    np.save(os.path.join(output_dir, "X.npy"), X)
    np.save(os.path.join(output_dir, "y.npy"), y)
    
    # Save metadata
    meta = {
        "feature_names": feature_names,
        "num_sequences": len(sequences),
        "max_seq_length": max_len,
        "num_features": num_features,
        "num_classes": 2,
        "class_names": ["WAIT", "BUY"],
        "label_distribution": {
            "BUY": int(buy_count),
            "WAIT": int(wait_count)
        },
        "source": jsonl_path,
        "training_type": "progressive_timestep"
    }
    
    with open(os.path.join(output_dir, "meta.json"), "w") as f:
        json.dump(meta, f, indent=2)
    
    # Save sequence info for analysis
    with open(os.path.join(output_dir, "sequence_info.json"), "w") as f:
        json.dump(sequence_info[:1000], f, indent=2)  # Save first 1000 for analysis
    
    print(f"Saved progressive training data to {output_dir}")
    
    # Show some examples
    print("\nFirst 10 examples:")
    for i in range(min(10, len(sequence_info))):
        info = sequence_info[i]
        print(f"  {i+1}: seq_len={X[i].sum(axis=1).nonzero()[0].shape[0]}, "
              f"price_dist={info['distance_from_min']:.3f}, "
              f"label={'BUY' if info['label']==1 else 'WAIT'}")
    
    return X, y, feature_names

def main():
    create_progressive_training_data(
        "E:/crypto-one/buy_sequences_500_enhanced.jsonl",
        "E:/crypto-one/crypto_one_ft/features/progressive_buy_500"
    )

if __name__ == "__main__":
    main()