#!/usr/bin/env python3
"""Convert JSONL buy sequences to model training format."""

import json
import numpy as np
import os
from collections import defaultdict

def convert_buy_sequences_to_training_data(jsonl_path, output_dir):
    """Convert JSONL buy sequences to numpy arrays for model training."""
    print(f"Converting {jsonl_path} to training format...")
    
    # Read all records
    records = []
    with open(jsonl_path, 'r') as f:
        for line in f:
            if line.strip():
                records.append(json.loads(line))
    
    print(f"Loaded {len(records)} buy sequence records")
    
    # Group by trade (user|mint|buy_tx)
    trades = defaultdict(list)
    for record in records:
        trade_key = f"{record['user']}|{record['mint']}|{record['buy_tx']}"
        trades[trade_key].append(record)
    
    print(f"Found {len(trades)} unique trades")
    
    # Extract feature names (excluding metadata)
    feature_names = [
        'price', 'volume_5m', 'vwap_distance', 'volume_accel',
        'trend5m', 'trend15m', 'price_delta_pct', 'price_velocity_3s',
        'price_accel', 'rsi14', 'rsi14_delta', 'macd_fast', 'macd_slow',
        'macd_hist', 'macd_hist_delta', 'buys_per_min', 'buyer_sell_gap',
        'liquidity', 'drawdown_5s', 'buyers_total', 'sellers_total',
        'buyers_total_log', 'sellers_total_log', 'age_min', 'pair_age_log',
        'seconds_elapsed'
    ]
    
    # Filter to features that exist in our data
    available_features = []
    sample_record = records[0]
    for feat in feature_names:
        if feat in sample_record:
            available_features.append(feat)
    
    print(f"Using {len(available_features)} features: {available_features}")
    
    # Convert trades to sequences
    sequences = []
    labels = []
    
    for trade_key, trade_records in trades.items():
        # Sort by current_slot to get chronological order
        trade_records.sort(key=lambda x: x['current_slot'])
        
        if len(trade_records) < 5:  # Skip very short trades
            continue
            
        # Find minimum price in this trade (optimal buy point)
        prices = [r['price'] for r in trade_records]
        min_price = min(prices)
        min_price_idx = prices.index(min_price)
        
        # Create sequence features
        sequence_features = []
        for record in trade_records:
            features = []
            for feat_name in available_features:
                val = record.get(feat_name, 0.0)
                features.append(float(val))
            sequence_features.append(features)
        
        sequence_array = np.array(sequence_features, dtype=np.float32)
        
        # Calculate optimal labels for each timestep
        sequence_labels = []
        for i, record in enumerate(trade_records):
            current_price = record['price']
            
            # Distance from optimal (minimum) price
            if min_price > 0:
                distance_from_optimal = (current_price - min_price) / min_price
            else:
                distance_from_optimal = 1.0
            
            # Optimal labeling (same logic as GrowingSequenceDataset)
            if distance_from_optimal <= 0.001:
                label = 0.95  # AT THE MINIMUM - PERFECT!
            elif distance_from_optimal <= 0.02:
                label = 0.90  # Within 2% of minimum - EXCELLENT
            elif distance_from_optimal <= 0.05:
                label = 0.80  # Within 5% of minimum - VERY GOOD  
            elif distance_from_optimal <= 0.10:
                label = 0.70  # Within 10% of minimum - GOOD
            elif distance_from_optimal <= 0.20:
                label = 0.60  # Within 20% of minimum - ACCEPTABLE
            else:
                # Far from minimum
                progress = i / len(trade_records)
                if i > min_price_idx and progress > 0.8:
                    label = 0.05  # MISSED optimal point - SEVERE PENALTY
                else:
                    label = 0.10  # Bad price, but still time
            
            sequence_labels.append(label)
        
        sequences.append(sequence_array)
        
        # Use average label for sequence (could also use min/max price outcome)
        avg_label = np.mean(sequence_labels)
        labels.append(avg_label)
    
    # Convert to numpy arrays
    print(f"Creating sequences for {len(sequences)} trades...")
    
    # Find max sequence length for padding
    max_len = max(len(seq) for seq in sequences)
    max_len = min(max_len, 256)  # Cap at 256 for memory efficiency
    
    print(f"Max sequence length: {max_len}")
    
    # Pad sequences to max length
    X = np.zeros((len(sequences), max_len, len(available_features)), dtype=np.float32)
    y = np.array(labels, dtype=np.float32)
    
    for i, seq in enumerate(sequences):
        seq_len = min(len(seq), max_len)
        X[i, :seq_len, :] = seq[:seq_len, :]
    
    print(f"Final shapes: X={X.shape}, y={y.shape}")
    print(f"Label distribution: mean={y.mean():.3f}, std={y.std():.3f}, min={y.min():.3f}, max={y.max():.3f}")
    
    # Save data
    os.makedirs(output_dir, exist_ok=True)
    
    np.save(os.path.join(output_dir, "X.npy"), X)
    np.save(os.path.join(output_dir, "y.npy"), y)
    
    # Save metadata
    meta = {
        "feature_names": available_features,
        "num_sequences": len(sequences),
        "max_seq_length": max_len,
        "num_features": len(available_features),
        "source": jsonl_path
    }
    
    with open(os.path.join(output_dir, "meta.json"), "w") as f:
        json.dump(meta, f, indent=2)
    
    print(f"Saved training data to {output_dir}")
    return X, y, available_features

if __name__ == "__main__":
    convert_buy_sequences_to_training_data(
        "E:/crypto-one/buy_sequences_10k_trades.jsonl",
        "E:/crypto-one/crypto_one_ft/features/buy_sequences_10k_trades"
    )