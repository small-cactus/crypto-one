#!/usr/bin/env python3
"""Convert enhanced JSONL buy sequences to model training format."""

import json
import numpy as np
import os
from collections import defaultdict

def convert_enhanced_sequences_to_training_data(jsonl_path, output_dir):
    """Convert enhanced JSONL buy sequences to numpy arrays for model training."""
    print(f"Converting enhanced sequences from {jsonl_path}...")
    
    # Read all records
    records = []
    with open(jsonl_path, 'r') as f:
        for line in f:
            if line.strip():
                records.append(json.loads(line))
    
    print(f"Loaded {len(records)} training records")
    
    # Group by trade
    trades = defaultdict(list)
    for record in records:
        trades[record['trade_key']].append(record)
    
    print(f"Found {len(trades)} unique trades")
    
    # Convert trades to sequences
    sequences = []
    labels = []
    
    for trade_key, trade_records in trades.items():
        # Sort by timestep to ensure chronological order
        trade_records.sort(key=lambda x: x['timestep'])
        
        if len(trade_records) < 5:  # Skip very short trades
            continue
            
        # Create sequence features matrix
        sequence_features = []
        sequence_labels = []
        
        for record in trade_records:
            sequence_features.append(record['features'])
            sequence_labels.append(record['label'])
        
        sequences.append(np.array(sequence_features, dtype=np.float32))
        
        # Use average label for sequence
        avg_label = np.mean(sequence_labels)
        labels.append(avg_label)
    
    print(f"Created {len(sequences)} sequences for training")
    
    # Find max sequence length for padding
    max_len = max(len(seq) for seq in sequences)
    max_len = min(max_len, 256)  # Cap at 256 for memory efficiency
    
    print(f"Max sequence length: {max_len}")
    
    # Pad sequences to max length
    num_features = len(sequences[0][0])  # Number of features
    X = np.zeros((len(sequences), max_len, num_features), dtype=np.float32)
    y = np.array(labels, dtype=np.float32)
    
    for i, seq in enumerate(sequences):
        seq_len = min(len(seq), max_len)
        X[i, :seq_len, :] = seq[:seq_len, :]
    
    print(f"Final shapes: X={X.shape}, y={y.shape}")
    print(f"Label distribution: mean={y.mean():.3f}, std={y.std():.3f}, min={y.min():.3f}, max={y.max():.3f}")
    
    # Feature names from the Rust processor
    feature_names = [
        'price', 'price_delta_pct', 'price_velocity_3s', 
        'price_accel', 'liquidity', 'drawdown_5s'
    ]
    
    print(f"Features: {feature_names}")
    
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
        "source": jsonl_path,
        "processing": "enhanced_rust_processor"
    }
    
    with open(os.path.join(output_dir, "meta.json"), "w") as f:
        json.dump(meta, f, indent=2)
    
    print(f"Saved training data to {output_dir}")
    return X, y, feature_names

if __name__ == "__main__":
    convert_enhanced_sequences_to_training_data(
        "E:/crypto-one/buy_sequences_500_enhanced.jsonl",
        "E:/crypto-one/crypto_one_ft/features/buy_sequences_500_enhanced"
    )