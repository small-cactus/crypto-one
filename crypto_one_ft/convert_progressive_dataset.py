#!/usr/bin/env python3
"""Convert progressive JSONL dataset to binary classification training format."""

import json
import numpy as np
import os

def convert_progressive_to_training(jsonl_path, output_dir, max_examples=None):
    """
    Convert progressive JSONL to training arrays.
    
    Each JSONL record contains:
    - features: List of feature vectors for the sliding window
    - label: Binary label (0=WAIT, 1=BUY)
    """
    print(f"Converting progressive dataset from {jsonl_path}...")
    
    sequences = []
    labels = []
    sequence_info = []
    
    processed_count = 0
    buy_count = 0
    
    with open(jsonl_path, 'r') as f:
        for line in f:
            if line.strip():
                record = json.loads(line)
                
                # Extract data
                features = record['features']
                label = record['label']
                
                if label == 1:
                    buy_count += 1
                
                # Convert to numpy array
                seq_array = np.array(features, dtype=np.float32)
                sequences.append(seq_array)
                labels.append(label)
                
                # Store info for analysis
                sequence_info.append({
                    'end_timestep': record['end_timestep'],
                    'window_size': record['window_size'],
                    'distance': record.get('distance', 0.0),
                    'label': label
                })
                
                processed_count += 1
                
                if max_examples and processed_count >= max_examples:
                    break
                
                if processed_count % 100000 == 0:
                    print(f"Processed {processed_count} examples...")
    
    print(f"Converted {processed_count} progressive examples")
    
    wait_count = processed_count - buy_count
    print(f"Label distribution: BUY={buy_count} ({buy_count/processed_count*100:.1f}%), "
          f"WAIT={wait_count} ({wait_count/processed_count*100:.1f}%)")
    
    # Find max sequence length for padding
    max_len = max(len(seq) for seq in sequences)
    print(f"Max sequence length: {max_len}")
    
    # Pad sequences to same length
    num_features = len(sequences[0][0]) if sequences else 6
    X = np.zeros((len(sequences), max_len, num_features), dtype=np.float32)
    y = np.array(labels, dtype=np.int64)  # Integer labels for classification
    
    for i, seq in enumerate(sequences):
        seq_len = len(seq)
        X[i, :seq_len, :] = seq
    
    print(f"Final shapes: X={X.shape}, y={y.shape}")
    
    # Analyze sequence lengths
    seq_lengths = [len(seq) for seq in sequences]
    print(f"Sequence length stats: mean={np.mean(seq_lengths):.1f}, "
          f"std={np.std(seq_lengths):.1f}, min={np.min(seq_lengths)}, max={np.max(seq_lengths)}")
    
    # Save data
    os.makedirs(output_dir, exist_ok=True)
    
    np.save(os.path.join(output_dir, "X.npy"), X)
    np.save(os.path.join(output_dir, "y.npy"), y)
    
    # Feature names from Rust processor
    feature_names = [
        'price', 'price_delta_pct', 'price_velocity_3s', 
        'price_accel', 'liquidity', 'drawdown_5s'
    ]
    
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
        "training_type": "progressive_binary"
    }
    
    with open(os.path.join(output_dir, "meta.json"), "w") as f:
        json.dump(meta, f, indent=2)
    
    # Save sequence info for analysis (first 10k examples)
    analysis_info = sequence_info[:10000]
    with open(os.path.join(output_dir, "analysis.json"), "w") as f:
        json.dump(analysis_info, f, indent=2)
    
    print(f"Saved progressive training data to {output_dir}")
    
    # Show distribution by window size
    window_sizes = [info['window_size'] for info in sequence_info[:1000]]
    unique_sizes = sorted(set(window_sizes))
    print(f"Common window sizes: {unique_sizes[:10]}")
    
    return X, y, feature_names

def main():
    # Convert full dataset (may take a while due to size)
    # For testing, you can add max_examples=100000 to process subset
    convert_progressive_to_training(
        "E:/crypto-one/progressive_buy_500.jsonl",
        "E:/crypto-one/crypto_one_ft/features/progressive_binary_500"
    )

if __name__ == "__main__":
    main()