#!/usr/bin/env python3
"""
PROPER MODEL EVALUATION - Focus ONLY on model predictions vs actual outcomes
Ignore raw data statistics - focus on: "When the model says BUY, what actually happens?"
"""

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from transformer_model import create_model
import json

def main():
    print("=== PROPER MODEL EVALUATION: PREDICTIONS vs ACTUAL OUTCOMES ===\n")
    
    # 1. Load the actual trained model
    print("1. Loading trained model...")
    try:
        model = create_model(
            input_dim=32, 
            hidden_dim=64, 
            num_layers=4, 
            num_heads=4, 
            num_groups=64, 
            hazard_horizon=30, 
            roi_horizon=10, 
            use_checkpointing=True, 
            max_minutes=30, 
            seconds_per_minute=60
        )
        model = model.double()
        model.load_state_dict(torch.load('best_model.pt', map_location='cpu'))
        model.eval()
        print("✓ Model loaded successfully")
    except Exception as e:
        print(f"✗ Error loading model: {e}")
        return
    
    # 2. Load the data
    print("\n2. Loading data files...")
    try:
        X = np.load('model_features.npy').astype(np.float64)  
        A = np.load('model_attention.npy').astype(np.float64) 
        metadata = pd.read_parquet('model_metadata.parquet') 
        
        print(f"✓ Features shape: {X.shape}")
        print(f"✓ Attention shape: {A.shape}")
        print(f"✓ Metadata rows: {len(metadata)}")
        print(f"✓ Metadata columns: {list(metadata.columns)}")
        
    except Exception as e:
        print(f"✗ Error loading data: {e}")
        return
    
    # 3. Examine metadata structure to find actual returns
    print("\n3. Examining metadata structure for actual returns...")
    print("Available columns:")
    for col in metadata.columns:
        print(f"  - {col}: {metadata[col].dtype}")
        if 'return' in col.lower():
            print(f"    Return column found: {col}")
            sample_values = metadata[col].dropna().head(5).tolist()
            print(f"    Sample values: {sample_values}")
    
    print(f"\nFirst few rows of metadata:")
    print(metadata.head())
    
    # 4. Get model predictions for first batch to understand output structure
    print("\n4. Testing model predictions...")
    try:
        batch_size = 10
        seq_batch = torch.tensor(X[:batch_size])
        att_batch = torch.tensor(A[:batch_size])
        
        with torch.no_grad():
            output = model(seq_batch, attention_weights=att_batch)
            
        print("Model output structure:")
        if isinstance(output, dict):
            for key, value in output.items():
                if isinstance(value, torch.Tensor):
                    print(f"  - {key}: {value.shape} (dtype: {value.dtype})")
                elif isinstance(value, dict):
                    print(f"  - {key}: dict with keys {list(value.keys())}")
                    for subkey, subvalue in value.items():
                        if isinstance(subvalue, torch.Tensor):
                            print(f"    - {subkey}: {subvalue.shape}")
        else:
            print(f"  Output type: {type(output)}, shape: {output.shape if hasattr(output, 'shape') else 'N/A'}")
            
    except Exception as e:
        print(f"✗ Error running model: {e}")
        import traceback
        traceback.print_exc()
        return
    
    print("\n=== ANALYSIS READY ===")
    print("Next step: Identify return columns and prediction outputs, then run proper evaluation")

if __name__ == "__main__":
    main()