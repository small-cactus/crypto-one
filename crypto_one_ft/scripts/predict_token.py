#!/usr/bin/env python3
"""
Script to make predictions directly using the trained model.

Usage:
  python predict_token.py --token_mint <token_mint> [--price <price>] [...]

Example:
  python predict_token.py --token_mint EPjFWdd5AufqSSqeM2qN1xzybapC8G4wEGGkZwyTDt1v --price 0.00123
"""

import os
import sys
import argparse
import torch
import numpy as np
import joblib

# Add parent directory to path
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from models.ft_transformer import FTTransformer
from models.train import NUM_COLS

def load_model():
    """Load the trained model."""
    model_path = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "models", "ft.pt")
    if not os.path.exists(model_path):
        print(f"❌ Model file not found at {model_path}")
        return None
    
    # Determine device
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")
    
    # Initialize model with correct number of features
    num_features = len(NUM_COLS)
    print(f"Initializing model with {num_features} features")
    
    model = FTTransformer(num_numeric=num_features, cat_cardinalities=[32768])
    model.load_state_dict(torch.load(model_path, map_location=device))
    model.to(device)
    model.eval()
    
    print(f"✅ Loaded model with {sum(p.numel() for p in model.parameters()):,} parameters")
    return model, device

def predict(model, device, features):
    """Make a prediction using the model."""
    # Extract features in the correct order
    feature_values = []
    for col in NUM_COLS:
        value = features.get(col, 0.0)
        feature_values.append(value)
    
    # Convert to tensor
    num_tensor = torch.tensor([feature_values], dtype=torch.float32).to(device)
    
    # Hash token mint
    token_hash = hash(features.get("token_mint", "")) % 32768
    cat_tensor = torch.tensor([token_hash], dtype=torch.long).to(device)
    
    # Run inference
    with torch.no_grad():
        logits = model(num_tensor, [cat_tensor])
        probs = torch.softmax(logits, dim=1)
        pred_class = int(probs.argmax(1).item())
        confidence = float(probs[0, pred_class].item())
    
    # Map class to name
    class_names = ["Loss", "Neutral", "Profit"]
    
    result = {
        "class_id": pred_class,
        "class_name": class_names[pred_class],
        "confidence": confidence,
        "probabilities": {
            "loss": float(probs[0, 0].item()),
            "neutral": float(probs[0, 1].item()),
            "profit": float(probs[0, 2].item())
        }
    }
    
    return result

def main():
    # Define argument parser
    parser = argparse.ArgumentParser(description="Make predictions using the trained model")
    parser.add_argument("--token_mint", required=True, help="Token mint address")
    
    # Add arguments for all features
    for col in NUM_COLS:
        parser.add_argument(f"--{col}", type=float, help=f"Value for {col}")
    
    args = parser.parse_args()
    
    # Load the model
    model_result = load_model()
    if model_result is None:
        return
    
    model, device = model_result
    
    # Extract features from arguments
    features = {"token_mint": args.token_mint}
    for col in NUM_COLS:
        value = getattr(args, col, None)
        if value is not None:
            features[col] = value
    
    # Use default values for missing features
    default_features = {
        "price": 0.001,
        "liquidity": 50000,
        "volume_m5": 10000,
        "rsi14": 50,
        "trend5m": 0,
        "trend15m": 0,
        "macd_fast": 0,
        "macd_slow": 0,
        "macd_hist": 0,
        "buys_per_min": 5,
        "buyers_total_log": 3,
        "buyer_sell_gap": 10,
        "holders_log": 8,
        "top10_share": 0.6,
        "pair_age_log": 4
    }
    
    for col in NUM_COLS:
        if col not in features:
            features[col] = default_features.get(col, 0.0)
    
    # Print input features
    print("\n📊 Input Features:")
    for col in NUM_COLS:
        print(f"  {col}: {features[col]}")
    
    # Make prediction
    result = predict(model, device, features)
    
    # Print results
    print("\n🔮 Prediction:")
    print(f"  Class: {result['class_name']}")
    print(f"  Confidence: {result['confidence']:.2%}")
    print("\n  Probabilities:")
    for cls_name, prob in result['probabilities'].items():
        print(f"    {cls_name.capitalize()}: {prob:.2%}")

if __name__ == "__main__":
    main() 