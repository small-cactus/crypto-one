#!/usr/bin/env python3
"""
Run the inference server for the newly trained model.
This script creates and starts the FastAPI server that serves predictions
from our trained model.
"""

import os
import sys
import subprocess
import argparse
from pathlib import Path
import torch

# Add parent directory to path
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from models.inference_server import app
from models.ft_transformer import FTTransformer

def check_model_exists():
    """Check if the required model files exist."""
    base_dir = Path(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    model_path = base_dir / "models" / "ft.pt"
    scaler_path = base_dir / "features" / "scalers.pkl"
    
    if not model_path.exists():
        print(f"❌ Model file not found at {model_path}")
        print("Please train the model first using 'python models/train.py'")
        return False
    
    if not scaler_path.exists():
        print(f"❌ Scaler file not found at {scaler_path}")
        print("Please build features first using 'python features/feature_builder.py'")
        return False
    
    print("✅ Found model and scaler files")
    return True

def prepare_model():
    """Prepare the model with the correct number of features."""
    if not check_model_exists():
        return False
    
    try:
        # Import the actual NUM_COLS from the training script
        from models.train import NUM_COLS
        
        # Update the inference server's NUM_COLS to match
        import models.inference_server
        models.inference_server.NUM_COLS = NUM_COLS
        
        print(f"✅ Updated inference server to use the correct {len(NUM_COLS)} features")
        return True
    except Exception as e:
        print(f"❌ Failed to prepare model: {e}")
        import traceback
        traceback.print_exc()
        return False

def run_server(host="0.0.0.0", port=8000, reload=False):
    """Run the FastAPI server."""
    if not prepare_model():
        return
    
    print(f"🚀 Starting inference server on http://{host}:{port}")
    print("Press Ctrl+C to stop the server")
    
    try:
        import uvicorn
        uvicorn.run(
            "models.inference_server:app", 
            host=host, 
            port=port, 
            reload=reload,
            log_level="info"
        )
    except ImportError:
        print("❌ uvicorn not found. Please install it using 'pip install uvicorn'")

def create_distilled_model():
    """Create a distilled model for faster inference."""
    if not prepare_model():
        return
    
    print("🔄 Creating distilled model for faster inference...")
    try:
        from models.distill import distill
        distill()
        print("✅ Distilled model created successfully")
    except Exception as e:
        print(f"❌ Failed to create distilled model: {e}")

def main():
    parser = argparse.ArgumentParser(description="Run the inference server")
    parser.add_argument("--host", default="0.0.0.0", help="Host to bind the server to")
    parser.add_argument("--port", type=int, default=8000, help="Port to bind the server to")
    parser.add_argument("--reload", action="store_true", help="Enable auto-reload on code changes")
    parser.add_argument("--distill", action="store_true", help="Create a distilled model before starting")
    
    args = parser.parse_args()
    
    if args.distill:
        create_distilled_model()
    
    run_server(args.host, args.port, args.reload)

if __name__ == "__main__":
    main() 