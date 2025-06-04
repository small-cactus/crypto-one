#!/usr/bin/env python3
"""
Test the inference server with sample data.
"""

import requests
import json
import sys

def test_inference():
    """Test the inference server with sample token data."""
    base_url = "http://localhost:8000"
    
    # Check if server is running
    try:
        response = requests.get(f"{base_url}/health")
        if response.status_code != 200:
            print("❌ Server health check failed")
            return False
        print("✅ Server is healthy")
    except Exception as e:
        print(f"❌ Cannot connect to server: {e}")
        print("Make sure the inference server is running on port 8000")
        return False
    
    # Test prediction with sample data
    sample_trade = {
        "token_mint": "test_token_123",
        # Fast metrics
        "price": 0.001234,
        "volume_m5": 50000,
        "trend5m": 0.05,
        "trend15m": 0.02,
        "rsi14": 65.5,
        "macd_fast": 0.002,
        "macd_slow": 0.001,
        "macd_hist": 0.001,
        "buys_per_min": 12.5,
        "buyer_sell_gap": 0.3,
        # Slow metrics
        "liquidity": 100000,
        "buyers_total": 150,
        "sellers_total": 50,
        "age_min": 60,
        "buyers_total_log": 5.01,
        "pair_age_log": 4.09,
        "sellers_total_log": 3.91
    }
    
    try:
        response = requests.post(
            f"{base_url}/predict",
            json=sample_trade,
            headers={"Content-Type": "application/json"}
        )
        
        if response.status_code == 200:
            result = response.json()
            print("\n✅ Prediction successful!")
            print(f"   Class: {result['class_name']} (index: {result['cls']})")
            print(f"   Confidence: {result['conf']:.3f}")
            print(f"   Probabilities:")
            for class_name, prob in result['probabilities'].items():
                print(f"     - {class_name}: {prob:.3f}")
            return True
        else:
            print(f"❌ Prediction failed: {response.status_code}")
            print(f"   Response: {response.text}")
            return False
            
    except Exception as e:
        print(f"❌ Error making prediction: {e}")
        return False

if __name__ == "__main__":
    success = test_inference()
    sys.exit(0 if success else 1) 