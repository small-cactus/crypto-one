#!/usr/bin/env python3
"""
Test script to verify the inference server is working correctly.
Sends a sample request to the inference server and displays the response.
"""

import requests
import json
import argparse
import time
import sys

def test_inference(host="localhost", port=8000):
    """Test the inference server with a sample request."""
    url = f"http://{host}:{port}/predict"
    
    # Sample data representing a trade
    sample_data = {
        "token_mint": "EPjFWdd5AufqSSqeM2qN1xzybapC8G4wEGGkZwyTDt1v",  # USDC token
        "price": 0.00123,
        "liquidity": 50000,
        "volume_m5": 10000,
        "rsi14": 55.5,
        "trend5m": 0.5,
        "trend15m": 0.2,
        "macd_fast": 0.0012,
        "macd_slow": 0.0011,
        "macd_hist": 0.0001,
        "buys_per_min": 5.2,
        "buyers_total_log": 3.4,
        "buyer_sell_gap": 15,
        "holders_log": 8.7,
        "top10_share": 0.65,
        "pair_age_log": 4.5
    }
    
    print(f"🔄 Sending request to {url}")
    print(f"Request data:")
    print(json.dumps(sample_data, indent=2))
    
    try:
        response = requests.post(url, json=sample_data)
        
        if response.status_code == 200:
            result = response.json()
            print("\n✅ Prediction received successfully!")
            print(f"Response data:")
            print(json.dumps(result, indent=2))
            
            # Interpret result
            class_names = ["Loss", "Neutral", "Profit"]
            pred_class = result["cls"]
            conf = result["conf"]
            print(f"\n📊 Prediction Summary:")
            print(f"  Class: {class_names[pred_class]}")
            print(f"  Confidence: {conf:.2%}")
            print(f"  Class probabilities:")
            for cls_name, prob in result["probabilities"].items():
                print(f"    {cls_name.capitalize()}: {prob:.2%}")
                
            return True
        else:
            print(f"❌ Error: Server returned status code {response.status_code}")
            print(f"Response: {response.text}")
            return False
            
    except requests.exceptions.ConnectionError:
        print(f"❌ Connection error: Could not connect to {url}")
        print("Make sure the inference server is running.")
        return False
    except Exception as e:
        print(f"❌ Error: {e}")
        return False

def main():
    parser = argparse.ArgumentParser(description="Test the inference server")
    parser.add_argument("--host", default="localhost", help="Host of the inference server")
    parser.add_argument("--port", type=int, default=8000, help="Port of the inference server")
    parser.add_argument("--wait", action="store_true", help="Wait for the server to start")
    
    args = parser.parse_args()
    
    if args.wait:
        print("Waiting for server to start (up to 30 seconds)...")
        health_url = f"http://{args.host}:{args.port}/health"
        max_attempts = 30
        
        for attempt in range(max_attempts):
            try:
                response = requests.get(health_url)
                if response.status_code == 200 and response.json().get("status") == "healthy":
                    print("Server is ready!")
                    break
            except:
                pass
            
            time.sleep(1)
            sys.stdout.write(f"\rWaiting for server... {attempt+1}/{max_attempts}")
            sys.stdout.flush()
        
        print()  # Add newline after waiting
    
    test_inference(args.host, args.port)

if __name__ == "__main__":
    main() 