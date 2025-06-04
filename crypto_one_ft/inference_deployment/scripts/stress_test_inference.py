#!/usr/bin/env python3
"""Simple stress test for the inference API.

This script repeatedly sends sample requests to the running inference server.
Use it to reproduce crashes and capture logs.
"""
import requests
import time
import random

API_URL = "http://localhost:8000/predict"

SAMPLE_REQUEST = {
    "token_mint": "TEST_TOKEN",
    "price": 0.001,
    "volume_m5": 1000.0,
    "trend5m": 0.0,
    "trend15m": 0.0,
    "rsi14": 50.0,
    "macd_fast": 0.0,
    "macd_slow": 0.0,
    "macd_hist": 0.0,
    "buys_per_min": 1.0,
    "buyer_sell_gap": 0.0,
    "liquidity": 10000.0,
    "buyers_total": 10.0,
    "sellers_total": 5.0,
    "age_min": 60.0,
    "buyers_total_log": 2.3,
    "pair_age_log": 4.1,
    "sellers_total_log": 1.6,
}


def randomize_request(data: dict) -> dict:
    """Return a copy of *data* with small random noise."""
    req = data.copy()
    req["price"] *= 1 + random.uniform(-0.01, 0.01)
    req["volume_m5"] *= 1 + random.uniform(-0.1, 0.1)
    req["trend5m"] = random.uniform(-0.05, 0.05)
    req["trend15m"] = random.uniform(-0.05, 0.05)
    req["rsi14"] = random.uniform(30, 70)
    req["buys_per_min"] = random.uniform(0.5, 2)
    return req


def main(iterations: int = 600, delay: float = 1.0):
    for i in range(iterations):
        try:
            payload = randomize_request(SAMPLE_REQUEST)
            resp = requests.post(API_URL, json=payload, timeout=5)
            if resp.status_code != 200:
                print(f"Error {resp.status_code}: {resp.text}")
            else:
                print(".", end="", flush=True)
        except Exception as e:
            print(f"Request failed: {e}")
        time.sleep(delay)
    print("\nDone")


if __name__ == "__main__":
    main()
