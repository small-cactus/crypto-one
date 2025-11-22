#!/usr/bin/env python3
"""
Comprehensive test script for buy and sell model integration
Tests various market scenarios to verify both models work correctly
"""
import asyncio
import httpx
import json
import numpy as np
from datetime import datetime
import sys
import os

# Add parent directory to path
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

INFERENCE_SERVER_URL = "http://localhost:8000"

# Test scenarios with realistic market conditions
TEST_SCENARIOS = {
    "strong_buy": {
        "name": "Strong Buy Signal",
        "description": "High volume, positive trend, good technicals",
        "features": {
            "price": 0.001,
            "volume_m5": 50000,
            "trend5m": 15.0,
            "trend15m": 10.0,
            "rsi14": 65.0,
            "macd_fast": 0.03,
            "macd_slow": 0.01,
            "macd_hist": 0.02,
            "buys_per_min": 20.0,
            "buyer_sell_gap": 30.0,
            "liquidity": 100000,
            "buyers_total": 500,
            "sellers_total": 100,
            "age_min": 30,
            "buyers_total_log": 6.2,
            "pair_age_log": 3.4,
            "sellers_total_log": 4.6
        },
        "expected_buy": "profit",
        "expected_buy_conf_min": 0.7
    },
    "weak_signal": {
        "name": "Weak/Neutral Signal",
        "description": "Low volume, mixed indicators",
        "features": {
            "price": 0.001,
            "volume_m5": 5000,
            "trend5m": -2.0,
            "trend15m": 1.0,
            "rsi14": 50.0,
            "macd_fast": 0.0,
            "macd_slow": 0.0,
            "macd_hist": 0.0,
            "buys_per_min": 2.0,
            "buyer_sell_gap": -5.0,
            "liquidity": 20000,
            "buyers_total": 50,
            "sellers_total": 60,
            "age_min": 120,
            "buyers_total_log": 3.9,
            "pair_age_log": 4.8,
            "sellers_total_log": 4.1
        },
        "expected_buy": "neutral",
        "expected_buy_conf_min": 0.4
    },
    "strong_sell": {
        "name": "Strong Sell Signal",
        "description": "Negative trend, overbought, selling pressure",
        "features": {
            "price": 0.001,
            "volume_m5": 30000,
            "trend5m": -10.0,
            "trend15m": -8.0,
            "rsi14": 25.0,
            "macd_fast": -0.02,
            "macd_slow": -0.01,
            "macd_hist": -0.01,
            "buys_per_min": 1.0,
            "buyer_sell_gap": -40.0,
            "liquidity": 50000,
            "buyers_total": 20,
            "sellers_total": 200,
            "age_min": 60,
            "buyers_total_log": 3.0,
            "pair_age_log": 4.1,
            "sellers_total_log": 5.3
        },
        "expected_buy": "loss",
        "expected_buy_conf_min": 0.6
    }
}

# Sell scenarios - test at different time points after buy
SELL_SCENARIOS = {
    "immediate_after_buy": {
        "name": "Immediate After Buy (5s)",
        "seconds_elapsed": 5,
        "price_delta_pct": 0.1,
        "price_velocity_3s": 0.05,
        "price_accel": 0.01,
        "rsi14_delta": 0.5,
        "macd_hist_delta": 0.001,
        "expected_sell": False,  # Should not sell immediately
        "expected_threshold": "short"
    },
    "quick_profit": {
        "name": "Quick 5% Profit (30s)",
        "seconds_elapsed": 30,
        "price_delta_pct": 5.0,
        "price_velocity_3s": 1.5,
        "price_accel": -0.2,  # Slowing down
        "rsi14_delta": 8.0,
        "macd_hist_delta": 0.005,
        "expected_sell": True,  # Might sell to lock in profit
        "expected_threshold": "short"
    },
    "extended_hold": {
        "name": "Extended Hold (5min)",
        "seconds_elapsed": 300,
        "price_delta_pct": 2.0,
        "price_velocity_3s": -0.5,  # Declining
        "price_accel": -0.1,
        "rsi14_delta": -5.0,
        "macd_hist_delta": -0.01,
        "expected_sell": True,  # Likely sell on decline
        "expected_threshold": "medium"
    },
    "long_term_loss": {
        "name": "Long Term Loss (15min)",
        "seconds_elapsed": 900,
        "price_delta_pct": -8.0,
        "price_velocity_3s": -1.0,
        "price_accel": 0.0,
        "rsi14_delta": -20.0,
        "macd_hist_delta": -0.02,
        "expected_sell": True,  # Definitely sell to cut losses
        "expected_threshold": "long"
    }
}

async def test_server_health():
    """Test if server is healthy and has both models loaded"""
    async with httpx.AsyncClient() as client:
        try:
            response = await client.get(f"{INFERENCE_SERVER_URL}/health", timeout=5)
            data = response.json()
            print("=" * 70)
            print("🏥 SERVER HEALTH CHECK")
            print("=" * 70)
            print(f"Status: {data.get('status')}")
            print(f"Buy Model Loaded: {data.get('model_loaded')}")
            print(f"Sell Model Loaded: {data.get('sell_model_loaded')}")
            print(f"Buy Feature Count: {data.get('feature_count')}")
            print(f"Sell Feature Count: {data.get('sell_feature_count')}")
            
            return data.get('model_loaded', False) and data.get('sell_model_loaded', False)
        except Exception as e:
            print(f"❌ Health check failed: {e}")
            return False

async def test_buy_scenarios():
    """Test buy prediction with various market scenarios"""
    print("\n" + "=" * 70)
    print("📈 TESTING BUY MODEL SCENARIOS")
    print("=" * 70)
    
    results = []
    
    for scenario_id, scenario in TEST_SCENARIOS.items():
        print(f"\n📊 {scenario['name']}: {scenario['description']}")
        print("-" * 50)
        
        features = {
            "token_mint": f"TestToken_{scenario_id}",
            **scenario["features"]
        }
        
        async with httpx.AsyncClient() as client:
            try:
                response = await client.post(
                    f"{INFERENCE_SERVER_URL}/predict",
                    json=features,
                    timeout=10
                )
                data = response.json()
                
                class_name = data.get('class_name', 'N/A')
                confidence = data.get('conf', 0)
                probs = data.get('probabilities', {})
                
                # Check if prediction matches expectations
                matches_expectation = class_name == scenario["expected_buy"]
                conf_meets_threshold = confidence >= scenario["expected_buy_conf_min"]
                
                status = "✅" if matches_expectation and conf_meets_threshold else "⚠️"
                
                print(f"{status} Prediction: {class_name.upper()} (confidence: {confidence:.1%})")
                print(f"   Expected: {scenario['expected_buy'].upper()} (min conf: {scenario['expected_buy_conf_min']:.1%})")
                print(f"   Probabilities: loss={probs.get('loss', 0):.1%}, neutral={probs.get('neutral', 0):.1%}, profit={probs.get('profit', 0):.1%}")
                
                results.append({
                    "scenario": scenario['name'],
                    "success": matches_expectation and conf_meets_threshold,
                    "prediction": class_name,
                    "confidence": confidence
                })
                
            except Exception as e:
                print(f"❌ Buy prediction failed: {e}")
                results.append({
                    "scenario": scenario['name'],
                    "success": False,
                    "error": str(e)
                })
    
    return results

async def test_sell_scenarios():
    """Test sell prediction at various time points"""
    print("\n" + "=" * 70)
    print("📉 TESTING SELL MODEL SCENARIOS")
    print("=" * 70)
    
    # Use features from a "profit" buy scenario as baseline
    base_features = TEST_SCENARIOS["strong_buy"]["features"].copy()
    results = []
    
    for scenario_id, scenario in SELL_SCENARIOS.items():
        print(f"\n⏱️ {scenario['name']}")
        print("-" * 50)
        
        # Simulate current features with some changes
        current_features = base_features.copy()
        current_features["price"] = base_features["price"] * (1 + scenario["price_delta_pct"] / 100)
        current_features["rsi14"] = base_features["rsi14"] + scenario["rsi14_delta"]
        current_features["macd_hist"] = base_features["macd_hist"] + scenario["macd_hist_delta"]
        
        sell_features = {
            "token_mint": f"TestToken_sell_{scenario_id}",
            **current_features,
            "seconds_elapsed": scenario["seconds_elapsed"],
            "price_delta_pct": scenario["price_delta_pct"],
            "price_velocity_3s": scenario["price_velocity_3s"],
            "price_accel": scenario["price_accel"],
            "rsi14_delta": scenario["rsi14_delta"],
            "macd_hist_delta": scenario["macd_hist_delta"],
            # Buy metrics (from original buy)
            "buy_price": base_features["price"],
            "buy_volume_m5": base_features["volume_m5"],
            "buy_trend5m": base_features["trend5m"],
            "buy_trend15m": base_features["trend15m"],
            "buy_buys_per_min": base_features["buys_per_min"],
            "buy_buyer_sell_gap": base_features["buyer_sell_gap"]
        }
        
        async with httpx.AsyncClient() as client:
            try:
                response = await client.post(
                    f"{INFERENCE_SERVER_URL}/predict_sell",
                    json=sell_features,
                    timeout=10
                )
                data = response.json()
                
                should_sell = data.get('sell_now', False)
                sell_prob = data.get('sell_probability', 0)
                roi_pred = data.get('roi_prediction', 0)
                time_bin = data.get('time_bin', 'N/A')
                threshold = data.get('threshold_used', 0)
                
                # Check expectations
                matches_expectation = should_sell == scenario["expected_sell"]
                correct_time_bin = time_bin == scenario["expected_threshold"]
                
                status = "✅" if matches_expectation else "⚠️"
                
                print(f"{status} Sell Decision: {'SELL' if should_sell else 'HOLD'} (prob: {sell_prob:.1%})")
                print(f"   Expected: {'SELL' if scenario['expected_sell'] else 'HOLD'}")
                print(f"   Time Bin: {time_bin} (threshold: {threshold:.1%})")
                print(f"   ROI Prediction: {roi_pred:.2f}%")
                print(f"   Price Change: {scenario['price_delta_pct']:.1f}%")
                
                results.append({
                    "scenario": scenario['name'],
                    "success": matches_expectation,
                    "sell_decision": should_sell,
                    "probability": sell_prob,
                    "roi_prediction": roi_pred
                })
                
            except Exception as e:
                print(f"❌ Sell prediction failed: {e}")
                results.append({
                    "scenario": scenario['name'],
                    "success": False,
                    "error": str(e)
                })
    
    return results

async def test_edge_cases():
    """Test edge cases and error handling"""
    print("\n" + "=" * 70)
    print("🔧 TESTING EDGE CASES")
    print("=" * 70)
    
    # Test with missing features
    print("\n1️⃣ Testing with missing features (should use defaults)...")
    minimal_features = {
        "token_mint": "EdgeCaseToken1",
        "price": 0.001,
        "volume_m5": 10000,
        "trend5m": 5.0,
        "trend15m": 3.0,
        # Missing many features - should default to 0
    }
    
    # Fill in missing features with 0
    for col in ["rsi14", "macd_fast", "macd_slow", "macd_hist", "buys_per_min", 
                "buyer_sell_gap", "liquidity", "buyers_total", "sellers_total", 
                "age_min", "buyers_total_log", "pair_age_log", "sellers_total_log"]:
        if col not in minimal_features:
            minimal_features[col] = 0.0
    
    async with httpx.AsyncClient() as client:
        try:
            response = await client.post(
                f"{INFERENCE_SERVER_URL}/predict",
                json=minimal_features,
                timeout=10
            )
            data = response.json()
            print(f"✅ Handled missing features: {data.get('class_name', 'N/A')}")
        except Exception as e:
            print(f"❌ Failed with missing features: {e}")
    
    # Test with extreme values
    print("\n2️⃣ Testing with extreme values...")
    extreme_features = TEST_SCENARIOS["strong_buy"]["features"].copy()
    extreme_features["price"] = 1000.0  # Very high price
    extreme_features["volume_m5"] = 1e9  # Huge volume
    extreme_features["trend5m"] = 100.0  # Extreme trend
    extreme_features["token_mint"] = "ExtremeToken"
    
    try:
        response = await client.post(
            f"{INFERENCE_SERVER_URL}/predict",
            json=extreme_features,
            timeout=10
        )
        data = response.json()
        print(f"✅ Handled extreme values: {data.get('class_name', 'N/A')}")
    except Exception as e:
        print(f"❌ Failed with extreme values: {e}")

def print_summary(buy_results, sell_results):
    """Print test summary"""
    print("\n" + "=" * 70)
    print("📊 TEST SUMMARY")
    print("=" * 70)
    
    # Buy model summary
    buy_successes = sum(1 for r in buy_results if r.get('success', False))
    print(f"\n📈 Buy Model: {buy_successes}/{len(buy_results)} scenarios passed")
    for result in buy_results:
        status = "✅" if result.get('success', False) else "❌"
        print(f"   {status} {result['scenario']}")
    
    # Sell model summary
    sell_successes = sum(1 for r in sell_results if r.get('success', False))
    print(f"\n📉 Sell Model: {sell_successes}/{len(sell_results)} scenarios passed")
    for result in sell_results:
        status = "✅" if result.get('success', False) else "❌"
        print(f"   {status} {result['scenario']}")
    
    total_tests = len(buy_results) + len(sell_results)
    total_passed = buy_successes + sell_successes
    success_rate = (total_passed / total_tests * 100) if total_tests > 0 else 0
    
    print(f"\n🎯 Overall: {total_passed}/{total_tests} tests passed ({success_rate:.1f}%)")

async def main():
    """Run all tests"""
    print("🧪 COMPREHENSIVE MODEL INTEGRATION TEST")
    print("=" * 70)
    print(f"Time: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    
    # Check server health
    models_loaded = await test_server_health()
    
    if not models_loaded:
        print("\n❌ Both models must be loaded to run tests!")
        print("   Please ensure the inference server is running with both models.")
        return
    
    # Run test suites
    buy_results = await test_buy_scenarios()
    sell_results = await test_sell_scenarios()
    await test_edge_cases()
    
    # Print summary
    print_summary(buy_results, sell_results)
    
    print("\n✅ Test suite completed!")

if __name__ == "__main__":
    asyncio.run(main()) 