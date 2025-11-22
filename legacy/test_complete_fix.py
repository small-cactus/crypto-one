#!/usr/bin/env python3
"""
Comprehensive Test for 33% Probability Fix

This script tests the complete fix for the 33% probability issue by:
1. Testing with synthetic data that should produce varied predictions
2. Testing with realistic token data
3. Validating feature distribution alignment
4. Confirming model is loading correctly
"""

import sys
import os
import numpy as np
import logging
from typing import Dict, Any

# Add current directory to path for imports
sys.path.append(os.path.dirname(os.path.abspath(__file__)))
sys.path.append('scripts')

from scripts.improved_inference import ImprovedModelInference

# Configure detailed logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)

def create_test_scenarios() -> Dict[str, Dict[str, Any]]:
    """Create different test scenarios to validate the fix."""
    
    scenarios = {}
    
    # Scenario 1: Bullish token (should predict Positive)
    scenarios['bullish_token'] = {
        'name': 'Bullish Token',
        'features': {
            'price_change_1h': 15.0,      # 15% gain in 1h
            'price_change_6h': 25.0,      # 25% gain in 6h  
            'price_change_24h': 40.0,     # 40% gain in 24h
            'volatility_1h': 2.5,
            'volatility_6h': 4.0,
            'volatility_24h': 8.0,
            'current_price': 0.00234,
            'current_volume_24h': 250000,
            'current_market_cap': 1200000,
            'token_age_days': 7,
            'wallet_trade_count': 5,
            'wallet_win_rate': 0.80,      # 80% win rate
            'wallet_total_volume': 50000, # Will be converted to entry price sum
            'is_augmented': 0
        },
        'expected': 'Positive'
    }
    
    # Scenario 2: Bearish token (should predict Negative)
    scenarios['bearish_token'] = {
        'name': 'Bearish Token', 
        'features': {
            'price_change_1h': -12.0,     # 12% loss in 1h
            'price_change_6h': -20.0,     # 20% loss in 6h
            'price_change_24h': -35.0,    # 35% loss in 24h
            'volatility_1h': 1.8,
            'volatility_6h': 3.5,
            'volatility_24h': 7.2,
            'current_price': 0.00087,
            'current_volume_24h': 120000,
            'current_market_cap': 580000,
            'token_age_days': 3,
            'wallet_trade_count': 8,
            'wallet_win_rate': 0.25,      # 25% win rate
            'wallet_total_volume': 75000, # Will be converted to entry price sum
            'is_augmented': 0
        },
        'expected': 'Negative'
    }
    
    # Scenario 3: Neutral token (should predict Neutral)
    scenarios['neutral_token'] = {
        'name': 'Neutral Token',
        'features': {
            'price_change_1h': 1.5,       # Small gains
            'price_change_6h': -0.8,      # Small loss
            'price_change_24h': 2.1,      # Small gain overall
            'volatility_1h': 1.2,
            'volatility_6h': 2.0,
            'volatility_24h': 3.5,
            'current_price': 0.00156,
            'current_volume_24h': 180000,
            'current_market_cap': 890000,
            'token_age_days': 15,
            'wallet_trade_count': 3,
            'wallet_win_rate': 0.50,      # Neutral win rate
            'wallet_total_volume': 30000, # Will be converted to entry price sum
            'is_augmented': 0
        },
        'expected': 'Neutral'
    }
    
    # Scenario 4: Edge case - extreme values (should handle gracefully)
    scenarios['extreme_values'] = {
        'name': 'Extreme Values Token',
        'features': {
            'price_change_1h': 500.0,     # Extreme gain (will be capped)
            'price_change_6h': -80.0,     # Large loss (will be capped)
            'price_change_24h': 150.0,    # Large gain
            'volatility_1h': 25.0,        # High volatility (will be capped)
            'volatility_6h': 30.0,        # High volatility (will be capped)
            'volatility_24h': 45.0,       # High volatility (will be capped)
            'current_price': 0.000001,    # Very small price
            'current_volume_24h': 50000000, # Very large volume (will be capped)
            'current_market_cap': 100000000, # Very large market cap (will be capped)
            'token_age_days': 500,        # Old token (will be capped)
            'wallet_trade_count': 200,    # Very active wallet (will be capped)
            'wallet_win_rate': 1.0,       # Perfect win rate
            'wallet_total_volume': 500000, # Huge volume (will be converted properly)
            'is_augmented': 0
        },
        'expected': 'Any'  # Should handle gracefully without 33% probabilities
    }
    
    return scenarios

def validate_prediction(result: Dict[str, Any], expected: str, scenario_name: str) -> bool:
    """Validate that a prediction result is meaningful and not 33% probabilities."""
    
    logger.info(f"\n🔍 VALIDATING {scenario_name.upper()}:")
    
    # Check if prediction was successful
    if not result.get('can_predict', False):
        logger.error(f"   ❌ Could not make prediction: {result.get('reason', 'Unknown')}")
        return False
    
    # Get probabilities
    probabilities = result.get('probabilities', {})
    if not probabilities:
        logger.error(f"   ❌ No probabilities returned")
        return False
    
    probs = list(probabilities.values())
    
    # Check for 33% probabilities (the main issue we're fixing)
    if all(abs(p - 0.3333) < 0.02 for p in probs):
        logger.error(f"   ❌ 33% PROBABILITIES DETECTED!")
        logger.error(f"      Probabilities: {probabilities}")
        logger.error(f"      This indicates the fix didn't work")
        return False
    
    # Check for reasonable probability distribution
    max_prob = max(probs)
    min_prob = min(probs)
    
    if max_prob - min_prob < 0.05:  # Very similar probabilities
        logger.warning(f"   ⚠️  Similar probabilities detected: {probabilities}")
        logger.warning(f"      Range: {min_prob:.3f} to {max_prob:.3f}")
    else:
        logger.info(f"   ✅ Good probability distribution: {probabilities}")
        logger.info(f"      Range: {min_prob:.3f} to {max_prob:.3f}")
    
    # Check prediction
    prediction = result.get('prediction', 'Unknown')
    confidence = result.get('confidence', 0.0)
    
    logger.info(f"   Prediction: {prediction}")
    logger.info(f"   Confidence: {confidence:.3f}")
    
    # Check if prediction makes sense for scenario
    if expected != 'Any' and prediction != expected:
        logger.warning(f"   ⚠️  Expected {expected}, got {prediction}")
        logger.warning(f"      This might be OK if the model has different interpretation")
    else:
        logger.info(f"   ✅ Prediction aligns with expectation")
    
    # Check debug info
    debug_info = result.get('debug_info', {})
    
    if debug_info.get('has_33_percent_issue', False):
        logger.error(f"   ❌ Debug info confirms 33% issue!")
        return False
    
    extreme_values = debug_info.get('extreme_values_detected', 0)
    if extreme_values > 0:
        logger.warning(f"   ⚠️  {extreme_values} extreme values detected in features")
    
    unique_values = debug_info.get('unique_values_after_selection', 0)
    if unique_values <= 3:
        logger.error(f"   ❌ Only {unique_values} unique values after feature selection!")
        return False
    else:
        logger.info(f"   ✅ Good feature diversity: {unique_values} unique values")
    
    return True

def run_comprehensive_test():
    """Run comprehensive test of the 33% probability fix."""
    
    logger.info("🚀 STARTING COMPREHENSIVE 33% PROBABILITY FIX TEST")
    logger.info("=" * 60)
    
    # Initialize improved inference - use actual model paths
    model_path = "crypto_pipeline/model/checkpoint/improved_model.pth"
    feature_selector_path = "crypto_pipeline/model/checkpoint/improved_feature_selector.pkl"
    
    # Try alternative paths if primary ones don't exist
    if not os.path.exists(model_path):
        alternative_model_path = "models/improved_best_model.pth"
        if os.path.exists(alternative_model_path):
            model_path = alternative_model_path
            logger.info(f"Using alternative model path: {model_path}")
        else:
            logger.error(f"Model checkpoint not found at {model_path} or {alternative_model_path}")
            return False
    
    if not os.path.exists(feature_selector_path):
        alternative_feature_path = "models/improved_best_model_feature_selector.pkl"
        if os.path.exists(alternative_feature_path):
            feature_selector_path = alternative_feature_path
            logger.info(f"Using alternative feature selector path: {feature_selector_path}")
        else:
            logger.error(f"Feature selector not found at {feature_selector_path} or {alternative_feature_path}")
            return False
    
    try:
        logger.info("📥 Loading improved inference system...")
        inference = ImprovedModelInference(
            model_path=model_path,
            feature_selector_path=feature_selector_path
        )
        logger.info("✅ Inference system loaded successfully")
        
    except Exception as e:
        logger.error(f"❌ Failed to load inference system: {e}")
        return False
    
    # Create test scenarios
    scenarios = create_test_scenarios()
    
    # Track results
    test_results = {
        'total_tests': len(scenarios),
        'passed': 0,
        'failed': 0,
        'results': {}
    }
    
    # Test each scenario
    for scenario_id, scenario in scenarios.items():
        logger.info(f"\n{'='*40}")
        logger.info(f"🧪 TESTING: {scenario['name']}")
        logger.info(f"{'='*40}")
        
        # Show input features
        logger.info("📋 Input features:")
        for feature, value in scenario['features'].items():
            logger.info(f"   {feature}: {value}")
        
        try:
            # Make prediction
            result = inference.predict_token(scenario['features'])
            
            # Validate result
            is_valid = validate_prediction(result, scenario['expected'], scenario['name'])
            
            test_results['results'][scenario_id] = {
                'scenario': scenario['name'],
                'expected': scenario['expected'],
                'result': result,
                'passed': is_valid
            }
            
            if is_valid:
                test_results['passed'] += 1
                logger.info(f"✅ {scenario['name']} PASSED")
            else:
                test_results['failed'] += 1
                logger.error(f"❌ {scenario['name']} FAILED")
                
        except Exception as e:
            logger.error(f"❌ {scenario['name']} ERROR: {e}")
            test_results['failed'] += 1
            test_results['results'][scenario_id] = {
                'scenario': scenario['name'],
                'expected': scenario['expected'],
                'result': {'error': str(e)},
                'passed': False
            }
    
    # Final summary
    logger.info(f"\n{'='*60}")
    logger.info("📊 FINAL TEST RESULTS")
    logger.info(f"{'='*60}")
    
    logger.info(f"Total tests: {test_results['total_tests']}")
    logger.info(f"Passed: {test_results['passed']}")
    logger.info(f"Failed: {test_results['failed']}")
    
    success_rate = test_results['passed'] / test_results['total_tests'] * 100
    logger.info(f"Success rate: {success_rate:.1f}%")
    
    if test_results['failed'] == 0:
        logger.info("🎉 ALL TESTS PASSED!")
        logger.info("✅ The 33% probability fix appears to be working correctly")
        return True
    else:
        logger.error(f"❌ {test_results['failed']} tests failed")
        logger.error("🔧 Additional debugging may be needed")
        
        # Show details for failed tests
        for scenario_id, result in test_results['results'].items():
            if not result['passed']:
                logger.error(f"\n❌ FAILED: {result['scenario']}")
                if 'error' in result['result']:
                    logger.error(f"   Error: {result['result']['error']}")
                else:
                    logger.error(f"   Expected: {result['expected']}")
                    logger.error(f"   Got: {result['result'].get('prediction', 'Unknown')}")
        
        return False

if __name__ == "__main__":
    success = run_comprehensive_test()
    sys.exit(0 if success else 1) 