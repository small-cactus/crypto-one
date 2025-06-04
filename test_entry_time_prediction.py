#!/usr/bin/env python3
"""
Test script for the new entry-time prediction model

This demonstrates how the model can predict outcomes using only
current token features, without needing matched trades.
"""

import asyncio
import logging
from datetime import datetime, timedelta, timezone
import numpy as np

# Set up logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s [%(levelname)s] %(name)s: %(message)s'
)
logger = logging.getLogger(__name__)

async def test_entry_time_prediction():
    """Test the new entry-time prediction functionality."""
    
    logger.info("=== Testing Entry-Time Prediction Model ===")
    
    # Import the components
    from scripts.inference import ModelInference
    
    # Create inference instance
    logger.info("1. Creating model inference instance...")
    inference = ModelInference()
    inference.load_model()
    
    # Example token mint (USDC on Solana)
    token_mint = "EPjFWdd5AufqSSqeM2qN1xzybapC8G4wEGGkZwyTDt1v"
    
    # Simulate current market conditions
    logger.info("2. Simulating current market conditions...")
    
    # Price history features (what happened in the last 1h, 6h, 24h)
    price_history = {
        'price_change_1h': 5.2,      # +5.2% in last hour
        'price_change_6h': 12.8,     # +12.8% in last 6 hours
        'price_change_24h': 8.5,     # +8.5% in last 24 hours
        'volume_change_1h': 150.0,   # +150% volume increase in last hour
        'volume_change_6h': 80.0,    # +80% in last 6 hours
        'volume_change_24h': 45.0,   # +45% in last 24 hours
        'volatility_1h': 2.5,        # 2.5% volatility
        'volatility_6h': 3.8,        # 3.8% volatility
        'volatility_24h': 4.2        # 4.2% volatility
    }
    
    # Current market state
    current_price = 0.0015        # Current price in SOL
    current_volume_24h = 50000    # 50k SOL volume
    total_supply = 1e9            # 1 billion tokens
    
    # Token metadata
    token_metadata = {
        'token_age_days': 45,     # 45 days old
        'liquidity_24h': 100000,  # 100k SOL liquidity
        'volume_24h': current_volume_24h,
        'fdv': current_price * total_supply  # Fully diluted valuation
    }
    
    # Build features dictionary
    current_features = {
        'price_history': price_history,
        'current_price': current_price,
        'current_volume_24h': current_volume_24h,
        'current_market_cap': current_price * total_supply,
        'token_metadata': token_metadata
    }
    
    logger.info("3. Current token state:")
    logger.info(f"   Price: {current_price:.8f} SOL")
    logger.info(f"   24h Volume: {current_volume_24h:.0f} SOL")
    logger.info(f"   Price changes: 1h={price_history['price_change_1h']:.1f}%, "
               f"6h={price_history['price_change_6h']:.1f}%, "
               f"24h={price_history['price_change_24h']:.1f}%")
    
    # Make prediction
    logger.info("\n4. Making prediction...")
    predicted_class, probabilities, confidence = inference.predict_token_outcome(
        token_mint, current_features
    )
    
    # Display results
    class_names = ['Negative', 'Neutral', 'Positive']
    logger.info(f"\n5. Prediction Results:")
    logger.info(f"   Predicted Outcome: {class_names[predicted_class]} ({predicted_class})")
    logger.info(f"   Confidence: {confidence:.1%}")
    logger.info(f"   Probabilities:")
    logger.info(f"     Negative: {probabilities[0]:.1%}")
    logger.info(f"     Neutral:  {probabilities[1]:.1%}")
    logger.info(f"     Positive: {probabilities[2]:.1%}")
    
    # Trading decision
    logger.info(f"\n6. Trading Decision:")
    positive_probability = probabilities[2]
    if positive_probability >= 0.9:
        logger.info(f"   ✅ BUY SIGNAL! Positive probability {positive_probability:.1%} >= 90%")
    else:
        logger.info(f"   ❌ NO BUY. Positive probability {positive_probability:.1%} < 90%")
    
    # Test with different scenarios
    logger.info("\n7. Testing different market scenarios...")
    
    scenarios = [
        {
            'name': 'Bearish Market',
            'price_changes': {'1h': -5.0, '6h': -10.0, '24h': -15.0},
            'volume_changes': {'1h': -30.0, '6h': -40.0, '24h': -50.0}
        },
        {
            'name': 'Stable Market',
            'price_changes': {'1h': 0.5, '6h': 0.8, '24h': 1.2},
            'volume_changes': {'1h': 5.0, '6h': 10.0, '24h': 15.0}
        },
        {
            'name': 'Bullish Momentum',
            'price_changes': {'1h': 15.0, '6h': 25.0, '24h': 40.0},
            'volume_changes': {'1h': 200.0, '6h': 300.0, '24h': 400.0}
        }
    ]
    
    for scenario in scenarios:
        logger.info(f"\n   Testing: {scenario['name']}")
        
        # Update price history
        test_features = current_features.copy()
        test_features['price_history'] = {
            'price_change_1h': scenario['price_changes']['1h'],
            'price_change_6h': scenario['price_changes']['6h'],
            'price_change_24h': scenario['price_changes']['24h'],
            'volume_change_1h': scenario['volume_changes']['1h'],
            'volume_change_6h': scenario['volume_changes']['6h'],
            'volume_change_24h': scenario['volume_changes']['24h'],
            'volatility_1h': abs(scenario['price_changes']['1h']) * 0.5,
            'volatility_6h': abs(scenario['price_changes']['6h']) * 0.3,
            'volatility_24h': abs(scenario['price_changes']['24h']) * 0.2
        }
        
        # Make prediction
        pred_class, probs, conf = inference.predict_token_outcome(token_mint, test_features)
        
        logger.info(f"     Result: {class_names[pred_class]} "
                   f"(Positive: {probs[2]:.1%}, Confidence: {conf:.1%})")
    
    logger.info("\n✅ Entry-time prediction test completed successfully!")


def main():
    """Main entry point."""
    logger.info("Starting entry-time prediction test...")
    
    try:
        # Run the async test
        asyncio.run(test_entry_time_prediction())
        logger.info("\n✨ All tests passed!")
        
    except Exception as e:
        logger.error(f"Test failed: {e}")
        import traceback
        traceback.print_exc()
        return 1
    
    return 0


if __name__ == "__main__":
    exit(main()) 