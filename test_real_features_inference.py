#!/usr/bin/env python3
"""
Test script to demonstrate real feature inference

This script shows how the updated inference.py now accepts real data
from the token_investment_analyzer.py instead of using placeholders.
"""

import asyncio
import pandas as pd
import numpy as np
from datetime import datetime, timedelta, timezone
import logging

# Set up logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s [%(levelname)s] %(name)s: %(message)s'
)
logger = logging.getLogger(__name__)

async def test_real_features_inference():
    """Test the inference system with real features."""
    
    logger.info("=== Testing Real Features Inference ===")
    
    # Import the analyzer
    from token_investment_analyzer import TokenInvestmentAnalyzer
    from scripts.inference import ModelInference
    
    # Create analyzer instance
    logger.info("1. Creating analyzer instance...")
    analyzer = TokenInvestmentAnalyzer()
    
    # Create some sample matched trades (simulating what would come from real data)
    logger.info("2. Creating sample matched trades...")
    sample_trades = pd.DataFrame([
        {
            'wallet_address': '8V6pDEmXhh3xqk6JtcBtVkYkBvR9SDNm8V3kHNF4XgTm',
            'token_address': 'EPjFWdd5AufqSSqeM2qN1xzybapC8G4wEGGkZwyTDt1v',
            'entry_timestamp': datetime.now(timezone.utc) - timedelta(hours=2),
            'exit_timestamp': datetime.now(timezone.utc) - timedelta(hours=1),
            'entry_price': 0.001,
            'exit_price': 0.0012,
            'roi_percentage': 20.0,
            'hold_duration_hours': 1.0,
            'label_3cls': 2,  # Positive
        }
    ])
    
    # Create sample swap data for price history calculation
    logger.info("3. Creating sample swap data for price history...")
    current_time = datetime.now(timezone.utc)
    swaps_data = []
    
    # Generate some sample swaps over the last 24 hours
    for i in range(50):
        time_offset = timedelta(hours=np.random.uniform(0, 24))
        price = 0.001 + np.random.normal(0, 0.0001)  # Price around 0.001 with some variance
        
        swaps_data.append({
            'block_time': current_time - time_offset,
            'price_in_sol': price,
            'sol_delta': np.random.uniform(1, 10),
            'token_delta': np.random.uniform(1000, 10000),
            'swap_type': np.random.choice(['buy', 'sell']),
            'wallet_address': f'wallet_{i}',
            'tx_sig': f'sig_{i}'
        })
    
    swaps_df = pd.DataFrame(swaps_data)
    
    # Test price history calculation
    logger.info("4. Calculating real price history features...")
    current_price = 0.0012
    price_features = await analyzer.calculate_price_history_features(
        'EPjFWdd5AufqSSqeM2qN1xzybapC8G4wEGGkZwyTDt1v',
        current_price,
        swaps_df
    )
    
    logger.info("Price history features calculated:")
    for feature, value in price_features.items():
        logger.info(f"  {feature}: {value:.2f}")
    
    # Test wallet statistics calculation
    logger.info("\n5. Calculating real wallet statistics...")
    wallet_stats = await analyzer.calculate_wallet_statistics(
        '8V6pDEmXhh3xqk6JtcBtVkYkBvR9SDNm8V3kHNF4XgTm',
        'EPjFWdd5AufqSSqeM2qN1xzybapC8G4wEGGkZwyTDt1v'
    )
    
    logger.info("Wallet statistics calculated:")
    for stat, value in wallet_stats.items():
        logger.info(f"  {stat}: {value}")
    
    # Test token metadata fetch (will use defaults in test)
    logger.info("\n6. Fetching token metadata...")
    token_metadata = await analyzer.get_token_metadata(
        'EPjFWdd5AufqSSqeM2qN1xzybapC8G4wEGGkZwyTDt1v'
    )
    
    logger.info("Token metadata:")
    for key, value in token_metadata.items():
        logger.info(f"  {key}: {value}")
    
    # Prepare features with real data
    logger.info("\n7. Preparing features with real data...")
    features_df = await analyzer.prepare_features_with_real_data(
        sample_trades,
        current_price,
        'EPjFWdd5AufqSSqeM2qN1xzybapC8G4wEGGkZwyTDt1v',
        swaps_df
    )
    
    logger.info(f"Features prepared. Shape: {features_df.shape}")
    logger.info("Sample feature values:")
    for col in features_df.columns[:10]:
        logger.info(f"  {col}: {features_df[col].iloc[0]}")
    
    # Test inference with real features
    logger.info("\n8. Testing inference with real features...")
    
    # Create inference instance
    inference = analyzer.inference
    
    # Create additional features dictionary
    additional_features = {
        'price_history': price_features,
        'current_price': current_price,
        'current_volume_24h': swaps_df['sol_delta'].abs().sum(),
        'current_market_cap': current_price * 1e9  # Assume 1B supply
    }
    
    # Engineer features with real data
    engineered_features = inference.engineer_features(
        features_df,
        additional_features=additional_features
    )
    
    logger.info(f"\nEngineered features shape: {engineered_features.shape}")
    
    # Make predictions
    try:
        predictions, probabilities = inference.predict(engineered_features)
        
        logger.info("\n9. Predictions made successfully!")
        logger.info(f"Prediction: {predictions[0]}")
        logger.info(f"Probabilities: {probabilities[0]}")
        logger.info(f"  Negative: {probabilities[0][0]:.2%}")
        logger.info(f"  Neutral:  {probabilities[0][1]:.2%}")
        logger.info(f"  Positive: {probabilities[0][2]:.2%}")
        
        logger.info("\n✅ Real features inference test completed successfully!")
        
    except Exception as e:
        logger.error(f"Error during prediction: {e}")
        raise
    
    # Clean up
    await analyzer.cleanup()

def main():
    """Main entry point."""
    logger.info("Starting real features inference test...")
    
    try:
        # Run the async test
        asyncio.run(test_real_features_inference())
        logger.info("\n✨ All tests passed!")
        
    except Exception as e:
        logger.error(f"Test failed: {e}")
        import traceback
        traceback.print_exc()
        return 1
    
    return 0

if __name__ == "__main__":
    exit(main()) 