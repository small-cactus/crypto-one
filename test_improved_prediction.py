#!/usr/bin/env python3
"""
Quick test of the improved model prediction to verify the fix.
"""

import os
import sys
sys.path.append('.')

try:
    from scripts.improved_inference import ImprovedModelInference
    
    print("🚀 Testing Improved Model Prediction...")
    
    # Model paths
    model_path = "crypto_pipeline/model/checkpoint/improved_model.pth"
    feature_selector_path = "crypto_pipeline/model/checkpoint/improved_feature_selector.pkl"
    
    # Initialize inference
    print("   Loading improved model...")
    inference = ImprovedModelInference(model_path, feature_selector_path)
    print(f"✅ Model loaded: {inference.model_parameters:,} parameters")
    
    # Test features
    test_features = {
        'price_change_1h': 2.5,
        'price_change_6h': -1.2,
        'price_change_24h': 8.7,
        'volatility_1h': 3.2,
        'volatility_6h': 5.1,
        'volatility_24h': 7.8,
        'current_price': 0.0045,
        'current_volume_24h': 125000,
        'current_market_cap': 4500000,
        'token_age_days': 30,
        'wallet_trade_count': 5,
        'wallet_win_rate': 0.6,
        'wallet_total_volume': 50000,
        'is_augmented': 0
    }
    
    print("   Making prediction...")
    result = inference.predict_token(test_features)
    
    if result['can_predict']:
        print("✅ PREDICTION SUCCESSFUL!")
        print(f"   Prediction: {result['prediction']}")
        print(f"   Confidence: {result['confidence']:.1%}")
        print(f"   Quality Score: {result['quality_score']:.3f}")
        print(f"   Features Used: {result['features_used']}")
        
        print("\n   Probabilities (Dictionary Format):")
        for class_name, prob in result['probabilities'].items():
            print(f"     {class_name}: {prob:.1%}")
        
        # Test the specific fix for the indexing error
        probabilities = result['probabilities']
        positive_prob = probabilities['Positive']
        print(f"\n✅ Dictionary access works: Positive probability = {positive_prob:.1%}")
        
    else:
        print(f"❌ Cannot make prediction: {result['reason']}")
        print(f"   Quality Score: {result['quality_score']:.3f}")
    
    print("\n🎉 Test completed successfully!")
    
except Exception as e:
    print(f"❌ Test failed: {e}")
    import traceback
    traceback.print_exc() 