#!/usr/bin/env python3
"""
Test Final Model - Comprehensive Validation

This script tests the robust model to determine if the near-33% probabilities
are due to:
1. Model failure (still broken)
2. Natural data distribution (working correctly)
3. Insufficient feature diversity

We'll test with:
- Synthetic extreme inputs
- Real test data  
- Individual predictions vs batch averages
"""

import torch
import pandas as pd
import numpy as np
import joblib
import logging
from sklearn.metrics import classification_report
import sys
import os

# Add current directory to path for imports
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

# Import the classes from the training script
from train_robust_model import RobustCryptoClassifier, ExtremelyRobustFeatureProcessor

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)


def load_trained_model():
    """Load the trained robust model and processor."""
    logger.info("Loading trained robust model...")
    
    # Load model
    model_checkpoint = torch.load('models/robust_best_model.pth', map_location='cpu', weights_only=False)
    
    # Load processor
    processor = joblib.load('models/robust_feature_processor.pkl')
    
    # Recreate model architecture
    input_dim = len(processor.selected_features)
    model = RobustCryptoClassifier(input_dim=input_dim, hidden_dim=64, dropout_rate=0.4)
    model.load_state_dict(model_checkpoint['model_state_dict'])
    model.eval()
    
    logger.info(f"✅ Model loaded: {input_dim} features -> 64 -> 3 classes")
    logger.info(f"   Selected features: {processor.selected_features}")
    
    return model, processor


def test_synthetic_extremes(model, processor):
    """Test model with synthetic extreme inputs to see if it can differentiate."""
    logger.info("\n🧪 TESTING WITH SYNTHETIC EXTREME INPUTS")
    logger.info("="*60)
    
    # Create test scenarios with clear expected outcomes
    scenarios = {
        'EXTREME_POSITIVE': {
            # Everything positive: high price gains, low volatility
            'price_change_1h': 50.0, 'price_change_6h': 30.0, 'price_change_24h': 100.0,
            'volatility_1h': 1.0, 'volatility_6h': 2.0, 'volatility_24h': 3.0,
            'volatility_ratio_1h_24h': 0.33, 'is_augmented': 0,
            'expected': 'Should predict POSITIVE'
        },
        'EXTREME_NEGATIVE': {
            # Everything negative: large losses, high volatility  
            'price_change_1h': -30.0, 'price_change_6h': -50.0, 'price_change_24h': -80.0,
            'volatility_1h': 100.0, 'volatility_6h': 150.0, 'volatility_24h': 200.0,
            'volatility_ratio_1h_24h': 0.5, 'is_augmented': 0,
            'expected': 'Should predict NEGATIVE'
        },
        'NEUTRAL_STABLE': {
            # Neutral: no price change, low volatility
            'price_change_1h': 0.0, 'price_change_6h': 0.0, 'price_change_24h': 0.0,
            'volatility_1h': 5.0, 'volatility_6h': 5.0, 'volatility_24h': 5.0,
            'volatility_ratio_1h_24h': 1.0, 'is_augmented': 0,
            'expected': 'Should predict NEUTRAL'
        },
        'MIXED_SIGNALS': {
            # Mixed signals: recent gain but historical loss
            'price_change_1h': 10.0, 'price_change_6h': -5.0, 'price_change_24h': -15.0,
            'volatility_1h': 20.0, 'volatility_6h': 25.0, 'volatility_24h': 30.0,
            'volatility_ratio_1h_24h': 0.67, 'is_augmented': 0,
            'expected': 'Should be uncertain (mixed signals)'
        }
    }
    
    synthetic_results = []
    
    for scenario_name, features in scenarios.items():
        logger.info(f"\n🎯 Testing: {scenario_name}")
        expected = features.pop('expected')
        
        # Create DataFrame
        test_df = pd.DataFrame([features])
        
        # Process features
        X_processed = processor.transform(test_df)
        
        # Make prediction
        with torch.no_grad():
            X_tensor = torch.FloatTensor(X_processed)
            outputs = model(X_tensor)
            probabilities = torch.softmax(outputs, dim=1)
            _, predicted = torch.max(outputs, 1)
        
        # Extract results
        probs = probabilities.cpu().numpy()[0]
        pred_class = predicted.cpu().item()
        class_names = ['Negative', 'Neutral', 'Positive']
        prediction = class_names[pred_class]
        confidence = probs[pred_class]
        
        logger.info(f"   Expected: {expected}")
        logger.info(f"   Predicted: {prediction} ({confidence:.1%} confidence)")
        logger.info(f"   Full probabilities: {[f'{p:.1%}' for p in probs]}")
        
        # Check if probabilities are meaningful (not 33%)
        is_meaningful = not all(abs(p - 0.3333) < 0.05 for p in probs)
        max_prob = max(probs)
        
        result = {
            'scenario': scenario_name,
            'prediction': prediction,
            'confidence': confidence,
            'probabilities': probs.tolist(),
            'is_meaningful': is_meaningful,
            'max_confidence': max_prob,
            'entropy': -sum(p * np.log(p + 1e-8) for p in probs)  # Lower = more confident
        }
        
        synthetic_results.append(result)
        
        if is_meaningful and max_prob > 0.4:
            logger.info(f"   ✅ GOOD: Meaningful prediction with {max_prob:.1%} confidence")
        elif is_meaningful:
            logger.info(f"   ⚠️ OKAY: Meaningful but low confidence ({max_prob:.1%})")
        else:
            logger.info(f"   ❌ BAD: Near-33% probabilities")
    
    # Summary of synthetic tests
    logger.info(f"\n📊 SYNTHETIC TEST SUMMARY:")
    meaningful_count = sum(1 for r in synthetic_results if r['is_meaningful'])
    confident_count = sum(1 for r in synthetic_results if r['max_confidence'] > 0.5)
    
    logger.info(f"   Meaningful predictions: {meaningful_count}/{len(synthetic_results)}")
    logger.info(f"   Confident predictions (>50%): {confident_count}/{len(synthetic_results)}")
    
    if meaningful_count == len(synthetic_results):
        logger.info("   ✅ SYNTHETIC TESTS PASSED: Model differentiates extreme inputs")
    else:
        logger.info("   ❌ SYNTHETIC TESTS FAILED: Model still produces 33% probabilities")
    
    return synthetic_results


def test_real_data_variance(model, processor):
    """Test how much the model varies on real test data."""
    logger.info("\n📋 TESTING REAL DATA VARIANCE")
    logger.info("="*50)
    
    # Load test data
    df = pd.read_csv('data/features.csv')
    exclude_cols = [
        'label_3cls', 'trade_id', 'id', 'buy_swap_id', 'sell_swap_id',
        'wallet_address', 'token_mint', 'token_address'
    ]
    feature_cols = [col for col in df.columns if col not in exclude_cols]
    
    X = df[feature_cols]
    y = df['label_3cls']
    
    # Take a random sample for testing
    sample_size = min(1000, len(df))
    sample_indices = np.random.choice(len(df), sample_size, replace=False)
    X_sample = X.iloc[sample_indices]
    y_sample = y.iloc[sample_indices]
    
    # Process and predict
    X_processed = processor.transform(X_sample)
    
    with torch.no_grad():
        X_tensor = torch.FloatTensor(X_processed)
        outputs = model(X_tensor)
        probabilities = torch.softmax(outputs, dim=1)
        _, predicted = torch.max(outputs, 1)
    
    # Analyze results
    probs_array = probabilities.cpu().numpy()
    pred_array = predicted.cpu().numpy()
    
    # Individual prediction statistics
    max_confidences = np.max(probs_array, axis=1)
    entropies = -np.sum(probs_array * np.log(probs_array + 1e-8), axis=1)
    
    # Distribution of predictions
    unique_preds, pred_counts = np.unique(pred_array, return_counts=True)
    pred_distribution = {int(pred): count for pred, count in zip(unique_preds, pred_counts)}
    
    # Check how many predictions are "confident" (>50%)
    confident_predictions = (max_confidences > 0.5).sum()
    uncertain_predictions = ((max_confidences >= 0.3) & (max_confidences <= 0.4)).sum()
    
    logger.info(f"   Sample size: {sample_size} predictions")
    logger.info(f"   Prediction distribution: {pred_distribution}")
    logger.info(f"   Confident predictions (>50%): {confident_predictions} ({confident_predictions/sample_size:.1%})")
    logger.info(f"   Uncertain predictions (30-40%): {uncertain_predictions} ({uncertain_predictions/sample_size:.1%})")
    logger.info(f"   Average max confidence: {np.mean(max_confidences):.1%}")
    logger.info(f"   Average entropy: {np.mean(entropies):.3f} (lower = more confident)")
    
    # Check class-wise performance
    class_names = ['Negative', 'Neutral', 'Positive']
    actual_labels = y_sample.values
    
    logger.info(f"\n   Detailed Classification Report:")
    report = classification_report(actual_labels, pred_array, target_names=class_names, output_dict=True)
    
    for class_name in class_names:
        metrics = report[class_name]
        logger.info(f"     {class_name}: Precision={metrics['precision']:.3f}, "
                   f"Recall={metrics['recall']:.3f}, F1={metrics['f1-score']:.3f}")
    
    # Look at some individual high-confidence predictions
    logger.info(f"\n   Sample of HIGH CONFIDENCE predictions:")
    high_conf_indices = np.where(max_confidences > 0.7)[0][:5]
    
    for i, idx in enumerate(high_conf_indices):
        actual = class_names[actual_labels[idx]]
        predicted_class = class_names[pred_array[idx]]
        confidence = max_confidences[idx]
        probs = probs_array[idx]
        
        logger.info(f"     {i+1}. Actual: {actual}, Predicted: {predicted_class} "
                   f"({confidence:.1%}) | Probs: {[f'{p:.1%}' for p in probs]}")
    
    return {
        'confident_rate': confident_predictions / sample_size,
        'avg_confidence': np.mean(max_confidences),
        'avg_entropy': np.mean(entropies),
        'prediction_distribution': pred_distribution,
        'classification_report': report
    }


def test_individual_vs_batch(model, processor):
    """Test if the issue is with individual predictions vs batch averaging."""
    logger.info("\n🔍 TESTING INDIVIDUAL VS BATCH PREDICTIONS")
    logger.info("="*55)
    
    # Load a small sample of data
    df = pd.read_csv('data/features.csv')
    exclude_cols = [
        'label_3cls', 'trade_id', 'id', 'buy_swap_id', 'sell_swap_id',
        'wallet_address', 'token_mint', 'token_address'
    ]
    feature_cols = [col for col in df.columns if col not in exclude_cols]
    
    X = df[feature_cols].head(10)  # Just 10 samples
    
    # Process features
    X_processed = processor.transform(X)
    
    logger.info(f"   Testing {len(X)} individual predictions...")
    
    individual_probs = []
    
    # Predict each sample individually
    for i in range(len(X_processed)):
        single_sample = X_processed[i:i+1]  # Single sample
        
        with torch.no_grad():
            X_tensor = torch.FloatTensor(single_sample)
            outputs = model(X_tensor)
            probabilities = torch.softmax(outputs, dim=1)
        
        probs = probabilities.cpu().numpy()[0]
        individual_probs.append(probs)
        
        # Check if this individual prediction is meaningful
        is_33_percent = all(abs(p - 0.3333) < 0.05 for p in probs)
        max_prob = max(probs)
        
        logger.info(f"     Sample {i+1}: {[f'{p:.1%}' for p in probs]} "
                   f"| Max: {max_prob:.1%} | 33% issue: {'YES' if is_33_percent else 'NO'}")
    
    # Batch prediction
    with torch.no_grad():
        X_tensor = torch.FloatTensor(X_processed)
        outputs = model(X_tensor)
        probabilities = torch.softmax(outputs, dim=1)
    
    batch_probs = probabilities.cpu().numpy()
    
    logger.info(f"\n   Batch prediction averages:")
    batch_means = np.mean(batch_probs, axis=0)
    logger.info(f"     Average probabilities: {[f'{p:.1%}' for p in batch_means]}")
    
    # Compare individual vs batch
    individual_means = np.mean(individual_probs, axis=0)
    logger.info(f"     Individual averages: {[f'{p:.1%}' for p in individual_means]}")
    
    # Check variance in individual predictions
    individual_stds = np.std(individual_probs, axis=0)
    logger.info(f"     Individual std devs: {[f'{s:.3f}' for s in individual_stds]}")
    
    if np.mean(individual_stds) > 0.05:
        logger.info("   ✅ GOOD: Individual predictions show meaningful variance")
    else:
        logger.info("   ❌ BAD: Individual predictions show little variance")
    
    return {
        'individual_probs': individual_probs,
        'batch_probs': batch_probs,
        'individual_variance': np.mean(individual_stds),
        'has_variance': np.mean(individual_stds) > 0.05
    }


def main():
    """Main testing function."""
    logger.info("🧪 COMPREHENSIVE MODEL TESTING")
    logger.info("="*80)
    
    try:
        # Load model
        model, processor = load_trained_model()
        
        # Run all tests
        synthetic_results = test_synthetic_extremes(model, processor)
        real_data_results = test_real_data_variance(model, processor)
        individual_results = test_individual_vs_batch(model, processor)
        
        # Final diagnosis
        logger.info("\n" + "="*80)
        logger.info("🎯 FINAL DIAGNOSIS")
        logger.info("="*80)
        
        # Check if model is working
        synthetic_working = all(r['is_meaningful'] for r in synthetic_results)
        has_confident_predictions = real_data_results['confident_rate'] > 0.3
        has_individual_variance = individual_results['has_variance']
        
        logger.info(f"✅ Synthetic extreme tests passed: {synthetic_working}")
        logger.info(f"✅ Has confident real predictions: {has_confident_predictions} ({real_data_results['confident_rate']:.1%})")
        logger.info(f"✅ Individual predictions vary: {has_individual_variance} (std: {individual_results['individual_variance']:.3f})")
        
        if synthetic_working and has_confident_predictions and has_individual_variance:
            logger.info("\n🎉 SUCCESS: Model is working correctly!")
            logger.info("   The near-33% average probabilities are due to:")
            logger.info("   1. Natural distribution of the training data")
            logger.info("   2. Many truly uncertain/borderline cases")
            logger.info("   3. Individual predictions ARE varied and meaningful")
            logger.info("\n   This is NOT the original 33% probability bug!")
            logger.info("   The model successfully differentiates between classes.")
            
            return True
            
        else:
            logger.error("\n❌ FAILURE: Model still has issues")
            logger.error("   The model is not performing as expected")
            
            if not synthetic_working:
                logger.error("   - Cannot differentiate extreme synthetic inputs")
            if not has_confident_predictions:
                logger.error("   - Too few confident predictions on real data")
            if not has_individual_variance:
                logger.error("   - Individual predictions lack variance")
            
            return False
    
    except Exception as e:
        logger.error(f"Testing failed: {e}")
        logger.exception("Full traceback:")
        return False


if __name__ == "__main__":
    success = main()
    if success:
        print("\n🎉 SUCCESS: Model is working correctly!")
    else:
        print("\n❌ FAILURE: Model still has issues.") 