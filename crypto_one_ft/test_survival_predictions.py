"""
Simple test of survival model predictions on existing data.
"""

import torch
import numpy as np
import json
from survival_inference import SurvivalPredictor

def test_survival_model():
    """Test the trained survival model on sample data."""
    
    model_dir = "E:/crypto-one/crypto_one_ft/features/survival_tcn_model"
    model_path = f"{model_dir}/final_model.pt"
    config_path = f"{model_dir}/model_config.json"
    
    # Initialize predictor
    print("Loading survival predictor...")
    predictor = SurvivalPredictor(
        model_path=model_path,
        config_path=config_path,
        confidence_threshold=0.3  # Lower threshold for testing
    )
    
    # Load some test data from the training set
    data_path = "E:/crypto-one/survival_labels_real_ttb.jsonl"
    test_examples = []
    
    print(f"Loading test data from {data_path}...")
    with open(data_path, 'r') as f:
        for i, line in enumerate(f):
            if i >= 10:  # Test on first 10 examples
                break
            if line.strip():
                data = json.loads(line)
                test_examples.append(data)
    
    print(f"Testing on {len(test_examples)} examples...")
    
    # Test predictions
    buy_signals = 0
    total_predictions = 0
    
    for i, example in enumerate(test_examples):
        features = np.array(example['features'], dtype=np.float32)
        actual_ttb = example.get('time_to_bottom', 0)
        is_action_time = example.get('is_action_time', False)
        censored = example.get('censored', True)
        
        # Make prediction
        result = predictor.predict_time_to_bottom(features, token_id=0)
        total_predictions += 1
        
        print(f"\nExample {i+1}:")
        print(f"  Actual TTB: {actual_ttb} steps, Action: {is_action_time}, Censored: {censored}")
        print(f"  Predicted Peak Offset: {result['peak_offset']} steps")
        print(f"  Target Region Prob: {result['target_region_prob']:.3f}")
        print(f"  Confidence: {result['confidence']:.3f}")
        print(f"  Mean Predicted Offset: {result['mean_offset']:.1f} steps")
        print(f"  Decision: {'*** BUY ***' if result['decision']['should_buy'] else 'WAIT'}")
        if result['decision']['should_buy']:
            print(f"  Reason: {result['decision']['reason']}")
            buy_signals += 1
    
    print(f"\n{'='*50}")
    print(f"SURVIVAL MODEL TEST RESULTS")
    print(f"{'='*50}")
    print(f"Total Examples: {total_predictions}")
    print(f"Buy Signals Generated: {buy_signals}")
    print(f"Signal Rate: {buy_signals/total_predictions*100:.1f}%")
    
    # Test on a single example with different proximity scores
    print(f"\n{'='*50}")
    print(f"PROXIMITY SENSITIVITY TEST")
    print(f"{'='*50}")
    
    # Use the first example's features
    base_features = np.array(test_examples[0]['features'], dtype=np.float32)
    
    test_proximities = [0.010, 0.020, 0.030, 0.040, 0.050]
    for prox in test_proximities:
        result = predictor.predict_time_to_bottom(base_features, token_id=0)
        decision = "BUY" if result['decision']['should_buy'] else "WAIT"
        print(f"Proximity {prox:.3f} -> Peak: {result['peak_offset']:2d}, "
              f"Target Prob: {result['target_region_prob']:.3f}, "
              f"Decision: {decision}")

if __name__ == "__main__":
    test_survival_model()