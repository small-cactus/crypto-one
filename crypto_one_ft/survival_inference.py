"""
Inference pipeline for discrete time-to-event buy signal prediction.
Implements the trading policy: fire exactly 2s before local bottom.
"""

import torch
import torch.nn.functional as F
import numpy as np
import json
from typing import Dict, List, Tuple, Optional
import os

from models.survival_tcn import TokenInvariantTCN

class SurvivalPredictor:
    """Live inference for survival-based buy signal prediction."""
    
    def __init__(self, 
                 model_path: str,
                 config_path: str,
                 target_offset: int = 5,
                 confidence_threshold: float = 0.6,
                 uncertainty_threshold: float = 2.0):
        
        self.target_offset = target_offset
        self.confidence_threshold = confidence_threshold
        self.uncertainty_threshold = uncertainty_threshold
        
        # Load model configuration
        with open(config_path, 'r') as f:
            self.config = json.load(f)
        
        # Initialize model
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.model = TokenInvariantTCN(
            input_dim=self.config['input_dim'],
            d_model=self.config['d_model'],
            n_blocks=self.config['n_blocks'],
            max_horizon=self.config['max_horizon'],
            n_tokens=self.config['n_tokens']
        ).to(self.device)
        
        # Load trained weights
        self.model.load_state_dict(torch.load(model_path, map_location=self.device))
        self.model.eval()
        
        print(f"Survival predictor loaded from {model_path}")
        print(f"Target offset: {target_offset} slots (2 seconds)")
        print(f"Confidence threshold: {confidence_threshold}")
    
    def predict_time_to_bottom(self, features: np.ndarray, token_id: int = 0) -> Dict:
        """
        Predict time-to-bottom distribution for current step.
        
        Args:
            features: [seq_len, feature_dim] recent feature history
            token_id: Token identifier for this asset
            
        Returns:
            Dict with predictions and decision
        """
        # Convert to tensor
        features_tensor = torch.FloatTensor(features).unsqueeze(0).to(self.device)  # [1, T, D]
        token_ids = torch.LongTensor([token_id]).to(self.device)
        
        with torch.no_grad():
            # Forward pass
            outputs = self.model(features_tensor, token_ids=token_ids, lambda_adv=0.0)
            
            # Extract predictions for last timestep (current time)
            pmf = outputs['pmf'][0, -1, :]  # [K] - probability mass function
            uncertainty = outputs['uncertainty'][0, -1, 0]  # scalar
            
            # Convert to numpy
            pmf_np = pmf.cpu().numpy()
            uncertainty_np = uncertainty.cpu().numpy()
            
            # Compute key metrics
            results = self._analyze_predictions(pmf_np, uncertainty_np)
            
            # Make trading decision
            decision = self._make_trading_decision(results)
            
            return {
                **results,
                'decision': decision,
                'uncertainty': float(uncertainty_np),
                'raw_pmf': pmf_np.tolist()
            }
    
    def _analyze_predictions(self, pmf: np.ndarray, uncertainty: float) -> Dict:
        """Analyze survival predictions."""
        K = len(pmf)
        
        # Target region analysis (offsets 4, 5, 6 for target=5)
        target_start = max(0, self.target_offset - 1 - 1)  # 3 (0-indexed)
        target_end = min(K, self.target_offset - 1 + 2)     # 7 (0-indexed)
        target_region_prob = pmf[target_start:target_end].sum()
        
        # Peak analysis
        peak_offset = np.argmax(pmf) + 1  # Convert to 1-indexed
        peak_prob = pmf[np.argmax(pmf)]
        
        # Distribution moments
        offsets = np.arange(1, K + 1)
        mean_offset = np.sum(offsets * pmf)
        var_offset = np.sum((offsets - mean_offset) ** 2 * pmf)
        std_offset = np.sqrt(var_offset)
        
        # Confidence metrics
        entropy = -np.sum(pmf * np.log(pmf + 1e-8))
        max_entropy = np.log(K)
        confidence = 1.0 - entropy / max_entropy
        
        return {
            'target_region_prob': float(target_region_prob),
            'peak_offset': int(peak_offset),
            'peak_prob': float(peak_prob),
            'mean_offset': float(mean_offset),
            'std_offset': float(std_offset),
            'confidence': float(confidence),
            'entropy': float(entropy)
        }
    
    def _make_trading_decision(self, results: Dict) -> Dict:
        """Make trading decision based on predictions."""
        target_prob = results['target_region_prob']
        peak_offset = results['peak_offset']
        confidence = results['confidence']
        uncertainty = results.get('uncertainty', 0.0)
        
        # Decision logic
        should_buy = False
        reason = "No action"
        
        # Main condition: high probability in target region
        if target_prob >= self.confidence_threshold:
            if confidence >= 0.4:  # Adjusted for realistic model confidence
                should_buy = True
                reason = f"High target probability ({target_prob:.3f}) with confidence ({confidence:.3f})"
            else:
                reason = f"Target probability {target_prob:.3f} but low confidence ({confidence:.3f})"
        
        # Alternative condition: peak very close to target
        elif abs(peak_offset - self.target_offset) <= 1 and results['peak_prob'] >= 0.4:
            should_buy = True
            reason = f"Peak at offset {peak_offset} (close to target {self.target_offset}) with prob {results['peak_prob']:.3f}"
        
        # Patience rule: if peak is at 6-7 and confidence is rising
        elif peak_offset in [6, 7] and confidence >= 0.8:
            should_buy = False  # Wait one more step
            reason = f"Peak at {peak_offset}, considering patience rule"
        
        else:
            reason = f"Target prob {target_prob:.3f} < threshold {self.confidence_threshold}"
        
        # Safety check: uncertainty filter
        if should_buy and uncertainty > self.uncertainty_threshold:
            should_buy = False
            reason += f" [BLOCKED: uncertainty {uncertainty:.2f} > {self.uncertainty_threshold}]"
        
        return {
            'should_buy': should_buy,
            'reason': reason,
            'target_prob': target_prob,
            'confidence': confidence
        }
    
    def simulate_sequence(self, sequence_data: List[Dict], token_id: int = 0) -> List[Dict]:
        """
        Simulate predictions on a full sequence.
        
        Args:
            sequence_data: List of records with features
            token_id: Token identifier
            
        Returns:
            List of predictions for each timestep
        """
        seq_len = self.config.get('seq_len', 256)
        results = []
        
        for i in range(len(sequence_data)):
            # Extract features window
            start_idx = max(0, i + 1 - seq_len)
            end_idx = i + 1
            
            window_features = []
            for idx in range(start_idx, end_idx):
                if idx < len(sequence_data):
                    features = sequence_data[idx]['features']
                    if isinstance(features, list):
                        window_features.append(features)
                    else:
                        window_features.append([sequence_data[idx]['current_price']])
            
            # Pad if necessary
            while len(window_features) < seq_len:
                if window_features:
                    window_features.insert(0, window_features[0])
                else:
                    window_features.append([0.0])
            
            # Convert to numpy
            features_array = np.array(window_features, dtype=np.float32)
            
            # Make prediction
            prediction = self.predict_time_to_bottom(features_array, token_id)
            
            # Add context
            prediction['timestep'] = i
            prediction['price'] = sequence_data[i]['current_price']
            prediction['original_proximity'] = sequence_data[i].get('proximity_score', 0.0)
            
            results.append(prediction)
        
        return results

def create_model_config(model_dir: str):
    """Create configuration file for the trained model."""
    config = {
        'input_dim': 6,  # Based on our feature set
        'd_model': 96,
        'n_blocks': 8,
        'max_horizon': 60,  # Match training config
        'n_tokens': 1,  # Match training data (single token)
        'seq_len': 256,
        'target_offset': 5,
        'slot_duration_ms': 400
    }
    
    config_path = os.path.join(model_dir, 'model_config.json')
    with open(config_path, 'w') as f:
        json.dump(config, f, indent=2)
    
    print(f"Model config saved to {config_path}")
    return config_path

def demo_inference():
    """Demonstrate inference on survival model."""
    model_dir = "E:/crypto-one/crypto_one_ft/features/survival_tcn_model"
    
    # Create config if doesn't exist
    config_path = os.path.join(model_dir, 'model_config.json')
    if not os.path.exists(config_path):
        config_path = create_model_config(model_dir)
    
    # Check for trained model
    model_path = os.path.join(model_dir, 'final_model.pt')
    if not os.path.exists(model_path):
        print(f"No trained model found at {model_path}")
        print("Please run train_survival_tcn.py first")
        return
    
    # Initialize predictor
    predictor = SurvivalPredictor(
        model_path=model_path,
        config_path=config_path,
        confidence_threshold=0.6
    )
    
    # Load test data
    test_data_path = "E:/crypto-one/survival_buy_signals.jsonl"
    if os.path.exists(test_data_path):
        print(f"\nTesting on survival data: {test_data_path}")
        
        # Load a few examples
        examples = []
        with open(test_data_path, 'r') as f:
            for i, line in enumerate(f):
                if i >= 100:  # Test on first 100 examples
                    break
                if line.strip():
                    examples.append(json.loads(line))
        
        # Test predictions
        buy_signals = 0
        for i, example in enumerate(examples):
            features = np.array(example['features'], dtype=np.float32)
            
            result = predictor.predict_time_to_bottom(features, token_id=0)
            
            if result['decision']['should_buy']:
                buy_signals += 1
                print(f"Step {i}: BUY SIGNAL")
                print(f"  Reason: {result['decision']['reason']}")
                print(f"  Target prob: {result['target_region_prob']:.3f}")
                print(f"  Peak offset: {result['peak_offset']}")
                print(f"  Confidence: {result['confidence']:.3f}")
                print()
        
        print(f"\nGenerated {buy_signals} buy signals from {len(examples)} examples")
        print(f"Signal rate: {buy_signals/len(examples)*100:.1f}%")
    
    else:
        print(f"Test data not found: {test_data_path}")
        print("Please run the survival label conversion first")

if __name__ == "__main__":
    demo_inference()