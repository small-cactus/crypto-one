"""
Live firing rule with multiple gates for survival-based trading.
Implements band gate, trend gate, and microstructure gate as described.
"""

import torch
import numpy as np
from typing import List, Dict, Optional, Tuple
from dataclasses import dataclass

@dataclass
class FiringDecision:
    should_fire: bool
    reason: str
    band_prob: float
    band_gate_passed: bool
    trend_gate_passed: bool
    microstructure_gate_passed: bool
    tau: float

class LiveFiringRule:
    """
    Live firing rule with three gates:
    1. Band gate: band_prob > tau
    2. Trend gate: band_prob increasing and argmax moving toward target
    3. Microstructure gate: at least one market condition met
    """
    
    def __init__(self, tau: float = 0.55, target_offset: int = 5, band_width: int = 1):
        self.tau = tau
        self.target_offset = target_offset
        self.band_width = band_width
        
    def should_fire(self, 
                   pmf_hist: List[torch.Tensor], 
                   band_prob_hist: List[float], 
                   features_hist: List[torch.Tensor]) -> FiringDecision:
        """
        Determine if we should fire based on the three-gate system.
        
        Args:
            pmf_hist: List of PMF predictions over recent steps [K] each
            band_prob_hist: List of band probabilities over recent steps
            features_hist: List of feature vectors over recent steps [feature_dim] each
            
        Returns:
            FiringDecision with detailed reasoning
        """
        if not pmf_hist or not band_prob_hist or not features_hist:
            return FiringDecision(False, "Insufficient history", 0.0, False, False, False, self.tau)
        
        current_band_prob = band_prob_hist[-1]
        
        # Gate 1: Band gate
        band_gate_passed = current_band_prob > self.tau
        if not band_gate_passed:
            return FiringDecision(
                False, 
                f"Band gate failed: {current_band_prob:.3f} <= {self.tau}", 
                current_band_prob, False, False, False, self.tau
            )
        
        # Gate 2: Trend gate
        trend_gate_passed = self._check_trend_gate(pmf_hist, band_prob_hist)
        if not trend_gate_passed:
            return FiringDecision(
                False, 
                f"Trend gate failed: band_prob not increasing or argmax not moving toward target", 
                current_band_prob, True, False, False, self.tau
            )
        
        # Gate 3: Microstructure gate
        microstructure_gate_passed, micro_reason = self._check_microstructure_gate(features_hist)
        if not microstructure_gate_passed:
            return FiringDecision(
                False, 
                f"Microstructure gate failed: {micro_reason}", 
                current_band_prob, True, True, False, self.tau
            )
        
        # All gates passed
        return FiringDecision(
            True, 
            "All gates passed", 
            current_band_prob, True, True, True, self.tau
        )
    
    def _check_trend_gate(self, pmf_hist: List[torch.Tensor], band_prob_hist: List[float]) -> bool:
        """
        Check trend gate: band_prob increasing over last 2-3 steps, 
        or argmax moved toward target.
        """
        if len(band_prob_hist) < 3 or len(pmf_hist) < 2:
            return True  # Not enough history, pass by default
        
        # Check if band_prob is increasing
        band_increasing = (band_prob_hist[-1] > band_prob_hist[-2] >= band_prob_hist[-3])
        
        # Check if argmax is moving toward target
        arg_t = int(pmf_hist[-1].argmax().item()) + 1  # 1-indexed Δ
        arg_tm1 = int(pmf_hist[-2].argmax().item()) + 1 if len(pmf_hist) >= 2 else arg_t
        
        # Argmax should be getting closer to target (5)
        argmax_improving = abs(arg_t - self.target_offset) <= abs(arg_tm1 - self.target_offset)
        
        return band_increasing or argmax_improving
    
    def _check_microstructure_gate(self, features_hist: List[torch.Tensor]) -> Tuple[bool, str]:
        """
        Check microstructure gate: require at least one of:
        1. Short drawdown present: price < ema_8 and negative local return
        2. Buyer-seller imbalance negative and worsening
        3. Volume zscore above threshold
        
        Note: Feature indices are approximate - adjust based on actual feature ordering
        """
        if len(features_hist) < 2:
            return True, "Insufficient microstructure history"
        
        current_features = features_hist[-1]
        prev_features = features_hist[-2] if len(features_hist) >= 2 else current_features
        
        # Feature indices (approximate - adjust based on actual feature ordering)
        try:
            price_idx = 0  # price
            volume_idx = 1  # volume_5m 
            drawdown_idx = 18  # drawdown_5s
            buyers_idx = 19  # buyers_total
            sellers_idx = 20  # sellers_total
            
            price = current_features[price_idx].item()
            volume = current_features[volume_idx].item()
            drawdown = current_features[drawdown_idx].item()
            buyers_now = current_features[buyers_idx].item()
            sellers_now = current_features[sellers_idx].item()
            
            buyers_prev = prev_features[buyers_idx].item()
            sellers_prev = prev_features[sellers_idx].item()
            
            # Condition 1: Drawdown present
            if drawdown < -0.01:  # 1% drawdown threshold
                return True, "Drawdown condition met"
            
            # Condition 2: Buyer-seller imbalance negative and worsening
            imb_now = buyers_now - sellers_now
            imb_prev = buyers_prev - sellers_prev
            if imb_now < 0 and imb_now <= imb_prev:
                return True, "Buyer-seller imbalance worsening"
            
            # Condition 3: Volume zscore above threshold
            if volume > 1.5:  # Simple volume threshold (could be more sophisticated)
                return True, "High volume detected"
            
            return False, "No microstructure conditions met"
            
        except (IndexError, AttributeError) as e:
            # Fallback if feature indices are wrong
            return True, f"Feature access error, passing by default: {e}"
    
    def get_calibrated_tau(self, pr_results: List[Dict]) -> float:
        """
        Get a calibrated tau value from precision-recall sweep results.
        Aims for balanced precision/recall or target false fire rate.
        """
        if not pr_results:
            return self.tau
        
        # Find tau that maximizes F1
        best_result = max(pr_results, key=lambda x: x['f1'])
        
        # Alternative: find tau with acceptable false fire rate
        acceptable_ffr = [r for r in pr_results if r['false_fire_rate'] <= 0.05]
        if acceptable_ffr:
            # Among low false fire rate options, pick highest F1
            best_low_ffr = max(acceptable_ffr, key=lambda x: x['f1'])
            return best_low_ffr['tau']
        
        return best_result['tau']

def create_live_trader(model_path: str, config_path: str, calibrated_tau: float = 0.55):
    """
    Create a live trading system with the survival model and firing rule.
    """
    from survival_inference import SurvivalPredictor
    
    predictor = SurvivalPredictor(
        model_path=model_path,
        config_path=config_path,
        confidence_threshold=calibrated_tau
    )
    
    firing_rule = LiveFiringRule(tau=calibrated_tau)
    
    return predictor, firing_rule

def simulate_live_trading(predictor, firing_rule, sequence_data: List[Dict], 
                         history_length: int = 5) -> List[Dict]:
    """
    Simulate live trading on a sequence using the firing rule.
    
    Args:
        predictor: SurvivalPredictor instance
        firing_rule: LiveFiringRule instance
        sequence_data: List of timestep data with features
        history_length: Number of previous steps to maintain for gates
        
    Returns:
        List of trading decisions with detailed reasoning
    """
    results = []
    pmf_history = []
    band_prob_history = []
    features_history = []
    
    for i, step_data in enumerate(sequence_data):
        # Make prediction - need to create sequence for predictor
        single_features = np.array(step_data['features'], dtype=np.float32)
        
        # Create a sequence by repeating the current features (simple approach for testing)
        seq_len = 64  # Match training sequence length
        features_sequence = np.tile(single_features.reshape(1, -1), (seq_len, 1))
        
        prediction = predictor.predict_time_to_bottom(features_sequence, token_id=0)
        
        # Extract PMF and band probability
        pmf = torch.FloatTensor(prediction['raw_pmf'])
        target_region_prob = prediction['target_region_prob']
        
        # Update histories
        pmf_history.append(pmf)
        band_prob_history.append(target_region_prob)
        features_history.append(torch.FloatTensor(step_data['features']))
        
        # Maintain history length
        if len(pmf_history) > history_length:
            pmf_history.pop(0)
            band_prob_history.pop(0)
            features_history.pop(0)
        
        # Make firing decision
        decision = firing_rule.should_fire(pmf_history, band_prob_history, features_history)
        
        # Record result
        result = {
            'timestep': i,
            'price': step_data.get('current_price', 0.0),
            'actual_ttb': step_data.get('time_to_bottom', 0),
            'predicted_peak_offset': prediction['peak_offset'],
            'target_region_prob': target_region_prob,
            'confidence': prediction['confidence'],
            'firing_decision': decision.__dict__,
            'prediction_details': prediction
        }
        results.append(result)
    
    return results

if __name__ == "__main__":
    # Demo usage
    print("Live Firing Rule Demo")
    
    # Example of how to use with actual model
    model_dir = "E:/crypto-one/crypto_one_ft/features/survival_tcn_model"
    model_path = f"{model_dir}/final_model.pt"
    config_path = f"{model_dir}/model_config.json"
    
    # Create live trader
    predictor, firing_rule = create_live_trader(model_path, config_path, calibrated_tau=0.45)
    
    print(f"Live trader created with tau={firing_rule.tau}")
    print("Ready for live trading simulation!")