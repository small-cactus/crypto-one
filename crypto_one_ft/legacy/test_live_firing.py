"""
Test the live firing rule system with the trained survival model.
Demonstrates the three-gate system for production trading.
"""

import json
import numpy as np
from live_firing_rule import simulate_live_trading, create_live_trader

def test_live_firing_system():
    """Test the complete live firing system."""
    print("TESTING LIVE FIRING RULE SYSTEM")
    print("="*50)
    
    # Initialize system with calibrated threshold
    model_dir = "E:/crypto-one/crypto_one_ft/features/survival_tcn_model"
    model_path = f"{model_dir}/final_model.pt"
    config_path = f"{model_dir}/model_config.json"
    
    # Use best tau from training (around 0.45-0.50 based on F1 optimization)
    calibrated_tau = 0.45
    
    print(f"Loading model and firing rule with tau={calibrated_tau}")
    predictor, firing_rule = create_live_trader(model_path, config_path, calibrated_tau)
    
    # Load test sequence
    test_data_path = "E:/crypto-one/survival_labels_real_ttb.jsonl"
    sequence_data = []
    
    print(f"Loading test sequence from {test_data_path}")
    with open(test_data_path, 'r') as f:
        for i, line in enumerate(f):
            if i >= 50:  # Test on 50 timesteps
                break
            if line.strip():
                data = json.loads(line)
                # Convert features format for inference - use last timestep features
                last_timestep_features = data['features'][-1]  # Get last timestep [D]
                sequence_data.append({
                    'features': last_timestep_features,  # Single timestep features for simulation
                    'current_price': data['current_price'],
                    'time_to_bottom': data['time_to_bottom'],
                    'is_action_time': data['is_action_time']
                })
    
    print(f"Running live trading simulation on {len(sequence_data)} timesteps...")
    print("="*70)
    
    # Run simulation
    results = simulate_live_trading(predictor, firing_rule, sequence_data, history_length=5)
    
    # Analyze results
    fire_signals = [r for r in results if r['firing_decision']['should_fire']]
    action_times = [r for r in results if r.get('is_action_time', False)]
    
    print(f"\nLIVE TRADING SIMULATION RESULTS")
    print(f"="*50)
    print(f"Total timesteps: {len(results)}")
    print(f"Fire signals generated: {len(fire_signals)}")
    print(f"Actual action times: {len(action_times)}")
    print(f"Fire rate: {len(fire_signals)/len(results)*100:.1f}%")
    
    if fire_signals:
        print(f"\nFIRE SIGNAL DETAILS:")
        for i, signal in enumerate(fire_signals[:5]):  # Show first 5
            fd = signal['firing_decision']
            print(f"  Signal {i+1} (t={signal['timestep']}):")
            print(f"    Reason: {fd['reason']}")
            print(f"    Band prob: {fd['band_prob']:.3f}")
            print(f"    Gates: Band={fd['band_gate_passed']}, Trend={fd['trend_gate_passed']}, Micro={fd['microstructure_gate_passed']}")
            print(f"    Actual TTB: {signal['actual_ttb']}, Predicted: {signal['predicted_peak_offset']}")
            print()
    
    # Gate analysis
    band_passes = sum(1 for r in results if r['firing_decision']['band_gate_passed'])
    trend_passes = sum(1 for r in results if r['firing_decision']['trend_gate_passed'])
    micro_passes = sum(1 for r in results if r['firing_decision']['microstructure_gate_passed'])
    
    print(f"GATE ANALYSIS:")
    print(f"  Band gate passes: {band_passes}/{len(results)} ({band_passes/len(results)*100:.1f}%)")
    print(f"  Trend gate passes: {trend_passes}/{len(results)} ({trend_passes/len(results)*100:.1f}%)")
    print(f"  Microstructure gate passes: {micro_passes}/{len(results)} ({micro_passes/len(results)*100:.1f}%)")
    
    # Performance analysis
    if fire_signals and action_times:
        # Check how many fire signals were during actual action times
        correct_fires = 0
        for signal in fire_signals:
            timestep = signal['timestep']
            is_action = any(a['timestep'] == timestep for a in action_times)
            if is_action:
                correct_fires += 1
        
        precision = correct_fires / len(fire_signals) if fire_signals else 0
        recall = correct_fires / len(action_times) if action_times else 0
        f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0
        
        print(f"\nPERFORMANCE METRICS:")
        print(f"  Precision: {precision*100:.1f}% ({correct_fires}/{len(fire_signals)})")
        print(f"  Recall: {recall*100:.1f}% ({correct_fires}/{len(action_times)})")
        print(f"  F1 Score: {f1:.3f}")
    
    print(f"\nLive firing system test completed!")
    
    return results

if __name__ == "__main__":
    results = test_live_firing_system()