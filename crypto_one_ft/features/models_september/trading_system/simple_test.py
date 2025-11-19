#!/usr/bin/env python3
"""
Simple test script for exponential SELL policy (without pytest dependency)
"""

import math
import sys
from pathlib import Path

# Add parent directory to path
sys.path.append(str(Path(__file__).parent))

from sell_policy import SellScheduleExp, SellPolicy


def test_exponential_schedule():
    """Test the exponential schedule calculation"""
    print("Testing SellScheduleExp...")

    # Create schedule with default parameters
    schedule = SellScheduleExp()

    # Test default parameters
    assert schedule.t0_min == 10.0
    assert schedule.p0 == 0.90
    assert schedule.t1_min == 15.0
    assert schedule.p1 == 0.80
    assert schedule.p_floor == 0.60

    # Test tau calculation
    expected_tau = -(15 - 10) / math.log((0.80 - 0.60) / (0.90 - 0.60))
    assert abs(schedule.tau - expected_tau) < 0.001
    print(f"✓ Tau calculated correctly: {schedule.tau:.3f}")

    # Test anchor points
    assert abs(schedule.threshold(10) - 0.90) < 0.001
    assert abs(schedule.threshold(15) - 0.80) < 0.001
    print("✓ Anchor points validated")

    # Test decay behavior
    t_20 = schedule.threshold(20)
    t_30 = schedule.threshold(30)
    t_60 = schedule.threshold(60)

    assert t_20 > t_30 > t_60  # Should be decreasing
    assert t_60 >= 0.60  # Should not go below floor
    print("✓ Exponential decay behavior correct")

    # Test edge cases
    assert schedule.threshold(5) == 0.90  # Before t0
    assert abs(schedule.threshold(1000) - 0.60) < 0.01  # Asymptotic floor
    print("✓ Edge cases handled correctly")

    print("SellScheduleExp tests PASSED!\n")


def test_sell_policy():
    """Test the complete SELL policy"""
    print("Testing SellPolicy...")

    config = {
        'sell_policy': {
            'type': 'exponential_v1',
            't0_min': 10,
            'p0': 0.90,
            't1_min': 15,
            'p1': 0.80,
            'p_floor': 0.60,
            'emergency_cutoff': 0.995,
            'confirm_hits': 2,
            'ewma_alpha': 0.6,
            'threshold_margin': 0.00,
            'log_debug': False
        }
    }

    policy = SellPolicy(config)

    # Test position lifecycle
    position_id = "test_position_1"
    policy.start_trade(position_id, entry_minute_index=100)
    assert position_id in policy.positions
    print("✓ Position tracking started")

    # Test decision at t=10 minutes (should require 90% confidence)
    result = policy.decide(position_id, 110, 0.85)
    assert result['decision'] == 'hold'
    assert result['reason'] == 'threshold_not_met'
    print("✓ Normal threshold decision correct")

    # Test emergency cutoff
    result = policy.decide(position_id, 111, 0.996)
    assert result['decision'] == 'exit'
    assert result['reason'] == 'emergency_cutoff'
    print("✓ Emergency cutoff triggered correctly")

    # Clean up
    policy.close_position(position_id)
    assert position_id not in policy.positions
    print("✓ Position cleanup successful")

    print("SellPolicy tests PASSED!\n")


def test_mathematical_accuracy():
    """Test mathematical accuracy of the formula"""
    print("Testing mathematical accuracy...")

    schedule = SellScheduleExp(
        t0_min=10,
        p0=0.90,
        t1_min=15,
        p1=0.80,
        p_floor=0.60
    )

    # Manual calculation of tau
    tau_manual = -(15-10) / math.log((0.80-0.60)/(0.90-0.60))
    assert abs(schedule.tau - tau_manual) < 1e-10
    print(f"✓ Tau matches manual calculation: {tau_manual:.6f}")

    # Test formula at specific points
    test_points = [10, 12, 15, 18, 20, 25, 30]
    for t in test_points:
        if t <= 10:
            expected = 0.90
        else:
            expected = 0.60 + (0.90 - 0.60) * math.exp(-(t - 10) / tau_manual)

        actual = schedule.threshold(t)
        assert abs(actual - expected) < 1e-10

    print("✓ Mathematical formula implemented correctly")
    print("Mathematical accuracy tests PASSED!\n")


def test_trading_scenarios():
    """Test realistic trading scenarios"""
    print("Testing trading scenarios...")

    config = {
        'sell_policy': {
            'type': 'exponential_v1',
            't0_min': 10,
            'p0': 0.90,
            't1_min': 15,
            'p1': 0.80,
            'p_floor': 0.60,
            'emergency_cutoff': 0.995,
            'confirm_hits': 2,
            'ewma_alpha': 0.6,
            'log_debug': False
        }
    }

    policy = SellPolicy(config)

    # Scenario 1: Normal exit after confirmation
    pos_id = "scenario_1"
    policy.start_trade(pos_id, 1000)

    # t=15min, threshold≈80%, confidence=85% -> should need confirmation
    result1 = policy.decide(pos_id, 1015, 0.85)
    assert result1['decision'] == 'hold'  # First hit, needs confirmation

    # Second hit -> should exit
    result2 = policy.decide(pos_id, 1016, 0.85)
    assert result2['decision'] == 'exit'
    assert result2['reason'] == 'threshold_confirmed'

    policy.close_position(pos_id)
    print("✓ Scenario 1: Confirmed exit working")

    # Scenario 2: Emergency exit
    pos_id = "scenario_2"
    policy.start_trade(pos_id, 2000)

    result = policy.decide(pos_id, 2005, 0.997)  # t=5min, very high confidence
    assert result['decision'] == 'exit'
    assert result['reason'] == 'emergency_cutoff'

    policy.close_position(pos_id)
    print("✓ Scenario 2: Emergency exit working")

    print("Trading scenarios tests PASSED!\n")


def main():
    """Run all tests"""
    print("=" * 60)
    print("EXPONENTIAL SELL POLICY TEST SUITE")
    print("=" * 60)

    try:
        test_exponential_schedule()
        test_mathematical_accuracy()
        test_sell_policy()
        test_trading_scenarios()

        print("=" * 60)
        print("🎉 ALL TESTS PASSED!")
        print("=" * 60)
        print("The exponential SELL policy is working correctly:")
        print("• Mathematical formula implemented accurately")
        print("• Anchor points validated (10min=90%, 15min=80%)")
        print("• Exponential decay to 60% floor")
        print("• Emergency cutoff at 99.5%")
        print("• Confirmation logic functioning")
        print("• Position tracking operational")
        print()
        print("The system is ready for trading! 🚀")

    except Exception as e:
        print(f"❌ TEST FAILED: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)


if __name__ == "__main__":
    main()