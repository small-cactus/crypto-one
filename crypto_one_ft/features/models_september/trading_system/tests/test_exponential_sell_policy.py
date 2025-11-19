#!/usr/bin/env python3
"""
Test Suite for Exponential SELL Policy

Validates that the exponential threshold decay works correctly and
matches the specified mathematical formula.
"""

import pytest
import math
import numpy as np
from pathlib import Path
import sys

# Add parent directory to path
sys.path.append(str(Path(__file__).parent.parent))

from sell_policy import SellScheduleExp, SellPolicy


class TestSellScheduleExp:
    """Test the exponential schedule calculation"""

    def test_default_parameters(self):
        """Test default parameter setup"""
        schedule = SellScheduleExp()

        assert schedule.t0_min == 10.0
        assert schedule.p0 == 0.90
        assert schedule.t1_min == 15.0
        assert schedule.p1 == 0.80
        assert schedule.p_floor == 0.60

        # Check tau calculation
        expected_tau = -(15 - 10) / math.log((0.80 - 0.60) / (0.90 - 0.60))
        assert abs(schedule.tau - expected_tau) < 0.001

    def test_anchor_point_validation(self):
        """Test that tau is calculated correctly from anchor points"""
        schedule = SellScheduleExp(
            t0_min=10,
            p0=0.90,
            t1_min=15,
            p1=0.80,
            p_floor=0.60
        )

        # At t0, threshold should be p0
        assert abs(schedule.threshold(10) - 0.90) < 0.001

        # At t1, threshold should be p1
        assert abs(schedule.threshold(15) - 0.80) < 0.001

    def test_threshold_decay(self):
        """Test exponential decay behavior"""
        schedule = SellScheduleExp()

        # Before t0, should be p0
        assert schedule.threshold(5) == 0.90
        assert schedule.threshold(10) == 0.90

        # After t0, should decay exponentially
        t_15 = schedule.threshold(15)
        t_20 = schedule.threshold(20)
        t_30 = schedule.threshold(30)

        # Should be decreasing
        assert t_15 > t_20 > t_30

        # Should approach floor asymptotically
        t_100 = schedule.threshold(100)
        assert abs(t_100 - 0.60) < 0.05  # Should be close to floor

        # Should never go below floor
        assert t_100 >= 0.60

    def test_mathematical_formula(self):
        """Test the exact mathematical formula"""
        schedule = SellScheduleExp(
            t0_min=10,
            p0=0.90,
            t1_min=15,
            p1=0.80,
            p_floor=0.60
        )

        # Manual calculation at t=20
        t = 20
        expected = 0.60 + (0.90 - 0.60) * math.exp(-(t - 10) / schedule.tau)
        actual = schedule.threshold(t)

        assert abs(actual - expected) < 0.001

    def test_edge_cases(self):
        """Test edge cases and boundary conditions"""
        schedule = SellScheduleExp()

        # Very large time should approach floor
        large_t = schedule.threshold(1000)
        assert abs(large_t - 0.60) < 0.001

        # Negative time should use p0
        assert schedule.threshold(-5) == 0.90

    def test_invalid_parameters(self):
        """Test parameter validation"""
        # t1 <= t0 should raise error
        with pytest.raises(ValueError):
            SellScheduleExp(t0_min=15, t1_min=10)

        # p0 <= p_floor should raise error
        with pytest.raises(ValueError):
            SellScheduleExp(p0=0.60, p_floor=0.70)

        # p1 >= p0 should raise error
        with pytest.raises(ValueError):
            SellScheduleExp(p0=0.80, p1=0.90)


class TestSellPolicy:
    """Test the complete SELL policy with confirmation and tracking"""

    def setup_method(self):
        """Setup test configuration"""
        self.config = {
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
        self.policy = SellPolicy(self.config)

    def test_position_lifecycle(self):
        """Test complete position lifecycle"""
        position_id = "test_position_1"

        # Start tracking
        self.policy.start_trade(position_id, entry_minute_index=100)
        assert position_id in self.policy.positions

        # Test decision at different times
        # At t=110 (10 minutes after entry), threshold should be 0.90
        result = self.policy.decide(position_id, 110, 0.85)
        assert result['decision'] == 'hold'
        assert result['reason'] == 'threshold_not_met'

        # High confidence should trigger exit
        result = self.policy.decide(position_id, 110, 0.92)
        # May need confirmation, check metadata
        if 'confirmation_met' in result['metadata']:
            assert result['metadata']['confirmation_met'] == False

        # Close position
        final_state = self.policy.close_position(position_id)
        assert final_state is not None
        assert position_id not in self.policy.positions

    def test_emergency_cutoff(self):
        """Test emergency cutoff triggers immediate exit"""
        position_id = "emergency_test"
        self.policy.start_trade(position_id, 100)

        # Emergency level confidence should trigger immediate exit
        result = self.policy.decide(position_id, 110, 0.996)
        assert result['decision'] == 'exit'
        assert result['reason'] == 'emergency_cutoff'
        assert result['metadata']['emergency_triggered'] == True

    def test_confirmation_logic(self):
        """Test confirmation requirement"""
        position_id = "confirm_test"
        self.policy.start_trade(position_id, 100)

        # First high reading - should not exit yet
        result = self.policy.decide(position_id, 115, 0.85)  # t=15, threshold≈0.80
        assert result['decision'] == 'hold'

        # Second high reading - should confirm and exit
        result = self.policy.decide(position_id, 116, 0.85)
        assert result['decision'] == 'exit'
        assert result['reason'] == 'threshold_confirmed'

    def test_ewma_smoothing(self):
        """Test EWMA smoothing of SELL probabilities"""
        position_id = "ewma_test"
        self.policy.start_trade(position_id, 100)

        # Feed some values and check EWMA
        probs = [0.70, 0.75, 0.80]
        for i, prob in enumerate(probs):
            result = self.policy.decide(position_id, 115 + i, prob)
            ewma = result['metadata']['ewma_sell']
            assert ewma is not None

        # EWMA should be influenced by recent values
        final_ewma = result['metadata']['ewma_sell']
        assert 0.70 < final_ewma < 0.80

    def test_multiple_positions(self):
        """Test tracking multiple positions simultaneously"""
        positions = ["pos1", "pos2", "pos3"]

        # Start all positions
        for i, pos_id in enumerate(positions):
            self.policy.start_trade(pos_id, 100 + i)

        assert len(self.policy.active_positions()) == 3

        # Make decisions for all
        for pos_id in positions:
            result = self.policy.decide(pos_id, 110, 0.75)
            assert 'decision' in result

        # Close one position
        self.policy.close_position("pos2")
        assert len(self.policy.active_positions()) == 2
        assert "pos2" not in self.policy.active_positions()

    def test_threshold_timeline(self):
        """Test threshold values at specific time points"""
        position_id = "timeline_test"
        self.policy.start_trade(position_id, 0)  # Start at minute 0

        # Test specific thresholds
        test_points = [
            (10, 0.90),   # At t0
            (15, 0.80),   # At t1
            (20, None),   # Between anchors
            (30, None),   # Later point
        ]

        for minute, expected in test_points:
            result = self.policy.decide(position_id, minute, 0.50)
            actual_threshold = result['metadata']['base_threshold']

            if expected is not None:
                assert abs(actual_threshold - expected) < 0.01
            else:
                # Just check it's decreasing and reasonable
                assert 0.60 <= actual_threshold <= 0.90

    def test_min_hold_period(self):
        """Test minimum hold period enforcement"""
        # Set up policy with min hold period
        config_with_hold = self.config.copy()
        config_with_hold['sell_policy']['min_hold_hard'] = 5  # 5 minutes

        policy = SellPolicy(config_with_hold)
        position_id = "hold_test"
        policy.start_trade(position_id, 100)

        # High confidence but within hold period
        result = policy.decide(position_id, 103, 0.99)  # 3 minutes later
        assert result['decision'] == 'hold'
        assert result['reason'] == 'min_hold_period'

        # After hold period, should work normally
        result = policy.decide(position_id, 106, 0.99)  # 6 minutes later
        assert result['decision'] == 'exit'

    def test_performance_metrics(self):
        """Test performance and ensure reasonable execution time"""
        import time

        position_id = "perf_test"
        self.policy.start_trade(position_id, 100)

        # Time multiple decisions
        start_time = time.time()
        for i in range(100):
            self.policy.decide(position_id, 110 + i, 0.75)

        elapsed = time.time() - start_time
        # Should be fast - less than 10ms per decision
        assert elapsed < 1.0

    def test_serialization(self):
        """Test that results can be serialized"""
        import json

        position_id = "serial_test"
        self.policy.start_trade(position_id, 100)

        result = self.policy.decide(position_id, 110, 0.75)

        # Should be JSON serializable
        try:
            json.dumps(result, default=str)
        except Exception as e:
            pytest.fail(f"Result not JSON serializable: {e}")


def test_integration_example():
    """Integration test showing typical usage"""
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

    # Simulate a trading scenario
    position_id = "BTC_trade_001"
    entry_minute = 1000

    # Start position
    policy.start_trade(position_id, entry_minute)

    # Simulate confidence values over time
    scenarios = [
        (1010, 0.75, 'hold'),     # t=10min, below threshold
        (1015, 0.85, 'hold'),     # t=15min, above threshold but need confirmation
        (1016, 0.85, 'exit'),     # t=16min, confirmed
    ]

    for minute, confidence, expected_decision in scenarios:
        result = policy.decide(position_id, minute, confidence)
        assert result['decision'] == expected_decision

        if expected_decision == 'exit':
            break

    # Clean up
    policy.close_position(position_id)


if __name__ == "__main__":
    # Run tests
    pytest.main([__file__, "-v"])