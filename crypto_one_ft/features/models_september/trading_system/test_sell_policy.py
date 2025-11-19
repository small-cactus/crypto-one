#!/usr/bin/env python3
"""
Unit tests for the Exponential SELL Threshold Trading System.

Tests verify:
- tau calculation accuracy
- Threshold values at key time points
- Proper decay behavior
- Emergency exit trigger
- EWMA smoothing
- Confirmation logic
- Position state management
"""

import unittest
import math
import tempfile
import os
import yaml
from sell_policy import SellScheduleExp, SellPolicy


class TestSellScheduleExp(unittest.TestCase):
    """Test the exponential schedule calculation."""

    def setUp(self):
        """Set up test fixtures."""
        self.schedule = SellScheduleExp(
            t0_min=10.0,
            p0=0.90,
            t1_min=15.0,
            p1=0.80,
            p_floor=0.60
        )

    def test_tau_calculation(self):
        """Test that tau is calculated correctly."""
        expected_tau = 12.33  # Approximately
        self.assertAlmostEqual(self.schedule.tau, expected_tau, places=2)

    def test_exact_tau_calculation(self):
        """Test exact tau calculation with known values."""
        # tau = -(t1-t0) / ln((p1-p_floor)/(p0-p_floor))
        # tau = -(15-10) / ln((0.80-0.60)/(0.90-0.60))
        # tau = -5 / ln(0.20/0.30) = -5 / ln(2/3) ≈ 12.328
        expected_tau = -5 / math.log(2/3)
        self.assertAlmostEqual(self.schedule.tau, expected_tau, places=6)

    def test_threshold_at_key_points(self):
        """Test threshold values at specific time points."""
        # At t0=10, should be exactly p0=0.90
        self.assertAlmostEqual(self.schedule.threshold(10), 0.90, places=3)

        # At t1=15, should be exactly p1=0.80
        self.assertAlmostEqual(self.schedule.threshold(15), 0.80, places=3)

        # Before t0, should be p0
        self.assertAlmostEqual(self.schedule.threshold(5), 0.90, places=3)

        # Test intermediate points (adjust expected values)
        self.assertAlmostEqual(self.schedule.threshold(20), 0.733, places=2)
        self.assertAlmostEqual(self.schedule.threshold(30), 0.657, places=2)

        # At large t, should approach p_floor
        self.assertAlmostEqual(self.schedule.threshold(1000), 0.60, places=2)

    def test_monotonic_decay(self):
        """Test that threshold decreases monotonically."""
        times = [10, 15, 20, 25, 30, 40, 50, 60, 100]
        thresholds = [self.schedule.threshold(t) for t in times]

        for i in range(1, len(thresholds)):
            self.assertLessEqual(thresholds[i], thresholds[i-1],
                               f"Threshold should decrease: t={times[i-1]} vs t={times[i]}")

    def test_boundary_values(self):
        """Test boundary conditions."""
        # Should never go below floor
        for t in [0, 10, 50, 100, 1000]:
            threshold = self.schedule.threshold(t)
            self.assertGreaterEqual(threshold, self.schedule.p_floor)
            self.assertLessEqual(threshold, self.schedule.p0)

    def test_invalid_parameters(self):
        """Test that invalid parameters raise errors."""
        # t1 <= t0
        with self.assertRaises(ValueError):
            SellScheduleExp(t0_min=15, t1_min=10, p0=0.9, p1=0.8, p_floor=0.6)

        # p1 >= p0
        with self.assertRaises(ValueError):
            SellScheduleExp(t0_min=10, t1_min=15, p0=0.8, p1=0.9, p_floor=0.6)

        # p0 <= p_floor
        with self.assertRaises(ValueError):
            SellScheduleExp(t0_min=10, t1_min=15, p0=0.6, p1=0.8, p_floor=0.6)


class TestSellPolicy(unittest.TestCase):
    """Test the complete SELL policy implementation."""

    def setUp(self):
        """Set up test fixtures."""
        self.config = {
            'sell_policy': {
                'type': 'exponential_v1',
                't0_min': 10,
                'p0': 0.90,
                't1_min': 15,
                'p1': 0.80,
                'p_floor': 0.60,
                'min_hold_hard': 2,
                'emergency_cutoff': 0.995,
                'confirm_hits': 2,
                'ewma_alpha': 0.6,
                'threshold_margin': 0.02,
                'log_debug': False
            }
        }
        self.policy = SellPolicy(self.config)

    def test_initialization(self):
        """Test policy initialization."""
        self.assertEqual(self.policy.policy_type, 'exponential_v1')
        self.assertEqual(self.policy.confirm_hits, 2)
        self.assertEqual(self.policy.emergency_cutoff, 0.995)
        self.assertAlmostEqual(self.policy.schedule.tau, 12.33, places=1)

    def test_position_lifecycle(self):
        """Test complete position lifecycle."""
        position_id = "TEST_001"

        # Start position
        self.policy.start_trade(position_id, entry_minute_index=100)
        self.assertIn(position_id, self.policy.active_positions())

        # Check initial state
        state = self.policy.get_position_state(position_id)
        self.assertEqual(state['entry_minute'], 100)
        self.assertEqual(len(state['sell_history']), 0)

        # Make a decision
        result = self.policy.decide(position_id, 105, 0.85)
        self.assertEqual(result['decision'], 'hold')  # Should hold due to min_hold_hard

        # Close position
        final_state = self.policy.close_position(position_id)
        self.assertIsNotNone(final_state)
        self.assertNotIn(position_id, self.policy.active_positions())

    def test_minimum_hold_period(self):
        """Test minimum hold period enforcement."""
        position_id = "TEST_MIN_HOLD"
        self.policy.start_trade(position_id, 100)

        # Should hold even with high sell probability due to min_hold_hard=2
        result = self.policy.decide(position_id, 101, 0.99)  # 1 minute after entry
        self.assertEqual(result['decision'], 'hold')
        self.assertEqual(result['reason'], 'min_hold_period')

        # After min_hold_hard period, should consider emergency cutoff
        result = self.policy.decide(position_id, 103, 0.996)  # 3 minutes after entry, above emergency cutoff
        # Should exit due to emergency cutoff
        self.assertEqual(result['decision'], 'exit')
        self.assertEqual(result['reason'], 'emergency_cutoff')

    def test_emergency_exit(self):
        """Test emergency exit trigger."""
        position_id = "TEST_EMERGENCY"
        self.policy.start_trade(position_id, 100)

        # Emergency exit should override everything
        result = self.policy.decide(position_id, 115, 0.996)  # Above emergency_cutoff
        self.assertEqual(result['decision'], 'exit')
        self.assertEqual(result['reason'], 'emergency_cutoff')
        self.assertTrue(result['metadata']['emergency_triggered'])

    def test_ewma_calculation(self):
        """Test EWMA smoothing calculation."""
        position_id = "TEST_EWMA"
        self.policy.start_trade(position_id, 100)

        # First value should initialize EWMA
        result1 = self.policy.decide(position_id, 115, 0.70)
        ewma1 = result1['metadata']['ewma_sell']
        self.assertAlmostEqual(ewma1, 0.70, places=3)

        # Second value should update EWMA
        result2 = self.policy.decide(position_id, 116, 0.80)
        ewma2 = result2['metadata']['ewma_sell']
        expected_ewma2 = 0.6 * 0.80 + 0.4 * 0.70  # alpha=0.6
        self.assertAlmostEqual(ewma2, expected_ewma2, places=3)

    def test_confirmation_logic(self):
        """Test confirmation requirement logic."""
        position_id = "TEST_CONFIRM"
        self.policy.start_trade(position_id, 100)

        # Need 2 confirmations, threshold at t=15 should be ~0.82 (0.80 + 0.02 margin)
        base_threshold = self.policy.schedule.threshold(15)  # 0.80
        adjusted_threshold = base_threshold + 0.02  # 0.82

        # First high value - not enough confirmations
        result1 = self.policy.decide(position_id, 115, 0.85)
        self.assertEqual(result1['decision'], 'hold')
        self.assertEqual(result1['reason'], 'confirmation_pending')

        # Second high value - should get confirmation
        result2 = self.policy.decide(position_id, 116, 0.83)
        self.assertEqual(result2['decision'], 'exit')
        self.assertEqual(result2['reason'], 'threshold_confirmed')
        self.assertTrue(result2['metadata']['confirmation_met'])

    def test_threshold_progression(self):
        """Test that threshold decreases over time as expected."""
        position_id = "TEST_THRESHOLD"
        self.policy.start_trade(position_id, 100)

        test_times = [110, 115, 120, 130, 160]  # 10, 15, 20, 30, 60 minutes after entry
        expected_base = [0.90, 0.80, 0.733, 0.657, 0.605]  # Approximate values

        for i, minute_idx in enumerate(test_times):
            result = self.policy.decide(position_id, minute_idx, 0.5)  # Low sell prob
            base_threshold = result['metadata']['base_threshold']
            self.assertAlmostEqual(base_threshold, expected_base[i], places=1)

    def test_multiple_positions(self):
        """Test handling multiple positions simultaneously."""
        pos1, pos2 = "POS1", "POS2"

        # Start two positions at different times
        self.policy.start_trade(pos1, 100)
        self.policy.start_trade(pos2, 105)

        self.assertEqual(len(self.policy.active_positions()), 2)

        # Make decisions for both
        result1 = self.policy.decide(pos1, 115, 0.85)  # 15 minutes after entry
        result2 = self.policy.decide(pos2, 115, 0.85)  # 10 minutes after entry

        # Should have different thresholds due to different entry times
        threshold1 = result1['metadata']['base_threshold']
        threshold2 = result2['metadata']['base_threshold']
        self.assertNotEqual(threshold1, threshold2)

        # Close one position
        self.policy.close_position(pos1)
        self.assertEqual(len(self.policy.active_positions()), 1)
        self.assertIn(pos2, self.policy.active_positions())

    def test_config_loading(self):
        """Test configuration loading from file."""
        # Create temporary config file
        config_data = {
            'sell_policy': {
                'type': 'exponential_v1',
                't0_min': 12,
                'p0': 0.88,
                'p_floor': 0.65,
                'emergency_cutoff': 0.990
            }
        }

        with tempfile.NamedTemporaryFile(mode='w', suffix='.yml', delete=False) as f:
            yaml.dump(config_data, f)
            temp_config_path = f.name

        try:
            # Load config and create policy
            from sell_policy import load_config, create_sell_policy
            loaded_config = load_config(temp_config_path)
            self.assertEqual(loaded_config['sell_policy']['t0_min'], 12)

            # Test creating policy from file
            policy_from_file = SellPolicy(loaded_config)
            self.assertEqual(policy_from_file.schedule.t0_min, 12)
            self.assertEqual(policy_from_file.emergency_cutoff, 0.990)

        finally:
            os.unlink(temp_config_path)


class TestIntegrationScenarios(unittest.TestCase):
    """Test realistic integration scenarios."""

    def setUp(self):
        """Set up realistic test configuration."""
        self.config = {
            'sell_policy': {
                'type': 'exponential_v1',
                't0_min': 10,
                'p0': 0.90,
                't1_min': 15,
                'p1': 0.80,
                'p_floor': 0.60,
                'min_hold_hard': 1,
                'emergency_cutoff': 0.995,
                'confirm_hits': 2,
                'ewma_alpha': 0.6,
                'threshold_margin': 0.00,
                'log_debug': False
            }
        }
        self.policy = SellPolicy(self.config)

    def test_realistic_trading_sequence(self):
        """Test a realistic trading sequence with varying probabilities."""
        position_id = "REALISTIC_001"
        entry_minute = 1000
        self.policy.start_trade(position_id, entry_minute)

        # Simulate realistic probability sequence
        test_sequence = [
            (1005, 0.75),   # 5 min: below threshold, hold
            (1010, 0.85),   # 10 min: below 0.90 threshold, hold
            (1012, 0.88),   # 12 min: still building up
            (1015, 0.82),   # 15 min: at threshold (0.80), but need confirmation
            (1016, 0.83),   # 16 min: confirmed, should exit
        ]

        results = []
        for minute_idx, sell_prob in test_sequence:
            result = self.policy.decide(position_id, minute_idx, sell_prob)
            results.append((minute_idx, sell_prob, result['decision'], result['reason']))

            if result['decision'] == 'exit':
                break

        # Verify expected behavior
        self.assertEqual(results[0][2], 'hold')  # First decision: hold
        self.assertEqual(results[-1][2], 'exit')  # Last decision: exit
        self.assertEqual(results[-1][3], 'threshold_confirmed')  # Exit reason

    def test_no_exit_scenario(self):
        """Test scenario where position never reaches exit criteria."""
        position_id = "NO_EXIT_001"
        entry_minute = 2000
        self.policy.start_trade(position_id, entry_minute)

        # Simulate probabilities that never reach confirmation
        test_sequence = [
            (2010, 0.85),   # Below 0.90 threshold
            (2015, 0.75),   # Below 0.80 threshold
            (2020, 0.65),   # Below threshold
            (2030, 0.62),   # Below threshold
            (2060, 0.59),   # Below floor threshold at t=60 (~0.605)
        ]

        for minute_idx, sell_prob in test_sequence:
            result = self.policy.decide(position_id, minute_idx, sell_prob)
            self.assertEqual(result['decision'], 'hold')

        # Position should still be active
        self.assertIn(position_id, self.policy.active_positions())

    def test_immediate_emergency_exit(self):
        """Test immediate emergency exit scenario."""
        position_id = "EMERGENCY_001"
        entry_minute = 3000
        self.policy.start_trade(position_id, entry_minute)

        # Immediate high probability should trigger emergency exit
        result = self.policy.decide(position_id, 3002, 0.998)
        self.assertEqual(result['decision'], 'exit')
        self.assertEqual(result['reason'], 'emergency_cutoff')


if __name__ == '__main__':
    # Configure logging for tests
    import logging
    logging.basicConfig(level=logging.WARNING)

    # Run all tests
    unittest.main(verbosity=2)