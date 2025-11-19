#!/usr/bin/env python3
"""
Exponential SELL Threshold Trading System

This module implements an exponentially relaxing confidence threshold for SELL decisions.
The threshold starts very strict (90% confidence) right after entry and relaxes exponentially
over time to asymptotically approach a floor (60% confidence).

Author: Claude Code Implementation
Created: 2025-09-13
"""

import math
import logging
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple, Any
from collections import deque
import yaml


@dataclass
class SellScheduleExp:
    """
    Manages exponential threshold calculation for SELL decisions.

    Mathematical formula:
    threshold(t) = p_floor + (p0 - p_floor) * exp(-max(0, t-t0) / tau)

    Where tau is calculated from two anchor points:
    tau = -(t1-t0) / ln((p1-p_floor)/(p0-p_floor))
    """

    t0_min: float = 10.0     # Anchor minute where p0 applies
    p0: float = 0.90         # Required SELL probability at t0
    t1_min: float = 15.0     # Second anchor for calibrating tau
    p1: float = 0.80         # Required SELL probability at t1
    p_floor: float = 0.60    # Asymptotic floor

    def __post_init__(self):
        """Calculate tau from the two anchor points."""
        if self.t1_min <= self.t0_min:
            raise ValueError("t1_min must be greater than t0_min")
        if self.p0 <= self.p_floor or self.p1 <= self.p_floor:
            raise ValueError("p0 and p1 must be greater than p_floor")
        if self.p1 >= self.p0:
            raise ValueError("p1 must be less than p0 for proper decay")

        # Calculate tau: tau = -(t1-t0) / ln((p1-p_floor)/(p0-p_floor))
        numerator = self.p1 - self.p_floor
        denominator = self.p0 - self.p_floor

        if numerator <= 0 or denominator <= 0:
            raise ValueError("Invalid anchor points for tau calculation")

        self.tau = -(self.t1_min - self.t0_min) / math.log(numerator / denominator)

    def threshold(self, t_minutes: float) -> float:
        """
        Calculate the exponential threshold at time t minutes since entry.

        Args:
            t_minutes: Minutes since entry

        Returns:
            Threshold value between p_floor and p0
        """
        if t_minutes <= self.t0_min:
            # Before anchor point, use maximum threshold
            return self.p0

        # Apply exponential decay formula
        decay_time = t_minutes - self.t0_min
        decay_factor = math.exp(-decay_time / self.tau)
        threshold_val = self.p_floor + (self.p0 - self.p_floor) * decay_factor

        # Ensure we don't go below floor
        return max(threshold_val, self.p_floor)

    def __repr__(self) -> str:
        return (f"SellScheduleExp(t0={self.t0_min}, p0={self.p0}, "
                f"t1={self.t1_min}, p1={self.p1}, floor={self.p_floor}, tau={self.tau:.3f})")


class SellPolicy:
    """
    Complete SELL decision logic with exponential threshold, smoothing, and safety features.

    Features:
    - Exponential threshold relaxation over time
    - EWMA smoothing of SELL probabilities
    - Confirmation requirement (N of last M must exceed threshold)
    - Emergency exit at high confidence
    - Per-position state tracking
    - Debug logging capability
    """

    def __init__(self, config: Dict[str, Any]):
        """
        Initialize the SELL policy with configuration.

        Args:
            config: Configuration dictionary with sell_policy parameters
        """
        self.config = config.get('sell_policy', {})

        # Extract configuration parameters
        self.policy_type = self.config.get('type', 'exponential_v1')
        self.min_hold_hard = self.config.get('min_hold_hard', 0)
        self.emergency_cutoff = self.config.get('emergency_cutoff', 0.995)
        self.confirm_hits = self.config.get('confirm_hits', 2)
        self.ewma_alpha = self.config.get('ewma_alpha', 0.6)
        self.threshold_margin = self.config.get('threshold_margin', 0.00)
        self.log_debug = self.config.get('log_debug', True)

        # Initialize exponential schedule
        self.schedule = SellScheduleExp(
            t0_min=self.config.get('t0_min', 10.0),
            p0=self.config.get('p0', 0.90),
            t1_min=self.config.get('t1_min', 15.0),
            p1=self.config.get('p1', 0.80),
            p_floor=self.config.get('p_floor', 0.60)
        )

        # Per-position state tracking
        self.positions: Dict[str, Dict[str, Any]] = {}

        # Setup logging
        self.logger = logging.getLogger(__name__)
        if self.log_debug:
            logging.basicConfig(level=logging.DEBUG)

    def start_trade(self, position_id: str, entry_minute_index: int) -> None:
        """
        Initialize tracking for a new position.

        Args:
            position_id: Unique identifier for the position
            entry_minute_index: Minute index when position was entered
        """
        self.positions[position_id] = {
            'entry_minute': entry_minute_index,
            'sell_history': deque(maxlen=3),  # Keep last 3 SELL probabilities
            'ewma_sell': None,  # EWMA of SELL probabilities
            'last_decision': 'hold',
            'decision_count': 0
        }

        if self.log_debug:
            self.logger.debug(f"Started tracking position {position_id} at minute {entry_minute_index}")

    def _update_ewma(self, position_id: str, new_prob: float) -> float:
        """
        Update EWMA for SELL probability smoothing.

        Args:
            position_id: Position identifier
            new_prob: New SELL probability

        Returns:
            Updated EWMA value
        """
        pos_state = self.positions[position_id]

        if pos_state['ewma_sell'] is None:
            # First value, initialize EWMA
            pos_state['ewma_sell'] = new_prob
        else:
            # Update EWMA: EWMA_new = alpha * new_value + (1-alpha) * EWMA_old
            pos_state['ewma_sell'] = (self.ewma_alpha * new_prob +
                                     (1 - self.ewma_alpha) * pos_state['ewma_sell'])

        return pos_state['ewma_sell']

    def _check_confirmation(self, position_id: str, threshold: float) -> Tuple[bool, int]:
        """
        Check if confirmation requirements are met.

        Args:
            position_id: Position identifier
            threshold: Current threshold value

        Returns:
            Tuple of (confirmation_met, hits_count)
        """
        pos_state = self.positions[position_id]
        sell_history = list(pos_state['sell_history'])

        if len(sell_history) == 0:
            return False, 0

        # Count how many of the available values exceed threshold
        available_count = min(len(sell_history), self.confirm_hits)
        recent_values = sell_history[-available_count:]
        hits = sum(1 for val in recent_values if val >= threshold)

        # Need all available values (up to confirm_hits) to exceed threshold
        confirmation_met = (hits >= available_count and available_count >= self.confirm_hits)
        return confirmation_met, hits

    def decide(self, position_id: str, current_minute_index: int,
               sell_probability: float) -> Dict[str, Any]:
        """
        Make SELL decision for a position.

        Args:
            position_id: Position identifier
            current_minute_index: Current minute index
            sell_probability: Current SELL probability from model

        Returns:
            Dictionary with decision and metadata
        """
        if position_id not in self.positions:
            raise ValueError(f"Position {position_id} not found. Call start_trade() first.")

        pos_state = self.positions[position_id]
        pos_state['decision_count'] += 1

        # Calculate time since entry
        t_since_entry = current_minute_index - pos_state['entry_minute']

        # Update SELL probability tracking
        pos_state['sell_history'].append(sell_probability)
        ewma_sell = self._update_ewma(position_id, sell_probability)

        # Calculate current threshold
        base_threshold = self.schedule.threshold(t_since_entry)
        adjusted_threshold = base_threshold + self.threshold_margin

        # Decision logic
        decision = 'hold'
        reason = 'threshold_not_met'
        metadata = {
            'position_id': position_id,
            'minute_index': current_minute_index,
            't_since_entry': t_since_entry,
            'sell_probability': sell_probability,
            'ewma_sell': ewma_sell,
            'base_threshold': base_threshold,
            'adjusted_threshold': adjusted_threshold,
            'emergency_cutoff': self.emergency_cutoff,
            'decision_count': pos_state['decision_count']
        }

        # 1. Emergency exit check (highest priority)
        if sell_probability >= self.emergency_cutoff:
            decision = 'exit'
            reason = 'emergency_cutoff'
            metadata['emergency_triggered'] = True

        # 2. Minimum hold period check
        elif t_since_entry < self.min_hold_hard:
            decision = 'hold'
            reason = 'min_hold_period'

        # 3. Normal threshold + confirmation check
        else:
            confirmation_met, hits_count = self._check_confirmation(position_id, adjusted_threshold)
            metadata['confirmation_hits'] = hits_count
            metadata['confirmation_required'] = self.confirm_hits
            metadata['confirmation_met'] = confirmation_met

            if confirmation_met:
                decision = 'exit'
                reason = 'threshold_confirmed'
            else:
                decision = 'hold'
                # Determine reason based on available history and hits
                history_length = len(pos_state['sell_history'])
                if hits_count > 0 and hits_count < self.confirm_hits:
                    reason = 'confirmation_pending'
                else:
                    reason = 'threshold_not_met'

        # Update position state
        pos_state['last_decision'] = decision

        # Logging
        if self.log_debug:
            self.logger.debug(
                f"Position {position_id} | t={t_since_entry:2.0f}m | "
                f"p_sell={sell_probability:.3f} | ewma={ewma_sell:.3f} | "
                f"threshold={adjusted_threshold:.3f} | decision={decision} | reason={reason}"
            )

        return {
            'decision': decision,
            'reason': reason,
            'metadata': metadata
        }

    def close_position(self, position_id: str) -> Optional[Dict[str, Any]]:
        """
        Clean up position tracking and return final state.

        Args:
            position_id: Position identifier

        Returns:
            Final position state or None if not found
        """
        if position_id in self.positions:
            final_state = self.positions.pop(position_id).copy()

            if self.log_debug:
                self.logger.debug(f"Closed position {position_id} after {final_state['decision_count']} decisions")

            return final_state
        return None

    def get_position_state(self, position_id: str) -> Optional[Dict[str, Any]]:
        """
        Get current state of a position.

        Args:
            position_id: Position identifier

        Returns:
            Position state dictionary or None if not found
        """
        return self.positions.get(position_id, {}).copy()

    def active_positions(self) -> List[str]:
        """
        Get list of active position IDs.

        Returns:
            List of active position IDs
        """
        return list(self.positions.keys())

    def __repr__(self) -> str:
        return (f"SellPolicy(type={self.policy_type}, schedule={self.schedule}, "
                f"active_positions={len(self.positions)})")


def load_config(config_path: str) -> Dict[str, Any]:
    """
    Load configuration from YAML file.

    Args:
        config_path: Path to configuration file

    Returns:
        Configuration dictionary
    """
    with open(config_path, 'r') as f:
        return yaml.safe_load(f)


def create_sell_policy(config_path: str = 'config.yml') -> SellPolicy:
    """
    Factory function to create SellPolicy from configuration file.

    Args:
        config_path: Path to configuration file

    Returns:
        Configured SellPolicy instance
    """
    config = load_config(config_path)
    return SellPolicy(config)


# Example usage
if __name__ == "__main__":
    # Create policy from config
    policy = create_sell_policy('config.yml')

    print(f"Policy: {policy}")
    print(f"Schedule: {policy.schedule}")
    print(f"Tau calculated: {policy.schedule.tau:.3f} minutes")

    # Test threshold calculation at key points
    test_times = [10, 15, 20, 30, 60]
    print("\nThreshold timeline:")
    for t in test_times:
        threshold = policy.schedule.threshold(t)
        print(f"t={t:2d} min → threshold = {threshold:.3f}")

    # Example position tracking
    position_id = "BTC_001"
    policy.start_trade(position_id, entry_minute_index=100)

    # Simulate some decisions
    test_probs = [0.85, 0.88, 0.91, 0.89, 0.93]
    for i, prob in enumerate(test_probs):
        minute_idx = 110 + i  # 10+ minutes after entry
        result = policy.decide(position_id, minute_idx, prob)
        print(f"\nMinute {minute_idx}: p_sell={prob:.2f} → {result['decision']} ({result['reason']})")

        if result['decision'] == 'exit':
            break

    # Clean up
    final_state = policy.close_position(position_id)
    print(f"\nFinal state: {final_state}")