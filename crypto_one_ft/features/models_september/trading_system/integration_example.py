#!/usr/bin/env python3
"""
Integration Example for Exponential SELL Threshold Trading System

This module demonstrates how to integrate the exponential SELL policy
with an existing trading bot. It shows:

1. How to initialize the policy
2. How to handle BUY signals
3. How to process SELL decisions
4. How to manage position lifecycle
5. How to handle multiple positions
6. How to log and monitor performance

This example simulates a realistic trading environment with:
- Multiple assets
- Varying SELL probabilities
- Position management
- Performance tracking
"""

import time
import random
import logging
from typing import Dict, List, Any, Optional
from dataclasses import dataclass
from datetime import datetime, timedelta
import numpy as np

from sell_policy import SellPolicy, load_config


@dataclass
class Position:
    """Represents a trading position."""
    position_id: str
    symbol: str
    entry_time: datetime
    entry_minute_index: int
    entry_price: float
    quantity: float
    status: str = 'active'  # 'active', 'closed'
    exit_time: Optional[datetime] = None
    exit_price: Optional[float] = None
    exit_reason: Optional[str] = None


class TradingBot:
    """
    Example trading bot that integrates the exponential SELL policy.

    This demonstrates how to:
    - Initialize the SELL policy
    - Handle BUY and SELL signals
    - Manage multiple positions
    - Track performance
    """

    def __init__(self, config_path: str = 'config.yml'):
        """
        Initialize the trading bot.

        Args:
            config_path: Path to configuration file
        """
        # Load configuration and initialize SELL policy
        self.config = load_config(config_path)
        self.sell_policy = SellPolicy(self.config)

        # Position management
        self.positions: Dict[str, Position] = {}
        self.position_counter = 0
        self.current_minute_index = 0

        # Performance tracking
        self.trade_history: List[Dict[str, Any]] = []
        self.performance_metrics = {
            'total_trades': 0,
            'winning_trades': 0,
            'total_pnl': 0.0,
            'total_fees': 0.0
        }

        # Setup logging
        logging.basicConfig(
            level=logging.INFO,
            format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
        )
        self.logger = logging.getLogger(__name__)

    def generate_position_id(self, symbol: str) -> str:
        """Generate unique position ID."""
        self.position_counter += 1
        return f"{symbol}_{self.position_counter:04d}"

    def handle_buy_signal(self, symbol: str, price: float, quantity: float = 1.0) -> str:
        """
        Handle a BUY signal by opening a new position.

        Args:
            symbol: Trading symbol
            price: Entry price
            quantity: Position size

        Returns:
            Position ID
        """
        position_id = self.generate_position_id(symbol)

        # Create new position
        position = Position(
            position_id=position_id,
            symbol=symbol,
            entry_time=datetime.now(),
            entry_minute_index=self.current_minute_index,
            entry_price=price,
            quantity=quantity
        )

        self.positions[position_id] = position

        # Initialize SELL policy tracking for this position
        self.sell_policy.start_trade(position_id, self.current_minute_index)

        self.logger.info(f"OPENED position {position_id}: {symbol} @ {price:.4f} x {quantity}")
        return position_id

    def handle_sell_signal(self, position_id: str, price: float, reason: str) -> None:
        """
        Handle a SELL signal by closing a position.

        Args:
            position_id: Position to close
            price: Exit price
            reason: Reason for exit
        """
        if position_id not in self.positions:
            self.logger.error(f"Position {position_id} not found for SELL")
            return

        position = self.positions[position_id]

        # Update position
        position.status = 'closed'
        position.exit_time = datetime.now()
        position.exit_price = price
        position.exit_reason = reason

        # Calculate P&L
        pnl = (price - position.entry_price) * position.quantity
        pnl_pct = (price / position.entry_price - 1) * 100

        # Estimate fees (example: 0.1% per side)
        fees = (position.entry_price + price) * position.quantity * 0.001
        net_pnl = pnl - fees

        # Update performance metrics
        self.performance_metrics['total_trades'] += 1
        if net_pnl > 0:
            self.performance_metrics['winning_trades'] += 1
        self.performance_metrics['total_pnl'] += net_pnl
        self.performance_metrics['total_fees'] += fees

        # Record trade
        trade_record = {
            'position_id': position_id,
            'symbol': position.symbol,
            'entry_time': position.entry_time,
            'exit_time': position.exit_time,
            'entry_price': position.entry_price,
            'exit_price': price,
            'quantity': position.quantity,
            'hold_duration_minutes': self.current_minute_index - position.entry_minute_index,
            'pnl': pnl,
            'pnl_pct': pnl_pct,
            'fees': fees,
            'net_pnl': net_pnl,
            'exit_reason': reason
        }
        self.trade_history.append(trade_record)

        # Clean up SELL policy tracking
        final_state = self.sell_policy.close_position(position_id)

        self.logger.info(
            f"CLOSED position {position_id}: {position.symbol} @ {price:.4f} | "
            f"P&L: {net_pnl:+.2f} ({pnl_pct:+.1f}%) | Reason: {reason}"
        )

    def process_market_data(self, market_data: Dict[str, Dict[str, Any]]) -> None:
        """
        Process incoming market data and make trading decisions.

        Args:
            market_data: Dictionary with symbol -> {price, sell_probability, etc.}
        """
        self.current_minute_index += 1

        # Process SELL decisions for active positions
        active_positions = [pos for pos in self.positions.values() if pos.status == 'active']

        for position in active_positions:
            symbol = position.symbol

            if symbol not in market_data:
                continue

            data = market_data[symbol]
            current_price = data['price']
            sell_probability = data['sell_probability']

            # Get SELL decision from policy
            try:
                decision_result = self.sell_policy.decide(
                    position.position_id,
                    self.current_minute_index,
                    sell_probability
                )

                if decision_result['decision'] == 'exit':
                    self.handle_sell_signal(
                        position.position_id,
                        current_price,
                        decision_result['reason']
                    )

            except Exception as e:
                self.logger.error(f"Error processing SELL decision for {position.position_id}: {e}")

    def get_performance_summary(self) -> Dict[str, Any]:
        """
        Get current performance summary.

        Returns:
            Performance metrics dictionary
        """
        metrics = self.performance_metrics.copy()

        if metrics['total_trades'] > 0:
            metrics['win_rate'] = metrics['winning_trades'] / metrics['total_trades']
            metrics['avg_pnl_per_trade'] = metrics['total_pnl'] / metrics['total_trades']
        else:
            metrics['win_rate'] = 0.0
            metrics['avg_pnl_per_trade'] = 0.0

        metrics['active_positions'] = len([p for p in self.positions.values() if p.status == 'active'])
        metrics['total_positions'] = len(self.positions)

        return metrics

    def print_status(self) -> None:
        """Print current bot status."""
        metrics = self.get_performance_summary()
        active_pos = [p for p in self.positions.values() if p.status == 'active']

        print(f"\n=== Trading Bot Status (Minute {self.current_minute_index}) ===")
        print(f"Active Positions: {metrics['active_positions']}")
        print(f"Total Trades: {metrics['total_trades']}")
        print(f"Win Rate: {metrics['win_rate']:.1%}")
        print(f"Total P&L: ${metrics['total_pnl']:.2f}")
        print(f"Avg P&L/Trade: ${metrics['avg_pnl_per_trade']:.2f}")

        if active_pos:
            print(f"\nActive Positions:")
            for pos in active_pos:
                unrealized_pnl = 0  # Would need current prices to calculate
                print(f"  {pos.position_id}: {pos.symbol} @ {pos.entry_price:.4f}")


def simulate_market_data(symbols: List[str], minute_index: int) -> Dict[str, Dict[str, Any]]:
    """
    Simulate realistic market data for testing.

    Args:
        symbols: List of trading symbols
        minute_index: Current minute index

    Returns:
        Market data dictionary
    """
    market_data = {}

    for symbol in symbols:
        # Simulate price movement (random walk)
        base_price = 100.0 + (minute_index * 0.1) + random.normalvariate(0, 0.5)
        price = max(base_price, 50.0)  # Don't let price go too low

        # Simulate SELL probability (trending upward with noise)
        # Start low and gradually increase with some randomness
        base_prob = min(0.5 + (minute_index * 0.01), 0.95)
        sell_prob = max(0.1, min(0.99, base_prob + random.normalvariate(0, 0.1)))

        market_data[symbol] = {
            'price': price,
            'sell_probability': sell_prob,
            'volume': random.uniform(1000, 10000),
            'timestamp': datetime.now()
        }

    return market_data


def run_simulation_example():
    """
    Run a complete simulation example showing the trading bot in action.
    """
    print("Starting Trading Bot Simulation with Exponential SELL Policy")
    print("=" * 60)

    # Initialize trading bot
    bot = TradingBot('config.yml')

    # Simulation parameters
    symbols = ['BTC', 'ETH', 'SOL']
    simulation_minutes = 50
    buy_probability = 0.1  # 10% chance of buy signal per symbol per minute

    # Run simulation
    for minute in range(simulation_minutes):
        # Generate market data
        market_data = simulate_market_data(symbols, minute)

        # Generate some BUY signals randomly
        for symbol in symbols:
            if random.random() < buy_probability and len(bot.positions) < 5:  # Max 5 positions
                price = market_data[symbol]['price']
                bot.handle_buy_signal(symbol, price)

        # Process market data (handles SELL decisions)
        bot.process_market_data(market_data)

        # Print status every 10 minutes
        if (minute + 1) % 10 == 0:
            bot.print_status()

    # Final summary
    print("\n" + "=" * 60)
    print("SIMULATION COMPLETE - Final Summary")
    print("=" * 60)

    bot.print_status()

    # Show some trade details
    if bot.trade_history:
        print(f"\nLast 5 Trades:")
        for trade in bot.trade_history[-5:]:
            print(f"  {trade['symbol']}: {trade['net_pnl']:+.2f} "
                  f"({trade['pnl_pct']:+.1f}%) - {trade['exit_reason']}")

    # Show policy performance
    policy_stats = {
        'active_positions': len(bot.sell_policy.active_positions()),
        'total_decisions': sum(
            bot.sell_policy.get_position_state(pid).get('decision_count', 0)
            for pid in bot.sell_policy.active_positions()
        )
    }
    print(f"\nSELL Policy Stats:")
    print(f"  Active positions being tracked: {policy_stats['active_positions']}")


def demonstrate_policy_features():
    """
    Demonstrate specific features of the SELL policy.
    """
    print("\nDemonstrating SELL Policy Features")
    print("=" * 40)

    # Create policy with debug logging enabled
    config = {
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
            'log_debug': True
        }
    }

    policy = SellPolicy(config)

    print(f"Policy: {policy}")
    print(f"Schedule: {policy.schedule}")

    # Demonstrate threshold timeline
    print(f"\nThreshold Timeline:")
    for t in [5, 10, 15, 20, 30, 60]:
        threshold = policy.schedule.threshold(t)
        print(f"  t={t:2d} min → threshold = {threshold:.3f}")

    # Demonstrate position lifecycle
    print(f"\nPosition Lifecycle Demonstration:")
    position_id = "DEMO_001"
    entry_minute = 100

    policy.start_trade(position_id, entry_minute)
    print(f"Started position {position_id} at minute {entry_minute}")

    # Simulate decision sequence
    test_sequence = [
        (101, 0.95, "Emergency exit test"),
        (110, 0.85, "First threshold test"),
        (115, 0.82, "Second threshold test"),
        (116, 0.83, "Confirmation test"),
    ]

    for minute_idx, sell_prob, description in test_sequence:
        result = policy.decide(position_id, minute_idx, sell_prob)
        print(f"\n{description}:")
        print(f"  Minute {minute_idx}: p_sell={sell_prob:.2f} → {result['decision']} ({result['reason']})")

        if result['decision'] == 'exit':
            print(f"  Position exited!")
            break

    # Clean up
    final_state = policy.close_position(position_id)
    print(f"\nPosition closed. Final state: {final_state}")


if __name__ == "__main__":
    # Set random seed for reproducible results
    random.seed(42)
    np.random.seed(42)

    # Run demonstrations
    demonstrate_policy_features()
    print("\n" + "="*80 + "\n")
    run_simulation_example()