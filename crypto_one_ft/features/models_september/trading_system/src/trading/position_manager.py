#!/usr/bin/env python3
"""
Position Manager for Live Trading System

Tracks and manages open positions with risk management and P&L calculation.
"""

import uuid
from datetime import datetime, timedelta
from typing import Dict, List, Optional, Any, Tuple
from dataclasses import dataclass, field
from enum import Enum
import logging
import numpy as np


class PositionStatus(Enum):
    """Position status enum"""
    PENDING = "pending"
    OPEN = "open"
    CLOSED = "closed"
    CANCELLED = "cancelled"


class OrderType(Enum):
    """Order type enum"""
    MARKET = "market"
    LIMIT = "limit"


@dataclass
class Position:
    """Trading position data structure"""
    position_id: str
    token_address: str
    side: str  # 'long' or 'short' (currently only 'long' supported)
    entry_price: float
    entry_time: datetime
    entry_minute_index: int
    size_usd: float
    size_tokens: float
    status: PositionStatus

    # Exit information
    exit_price: Optional[float] = None
    exit_time: Optional[datetime] = None
    exit_reason: Optional[str] = None

    # Risk management
    stop_loss_price: Optional[float] = None
    take_profit_price: Optional[float] = None

    # Performance metrics
    unrealized_pnl: float = 0.0
    realized_pnl: float = 0.0
    max_profit: float = 0.0
    max_drawdown: float = 0.0
    holding_time_minutes: float = 0.0

    # Model predictions
    entry_confidence: float = 0.0
    current_sell_confidence: float = 0.0

    # Metadata
    metadata: Dict[str, Any] = field(default_factory=dict)

    def update_pnl(self, current_price: float):
        """Update P&L based on current price"""
        if self.status != PositionStatus.OPEN:
            return

        # Calculate unrealized P&L
        price_change = (current_price - self.entry_price) / self.entry_price
        self.unrealized_pnl = self.size_usd * price_change

        # Track max profit and drawdown
        self.max_profit = max(self.max_profit, self.unrealized_pnl)
        self.max_drawdown = min(self.max_drawdown, self.unrealized_pnl)

        # Update holding time
        self.holding_time_minutes = (datetime.now() - self.entry_time).total_seconds() / 60

    def close(self, exit_price: float, exit_reason: str):
        """Close the position"""
        if self.status != PositionStatus.OPEN:
            return

        self.exit_price = exit_price
        self.exit_time = datetime.now()
        self.exit_reason = exit_reason
        self.status = PositionStatus.CLOSED

        # Calculate realized P&L
        price_change = (exit_price - self.entry_price) / self.entry_price
        self.realized_pnl = self.size_usd * price_change
        self.unrealized_pnl = 0.0

        # Final holding time
        self.holding_time_minutes = (self.exit_time - self.entry_time).total_seconds() / 60

    def get_return_pct(self) -> float:
        """Get return percentage"""
        if self.status == PositionStatus.CLOSED and self.exit_price:
            return ((self.exit_price - self.entry_price) / self.entry_price) * 100
        elif self.status == PositionStatus.OPEN:
            return (self.unrealized_pnl / self.size_usd) * 100
        return 0.0

    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary for serialization"""
        return {
            'position_id': self.position_id,
            'token_address': self.token_address,
            'side': self.side,
            'entry_price': self.entry_price,
            'entry_time': self.entry_time.isoformat(),
            'entry_minute_index': self.entry_minute_index,
            'size_usd': self.size_usd,
            'size_tokens': self.size_tokens,
            'status': self.status.value,
            'exit_price': self.exit_price,
            'exit_time': self.exit_time.isoformat() if self.exit_time else None,
            'exit_reason': self.exit_reason,
            'stop_loss_price': self.stop_loss_price,
            'take_profit_price': self.take_profit_price,
            'unrealized_pnl': self.unrealized_pnl,
            'realized_pnl': self.realized_pnl,
            'max_profit': self.max_profit,
            'max_drawdown': self.max_drawdown,
            'holding_time_minutes': self.holding_time_minutes,
            'entry_confidence': self.entry_confidence,
            'current_sell_confidence': self.current_sell_confidence,
            'return_pct': self.get_return_pct(),
            'metadata': self.metadata
        }


class PositionManager:
    """
    Manages trading positions with risk management.

    Features:
    - Position tracking and lifecycle management
    - Risk limits and exposure control
    - P&L calculation and performance metrics
    - Stop loss and take profit management
    """

    def __init__(self, config: Dict[str, Any]):
        """
        Initialize position manager.

        Args:
            config: Configuration dictionary
        """
        self.config = config.get('trading', {})
        self.logger = logging.getLogger(__name__)

        # Position limits
        self.max_positions = self.config.get('max_positions', 5)
        self.position_size_usd = self.config.get('position_size_usd', 1000)
        self.max_exposure_usd = self.config.get('max_exposure_usd', 5000)

        # Risk parameters
        self.stop_loss_pct = self.config.get('stop_loss_pct', 10.0)
        self.take_profit_pct = self.config.get('take_profit_pct', 50.0)
        self.max_drawdown_pct = self.config.get('max_drawdown_pct', 20.0)

        # Position storage
        self.positions: Dict[str, Position] = {}
        self.position_history: List[Position] = []

        # Performance tracking
        self.total_pnl = 0.0
        self.win_count = 0
        self.loss_count = 0
        self.current_minute_index = 0

        # Risk tracking
        self.peak_portfolio_value = 0.0
        self.current_portfolio_value = 0.0

    def open_position(self, token_address: str, entry_price: float,
                     entry_confidence: float, size_usd: Optional[float] = None) -> Optional[Position]:
        """
        Open a new position.

        Args:
            token_address: Token to trade
            entry_price: Entry price
            entry_confidence: Model confidence for entry
            size_usd: Position size in USD (uses default if None)

        Returns:
            Position object if opened, None if rejected
        """
        # Check if we can open new position
        if not self._can_open_position(token_address):
            return None

        # Calculate position size
        if size_usd is None:
            size_usd = self.position_size_usd

        # Check exposure limits
        current_exposure = self.get_total_exposure()
        if current_exposure + size_usd > self.max_exposure_usd:
            self.logger.warning(f"Exposure limit reached: {current_exposure + size_usd} > {self.max_exposure_usd}")
            return None

        # Create position
        position = Position(
            position_id=str(uuid.uuid4()),
            token_address=token_address,
            side='long',
            entry_price=entry_price,
            entry_time=datetime.now(),
            entry_minute_index=self.current_minute_index,
            size_usd=size_usd,
            size_tokens=size_usd / entry_price,
            status=PositionStatus.OPEN,
            entry_confidence=entry_confidence
        )

        # Set stop loss and take profit
        position.stop_loss_price = entry_price * (1 - self.stop_loss_pct / 100)
        position.take_profit_price = entry_price * (1 + self.take_profit_pct / 100)

        # Store position
        self.positions[position.position_id] = position

        self.logger.info(
            f"Opened position {position.position_id}: "
            f"{token_address} @ ${entry_price:.6f}, "
            f"size=${size_usd:.2f}, confidence={entry_confidence:.3f}"
        )

        return position

    def close_position(self, position_id: str, exit_price: float,
                      exit_reason: str) -> Optional[Position]:
        """
        Close an open position.

        Args:
            position_id: Position ID to close
            exit_price: Exit price
            exit_reason: Reason for closing

        Returns:
            Closed position or None if not found
        """
        position = self.positions.get(position_id)
        if not position or position.status != PositionStatus.OPEN:
            return None

        # Close the position
        position.close(exit_price, exit_reason)

        # Update statistics
        if position.realized_pnl > 0:
            self.win_count += 1
        else:
            self.loss_count += 1

        self.total_pnl += position.realized_pnl

        # Move to history
        self.position_history.append(position)
        del self.positions[position_id]

        self.logger.info(
            f"Closed position {position_id}: "
            f"P&L=${position.realized_pnl:.2f} ({position.get_return_pct():.1f}%), "
            f"held for {position.holding_time_minutes:.1f} minutes, "
            f"reason: {exit_reason}"
        )

        return position

    def update_positions(self, price_updates: Dict[str, float]):
        """
        Update all positions with current prices.

        Args:
            price_updates: Dictionary of token_address -> current_price
        """
        positions_to_close = []

        for position_id, position in self.positions.items():
            if position.token_address in price_updates:
                current_price = price_updates[position.token_address]

                # Update P&L
                position.update_pnl(current_price)

                # Check stop loss
                if position.stop_loss_price and current_price <= position.stop_loss_price:
                    positions_to_close.append((position_id, current_price, 'stop_loss'))

                # Check take profit
                elif position.take_profit_price and current_price >= position.take_profit_price:
                    positions_to_close.append((position_id, current_price, 'take_profit'))

        # Close positions that hit limits
        for position_id, exit_price, reason in positions_to_close:
            self.close_position(position_id, exit_price, reason)

        # Update portfolio value
        self._update_portfolio_value()

    def _can_open_position(self, token_address: str) -> bool:
        """Check if we can open a new position"""
        # Check position count limit
        open_positions = self.get_open_positions()
        if len(open_positions) >= self.max_positions:
            self.logger.warning(f"Max positions reached: {len(open_positions)} >= {self.max_positions}")
            return False

        # Check if already have position in this token
        for position in open_positions:
            if position.token_address == token_address:
                self.logger.warning(f"Already have position in {token_address}")
                return False

        # Check drawdown limit
        if self._is_max_drawdown_exceeded():
            self.logger.warning("Max drawdown exceeded, cannot open new positions")
            return False

        return True

    def _update_portfolio_value(self):
        """Update portfolio value and check drawdown"""
        total_value = sum(p.size_usd + p.unrealized_pnl for p in self.positions.values())
        self.current_portfolio_value = total_value

        # Track peak value
        if total_value > self.peak_portfolio_value:
            self.peak_portfolio_value = total_value

    def _is_max_drawdown_exceeded(self) -> bool:
        """Check if maximum drawdown is exceeded"""
        if self.peak_portfolio_value == 0:
            return False

        current_drawdown = (self.peak_portfolio_value - self.current_portfolio_value) / self.peak_portfolio_value * 100
        return current_drawdown > self.max_drawdown_pct

    def get_position(self, position_id: str) -> Optional[Position]:
        """Get position by ID"""
        return self.positions.get(position_id)

    def get_position_by_token(self, token_address: str) -> Optional[Position]:
        """Get position by token address"""
        for position in self.positions.values():
            if position.token_address == token_address and position.status == PositionStatus.OPEN:
                return position
        return None

    def get_open_positions(self) -> List[Position]:
        """Get all open positions"""
        return [p for p in self.positions.values() if p.status == PositionStatus.OPEN]

    def get_total_exposure(self) -> float:
        """Get total USD exposure"""
        return sum(p.size_usd for p in self.get_open_positions())

    def get_total_pnl(self) -> float:
        """Get total P&L (realized + unrealized)"""
        unrealized = sum(p.unrealized_pnl for p in self.positions.values())
        return self.total_pnl + unrealized

    def get_statistics(self) -> Dict[str, Any]:
        """Get position manager statistics"""
        open_positions = self.get_open_positions()
        total_trades = self.win_count + self.loss_count

        win_rate = (self.win_count / total_trades * 100) if total_trades > 0 else 0

        # Calculate average metrics from history
        if self.position_history:
            avg_win = np.mean([p.realized_pnl for p in self.position_history if p.realized_pnl > 0] or [0])
            avg_loss = np.mean([p.realized_pnl for p in self.position_history if p.realized_pnl < 0] or [0])
            avg_hold_time = np.mean([p.holding_time_minutes for p in self.position_history])
        else:
            avg_win = avg_loss = avg_hold_time = 0

        return {
            'open_positions': len(open_positions),
            'total_exposure': self.get_total_exposure(),
            'total_pnl': self.get_total_pnl(),
            'realized_pnl': self.total_pnl,
            'unrealized_pnl': sum(p.unrealized_pnl for p in open_positions),
            'total_trades': total_trades,
            'win_count': self.win_count,
            'loss_count': self.loss_count,
            'win_rate': win_rate,
            'average_win': avg_win,
            'average_loss': avg_loss,
            'average_hold_time_minutes': avg_hold_time,
            'current_drawdown_pct': self._calculate_current_drawdown()
        }

    def _calculate_current_drawdown(self) -> float:
        """Calculate current drawdown percentage"""
        if self.peak_portfolio_value == 0:
            return 0
        return ((self.peak_portfolio_value - self.current_portfolio_value) /
                self.peak_portfolio_value * 100)

    def set_minute_index(self, minute_index: int):
        """Update current minute index for position tracking"""
        self.current_minute_index = minute_index

    def export_history(self) -> List[Dict[str, Any]]:
        """Export position history as list of dictionaries"""
        return [p.to_dict() for p in self.position_history]


# Example usage
if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)

    config = {
        'trading': {
            'max_positions': 5,
            'position_size_usd': 1000,
            'max_exposure_usd': 5000,
            'stop_loss_pct': 10.0,
            'take_profit_pct': 50.0,
            'max_drawdown_pct': 20.0
        }
    }

    # Create position manager
    manager = PositionManager(config)

    # Open a position
    position = manager.open_position(
        token_address='Token123',
        entry_price=1.0,
        entry_confidence=0.85
    )

    if position:
        print(f"Opened position: {position.position_id}")

        # Update with new price
        manager.update_positions({'Token123': 1.1})

        # Check statistics
        stats = manager.get_statistics()
        print("\nStatistics:")
        for key, value in stats.items():
            print(f"  {key}: {value}")

        # Close position
        closed = manager.close_position(position.position_id, 1.1, 'manual')
        if closed:
            print(f"\nClosed position with P&L: ${closed.realized_pnl:.2f}")