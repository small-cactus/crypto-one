#!/usr/bin/env python3
"""
Main Trading System - Live Trading Orchestrator

Combines all components for real-time cryptocurrency trading with ML models
and exponential SELL threshold policy.
"""

import asyncio
import logging
import signal
import sys
import time
import yaml
import json
from pathlib import Path
from datetime import datetime, timedelta
from typing import Dict, List, Optional, Any, Tuple
import numpy as np

# Add parent directory to path
sys.path.append(str(Path(__file__).parent.parent))

# Import all components
from src.data.candle_builder import AsyncCandleBuilder, TickData
from src.data.feature_extractor import FeatureExtractor
from src.data.token_validator import TokenValidator
from src.models.model_loader import ModelLoader
from src.models.inference import InferencePipeline
from src.trading.position_manager import PositionManager
from sell_policy import SellPolicy


class TradingSystem:
    """
    Main trading system orchestrator.

    Coordinates:
    - Real-time data collection and candle building
    - Feature extraction and model inference
    - BUY decisions with fixed threshold
    - SELL decisions with exponential threshold policy
    - Position management and risk control
    """

    def __init__(self, config_path: str = 'config/trading_config.yml'):
        """
        Initialize trading system.

        Args:
            config_path: Path to configuration file
        """
        # Load configuration
        self.config = self._load_config(config_path)

        # Setup logging
        self._setup_logging()
        self.logger = logging.getLogger(__name__)
        self.logger.info("Initializing Trading System...")

        # Initialize components
        self._initialize_components()

        # System state
        self.running = False
        self.current_minute_index = 0
        self.total_ticks_processed = 0
        self.last_update_time = time.time()

        # Performance tracking
        self.system_start_time = None
        self.trades_executed = 0
        self.signals_generated = 0

        # Setup signal handlers
        self._setup_signal_handlers()

    def _load_config(self, config_path: str) -> Dict[str, Any]:
        """Load configuration from YAML file"""
        path = Path(config_path)
        if not path.exists():
            # Try relative to script location
            path = Path(__file__).parent.parent / config_path

        with open(path, 'r') as f:
            return yaml.safe_load(f)

    def _setup_logging(self):
        """Setup logging configuration"""
        log_config = self.config.get('monitoring', {})
        log_level = getattr(logging, log_config.get('log_level', 'INFO'))
        log_file = log_config.get('log_file', 'logs/trading.log')

        # Create logs directory
        Path(log_file).parent.mkdir(parents=True, exist_ok=True)

        # Configure logging
        logging.basicConfig(
            level=log_level,
            format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
            handlers=[
                logging.FileHandler(log_file),
                logging.StreamHandler()
            ]
        )

    def _initialize_components(self):
        """Initialize all trading components"""
        self.logger.info("Initializing components...")

        # Data components
        self.candle_builders: Dict[str, AsyncCandleBuilder] = {}
        self.feature_extractor = FeatureExtractor()
        self.token_validator = TokenValidator(self.config)

        # Model components
        self.model_loader = ModelLoader(self.config)
        self.inference_pipeline = InferencePipeline(
            self.model_loader,
            self.feature_extractor,
            self.config
        )

        # Trading components
        self.position_manager = PositionManager(self.config)
        self.sell_policy = SellPolicy(self.config)

        # Token tracking
        self.active_tokens: Dict[str, Dict[str, Any]] = {}

        self.logger.info("All components initialized successfully")

    def _setup_signal_handlers(self):
        """Setup graceful shutdown handlers"""
        def signal_handler(signum, frame):
            self.logger.info(f"Received signal {signum}, shutting down...")
            self.stop()

        signal.signal(signal.SIGINT, signal_handler)
        signal.signal(signal.SIGTERM, signal_handler)

    async def start(self):
        """Start the trading system"""
        self.logger.info("Starting Trading System...")
        self.running = True
        self.system_start_time = datetime.now()

        # Start token validator
        await self.token_validator.start()

        # Start main trading loop
        try:
            await self._main_loop()
        except Exception as e:
            self.logger.error(f"Error in main loop: {e}", exc_info=True)
        finally:
            await self.stop()

    async def stop(self):
        """Stop the trading system"""
        if not self.running:
            return

        self.logger.info("Stopping Trading System...")
        self.running = False

        # Close all positions
        self._close_all_positions("system_shutdown")

        # Close components
        await self.token_validator.close()

        # Save final statistics
        self._save_statistics()

        self.logger.info("Trading System stopped")

    async def _main_loop(self):
        """Main trading loop"""
        self.logger.info("Entering main trading loop...")

        while self.running:
            try:
                # Update minute index
                self.current_minute_index = int(time.time() / 60)
                self.position_manager.set_minute_index(self.current_minute_index)

                # Process tick data for all active tokens
                await self._process_ticks()

                # Run inference and trading logic every second
                if time.time() - self.last_update_time >= 1.0:
                    await self._run_trading_cycle()
                    self.last_update_time = time.time()

                # Small delay to prevent CPU spinning
                await asyncio.sleep(0.1)

            except asyncio.CancelledError:
                break
            except Exception as e:
                self.logger.error(f"Error in main loop iteration: {e}")
                await asyncio.sleep(1)

    async def _process_ticks(self):
        """Process incoming tick data"""
        # This would connect to real data feed
        # For now, simulate with dummy data

        # Get valid tokens
        valid_tokens = self.token_validator.get_valid_tokens()

        for token_info in valid_tokens[:5]:  # Limit to 5 tokens for demo
            token_address = token_info.address

            # Create candle builder if needed
            if token_address not in self.candle_builders:
                self.candle_builders[token_address] = AsyncCandleBuilder()
                self.active_tokens[token_address] = {
                    'symbol': token_info.symbol,
                    'last_price': token_info.price_usd
                }

            # Simulate tick data
            tick = self._generate_simulated_tick(token_address)

            # Add tick to candle builder
            features = await self.candle_builders[token_address].add_tick_async(tick)

            if features is not None:
                # New second completed, store features
                self.active_tokens[token_address]['latest_features'] = features
                self.active_tokens[token_address]['last_price'] = tick.price

            self.total_ticks_processed += 1

    def _generate_simulated_tick(self, token_address: str) -> TickData:
        """Generate simulated tick data for testing"""
        token_data = self.active_tokens.get(token_address, {})
        last_price = token_data.get('last_price', 1.0)

        # Random walk
        price_change = np.random.randn() * 0.001
        new_price = last_price * (1 + price_change)

        return TickData(
            timestamp=time.time(),
            price=new_price,
            volume=np.random.exponential(100),
            side='buy' if np.random.random() > 0.5 else 'sell',
            liquidity=10000 + np.random.randn() * 1000,
            slippage=np.random.exponential(0.01)
        )

    async def _run_trading_cycle(self):
        """Run one trading cycle - check all tokens for signals"""
        for token_address, token_data in self.active_tokens.items():
            if 'latest_features' not in token_data:
                continue

            features = token_data['latest_features']
            current_price = token_data['last_price']

            # Check for existing position
            position = self.position_manager.get_position_by_token(token_address)

            if position is None:
                # No position - check for BUY signal
                await self._check_buy_signal(token_address, features, current_price)
            else:
                # Have position - check for SELL signal
                await self._check_sell_signal(position, features, current_price)

    async def _check_buy_signal(self, token_address: str,
                               features: np.ndarray, current_price: float):
        """Check if we should buy this token"""
        # Run BUY model inference
        buy_result = self.inference_pipeline.predict_buy(
            features,
            {'token': token_address, 'price': current_price}
        )

        self.signals_generated += 1

        # Check if confidence exceeds threshold
        buy_threshold = self.config['models']['buy_model']['confidence_threshold']

        if buy_result.confidence >= buy_threshold:
            self.logger.info(
                f"BUY signal for {token_address}: "
                f"confidence={buy_result.confidence:.3f} >= {buy_threshold}"
            )

            # Open position
            position = self.position_manager.open_position(
                token_address=token_address,
                entry_price=current_price,
                entry_confidence=buy_result.confidence
            )

            if position:
                # Start tracking for SELL policy
                self.sell_policy.start_trade(
                    position.position_id,
                    self.current_minute_index
                )
                self.trades_executed += 1

                self.logger.info(
                    f"Opened position {position.position_id} for {token_address} "
                    f"@ ${current_price:.6f}"
                )

    async def _check_sell_signal(self, position, features: np.ndarray,
                                current_price: float):
        """Check if we should sell this position"""
        # Update position P&L
        self.position_manager.update_positions({position.token_address: current_price})

        # Run SELL model inference
        sell_result = self.inference_pipeline.predict_sell(
            features,
            {'position_id': position.position_id, 'entry_price': position.entry_price}
        )

        # Update position's sell confidence
        position.current_sell_confidence = sell_result.confidence

        # Check if confidence exceeds threshold
        sell_threshold = self.config['models']['sell_model']['confidence_threshold']

        if sell_result.confidence >= sell_threshold:
            self.logger.info(
                f"SELL signal for position {position.position_id}: "
                f"confidence={sell_result.confidence:.3f}, "
                f"reason={decision['reason']}"
            )

            # Close position
            closed = self.position_manager.close_position(
                position.position_id,
                current_price,
                decision['reason']
            )

            if closed:
                # Clean up SELL policy tracking
                self.sell_policy.close_position(position.position_id)

                self.logger.info(
                    f"Closed position {position.position_id} with "
                    f"P&L=${closed.realized_pnl:.2f} ({closed.get_return_pct():.1f}%)"
                )

    def _close_all_positions(self, reason: str):
        """Close all open positions"""
        open_positions = self.position_manager.get_open_positions()

        for position in open_positions:
            current_price = self.active_tokens.get(
                position.token_address, {}
            ).get('last_price', position.entry_price)

            self.position_manager.close_position(
                position.position_id,
                current_price,
                reason
            )
            self.sell_policy.close_position(position.position_id)

        if open_positions:
            self.logger.info(f"Closed {len(open_positions)} positions: {reason}")

    def _save_statistics(self):
        """Save trading statistics to file"""
        stats = self.get_statistics()

        # Save to JSON file
        stats_file = Path('logs') / f"trading_stats_{datetime.now().strftime('%Y%m%d_%H%M%S')}.json"
        stats_file.parent.mkdir(parents=True, exist_ok=True)

        with open(stats_file, 'w') as f:
            json.dump(stats, f, indent=2, default=str)

        self.logger.info(f"Statistics saved to {stats_file}")

    def get_statistics(self) -> Dict[str, Any]:
        """Get comprehensive system statistics"""
        runtime = (datetime.now() - self.system_start_time).total_seconds() if self.system_start_time else 0

        return {
            'system': {
                'start_time': self.system_start_time.isoformat() if self.system_start_time else None,
                'runtime_seconds': runtime,
                'total_ticks_processed': self.total_ticks_processed,
                'signals_generated': self.signals_generated,
                'trades_executed': self.trades_executed,
                'active_tokens': len(self.active_tokens)
            },
            'positions': self.position_manager.get_statistics(),
            'models': self.model_loader.get_all_models_info(),
            'inference': self.inference_pipeline.get_statistics(),
            'validator': self.token_validator.get_statistics(),
            'position_history': self.position_manager.export_history()
        }


async def main():
    """Main entry point"""
    # Check for config file argument
    config_path = sys.argv[1] if len(sys.argv) > 1 else 'config/trading_config.yml'

    # Create and start trading system
    system = TradingSystem(config_path)

    try:
        await system.start()
    except KeyboardInterrupt:
        print("\nShutdown requested...")
    finally:
        await system.stop()

        # Print final statistics
        stats = system.get_statistics()
        print("\n" + "=" * 50)
        print("FINAL TRADING STATISTICS")
        print("=" * 50)

        positions = stats['positions']
        print(f"\nPositions:")
        print(f"  Total P&L: ${positions['total_pnl']:.2f}")
        print(f"  Win Rate: {positions['win_rate']:.1f}%")
        print(f"  Total Trades: {positions['total_trades']}")

        system_stats = stats['system']
        print(f"\nSystem:")
        print(f"  Runtime: {system_stats['runtime_seconds']:.1f} seconds")
        print(f"  Ticks Processed: {system_stats['total_ticks_processed']}")
        print(f"  Signals Generated: {system_stats['signals_generated']}")
        print(f"  Trades Executed: {system_stats['trades_executed']}")


if __name__ == "__main__":
    # Run the trading system
    asyncio.run(main())