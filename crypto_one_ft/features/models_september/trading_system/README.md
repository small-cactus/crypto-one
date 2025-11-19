# Live Trading System with Exponential SELL Threshold

A complete real-time cryptocurrency trading system that combines machine learning models with an innovative exponential SELL threshold policy.

## 🚀 System Overview

This trading system implements a sophisticated approach where:
- **BUY decisions** use a fixed confidence threshold (75%)
- **SELL decisions** use an exponential threshold that relaxes over time
- **Emergency exits** trigger at 99.5% confidence regardless of time

### Key Innovation: Exponential SELL Policy

The system prevents premature exits by starting with a strict SELL threshold (90% confidence) that exponentially decays to a floor (60% confidence) over time:

```
threshold(t) = p_floor + (p0 - p_floor) * exp(-max(0, t-t0) / tau)
```

**Parameters:**
- t0 = 10 minutes (90% confidence required)
- t1 = 15 minutes (80% confidence required)
- p_floor = 60% (asymptotic floor)
- Emergency cutoff = 99.5% (immediate exit)

## 📁 Project Structure

```
trading_system/
├── config/
│   └── trading_config.yml         # Complete system configuration
├── src/
│   ├── data/
│   │   ├── candle_builder.py       # Real-time 1-minute candle construction
│   │   ├── feature_extractor.py    # 32-feature extraction and normalization
│   │   └── token_validator.py      # API token management with retry logic
│   ├── models/
│   │   ├── model_loader.py         # BUY/SELL model loading and management
│   │   └── inference.py            # Model inference pipeline
│   ├── trading/
│   │   └── position_manager.py     # Position tracking and risk management
│   └── main_trading_system.py      # Main orchestrator
├── tests/
│   └── test_exponential_sell_policy.py  # Comprehensive test suite
├── sell_policy.py                  # Exponential SELL threshold implementation
├── demo_system.py                  # Interactive demonstration
└── README.md                       # This file
```

## 🎯 Core Components

### 1. Real-Time Data Pipeline

**Candle Builder** (`src/data/candle_builder.py`)
- Maintains sliding window of 30 1-minute candles
- Each candle contains 60 seconds of tick data
- Updates every second with new price data
- Hierarchical structure: [30 minutes, 60 seconds, features]

**Feature Extractor** (`src/data/feature_extractor.py`)
- Calculates all 32 normalized features for model input
- Price, volume, liquidity, technical indicators
- Matches exact training data preprocessing

**Token Validator** (`src/data/token_validator.py`)
- API token validation with circuit breaker
- Automatic retry logic and rate limiting
- LRU cache with TTL for performance

### 2. Model Integration

**Model Loader** (`src/models/model_loader.py`)
- Loads BUY and SELL models from checkpoints
- Automatic device selection (CUDA/CPU)
- Model warming and caching

**Inference Pipeline** (`src/models/inference.py`)
- Feature validation and preprocessing
- Batch inference with configurable batch sizes
- Output postprocessing and confidence extraction

### 3. Trading Logic

**Exponential SELL Policy** (`sell_policy.py`)
- Mathematical exponential threshold decay
- EWMA smoothing of SELL probabilities
- Confirmation requirements (N of last M signals)
- Emergency exit capability
- Per-position state tracking

**Position Manager** (`src/trading/position_manager.py`)
- Position lifecycle management
- Risk limits and exposure control
- P&L calculation and performance metrics
- Stop loss and take profit management

## 🔧 Configuration

Main configuration in `config/trading_config.yml`:

```yaml
# Model thresholds
models:
  buy_model:
    confidence_threshold: 0.75    # Fixed BUY threshold

# Exponential SELL Policy
sell_policy:
  type: "exponential_v1"
  t0_min: 10        # 90% confidence at 10 minutes
  p0: 0.90
  t1_min: 15        # 80% confidence at 15 minutes
  p1: 0.80
  p_floor: 0.60     # 60% asymptotic floor
  emergency_cutoff: 0.995  # 99.5% emergency exit
  confirm_hits: 2   # Confirmations required
  ewma_alpha: 0.6   # EWMA smoothing

# Risk management
trading:
  max_positions: 5
  position_size_usd: 1000
  max_exposure_usd: 5000
  stop_loss_pct: 10.0
  take_profit_pct: 50.0
```

## 🚀 Quick Start

### 1. Installation

```bash
# Ensure you have the required dependencies
pip install torch numpy pandas pyyaml asyncio aiohttp

# Navigate to the trading system directory
cd trading_system/
```

### 2. Run the Demo

```bash
# See the exponential policy in action
python demo_system.py
```

### 3. Run Tests

```bash
# Validate the exponential threshold implementation
python -m pytest tests/test_exponential_sell_policy.py -v
```

### 4. Start Live Trading

```bash
# Start the main trading system
python src/main_trading_system.py config/trading_config.yml
```

## 📊 How It Works

### BUY Process
1. **Data Collection**: Candle builder accumulates 1-second tick data
2. **Feature Extraction**: Calculate 32 normalized features every second
3. **Model Inference**: Run BUY model when new minute completes
4. **Decision**: If confidence ≥ 75%, open position

### SELL Process
1. **Continuous Monitoring**: Update existing positions every second
2. **Model Inference**: Run SELL model on current features
3. **Exponential Threshold**: Calculate time-dependent threshold
4. **Confirmation**: Require N consecutive signals above threshold
5. **Decision**: Exit position when confirmed or emergency triggered

### Mathematical Foundation

The exponential threshold ensures:
- **Early protection**: 90% confidence required at 10 minutes
- **Gradual relaxation**: 80% confidence required at 15 minutes
- **Long-term floor**: 60% confidence eventually sufficient
- **Emergency override**: 99.5% triggers immediate exit

## 📈 Performance Features

### Risk Management
- Maximum position limits
- Exposure control
- Portfolio drawdown limits
- Automatic stop loss/take profit

### Performance Monitoring
- Real-time P&L tracking
- Win rate and trade statistics
- Position holding time analysis
- System performance metrics

### Safety Features
- Circuit breaker for API failures
- Graceful shutdown handling
- Comprehensive logging
- Error recovery mechanisms

## 🧪 Testing

The system includes comprehensive tests:

```bash
# Run all tests
python -m pytest tests/ -v

# Test specific components
python tests/test_exponential_sell_policy.py
```

### Test Coverage
- Exponential threshold mathematical accuracy
- Anchor point validation (10min=90%, 15min=80%)
- Emergency cutoff functionality
- Confirmation logic
- EWMA smoothing
- Multiple position tracking
- Performance benchmarks

## 📊 Example Scenarios

### Scenario 1: Quick Profitable Exit
```
Entry: confidence=85%, threshold=75% → BUY
t=12min: SELL confidence=85%, threshold=89% → HOLD
t=16min: SELL confidence=92%, threshold=83% → EXIT (confirmed)
```

### Scenario 2: Emergency Exit
```
Entry: confidence=85% → BUY
t=8min: SELL confidence=99.6% → EMERGENCY EXIT (immediate)
```

### Scenario 3: Long Hold
```
Entry: confidence=85% → BUY
t=10min: SELL confidence=85%, threshold=90% → HOLD
t=15min: SELL confidence=75%, threshold=80% → HOLD
t=40min: SELL confidence=65%, threshold=62% → EXIT (confirmed)
```

## 📋 System Requirements

- Python 3.8+
- PyTorch (for model inference)
- NumPy, Pandas (data processing)
- AsyncIO (async operations)
- YAML (configuration)

## 🔒 Safety Considerations

### Risk Controls
- Position size limits
- Maximum exposure caps
- Drawdown protection
- Emergency stop mechanisms

### Testing Recommendations
1. **Backtest thoroughly** before live deployment
2. **Start with paper trading** to validate behavior
3. **Monitor closely** during initial operation
4. **Adjust parameters** based on market conditions

## 🎯 Key Advantages

### vs Fixed Threshold
- **Prevents premature exits** during normal volatility
- **Allows quick exits** when truly needed
- **Adapts to holding time** automatically

### vs Manual Trading
- **Consistent execution** of complex logic
- **24/7 monitoring** capability
- **Objective decision making**
- **Backtestable strategies**

## 📚 Advanced Usage

### Custom Configurations
Modify `config/trading_config.yml` to adjust:
- Threshold parameters (t0, p0, t1, p1, floor)
- Confirmation requirements
- Risk limits
- Model paths

### Integration
The system is designed for easy integration with:
- Real-time data feeds
- Exchange APIs
- Monitoring systems
- Alerting mechanisms

### Scaling
- Multiple token support
- Parallel processing
- Database logging
- Distributed deployment

## 🔍 Monitoring and Debugging

### Logs
- Real-time decision logging
- Performance metrics
- Error tracking
- Trade execution records

### Statistics
- Win/loss rates
- Average holding times
- P&L distribution
- System performance

### Debugging
- Component-level testing
- Feature validation
- Model output inspection
- Policy decision tracing

---

## 🎉 Success Criteria

The system is working correctly when:
- ✅ BUY triggers at 75% confidence
- ✅ SELL uses exponential threshold (90%→80%→60%)
- ✅ Emergency exits at 99.5% confidence
- ✅ Positions are tracked accurately
- ✅ Risk limits are enforced
- ✅ All tests pass

**Ready to revolutionize your crypto trading with intelligent threshold management!** 🚀