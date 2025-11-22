# Sell Model Integration Guide

## Overview

The sell model has been fully integrated into the inference server and token analyzer. This advanced ML model predicts optimal exit points based on snapshot-level features and time-based thresholds.

## Key Features

### 1. **Dual Model Architecture**
- **Buy Model**: Predicts whether a token will be profitable (3-class: loss/neutral/profit)
- **Sell Model**: Predicts optimal exit timing with binary classification (sell_now: yes/no)

### 2. **Time-Based Thresholds**
The sell model uses different probability thresholds based on hold duration:
- **Short** (0-120s): Conservative threshold for quick exits
- **Medium** (120-600s): Balanced threshold for moderate holds
- **Long** (600s+): More lenient threshold for extended positions

### 3. **Advanced Features**
The sell model uses all standard features plus:
- `seconds_elapsed`: Time since buy
- `price_delta_pct`: Percentage change from buy price
- `price_velocity_3s`: Price momentum over last 3 intervals
- `price_accel`: Price acceleration (change in velocity)
- `rsi14_delta`: Change in RSI from buy time
- `macd_hist_delta`: Change in MACD histogram
- Buy-time features: Original values at purchase time

### 4. **Temperature Scaling**
The model includes temperature calibration for better probability estimates.

## Usage

### Starting the Server

The inference server automatically loads both models on startup:

```bash
python inference_server.py --model ft_balanced.pt
```

### Token Analyzer Integration

When running the token analyzer in watch mode, you'll be prompted:

```
Use AI sell model for exit timing? (Y/n)
```

- **Yes**: Uses the ML sell model for exit decisions
- **No**: Falls back to rule-based selling (confidence thresholds)

### API Endpoints

#### Health Check
```bash
GET /health
```
Returns model status including sell model availability.

#### Buy Prediction
```bash
POST /predict
```
Standard prediction for entry decisions.

#### Sell Prediction
```bash
POST /predict_sell
```
Specialized endpoint for exit timing with additional features.

## How It Works

### 1. **Position Entry**
- Buy model predicts PROFIT with >80% confidence
- System records buy price and features
- Starts tracking price/indicator history

### 2. **Position Monitoring**
- Every second, calculates derived features:
  - Price velocity from recent history
  - Deltas from buy-time values
  - Time elapsed since purchase
- Sends features to sell model

### 3. **Exit Decision**
- Model returns sell probability
- Compares against time-appropriate threshold
- Executes sell if probability exceeds threshold

### 4. **Stop Loss Override**
- Adaptive stop loss always active
- Overrides model if price drops below threshold
- Protects against significant losses

## Testing

Run the integration test:

```bash
python test_sell_integration.py
```

This verifies:
- Both models loaded correctly
- Buy predictions working
- Sell predictions with proper features
- Time-bin threshold selection

## Configuration

### Model Files
- Buy model: `models/ft.pt` (or chosen variant)
- Sell model: `models/ft_sell.pt`
- Buy scaler: `features/scalers.pkl`
- Sell scaler: `features/sell_scaler.pkl`

### Default Settings
- Temperature: Loaded from model checkpoint
- Bin thresholds: Loaded from model checkpoint
- Stop loss: User-configurable (default 5%)

## Performance Tips

1. **Server Startup**: Allow 5-10 seconds for models to load
2. **Feature History**: Maintains 30-second rolling window
3. **Prediction Frequency**: 1Hz in watch mode
4. **Memory Usage**: ~500MB with both models loaded

## Troubleshooting

### Sell Model Not Loading
- Check `ft_sell.pt` exists in models/
- Verify `sell_scaler.pkl` in features/
- Check server logs for loading errors

### Predictions Not Working
- Ensure all required features provided
- Check for NaN values in calculations
- Verify server health endpoint

### Performance Issues
- Use GPU if available (`CUDA_VISIBLE_DEVICES`)
- Consider reducing prediction frequency
- Monitor system resources

## Future Enhancements

1. **Multi-timeframe analysis**: Incorporate longer-term trends
2. **Volatility adjustment**: Dynamic thresholds based on market conditions
3. **Ensemble selling**: Combine multiple sell models
4. **Profit target integration**: User-defined exit goals 