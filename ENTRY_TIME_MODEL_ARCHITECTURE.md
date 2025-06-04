# Entry-Time Model Architecture

## Overview

The updated ML model architecture fundamentally changes how we approach crypto trading predictions. Instead of requiring both buy and sell data for predictions, the model now:

1. **Trains on historical buy/sell pairs** to learn what entry conditions lead to profitable outcomes
2. **Makes predictions using only current token features** - no exit data needed

This makes the model practical for real-time trading decisions.

## Key Architecture Changes

### Training Phase
- Uses matched buy/sell pairs from historical data
- Extracts features from the **entry time only** (when the buy happened)
- Labels are based on the actual outcome (price change from buy to sell)
- Model learns: "Given these entry conditions, what outcome is likely?"

### Inference Phase  
- Takes only current token features as input
- No need for matched trades or exit data
- Predicts the likely outcome if you buy the token now
- Returns probabilities for negative/neutral/positive outcomes

## Feature Engineering Updates

### Entry-Time Features Only

The `feature_builder.py` now extracts features exclusively from the entry timestamp:

```python
# Old approach - used data from both entry and exit
price_at_exit = get_price(exit_time)

# New approach - only uses data available at entry
price_history_before_entry = get_prices(timestamp <= entry_time)
```

### Feature Categories

1. **Price History Features** (calculated at entry time)
   - `price_change_1h` - Price change in the hour before entry
   - `price_change_6h` - Price change in 6 hours before entry  
   - `price_change_24h` - Price change in 24 hours before entry
   - `volume_change_Xh` - Volume changes over windows
   - `volatility_Xh` - Price volatility over windows

2. **Current Market State** (at entry time)
   - `current_price` - Token price at entry
   - `current_volume_24h` - 24-hour volume
   - `current_market_cap` - Market capitalization

3. **Token Metadata**
   - `token_age_days` - Days since token creation
   - `liquidity_24h` - Available liquidity
   - `fdv` - Fully diluted valuation

4. **Momentum Indicators**
   - `momentum_1h_vs_6h` - Short vs medium-term momentum
   - `momentum_6h_vs_24h` - Medium vs long-term momentum
   - `volatility_ratio_1h_24h` - Short vs long-term volatility

5. **Wallet Features** (optional)
   - Historical performance of the wallet
   - Only includes data available before entry

## Model Training Process

1. **Data Preparation**
   ```python
   # Load matched trades
   trades = load_matched_trades()
   
   # Extract features from entry time only
   for trade in trades:
       features = extract_features(trade.entry_timestamp)
       label = classify_outcome(trade.roi_percentage)
   ```

2. **Label Generation**
   - Labels are based on actual ROI from historical trades
   - 3 classes: Negative (<-1%), Neutral (-1% to 1%), Positive (>1%)

3. **Model Architecture**
   - Multi-layer perceptron with dropout
   - Input: Entry-time features only
   - Output: 3-class probability distribution

## Inference Process

### New Token Prediction Method

```python
async def predict_token_outcome(self, token_mint: str, current_features: Dict):
    """
    Predict outcome if buying this token now.
    
    Args:
        token_mint: Token address
        current_features: Current state of the token
        
    Returns:
        (predicted_class, probabilities, confidence)
    """
```

### Usage in Trading Bot

```python
# Get current token state
current_features = {
    'price_history': calculate_price_features(token),
    'current_price': get_current_price(token),
    'current_volume_24h': get_24h_volume(token),
    'token_metadata': get_token_metadata(token)
}

# Predict outcome
predicted_class, probs, confidence = model.predict_token_outcome(
    token_mint, current_features
)

# Make trading decision
if probs[2] >= 0.9:  # 90% probability of positive outcome
    execute_buy_order()
```

## Benefits of This Architecture

1. **Real-Time Predictions** - No need to wait for exit data
2. **Practical for Trading** - Can make buy decisions immediately
3. **Learn from History** - Trains on actual outcomes
4. **Feature Consistency** - Same features for training and inference
5. **No Data Leakage** - Only uses information available at decision time

## Implementation Details

### Feature Builder Changes
- `engineer_features()` now processes only entry-time data
- Excludes exit price, exit timestamp, ROI from features
- Includes them only as labels for training

### Inference Module Updates
- New `engineer_features_for_token()` method for single token features
- `predict_token_outcome()` for direct token predictions
- Handles feature scaling and missing values

### Token Analyzer Integration
- `get_investment_confidence()` now uses direct prediction
- No longer requires matched trades for inference
- Calculates features from current market state

## Example Workflow

1. **Historical Training**
   ```
   Buy @ 0.001 SOL (entry) → Sell @ 0.0012 SOL (exit) = +20% ROI
   Extract features from entry time → Train model → Learn pattern
   ```

2. **Real-Time Prediction**
   ```
   Current token state → Extract same features → Predict outcome
   If positive probability > 90% → Buy signal
   ```

## Conclusion

This architecture makes the ML model practical for real-world trading by:
- Training on what actually happened in the past
- Predicting based only on current information
- Eliminating the need for future data during inference

The model learns "what entry conditions lead to profitable trades" rather than trying to analyze completed trades. 