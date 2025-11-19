# Fix for Immediate Sell Loop Issue

## Problem
The sell model is triggering immediate sells due to:
- Very low short-term threshold (20%)
- Low temperature scaling (0.557)
- This creates a buy → immediate sell → buy again loop

## Quick Fix

### Option 1: Use Environment Variables (Recommended)
```bash
# Set more conservative thresholds
export SELL_THRESHOLD_SHORT=0.6    # 60% for first 2 minutes
export SELL_THRESHOLD_MEDIUM=0.5   # 50% for 2-10 minutes
export SELL_THRESHOLD_LONG=0.4     # 40% for 10+ minutes
export SELL_TEMPERATURE=1.0        # Normal temperature scaling

# Then restart the inference server
python models/inference_server.py --model ft_balanced.pt
```

### Option 2: Disable Sell Model Temporarily
In the token analyzer, choose "N" when asked:
```
Use AI sell model for exit timing? (Y/n): n
```

This will use rule-based selling instead.

### Option 3: Retrain Sell Model
The sell model may need retraining with:
- Higher minimum thresholds
- Penalty for sells within first 30-60 seconds
- Different temperature calibration

## Understanding the Thresholds

- **Short (0-120s)**: Should be HIGH (60-80%) to prevent immediate sells
- **Medium (120-600s)**: Moderate (40-60%) for normal trading
- **Long (600s+)**: Can be lower (30-50%) for extended holds

## Recommended Settings

For conservative trading:
```bash
export SELL_THRESHOLD_SHORT=0.7
export SELL_THRESHOLD_MEDIUM=0.5
export SELL_THRESHOLD_LONG=0.4
```

For aggressive trading:
```bash
export SELL_THRESHOLD_SHORT=0.5
export SELL_THRESHOLD_MEDIUM=0.4
export SELL_THRESHOLD_LONG=0.3
```

## Monitoring

Watch for these patterns:
- Immediate sells (< 5 seconds) = threshold too low
- Never selling = threshold too high
- Good balance = holds for 30s-5min on average 