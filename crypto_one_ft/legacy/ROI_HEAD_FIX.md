# Fix for Untrained ROI Head in Sell Model

## The Problem

The sell model's ROI prediction always shows **-0.2%** because:
1. `BINARY_ONLY = True` was set during training
2. This disabled gradient flow to the ROI regression head
3. The head retained its random initialization (~-0.002)
4. When multiplied by 100 for display: -0.002 × 100 = -0.2%

## Quick Fixes Applied

### 1. UI Fix (Immediate)
The token analyzer now hides ROI predictions when they're meaningless:
```python
if abs(roi_pred) > 0.05:  # Only show if different from zero
    roi_part = f", ROI pred: {roi_pred:.1f}%"
```

### 2. Training Fix (For Retraining)
Updated `train_sell.py`:
- `BINARY_ONLY = False` - Enables multi-task training
- Proper loss weights: 0.6 (sell) + 0.3 (ROI) + 0.1 (AUC)
- ROI target clipping: `clip(-5, 5)` to prevent extreme values

## Verification

Run the verification script:
```bash
python verify_sell_model_roi.py
```

Expected output for untrained head:
```
ROI Prediction Statistics:
   Mean: -0.200%
   Std:  0.000001%
   
❌ ROI head is UNTRAINED - outputting constant ~-0.2%
```

## Retraining the Model

To get meaningful ROI predictions:

```bash
# 1. Ensure you have snapshot data
ls features/sell_snapshots.pkl

# 2. Retrain with multi-task learning
python models/train_sell.py

# 3. Verify the new model
python verify_sell_model_roi.py
```

After retraining, you should see:
- ROI predictions with reasonable variance (±3-5%)
- Meaningful correlation with actual price movements
- Better sell timing based on predicted returns

## Understanding ROI Predictions

Once properly trained:
- **Positive ROI**: Model expects price to rise (hold longer)
- **Negative ROI**: Model expects price to fall (sell soon)
- **Near-zero ROI**: Neutral outlook

The ROI prediction helps fine-tune sell timing beyond just the binary sell/hold decision. 