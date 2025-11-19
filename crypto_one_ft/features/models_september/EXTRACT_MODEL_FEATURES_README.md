# Model Feature Extraction Scripts

Two Python scripts for extracting features from `token_metrics.parquet` in the exact format expected by the hierarchical transformer model.

## Output Format

Both scripts generate the same output files:

- **`model_features.npy`**: Features array `[N, M, S, F]` where:
  - N = number of sequences
  - M = 30 minutes per sequence  
  - S = 60 seconds per minute
  - F = number of numeric features from token_metrics

- **`model_attention.npy`**: Attention weights `[N, M, S]` highlighting significant price/volume changes

- **`model_metadata.parquet`**: Sequence metadata with columns:
  - `mint`: Token address (string)
  - `timestamp`: Sequence end timestamp  
  - `liquidity`: Average liquidity for sequence
  - `hazard_event_index_30m`: Event-time hazard label (0 = no event, >0 = event time index)
  - `return_1m`, `return_5m`, `return_10m`, `return_15m`, `return_25m`: Future returns

- **`model_candles.parquet`**: Traditional OHLCV candles for visualization

## Scripts

### 1. `extract_model_features_simple.py` (RECOMMENDED)

**Fast and efficient version optimized for quick testing:**

```bash
python3 extract_model_features_simple.py
```

**Features:**
- ✅ **Fast execution** (~5 seconds)
- ✅ Uses top 10 tokens by data volume
- ✅ Minute-level aggregation (faster than 1-second interpolation)
- ✅ Simple normalization (subtract mean, divide by std)
- ✅ Limits sequences per token to avoid memory issues
- ✅ Same output format as hierarchical transformer expects

**Output:** ~57 sequences from 9 tokens with 30 features each

### 2. `extract_model_features.py` (COMPREHENSIVE)

**Full-featured version with complete data processing:**

```bash  
python3 extract_model_features.py
```

**Features:**
- ✅ **Complete data processing** (slower but more thorough)
- ✅ 1-second resolution interpolation
- ✅ Comprehensive feature normalization (log-transform + robust scaling)
- ✅ All tokens with sufficient data
- ✅ Proper attention weight calculation
- ⚠️ **Slower execution** (~2+ minutes)
- ⚠️ Higher memory usage

**Use when:** You need the full dataset or maximum accuracy

## Data Processing Pipeline

Both scripts follow the same pipeline:

1. **Load & Filter**: Load `token_metrics.parquet`, apply time window (6-hour) and liquidity filters (200-6000 SOL)

2. **Feature Extraction**: Extract all numeric columns (excluding `mint`, `timestamp`, `original_mint`)

3. **Normalization**: Apply feature normalization to prevent extreme values

4. **Sequence Creation**: Create 30-minute sequences with 60 1-second intervals

5. **Attention Weights**: Generate weights highlighting price/volume changes

6. **Metadata**: Calculate future returns and hazard labels

## Key Features

### Input Filtering
- **Time Window**: 2025-09-08 12:00-18:00 (6 hours)
- **Liquidity Range**: 200-6000 SOL (same as feature_builder_1s_candles.py)
- **Data Quality**: Minimum 30 minutes of data per token
- **Feature Columns**: 28-30 numeric features from token_metrics

### Hierarchical Structure  
- **4D Format**: `[N, minutes, seconds, features]` preserved
- **Micro-movements**: Model can see individual second-level changes
- **Temporal Context**: 30-minute history with minute boundaries
- **Attention Focus**: Highlights significant price/volume deviations

### Financial Accuracy
- **Double Precision**: `float64` for all financial data
- **Proper Normalization**: Prevents extreme values while preserving signal
- **Realistic Returns**: Based on actual price movements
- **Event Labeling**: Hazard indices for event-time prediction

## Validation

Both scripts include comprehensive validation:

```
✓ Model Features Shape: (N, 30, 60, F)
✓ Attention Weights Shape: (N, 30, 60)  
✓ Data Type: float64 (financial precision)
✓ Feature Statistics: Normalized to reasonable ranges
✓ Metadata: Complete with returns and hazard labels
```

## Usage Recommendations

- **For Development/Testing**: Use `extract_model_features_simple.py`
- **For Production Training**: Use `extract_model_features.py`
- **For Quick Validation**: Simple version provides rapid feedback
- **For Full Dataset**: Comprehensive version processes all available data

## Output Files Ready For

The generated files are in the exact format expected by the hierarchical transformer model:

- Features shape matches model input requirements
- Attention weights are properly sized for the attention mechanism  
- Metadata includes all necessary labels and returns
- Double precision ensures financial calculation accuracy

## Example Usage

```python
import numpy as np
import pandas as pd

# Load model inputs
X = np.load('model_features.npy')      # [N, 30, 60, F] features
A = np.load('model_attention.npy')     # [N, 30, 60] attention  
M = pd.read_parquet('model_metadata.parquet')  # sequence metadata
C = pd.read_parquet('model_candles.parquet')   # visualization

print(f"Features: {X.shape} {X.dtype}")
print(f"Sequences from {M['mint'].nunique()} tokens")
print(f"Returns range: {M['return_5m'].min():.2f}% to {M['return_5m'].max():.2f}%")
```

Both scripts are ready for immediate use with the hierarchical transformer model training pipeline.