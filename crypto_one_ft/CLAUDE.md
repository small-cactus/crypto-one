# Crypto Token Ranking Transformer - September Models

## Current System Overview
Hierarchical transformer model for cryptocurrency entry prediction using 1-minute candle sequences. Model operates on hierarchical data structure [N, 30, 60, 32] representing N sequences of 30 minutes × 60 seconds × 32 features each.

## Current Performance Numbers
- **Binary Entry Accuracy**: 81% (calculated in `test_model_performance.py` line 168)
- **Prediction Correlation**: 0.57 entry confidence vs 1m returns (calculated in `calculate_correlations()` line 302)
- **Model Confidence Range**: 0.33-0.63 (limited spectrum, not full 0-1)
- **High Confidence Performance**: 80%+ win rate for >60% confidence trades
- **Dataset Size**: 6,545 sequences (138 positive, 6,407 negative examples)
- **Augmented Dataset**: 20,151 sequences after 3x augmentation with 70/30 positive/negative ratio

## Active Files Structure

### Core Model Files
- **`transformer_model.py`**: Model architecture (4 layers, 4 heads, 64D hidden, 244k parameters)
- **`train_model.py`**: Training loop with configurable data augmentation system
- **`replay-inference.py`**: Updated inference script using correct hierarchical data format

### Data Augmentation System  
- **`augmentation_config.py`**: Configuration presets (Default: 70/30 ratio, 3x multiplier)
- **`ADVANCED_AUGMENTATION_SUMMARY.md`**: Documentation of augmentation system

### Model Evaluation System
- **`test_model_performance.py`**: Comprehensive evaluation with balanced 50/50 sampling and tolerance-based metrics
- **`quick_model_test.py`**: Fast evaluation using 50 positive + 50 negative balanced samples
- **`test_complete_augmentation.py`**: Validates all return columns are augmented proportionally

### Generated Data Files (Active)
- **`model_features.npy`**: (6545, 30, 60, 32) hierarchical sequences in float64
- **`model_attention.npy`**: (6545, 30, 60) attention weights in float64  
- **`model_metadata.parquet`**: Labels with return_1m, return_5m, return_10m, return_15m, return_25m
- **`best_model.pt`**: Trained model weights checkpoint

### Unused/Legacy Files
- **`test_pipeline.py`**: Old validation script (replaced by test_model_performance.py)
- **`feature_builder.py`**: Data preprocessing (already completed)
- **`deviation_analysis.json`**: Pattern analysis (completed)

## Model Architecture Details
- **Input Structure**: Hierarchical [N, 30, 60, 32] - 30 minute sequences of 60 seconds each
- **Precision**: Double precision (float64) for financial accuracy
- **Parameters**: 244,044 total trainable parameters
- **Architecture**: 4 transformer layers, 4 attention heads, 64 hidden dimensions
- **Outputs**: Entry confidence (sigmoid), expected ROI, risk probability
- **Attention**: Hierarchical within-minute (60s) + across-minute (30m)

## Data Augmentation Configuration
Current active configuration (`ACTIVE_CONFIG` in `augmentation_config.py`):
- **Target Ratios**: 70% positive, 30% negative examples
- **Dataset Multiplier**: 3.0x (6,545 → 20,151 sequences)
- **Positive Augmentation**: 13 levels from +0.005% to +15%
- **Negative Augmentation**: 13 levels from -0.005% to -15%
- **All Return Columns**: Proportionally modulated with horizon-specific factors

## Evaluation Metrics (Calculated in test_model_performance.py)

### Primary Metrics
- **Binary Accuracy**: 81% (line 168, `calculate_entry_accuracy()`)
- **Tolerance Accuracy**: Uses 5% decision boundary tolerance (line 159)
- **Correlation Analysis**: 0.57 correlation (line 302, `calculate_correlations()`)

### Balanced Sampling System
- **Sample Strategy**: 50 positive + 50 negative for fair evaluation (line 65, `evaluate_predictions()`)
- **No Class Imbalance**: Eliminates bias toward negative examples in evaluation

### Tolerance-Based Analysis
- **Boundary Distance**: Measures how close wrong predictions are to being correct
- **Decision Threshold**: 0.5 confidence threshold for entry/no-entry
- **Closeness Categories**: Very close (≤2%), Close (2-5%), Moderate (5-10%), Far (>10%)

### High-Confidence Performance Analysis
- **>50% Confidence**: Calculated performance for decisive predictions
- **>60% Confidence**: Higher threshold performance analysis  
- **Win Rate Tracking**: Percentage of profitable trades at each confidence level

## Usage Instructions

### Model Training
```bash
python3 train_model.py  # Uses AugmentationConfig (70/30, 3x data)
```

### Quick Performance Test
```bash
python3 quick_model_test.py  # 50+50 balanced sample, ~10 seconds
```

### Comprehensive Evaluation  
```bash
python3 test_model_performance.py  # Full analysis with tolerance metrics
```

### Configuration Changes
Edit `augmentation_config.py` line 85:
```python
ACTIVE_CONFIG = AugmentationConfig      # Default (current)
# ACTIVE_CONFIG = ConservativeConfig   # 60/40 ratio, 2x data
# ACTIVE_CONFIG = AggressiveConfig     # 75/25 ratio, 5x data
```

## Model Behavior Characteristics
- **Confidence Range**: 0.33-0.63 (conservative, not full 0-1 spectrum)
- **Decision Boundary**: 0.5 threshold separates entry/no-entry predictions
- **Prediction Correlation**: Strong 0.57 correlation with actual returns
- **High-Confidence Reliability**: 80%+ win rates for >60% confidence trades
- **Entry Rate**: Model predicts entry ~55% of balanced samples

## Current Numbers Summary
All performance numbers calculated from balanced 50 positive + 50 negative sampling:
- **Overall Accuracy**: 81%
- **Prediction Correlation**: 0.57 (p<0.0001, statistically significant)
- **High Confidence Win Rate**: 80%+ for >60% confidence
- **Model Confidence Range**: 0.33-0.63 (mean: ~0.50)
- **Training Data**: 20,151 sequences (70% positive after augmentation)
- **Model Parameters**: 244,044 trainable parameters