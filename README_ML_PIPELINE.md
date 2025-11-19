# Crypto Swap Trade Outcome Classification Pipeline

This repository contains a complete machine learning pipeline for classifying cryptocurrency swap trades into three outcome categories: negative, neutral, and positive. The pipeline is designed to handle imbalanced data and extreme ROI outliers while maintaining high accuracy and generalization.

## Table of Contents

- [Overview](#overview)
- [Architecture](#architecture)
- [Setup](#setup)
- [Pipeline Components](#pipeline-components)
- [Usage](#usage)
- [Configuration](#configuration)
- [Model Details](#model-details)
- [Best Practices](#best-practices)
- [Troubleshooting](#troubleshooting)

## Overview

The pipeline consists of three main components:

1. **Feature Engineering** (`scripts/feature_builder.py`): Extracts data from PostgreSQL database and engineers features
2. **Model Training** (`scripts/train_model.py`): Trains a neural network classifier with class weighting
3. **Inference** (`scripts/inference.py`): Makes predictions on new trades

### Key Features

- **Handles Imbalanced Data**: Uses class weighting and balanced sampling
- **Robust to Outliers**: Applies log transforms and robust scaling
- **Early Stopping**: Prevents overfitting with patience-based early stopping
- **Model Checkpointing**: Saves only the best model during training
- **Comprehensive Metrics**: Tracks accuracy, F1 scores, and balanced accuracy
- **Production Ready**: Clean logging, error handling, and configuration management

## Architecture

### Data Flow

```
PostgreSQL Database
    ├── matched_trades (main trade data with entry/exit prices)
    ├── price_history (historical token prices)
    ├── token_context (token metadata)
    └── raw_swaps (individual swap transactions)
         ↓
Feature Engineering (feature_builder.py)
    - Joins multiple data sources
    - Computes price momentum, volatility
    - Calculates wallet statistics
    - Applies scaling and transformations
         ↓
CSV Feature File (data/features.csv)
         ↓
Model Training (train_model.py)
    - Multi-layer perceptron with dropout
    - Class-weighted loss function
    - Early stopping and checkpointing
         ↓
Trained Model (models/best_model.pth)
         ↓
Inference (inference.py)
    - Loads new trades
    - Applies same preprocessing
    - Outputs predictions with probabilities
```

### Model Architecture

The classifier is a Multi-Layer Perceptron (MLP) with:
- Input layer: N features (dynamically determined)
- Hidden layers: [128, 64, 32] neurons (configurable)
- Activation: ReLU with batch normalization
- Regularization: 30% dropout between layers
- Output layer: 3 classes with softmax

## Setup

### Prerequisites

- Python 3.8+
- PostgreSQL database with trade data
- CUDA-capable GPU (optional, for faster training)

### Installation

1. Clone the repository:
```bash
git clone <repository-url>
cd crypto-one
```

2. Create a virtual environment:
```bash
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate
```

3. Install dependencies:
```bash
pip install -r requirements.txt
```

4. Create a `.env` file with database credentials:
```env
DB_HOST=localhost
DB_PORT=5432
DB_NAME=crypto_trades
DB_USER=postgres
DB_PASSWORD=your_password
```

5. Review and adjust `config.yaml` as needed.

## Pipeline Components

### 1. Feature Builder (`scripts/feature_builder.py`)

Extracts and engineers features from the database.

**Key Features Generated:**
- Price momentum (1h, 6h, 24h windows)
- Price volatility
- Volume changes
- Wallet trading history (win rate, average ROI)
- Token age and metadata
- Hold duration categories

**Usage:**
```bash
python scripts/feature_builder.py [--config config.yaml] [--verbose]
```

**Output:**
- `data/features.csv`: Complete feature dataset
- `models/scaler.pkl`: Fitted feature scaler
- `models/feature_list.pkl`: List of feature names

### 2. Model Training (`scripts/train_model.py`)

Trains the neural network classifier.

**Training Features:**
- Automatic class weight computation for imbalanced data
- Weighted random sampling for balanced batches
- Early stopping based on validation F1 score
- Model checkpointing (saves best weights)
- Comprehensive evaluation metrics

**Usage:**
```bash
python scripts/train_model.py [--config config.yaml] [--verbose]
```

**Output:**
- `models/best_model.pth`: Best model checkpoint
- `models/training_history.json`: Training metrics by epoch

### 3. Inference (`scripts/inference.py`)

Makes predictions on new trades.

**Features:**
- Can fetch recent trades from database or load from file
- Applies same preprocessing as training
- Outputs class predictions and probability scores
- Supports confidence thresholding

**Usage:**
```bash
# Predict on recent trades from database
python scripts/inference.py

# Predict on trades from CSV file
python scripts/inference.py --config config_with_file_source.yaml
```

**Output:**
- `predictions/predictions_YYYYMMDD_HHMMSS.csv`: Predictions with probabilities

## Configuration

All pipeline settings are controlled via `config.yaml`:

### Key Configuration Sections

```yaml
# Database settings
database:
  tables:
    matched_trades: "matched_trades"
    price_history: "price_history"
    # ...

# Feature engineering
features:
  roi_thresholds:
    positive_threshold: 1.0   # ROI > 1% = positive
    negative_threshold: -1.0  # ROI < -1% = negative
  price_windows: [1, 6, 24]  # Hours for price features
  
# Model training
training:
  model:
    hidden_layers: [128, 64, 32]
    dropout_rate: 0.3
  hyperparameters:
    batch_size: 64
    learning_rate: 0.001
    max_epochs: 200
  early_stopping:
    monitor: "val_f1_macro"
    patience: 10
    
# Inference
inference:
  data_source:
    type: "database"  # or "file"
    recent_hours: 24
  output:
    include_probabilities: true
```

## Model Details

### Handling Imbalanced Classes

The pipeline addresses class imbalance through:

1. **Class Weights**: Automatically computed inverse frequency weights
2. **Weighted Sampling**: Oversamples minority classes in each batch
3. **Balanced Metrics**: Uses balanced accuracy and macro F1 score

### Handling Extreme ROIs

Extreme ROI values (e.g., 30,000% gains) are handled via:

1. **Log Transform**: `sign(ROI) * log(1 + |ROI|)` preserves sign while compressing scale
2. **Robust Scaling**: Uses median and IQR instead of mean/std
3. **Feature Clipping**: Optional capping of extreme values

### Temporal Considerations

For time-series data:
- Uses chronological train/validation split
- Computes features using only historical data (no future leakage)
- Includes time-based features (price momentum, volatility)

## Best Practices

### Running the Complete Pipeline

```bash
# 1. Generate features
python scripts/feature_builder.py

# 2. Train model
python scripts/train_model.py

# 3. Make predictions
python scripts/inference.py
```

### Monitoring Training

Watch for:
- Balanced accuracy improving across all classes
- Early stopping triggering appropriately
- No single class dominating predictions

### Production Deployment

1. **Retraining**: Schedule periodic retraining with recent data
2. **Feature Consistency**: Ensure inference uses exact same preprocessing
3. **Monitoring**: Track prediction distribution and confidence scores
4. **A/B Testing**: Compare model versions before full deployment

## Troubleshooting

### Common Issues

**1. Database Connection Errors**
- Check `.env` file has correct credentials
- Ensure PostgreSQL is running
- Verify network connectivity

**2. Out of Memory Errors**
- Reduce `batch_size` in config.yaml
- Use data sampling with `query_params.limit`
- Ensure sufficient RAM for feature engineering

**3. Poor Model Performance**
- Check class distribution in training data
- Verify features are properly scaled
- Adjust ROI thresholds for label generation
- Increase model capacity (hidden layer sizes)

**4. Import Errors**
- Ensure you're in the project root when running scripts
- Check that `scripts/__init__.py` exists
- Verify all dependencies are installed

### Debugging

Enable verbose logging:
```bash
python scripts/train_model.py --verbose
```

Check intermediate outputs:
- `data/features.csv`: Verify feature values are reasonable
- `models/training_history.json`: Plot training curves
- `predictions/`: Analyze prediction distributions

## Advanced Usage

### Custom Feature Engineering

To add new features, modify `engineer_features()` in `feature_builder.py`:

```python
# Example: Add RSI indicator
def calculate_rsi(prices, period=14):
    # Implementation here
    pass

# In engineer_features():
features_df['rsi_14'] = calculate_rsi(price_history)
```

### Model Architecture Tuning

Adjust architecture in `config.yaml`:

```yaml
training:
  model:
    hidden_layers: [256, 128, 64, 32]  # Deeper network
    dropout_rate: 0.5  # More regularization
    activation: "tanh"  # Different activation
```

### Custom Loss Functions

For extreme imbalance, implement focal loss or other alternatives in `train_model.py`.

## Performance Benchmarks

Expected performance on validation set:
- Overall Accuracy: 75-85%
- Balanced Accuracy: 70-80%
- Macro F1 Score: 0.65-0.75

Per-class targets:
- Negative class recall: >60%
- Neutral class precision: >70%
- Positive class F1: >0.70

## Contributing

When contributing:
1. Follow existing code style
2. Add comprehensive logging
3. Update configuration schema
4. Include error handling
5. Document new features

## License

This project is proprietary. All rights reserved. 