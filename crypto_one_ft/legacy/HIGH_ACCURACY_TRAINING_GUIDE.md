# High Accuracy Model Training Guide

## Goal: Achieve 80%+ Accuracy for All Classes

### Current Challenges
1. **Severe Class Imbalance**: Loss (64.8%), Neutral (14.5%), Profit (20.7%)
2. **Feature Quality**: Need rich, discriminative features
3. **Model Complexity**: Balance between overfitting and underfitting

## Implemented Solutions

### 1. Advanced Feature Engineering
- **Enhanced Features** (45 total features):
  - Technical indicators: RSI variants, MACD signals, trend analysis
  - Market microstructure: Liquidity metrics, buyer/seller dynamics
  - Composite scores: Momentum, market health, technical scores
  - Interaction features: Price-volume, trend-volume correlations

### 2. Advanced Data Augmentation
- **Combined Resampling Strategy**:
  - Tomek Links removal for cleaner boundaries
  - BorderlineSMOTE for difficult samples
  - ADASYN for adaptive synthetic generation
  - Achieves balanced distribution: ~2000 samples per class

### 3. Multi-Stage Training Architecture
- **Stage 1: Specialized Binary Models**
  - One model per class (Loss vs Rest, Neutral vs Rest, Profit vs Rest)
  - Focused learning on each class's unique patterns
  - Binary classification is easier than multi-class

- **Stage 2: Main Ensemble Model**
  - Large FT-Transformer (256 d_token, 8 layers)
  - Advanced training techniques:
    - Mixup augmentation
    - Label smoothing
    - Confidence penalties
    - OneCycleLR scheduling

- **Stage 3: Weighted Combination**
  - 60% ensemble model + 40% specialized models
  - Leverages strengths of both approaches

### 4. Training Techniques
- **Loss Functions**:
  - CrossEntropyLoss with class weights
  - Label smoothing (0.1) for generalization
  - Focal loss option for hard samples

- **Regularization**:
  - Dropout (0.2) in multiple layers
  - Weight decay (5e-4)
  - Gradient clipping (max_norm=1.0)
  - Data augmentation during training

- **Optimization**:
  - AdamW with layer-wise learning rates
  - OneCycleLR for super-convergence
  - Early stopping with patience

## Expected Results

### Per-Class Targets
- **Loss Class**: 85%+ recall (most common, easier to detect)
- **Neutral Class**: 80%+ recall (challenging due to ambiguity)
- **Profit Class**: 80%+ recall (rare but important)

### Key Success Factors
1. **Rich Features**: Enhanced features capture complex patterns
2. **Balanced Training**: Resampling ensures equal class representation
3. **Specialized Models**: Binary models excel at their specific task
4. **Ensemble Power**: Combines multiple perspectives

## Running the Training

```bash
# 1. Generate enhanced features
python features/enhance_features.py

# 2. Train high accuracy model
python models/train_high_accuracy.py

# 3. Monitor training progress
# The script will output per-epoch metrics and save the best model
```

## Model Files Created
- `models/ft_high_accuracy.pt`: Main ensemble model
- `models/specialized_class_0.pt`: Loss detector
- `models/specialized_class_1.pt`: Neutral detector
- `models/specialized_class_2.pt`: Profit detector
- `models/high_accuracy_config.pkl`: Configuration for inference

## Inference Usage

```python
import joblib
import torch
import numpy as np

# Load configuration
config = joblib.load('models/high_accuracy_config.pkl')

# Load models
ensemble_model = load_model(config['ensemble_model'])
specialized_models = {
    cls: load_model(path) 
    for cls, path in config['specialized_models'].items()
}

# Combine predictions
ensemble_probs = get_ensemble_predictions(features)
specialized_probs = get_specialized_predictions(features)

# Weighted combination
final_probs = (
    config['weights']['ensemble'] * ensemble_probs +
    config['weights']['specialized'] * specialized_probs
)
```

## Further Improvements

### If Not Reaching 80%+ on All Classes:

1. **More Data**:
   - Collect more samples, especially for minority classes
   - Use time-based augmentation for temporal patterns

2. **Feature Engineering**:
   - Add external data (market conditions, news sentiment)
   - Create more sophisticated interaction features
   - Use autoencoder for feature learning

3. **Model Architecture**:
   - Try Vision Transformer adaptations
   - Implement attention mechanisms for feature importance
   - Use neural architecture search

4. **Training Strategy**:
   - Curriculum learning (easy to hard samples)
   - Multi-task learning with auxiliary objectives
   - Semi-supervised learning with unlabeled data

5. **Post-Processing**:
   - Calibrate probabilities with isotonic regression
   - Use threshold optimization per class
   - Implement voting ensemble with diverse models

## Monitoring and Evaluation

The training script provides detailed metrics:
- Per-epoch training/validation loss and accuracy
- Per-class recall (most important for balanced performance)
- Confusion matrix for error analysis
- Early stopping to prevent overfitting

Success is measured by the minimum per-class recall, ensuring no class falls below 80%. 