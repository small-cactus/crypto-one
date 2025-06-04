# 🎯 Optuna Hyperparameter Optimization Guide

## What is Optuna?

Optuna is an automatic hyperparameter optimization framework that helps find the best configuration for your machine learning model. Instead of manually trying different combinations of parameters, Optuna intelligently searches for the optimal values.

## What it Optimizes

The `train_optuna.py` script optimizes:

- **Learning Rate** (lr): How fast the model learns [1e-4 to 3e-3]
- **Weight Decay**: Regularization strength [1e-5 to 1e-3]
- **Batch Size**: Training batch size [256, 512, 1024]
- **Model Architecture**:
  - d_token: Feature representation size [128, 192, 256, 320]
  - n_layers: Network depth [4, 6, 8, 10]
  - attention_dropout: Dropout rate [0.0 to 0.3]
- **Loss Function**: Whether to use Focal Loss or Weighted Cross-Entropy
- **Focal Loss Parameters** (if enabled):
  - alpha: Class weight balance [0.1 to 0.5]
  - gamma: Focus on hard examples [1.0 to 3.0]

## How It Works

1. **Trial & Error**: Optuna creates "trials" with different parameter combinations
2. **Smart Search**: Uses Bayesian optimization to learn from previous trials
3. **Early Stopping**: Prunes unpromising trials to save time
4. **Focus on Performance**: Optimizes for weighted F1 score with emphasis on profit detection

## Running Optuna Training

```bash
# Option 1: Using the training script
./start_training.sh
# Select option 4 for Optuna optimization

# Option 2: Direct execution
cd models
python train_optuna.py
```

## What to Expect

- **Duration**: 100 trials, can take 2-4 hours depending on hardware
- **Progress**: Shows each trial's performance and current best
- **Output**: 
  - `models/ft_optuna.pt` - Best model
  - `models/best_hyperparams.txt` - Optimal parameters

## Benefits

✅ **Better Performance**: Often finds configurations that outperform manual tuning
✅ **Saves Time**: No need to manually test hundreds of combinations
✅ **Reproducible**: Best parameters are saved for future use
✅ **Adaptive**: Learns which parameter ranges work best for your data

## Example Output

```
Trial 15: F1=0.4523 | Best so far: 0.4812
Trial 16: F1=0.4901 | Best so far: 0.4901  ← New best!
...
```

## Tips

- Let it run for at least 50 trials for good results
- The first 5-10 trials are random exploration
- Performance usually plateaus after 60-80 trials
- Check `models/best_hyperparams.txt` to see what worked best 