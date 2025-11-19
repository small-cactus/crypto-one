# 1-Second Transformer Training System

## Overview

This system provides updated training capabilities for 1-second granularity cryptocurrency data analysis. The key improvement is moving from 1-minute candle aggregation to 1-second resolution data, providing much richer temporal information for the transformer model.

## Key Changes from Original System

### Data Format Changes
- **Original**: `[N, 30, 53]` - 30 minutes of 1-minute candles with 53 features per candle
- **New**: `[N, 1800, 5]` - 30 minutes of 1-second data with 5 core features per second

### Input Features (5 per second)
1. **price**: Interpolated price at each second
2. **volume_rate**: Volume distributed across the second  
3. **trade_intensity**: Number of trades per second
4. **buy_sell_imbalance**: Net buying vs selling pressure [-1, 1]
5. **liquidity**: Forward-filled liquidity value

### Memory Optimizations
- **Hierarchical Attention**: Local attention within 1-minute windows + global attention across minute summaries
- **Gradient Checkpointing**: Enabled by default for memory efficiency
- **Mixed Precision Training**: Optional for GPU memory savings
- **Gradient Accumulation**: For effective larger batch sizes with memory constraints
- **Smaller Batch Sizes**: Automatically adjusted based on sequence length

## File Structure

### New Files
- `train_model_1s.py` - Main training script for 1-second data
- `transformer_model.py` - Updated transformer architecture (hierarchical attention)
- `feature_builder_1s.py` - Generates 1-second sequence data from raw ticks
- `test_train_1s.py` - Test suite for validation
- `README_1S_TRAINING.md` - This documentation

### Expected Data Files
```
sequences_1s.npy              # [N, T, 5] 1-second sequences
attention_weights_1s.npy      # [N, T] attention weights per second
sequence_metadata_1s.parquet  # Metadata with ROI targets
```

## Usage Instructions

### Step 1: Generate 1-Second Data
First, generate the 1-second sequence data from your raw tick data:

```bash
python3 feature_builder_1s.py --src token_metrics.parquet --out . --hist 30
```

This creates:
- `sequences_1s.npy` - 1-second granularity sequences 
- `attention_weights_1s.npy` - Pattern-based attention weights
- `sequence_metadata_1s.parquet` - Training targets and metadata

### Step 2: Validate Setup
Test that everything works correctly:

```bash
python3 test_train_1s.py
```

All tests should pass before proceeding to training.

### Step 3: Train the Model
Run the 1-second transformer training:

```bash
python3 train_model_1s.py
```

## Training Configuration

### Automatic Memory Management
The system automatically adjusts training parameters based on sequence length:

| Sequence Length | Train Batch | Val Batch | Grad Accumulation |
|----------------|-------------|-----------|-------------------|
| ≤ 600s (10min) | 32         | 64        | 1                |
| ≤ 1200s (20min)| 16         | 32        | 2                |
| > 1200s (30min)| 8          | 16        | 4                |

### Model Architecture Optimizations
- **Hidden Dimension**: 64 (balanced for 1-second sequences)
- **Layers**: 3 (fewer than original for memory efficiency) 
- **Attention Heads**: 4 (hierarchical local + global attention)
- **Gradient Checkpointing**: Enabled by default
- **Double Precision**: Maintained for financial accuracy

### Training Parameters
- **Learning Rate**: 5e-6 (lower for 1-second stability)
- **Epochs**: 30 (shorter due to richer data per epoch)
- **Early Stopping**: 3 patience steps
- **Loss Function**: ROI-optimized (direct profit prediction)

## Model Architecture Details

### Hierarchical Attention System
1. **Local Attention**: Within 1-minute windows (60 timesteps)
   - Captures short-term patterns and price movements
   - Causal attention to maintain temporal order
   - Pattern-aware weighting based on deviation from baseline

2. **Global Attention**: Across minute-level summaries  
   - Learns relationships between different minutes in the 30-minute window
   - Uses last timestep of each minute as summary
   - Broadcasts global context back to individual seconds

### Memory Efficiency Features
- **Gradient Checkpointing**: Trades compute for memory during backprop
- **Mixed Precision**: Optional float16/float32 mixed training
- **Chunk Processing**: Token grouping processes sequences in 5-minute chunks
- **Attention Caching**: Efficient storage and retrieval of attention patterns

## Performance Expectations

### Memory Usage
- **10-minute sequences**: ~2GB GPU memory for batch_size=32
- **20-minute sequences**: ~4GB GPU memory for batch_size=16  
- **30-minute sequences**: ~6GB GPU memory for batch_size=8

### Training Speed
- **10-minute sequences**: ~2 seconds per batch (GPU)
- **20-minute sequences**: ~4 seconds per batch (GPU)
- **30-minute sequences**: ~6 seconds per batch (GPU)

### Model Performance
- **Parameters**: ~100K-500K (depending on configuration)
- **ROI Prediction Accuracy**: Expected correlation >0.3 with actual returns
- **Entry Timing Accuracy**: Expected >70% precision for profitable entries
- **Memory Footprint**: ~2-8GB during training, <1GB for inference

## Troubleshooting

### Common Issues

1. **Out of Memory Errors**
   - Reduce batch size in `main()` function
   - Enable mixed precision training
   - Increase gradient accumulation steps
   - Use shorter sequences for testing

2. **Data Loading Errors**  
   - Ensure 1-second data files exist (run `feature_builder_1s.py` first)
   - Check file permissions and paths
   - Validate input data shapes match expected format

3. **Training Instability**
   - Lower learning rate (try 1e-6)
   - Enable gradient clipping (default: 0.5)
   - Check for NaN values in input data
   - Reduce model complexity (fewer layers/heads)

4. **Slow Training**
   - Enable mixed precision training
   - Use fewer workers in DataLoader
   - Increase batch size if memory allows
   - Enable gradient checkpointing

### Debug Mode
For debugging, modify the training parameters in `main()`:

```python
# Debug configuration (small/fast)
model = create_model(
    input_dim=5,
    hidden_dim=32,      # Smaller
    num_layers=2,       # Fewer layers  
    num_heads=2,        # Fewer heads
    max_sequence_length=600  # Shorter sequences
)

# Debug training
trainer.train(num_epochs=3, save_every=1)  # Short training
```

## Integration with Existing System

### Backward Compatibility
The system maintains backward compatibility with the original training pipeline:
- Same loss functions and metrics
- Same ROI prediction targets
- Same metadata structure
- Falls back to original files if 1-second data not available

### Model Outputs
The 1-second transformer produces the same prediction outputs:
- **ROI Predictions**: `roi_expected_return`, `roi_entry_confidence`
- **Risk Assessment**: `roi_risk_probability`, `roi_prediction_confidence`  
- **Multi-horizon**: 1m, 5m, 15m, 25m ranking scores and returns
- **Hazard Predictions**: Event timing probabilities

### Inference Compatibility
Models trained on 1-second data can be used for inference on both:
- 1-second real-time streams (preferred)
- 1-minute candle data (with interpolation)

## Best Practices

### Data Preparation
1. **Quality**: Ensure tick data has minimal gaps (<5% missing seconds)
2. **Interpolation**: Use linear interpolation for missing price data
3. **Volume Distribution**: Distribute volume evenly across tick intervals
4. **Forward-Fill**: Use forward-fill for liquidity and other slower-updating features

### Training Strategy  
1. **Start Small**: Begin with 10-minute sequences for validation
2. **Scale Up**: Gradually increase to 30-minute sequences
3. **Monitor Memory**: Watch GPU memory usage and adjust batch sizes
4. **Early Stopping**: Use patience=3 to avoid overfitting on rich 1-second data

### Model Selection
1. **Sequence Length**: Choose based on prediction horizon (10min for short-term, 30min for longer-term)
2. **Hidden Dimension**: 32-64 works well for most applications
3. **Attention Heads**: 2-4 heads provide good balance of capability and efficiency
4. **Layers**: 2-3 layers sufficient for most patterns in financial data

## Monitoring and Validation

### Key Metrics to Watch
- **ROI Correlation**: Should improve over original 1-minute model
- **Entry Timing Accuracy**: Target >70% for profitable entries
- **Memory Usage**: Should stay within available GPU memory
- **Training Speed**: Should complete epochs in reasonable time

### Validation Strategy
- **Forward-Time Split**: Maintain temporal order in train/val/test splits
- **Out-of-Sample Testing**: Reserve recent data for final evaluation
- **Cross-Token Validation**: Test on tokens not seen during training

## Future Enhancements

### Potential Improvements
1. **Adaptive Sequence Length**: Dynamic sequence lengths based on volatility
2. **Multi-Scale Attention**: Attention across multiple time scales simultaneously  
3. **Causal Convolution**: 1D convolutions for local pattern detection
4. **Attention Sparsity**: Sparse attention patterns for even longer sequences
5. **Online Learning**: Continuous adaptation to new market conditions

### Research Directions
1. **Pattern Discovery**: Automated discovery of profitable micro-patterns
2. **Multi-Asset Training**: Joint training across multiple cryptocurrencies
3. **Risk-Adjusted Objectives**: Loss functions incorporating risk preferences
4. **Reinforcement Learning**: RL-based position sizing and timing optimization

## Conclusion

The 1-second transformer training system provides significantly richer temporal resolution for cryptocurrency trading model training. The hierarchical attention mechanism efficiently handles the longer sequences while the memory optimizations ensure practical training times and resource usage.

The system maintains full backward compatibility while offering substantial improvements in pattern detection capability through 60x higher temporal resolution. Combined with the ROI-optimized training approach, this enables more accurate and profitable trading signal generation.