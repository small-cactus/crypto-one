#!/usr/bin/env python3
"""
Configuration file for data augmentation parameters
Easy to modify without changing main code
"""

# ==============================================================================
# DATA AUGMENTATION CONFIGURATION
# ==============================================================================

class AugmentationConfig:
    """Centralized configuration for data augmentation"""
    
    # TARGET DATASET COMPOSITION - BALANCED FOR TRAINING
    TARGET_POSITIVE_RATIO = 0.50    # 50% positive examples (balanced training)
    TARGET_NEGATIVE_RATIO = 0.50    # 50% negative examples (balanced training)
    
    # DATASET SIZE MULTIPLIER - MINIMAL AUGMENTATION
    AUGMENTATION_FACTOR = 1.2       # Make dataset 1.2x larger overall (was 1.5x)
    
    # POSITIVE EXAMPLE AUGMENTATION LEVELS (percentage points to ADD)
    # These are SMALL amounts to create subtle variations
    POSITIVE_AUGMENT_LEVELS = [
        0.005,  # +0.005% (0.5 basis points)
        0.01,   # +0.01%  (1 basis point)
        0.015,  # +0.015% (1.5 basis points)
        0.02,   # +0.02%  (2 basis points)
        0.025,  # +0.025% (2.5 basis points)
        0.03,   # +0.03%  (3 basis points)
        0.04,   # +0.04%  (4 basis points)
        0.05,   # +0.05%  (5 basis points)
        0.06,   # +0.06%  (6 basis points)
        0.08,   # +0.08%  (8 basis points)
        0.10,   # +0.10%  (10 basis points)
        0.12,   # +0.12%  (12 basis points)
        0.15,   # +0.15%  (15 basis points)
    ]
    
    # NEGATIVE EXAMPLE AUGMENTATION LEVELS (percentage points to SUBTRACT)
    # These make losing trades slightly worse
    NEGATIVE_AUGMENT_LEVELS = [
        -0.005, # -0.005% (0.5 basis points worse)
        -0.01,  # -0.01%  (1 basis point worse)
        -0.015, # -0.015% (1.5 basis points worse)
        -0.02,  # -0.02%  (2 basis points worse)
        -0.025, # -0.025% (2.5 basis points worse)
        -0.03,  # -0.03%  (3 basis points worse)
        -0.04,  # -0.04%  (4 basis points worse)
        -0.05,  # -0.05%  (5 basis points worse)
        -0.06,  # -0.06%  (6 basis points worse)
        -0.08,  # -0.08%  (8 basis points worse)
        -0.10,  # -0.10%  (10 basis points worse)
        -0.12,  # -0.12%  (12 basis points worse)
        -0.15,  # -0.15%  (15 basis points worse)
    ]
    
    # PROFIT THRESHOLD (what counts as a "positive" trade)
    PROFITABLE_THRESHOLD = 0.5      # 0.5% return in 1 minute
    
    # ROI CLIPPING RANGE (to remove extreme outliers)
    ROI_CLIP_MIN = -50.0           # -30% worst case
    ROI_CLIP_MAX = 50.0            # +50% best case for 1m
    
    # NOISE PARAMETERS FOR OVERSAMPLING (prevent memorization)
    FEATURE_NOISE_STD = 0       # 1% feature noise for augmented samples
    ATTENTION_NOISE_STD = 0    # 0.5% attention noise 
    LABEL_NOISE_PROB = 0.00        # No label noise (causes conflicts)
    
    # LEGACY JITTER PARAMETERS (mostly unused now)
    INPUT_JITTER_PCT = 0.01        # ±1% multiplicative jitter
    MINUTE_DRIFT_PCT = 0.002       # ±0.2% drift over time 
    GAUSS_NOISE_STD = 0.002        # 0.2% Gaussian noise std
    ATTN_JITTER_PCT = 0.02         # ±2% attention weight jitter
    SCALE_FEATURE_IDXS = [0, 4, 5] # Indices of price/volume features to scale
    
    @classmethod
    def print_config(cls):
        """Print current configuration for verification"""
        print("📋 Current Augmentation Configuration:")
        print(f"  Target Ratios: {cls.TARGET_POSITIVE_RATIO*100:.0f}% pos, {cls.TARGET_NEGATIVE_RATIO*100:.0f}% neg")
        print(f"  Dataset Multiplier: {cls.AUGMENTATION_FACTOR}x")
        print(f"  Positive Levels: {len(cls.POSITIVE_AUGMENT_LEVELS)} variations ({min(cls.POSITIVE_AUGMENT_LEVELS)*100:.3f}% to {max(cls.POSITIVE_AUGMENT_LEVELS)*100:.2f}%)")
        print(f"  Negative Levels: {len(cls.NEGATIVE_AUGMENT_LEVELS)} variations ({max(cls.NEGATIVE_AUGMENT_LEVELS)*100:.3f}% to {min(cls.NEGATIVE_AUGMENT_LEVELS)*100:.2f}%)")
        print(f"  Profit Threshold: {cls.PROFITABLE_THRESHOLD}%")

# ==============================================================================
# PRESET CONFIGURATIONS FOR EASY SWITCHING
# ==============================================================================

class ConservativeConfig(AugmentationConfig):
    """Conservative augmentation with smaller changes"""
    AUGMENTATION_FACTOR = 2.0
    TARGET_POSITIVE_RATIO = 0.60
    TARGET_NEGATIVE_RATIO = 0.40
    POSITIVE_AUGMENT_LEVELS = [0.005, 0.01, 0.02, 0.03, 0.05]
    NEGATIVE_AUGMENT_LEVELS = [-0.005, -0.01, -0.02, -0.03, -0.05]

class AggressiveConfig(AugmentationConfig):
    """Aggressive augmentation with more data and larger changes"""
    AUGMENTATION_FACTOR = 5.0
    TARGET_POSITIVE_RATIO = 0.75
    TARGET_NEGATIVE_RATIO = 0.25
    POSITIVE_AUGMENT_LEVELS = [0.005, 0.01, 0.02, 0.03, 0.05, 0.08, 0.1, 0.15, 0.2, 0.25]
    NEGATIVE_AUGMENT_LEVELS = [-0.005, -0.01, -0.02, -0.03, -0.05, -0.08, -0.1, -0.15, -0.2]

class ExperimentalConfig(AugmentationConfig):
    """Experimental: Even finer gradations"""
    AUGMENTATION_FACTOR = 4.0
    TARGET_POSITIVE_RATIO = 0.80
    TARGET_NEGATIVE_RATIO = 0.20
    # Super fine gradations every 0.25 basis points
    POSITIVE_AUGMENT_LEVELS = [i/1000 for i in range(5, 151, 5)]  # 0.005% to 0.150% in 0.005% steps
    NEGATIVE_AUGMENT_LEVELS = [-i/1000 for i in range(5, 151, 5)]  # -0.005% to -0.150% in 0.005% steps


class SellAugmentationConfig(AugmentationConfig):
    """
    Exit-risk oriented augmentation: keep natural class balance and disable heavy oversampling.
    """
    TARGET_POSITIVE_RATIO = 0.80  # default prior aligned to drawdown-heavy sell labels
    TARGET_NEGATIVE_RATIO = 0.20
    AUGMENTATION_FACTOR = 1.0     # no duplication by default
    ENABLE_REBALANCE = False      # train pipeline should skip class rebalancing
    POSITIVE_AUGMENT_LEVELS = [0.005]
    NEGATIVE_AUGMENT_LEVELS = [-0.005]

# ==============================================================================
# CURRENT ACTIVE CONFIGURATION
# ==============================================================================

# Change this line to switch configurations easily
ACTIVE_CONFIG = AugmentationConfig  # Default config
SELL_CONFIG = SellAugmentationConfig  # Use for SELL/exit datasets

# Easy switching examples:
# ACTIVE_CONFIG = ConservativeConfig
# ACTIVE_CONFIG = AggressiveConfig  
# ACTIVE_CONFIG = ExperimentalConfig

if __name__ == "__main__":
    print("🚀 Data Augmentation Configuration Test")
    print("=" * 60)
    
    # Print current config
    ACTIVE_CONFIG.print_config()
    
    print("\n📊 Available Configurations:")
    configs = [
        ("Default", AugmentationConfig),
        ("Conservative", ConservativeConfig), 
        ("Aggressive", AggressiveConfig),
        ("Experimental", ExperimentalConfig)
    ]
    
    for name, config_class in configs:
        print(f"\n{name} Config:")
        print(f"  Dataset: {config_class.AUGMENTATION_FACTOR}x larger")
        print(f"  Ratios: {config_class.TARGET_POSITIVE_RATIO*100:.0f}% pos / {config_class.TARGET_NEGATIVE_RATIO*100:.0f}% neg")
        print(f"  Variations: {len(config_class.POSITIVE_AUGMENT_LEVELS)} pos, {len(config_class.NEGATIVE_AUGMENT_LEVELS)} neg")
