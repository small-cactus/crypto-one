#!/usr/bin/env python3
"""Fix the training system to support unlimited sequence lengths with 256-timestep rolling windows."""

import os
import sys
import numpy as np

# Add project root to path  
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

def analyze_current_system():
    print("=== ANALYZING CURRENT SEQUENCE HANDLING ===")
    
    # Check actual data dimensions
    features_dir = "E:/crypto-one/crypto_one_ft/features/sell_v89_uniform_scaled"
    from models.train_buy_shards import load_shards
    
    X, y, feature_names = load_shards(features_dir, "E:/crypto-one/crypto_one_ft/features/buy_labels_fast2")
    print(f"Raw loaded data: X={X.shape}, y={y.shape}")
    
    if X.shape[1] < 1000:
        print(f"❌ Current sequences only have {X.shape[1]} timesteps")
        print("   This is already aggregated/clipped!")
    else:
        print(f"✅ Sequences have {X.shape[1]} timesteps - good length")
    
    print(f"\n=== CURRENT ISSUES ===")
    print("1. Training script clips sequences with X = X[:, :s, :]")
    print("2. GrowingSequenceDataset defaults to max_seq_len=64")
    print("3. Growing sequences always start from timestep 0")
    print("4. No rolling window sampling from longer sequences")
    
    print(f"\n=== PROPOSED ARCHITECTURE ===")
    print("1. Load unlimited-length sequences (no clipping)")
    print("2. Sample 256-timestep rolling windows from random positions")
    print("3. Create growing sequences 1→256 within each window")
    print("4. Model sees realistic rolling windows from long trading sequences")
    
    return X.shape[1]

def create_enhanced_growing_dataset():
    """Create an enhanced GrowingSequenceDataset that samples rolling windows."""
    
    enhanced_code = '''
class EnhancedGrowingSequenceDataset(Dataset):
    """Growing sequence dataset with rolling window sampling from unlimited-length sequences."""
    
    def __init__(self, X_base: np.ndarray, y_base: np.ndarray, feature_names: list[str], 
                 indices: np.ndarray | None = None, max_seq_len: int = 256, 
                 num_windows_per_sequence: int = 5) -> None:
        super().__init__()
        self.X_base = X_base  # [N, T_full, F] - unlimited length sequences
        self.y_base = y_base
        self.idx = np.asarray(indices, dtype=np.int64) if indices is not None else None
        self.max_seq_len = max_seq_len  # Rolling window size (256)
        self.num_windows = num_windows_per_sequence
        
        # Extract meaningful features (same as before)
        self._setup_features(feature_names)
        
        # Generate rolling window samples
        self.samples = []
        indices_to_use = self.idx if self.idx is not None else np.arange(len(self.X_base))
        
        for seq_idx in indices_to_use:
            seq_len = self.X_base.shape[1]  # Full sequence length
            
            if seq_len <= self.max_seq_len:
                # Short sequence: use as-is
                for end_t in range(1, seq_len + 1):
                    self.samples.append((seq_idx, 0, end_t))  # (seq_idx, start_t, end_t)
            else:
                # Long sequence: sample multiple rolling windows
                for _ in range(self.num_windows):
                    # Random start position ensuring we can fit max_seq_len
                    max_start = seq_len - self.max_seq_len
                    start_t = np.random.randint(0, max_start + 1)
                    
                    # Create growing sequences within this window
                    for window_pos in range(1, self.max_seq_len + 1):
                        end_t = start_t + window_pos
                        self.samples.append((seq_idx, start_t, end_t))
        
        print(f"[EnhancedGrowingSequenceDataset] Created {len(self.samples)} samples")
        print(f"[EnhancedGrowingSequenceDataset] Rolling windows of 1 to {self.max_seq_len} timesteps")
    
    def __getitem__(self, i: int):
        seq_idx, start_t, end_t = self.samples[i]
        
        # Extract rolling window from the long sequence
        x_full = self.X_base[seq_idx, start_t:end_t, :]  # [window_len, features]
        x_dynamic = x_full[:, self._dyn_col_indices]  # Extract meaningful features
        
        # Calculate label for the last timestep in this window
        current_timestep = end_t - 1  # Absolute timestep in full sequence
        base_label = float(self.y_base[seq_idx])
        
        # Enhanced labeling based on full sequence context (not just window)
        y = self._calculate_optimal_buy_label(seq_idx, current_timestep, base_label)
        
        return torch.from_numpy(x_dynamic.astype(np.float32)), torch.tensor(y, dtype=torch.float32)
    '''
    
    return enhanced_code

def suggest_training_script_fixes():
    """Suggest specific fixes for the training script."""
    
    print(f"\n=== TRAINING SCRIPT FIXES ===")
    
    print("1. REMOVE SEQUENCE CLIPPING (lines 407-412):")
    print("   # REMOVE THIS:")
    print("   # if args.seq_len is not None:")
    print("   #     s = int(args.seq_len)")  
    print("   #     X = X[:, :s, :]  # DON'T CLIP!")
    
    print("\n2. CHANGE DEFAULT max_seq_len (lines 424-425):")
    print("   # OLD:")
    print("   # max_seq_len=args.seq_len if args.seq_len else 64")
    print("   # NEW:")
    print("   # max_seq_len=256  # Use full rolling window")
    
    print("\n3. OPTIONAL: Use EnhancedGrowingSequenceDataset")
    print("   This would sample rolling windows from long sequences")
    print("   instead of always starting from timestep 0")

def main():
    print("TEMPORAL RESOLUTION FIX STATUS:")
    print("✅ Changed GRID_STEP_SECONDS from 1.0 to 0.4 (400ms)")
    print("✅ Model rolling window: 256 timesteps = 102.4 seconds")
    
    print(f"\nCURRENT SEQUENCE LENGTH ANALYSIS:")
    actual_length = analyze_current_system()
    
    print(f"\nRECOMMENDED IMMEDIATE FIXES:")
    suggest_training_script_fixes()
    
    print(f"\nNEXT STEPS:")
    print("1. Remove sequence clipping from training script")
    print("2. Change default max_seq_len from 64 to 256") 
    print("3. Test with longer sequences")
    print("4. Optionally implement rolling window sampling")

if __name__ == "__main__":
    main()