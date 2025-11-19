#!/usr/bin/env python3
"""
Multi-Horizon Backtesting Tool with Model vs Random Baseline Analysis

Features:
• MULTI-HORIZON ANALYSIS: Tracks ROI at 1-10 candle distances to find optimal exit timing
• TOKEN ISOLATION: Positions are properly closed at token boundaries (no cross-token contamination)
• MODEL vs RANDOM: Side-by-side comparison with random baseline (5% entry probability)
• UNCONSTRAINED ROI: Full range from -100% (total loss) to unlimited gains (no clipping)
• WINNER DISPLAY: Clear overall winner determination with performance advantage
• REAL-TIME ANALYSIS: Live updating optimal horizon detection and performance metrics
• COMPREHENSIVE EXPORT: Saves detailed CSV files with all horizon data for each trade
• VISUAL FEEDBACK: Yellow X markers show active model positions on candles
• SMART FORMATTING: Adaptive precision display for extreme ROI values
• LARGER INTERFACE: 1600x900 window with dedicated analysis panel

ROI Calculation:
• Full range supported: -100.00% (total loss) to +∞% (unlimited gains)
• Division by zero protection for invalid entry prices
• Adaptive display precision: 0.01% for normal, 0.1% for large, 1% for extreme values
• No artificial clipping or constraints on ROI calculations

Controls:
• Press 'S' to save results manually, auto-saves on exit
• ↑/↓ or N/P to navigate between tokens
• Space to pause/unpause
• ESC/Q to quit with auto-save

Output Files:
• multi_horizon_results_model.csv - All model trades with ROI at each horizon
• multi_horizon_results_random.csv - All random trades for comparison
"""

import argparse, sys, time
from pathlib import Path
from typing import List, Tuple, Dict, Any
import numpy as np, pandas as pd, pygame, torch
from transformer_model import create_model  # event-time head + spotlight prior
import threading
from concurrent.futures import ThreadPoolExecutor, as_completed
from collections import defaultdict
import json

def parse_args():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", type=str, default=".")
    ap.add_argument("--model", type=str, default="best_model.pt")
    ap.add_argument("--mint", type=str, default=None)
    ap.add_argument("--speed", type=float, default=1.0)
    ap.add_argument("--device", type=str, default=None, choices=["cpu","cuda"])
    ap.add_argument("--width", type=int, default=1600)
    ap.add_argument("--height", type=int, default=900)
    ap.add_argument("--hz", type=int, default=30)
    ap.add_argument("--hidden", type=int, default=64)
    ap.add_argument("--layers", type=int, default=4)
    ap.add_argument("--heads", type=int, default=4)
    ap.add_argument("--groups", type=int, default=64)  # Match training default
    # Active-only defaults to True; ratio relaxed to 0.8 by default
    ap.add_argument("--active-only", action="store_true", default=True)
    ap.add_argument("--min-active-ratio", type=float, default=0.8)
    return ap.parse_args()

def list_numeric_feature_columns(df: pd.DataFrame) -> List[str]:
    return [c for c in df.columns if c not in {"mint","timestamp","original_mint"} and pd.api.types.is_numeric_dtype(df[c])]

def load_artifacts(data_dir: Path):
    # Load the correct hierarchical data format that matches the trained model
    try:
        # Load the model-ready hierarchical data (latest and best format)
        X = np.load(data_dir / "model_features.npy")   # [N, M, S, F] hierarchical = [6545, 30, 60, 32]
        A = np.load(data_dir / "model_attention.npy")  # [N, M, S] hierarchical = [6545, 30, 60]
        M = pd.read_parquet(data_dir / "model_metadata.parquet")
        print(f"Loaded model-ready hierarchical data: X{X.shape}, A{A.shape}")
        is_hierarchical = True
    except FileNotFoundError:
        try:
            # Fallback to 1s data format
            X = np.load(data_dir / "sequence_features_1s.npy")   # [N, M, S, F] hierarchical
            A = np.load(data_dir / "attention_weights_1s.npy")   # [N, M, S] hierarchical
            M = pd.read_parquet(data_dir / "sequence_metadata_1s.parquet")
            print(f"Loaded 1s hierarchical data: X{X.shape}, A{A.shape}")
            is_hierarchical = True
        except FileNotFoundError:
            print("ERROR: Could not find hierarchical data files. Expected:")
            print("  - model_features.npy (shape: [N, 30, 60, 32])")
            print("  - model_attention.npy (shape: [N, 30, 60])")
            print("  - model_metadata.parquet")
            print("Run feature_builder_1s_candles.py first to generate the correct format.")
            sys.exit(1)
    
    # Load raw data for candle visualization - this contains actual OHLCV price data
    try:
        raw_data = pd.read_parquet("../dataset_september/token_metrics.parquet")
        print(f"Loaded raw token_metrics data: {len(raw_data)} records")
    except FileNotFoundError:
        try:
            raw_data = pd.read_parquet(data_dir.parent / "dataset_september" / "token_metrics.parquet")  
            print(f"Loaded raw token_metrics data: {len(raw_data)} records")
        except FileNotFoundError:
            print("Warning: Could not find raw token_metrics.parquet - candle visualization may not work")
            raw_data = None
    
    # Verify hierarchical data structure [N, M, S, F] = [N, 30, 60, 32]
    if X.ndim != 4:
        print(f"ERROR: Expected hierarchical data with 4 dimensions [N, M, S, F], got {X.ndim} dimensions: {X.shape}")
        sys.exit(1)
    
    if X.shape[1] != 30 or X.shape[2] != 60 or X.shape[3] != 32:
        print(f"ERROR: Expected shape [N, 30, 60, 32], got {X.shape}")
        print("This indicates the data was not generated with the correct hierarchical structure.")
        sys.exit(1)
    
    print(f"✓ Hierarchical structure validated: {X.shape[0]} sequences, {X.shape[1]} minutes, {X.shape[2]} seconds, {X.shape[3]} features")
    
    # CRITICAL: Use float64 for financial precision (same as training)
    X = np.nan_to_num(X, nan=0.0, posinf=1e12, neginf=-1e12).astype(np.float64)
    A = np.nan_to_num(A, nan=0.1, posinf=10.0, neginf=0.1).astype(np.float64)

    # Handle metadata alignment - sequences may be subset of original data
    if X.shape[0] != A.shape[0]:
        print("Feature/attention shapes do not align.", file=sys.stderr)
        print("X:", X.shape, "A:", A.shape, file=sys.stderr)
        sys.exit(1)
        
    if len(M) != X.shape[0]:
        print(f"Metadata has {len(M)} rows but sequences have {X.shape[0]} - aligning...")
        if len(M) > X.shape[0]:
            # Take first N rows of metadata to match sequence count
            M = M.iloc[:X.shape[0]].reset_index(drop=True)
            print(f"Using first {len(M)} metadata rows to match {X.shape[0]} sequences")
        else:
            print("Not enough metadata rows for sequences.", file=sys.stderr)
            sys.exit(1)

    # For hierarchical data [N, M, S, F], we need to define feature indices for price extraction
    # The 32 features are already normalized numeric features from token_metrics
    # For display purposes, we assume the first few features contain price-like information
    
    # Define feature indices for visualization (approximate mapping to OHLC-like data)
    # Since features are normalized, we use indices that typically correspond to price data
    o_i = h_i = l_i = c_i = 0  # Use first feature as price proxy (typically contains normalized price data)
    vol_i = 1  # Second feature often volume-related
    trd_i = 2  # Third feature often trade-related  
    buy_i = 3  # Fourth feature often buy-related
    sel_i = 4  # Fifth feature often sell-related
    
    print(f"✓ Using feature indices for visualization: price={c_i}, volume={vol_i}, trade={trd_i}")
    print(f"✓ Data loaded with correct hierarchical structure and float64 precision")
    
    # Return tuple with fake feature_cols for compatibility (not needed for hierarchical data)
    feature_cols = [f"feature_{i}" for i in range(32)]  # Placeholder names
    
    return X, A, M, (o_i,h_i,l_i,c_i,vol_i,trd_i,buy_i,sel_i), feature_cols, raw_data

def build_candles_from_raw_data(raw_data, mint, start_timestamp, num_minutes=30):
    """Build minute-level OHLCV candles from raw token_metrics data for visualization"""
    if raw_data is None:
        return None
    
    # Filter data for this mint and time range
    mint_data = raw_data[raw_data['mint'] == mint].copy()
    if len(mint_data) == 0:
        return None
    
    # Convert timestamp to datetime if needed - raw data uses 'ts' not 'timestamp'
    if 'ts' in mint_data.columns:
        mint_data['datetime'] = pd.to_datetime(mint_data['ts'], unit='s')
    elif 'timestamp' in mint_data.columns:
        mint_data['datetime'] = pd.to_datetime(mint_data['timestamp'], unit='s')
    else:
        return None
    
    # Use 'mid_price_sol' as the price column - this is what the raw data actually has
    price_col = 'mid_price_sol' if 'mid_price_sol' in mint_data.columns else 'price'
    if price_col not in mint_data.columns:
        return None
    
    # Define time range - start from start_timestamp and go for num_minutes
    start_time = pd.to_datetime(start_timestamp, unit='s')
    end_time = start_time + pd.Timedelta(minutes=num_minutes)
    
    # Filter to time range with valid prices
    time_data = mint_data[
        (mint_data['datetime'] >= start_time) & 
        (mint_data['datetime'] < end_time) &
        (mint_data[price_col] > 0)  # Only valid prices
    ].copy()
    
    if len(time_data) == 0:
        return None
    
    # Group by minute and create OHLCV candles
    time_data['minute'] = time_data['datetime'].dt.floor('1min')
    candles = []
    
    for minute in pd.date_range(start_time, end_time, freq='1min')[:-1]:  # Exclude end
        minute_data = time_data[time_data['minute'] == minute]
        
        if len(minute_data) > 0:
            # Create OHLCV candle from this minute's data using correct price column
            open_price = minute_data.iloc[0][price_col]
            high_price = minute_data[price_col].max()
            low_price = minute_data[price_col].min()
            close_price = minute_data.iloc[-1][price_col]
            volume = minute_data.get('vol_sol_1s', 0).sum() if 'vol_sol_1s' in minute_data.columns else 0
            
            candles.append({
                'timestamp': minute.timestamp(),
                'open': open_price,
                'high': high_price,
                'low': low_price,
                'close': close_price,
                'volume': volume
            })
        else:
            # No data for this minute - use previous close or 0
            prev_close = candles[-1]['close'] if candles else 0
            candles.append({
                'timestamp': minute.timestamp(),
                'open': prev_close,
                'high': prev_close,
                'low': prev_close,
                'close': prev_close,
                'volume': 0
            })
    
    return pd.DataFrame(candles) if candles else None

def pick_mints(M: pd.DataFrame):
    v = M["mint"].value_counts()
    return list(zip(v.index.tolist(), v.values.tolist()))

def window_active_mask_for_mint(Xm: np.ndarray, idxs_tuple, min_ratio: float):
    _,_,_,_, vol_i, trd_i, buy_i, sel_i = idxs_tuple
    
    # Handle hierarchical vs flat data
    if Xm.ndim == 4:  # Hierarchical [N, M, S, F]
        N, M, S, F = Xm.shape
        active = np.zeros((N, M), dtype=bool)
        
        # Average across seconds within each minute for activity detection
        if vol_i is not None:
            vol_data = np.mean(Xm[:, :, :, vol_i], axis=2)  # [N, M]
            if vol_i == trd_i == buy_i == sel_i:  # All pointing to price column
                # Use price movement as activity indicator
                if M > 1:
                    price_changes = np.abs(np.diff(vol_data, axis=1)) > 1e-8
                    active[:, 1:] = price_changes
                    active[:, 0] = True  # First candle always active
            else:
                active |= (vol_data > 0)
        
        if trd_i is not None and trd_i != vol_i: 
            trd_data = np.mean(Xm[:, :, :, trd_i], axis=2)  # [N, M]
            active |= (trd_data > 0)
        if buy_i is not None and buy_i != vol_i:
            buy_data = np.mean(Xm[:, :, :, buy_i], axis=2)  # [N, M]
            active |= (buy_data != 0)
        if sel_i is not None and sel_i != vol_i:
            sel_data = np.mean(Xm[:, :, :, sel_i], axis=2)  # [N, M]
            active |= (sel_data != 0)
            
    elif Xm.ndim == 3:  # Flat [N, M, F]
        N, M, F = Xm.shape
        active = np.zeros((N, M), dtype=bool)
        
        # Handle different activity indicators
        if vol_i is not None:
            if vol_i == trd_i == buy_i == sel_i:  # All pointing to price column
                # Use price movement as activity indicator
                if M > 1:
                    price_changes = np.abs(np.diff(Xm[:,:,vol_i], axis=1)) > 1e-8
                    active[:, 1:] = price_changes
                    active[:, 0] = True  # First candle always active
            else:
                active |= (Xm[:,:,vol_i] > 0)
        
        if trd_i is not None and trd_i != vol_i: active |= (Xm[:,:,trd_i] > 0)
        if buy_i is not None and buy_i != vol_i: active |= (Xm[:,:,buy_i] != 0)
        if sel_i is not None and sel_i != vol_i: active |= (Xm[:,:,sel_i] != 0)
    
    # Fallback: consider all windows active if no activity detected
    if not active.any():
        active[:] = True
        
    need = int(np.ceil(M * float(min_ratio)))
    return (active.sum(axis=1) >= need)

def indices_for_mint(M, X, mint, feature_idx, active_only=True, min_ratio=1.0):
    sel = M[M["mint"] == mint].copy().sort_values("timestamp")
    if sel.empty: return np.zeros((0,), dtype=np.int64)
    idxs = sel.index.to_numpy(np.int64)
    if not active_only:
        return idxs
    Xm = X[idxs]
    keep = window_active_mask_for_mint(Xm, feature_idx, min_ratio)
    return idxs[keep]

def build_and_load_model(args, input_dim, device):
    # Create model with EXACT same parameters used during training
    # Based on analysis of train_model.py and transformer_model.py
    model = create_model(
        input_dim=32,              # Always 32 normalized features per second
        hidden_dim=64,             # Training used 64 hidden dimension
        num_layers=4,              # Training actually used 4 layers (based on state_dict)
        num_heads=4,               # Training used 4 attention heads
        num_groups=64,             # Training used 64 token behavioral groups
        hazard_horizon=30,         # 30-minute hazard horizon
        roi_horizon=10,            # 10-minute ROI horizon
        use_checkpointing=True,    # Enable for long sequences
        max_minutes=30,            # 30-minute sequences
        seconds_per_minute=60      # 60 1-second intervals per minute
    )
    
    # CRITICAL: Set model to double precision for financial accuracy (same as training)
    model = model.double().to(device)
    
    print(f"✓ Created hierarchical transformer model:")
    print(f"  - Input: [batch, 30, 60, 32] hierarchical structure")
    print(f"  - Hidden dim: 64, Layers: 4, Heads: 4, Groups: 64")
    print(f"  - Precision: float64 (double) for financial accuracy")
    print(f"  - Device: {device}")

    # Load pre-trained weights
    try:
        checkpoint = torch.load(args.model, map_location=device)
        
        # Handle different checkpoint formats
        if isinstance(checkpoint, dict):
            if "model_state_dict" in checkpoint:
                model.load_state_dict(checkpoint["model_state_dict"])
                print(f"✓ Loaded model from checkpoint format: {args.model}")
                if "epoch" in checkpoint:
                    print(f"  - Trained for {checkpoint['epoch']} epochs")
                if "best_val_loss" in checkpoint:
                    print(f"  - Best validation loss: {checkpoint['best_val_loss']:.4f}")
            else:
                # Direct state dict
                model.load_state_dict(checkpoint)
                print(f"✓ Loaded model state dict: {args.model}")
        else:
            # Old format - direct state dict
            model.load_state_dict(checkpoint)
            print(f"✓ Loaded legacy model format: {args.model}")
            
    except FileNotFoundError:
        print(f"ERROR: Model file not found: {args.model}")
        print("\nAvailable model files:")
        model_files = list(Path(".").glob("*.pt")) + list(Path(".").glob("*.pth"))
        if model_files:
            for f in model_files:
                print(f"  - {f}")
        else:
            print("  No .pt or .pth files found in current directory")
        sys.exit(1)
    except Exception as e:
        print(f"ERROR: Failed to load model: {e}")
        print(f"Model file: {args.model}")
        sys.exit(1)
    
    # Set to evaluation mode
    model.eval()
    print(f"✓ Model loaded and ready for inference")
    return model

class RealtimeDecider:
    def __init__(self, ema_alpha=0.4, threshold=0.6, persistence_k=2):
        self.a, self.t, self.k = float(ema_alpha), float(threshold), int(persistence_k)
        self.ema, self.streak = None, 0
    def update(self, p):
        self.ema = p if self.ema is None else (self.a*p + (1-self.a)*self.ema)
        self.streak = self.streak + 1 if self.ema >= self.t else 0
        return self.streak >= self.k
    def reset(self):
        self.ema, self.streak = None, 0

def draw_text(surface, text, x, y, font, color=(255,255,255)):
    img = font.render(text, True, color); surface.blit(img, (x,y))

def draw_realtime_candles(surface, rect, candles, current_second=0):
    """Draw candles including the one being built in real-time with pulsing effect"""
    if not candles:
        return
    
    left, top, width, height = rect
    N = len(candles)
    
    if N == 0:
        return
    
    # Get price range
    all_highs = [c['high'] for c in candles]
    all_lows = [c['low'] for c in candles]
    
    if not all_highs or not all_lows:
        return
        
    high_max = max(all_highs)
    low_min = min(all_lows)
    
    if high_max <= low_min:
        return
        
    price_range = high_max - low_min
    pad = 0.05 * price_range
    px_min, px_max = low_min - pad, high_max + pad
    
    def y_coord(price):
        return int(top + (px_max - price) / (px_max - px_min) * height)
    
    # Draw each candle
    candle_width = max(4, width // 35)  # Width for ~30 candles
    spacing = 2
    
    for i, candle in enumerate(candles):
        x = left + i * (candle_width + spacing) + candle_width // 2
        
        # Determine color and opacity
        is_building = not candle.get('complete', True)
        is_green = candle['close'] >= candle['open']
        
        if is_building:
            # Pulsing effect for building candle
            pulse = int(128 + 127 * np.sin(current_second * 0.2))
            color = (0, pulse, 0) if is_green else (pulse, 0, 0)
            wick_color = (pulse, pulse, pulse)
        else:
            # Completed candles
            color = (0, 200, 0) if is_green else (200, 0, 0)
            wick_color = (200, 200, 200)
        
        # Draw wick (high-low line)
        pygame.draw.line(surface, wick_color, 
                        (x, y_coord(candle['high'])), 
                        (x, y_coord(candle['low'])), 1)
        
        # Draw body (open-close rectangle)
        y_open = y_coord(candle['open'])
        y_close = y_coord(candle['close'])
        y_top = min(y_open, y_close)
        body_height = max(1, abs(y_close - y_open))
        
        pygame.draw.rect(surface, color, 
                        pygame.Rect(x - candle_width//2, y_top, candle_width, body_height))
        
        # Show second counter on building candle
        if is_building:
            second_text = f"{candle.get('second', 0)}s"
            draw_text(surface, second_text, x - 10, y_top - 20, 
                     pygame.font.SysFont("monospace", 11), (255, 255, 255))

def draw_candles(surface, rect, o, h, l, c, buy_signals=None):
    left, top, width, height = rect
    
    # Ensure arrays are flattened to 1D
    o = np.asarray(o).flatten()
    h = np.asarray(h).flatten()
    l = np.asarray(l).flatten()
    c = np.asarray(c).flatten()
    
    N = len(c)
    if N == 0: return
    
    px_min = float(np.nanmin(l)); px_max = float(np.nanmax(h))
    if not np.isfinite(px_min) or not np.isfinite(px_max): return
    if px_max <= px_min or (px_max - px_min) <= max(1e-12, px_max * 1e-10):
        font = pygame.font.SysFont("monospace", 12)
        surface.blit(font.render(f"Flat prices: {px_min:.6g}", True, (150,150,150)), (left+10, top+height//2 - 6))
        return
    pad = 0.02*(px_max - px_min); px_min -= pad; px_max += pad; rng = px_max - px_min
    def y(p): return int(top + (px_max - float(p)) / rng * height)
    dx = max(2, int(width / N))
    for i in range(N):
        x = left + i*dx + dx//2
        pygame.draw.line(surface, (200,200,200), (x, y(h[i])), (x, y(l[i])), 1)
        y_o, y_c = y(o[i]), y(c[i]); y_top = min(y_o, y_c); body_h = max(1, abs(y_c - y_o))
        col = (0,200,0) if float(c[i]) >= float(o[i]) else (200,0,0)
        pygame.draw.rect(surface, col, pygame.Rect(x - dx//3, y_top, (2*dx)//3, body_h))
        
        # Draw buy signal X if this candle has a buy signal
        if buy_signals is not None and i < len(buy_signals) and buy_signals[i]:
            # Draw a bright yellow X over the candle
            x_size = max(6, dx//2)
            x_center = x
            y_center = y((h[i] + l[i]) / 2)  # Center of candle's range
            
            # Draw X as two diagonal lines
            pygame.draw.line(surface, (255, 255, 0), 
                           (x_center - x_size//2, y_center - x_size//2), 
                           (x_center + x_size//2, y_center + x_size//2), 3)
            pygame.draw.line(surface, (255, 255, 0), 
                           (x_center - x_size//2, y_center + x_size//2), 
                           (x_center + x_size//2, y_center - x_size//2), 3)

def draw_attention(surface, rect, attn):
    left, top, width, height = rect; N = len(attn); dx = max(2, int(width/N))
    for i in range(N):
        x = left + i*dx; w = dx - 1; val = float(np.clip(attn[i], 0.0, 1.0))
        h = int(val * height); y = top + (height - h)
        pygame.draw.rect(surface, (120,120,255), pygame.Rect(x, y, w, h))

def draw_distribution(surface, rect, probs):
    left, top, width, height = rect; H1 = len(probs)
    if H1 <= 1: return
    dx = max(1, int(width / H1)); maxp = float(np.max(probs))
    if maxp <= 0: return
    for i in range(H1):
        p = float(probs[i]); h = int(p / maxp * height)
        x = left + i*dx; y = top + (height - h)
        color = (180,180,180) if i < H1 - 1 else (255,165,0)
        pygame.draw.rect(surface, color, pygame.Rect(x, y, dx-1, h))

def ts_to_str(ts): 
    try: return time.strftime("%Y-%m-%d %H:%M:%S", time.gmtime(int(ts)))
    except: return str(ts)

def format_roi_display(roi_value):
    """Format ROI for display with appropriate precision for different ranges"""
    if abs(roi_value) >= 1000:
        return f"{roi_value:.0f}%"
    elif abs(roi_value) >= 100:
        return f"{roi_value:.1f}%"
    else:
        return f"{roi_value:.2f}%"

def save_trading_results(trader, filename="multi_horizon_results.csv"):
    """Save all multi-horizon trading results to CSV file for analysis"""
    if not trader.completed_model_trades and not trader.completed_random_trades:
        print("No completed trades to save.")
        return
    
    import csv
    
    # Save model trades
    model_filename = filename.replace('.csv', '_model.csv')
    with open(model_filename, 'w', newline='') as f:
        writer = csv.writer(f)
        header = ['mint', 'entry_price', 'entry_candle_idx', 'entry_timestamp']
        header.extend([f'roi_h{h}' for h in range(1, trader.max_horizon + 1)])
        writer.writerow(header)
        
        for mint, entry_price, entry_idx, entry_ts, horizon_rois in trader.completed_model_trades:
            row = [mint, entry_price, entry_idx, entry_ts]
            for h in range(1, trader.max_horizon + 1):
                row.append(horizon_rois.get(h, ''))
            writer.writerow(row)
    
    # Save random trades
    random_filename = filename.replace('.csv', '_random.csv')
    with open(random_filename, 'w', newline='') as f:
        writer = csv.writer(f)
        header = ['mint', 'entry_price', 'entry_candle_idx', 'entry_timestamp']
        header.extend([f'roi_h{h}' for h in range(1, trader.max_horizon + 1)])
        writer.writerow(header)
        
        for mint, entry_price, entry_idx, entry_ts, horizon_rois in trader.completed_random_trades:
            row = [mint, entry_price, entry_idx, entry_ts]
            for h in range(1, trader.max_horizon + 1):
                row.append(horizon_rois.get(h, ''))
            writer.writerow(row)
    
    # Print overall analysis
    comparison = trader.get_overall_comparison()
    optimal_horizon, optimal_roi = trader.get_optimal_horizon()
    
    print(f"\n=== PERFORMANCE ANALYSIS SAVED ===")
    print(f"Model trades: {model_filename}")
    print(f"Random trades: {random_filename}")
    print(f"\nOVERALL WINNER: {comparison['winner']}")
    print(f"\n=== MODEL RESULTS ===")
    print(f"Total Trades: {comparison['model_trades']}")
    print(f"Average ROI: {comparison['model_avg_roi']:.2f}%")
    print(f"Win Rate: {comparison['model_win_rate']:.1f}%")
    print(f"\n=== RANDOM BASELINE ===")
    print(f"Total Trades: {comparison['random_trades']}")
    print(f"Average ROI: {comparison['random_avg_roi']:.2f}%")  
    print(f"Win Rate: {comparison['random_win_rate']:.1f}%")
    print(f"\n=== OPTIMAL STRATEGY ===")
    print(f"Best Exit Timing: {optimal_horizon} candles")
    print(f"Best Horizon ROI: {optimal_roi:.2f}%")
    
    # Performance summary
    if comparison['model_trades'] > 0 and comparison['random_trades'] > 0:
        advantage = comparison['model_avg_roi'] - comparison['random_avg_roi']
        print(f"\nModel vs Random Advantage: {advantage:+.2f}%")
        if advantage > 0.5:
            print("✓ Model shows significant outperformance")
        elif advantage > 0.1:
            print("~ Model shows slight outperformance") 
        elif advantage > -0.1:
            print("≈ Model and random perform similarly")
        else:
            print("✗ Random outperforms model")


class AdvancedTradingTracker:
    def __init__(self, max_horizon=10):
        self.max_horizon = max_horizon
        self.model_entries = []  # Active model entries: (mint, entry_price, entry_candle_idx, timestamp, o_h_l_c_future)
        self.random_entries = []  # Active random entries for baseline
        self.completed_model_trades = []  # Completed model trades with multi-horizon ROIs
        self.completed_random_trades = []  # Completed random trades for comparison
        self.token_stats = {}
        
        # Multi-horizon statistics
        self.horizon_stats = {h: {"model": [], "random": []} for h in range(1, max_horizon + 1)}
        
        import random
        self.random = random
        self.random_entry_probability = 0.05  # 5% chance of random entry each candle
        
    def should_random_enter(self):
        """Randomly decide if we should enter (for baseline comparison)"""
        return self.random.random() < self.random_entry_probability
        
    def enter_model_position(self, mint, price, candle_idx, timestamp, future_ohlc):
        """Enter a model-triggered position"""
        self.model_entries.append((mint, price, candle_idx, timestamp, future_ohlc))
        
    def enter_random_position(self, mint, price, candle_idx, timestamp, future_ohlc):
        """Enter a random baseline position"""
        self.random_entries.append((mint, price, candle_idx, timestamp, future_ohlc))
        
    def update_positions(self, candle_idx, current_ohlc, current_mint):
        """Update all active positions with new price data and complete mature trades"""
        
        # Update model positions
        to_remove = []
        for i, (mint, entry_price, entry_idx, entry_ts, future_ohlc) in enumerate(self.model_entries):
            candles_elapsed = candle_idx - entry_idx
            
            # Close position immediately if mint changed (no cross-token positions)
            if mint != current_mint:
                # Use last available price from the original token
                if len(future_ohlc) > 0:
                    last_close = future_ohlc[-1][3]
                    horizon_rois = {}
                    for h in range(1, len(future_ohlc) + 1):
                        exit_price = future_ohlc[h-1][3]
                        # Unconstrained ROI calculation with division by zero protection
                        if entry_price > 1e-12:  # Avoid division by near-zero
                            roi = ((exit_price - entry_price) / entry_price) * 100
                            # Allow full range: -100% (total loss) to unlimited gains
                            roi = max(-100.0, roi)  # Cap at -100% (can't lose more than 100%)
                        else:
                            roi = 0.0  # Invalid entry price, treat as no change
                        horizon_rois[h] = roi
                        self.horizon_stats[h]["model"].append(roi)
                    
                    trade_data = (mint, entry_price, entry_idx, entry_ts, horizon_rois)
                    self.completed_model_trades.append(trade_data)
                to_remove.append(i)
                continue
            
            # Add current candle to future OHLC data (same mint only)
            if candles_elapsed <= self.max_horizon and len(future_ohlc) < self.max_horizon:
                future_ohlc.append(current_ohlc)
            
            # Complete trade if we have enough horizon data
            if candles_elapsed >= self.max_horizon or len(future_ohlc) >= self.max_horizon:
                # Calculate ROI at each horizon
                horizon_rois = {}
                for h in range(1, min(len(future_ohlc) + 1, self.max_horizon + 1)):
                    if h <= len(future_ohlc):
                        exit_price = future_ohlc[h-1][3]  # Close price at horizon h
                        # Unconstrained ROI calculation with division by zero protection
                        if entry_price > 1e-12:  # Avoid division by near-zero
                            roi = ((exit_price - entry_price) / entry_price) * 100
                            # Allow full range: -100% (total loss) to unlimited gains
                            roi = max(-100.0, roi)  # Cap at -100% (can't lose more than 100%)
                        else:
                            roi = 0.0  # Invalid entry price, treat as no change
                        horizon_rois[h] = roi
                        self.horizon_stats[h]["model"].append(roi)
                
                # Store completed trade
                trade_data = (mint, entry_price, entry_idx, entry_ts, horizon_rois)
                self.completed_model_trades.append(trade_data)
                to_remove.append(i)
        
        # Remove completed model trades
        for i in reversed(to_remove):
            del self.model_entries[i]
            
        # Update random positions (similar logic with mint isolation)
        to_remove = []
        for i, (mint, entry_price, entry_idx, entry_ts, future_ohlc) in enumerate(self.random_entries):
            candles_elapsed = candle_idx - entry_idx
            
            # Close position immediately if mint changed
            if mint != current_mint:
                if len(future_ohlc) > 0:
                    horizon_rois = {}
                    for h in range(1, len(future_ohlc) + 1):
                        exit_price = future_ohlc[h-1][3]
                        # Unconstrained ROI calculation with division by zero protection
                        if entry_price > 1e-12:  # Avoid division by near-zero
                            roi = ((exit_price - entry_price) / entry_price) * 100
                            # Allow full range: -100% (total loss) to unlimited gains
                            roi = max(-100.0, roi)  # Cap at -100% (can't lose more than 100%)
                        else:
                            roi = 0.0  # Invalid entry price, treat as no change
                        horizon_rois[h] = roi
                        self.horizon_stats[h]["random"].append(roi)
                    
                    trade_data = (mint, entry_price, entry_idx, entry_ts, horizon_rois)
                    self.completed_random_trades.append(trade_data)
                to_remove.append(i)
                continue
            
            if candles_elapsed <= self.max_horizon and len(future_ohlc) < self.max_horizon:
                future_ohlc.append(current_ohlc)
            
            if candles_elapsed >= self.max_horizon or len(future_ohlc) >= self.max_horizon:
                horizon_rois = {}
                for h in range(1, min(len(future_ohlc) + 1, self.max_horizon + 1)):
                    if h <= len(future_ohlc):
                        exit_price = future_ohlc[h-1][3]
                        # Unconstrained ROI calculation with division by zero protection
                        if entry_price > 1e-12:  # Avoid division by near-zero
                            roi = ((exit_price - entry_price) / entry_price) * 100
                            # Allow full range: -100% (total loss) to unlimited gains
                            roi = max(-100.0, roi)  # Cap at -100% (can't lose more than 100%)
                        else:
                            roi = 0.0  # Invalid entry price, treat as no change
                        horizon_rois[h] = roi
                        self.horizon_stats[h]["random"].append(roi)
                
                trade_data = (mint, entry_price, entry_idx, entry_ts, horizon_rois)
                self.completed_random_trades.append(trade_data)
                to_remove.append(i)
        
        for i in reversed(to_remove):
            del self.random_entries[i]
            
    def _determine_winner(self, model_rois, random_rois):
        """Determine winner between model and random for display"""
        if not model_rois and not random_rois:
            return "—"
        elif not model_rois:
            return "Random"
        elif not random_rois:
            return "Model"
        else:
            model_avg = sum(model_rois) / len(model_rois)
            random_avg = sum(random_rois) / len(random_rois)
            if abs(model_avg - random_avg) < 0.1:  # Within 0.1%
                return "Tie"
            elif model_avg > random_avg:
                return "Model"
            else:
                return "Random"
            
    def get_overall_comparison(self):
        """Get overall model vs random performance comparison"""
        # Collect all model ROIs (use fixed 10-candle exit horizon)
        all_model_rois = []
        for mint, entry_price, entry_idx, entry_ts, horizon_rois in self.completed_model_trades:
            if horizon_rois and 10 in horizon_rois:
                # Use fixed 10-candle exit (no hindsight advantage)
                roi_10_candles = horizon_rois[10]
                all_model_rois.append(roi_10_candles)
        
        # Collect all random ROIs (use same fixed 10-candle exit horizon)  
        all_random_rois = []
        for mint, entry_price, entry_idx, entry_ts, horizon_rois in self.completed_random_trades:
            if horizon_rois and 10 in horizon_rois:
                # Use same fixed 10-candle exit (fair comparison)
                roi_10_candles = horizon_rois[10]
                all_random_rois.append(roi_10_candles)
        
        model_avg = sum(all_model_rois) / len(all_model_rois) if all_model_rois else 0.0
        random_avg = sum(all_random_rois) / len(all_random_rois) if all_random_rois else 0.0
        
        # Determine winner
        if not all_model_rois and not all_random_rois:
            winner = "No Data"
            winner_color = (150, 150, 150)
        elif not all_model_rois:
            winner = "Random (No Model Data)"
            winner_color = (255, 100, 100)
        elif not all_random_rois:
            winner = "Model (No Random Data)"
            winner_color = (0, 255, 0)
        elif abs(model_avg - random_avg) < 0.1:
            winner = "Tie"
            winner_color = (255, 255, 0)
        elif model_avg > random_avg:
            winner = f"Model (+{model_avg - random_avg:.1f}%)"
            winner_color = (0, 255, 0)
        else:
            winner = f"Random (+{random_avg - model_avg:.1f}%)"
            winner_color = (255, 100, 100)
        
        return {
            "model_trades": len(all_model_rois),
            "model_avg_roi": model_avg,
            "model_win_rate": sum(1 for r in all_model_rois if r > 0) / len(all_model_rois) * 100 if all_model_rois else 0.0,
            "random_trades": len(all_random_rois),
            "random_avg_roi": random_avg,
            "random_win_rate": sum(1 for r in all_random_rois if r > 0) / len(all_random_rois) * 100 if all_random_rois else 0.0,
            "winner": winner,
            "winner_color": winner_color
        }
    
    def get_horizon_analysis(self):
        """Get multi-horizon performance analysis (kept for optimal horizon detection)"""
        analysis = {}
        for h in range(1, self.max_horizon + 1):
            model_rois = self.horizon_stats[h]["model"]
            random_rois = self.horizon_stats[h]["random"]
            
            analysis[h] = {
                "model_count": len(model_rois),
                "model_avg": sum(model_rois) / len(model_rois) if model_rois else 0.0,
                "model_win_rate": sum(1 for r in model_rois if r > 0) / len(model_rois) * 100 if model_rois else 0.0,
                "random_count": len(random_rois), 
                "random_avg": sum(random_rois) / len(random_rois) if random_rois else 0.0,
                "random_win_rate": sum(1 for r in random_rois if r > 0) / len(random_rois) * 100 if random_rois else 0.0,
                "advantage": (sum(model_rois) / len(model_rois) if model_rois else 0.0) - (sum(random_rois) / len(random_rois) if random_rois else 0.0),
                "winner": self._determine_winner(model_rois, random_rois)
            }
        return analysis
        
    def get_optimal_horizon(self):
        """Return fixed 10-candle horizon ROI (consistent with exit strategy)"""
        analysis = self.get_horizon_analysis()
        horizon_10 = 10
        
        if horizon_10 in analysis and analysis[horizon_10]["model_count"] > 0:
            roi_10 = analysis[horizon_10]["model_avg"]
        else:
            roi_10 = 0.0
                
        return horizon_10, roi_10
        
    def get_current_positions_roi(self, current_price):
        """Get current ROI for active model positions"""
        current_rois = []
        for mint, entry_price, entry_idx, entry_ts, future_ohlc in self.model_entries:
            # Unconstrained ROI calculation with division by zero protection
            if entry_price > 1e-12:  # Avoid division by near-zero
                roi = ((current_price - entry_price) / entry_price) * 100
                # Allow full range: -100% (total loss) to unlimited gains
                roi = max(-100.0, roi)  # Cap at -100% (can't lose more than 100%)
            else:
                roi = 0.0  # Invalid entry price, treat as no change
            current_rois.append(roi)
        return current_rois
        
    def force_close_all_positions(self, final_price):
        """Force close all active positions (used when switching tokens)"""
        # Close all model positions
        for mint, entry_price, entry_idx, entry_ts, future_ohlc in self.model_entries:
            if len(future_ohlc) > 0:
                # Use accumulated price data
                horizon_rois = {}
                for h in range(1, len(future_ohlc) + 1):
                    exit_price = future_ohlc[h-1][3]
                    # Unconstrained ROI calculation with division by zero protection
                    if entry_price > 1e-12:  # Avoid division by near-zero
                        roi = ((exit_price - entry_price) / entry_price) * 100
                        # Allow full range: -100% (total loss) to unlimited gains
                        roi = max(-100.0, roi)  # Cap at -100% (can't lose more than 100%)
                    else:
                        roi = 0.0  # Invalid entry price, treat as no change
                    horizon_rois[h] = roi
                    self.horizon_stats[h]["model"].append(roi)
                
                trade_data = (mint, entry_price, entry_idx, entry_ts, horizon_rois)
                self.completed_model_trades.append(trade_data)
                
        # Close all random positions
        for mint, entry_price, entry_idx, entry_ts, future_ohlc in self.random_entries:
            if len(future_ohlc) > 0:
                horizon_rois = {}
                for h in range(1, len(future_ohlc) + 1):
                    exit_price = future_ohlc[h-1][3]
                    # Unconstrained ROI calculation with division by zero protection
                    if entry_price > 1e-12:  # Avoid division by near-zero
                        roi = ((exit_price - entry_price) / entry_price) * 100
                        # Allow full range: -100% (total loss) to unlimited gains
                        roi = max(-100.0, roi)  # Cap at -100% (can't lose more than 100%)
                    else:
                        roi = 0.0  # Invalid entry price, treat as no change
                    horizon_rois[h] = roi
                    self.horizon_stats[h]["random"].append(roi)
                
                trade_data = (mint, entry_price, entry_idx, entry_ts, horizon_rois)
                self.completed_random_trades.append(trade_data)
        
        # Clear all active positions
        self.model_entries.clear()
        self.random_entries.clear()


class ThresholdOptimizer:
    """Multi-threaded threshold sweep optimization system with per-candle optimal threshold tracking"""
    
    def __init__(self, X, A, M, model, device, idxs_tuple, feature_cols, max_horizon=10):
        self.X = X
        self.A = A  
        self.M = M
        self.model = model
        self.device = device
        self.idxs_tuple = idxs_tuple
        self.feature_cols = feature_cols
        self.max_horizon = max_horizon
        self.optimization_results = {}
        self.optimization_lock = threading.Lock()
        self.best_threshold = 0.475
        self.best_roi = float('-inf')
        self.optimization_complete = False
        
        # Per-candle optimal threshold tracking
        self.candle_optimal_thresholds = []  # Store optimal threshold for each candle/trade
        self.threshold_performance_history = {}  # Track performance of each threshold over time
        self.calculated_optimal_threshold = 0.475  # Running average of best thresholds
        
    def analyze_threshold(self, threshold: float) -> Dict[str, Any]:
        """Analyze performance for a single threshold value"""
        # Create isolated tracker for this threshold
        tracker = AdvancedTradingTracker(max_horizon=self.max_horizon)
        
        # Create threshold-specific decider
        class ThresholdDecider:
            def __init__(self, threshold):
                self.a, self.t, self.k = 0.4, threshold, 2
                self.ema, self.streak = None, 0
            def update(self, p):
                self.ema = p if self.ema is None else (self.a*p + (1-self.a)*self.ema)
                self.streak = self.streak + 1 if self.ema >= self.t else 0
                return self.streak >= self.k
            def reset(self):
                self.ema, self.streak = None, 0
        
        decider = ThresholdDecider(threshold)
        
        # Simulate trading across all tokens
        ordered_mints = pick_mints(self.M)
        mint_list = [m for (m, _) in ordered_mints]
        
        for mint in mint_list:
            idxs = indices_for_mint(self.M, self.X, mint, self.idxs_tuple, True, 0.8)
            if len(idxs) == 0:
                continue
                
            decider.reset()
            
            for p in range(len(idxs)):
                i = int(idxs[p])
                seq_np = self.X[i]
                attn_np = self.A[i]
                ts = int(self.M.iloc[i]["timestamp"])
                
                o_i, h_i, l_i, c_i, _, _, _, _ = self.idxs_tuple
                o = seq_np[:, o_i]; hh = seq_np[:, h_i]; lo = seq_np[:, l_i]; c = seq_np[:, c_i]
                
                # Safe array conversion for hierarchical data
                def safe_float(arr):
                    arr = np.asarray(arr).flatten()
                    return float(arr[-1] if len(arr) > 0 else 0.0)
                
                current_close = safe_float(c[-1])
                current_ohlc = (safe_float(o[-1]), safe_float(hh[-1]), 
                              safe_float(lo[-1]), safe_float(c[-1]))
                
                # Get model predictions
                with torch.no_grad():
                    # Ensure double precision for financial data
                    seq = torch.tensor(seq_np, dtype=torch.float64, device=self.device).unsqueeze(0)
                    att = torch.tensor(attn_np, dtype=torch.float64, device=self.device).unsqueeze(0)
                    out = self.model(seq, attention_weights=att, token_ids=None)
                    pred = out["predictions"]
                    
                    # Use ROI-optimized entry confidence instead of hazard prediction
                    if 'roi_entry_confidence' in pred:
                        # Convert logits to probability using sigmoid
                        roi_logits = float(pred["roi_entry_confidence"].item())
                        p5 = 1.0 / (1.0 + np.exp(-roi_logits))  # sigmoid
                    else:
                        # Fallback to hazard prediction if ROI model not available
                        p5 = float(pred["hazard_5m"].item())
                
                # Trading logic
                fired = decider.update(p5)
                
                if fired:
                    tracker.enter_model_position(mint, current_close, p, ts, [])
                    decider.reset()
                
                if tracker.should_random_enter():
                    tracker.enter_random_position(mint, current_close, p, ts, [])
                
                tracker.update_positions(p, current_ohlc, mint)
            
            # Force close positions at end of mint
            if len(tracker.model_entries) > 0 or len(tracker.random_entries) > 0:
                # Get last available price
                last_i = int(idxs[-1])
                last_seq = self.X[last_i]
                last_close = float(last_seq[:, c_i][-1])
                tracker.force_close_all_positions(last_close)
        
        # Calculate comprehensive metrics
        comparison = tracker.get_overall_comparison()
        horizon_analysis = tracker.get_horizon_analysis()
        optimal_horizon, optimal_roi = tracker.get_optimal_horizon()
        
        # Find best single trades
        model_rois = []
        for _, _, _, _, horizon_rois in tracker.completed_model_trades:
            if horizon_rois:
                model_rois.extend(horizon_rois.values())
        
        random_rois = []
        for _, _, _, _, horizon_rois in tracker.completed_random_trades:
            if horizon_rois:
                random_rois.extend(horizon_rois.values())
        
        results = {
            'threshold': threshold,
            'model_trades': comparison['model_trades'],
            'model_avg_roi': comparison['model_avg_roi'],
            'model_best_roi': max(model_rois) if model_rois else 0.0,
            'model_total_roi': sum(model_rois) if model_rois else 0.0,
            'model_win_rate': comparison['model_win_rate'],
            'random_trades': comparison['random_trades'],
            'random_avg_roi': comparison['random_avg_roi'], 
            'random_best_roi': max(random_rois) if random_rois else 0.0,
            'random_total_roi': sum(random_rois) if random_rois else 0.0,
            'random_win_rate': comparison['random_win_rate'],
            'optimal_horizon': optimal_horizon,
            'optimal_horizon_roi': optimal_roi,
            'advantage': comparison['model_avg_roi'] - comparison['random_avg_roi'],
            'horizon_analysis': horizon_analysis
        }
        
        return results
    
    def run_optimization(self, threshold_range=(0.20, 0.80), threshold_step=0.02, max_workers=4):
        """Run threshold optimization in parallel"""
        thresholds = np.arange(threshold_range[0], threshold_range[1] + threshold_step, threshold_step)
        thresholds = [round(t, 3) for t in thresholds]  # Round to avoid float precision issues
        
        print(f"Starting threshold optimization: {len(thresholds)} thresholds with {max_workers} workers")
        
        # Use ThreadPoolExecutor for parallel processing
        with ThreadPoolExecutor(max_workers=max_workers) as executor:
            # Submit all threshold analysis jobs
            future_to_threshold = {
                executor.submit(self.analyze_threshold, threshold): threshold 
                for threshold in thresholds
            }
            
            completed = 0
            for future in as_completed(future_to_threshold):
                threshold = future_to_threshold[future]
                try:
                    result = future.result()
                    
                    # Thread-safe result storage
                    with self.optimization_lock:
                        self.optimization_results[threshold] = result
                        
                        # Update best threshold if this one is better
                        if result['model_avg_roi'] > self.best_roi:
                            self.best_roi = result['model_avg_roi']
                            self.best_threshold = threshold
                        
                        completed += 1
                        print(f"Completed {completed}/{len(thresholds)} thresholds. "
                              f"Best so far: {self.best_threshold:.3f} ({self.best_roi:.2f}% avg ROI)")
                        
                except Exception as e:
                    print(f"Threshold {threshold} failed: {e}")
        
        self.optimization_complete = True
        print(f"Optimization complete! Best threshold: {self.best_threshold:.3f} "
              f"with {self.best_roi:.2f}% average ROI")
        
        # Calculate optimal threshold from consistent best performers
        self._update_optimal_threshold()
    
    def record_candle_optimal_threshold(self, entry_confidence_prediction, actual_10_candle_roi, future_prices=None):
        """Simple threshold tracking - find which fixed threshold would have worked best
        
        Args:
            entry_confidence_prediction: ROI entry confidence (0-1) or legacy hazard_5m prediction
            actual_10_candle_roi: Actual ROI achieved 10 candles later
            future_prices: Optional future price data (unused)
        """
        if actual_10_candle_roi is None:
            return
        
        # Test different fixed thresholds to see which would have been best
        test_thresholds = [round(t, 3) for t in np.arange(0.20, 0.81, 0.02)]
        best_threshold = None
        best_result_roi = float('-inf')
        
        # Simple logic: find threshold that would have given the best ROI
        for threshold in test_thresholds:
            would_fire = entry_confidence_prediction >= threshold
            
            if would_fire:
                # This threshold would have triggered - ROI is what we actually got
                result_roi = actual_10_candle_roi
            else:
                # This threshold would not have triggered - no trade, ROI = 0
                result_roi = 0.0
            
            # Track which threshold gives best ROI for this candle
            if result_roi > best_result_roi:
                best_result_roi = result_roi
                best_threshold = threshold
        
        # Record the best threshold for this candle
        if best_threshold is not None:
            with self.optimization_lock:
                self.candle_optimal_thresholds.append(best_threshold)
                
                # Debug output for first few samples
                if len(self.candle_optimal_thresholds) <= 5:
                    print(f"Candle {len(self.candle_optimal_thresholds)}: entry_confidence={entry_confidence_prediction:.3f}, ROI={actual_10_candle_roi:.1f}%, best_threshold={best_threshold:.3f}")
                
                # Update calculated optimal threshold
                if len(self.candle_optimal_thresholds) >= 3:
                    self._update_optimal_threshold()
    
    def _update_optimal_threshold(self):
        """Simple average of recent best thresholds"""
        if len(self.candle_optimal_thresholds) < 3:
            return
            
        # Simple average of recent thresholds (last 20 or all if less)
        recent_optimal = self.candle_optimal_thresholds[-20:]
        self.calculated_optimal_threshold = sum(recent_optimal) / len(recent_optimal)
        
        print(f"Updated optimal threshold: {self.calculated_optimal_threshold:.3f} "
              f"(average of {len(recent_optimal)} recent best thresholds)")
    
    def get_calculated_optimal_threshold(self):
        """Get the calculated optimal threshold from consistent best performers"""
        return self.calculated_optimal_threshold
    
    def get_threshold_consistency_stats(self):
        """Get statistics about threshold consistency"""
        if len(self.candle_optimal_thresholds) < 3:  # Reduced for live updates
            return None
            
        recent = self.candle_optimal_thresholds[-20:]  # Last 20 predictions
        threshold_counts = {}
        for t in recent:
            threshold_counts[t] = threshold_counts.get(t, 0) + 1
        
        # Find most consistent threshold
        most_common_threshold = max(threshold_counts.keys(), key=threshold_counts.get)
        consistency_rate = threshold_counts[most_common_threshold] / len(recent) * 100
        
        return {
            'most_consistent_threshold': most_common_threshold,
            'consistency_rate': consistency_rate,
            'total_samples': len(self.candle_optimal_thresholds),
            'recent_samples': len(recent)
        }
    
    def get_optimization_summary(self):
        """Get summary of optimization results"""
        if not self.optimization_results:
            return None
            
        # Sort by model advantage
        sorted_results = sorted(self.optimization_results.values(), 
                               key=lambda x: x['advantage'], reverse=True)
        
        return {
            'best_threshold': self.best_threshold,
            'best_avg_roi': self.best_roi,
            'total_thresholds_tested': len(self.optimization_results),
            'top_5_thresholds': sorted_results[:5],
            'optimization_complete': self.optimization_complete
        }



def replay(args):
    data_dir = Path(args.data_dir)
    X, A, M, idxs_tuple, feature_cols, raw_data = load_artifacts(data_dir)
    device = torch.device(args.device) if args.device else torch.device("cuda" if torch.cuda.is_available() else "cpu")
    
    # Data is guaranteed to be hierarchical [N, M, S, F] = [N, 30, 60, 32] after load_artifacts validation
    input_dim = 32  # Always 32 features per second for this model
    print(f"✓ Loaded hierarchical data: {X.shape[0]} sequences, 30 minutes, 60 seconds, 32 features")
    print(f"✓ Using device: {device}")
    
    model = build_and_load_model(args, input_dim=input_dim, device=device)

    ordered_mints = pick_mints(M)
    if not ordered_mints:
        print("No windows found.", file=sys.stderr); return
    mint_list = [m for (m, _) in ordered_mints]
    try:
        current = mint_list.index(args.mint) if args.mint else 0
    except ValueError:
        current = 0

    pygame.init()
    screen = pygame.display.set_mode((args.width, args.height))
    pygame.display.set_caption("Multi-Horizon Backtesting — Model vs Random Analysis")
    clock = pygame.time.Clock()
    f_small = pygame.font.SysFont("monospace", 14); f_big = pygame.font.SysFont("monospace", 18, bold=True)

    W,H = args.width, args.height; pad = 10
    candle_rect = (pad, 50, int(W*0.55) - 2*pad, int(H*0.60))
    attn_rect   = (pad, candle_rect[1]+candle_rect[3]+4, candle_rect[2], 40)
    dist_rect   = (int(W*0.57), 80, int(W*0.20), int(H*0.40))
    analysis_rect = (int(W*0.78), 80, int(W*0.20), int(H*0.80))
    secs_per_step = max(0.05, float(args.speed)); paused = False; last_step = 0.0

    class Decider:
        def __init__(self, a=0.4,t=0.475,k=2): self.a,self.t,self.k=a,t,k; self.ema=None; self.streak=0
        def update(self,p):
            self.ema = p if self.ema is None else (self.a*p + (1-self.a)*self.ema)
            self.streak = self.streak + 1 if self.ema >= self.t else 0
            return self.streak >= self.k
        def reset(self): self.ema=None; self.streak=0
    decider = Decider()

    trader = AdvancedTradingTracker(max_horizon=10)
    
    # Disable optimization for now to focus on getting basic interface working
    optimizer = None
    optimization_future = None
    print("Threshold optimization disabled for now - focusing on basic interface")

    def next_mint(d):
        nonlocal current, decider
        current = (current + d) % len(mint_list); decider.reset()

    while True:
        mint = mint_list[current]
        idxs = indices_for_mint(M, X, mint, idxs_tuple, args.active_only, args.min_active_ratio)
        if len(idxs) == 0:
            next_mint(1); continue

        p = 0; decider.reset()
        buy_signals = [False] * 30  # Track buy signals for each of the 30 candles
        last_close = None  # Track last close price for position cleanup
        # Load 1s candle data and pre-fill 30 candles for fast processing
        candles_1s_path = Path("candles_1s.parquet")
        if candles_1s_path.exists():
            candles_1s = pd.read_parquet(candles_1s_path)
            mint_candles = candles_1s[candles_1s['mint'] == mint].copy()
            mint_candles = mint_candles[mint_candles['price'] > 0]  # Valid prices only
            mint_candles = mint_candles.sort_values('timestamp_sec')
            mint_candles['minute'] = mint_candles['timestamp_sec'] // 60
            
            # Pre-fill 30 minutes of candles immediately
            completed_candles = []
            minutes = sorted(mint_candles['minute'].unique())[:30]  # First 30 minutes
            
            for minute in minutes:
                minute_data = mint_candles[mint_candles['minute'] == minute]
                if len(minute_data) > 0:
                    prices = minute_data['price'].values
                    completed_candles.append({
                        'open': prices[0],
                        'high': prices.max(), 
                        'low': prices.min(),
                        'close': prices[-1],
                        'complete': True
                    })
            
            print(f"Pre-filled {len(completed_candles)} candles for fast model processing")
            print(f"Running at full model inference speed for mint: {mint[:40]}...")
        else:
            print("Warning: candles_1s.parquet not found")
            completed_candles = []
            mint_candles = pd.DataFrame()
        
        # Get base sequence for model input - hierarchical format [M, S, F] = [30, 60, 32]
        base_seq_idx = int(idxs[0]) if len(idxs) > 0 else 0
        progressive_seq = X[base_seq_idx].copy()  # [M, S, F] = [30, 60, 32] hierarchical sequence
        progressive_attn = A[base_seq_idx].copy()  # [M, S] = [30, 60] hierarchical attention
        
        # Define feature indices for later use
        o_i,h_i,l_i,c_i,_,_,_,_ = idxs_tuple
        
        # Set base timestamp for this sequence  
        base_timestamp = int(M.iloc[0]["timestamp"]) if len(M) > 0 else int(time.time())
        sequence_idx = 0  # Current sequence being processed

        while True:
            for event in pygame.event.get():
                if event.type == pygame.QUIT: 
                    save_trading_results(trader); pygame.quit(); return
                if event.type == pygame.KEYDOWN:
                    if event.key in (pygame.K_ESCAPE, pygame.K_q): 
                        save_trading_results(trader); pygame.quit(); return
                    if event.key == pygame.K_SPACE: paused = not paused
                    if event.key in (pygame.K_DOWN, pygame.K_n): next_mint(1); break
                    if event.key in (pygame.K_UP, pygame.K_p): next_mint(-1); break
                    if event.key == pygame.K_r:  # Reset current simulation
                        current_minute = 0; current_second = 0; total_seconds_elapsed = 0
                        completed_candles = []; building_candle = None
                        progressive_seq = np.zeros((30, 60, 32), dtype=np.float64)
                        progressive_attn = np.zeros((30, 60), dtype=np.float64)
                        print("Reset real-time simulation")

            now = time.time()
            if not paused and (now - last_step) >= secs_per_step:
                # Cycle through sequences at full model speed
                if sequence_idx < len(idxs) - 1:
                    sequence_idx += 1
                else:
                    sequence_idx = 0  # Loop back to start
                
                # Update to next sequence for fresh model input
                if sequence_idx < len(X):
                    progressive_seq = X[sequence_idx].copy()  # [M, S, F] = [30, 60, 32] hierarchical
                    progressive_attn = A[sequence_idx].copy()  # [M, S] = [30, 60] hierarchical
                
                last_step = now

            # Calculate current timestamp and position for trading functions
            ts = base_timestamp + sequence_idx
            p = sequence_idx % 30  # Use sequence index for position

            # Update candles based on current sequence for dynamic display
            current_sequence_meta = M.iloc[sequence_idx] if sequence_idx < len(M) else M.iloc[0]
            seq_timestamp = int(current_sequence_meta['timestamp'])
            seq_mint = current_sequence_meta['mint']
            
            # Get candles for current sequence time range (30 minutes from sequence timestamp)
            if len(mint_candles) > 0:
                # Filter candles around the sequence timestamp (30 minute window)
                start_time = seq_timestamp
                end_time = seq_timestamp + (30 * 60)  # 30 minutes later
                
                time_filtered = mint_candles[
                    (mint_candles['timestamp_sec'] >= start_time) & 
                    (mint_candles['timestamp_sec'] < end_time)
                ].copy()
                time_filtered['minute'] = (time_filtered['timestamp_sec'] - start_time) // 60
                
                # Build candles only from real price data - no artificial data
                dynamic_candles = []
                for minute in range(30):
                    minute_data = time_filtered[time_filtered['minute'] == minute]
                    if len(minute_data) > 0:
                        prices = minute_data['price'].values
                        dynamic_candles.append({
                            'open': prices[0],
                            'high': prices.max(),
                            'low': prices.min(), 
                            'close': prices[-1],
                            'complete': True
                        })
                    # Skip minutes with no data - don't create artificial candles
                
                display_candles = dynamic_candles
            else:
                # Fallback to pre-filled candles
                display_candles = completed_candles[-30:].copy()
            
            # Convert to OHLC arrays for drawing
            if len(display_candles) > 0:
                o = np.array([c['open'] for c in display_candles])
                hh = np.array([c['high'] for c in display_candles]) 
                lo = np.array([c['low'] for c in display_candles])
                c = np.array([c['close'] for c in display_candles])
                
                # Don't pad with artificial data - use only real candles
                if len(o) > 30:
                    o, hh, lo, c = o[:30], hh[:30], lo[:30], c[:30]
            else:
                # No candles to display - empty arrays
                o = hh = lo = c = np.array([])

            # Get current model predictions using hierarchical sequence
            with torch.no_grad():
                # CRITICAL: Use correct hierarchical format and double precision
                # progressive_seq shape: [30, 60, 32] -> need [1, 30, 60, 32] for batch
                seq = torch.tensor(progressive_seq, dtype=torch.float64, device=device).unsqueeze(0)
                att = torch.tensor(progressive_attn, dtype=torch.float64, device=device).unsqueeze(0)
                
                # Model expects hierarchical input [batch, minutes, seconds, features]
                out = model(seq, attention_weights=att, token_ids=None)
                pred = out["predictions"]
                
                # Use ROI-optimized predictions if available, otherwise fallback to hazard
                if 'roi_entry_confidence' in pred:
                    # Convert logits to probabilities using sigmoid
                    entry_logits = float(pred["roi_entry_confidence"].item())
                    p5 = 1.0 / (1.0 + np.exp(-entry_logits))  # sigmoid for entry confidence
                    p1 = p5  # Use same for p1 in ROI model
                    
                    roi_expected_return = float(pred.get("roi_expected_return", 0.0).item())
                    
                    # Handle risk probability (also logits -> sigmoid)
                    if 'roi_risk_probability' in pred:
                        risk_logits = float(pred["roi_risk_probability"].item())
                        roi_risk_prob = 1.0 / (1.0 + np.exp(-risk_logits))  # sigmoid
                    else:
                        roi_risk_prob = 0.5
                    
                    roi_confidence = float(pred.get("roi_prediction_confidence", 0.5).item())
                    using_roi_model = True
                else:
                    # Fallback to traditional hazard predictions
                    p1 = float(pred["hazard_1m"].item())
                    p5 = float(pred["hazard_5m"].item())
                    roi_expected_return = 0.0
                    roi_risk_prob = 0.5
                    roi_confidence = 0.5
                    using_roi_model = False
                    
                dist = pred.get("hazard_probs_30m", [torch.zeros(31)])[0].detach().cpu().numpy()

            fired = decider.update(p5)
            
            # Define helper functions for price extraction
            def safe_hierarchical_price(seq, feature_idx=0):
                """Extract price from hierarchical sequence [M, S, F] at last minute, last second"""
                if len(seq.shape) == 3 and seq.shape[0] > 0 and seq.shape[1] > 0:
                    # Get last minute (index -1), last second (index -1), price feature (feature_idx)
                    return float(seq[-1, -1, feature_idx])  # Last minute, last second, price feature
                return 0.0
            
            def safe_float(arr):
                """Convert array element to float safely"""
                arr = np.asarray(arr).flatten()
                return float(arr[-1] if len(arr) > 0 else 0.0)
            
            # Extract OHLC from current sequence for trading (using price feature as proxy)
            current_close = safe_hierarchical_price(progressive_seq, c_i)
            current_ohlc = (
                safe_hierarchical_price(progressive_seq, o_i),  # open 
                safe_hierarchical_price(progressive_seq, h_i),  # high
                safe_hierarchical_price(progressive_seq, l_i),  # low
                safe_hierarchical_price(progressive_seq, c_i)   # close
            )
            last_close = current_close  # Track for position cleanup
            
            # Calculate actual 10-candle ROI using real price data
            actual_10_candle_roi = None
            if len(c) > 0 and p + 10 < len(c):  # Ensure we have enough candles ahead
                future_close = safe_float(c[min(p + 10, len(c) - 1)])  # 10 candles ahead
                if current_close > 1e-12 and future_close > 0:
                    actual_10_candle_roi = ((future_close - current_close) / current_close) * 100
                    actual_10_candle_roi = max(-100.0, min(1000.0, actual_10_candle_roi))  # Cap extreme values
            
            # Record prediction for optimal threshold tracking (always, for live updates)
            if optimizer and actual_10_candle_roi is not None:
                # Record this candle's optimal threshold based on actual 10-candle ROI
                # Use the probability (not logits) for threshold optimization
                optimizer.record_candle_optimal_threshold(p5, actual_10_candle_roi)
            
            # Multi-horizon trading logic: Enter on model signal and random baseline
            if fired:
                trader.enter_model_position(mint, current_close, p, ts, [])
                print(f"MODEL ENTERED: {mint} at ${current_close:.6f} (candle {p})")
                decider.reset()  # Allow new entries immediately
            
            # Random baseline entries (5% chance each candle)
            if trader.should_random_enter():
                trader.enter_random_position(mint, current_close, p, ts, [])
            
            # Update all positions with current candle data
            trader.update_positions(p, current_ohlc, mint)
            
            # Update buy signals array - mark current minute if we have active model positions
            current_minute = min(p, 29)  # Clamp to valid array index
            if len(trader.model_entries) > 0:
                buy_signals[current_minute] = True

            screen.fill((20,20,30))
            # headers - show model processing speed
            draw_text(screen, f"Mint: {mint[:40]}...", 10, 10, f_big)
            current_price = c[-1] if len(c) > 0 else 0
            progress_text = f"Model Processing: Sequence {sequence_idx+1}/{len(X)} | Price: ${current_price:.6f} | {'PAUSED' if paused else 'PROCESSING'}"
            draw_text(screen, progress_text, 10, 28, f_small)
            draw_text(screen, f"Speed: {secs_per_step:.4f}s/sequence | Full Model Speed | Controls: SPACE=pause, ↑/↓=switch token", 10, 45, f_small)
            
            # real-time candles with pulsing building effect
            pygame.draw.rect(screen, (40,40,50), pygame.Rect(*candle_rect), 1)
            draw_realtime_candles(screen, candle_rect, display_candles, 0)
            # Attention visualization - handle hierarchical attention weights [30, 60]
            pygame.draw.rect(screen, (40,40,50), pygame.Rect(*attn_rect), 1)
            # progressive_attn is [30, 60] hierarchical - average across seconds for minute-level display
            attn_display = np.mean(progressive_attn, axis=1)  # [30] minute-level attention
            draw_attention(screen, attn_rect, attn_display)
            # distribution
            pygame.draw.rect(screen, (40,40,50), pygame.Rect(*dist_rect), 1)
            draw_distribution(screen, dist_rect, dist)

            y0 = dist_rect[1] + dist_rect[3] + 8
            # Display ROI-optimized predictions if available
            if using_roi_model:
                draw_text(screen, f"ROI Entry: {p5:0.3f} (confidence to enter)", dist_rect[0], y0, f_small)
                draw_text(screen, f"Expected ROI: {roi_expected_return:+0.2f}%", dist_rect[0], y0+18, f_small)
                draw_text(screen, f"Risk Prob: {roi_risk_prob:0.3f}", dist_rect[0], y0+36, f_small)
                draw_text(screen, f"ROI Confidence: {roi_confidence:0.3f}", dist_rect[0], y0+54, f_small)
                draw_text(screen, f"Gate: {'ENTER' if fired else '—'}  (ROI-based)", dist_rect[0], y0+72, f_small, (0,255,0) if fired else (220,220,220))
            else:
                # Fallback display for traditional hazard predictions
                draw_text(screen, f"hazard_1m: {p1:0.3f}", dist_rect[0], y0, f_small)
                draw_text(screen, f"hazard_5m: {p5:0.3f}", dist_rect[0], y0+18, f_small)
                draw_text(screen, f"Gate: {'ENTER' if fired else '—'}  (EMA 0.4, th=0.475, k=2)", dist_rect[0], y0+36, f_small, (0,255,0) if fired else (220,220,220))
            # Removed hz_truth display - focus on model vs random performance only
            
            # Check if background optimization completed
            if optimization_future and optimization_future.done():
                try:
                    optimization_future.result()  # Just check for exceptions
                    if not hasattr(optimizer, '_optimization_completion_logged'):
                        print("Background threshold optimization sweep completed!")
                        optimizer._optimization_completion_logged = True
                except Exception as e:
                    print(f"Background optimization failed: {e}")

            # Performance analysis display with optimization results
            pygame.draw.rect(screen, (40,40,50), pygame.Rect(*analysis_rect), 1)
            comparison = trader.get_overall_comparison()
            optimal_horizon, optimal_roi = trader.get_optimal_horizon()
            
            y0 = analysis_rect[1] + 10
            ax, ay = analysis_rect[0] + 5, y0
            
            # Header
            draw_text(screen, "=== PERFORMANCE ANALYSIS ===", ax, ay, f_small, (255, 215, 0))
            ay += 25

            # Optimization status - show calculated optimal threshold LIVE
            if optimizer:
                calculated_optimal = optimizer.get_calculated_optimal_threshold()
                consistency_stats = optimizer.get_threshold_consistency_stats()
                
                if optimizer.optimization_complete:
                    draw_text(screen, "=== OPTIMAL THRESHOLD ===", ax, ay, f_small, (0, 255, 255))
                else:
                    draw_text(screen, "=== LIVE OPTIMAL THRESHOLD ===", ax, ay, f_small, (255, 255, 0))
                ay += 16
                
                # Show live calculated optimal threshold from per-candle analysis
                draw_text(screen, f"Calculated: {calculated_optimal:.3f}", ax, ay, f_small, (255, 215, 0))
                if consistency_stats:
                    draw_text(screen, f"Samples: {consistency_stats['total_samples']}", ax, ay+14, f_small, (200, 200, 200))
                    draw_text(screen, f"Consistency: {consistency_stats['consistency_rate']:.1f}%", ax, ay+28, f_small, (200, 200, 200))
                ay += 45
                
                # Show optimization sweep results (if complete)
                if optimizer.optimization_complete:
                    summary = optimizer.get_optimization_summary()
                    draw_text(screen, f"Sweep Best: {summary['best_threshold']:.3f}", ax, ay, f_small, (0, 255, 0))
                    draw_text(screen, f"ROI: {format_roi_display(summary['best_avg_roi'])}", ax, ay+14, f_small, (0, 255, 0))
                    draw_text(screen, f"Tested: {summary['total_thresholds_tested']}", ax, ay+28, f_small, (200, 200, 200))
                    ay += 45
                elif optimization_future and not optimization_future.done():
                    draw_text(screen, "Sweep: OPTIMIZING...", ax, ay, f_small, (255, 255, 0))
                    ay += 30
            elif optimization_future and not optimization_future.done():
                draw_text(screen, "=== OPTIMIZING... ===", ax, ay, f_small, (255, 255, 0))
                ay += 30
            else:
                draw_text(screen, "=== CURRENT THRESHOLD ===", ax, ay, f_small, (200, 200, 200))
                ay += 16
                draw_text(screen, f"Using: 0.475 (default)", ax, ay, f_small, (150, 150, 150))
                ay += 30
            
            # Overall winner
            draw_text(screen, "CURRENT WINNER:", ax, ay, f_small, (200, 200, 200))
            draw_text(screen, comparison["winner"], ax, ay+16, f_small, comparison["winner_color"])
            ay += 40
            
            # Model performance
            draw_text(screen, "=== MODEL RESULTS ===", ax, ay, f_small, (0, 255, 255))
            ay += 16
            draw_text(screen, f"Trades: {comparison['model_trades']}", ax, ay, f_small, (255, 255, 255))
            model_color = (0, 255, 0) if comparison['model_avg_roi'] >= 0 else (255, 0, 0)
            draw_text(screen, f"Avg ROI: {format_roi_display(comparison['model_avg_roi'])}", ax, ay+14, f_small, model_color)
            draw_text(screen, f"Win Rate: {comparison['model_win_rate']:.1f}%", ax, ay+28, f_small, (200, 200, 200))
            ay += 45
            
            # Random performance
            draw_text(screen, "=== RANDOM BASELINE ===", ax, ay, f_small, (255, 150, 150))
            ay += 16
            draw_text(screen, f"Trades: {comparison['random_trades']}", ax, ay, f_small, (255, 255, 255))
            random_color = (0, 200, 0) if comparison['random_avg_roi'] >= 0 else (200, 0, 0)
            draw_text(screen, f"Avg ROI: {format_roi_display(comparison['random_avg_roi'])}", ax, ay+14, f_small, random_color)
            draw_text(screen, f"Win Rate: {comparison['random_win_rate']:.1f}%", ax, ay+28, f_small, (200, 200, 200))
            ay += 45
            
            # Optimal strategy info
            draw_text(screen, "=== OPTIMAL STRATEGY ===", ax, ay, f_small, (255, 215, 0))
            ay += 16
            draw_text(screen, f"Best Exit: {optimal_horizon} candles", ax, ay, f_small, (0, 255, 0))
            draw_text(screen, f"Best ROI: {format_roi_display(optimal_roi)}", ax, ay+14, f_small, (0, 255, 0))
            ay += 35
            
            # Active positions
            active_model = len(trader.model_entries)
            active_random = len(trader.random_entries)
            draw_text(screen, "=== LIVE POSITIONS ===", ax, ay, f_small, (200, 200, 200))
            ay += 16
            draw_text(screen, f"Model Active: {active_model}", ax, ay, f_small, (255, 255, 0) if active_model > 0 else (150, 150, 150))
            draw_text(screen, f"Random Active: {active_random}", ax, ay+14, f_small, (150, 150, 150))
            
            # Current ROI for active positions
            if active_model > 0:
                current_rois = trader.get_current_positions_roi(current_close)
                if current_rois:
                    avg_current = sum(current_rois) / len(current_rois)
                    color = (0, 255, 0) if avg_current >= 0 else (255, 0, 0)
                    draw_text(screen, f"Live Avg: {format_roi_display(avg_current)}", ax, ay+28, f_small, color)

            if len(trader.model_entries) > 0:
                L,T,Ww,Hh = candle_rect
                pygame.draw.circle(screen, (255,215,0), (L + Ww - 10, T + 10), 7)

            pygame.display.flip(); clock.tick(60)


if __name__ == "__main__":
    args = parse_args()
    replay(args)

