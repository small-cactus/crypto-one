#!/usr/bin/env python3
"""
Simple replay script using clean extracted model data.
Uses model_features.npy, model_candles.parquet for visualization.
"""

import pygame
import numpy as np
import pandas as pd
import torch
from pathlib import Path
import time
import argparse
from transformer_model import create_model

def parse_args():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", type=str, default="best_model.pt")
    ap.add_argument("--speed", type=float, default=1.0)
    ap.add_argument("--width", type=int, default=1400)
    ap.add_argument("--height", type=int, default=800)
    return ap.parse_args()

def load_clean_data():
    """Load clean extracted model data"""
    X = np.load("model_features.npy")      # [N, M, S, F] hierarchical
    A = np.load("model_attention.npy")     # [N, M, S] attention
    M = pd.read_parquet("model_metadata.parquet")
    C = pd.read_parquet("model_candles.parquet")  # OHLCV candles
    
    print(f"Loaded clean data: X{X.shape}, A{A.shape}")
    print(f"Metadata: {len(M)} sequences, Candles: {len(C)} OHLCV candles")
    return X, A, M, C

def load_model():
    """Load the trained model"""
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model = create_model(
        input_dim=32,  # Features per second (match checkpoint)
        hidden_dim=64,
        num_layers=4, 
        num_heads=4,
        num_groups=64,
        hazard_horizon=30,
        roi_horizon=10,
        use_checkpointing=True,
        max_minutes=30,
        seconds_per_minute=60
    ).to(device)
    
    # Load checkpoint
    state = torch.load("best_model.pt", map_location=device)
    model.load_state_dict(state)
    model.eval()
    
    print(f"Model loaded on {device}")
    return model, device

def get_sequence_candles(candles_df, metadata_row):
    """Get candles for a specific sequence using mint address"""
    mint = metadata_row['mint']
    seq_candles = candles_df[candles_df['mint'] == mint]
    if len(seq_candles) == 0:
        return None
    return seq_candles.sort_values('timestamp')

def draw_text(surface, text, x, y, font, color=(255,255,255)):
    img = font.render(text, True, color)
    surface.blit(img, (x, y))

def draw_ohlc_candles(surface, rect, candles_df):
    """Draw OHLC candles using clean candle data"""
    if candles_df is None or len(candles_df) == 0:
        return
    
    left, top, width, height = rect
    N = len(candles_df)
    
    # Get price range
    low_min = candles_df['low'].min()
    high_max = candles_df['high'].max()
    
    if high_max <= low_min:
        return
        
    price_range = high_max - low_min
    pad = 0.02 * price_range
    px_min, px_max = low_min - pad, high_max + pad
    
    def y_coord(price):
        return int(top + (px_max - price) / (px_max - px_min) * height)
    
    dx = max(2, width // N)
    
    for i, (_, candle) in enumerate(candles_df.iterrows()):
        x = left + i * dx + dx // 2
        
        # Draw wick (high-low line)
        pygame.draw.line(surface, (200, 200, 200), 
                        (x, y_coord(candle['high'])), 
                        (x, y_coord(candle['low'])), 1)
        
        # Draw body (open-close rectangle)
        y_open = y_coord(candle['open'])
        y_close = y_coord(candle['close'])
        y_top = min(y_open, y_close)
        body_height = max(1, abs(y_close - y_open))
        
        # Green for up, red for down
        color = (0, 200, 0) if candle['close'] >= candle['open'] else (200, 0, 0)
        
        pygame.draw.rect(surface, color, 
                        pygame.Rect(x - dx//3, y_top, max(1, 2*dx//3), body_height))

def main():
    args = parse_args()
    
    # Load data and model
    print("Loading clean extracted data...")
    X, A, M, C = load_clean_data()
    
    print("Loading model...")
    model, device = load_model()
    
    # Initialize pygame
    pygame.init()
    screen = pygame.display.set_mode((args.width, args.height))
    pygame.display.set_caption("Simple Model Replay - Clean Data")
    clock = pygame.time.Clock()
    font = pygame.font.SysFont("monospace", 14)
    
    # UI layout
    candle_rect = (20, 80, args.width - 300, 400)
    info_rect = (args.width - 280, 80, 260, 400)
    
    current_sequence = 0
    paused = False
    last_update = time.time()
    
    running = True
    while running:
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                running = False
            elif event.type == pygame.KEYDOWN:
                if event.key == pygame.K_ESCAPE:
                    running = False
                elif event.key == pygame.K_SPACE:
                    paused = not paused
                elif event.key == pygame.K_LEFT and current_sequence > 0:
                    current_sequence -= 1
                elif event.key == pygame.K_RIGHT and current_sequence < len(M) - 1:
                    current_sequence += 1
        
        # Auto-advance sequences
        if not paused and time.time() - last_update > args.speed:
            current_sequence = (current_sequence + 1) % len(M)
            last_update = time.time()
        
        # Clear screen
        screen.fill((20, 20, 30))
        
        # Get current sequence data
        seq_metadata = M.iloc[current_sequence]
        seq_features = X[current_sequence]  # [M, S, F]
        seq_attention = A[current_sequence]  # [M, S]
        
        # Get candles for this sequence
        seq_candles = get_sequence_candles(C, seq_metadata)
        
        # Get model predictions
        try:
            with torch.no_grad():
                # Prepare model input - pad features from 30 to 32 to match checkpoint
                if seq_features.shape[-1] == 30:
                    # Pad last dimension from 30 to 32
                    padding = np.zeros((*seq_features.shape[:-1], 2))
                    seq_features_padded = np.concatenate([seq_features, padding], axis=-1)
                else:
                    seq_features_padded = seq_features
                    
                seq_tensor = torch.tensor(seq_features_padded, dtype=torch.float64, device=device).unsqueeze(0)
                att_tensor = torch.tensor(seq_attention, dtype=torch.float64, device=device).unsqueeze(0)
                
                # Run model
                output = model(seq_tensor, attention_weights=att_tensor, token_ids=None)
                predictions = output['predictions']
                
                # Extract ROI predictions
                roi_entry = predictions.get('roi_entry_confidence', torch.tensor(0.5))
                roi_expected = predictions.get('roi_expected_return', torch.tensor(0.0))
                roi_risk = predictions.get('roi_risk_probability', torch.tensor(0.5))
                
                # Convert logits to probabilities if needed
                if 'roi_entry_confidence' in predictions:
                    entry_prob = torch.sigmoid(roi_entry).item()
                    risk_prob = torch.sigmoid(roi_risk).item()
                else:
                    entry_prob = roi_entry.item()
                    risk_prob = roi_risk.item()
                    
                expected_roi = roi_expected.item()
                
        except Exception as e:
            print(f"Model prediction failed: {e}")
            entry_prob = 0.5
            expected_roi = 0.0
            risk_prob = 0.5
        
        # Draw candles
        pygame.draw.rect(screen, (40, 40, 50), pygame.Rect(*candle_rect), 1)
        draw_ohlc_candles(screen, candle_rect, seq_candles)
        
        # Draw info panel
        pygame.draw.rect(screen, (40, 40, 50), pygame.Rect(*info_rect), 1)
        
        y = info_rect[1] + 10
        x = info_rect[0] + 10
        
        # Header
        draw_text(screen, f"Sequence {current_sequence + 1}/{len(M)}", 10, 10, font)
        draw_text(screen, f"{'PAUSED' if paused else 'PLAYING'} | Speed: {args.speed:.2f}s", 10, 30, font)
        draw_text(screen, f"Controls: ←/→ navigate, SPACE pause, ESC quit", 10, 50, font)
        
        # Sequence info
        draw_text(screen, "=== SEQUENCE INFO ===", x, y, font, (0, 255, 255))
        y += 20
        
        mint = seq_metadata.get('mint', b'Unknown')
        mint_str = mint.decode('utf-8') if isinstance(mint, bytes) else str(mint)
        mint_display = mint_str[:20] + "..." if len(mint_str) > 20 else mint_str
        draw_text(screen, f"Token: {mint_display}", x, y, font)
        y += 16
        
        timestamp = seq_metadata.get('timestamp', 0)
        draw_text(screen, f"Time: {pd.to_datetime(timestamp, unit='s')}", x, y, font)
        y += 16
        
        draw_text(screen, f"Minutes: {seq_features.shape[0]}", x, y, font)
        y += 16
        
        draw_text(screen, f"Features: {seq_features.shape[2]}", x, y, font)
        y += 30
        
        # Model predictions
        draw_text(screen, "=== MODEL PREDICTIONS ===", x, y, font, (255, 215, 0))
        y += 20
        
        entry_color = (0, 255, 0) if entry_prob > 0.6 else (255, 255, 0) if entry_prob > 0.4 else (255, 100, 100)
        draw_text(screen, f"Entry Confidence: {entry_prob:.3f}", x, y, font, entry_color)
        y += 16
        
        roi_color = (0, 255, 0) if expected_roi > 0 else (255, 100, 100)
        draw_text(screen, f"Expected ROI: {expected_roi:+.2f}%", x, y, font, roi_color)
        y += 16
        
        risk_color = (255, 100, 100) if risk_prob > 0.6 else (255, 255, 0) if risk_prob > 0.4 else (0, 255, 0)
        draw_text(screen, f"Risk Probability: {risk_prob:.3f}", x, y, font, risk_color)
        y += 30
        
        # Actual returns (if available)
        draw_text(screen, "=== ACTUAL RETURNS ===", x, y, font, (150, 150, 255))
        y += 20
        
        for col in ['return_1m', 'return_5m', 'return_10m']:
            if col in seq_metadata:
                ret_val = seq_metadata[col]
                ret_color = (0, 200, 0) if ret_val > 0 else (200, 0, 0)
                draw_text(screen, f"{col}: {ret_val:+.2f}%", x, y, font, ret_color)
                y += 16
        
        # Show recommendation
        y += 10
        if entry_prob > 0.6 and expected_roi > 1.0:
            draw_text(screen, "🟢 STRONG BUY SIGNAL", x, y, font, (0, 255, 0))
        elif entry_prob > 0.5 and expected_roi > 0:
            draw_text(screen, "🟡 WEAK BUY SIGNAL", x, y, font, (255, 255, 0))
        else:
            draw_text(screen, "🔴 NO BUY SIGNAL", x, y, font, (255, 100, 100))
        
        pygame.display.flip()
        clock.tick(60)
    
    pygame.quit()

if __name__ == "__main__":
    main()