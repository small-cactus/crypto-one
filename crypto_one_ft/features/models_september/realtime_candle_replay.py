#!/usr/bin/env python3
"""
Real-time candle building visualization from 1-second data.
Builds each 1-minute candle progressively as 60 seconds pass,
just like real crypto markets.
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
    ap.add_argument("--speed", type=float, default=0.1, help="Seconds per tick")
    ap.add_argument("--width", type=int, default=1400)
    ap.add_argument("--height", type=int, default=800)
    return ap.parse_args()

def load_1s_data():
    """Load raw 1-second data for real-time candle building"""
    print("Loading 1-second data...")
    
    # Try to load aligned data first (with valid price data), fallback to original
    try:
        X = np.load("sequence_features_1s_aligned.npy")      # [N, M, S, F] - M minutes, S seconds, F features
        A = np.load("attention_weights_1s_aligned.npy")      # [N, M, S] 
        M = pd.read_parquet("sequence_metadata_1s_aligned.parquet")
        print("Loaded aligned data (with valid price filtering)")
    except FileNotFoundError:
        X = np.load("sequence_features_1s.npy")      # [N, M, S, F] - M minutes, S seconds, F features
        A = np.load("attention_weights_1s.npy")      # [N, M, S] 
        M = pd.read_parquet("sequence_metadata_1s.parquet")
        print("Loaded original data (may include invalid price sequences)")
    
    # Load raw 1s candle data for price visualization
    candles_1s = pd.read_parquet("candles_1s.parquet")
    
    print(f"Loaded 1s data: X{X.shape}, A{A.shape}")
    print(f"Metadata: {len(M)} sequences")
    print(f"1s candles: {len(candles_1s)} rows")
    
    return X, A, M, candles_1s

def load_model():
    """Load the trained model"""
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model = create_model(
        input_dim=32,  # Features per second (matches checkpoint)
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

class RealtimeCandleBuilder:
    """Builds candles in real-time from 1-second data"""
    
    def __init__(self, mint, candles_1s_df):
        self.mint = mint
        self.candles_1s = candles_1s_df[candles_1s_df['mint'] == mint].copy()
        self.candles_1s = self.candles_1s.sort_values('timestamp_sec')
        self.candles_1s = self.candles_1s[self.candles_1s['price'] > 0]  # Valid prices only
        
        print(f"[CandleBuilder] Mint: {mint[:40]}...")
        print(f"[CandleBuilder] Found {len(self.candles_1s)} valid price rows")
        
        # Check if we have any valid data
        self.has_data = len(self.candles_1s) > 0
        
        if self.has_data:
            # Group by minute
            self.candles_1s['minute'] = self.candles_1s['timestamp_sec'] // 60
            self.minutes = sorted(self.candles_1s['minute'].unique())
            print(f"[CandleBuilder] Found {len(self.minutes)} minutes of data")
        else:
            self.minutes = []
            print(f"[CandleBuilder] WARNING: No valid price data for this mint!")
        
        # Current state
        self.current_minute_idx = 0
        self.current_second = 0
        self.completed_candles = []
        self.building_candle = None
        
    def get_minute_data(self, minute_idx):
        """Get 1-second data for a specific minute"""
        if minute_idx >= len(self.minutes):
            return None
        minute = self.minutes[minute_idx]
        return self.candles_1s[self.candles_1s['minute'] == minute]
    
    def tick(self):
        """Process one second of data"""
        if not self.has_data:
            return False  # No data for this mint
            
        minute_data = self.get_minute_data(self.current_minute_idx)
        if minute_data is None:
            return False  # No more data
        
        # Get seconds data for this minute
        second_prices = minute_data['price'].values
        
        if self.current_second < len(second_prices):
            price = second_prices[self.current_second]
            
            # Start new candle or update existing
            if self.building_candle is None:
                self.building_candle = {
                    'open': price,
                    'high': price,
                    'low': price,
                    'close': price,
                    'second': 0,
                    'complete': False
                }
            else:
                # Update the building candle
                self.building_candle['high'] = max(self.building_candle['high'], price)
                self.building_candle['low'] = min(self.building_candle['low'], price)
                self.building_candle['close'] = price
                self.building_candle['second'] = self.current_second
        
        self.current_second += 1
        
        # Check if minute is complete
        if self.current_second >= 60 or self.current_second >= len(second_prices):
            if self.building_candle:
                self.building_candle['complete'] = True
                self.completed_candles.append(self.building_candle.copy())
            self.building_candle = None
            self.current_second = 0
            self.current_minute_idx += 1
        
        return True
    
    def get_display_candles(self, max_candles=30):
        """Get candles to display (completed + building)"""
        display = self.completed_candles[-max_candles:].copy()
        if self.building_candle:
            display.append(self.building_candle)
        return display

def draw_text(surface, text, x, y, font, color=(255,255,255)):
    img = font.render(text, True, color)
    surface.blit(img, (x, y))

def draw_realtime_candles(surface, rect, candles, current_second=0):
    """Draw candles including the one being built in real-time"""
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

def main():
    args = parse_args()
    
    # Load data and model
    print("Loading 1-second data...")
    X, A, M, candles_1s = load_1s_data()
    
    print("Loading model...")
    model, device = load_model()
    
    # Initialize pygame
    pygame.init()
    screen = pygame.display.set_mode((args.width, args.height))
    pygame.display.set_caption("Real-time Candle Building - 1s → 1m")
    clock = pygame.time.Clock()
    font = pygame.font.SysFont("monospace", 14)
    
    # UI layout
    candle_rect = (20, 80, args.width - 300, 400)
    info_rect = (args.width - 280, 80, 260, 400)
    
    # Find first sequence with valid price data
    current_sequence = 0
    candle_builder = None
    
    print("\nSearching for sequences with valid price data...")
    for i in range(len(M)):
        seq_metadata = M.iloc[i]
        mint = seq_metadata['mint']
        test_builder = RealtimeCandleBuilder(mint, candles_1s)
        if test_builder.has_data:
            current_sequence = i
            candle_builder = test_builder
            print(f"Found valid sequence at index {i}")
            break
    
    if candle_builder is None:
        print("ERROR: No sequences with valid price data found!")
        pygame.quit()
        return
    
    # Timing
    last_tick = time.time()
    total_seconds = 0
    paused = False
    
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
                elif event.key == pygame.K_LEFT:
                    # Find previous sequence with valid data
                    for i in range(current_sequence - 1, -1, -1):
                        seq_metadata = M.iloc[i]
                        mint = seq_metadata['mint']
                        test_builder = RealtimeCandleBuilder(mint, candles_1s)
                        if test_builder.has_data:
                            current_sequence = i
                            candle_builder = test_builder
                            total_seconds = 0
                            print(f"Switched to sequence {i}")
                            break
                elif event.key == pygame.K_RIGHT:
                    # Find next sequence with valid data
                    for i in range(current_sequence + 1, len(M)):
                        seq_metadata = M.iloc[i]
                        mint = seq_metadata['mint']
                        test_builder = RealtimeCandleBuilder(mint, candles_1s)
                        if test_builder.has_data:
                            current_sequence = i
                            candle_builder = test_builder
                            total_seconds = 0
                            print(f"Switched to sequence {i}")
                            break
                elif event.key == pygame.K_r:
                    # Reset current sequence
                    seq_metadata = M.iloc[current_sequence]
                    mint = seq_metadata['mint']
                    candle_builder = RealtimeCandleBuilder(mint, candles_1s)
                    total_seconds = 0
                    print(f"Reset sequence {current_sequence}")
        
        # Process tick
        if not paused and time.time() - last_tick > args.speed:
            if candle_builder.tick():
                total_seconds += 1
                last_tick = time.time()
        
        # Clear screen
        screen.fill((20, 20, 30))
        
        # Get current sequence data for model
        seq_features = X[current_sequence]  # [M, S, F] - proper hierarchical format!
        seq_attention = A[current_sequence]  # [M, S]
        
        # Get model predictions with proper 1s hierarchical input
        try:
            with torch.no_grad():
                # Model expects [batch, minutes, seconds, features]
                seq_tensor = torch.tensor(seq_features, dtype=torch.float64, device=device).unsqueeze(0)
                att_tensor = torch.tensor(seq_attention, dtype=torch.float64, device=device).unsqueeze(0)
                
                # Run model on hierarchical 1s data
                output = model(seq_tensor, attention_weights=att_tensor, token_ids=None)
                predictions = output['predictions']
                
                # Extract predictions
                entry_prob = torch.sigmoid(predictions.get('roi_entry_confidence', torch.tensor(0.5))).item()
                expected_roi = predictions.get('roi_expected_return', torch.tensor(0.0)).item()
                risk_prob = torch.sigmoid(predictions.get('roi_risk_probability', torch.tensor(0.5))).item()
                
        except Exception as e:
            print(f"Model prediction failed: {e}")
            entry_prob = 0.5
            expected_roi = 0.0
            risk_prob = 0.5
        
        # Draw real-time candles
        pygame.draw.rect(screen, (40, 40, 50), pygame.Rect(*candle_rect), 1)
        display_candles = candle_builder.get_display_candles()
        draw_realtime_candles(screen, candle_rect, display_candles, total_seconds)
        
        # Draw info panel
        pygame.draw.rect(screen, (40, 40, 50), pygame.Rect(*info_rect), 1)
        
        y = info_rect[1] + 10
        x = info_rect[0] + 10
        
        # Header
        draw_text(screen, f"Sequence {current_sequence + 1}/{len(M)}", 10, 10, font)
        draw_text(screen, f"{'PAUSED' if paused else 'PLAYING'} | Speed: {args.speed:.2f}s/tick", 10, 30, font)
        draw_text(screen, f"Controls: ←/→ nav, SPACE pause, R reset, ESC quit", 10, 50, font)
        
        # Real-time info
        draw_text(screen, "=== REAL-TIME BUILD ===", x, y, font, (0, 255, 255))
        y += 20
        
        current_minute = candle_builder.current_minute_idx + 1
        current_second = candle_builder.current_second
        draw_text(screen, f"Minute: {current_minute}", x, y, font)
        y += 16
        draw_text(screen, f"Second: {current_second}/60", x, y, font)
        y += 16
        draw_text(screen, f"Candles built: {len(candle_builder.completed_candles)}", x, y, font)
        y += 16
        
        if candle_builder.building_candle:
            bc = candle_builder.building_candle
            change = ((bc['close'] / bc['open']) - 1) * 100 if bc['open'] > 0 else 0
            color = (0, 255, 0) if change >= 0 else (255, 100, 100)
            draw_text(screen, f"Building: {change:+.2f}%", x, y, font, color)
        y += 30
        
        # Token info
        draw_text(screen, "=== TOKEN INFO ===", x, y, font, (0, 255, 255))
        y += 20
        
        seq_metadata = M.iloc[current_sequence]
        mint = seq_metadata['mint']
        mint_str = mint[:20] + "..." if len(mint) > 20 else mint
        draw_text(screen, f"Token: {mint_str}", x, y, font)
        y += 16
        draw_text(screen, f"Has data: {'Yes' if candle_builder.has_data else 'No'}", x, y, font)
        y += 30
        
        # Model predictions (using proper 1s hierarchical data)
        draw_text(screen, "=== MODEL (1s data) ===", x, y, font, (255, 215, 0))
        y += 20
        
        entry_color = (0, 255, 0) if entry_prob > 0.6 else (255, 255, 0) if entry_prob > 0.4 else (255, 100, 100)
        draw_text(screen, f"Entry: {entry_prob:.3f}", x, y, font, entry_color)
        y += 16
        
        roi_color = (0, 255, 0) if expected_roi > 0 else (255, 100, 100)
        draw_text(screen, f"ROI: {expected_roi:+.2f}%", x, y, font, roi_color)
        y += 16
        
        risk_color = (255, 100, 100) if risk_prob > 0.6 else (255, 255, 0) if risk_prob > 0.4 else (0, 255, 0)
        draw_text(screen, f"Risk: {risk_prob:.3f}", x, y, font, risk_color)
        y += 30
        
        # Trading signal
        if entry_prob > 0.6 and expected_roi > 1.0:
            draw_text(screen, "🟢 BUY SIGNAL", x, y, font, (0, 255, 0))
        elif entry_prob > 0.5 and expected_roi > 0:
            draw_text(screen, "🟡 WEAK BUY", x, y, font, (255, 255, 0))
        else:
            draw_text(screen, "🔴 NO SIGNAL", x, y, font, (255, 100, 100))
        
        pygame.display.flip()
        clock.tick(60)
    
    pygame.quit()

if __name__ == "__main__":
    main()