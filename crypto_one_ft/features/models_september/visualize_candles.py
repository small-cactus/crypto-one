#!/usr/bin/env python3
"""
Interactive Crypto Candle Data Visualizer
Displays 1-minute candles with technical indicators and pattern attention weights
"""

import pygame
import pandas as pd
import numpy as np
import sys
from datetime import datetime
import math

# Initialize pygame
pygame.init()

# Constants
WINDOW_WIDTH = 1400
WINDOW_HEIGHT = 900
BACKGROUND_COLOR = (20, 20, 30)
TEXT_COLOR = (200, 200, 200)
GREEN = (0, 255, 100)
RED = (255, 50, 50)
BLUE = (100, 150, 255)
YELLOW = (255, 255, 100)
PURPLE = (200, 100, 255)
ORANGE = (255, 150, 50)
WHITE = (255, 255, 255)
GRAY = (128, 128, 128)
DARK_GRAY = (64, 64, 64)

class CandleVisualizer:
    def __init__(self):
        self.screen = pygame.display.set_mode((WINDOW_WIDTH, WINDOW_HEIGHT))
        pygame.display.set_caption("Crypto 1m Candle Data Visualizer")
        self.clock = pygame.time.Clock()
        
        # Fonts
        self.font_small = pygame.font.Font(None, 20)
        self.font_medium = pygame.font.Font(None, 24)
        self.font_large = pygame.font.Font(None, 32)
        
        # Load data
        self.load_data()
        
        # Display state
        self.current_token_idx = 0
        self.current_token = self.tokens[0]
        self.zoom_start = 0
        self.zoom_length = 60  # Show 60 candles (1 hour)
        self.max_zoom_length = 300  # Max 5 hours
        self.min_zoom_length = 20   # Min 20 minutes
        
        # Chart areas
        self.chart_rect = pygame.Rect(50, 50, WINDOW_WIDTH - 100, 400)
        self.indicators_rect = pygame.Rect(50, 470, WINDOW_WIDTH - 100, 200)
        self.attention_rect = pygame.Rect(50, 690, WINDOW_WIDTH - 100, 150)
        
        self.selected_candle = None
        
    def load_data(self):
        """Load candle data"""
        print("Loading candle data...")
        self.candles = pd.read_parquet('candles_1m.parquet')
        
        # Convert timestamp to datetime for easier handling
        self.candles['datetime'] = pd.to_datetime(self.candles['timestamp'], unit='s')
        
        # Get unique tokens
        self.tokens = sorted(self.candles['mint'].unique())
        print(f"Loaded {len(self.candles)} candles from {len(self.tokens)} tokens")
        
        # Cache token data for faster access
        self.token_data = {}
        for token in self.tokens:
            token_candles = self.candles[self.candles['mint'] == token].sort_values('datetime')
            self.token_data[token] = token_candles
    
    def print_token_stats(self):
        """Print detailed statistics for current token"""
        token_data = self.token_data[self.current_token]
        
        print(f"\n=== TOKEN {self.current_token_idx}: {self.current_token[:12]}... ===")
        print(f"Total candles: {len(token_data)}")
        
        # Time analysis
        time_span_hours = (token_data['datetime'].max() - token_data['datetime'].min()).total_seconds() / 3600
        print(f"Time span: {time_span_hours:.1f} hours")
        
        # Price analysis
        price_mean = token_data['close'].mean()
        price_std = token_data['close'].std()
        price_cv = price_std / price_mean if price_mean > 0 else 0
        price_range = (token_data['high'].max() - token_data['low'].min()) / price_mean if price_mean > 0 else 0
        
        print(f"Price: μ={price_mean:.6e}, σ={price_std:.6e}, CV={price_cv:.4f}")
        print(f"Price range: {price_range:.4f} ({price_range*100:.1f}%)")
        
        # Volume analysis
        volume_total = token_data['volume'].sum()
        volume_mean = token_data['volume'].mean()
        active_candles = (token_data['volume'] > 0).sum()
        zero_volume_candles = (token_data['volume'] == 0).sum()
        
        print(f"Volume: total={volume_total:.2f}, mean={volume_mean:.4f}")
        print(f"Active candles: {active_candles}/{len(token_data)} ({active_candles/len(token_data)*100:.1f}%)")
        print(f"Zero volume candles: {zero_volume_candles}/{len(token_data)} ({zero_volume_candles/len(token_data)*100:.1f}%)")
        
        # Trading activity
        buyers_total = token_data['buyers_total'].sum()
        sellers_total = token_data['sellers_total'].sum()
        trades_total = token_data['trade_count'].sum()
        
        print(f"Trading: buyers={buyers_total}, sellers={sellers_total}, trades={trades_total}")
        
        # Buy/sell ratio
        buy_sell_ratio = buyers_total / (sellers_total + 1) if sellers_total > 0 else (buyers_total + 1)
        print(f"Buy/sell ratio: {buy_sell_ratio:.2f}")
        
        # Liquidity analysis
        liquidity_mean = token_data['liquidity'].mean()
        liquidity_std = token_data['liquidity'].std()
        
        print(f"Liquidity: μ={liquidity_mean:.2f}, σ={liquidity_std:.2f}")
        
        # Data quality indicators
        print(f"DATA QUALITY INDICATORS:")
        print(f"  - Consistent trading: {'YES' if active_candles/len(token_data) > 0.5 else 'NO'} ({active_candles/len(token_data)*100:.1f}% active)")
        print(f"  - Reasonable prices: {'YES' if price_mean > 1e-06 else 'NO'} (μ={price_mean:.2e})")
        print(f"  - Balanced trading: {'YES' if 0.5 < buy_sell_ratio < 2.0 else 'NO'} (ratio={buy_sell_ratio:.2f})")
        print(f"  - Good liquidity: {'YES' if liquidity_mean > 100 else 'NO'} ({liquidity_mean:.0f} SOL)")
        
        # Pattern indicators
        if 'rsi14' in token_data.columns:
            rsi_valid = token_data['rsi14'].notna().sum()
            print(f"  - Technical indicators: {rsi_valid}/{len(token_data)} valid RSI values")
            
        if 'combined_attention_weight' in token_data.columns:
            attention_mean = token_data['combined_attention_weight'].mean()
            print(f"  - Pattern attention: μ={attention_mean:.3f}")
            
        print(f"Controls: LEFT/RIGHT=navigate, A/D=pan, W/S=zoom, R=reset, ESC=quit")
    
    def get_current_data(self):
        """Get current token data in zoom window"""
        token_data = self.token_data[self.current_token]
        
        # Apply zoom window
        end_idx = min(self.zoom_start + self.zoom_length, len(token_data))
        start_idx = max(0, self.zoom_start)
        
        return token_data.iloc[start_idx:end_idx].copy()
    
    def draw_candlestick_chart(self, data):
        """Draw the main candlestick chart"""
        if len(data) == 0:
            return
            
        # Chart background
        pygame.draw.rect(self.screen, DARK_GRAY, self.chart_rect)
        pygame.draw.rect(self.screen, GRAY, self.chart_rect, 2)
        
        # Price range
        price_high = data['high'].max()
        price_low = data['low'].min()
        price_range = price_high - price_low
        
        if price_range == 0:
            price_range = price_high * 0.01  # 1% range if no movement
        
        # Volume range
        volume_max = data['volume'].max()
        
        # Draw grid lines
        for i in range(5):
            y = self.chart_rect.top + (i * self.chart_rect.height // 4)
            pygame.draw.line(self.screen, (40, 40, 40), 
                           (self.chart_rect.left, y), (self.chart_rect.right, y))
            
            # Price labels
            price = price_high - (i * price_range / 4)
            label = self.font_small.render(f"${price:.8f}", True, TEXT_COLOR)
            self.screen.blit(label, (self.chart_rect.left - 90, y - 10))
        
        # Draw candles
        candle_width = max(2, self.chart_rect.width // len(data) - 1)
        
        for i, (idx, candle) in enumerate(data.iterrows()):
            x = self.chart_rect.left + (i * self.chart_rect.width // len(data))
            
            # Normalize prices to chart height
            open_y = self.chart_rect.top + ((price_high - candle['open']) / price_range * self.chart_rect.height)
            close_y = self.chart_rect.top + ((price_high - candle['close']) / price_range * self.chart_rect.height)
            high_y = self.chart_rect.top + ((price_high - candle['high']) / price_range * self.chart_rect.height)
            low_y = self.chart_rect.top + ((price_high - candle['low']) / price_range * self.chart_rect.height)
            
            # Candle color
            is_green = candle['close'] >= candle['open']
            color = GREEN if is_green else RED
            
            # Draw wick
            pygame.draw.line(self.screen, color, (x + candle_width//2, high_y), (x + candle_width//2, low_y), 1)
            
            # Draw body
            body_top = min(open_y, close_y)
            body_bottom = max(open_y, close_y)
            body_height = max(1, body_bottom - body_top)
            
            if is_green:
                pygame.draw.rect(self.screen, color, (x, body_top, candle_width, body_height))
            else:
                pygame.draw.rect(self.screen, color, (x, body_top, candle_width, body_height))
                
            # Volume bar (bottom 20% of chart)
            if volume_max > 0:
                volume_height = (candle['volume'] / volume_max) * 80  # 80 pixels max
                volume_y = self.chart_rect.bottom - volume_height
                pygame.draw.rect(self.screen, (color[0]//3, color[1]//3, color[2]//3), 
                               (x, volume_y, candle_width, volume_height))
                
            # Check mouse hover
            mouse_pos = pygame.mouse.get_pos()
            if (x <= mouse_pos[0] <= x + candle_width and 
                self.chart_rect.top <= mouse_pos[1] <= self.chart_rect.bottom):
                self.selected_candle = candle
                # Highlight candle
                pygame.draw.rect(self.screen, WHITE, (x-1, self.chart_rect.top, candle_width+2, self.chart_rect.height), 1)
    
    def draw_indicators(self, data):
        """Draw technical indicators"""
        if len(data) == 0:
            return
            
        # Indicators background
        pygame.draw.rect(self.screen, DARK_GRAY, self.indicators_rect)
        pygame.draw.rect(self.screen, GRAY, self.indicators_rect, 2)
        
        # Split into 3 sections
        section_height = self.indicators_rect.height // 3
        
        # RSI (0-100)
        rsi_rect = pygame.Rect(self.indicators_rect.left, self.indicators_rect.top, 
                              self.indicators_rect.width, section_height)
        self.draw_line_chart(data, 'rsi14', rsi_rect, YELLOW, 0, 100, "RSI")
        
        # MACD 
        macd_rect = pygame.Rect(self.indicators_rect.left, self.indicators_rect.top + section_height, 
                               self.indicators_rect.width, section_height)
        self.draw_line_chart(data, 'macd_hist', macd_rect, BLUE, None, None, "MACD Hist")
        
        # Buy/Sell Ratio
        ratio_rect = pygame.Rect(self.indicators_rect.left, self.indicators_rect.top + 2*section_height, 
                                self.indicators_rect.width, section_height)
        self.draw_line_chart(data, 'buy_sell_ratio', ratio_rect, PURPLE, None, None, "Buy/Sell Ratio")
    
    def draw_line_chart(self, data, column, rect, color, min_val=None, max_val=None, title=""):
        """Draw a line chart for an indicator"""
        if column not in data.columns or len(data) == 0:
            return
            
        values = data[column].dropna()
        if len(values) == 0:
            return
            
        # Value range
        if min_val is None:
            min_val = values.min()
        if max_val is None:
            max_val = values.max()
            
        val_range = max_val - min_val
        if val_range == 0:
            val_range = 1
        
        # Draw background
        pygame.draw.rect(self.screen, (30, 30, 40), rect)
        pygame.draw.rect(self.screen, GRAY, rect, 1)
        
        # Title
        title_surface = self.font_small.render(title, True, TEXT_COLOR)
        self.screen.blit(title_surface, (rect.left + 5, rect.top + 2))
        
        # Draw line
        points = []
        for i, (idx, row) in enumerate(data.iterrows()):
            if pd.notna(row[column]):
                x = rect.left + (i * rect.width // len(data))
                y = rect.bottom - ((row[column] - min_val) / val_range * rect.height)
                points.append((x, y))
        
        if len(points) > 1:
            pygame.draw.lines(self.screen, color, False, points, 2)
            
        # Value labels
        label_min = self.font_small.render(f"{min_val:.3f}", True, TEXT_COLOR)
        label_max = self.font_small.render(f"{max_val:.3f}", True, TEXT_COLOR)
        self.screen.blit(label_min, (rect.right - 60, rect.bottom - 15))
        self.screen.blit(label_max, (rect.right - 60, rect.top + 2))
    
    def draw_attention_weights(self, data):
        """Draw pattern attention weights"""
        if len(data) == 0:
            return
            
        # Attention background
        pygame.draw.rect(self.screen, DARK_GRAY, self.attention_rect)
        pygame.draw.rect(self.screen, GRAY, self.attention_rect, 2)
        
        # Title
        title = self.font_medium.render("Pattern Attention Weights", True, TEXT_COLOR)
        self.screen.blit(title, (self.attention_rect.left + 5, self.attention_rect.top + 5))
        
        # Combined attention weight
        if 'combined_attention_weight' in data.columns:
            attention_values = data['combined_attention_weight'].fillna(0.1)
            max_attention = attention_values.max()
            
            bar_width = max(2, self.attention_rect.width // len(data))
            
            for i, (idx, row) in enumerate(data.iterrows()):
                x = self.attention_rect.left + (i * self.attention_rect.width // len(data))
                
                # Attention bar height (normalized 0-1)
                attention = row['combined_attention_weight'] if pd.notna(row['combined_attention_weight']) else 0.1
                bar_height = (attention / max_attention) * (self.attention_rect.height - 30)
                bar_y = self.attention_rect.bottom - bar_height
                
                # Color intensity based on attention
                intensity = min(255, int(attention * 255))
                bar_color = (intensity, intensity // 2, 255 - intensity)
                
                pygame.draw.rect(self.screen, bar_color, (x, bar_y, bar_width, bar_height))
    
    def draw_info_panel(self):
        """Draw information panel"""
        info_y = 20
        
        # Token info
        token_short = self.current_token[:12] + "..." if len(self.current_token) > 15 else self.current_token
        token_info = f"Token {self.current_token_idx + 1}/{len(self.tokens)}: {token_short}"
        token_surface = self.font_medium.render(token_info, True, TEXT_COLOR)
        self.screen.blit(token_surface, (WINDOW_WIDTH - 400, info_y))
        
        # Zoom info
        current_data = self.get_current_data()
        if len(current_data) > 0:
            start_time = current_data.iloc[0]['datetime'].strftime('%H:%M:%S')
            end_time = current_data.iloc[-1]['datetime'].strftime('%H:%M:%S')
            zoom_info = f"Time: {start_time} - {end_time} ({len(current_data)} candles)"
            zoom_surface = self.font_small.render(zoom_info, True, TEXT_COLOR)
            self.screen.blit(zoom_surface, (WINDOW_WIDTH - 400, info_y + 25))
        
        # Selected candle info
        if self.selected_candle is not None:
            candle = self.selected_candle
            info_lines = [
                f"Time: {pd.to_datetime(candle['timestamp'], unit='s').strftime('%H:%M:%S')}",
                f"OHLC: {candle['open']:.8f} | {candle['high']:.8f} | {candle['low']:.8f} | {candle['close']:.8f}",
                f"Volume: {candle['volume']:.2f}",
                f"Change: {candle['price_change_pct']:.2f}%",
                f"RSI: {candle['rsi14']:.1f}" if pd.notna(candle['rsi14']) else "RSI: N/A",
                f"Attention: {candle['combined_attention_weight']:.3f}" if pd.notna(candle['combined_attention_weight']) else "Attention: N/A"
            ]
            
            for i, line in enumerate(info_lines):
                line_surface = self.font_small.render(line, True, WHITE)
                self.screen.blit(line_surface, (WINDOW_WIDTH - 400, info_y + 50 + i * 20))
        
        # Controls
        controls = [
            "← → : Switch tokens",
            "A D : Pan left/right", 
            "W S : Zoom in/out",
            "R   : Reset zoom",
            "ESC : Exit"
        ]
        
        control_start_y = WINDOW_HEIGHT - 120
        for i, control in enumerate(controls):
            control_surface = self.font_small.render(control, True, TEXT_COLOR)
            self.screen.blit(control_surface, (20, control_start_y + i * 20))
    
    def handle_events(self):
        """Handle pygame events"""
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                return False
                
            elif event.type == pygame.KEYDOWN:
                if event.key == pygame.K_ESCAPE:
                    return False
                    
                elif event.key == pygame.K_LEFT:
                    # Previous token
                    self.current_token_idx = (self.current_token_idx - 1) % len(self.tokens)
                    self.current_token = self.tokens[self.current_token_idx]
                    self.zoom_start = 0
                    self.print_token_stats()
                    
                elif event.key == pygame.K_RIGHT:
                    # Next token  
                    self.current_token_idx = (self.current_token_idx + 1) % len(self.tokens)
                    self.current_token = self.tokens[self.current_token_idx]
                    self.zoom_start = 0
                    self.print_token_stats()
                    
                elif event.key == pygame.K_a:
                    # Pan left
                    self.zoom_start = max(0, self.zoom_start - 10)
                    
                elif event.key == pygame.K_d:
                    # Pan right
                    token_data = self.token_data[self.current_token]
                    max_start = max(0, len(token_data) - self.zoom_length)
                    self.zoom_start = min(max_start, self.zoom_start + 10)
                    
                elif event.key == pygame.K_w:
                    # Zoom in
                    if self.zoom_length > self.min_zoom_length:
                        old_center = self.zoom_start + self.zoom_length // 2
                        self.zoom_length = max(self.min_zoom_length, self.zoom_length - 10)
                        self.zoom_start = max(0, old_center - self.zoom_length // 2)
                        
                elif event.key == pygame.K_s:
                    # Zoom out
                    if self.zoom_length < self.max_zoom_length:
                        old_center = self.zoom_start + self.zoom_length // 2
                        self.zoom_length = min(self.max_zoom_length, self.zoom_length + 10)
                        token_data = self.token_data[self.current_token]
                        max_start = max(0, len(token_data) - self.zoom_length)
                        self.zoom_start = min(max_start, max(0, old_center - self.zoom_length // 2))
                        
                elif event.key == pygame.K_r:
                    # Reset zoom
                    self.zoom_start = 0
                    self.zoom_length = 60
                    
        return True
    
    def run(self):
        """Main visualization loop"""
        # Print initial token stats
        self.print_token_stats()
        
        running = True
        
        while running:
            running = self.handle_events()
            
            # Clear screen
            self.screen.fill(BACKGROUND_COLOR)
            
            # Get current data
            current_data = self.get_current_data()
            
            # Draw components
            if len(current_data) > 0:
                self.draw_candlestick_chart(current_data)
                self.draw_indicators(current_data)
                self.draw_attention_weights(current_data)
            else:
                # No data message
                no_data_text = self.font_large.render("No data available for this token", True, TEXT_COLOR)
                text_rect = no_data_text.get_rect(center=(WINDOW_WIDTH//2, WINDOW_HEIGHT//2))
                self.screen.blit(no_data_text, text_rect)
            
            self.draw_info_panel()
            
            # Update display
            pygame.display.flip()
            self.clock.tick(30)  # 30 FPS
        
        pygame.quit()
        sys.exit()

def main():
    """Main function"""
    try:
        visualizer = CandleVisualizer()
        visualizer.run()
    except Exception as e:
        print(f"Error: {e}")
        print("Make sure you have the candles_1m.parquet file in the current directory")
        print("Run the feature_builder.py script first to generate the data")
        sys.exit(1)

if __name__ == "__main__":
    main()