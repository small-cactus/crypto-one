#!/usr/bin/env python3
"""
Basic Visualization Tools for Hierarchical 1-Second Pattern Recognition

This module provides visualization capabilities for analyzing the hierarchical 
transformer's pattern recognition performance with the [N, 30_minutes, 60_seconds, 5_features] 
data structure using only matplotlib and seaborn.

Key Features:
- Hierarchical attention heatmaps (within-minute + across-minute)
- Feature learning and embedding visualizations
- Token grouping behavior analysis
- Pattern recognition performance metrics

Data Structure:
- Input: [batch, 30_minutes, 60_seconds, 5_features]
- Features: [price, volume_rate, trade_intensity, buy_sell_imbalance, liquidity]
- Hierarchical attention: within-minute (60x60) + across-minute (30x30)
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path
import torch
import torch.nn.functional as F
from sklearn.manifold import TSNE
from sklearn.decomposition import PCA
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
import warnings
warnings.filterwarnings('ignore')

# Set style for consistent visualization
plt.style.use('seaborn-v0_8')
sns.set_palette("husl")

class HierarchicalVisualizationToolsBasic:
    """
    Basic visualization suite for hierarchical transformer pattern recognition
    """
    
    def __init__(self, model=None, device='cuda', output_dir='visualizations'):
        """
        Initialize visualization tools
        
        Args:
            model: Trained hierarchical transformer model
            device: PyTorch device for inference
            output_dir: Directory to save visualization outputs
        """
        self.model = model
        self.device = torch.device(device if torch.cuda.is_available() else 'cpu')
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(exist_ok=True)
        
        # Create subdirectories for organized output
        (self.output_dir / 'attention_maps').mkdir(exist_ok=True)
        (self.output_dir / 'feature_analysis').mkdir(exist_ok=True)
        (self.output_dir / 'pattern_recognition').mkdir(exist_ok=True)
        (self.output_dir / 'performance_metrics').mkdir(exist_ok=True)
        
        # Feature names for the 5 features per second
        self.feature_names = [
            'price', 'volume_rate', 'trade_intensity', 
            'buy_sell_imbalance', 'liquidity'
        ]
        
        # Color scheme for consistent visualization
        self.colors = {
            'price': '#FF6B6B',
            'volume_rate': '#4ECDC4', 
            'trade_intensity': '#45B7D1',
            'buy_sell_imbalance': '#96CEB4',
            'liquidity': '#FFEAA7',
            'attention': '#DDA0DD',
            'prediction': '#FFA07A'
        }
        
        print(f"✓ Basic visualization tools initialized")
        print(f"  Output directory: {self.output_dir}")
        print(f"  Model loaded: {'Yes' if model else 'No'}")
        print(f"  Device: {self.device}")

    # ==================== ATTENTION VISUALIZATION ====================
    
    def visualize_hierarchical_attention(self, X, attention_weights, sample_idx=0, 
                                       save_plots=True):
        """
        Create comprehensive hierarchical attention visualizations
        
        Args:
            X: Input sequences [N, 30, 60, 5]
            attention_weights: Attention weights [N, 30, 60] 
            sample_idx: Index of sample to visualize
            save_plots: Whether to save static plots
        """
        print(f"\n=== Hierarchical Attention Visualization ===")
        
        # Extract sample data
        sample_data = X[sample_idx]  # [30, 60, 5]
        sample_attention = attention_weights[sample_idx]  # [30, 60]
        
        # 1. Within-Minute Attention Heatmaps (60x60 for each minute)
        self._visualize_within_minute_attention(sample_data, sample_attention, save_plots)
        
        # 2. Across-Minute Attention Patterns (30x30 minute correlations)
        self._visualize_across_minute_attention(sample_data, sample_attention, save_plots)
        
        # 3. Combined Hierarchical Attention Overview
        self._visualize_combined_hierarchical_attention(sample_data, sample_attention, save_plots)
        
        # 4. Attention Flow Analysis (temporal dynamics)
        self._visualize_attention_flow(sample_data, sample_attention, save_plots)
        
        print(f"✓ Hierarchical attention visualizations complete")
        
    def _visualize_within_minute_attention(self, data, attention, save_plots):
        """Visualize within-minute attention patterns (60 seconds focus)"""
        
        # Select interesting minutes for visualization (high attention variance)
        minute_variances = np.var(attention, axis=1)
        top_minutes = np.argsort(minute_variances)[-6:]  # Top 6 most dynamic minutes
        
        if save_plots:
            fig, axes = plt.subplots(2, 3, figsize=(18, 12))
            fig.suptitle('Within-Minute Attention Patterns (60 Seconds)', fontsize=16, fontweight='bold')
            
            for i, minute_idx in enumerate(top_minutes):
                ax = axes[i//3, i%3]
                
                # Create correlation matrix for 60 seconds within this minute
                minute_data = data[minute_idx]  # [60, 5]
                minute_attention = attention[minute_idx]  # [60]
                
                # Compute second-to-second correlations weighted by attention
                correlations = np.corrcoef(minute_data.T @ np.diag(minute_attention))
                
                # Create heatmap
                im = ax.imshow(correlations, cmap='RdYlBu_r', aspect='auto', vmin=-1, vmax=1)
                ax.set_title(f'Minute {minute_idx+1}\n(Variance: {minute_variances[minute_idx]:.3f})', 
                           fontweight='bold')
                ax.set_xlabel('Feature Index')
                ax.set_ylabel('Feature Index')
                ax.set_xticks(range(5))
                ax.set_yticks(range(5))
                ax.set_xticklabels(self.feature_names, rotation=45, ha='right')
                ax.set_yticklabels(self.feature_names)
                
                # Add correlation values as text
                for row in range(5):
                    for col in range(5):
                        text = ax.text(col, row, f'{correlations[row, col]:.2f}',
                                     ha="center", va="center", color="black", fontweight='bold')
            
            plt.tight_layout()
            plt.savefig(self.output_dir / 'attention_maps' / 'within_minute_attention.png', 
                       dpi=300, bbox_inches='tight')
            plt.close()
    
    def _visualize_across_minute_attention(self, data, attention, save_plots):
        """Visualize across-minute attention patterns (30 minutes correlation)"""
        
        # Compute minute-level representations (average features per minute)
        minute_summaries = np.mean(data, axis=1)  # [30, 5] - average each minute
        minute_attention_scores = np.mean(attention, axis=1)  # [30] - average attention per minute
        
        # Compute minute-to-minute correlations
        minute_correlations = np.corrcoef(minute_summaries)  # [30, 30]
        
        if save_plots:
            fig, ((ax1, ax2), (ax3, ax4)) = plt.subplots(2, 2, figsize=(16, 12))
            fig.suptitle('Across-Minute Attention Patterns (30 Minutes)', fontsize=16, fontweight='bold')
            
            # 1. Minute-to-minute correlation heatmap
            im1 = ax1.imshow(minute_correlations, cmap='RdYlBu_r', aspect='auto')
            ax1.set_title('Minute-to-Minute Correlations', fontweight='bold')
            ax1.set_xlabel('Minute Index')
            ax1.set_ylabel('Minute Index')
            plt.colorbar(im1, ax=ax1, label='Correlation')
            
            # 2. Attention evolution over 30 minutes
            minutes = np.arange(30) + 1
            ax2.plot(minutes, minute_attention_scores, 'o-', linewidth=2, markersize=6,
                    color=self.colors['attention'])
            ax2.set_title('Attention Score Evolution', fontweight='bold')
            ax2.set_xlabel('Minute')
            ax2.set_ylabel('Average Attention Score')
            ax2.grid(True, alpha=0.3)
            
            # 3. Feature importance per minute (stacked area)
            feature_importance = np.abs(minute_summaries).T  # [5, 30]
            feature_importance_norm = feature_importance / np.sum(feature_importance, axis=0, keepdims=True)
            
            ax3.stackplot(minutes, *feature_importance_norm, 
                         labels=self.feature_names, alpha=0.7)
            ax3.set_title('Feature Importance Evolution', fontweight='bold')
            ax3.set_xlabel('Minute')
            ax3.set_ylabel('Normalized Feature Importance')
            ax3.legend(loc='upper right', bbox_to_anchor=(1.15, 1))
            
            # 4. Attention-weighted feature correlation
            weighted_features = minute_summaries.T * minute_attention_scores  # Weight by attention
            feature_correlations = np.corrcoef(weighted_features)
            
            im4 = ax4.imshow(feature_correlations, cmap='RdYlBu_r', aspect='auto', vmin=-1, vmax=1)
            ax4.set_title('Attention-Weighted Feature Correlations', fontweight='bold')
            ax4.set_xticks(range(5))
            ax4.set_yticks(range(5))
            ax4.set_xticklabels(self.feature_names, rotation=45, ha='right')
            ax4.set_yticklabels(self.feature_names)
            plt.colorbar(im4, ax=ax4, label='Correlation')
            
            # Add correlation values as text
            for row in range(5):
                for col in range(5):
                    ax4.text(col, row, f'{feature_correlations[row, col]:.2f}',
                           ha="center", va="center", color="black", fontweight='bold')
            
            plt.tight_layout()
            plt.savefig(self.output_dir / 'attention_maps' / 'across_minute_attention.png',
                       dpi=300, bbox_inches='tight')
            plt.close()
    
    def _visualize_combined_hierarchical_attention(self, data, attention, save_plots):
        """Visualize combined hierarchical attention overview"""
        
        if save_plots:
            fig = plt.figure(figsize=(20, 16))
            gs = fig.add_gridspec(4, 4, hspace=0.3, wspace=0.3)
            
            # Main combined heatmap (flatten hierarchical structure)
            ax_main = fig.add_subplot(gs[0:2, 0:3])
            flattened_attention = attention.reshape(30*60)  # [1800] - flatten to sequence
            attention_2d = flattened_attention.reshape(30, 60)  # Reshape for visualization
            
            im = ax_main.imshow(attention_2d, cmap='viridis', aspect='auto')
            ax_main.set_title('Hierarchical Attention Overview\n(30 Minutes × 60 Seconds)', 
                            fontsize=14, fontweight='bold')
            ax_main.set_xlabel('Seconds within Minute')
            ax_main.set_ylabel('Minute Index')
            
            # Add minute markers
            for i in range(0, 30, 5):
                ax_main.axhline(y=i-0.5, color='white', linewidth=1, alpha=0.7)
            
            plt.colorbar(im, ax=ax_main, label='Attention Score')
            
            # Minute-level attention summary
            ax_minute = fig.add_subplot(gs[0:2, 3])
            minute_avg_attention = np.mean(attention, axis=1)
            ax_minute.barh(range(30), minute_avg_attention, color=self.colors['attention'], alpha=0.7)
            ax_minute.set_title('Minute\nSummary', fontweight='bold')
            ax_minute.set_xlabel('Avg Attention')
            ax_minute.set_ylabel('Minute')
            ax_minute.invert_yaxis()
            
            # Second-level attention summary
            ax_second = fig.add_subplot(gs[2, 0:3])
            second_avg_attention = np.mean(attention, axis=0)
            ax_second.bar(range(60), second_avg_attention, color=self.colors['attention'], alpha=0.7)
            ax_second.set_title('Second-Level Attention Summary', fontweight='bold')
            ax_second.set_xlabel('Second within Minute')
            ax_second.set_ylabel('Avg Attention')
            
            # Attention statistics
            ax_stats = fig.add_subplot(gs[2:4, 3])
            stats_text = f"""
            Attention Statistics:
            
            Total Timesteps: {30*60}
            Minutes: 30
            Seconds per Minute: 60
            
            Overall Stats:
            Mean: {np.mean(attention):.4f}
            Std:  {np.std(attention):.4f}
            Min:  {np.min(attention):.4f}
            Max:  {np.max(attention):.4f}
            
            Minute-Level:
            Best Minute: {np.argmax(minute_avg_attention)+1}
            Worst Minute: {np.argmin(minute_avg_attention)+1}
            
            Second-Level:
            Best Second: {np.argmax(second_avg_attention)+1}
            Worst Second: {np.argmin(second_avg_attention)+1}
            """
            ax_stats.text(0.05, 0.95, stats_text, transform=ax_stats.transAxes,
                         fontsize=10, verticalalignment='top', fontfamily='monospace')
            ax_stats.axis('off')
            
            # Feature-attention correlation
            ax_corr = fig.add_subplot(gs[3, 0:3])
            
            # Compute correlation between features and attention for each timestep
            flattened_data = data.reshape(30*60, 5)  # [1800, 5]
            feature_attention_corr = []
            
            for i, feature_name in enumerate(self.feature_names):
                corr = np.corrcoef(flattened_data[:, i], flattened_attention)[0, 1]
                feature_attention_corr.append(corr)
            
            bars = ax_corr.bar(self.feature_names, feature_attention_corr, 
                              color=[self.colors[f] for f in self.feature_names], alpha=0.7)
            ax_corr.set_title('Feature-Attention Correlations', fontweight='bold')
            ax_corr.set_ylabel('Correlation with Attention')
            ax_corr.tick_params(axis='x', rotation=45)
            ax_corr.grid(True, alpha=0.3)
            
            # Add value labels on bars
            for bar, corr in zip(bars, feature_attention_corr):
                height = bar.get_height()
                ax_corr.text(bar.get_x() + bar.get_width()/2., height,
                           f'{corr:.3f}', ha='center', va='bottom', fontweight='bold')
            
            plt.savefig(self.output_dir / 'attention_maps' / 'hierarchical_attention_overview.png',
                       dpi=300, bbox_inches='tight')
            plt.close()
    
    def _visualize_attention_flow(self, data, attention, save_plots):
        """Visualize temporal dynamics of attention flow"""
        
        if save_plots:
            fig, axes = plt.subplots(3, 2, figsize=(16, 12))
            fig.suptitle('Attention Flow Analysis', fontsize=16, fontweight='bold')
            
            # 1. Attention evolution over time (smoothed)
            flattened_attention = attention.reshape(-1)
            time_steps = np.arange(len(flattened_attention))
            
            # Apply simple moving average smoothing
            window_size = 60  # 1 minute
            smoothed_attention = np.convolve(flattened_attention, np.ones(window_size)/window_size, mode='same')
            
            axes[0, 0].plot(time_steps, flattened_attention, alpha=0.3, color='gray', label='Raw')
            axes[0, 0].plot(time_steps, smoothed_attention, linewidth=2, 
                          color=self.colors['attention'], label='Smoothed')
            axes[0, 0].set_title('Attention Evolution Over Time', fontweight='bold')
            axes[0, 0].set_xlabel('Timestep (seconds)')
            axes[0, 0].set_ylabel('Attention Score')
            axes[0, 0].legend()
            axes[0, 0].grid(True, alpha=0.3)
            
            # 2. Attention gradient (rate of change)
            attention_gradient = np.gradient(smoothed_attention)
            axes[0, 1].plot(time_steps[1:], attention_gradient[1:], color='red', linewidth=2)
            axes[0, 1].set_title('Attention Gradient (Rate of Change)', fontweight='bold')
            axes[0, 1].set_xlabel('Timestep')
            axes[0, 1].set_ylabel('Attention Gradient')
            axes[0, 1].grid(True, alpha=0.3)
            axes[0, 1].axhline(y=0, color='black', linestyle='--', alpha=0.5)
            
            # 3. Attention distribution per minute
            minute_distributions = [attention[minute] for minute in range(30)]
            
            bp = axes[1, 0].boxplot(minute_distributions, showfliers=False, patch_artist=True)
            for patch in bp['boxes']:
                patch.set_facecolor(self.colors['attention'])
                patch.set_alpha(0.7)
            axes[1, 0].set_title('Attention Distribution per Minute', fontweight='bold')
            axes[1, 0].set_xlabel('Minute')
            axes[1, 0].set_ylabel('Attention Score')
            
            # 4. Attention peaks detection (simple peak finding)
            # Find local maxima
            peaks = []
            for i in range(1, len(smoothed_attention)-1):
                if (smoothed_attention[i] > smoothed_attention[i-1] and 
                    smoothed_attention[i] > smoothed_attention[i+1] and
                    smoothed_attention[i] > np.mean(smoothed_attention)):
                    peaks.append(i)
            
            axes[1, 1].plot(time_steps, smoothed_attention, color=self.colors['attention'], linewidth=2)
            axes[1, 1].scatter(peaks, smoothed_attention[peaks], color='red', s=50, zorder=5)
            axes[1, 1].set_title(f'Attention Peaks Detection ({len(peaks)} peaks)', fontweight='bold')
            axes[1, 1].set_xlabel('Timestep')
            axes[1, 1].set_ylabel('Attention Score')
            axes[1, 1].grid(True, alpha=0.3)
            
            # 5. Attention autocorrelation (simplified)
            max_lag = 300  # 5 minutes
            autocorrs = []
            for lag in range(max_lag):
                if lag == 0:
                    autocorrs.append(1.0)
                else:
                    valid_indices = range(lag, len(smoothed_attention))
                    if len(valid_indices) > 10:
                        autocorr = np.corrcoef(
                            smoothed_attention[:-lag], 
                            smoothed_attention[lag:]
                        )[0, 1]
                        autocorrs.append(autocorr if not np.isnan(autocorr) else 0)
                    else:
                        autocorrs.append(0)
            
            lags = np.arange(len(autocorrs))
            axes[2, 0].plot(lags, autocorrs, color='purple', linewidth=2)
            axes[2, 0].set_title('Attention Autocorrelation', fontweight='bold')
            axes[2, 0].set_xlabel('Lag (timesteps)')
            axes[2, 0].set_ylabel('Autocorrelation')
            axes[2, 0].grid(True, alpha=0.3)
            axes[2, 0].axhline(y=0, color='black', linestyle='--', alpha=0.5)
            
            # 6. Attention-feature interaction heatmap
            flattened_data = data.reshape(-1, 5)
            interaction_matrix = np.zeros((5, 30))  # Features vs Minutes
            
            for minute in range(30):
                minute_data = data[minute].reshape(-1, 5)  # [60, 5]
                minute_attn = attention[minute]  # [60]
                
                for feature in range(5):
                    # Weighted correlation between feature and attention in this minute
                    if np.std(minute_data[:, feature]) > 1e-8:
                        interaction_matrix[feature, minute] = np.corrcoef(
                            minute_data[:, feature], minute_attn
                        )[0, 1]
                    else:
                        interaction_matrix[feature, minute] = 0
            
            im = axes[2, 1].imshow(interaction_matrix, cmap='RdBu_r', aspect='auto', vmin=-1, vmax=1)
            axes[2, 1].set_title('Feature-Attention Interaction Matrix', fontweight='bold')
            axes[2, 1].set_xlabel('Minute')
            axes[2, 1].set_ylabel('Feature')
            axes[2, 1].set_yticks(range(5))
            axes[2, 1].set_yticklabels(self.feature_names)
            plt.colorbar(im, ax=axes[2, 1], label='Correlation')
            
            plt.tight_layout()
            plt.savefig(self.output_dir / 'attention_maps' / 'attention_flow_analysis.png',
                       dpi=300, bbox_inches='tight')
            plt.close()

    # ==================== FEATURE LEARNING VISUALIZATION ====================
    
    def visualize_feature_learning(self, X, sample_indices=None, save_plots=True):
        """
        Visualize how the encoder transforms and learns from raw features
        
        Args:
            X: Input sequences [N, 30, 60, 5]
            sample_indices: Specific samples to analyze (default: random selection)
            save_plots: Whether to save static plots
        """
        print(f"\n=== Feature Learning Visualization ===")
        
        if sample_indices is None:
            sample_indices = np.random.choice(len(X), min(100, len(X)), replace=False)
        
        # 1. Raw feature distributions and transformations
        self._visualize_raw_feature_distributions(X, sample_indices, save_plots)
        
        # 2. Feature interaction patterns
        self._visualize_feature_interactions(X, sample_indices, save_plots)
        
        print(f"✓ Feature learning visualizations complete")
    
    def _visualize_raw_feature_distributions(self, X, sample_indices, save_plots):
        """Analyze raw feature distributions and preprocessing effects"""
        
        # Extract samples
        samples = X[sample_indices]  # [N_samples, 30, 60, 5]
        
        if save_plots:
            fig, axes = plt.subplots(2, 3, figsize=(18, 12))
            fig.suptitle('Raw Feature Analysis', fontsize=16, fontweight='bold')
            
            # Feature distributions
            for i, feature_name in enumerate(self.feature_names):
                row, col = divmod(i, 3)
                ax = axes[row, col]
                
                # Flatten feature across all samples, minutes, and seconds
                feature_data = samples[:, :, :, i].flatten()
                
                # Remove extreme outliers for better visualization
                q1, q99 = np.percentile(feature_data, [1, 99])
                feature_data_clean = feature_data[(feature_data >= q1) & (feature_data <= q99)]
                
                # Create histogram with stats
                ax.hist(feature_data_clean, bins=50, alpha=0.7, color=self.colors[feature_name],
                       density=True, edgecolor='black', linewidth=0.5)
                
                # Add statistics
                mean_val = np.mean(feature_data_clean)
                std_val = np.std(feature_data_clean)
                ax.axvline(mean_val, color='red', linestyle='--', linewidth=2, label=f'Mean: {mean_val:.3f}')
                ax.axvline(mean_val + std_val, color='orange', linestyle='--', alpha=0.7, 
                          label=f'±1σ: {std_val:.3f}')
                ax.axvline(mean_val - std_val, color='orange', linestyle='--', alpha=0.7)
                
                ax.set_title(f'{feature_name.replace("_", " ").title()}', fontweight='bold')
                ax.set_xlabel('Value')
                ax.set_ylabel('Density')
                ax.legend()
                ax.grid(True, alpha=0.3)
            
            # Remove empty subplot
            if len(self.feature_names) == 5:
                axes[1, 2].axis('off')
            
            plt.tight_layout()
            plt.savefig(self.output_dir / 'feature_analysis' / 'raw_feature_distributions.png',
                       dpi=300, bbox_inches='tight')
            plt.close()
            
            # Feature correlation matrix
            fig, ax = plt.subplots(figsize=(10, 8))
            
            # Flatten all features for correlation analysis
            flattened_features = samples.reshape(-1, 5)  # [N*30*60, 5]
            
            # Subsample for computational efficiency
            if len(flattened_features) > 10000:
                subsample_idx = np.random.choice(len(flattened_features), 10000, replace=False)
                flattened_features = flattened_features[subsample_idx]
            
            correlation_matrix = np.corrcoef(flattened_features.T)
            
            im = ax.imshow(correlation_matrix, cmap='RdBu_r', vmin=-1, vmax=1)
            ax.set_title('Feature Correlation Matrix', fontsize=14, fontweight='bold')
            ax.set_xticks(range(5))
            ax.set_yticks(range(5))
            ax.set_xticklabels(self.feature_names, rotation=45, ha='right')
            ax.set_yticklabels(self.feature_names)
            
            # Add correlation values
            for i in range(5):
                for j in range(5):
                    ax.text(j, i, f'{correlation_matrix[i, j]:.2f}',
                           ha="center", va="center", color="black", fontweight='bold')
            
            plt.colorbar(im, ax=ax, label='Correlation')
            plt.tight_layout()
            plt.savefig(self.output_dir / 'feature_analysis' / 'feature_correlation_matrix.png',
                       dpi=300, bbox_inches='tight')
            plt.close()
    
    def _visualize_feature_interactions(self, X, sample_indices, save_plots):
        """Analyze feature interaction patterns and dependencies"""
        
        samples = X[sample_indices]
        
        if save_plots:
            fig, axes = plt.subplots(2, 2, figsize=(16, 12))
            fig.suptitle('Feature Interaction Analysis', fontsize=16, fontweight='bold')
            
            # Pairwise feature correlations over time
            ax1 = axes[0, 0]
            
            # Compute rolling correlations between price and volume
            price_data = samples[:, :, :, 0].flatten()  # Price
            volume_data = samples[:, :, :, 1].flatten()  # Volume rate
            
            # Subsample for rolling window
            window_size = 300  # 5 minutes
            rolling_corrs = []
            for i in range(window_size, len(price_data), 60):  # Every minute
                if i + window_size < len(price_data):
                    window_price = price_data[i-window_size:i]
                    window_volume = volume_data[i-window_size:i]
                    if np.std(window_price) > 1e-8 and np.std(window_volume) > 1e-8:
                        corr = np.corrcoef(window_price, window_volume)[0, 1]
                        rolling_corrs.append(corr)
                    else:
                        rolling_corrs.append(0)
            
            ax1.plot(rolling_corrs, color='blue', linewidth=2)
            ax1.set_title('Price-Volume Rolling Correlation', fontweight='bold')
            ax1.set_xlabel('Time Window (minutes)')
            ax1.set_ylabel('Correlation')
            ax1.grid(True, alpha=0.3)
            ax1.axhline(y=0, color='black', linestyle='--', alpha=0.5)
            
            # Feature interaction strength over different time horizons
            ax2 = axes[0, 1]
            
            horizons = [60, 300, 900, 1800]  # 1min, 5min, 15min, 30min
            feature_pairs = [(0, 1), (0, 2), (1, 4), (2, 3)]  # Interesting pairs
            pair_names = ['Price-Volume', 'Price-Intensity', 'Volume-Liquidity', 'Intensity-Imbalance']
            
            for pair_idx, (i, j) in enumerate(feature_pairs):
                correlations_by_horizon = []
                for horizon in horizons:
                    # Compute correlation at this time horizon
                    time_steps = min(horizon, samples.shape[1] * samples.shape[2])
                    feature_i = samples[:, :, :time_steps//60, i].flatten()
                    feature_j = samples[:, :, :time_steps//60, j].flatten()
                    if np.std(feature_i) > 1e-8 and np.std(feature_j) > 1e-8:
                        corr = np.corrcoef(feature_i, feature_j)[0, 1]
                    else:
                        corr = 0
                    correlations_by_horizon.append(corr)
                
                ax2.plot([f'{h//60}m' for h in horizons], correlations_by_horizon, 
                        'o-', label=pair_names[pair_idx], linewidth=2, markersize=6)
            
            ax2.set_title('Feature Correlations by Time Horizon', fontweight='bold')
            ax2.set_xlabel('Time Horizon')
            ax2.set_ylabel('Correlation')
            ax2.legend()
            ax2.grid(True, alpha=0.3)
            
            # Feature variance evolution over minutes
            ax3 = axes[1, 0]
            
            minute_variances = np.zeros((30, 5))
            for minute in range(30):
                for feature in range(5):
                    minute_data = samples[:, minute, :, feature].flatten()
                    minute_variances[minute, feature] = np.var(minute_data)
            
            for feature in range(5):
                ax3.plot(range(1, 31), minute_variances[:, feature], 
                        'o-', label=self.feature_names[feature], 
                        color=self.colors[self.feature_names[feature]], linewidth=2)
            
            ax3.set_title('Feature Variance Evolution by Minute', fontweight='bold')
            ax3.set_xlabel('Minute')
            ax3.set_ylabel('Variance')
            ax3.legend()
            ax3.grid(True, alpha=0.3)
            
            # Feature distribution comparison (first vs last minute)
            ax4 = axes[1, 1]
            
            # Focus on price feature for visualization
            first_minute_prices = samples[:, 0, :, 0].flatten()
            last_minute_prices = samples[:, -1, :, 0].flatten()
            
            ax4.hist(first_minute_prices, bins=30, alpha=0.7, label='First Minute', 
                    color='lightblue', density=True)
            ax4.hist(last_minute_prices, bins=30, alpha=0.7, label='Last Minute', 
                    color='orange', density=True)
            
            ax4.set_xlabel('Price Feature Values')
            ax4.set_ylabel('Density')
            ax4.set_title('Price Distribution: First vs Last Minute', fontweight='bold')
            ax4.legend()
            ax4.grid(True, alpha=0.3)
            
            plt.tight_layout()
            plt.savefig(self.output_dir / 'feature_analysis' / 'feature_interactions.png',
                       dpi=300, bbox_inches='tight')
            plt.close()

    # ==================== MAIN INTERFACE METHODS ====================
    
    def generate_basic_report(self, X, attention_weights, sample_size=50):
        """
        Generate basic visualization report for hierarchical pattern recognition
        
        Args:
            X: Input sequences [N, 30, 60, 5]
            attention_weights: Attention weights [N, 30, 60]
            sample_size: Number of samples to analyze
        """
        print(f"\n{'='*70}")
        print(f"BASIC HIERARCHICAL PATTERN RECOGNITION REPORT")
        print(f"{'='*70}")
        print(f"Data shape: {X.shape}")
        print(f"Attention shape: {attention_weights.shape}")
        print(f"Sample size for analysis: {min(sample_size, len(X))}")
        print(f"Output directory: {self.output_dir}")
        
        # Select random samples for analysis
        sample_indices = np.random.choice(len(X), min(sample_size, len(X)), replace=False)
        
        try:
            # 1. Hierarchical Attention Analysis
            print(f"\n1. Generating hierarchical attention visualizations...")
            self.visualize_hierarchical_attention(
                X, attention_weights, sample_idx=sample_indices[0],
                save_plots=True
            )
            
            # 2. Feature Learning Analysis
            print(f"\n2. Analyzing feature learning and transformations...")
            self.visualize_feature_learning(
                X, sample_indices,
                save_plots=True
            )
            
            # 3. Generate summary report
            print(f"\n3. Generating summary report...")
            self._generate_summary_report(X, attention_weights, sample_indices)
            
            print(f"\n{'='*70}")
            print(f"✅ BASIC REPORT GENERATION COMPLETE")
            print(f"{'='*70}")
            print(f"📁 All visualizations saved to: {self.output_dir}")
            print(f"📊 Static plots: {self.output_dir}/attention_maps/, feature_analysis/")
            print(f"📋 Summary report: {self.output_dir}/pattern_recognition_summary.txt")
            
        except Exception as e:
            print(f"❌ Error generating basic report: {e}")
            import traceback
            traceback.print_exc()
    
    def _generate_summary_report(self, X, attention_weights, sample_indices):
        """Generate text summary of analysis results"""
        
        summary_path = self.output_dir / 'pattern_recognition_summary.txt'
        
        with open(summary_path, 'w') as f:
            f.write("HIERARCHICAL TRANSFORMER PATTERN RECOGNITION ANALYSIS SUMMARY\n")
            f.write("=" * 70 + "\n\n")
            
            f.write(f"Dataset Information:\n")
            f.write(f"- Total sequences: {len(X):,}\n")
            f.write(f"- Sequence structure: {X.shape[1]} minutes × {X.shape[2]} seconds × {X.shape[3]} features\n")
            f.write(f"- Total timesteps per sequence: {X.shape[1] * X.shape[2]:,}\n")
            f.write(f"- Features: {', '.join(self.feature_names)}\n")
            f.write(f"- Samples analyzed: {len(sample_indices)}\n\n")
            
            f.write(f"Data Quality Metrics:\n")
            f.write(f"- Value range: [{X.min():.4f}, {X.max():.4f}]\n")
            f.write(f"- Mean: {X.mean():.4f}, Std: {X.std():.4f}\n")
            f.write(f"- NaN values: {np.isnan(X).sum():,} ({100 * np.isnan(X).mean():.2f}%)\n")
            f.write(f"- Infinite values: {np.isinf(X).sum():,}\n\n")
            
            f.write(f"Attention Analysis:\n")
            f.write(f"- Attention range: [{attention_weights.min():.4f}, {attention_weights.max():.4f}]\n")
            f.write(f"- Mean attention: {attention_weights.mean():.4f}\n")
            f.write(f"- Attention variance: {attention_weights.var():.4f}\n")
            
            # Compute attention statistics per minute
            minute_attention = np.mean(attention_weights, axis=2)  # [N, 30]
            f.write(f"- Most attended minute (avg): {np.mean(np.argmax(minute_attention, axis=1)) + 1:.1f}\n")
            f.write(f"- Attention concentration: {attention_weights.var():.4f}\n\n")
            
            f.write(f"Feature Statistics:\n")
            for i, feature_name in enumerate(self.feature_names):
                feature_data = X[:, :, :, i]
                f.write(f"- {feature_name}:\n")
                f.write(f"  Range: [{feature_data.min():.4f}, {feature_data.max():.4f}]\n")
                f.write(f"  Mean: {feature_data.mean():.4f}, Std: {feature_data.std():.4f}\n")
                f.write(f"  Variance: {feature_data.var():.4f}\n")
            
            f.write(f"\nGenerated Visualizations:\n")
            f.write(f"📊 Attention Heatmaps:\n")
            f.write(f"  - within_minute_attention.png: 60-second attention patterns within minutes\n")
            f.write(f"  - across_minute_attention.png: 30-minute correlation patterns\n")
            f.write(f"  - hierarchical_attention_overview.png: Combined hierarchical view\n")
            f.write(f"  - attention_flow_analysis.png: Temporal attention dynamics\n\n")
            
            f.write(f"🧠 Feature Learning Analysis:\n")
            f.write(f"  - raw_feature_distributions.png: Input feature distributions\n")
            f.write(f"  - feature_correlation_matrix.png: Feature correlations\n")
            f.write(f"  - feature_interactions.png: Feature interaction patterns\n\n")
            
            f.write(f"Key Insights:\n")
            f.write(f"- Hierarchical structure captures {X.shape[1]} minutes × {X.shape[2]} seconds patterns\n")
            f.write(f"- Attention mechanism processes {X.shape[1] * X.shape[2]} total timesteps per sequence\n")
            f.write(f"- Model analyzes {X.shape[3]} features per timestep with hierarchical encoding\n")
            f.write(f"- Basic visualization tools provide essential pattern analysis capabilities\n\n")
            
            f.write(f"Generated on: {pd.Timestamp.now()}\n")
            f.write(f"Basic analysis completed successfully.\n")
        
        print(f"✓ Summary report saved to: {summary_path}")


def main():
    """
    Main function to demonstrate basic visualization tools with real hierarchical data
    """
    print("Basic Hierarchical Transformer Visualization Tools")
    print("=" * 50)
    
    # Load hierarchical data
    try:
        print("Loading hierarchical data...")
        X = np.load('sequence_features_hierarchical.npy')  # [N, 30, 60, 5]
        A = np.load('attention_weights_hierarchical.npy')  # [N, 30, 60]
        print(f"✓ Loaded hierarchical data: X{X.shape}, A{A.shape}")
    except FileNotFoundError:
        print("❌ Hierarchical data files not found!")
        print("Please ensure you have:")
        print("  - sequence_features_hierarchical.npy")
        print("  - attention_weights_hierarchical.npy")
        return
    
    # Initialize visualization tools
    viz_tools = HierarchicalVisualizationToolsBasic(
        model=None,  # No model needed for basic visualizations
        device='cpu',
        output_dir='basic_hierarchical_visualizations'
    )
    
    # Generate basic report with a subset of data
    print(f"\nGenerating basic visualization report...")
    viz_tools.generate_basic_report(
        X=X[:100],  # Use first 100 samples for demonstration
        attention_weights=A[:100],
        sample_size=20
    )
    
    print(f"\n🎉 Basic visualization generation complete!")
    print(f"Check the 'basic_hierarchical_visualizations' directory for all outputs.")


if __name__ == "__main__":
    main()