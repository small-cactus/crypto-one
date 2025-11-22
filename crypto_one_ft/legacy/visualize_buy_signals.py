#!/usr/bin/env python3
"""
Visualize buy signal sequences with proximity scores overlaid on price charts.
Shows where the model should be detecting buy opportunities.
"""

import json
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from collections import defaultdict
import os
import subprocess

def load_sequences(jsonl_path, max_sequences=20):
    """Load trading sequences from JSONL file."""
    print(f"Loading sequences from {jsonl_path}...")
    
    sequences = []
    trade_sequences = defaultdict(list)
    all_records = []
    
    if not os.path.exists(jsonl_path):
        print(f"ERROR: File not found: {jsonl_path}")
        return []
    
    with open(jsonl_path, 'r') as f:
        for i, line in enumerate(f):
            if i >= max_sequences * 100:  # Load more data for analysis
                break
                
            if line.strip():
                data = json.loads(line)
                trade_key = data['trade_key']
                trade_sequences[trade_key].append(data)
                all_records.append(data)
    
    print(f"Found {len(trade_sequences)} unique trade sequences from {len(all_records)} total records")
    
    # DETAILED DATA ANALYSIS
    print("\n" + "="*60)
    print("DETAILED DATA ANALYSIS")
    print("="*60)
    
    # Analyze proximity score distribution
    proximity_scores = [r['proximity_score'] for r in all_records]
    print(f"Proximity Score Statistics:")
    print(f"  Total records: {len(proximity_scores)}")
    print(f"  Min: {min(proximity_scores):.6f}")
    print(f"  Max: {max(proximity_scores):.6f}")
    print(f"  Mean: {np.mean(proximity_scores):.6f}")
    print(f"  Median: {np.median(proximity_scores):.6f}")
    print(f"  Std Dev: {np.std(proximity_scores):.6f}")
    
    # Distribution breakdown
    very_low = sum(1 for s in proximity_scores if s < 0.01)
    low = sum(1 for s in proximity_scores if 0.01 <= s < 0.1)
    medium = sum(1 for s in proximity_scores if 0.1 <= s < 0.3)
    high = sum(1 for s in proximity_scores if 0.3 <= s < 0.6)
    very_high = sum(1 for s in proximity_scores if s >= 0.6)
    
    print(f"\nProximity Score Distribution:")
    print(f"  Very Low  (<0.01):  {very_low:6,} ({100*very_low/len(proximity_scores):5.1f}%)")
    print(f"  Low    (0.01-0.1):  {low:6,} ({100*low/len(proximity_scores):5.1f}%)")
    print(f"  Medium (0.1-0.3):   {medium:6,} ({100*medium/len(proximity_scores):5.1f}%)")  
    print(f"  High   (0.3-0.6):   {high:6,} ({100*high/len(proximity_scores):5.1f}%)")
    print(f"  Very High (>=0.6):  {very_high:6,} ({100*very_high/len(proximity_scores):5.1f}%)")
    
    # Sample records analysis
    print(f"\nSample Records (first 5):")
    for i, record in enumerate(all_records[:5]):
        print(f"  Record {i+1}:")
        print(f"    Trade Key: {record['trade_key'][:50]}...")
        print(f"    End Timestep: {record['end_timestep']}")
        print(f"    Current Price: {record['current_price']:.8f}")
        print(f"    Min Price: {record['min_price']:.8f}")
        print(f"    Proximity Score: {record['proximity_score']:.6f}")
        if 'steps_to_optimal' in record:
            print(f"    Steps to Optimal: {record['steps_to_optimal']}")
        elif 'steps_to_bottom' in record:
            print(f"    Steps to Bottom: {record['steps_to_bottom']}")
        if 'distance_factor' in record:
            print(f"    Distance Factor: {record['distance_factor']:.4f}")
        print()
    
    # High proximity samples (adjusted threshold for enhanced data)
    high_proximity_records = [r for r in all_records if r['proximity_score'] >= 0.07]
    print(f"High Proximity Records (>= 0.07): {len(high_proximity_records)}")
    if high_proximity_records:
        print("Sample high proximity records:")
        for i, record in enumerate(high_proximity_records[:3]):
            print(f"  High Record {i+1}:")
            print(f"    Proximity Score: {record['proximity_score']:.6f}")
            print(f"    Current Price: {record['current_price']:.8f}")
            print(f"    Min Price: {record['min_price']:.8f}")
            price_vs_min = (record['current_price'] - record['min_price']) / record['min_price'] * 100
            print(f"    Price vs Min: +{price_vs_min:.2f}%")
            if 'steps_to_optimal' in record:
                print(f"    Steps to Optimal: {record['steps_to_optimal']}")
            elif 'steps_to_bottom' in record:
                print(f"    Steps to Bottom: {record['steps_to_bottom']}")
            print()
    else:
        print("No high proximity records found - checking medium range...")
        medium_proximity_records = [r for r in all_records if r['proximity_score'] >= 0.06]
        print(f"Medium Proximity Records (>= 0.06): {len(medium_proximity_records)}")
        if medium_proximity_records:
            print("Sample medium proximity records:")
            for i, record in enumerate(medium_proximity_records[:3]):
                print(f"  Medium Record {i+1}:")
                print(f"    Proximity Score: {record['proximity_score']:.6f}")
                print(f"    Current Price: {record['current_price']:.8f}")
                print(f"    Min Price: {record['min_price']:.8f}")
                price_vs_min = (record['current_price'] - record['min_price']) / record['min_price'] * 100
                print(f"    Price vs Min: +{price_vs_min:.2f}%")
                if 'steps_to_optimal' in record:
                    print(f"    Steps to Optimal: {record['steps_to_optimal']}")
                print()
    
    # Price analysis
    current_prices = [r['current_price'] for r in all_records]
    min_prices = [r['min_price'] for r in all_records]
    
    print(f"Price Analysis:")
    print(f"  Current Prices - Min: {min(current_prices):.8f}, Max: {max(current_prices):.8f}")
    print(f"  Min Prices - Min: {min(min_prices):.8f}, Max: {max(min_prices):.8f}")
    
    # Check if current_price ever equals min_price (should be rare for good signals)
    at_minimum = sum(1 for r in all_records if abs(r['current_price'] - r['min_price']) < 1e-10)
    print(f"  Records at absolute minimum price: {at_minimum} ({100*at_minimum/len(all_records):.1f}%)")
    
    print("="*60)
    
    # Select diverse sequences for visualization
    selected_sequences = []
    for trade_key, sequence_data in list(trade_sequences.items())[:max_sequences]:
        if len(sequence_data) >= 10:  # Only sequences with enough data
            # Sort by end_timestep to get chronological order
            sequence_data.sort(key=lambda x: x['end_timestep'])
            selected_sequences.append((trade_key, sequence_data))
            
            # Show details for first few sequences
            if len(selected_sequences) <= 3:
                prox_scores = [d['proximity_score'] for d in sequence_data]
                prices = [d['current_price'] for d in sequence_data]
                print(f"\nSequence {len(selected_sequences)}: {trade_key[:30]}...")
                print(f"  Length: {len(sequence_data)} records")
                print(f"  Proximity scores: min={min(prox_scores):.4f}, max={max(prox_scores):.4f}, mean={np.mean(prox_scores):.4f}")
                print(f"  Prices: min={min(prices):.8f}, max={max(prices):.8f}")
                print(f"  High signals (>=0.3): {sum(1 for s in prox_scores if s >= 0.3)}")
    
    print(f"\nSelected {len(selected_sequences)} sequences for visualization")
    return selected_sequences

def create_sequence_visualization(sequences):
    """Create comprehensive visualization of buy signal sequences."""
    
    # Set up the plot style
    plt.style.use('default')
    sns.set_palette("husl")
    
    # Calculate grid size
    n_sequences = len(sequences)
    if n_sequences <= 4:
        rows, cols = 2, 2
    elif n_sequences <= 6:
        rows, cols = 2, 3
    elif n_sequences <= 9:
        rows, cols = 3, 3
    else:
        rows, cols = 4, 4
    
    fig, axes = plt.subplots(rows, cols, figsize=(20, 15))
    fig.suptitle('BUY SIGNAL DETECTION: Price Sequences with Proximity Scores', fontsize=16, fontweight='bold')
    
    # Flatten axes for easy iteration
    if n_sequences == 1:
        axes = [axes]
    elif rows == 1 or cols == 1:
        axes = axes.flatten()
    else:
        axes = axes.flatten()
    
    for i, (trade_key, sequence_data) in enumerate(sequences):
        if i >= len(axes):
            break
            
        ax = axes[i]
        
        # Extract sequence data
        timesteps = [d['end_timestep'] for d in sequence_data]
        prices = [d['current_price'] for d in sequence_data]
        proximity_scores = [d['proximity_score'] for d in sequence_data]
        min_price = sequence_data[0]['min_price']
        
        # Normalize timesteps to start from 0
        timesteps = np.array(timesteps) - min(timesteps)
        prices = np.array(prices)
        proximity_scores = np.array(proximity_scores)
        
        # Plot price line
        ax.plot(timesteps, prices, 'b-', linewidth=2, alpha=0.7, label='Price')
        
        # Overlay proximity scores as colored scatter points
        # Use color intensity to show proximity score strength
        scatter = ax.scatter(timesteps, prices, c=proximity_scores, cmap='Reds', 
                           s=50, alpha=0.8, edgecolors='black', linewidth=0.5)
        
        # Highlight high-proximity points (potential buy signals)
        high_proximity_mask = proximity_scores >= 0.3
        if np.any(high_proximity_mask):
            ax.scatter(timesteps[high_proximity_mask], prices[high_proximity_mask], 
                      s=100, c='red', marker='*', edgecolors='darkred', linewidth=1,
                      label=f'Strong Buy Signals (≥0.3)')
        
        # Show medium proximity points
        medium_proximity_mask = (proximity_scores >= 0.1) & (proximity_scores < 0.3)
        if np.any(medium_proximity_mask):
            ax.scatter(timesteps[medium_proximity_mask], prices[medium_proximity_mask], 
                      s=60, c='orange', marker='o', alpha=0.7,
                      label=f'Medium Signals (0.1-0.3)')
        
        # Mark the absolute minimum price
        min_price_idx = np.argmin(prices)
        ax.axhline(y=min_price, color='green', linestyle='--', alpha=0.5, label='Min Price')
        ax.scatter(timesteps[min_price_idx], prices[min_price_idx], 
                  s=150, c='green', marker='v', edgecolors='darkgreen', linewidth=2,
                  label='Absolute Minimum')
        
        # Calculate some statistics
        max_proximity = np.max(proximity_scores)
        high_signal_count = np.sum(proximity_scores >= 0.3)
        medium_signal_count = np.sum((proximity_scores >= 0.1) & (proximity_scores < 0.3))
        
        # Format title with key information
        token_name = trade_key.split('|')[1][:8]
        price_range = f"{np.min(prices):.6f} - {np.max(prices):.6f}"
        title = f"Token: {token_name}\nMax Proximity: {max_proximity:.3f}\nStrong/Medium Signals: {high_signal_count}/{medium_signal_count}"
        
        ax.set_title(title, fontsize=10, fontweight='bold')
        ax.set_xlabel('Timestep (relative)')
        ax.set_ylabel('Price')
        ax.grid(True, alpha=0.3)
        
        # Add colorbar for proximity scores
        if i == 0:  # Only add colorbar to first subplot
            cbar = plt.colorbar(scatter, ax=ax)
            cbar.set_label('Proximity Score', rotation=270, labelpad=15)
        
        # Add legend
        if len(ax.get_legend_handles_labels()[0]) > 0:
            ax.legend(loc='upper right', fontsize=8)
    
    # Hide unused subplots
    for i in range(len(sequences), len(axes)):
        axes[i].set_visible(False)
    
    plt.tight_layout()
    return fig

def create_summary_analysis(sequences):
    """Create summary analysis of proximity scoring patterns."""
    
    fig, axes = plt.subplots(2, 2, figsize=(15, 10))
    fig.suptitle('BUY SIGNAL ANALYSIS SUMMARY', fontsize=16, fontweight='bold')
    
    # Collect all data
    all_proximity_scores = []
    all_prices = []
    all_price_changes = []
    high_signal_locations = []  # Position in sequence where high signals occur
    
    for trade_key, sequence_data in sequences:
        proximity_scores = [d['proximity_score'] for d in sequence_data]
        prices = [d['current_price'] for d in sequence_data]
        
        all_proximity_scores.extend(proximity_scores)
        all_prices.extend(prices)
        
        # Calculate where high signals tend to occur (as % through sequence)
        for j, score in enumerate(proximity_scores):
            if score >= 0.3:
                position_pct = j / len(proximity_scores)
                high_signal_locations.append(position_pct)
        
        # Calculate price changes after signals
        for j in range(len(sequence_data) - 1):
            current_price = sequence_data[j]['current_price']
            next_price = sequence_data[j + 1]['current_price']
            price_change = (next_price - current_price) / current_price
            all_price_changes.append(price_change)
    
    # 1. Proximity Score Distribution
    ax1 = axes[0, 0]
    ax1.hist(all_proximity_scores, bins=50, alpha=0.7, color='blue', edgecolor='black')
    ax1.axvline(x=0.3, color='red', linestyle='--', label='Strong Signal Threshold')
    ax1.axvline(x=0.1, color='orange', linestyle='--', label='Medium Signal Threshold')
    ax1.set_xlabel('Proximity Score')
    ax1.set_ylabel('Frequency')
    ax1.set_title('Distribution of Proximity Scores')
    ax1.legend()
    ax1.grid(True, alpha=0.3)
    
    # 2. High Signal Timing Analysis
    ax2 = axes[0, 1]
    if high_signal_locations:
        ax2.hist(high_signal_locations, bins=20, alpha=0.7, color='red', edgecolor='black')
        ax2.set_xlabel('Position in Sequence (0=start, 1=end)')
        ax2.set_ylabel('Count of High Signals')
        ax2.set_title('When Do High Signals Occur?')
        ax2.grid(True, alpha=0.3)
    else:
        ax2.text(0.5, 0.5, 'No High Signals Found', ha='center', va='center', transform=ax2.transAxes)
        ax2.set_title('High Signal Timing (None Found)')
    
    # 3. Price vs Proximity Score Scatter
    ax3 = axes[1, 0]
    scatter = ax3.scatter(all_prices, all_proximity_scores, alpha=0.5, s=10)
    ax3.set_xlabel('Price')
    ax3.set_ylabel('Proximity Score')
    ax3.set_title('Price vs Proximity Score Relationship')
    ax3.grid(True, alpha=0.3)
    
    # 4. Summary Statistics
    ax4 = axes[1, 1]
    ax4.axis('off')
    
    # Calculate statistics
    total_points = len(all_proximity_scores)
    high_signals = sum(1 for s in all_proximity_scores if s >= 0.3)
    medium_signals = sum(1 for s in all_proximity_scores if 0.1 <= s < 0.3)
    low_signals = total_points - high_signals - medium_signals
    
    max_proximity = max(all_proximity_scores) if all_proximity_scores else 0
    avg_proximity = np.mean(all_proximity_scores) if all_proximity_scores else 0
    
    stats_text = f"""
SUMMARY STATISTICS
================================
Total Data Points: {total_points:,}
Sequences Analyzed: {len(sequences)}

SIGNAL BREAKDOWN:
Strong Signals (>=0.3): {high_signals:,} ({100*high_signals/total_points:.1f}%)
Medium Signals (0.1-0.3): {medium_signals:,} ({100*medium_signals/total_points:.1f}%)  
Low Signals (<0.1): {low_signals:,} ({100*low_signals/total_points:.1f}%)

PROXIMITY SCORES:
Maximum: {max_proximity:.4f}
Average: {avg_proximity:.4f}
Standard Deviation: {np.std(all_proximity_scores):.4f}

SIGNAL QUALITY:
Avg High Signal Position: {np.mean(high_signal_locations):.2f} (0=start, 1=end)
Signal Diversity: {len(set([round(s, 2) for s in all_proximity_scores]))} unique scores
"""
    
    ax4.text(0.05, 0.95, stats_text, transform=ax4.transAxes, fontsize=11, 
             verticalalignment='top', fontfamily='monospace',
             bbox=dict(boxstyle='round', facecolor='lightgray', alpha=0.8))
    
    plt.tight_layout()
    return fig

def main():
    """Main visualization function."""
    
    # Try to find the most recent JSONL file
    possible_files = [
        "E:/crypto-one/bottom_period_buy_signals_v2.jsonl",
        "E:/crypto-one/bottom_period_buy_signals.jsonl",
        "E:/crypto-one/enhanced_gradient_buy_signals.jsonl",
        "E:/crypto-one/optimized_gradient_buy_signals.jsonl",
        "E:/crypto-one/smart_jumping_buy_signals.jsonl", 
        "E:/crypto-one/final_gradient_buy_signals.jsonl",
        "E:/crypto-one/corrected_gradient_buy_signals_limited.jsonl",
        "E:/crypto-one/corrected_gradient_buy_signals.jsonl"
    ]
    
    jsonl_file = None
    for file_path in possible_files:
        if os.path.exists(file_path):
            jsonl_file = file_path
            print(f"FOUND data file: {file_path}")
            break
    
    if not jsonl_file:
        print("ERROR: No JSONL files found! Please run the processor first.")
        print("Expected files:", possible_files)
        return
    
    # Load sequences
    sequences = load_sequences(jsonl_file, max_sequences=16)
    
    if not sequences:
        print("ERROR: No sequences loaded. Check the data file.")
        return
    
    print(f"\nCreating visualizations for {len(sequences)} sequences...")
    
    # Create visualizations
    fig1 = create_sequence_visualization(sequences)
    fig2 = create_summary_analysis(sequences)
    
    # Save plots
    output_dir = "E:/crypto-one/crypto_one_ft/buy_signal_visualizations"
    os.makedirs(output_dir, exist_ok=True)
    
    sequence_plot_path = os.path.join(output_dir, "buy_signal_sequences.png")
    summary_plot_path = os.path.join(output_dir, "buy_signal_summary.png")
    
    fig1.savefig(sequence_plot_path, dpi=150, bbox_inches='tight')
    fig2.savefig(summary_plot_path, dpi=150, bbox_inches='tight')
    
    print(f"Visualizations saved:")
    print(f"  Sequences: {sequence_plot_path}")
    print(f"  Summary: {summary_plot_path}")
    
    # Show plots
    plt.show()
    
    # Try to open the saved plots automatically
    try:
        subprocess.run(['start', sequence_plot_path], shell=True, check=False)
        subprocess.run(['start', summary_plot_path], shell=True, check=False)
        print("Opening visualizations...")
    except:
        print("Manually open the saved plot files to view visualizations")
    
    print("\n" + "="*60)
    print("BUY SIGNAL VISUALIZATION READY!")
    print("="*60)
    print("Review the charts to verify gradient proximity scoring:")
    print("   * Red stars = Strong buy signals (>=0.3 proximity)")
    print("   * Orange circles = Medium signals (0.1-0.3)")
    print("   * Green markers = Actual minimum prices")
    print("   * Color intensity = Proximity score strength")
    print("")
    print("Look for:")
    print("   * High signals BEFORE price drops (predictive)")
    print("   * High signals DURING dips (confirmation)")
    print("   * Avoid signals only at absolute minimums")
    print("\n" + "="*60)

if __name__ == "__main__":
    main()
    
    # Wait for user input before continuing
    print("\nWAITING FOR YOUR REVIEW...")
    print("Press Enter to continue with training once you've reviewed the charts...")
    input()
    print("Continuing...")