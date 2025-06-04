"""
Diagnose training issues by analyzing the data and features
"""
import pandas as pd
import numpy as np
import joblib
from collections import Counter
from rich.console import Console
from rich.table import Table
from rich.panel import Panel

console = Console()

def diagnose_data():
    """Analyze the training data to identify issues"""
    
    console.print(Panel.fit("🔍 Diagnosing Training Data Issues", style="bold blue"))
    
    try:
        # Load data
        df = pd.read_pickle("features/df.pkl")
        console.print(f"\n[green]✓[/green] Loaded data: {len(df)} samples")
        
        # Check class distribution
        console.print("\n[bold cyan]Class Distribution:[/bold cyan]")
        class_counts = df["roi_class"].value_counts().sort_index()
        total_samples = len(df)
        
        class_names = {0: "Loss", 1: "Neutral", 2: "Profit"}
        for class_id, count in class_counts.items():
            pct = count / total_samples * 100
            console.print(f"  {class_names.get(class_id, f'Class {class_id}')}: {count} ({pct:.1f}%)")
        
        # Check for class imbalance
        imbalance_ratio = class_counts.max() / class_counts.min()
        if imbalance_ratio > 10:
            console.print(f"\n[red]⚠ Severe class imbalance detected![/red] Ratio: {imbalance_ratio:.1f}:1")
        elif imbalance_ratio > 5:
            console.print(f"\n[yellow]⚠ Moderate class imbalance[/yellow] Ratio: {imbalance_ratio:.1f}:1")
        else:
            console.print(f"\n[green]✓ Class balance acceptable[/green] Ratio: {imbalance_ratio:.1f}:1")
        
        # Check feature values
        console.print("\n[bold cyan]Feature Analysis:[/bold cyan]")
        
        # Get numeric columns (excluding metadata)
        numeric_cols = [col for col in df.columns if col not in ['token_address', 'timestamp', 'roi_class', 'roi_value', 'quality_score']]
        console.print(f"  Found {len(numeric_cols)} numeric features")
        
        # Check for missing values
        missing_counts = df[numeric_cols].isnull().sum()
        if missing_counts.sum() > 0:
            console.print(f"\n[red]⚠ Missing values detected:[/red]")
            for col, count in missing_counts[missing_counts > 0].items():
                console.print(f"  {col}: {count} missing ({count/len(df)*100:.1f}%)")
        else:
            console.print("  [green]✓[/green] No missing values")
        
        # Check for extreme values
        console.print("\n[bold cyan]Checking for extreme values:[/bold cyan]")
        extreme_cols = []
        for col in numeric_cols[:10]:  # Check first 10 features
            if col in df.columns:
                values = df[col].dropna()
                if len(values) > 0:
                    mean = values.mean()
                    std = values.std()
                    if std > 0:
                        # Check for values more than 10 standard deviations from mean
                        extreme_mask = np.abs(values - mean) > 10 * std
                        extreme_count = extreme_mask.sum()
                        if extreme_count > 0:
                            extreme_cols.append((col, extreme_count))
        
        if extreme_cols:
            console.print(f"[yellow]⚠ Features with extreme outliers:[/yellow]")
            for col, count in extreme_cols:
                console.print(f"  {col}: {count} extreme values")
        else:
            console.print("  [green]✓[/green] No extreme outliers detected")
        
        # Check feature variance
        console.print("\n[bold cyan]Feature Variance Check:[/bold cyan]")
        low_variance_cols = []
        for col in numeric_cols[:10]:
            if col in df.columns:
                variance = df[col].var()
                if variance < 1e-6:
                    low_variance_cols.append(col)
        
        if low_variance_cols:
            console.print(f"[yellow]⚠ Low variance features:[/yellow]")
            for col in low_variance_cols:
                console.print(f"  {col}")
        else:
            console.print("  [green]✓[/green] All features have reasonable variance")
        
        # Check ROI values
        console.print("\n[bold cyan]ROI Value Analysis:[/bold cyan]")
        if 'roi_value' in df.columns:
            roi_stats = df.groupby('roi_class')['roi_value'].agg(['mean', 'min', 'max', 'std'])
            
            table = Table(title="ROI Statistics by Class")
            table.add_column("Class", style="cyan")
            table.add_column("Mean ROI", style="white")
            table.add_column("Min ROI", style="white")
            table.add_column("Max ROI", style="white")
            table.add_column("Std Dev", style="white")
            
            for class_id in range(3):
                if class_id in roi_stats.index:
                    stats = roi_stats.loc[class_id]
                    table.add_row(
                        class_names.get(class_id, f"Class {class_id}"),
                        f"{stats['mean']:.4f}",
                        f"{stats['min']:.4f}",
                        f"{stats['max']:.4f}",
                        f"{stats['std']:.4f}"
                    )
            
            console.print(table)
        
        # Check data quality scores if available
        if 'quality_score' in df.columns:
            console.print("\n[bold cyan]Data Quality Distribution:[/bold cyan]")
            quality_counts = df['quality_score'].value_counts().sort_index()
            for score, count in quality_counts.items():
                pct = count / len(df) * 100
                console.print(f"  Quality {score}: {count} samples ({pct:.1f}%)")
        
        # Load scaler and check scaling
        console.print("\n[bold cyan]Feature Scaling Check:[/bold cyan]")
        scaler = joblib.load("features/scalers.pkl")
        sample_features = df[numeric_cols[:5]].head(100).values
        scaled_features = scaler.transform(sample_features)
        
        # Check if scaling produces reasonable values
        scaled_mean = np.mean(scaled_features)
        scaled_std = np.std(scaled_features)
        console.print(f"  Scaled data mean: {scaled_mean:.3f}")
        console.print(f"  Scaled data std: {scaled_std:.3f}")
        
        if abs(scaled_mean) > 1 or scaled_std > 3:
            console.print("  [yellow]⚠ Scaling may not be optimal[/yellow]")
        else:
            console.print("  [green]✓ Scaling looks reasonable[/green]")
        
        # Recommendations
        console.print("\n[bold green]📊 Recommendations:[/bold green]")
        
        if total_samples < 10000:
            console.print(f"  [yellow]•[/yellow] Dataset is small ({total_samples} samples). Consider collecting more data.")
        
        if imbalance_ratio > 5:
            console.print("  [yellow]•[/yellow] Address class imbalance with:")
            console.print("    - Weighted sampling (already implemented)")
            console.print("    - SMOTE or other oversampling techniques")
            console.print("    - Collect more minority class samples")
        
        if extreme_cols:
            console.print("  [yellow]•[/yellow] Handle extreme outliers:")
            console.print("    - Use robust scaling (RobustScaler)")
            console.print("    - Apply outlier detection and removal")
            console.print("    - Check data collection for errors")
        
        if low_variance_cols:
            console.print("  [yellow]•[/yellow] Remove or transform low-variance features")
        
        console.print("\n[bold cyan]💡 Debugging Steps:[/bold cyan]")
        console.print("  1. Try training with a subset of features")
        console.print("  2. Use a simpler model (reduce layers/dimensions)")
        console.print("  3. Check if model is predicting only one class")
        console.print("  4. Visualize feature distributions per class")
        console.print("  5. Try different train/test splits")
        
    except Exception as e:
        console.print(f"\n[red]✗ Error during diagnosis:[/red] {str(e)}")
        import traceback
        traceback.print_exc()


if __name__ == "__main__":
    diagnose_data() 