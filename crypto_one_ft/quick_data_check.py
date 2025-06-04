"""
Quick data quality check to identify training issues
"""
import pandas as pd
import numpy as np
from rich.console import Console
from rich.table import Table

console = Console()

def check_data_quick():
    console.print("🔍 [bold blue]Quick Data Quality Check[/bold blue]")
    
    try:
        # Try to load the data
        console.print("Loading data...")
        df = pd.read_pickle("features/df.pkl")
        console.print(f"✅ Loaded {len(df)} samples")
        
        # Basic info
        console.print(f"📊 Columns: {list(df.columns)}")
        console.print(f"📊 Shape: {df.shape}")
        
        # Check target distribution
        if 'roi_class' in df.columns:
            class_dist = df['roi_class'].value_counts().sort_index()
            console.print(f"🎯 Class distribution:")
            for cls, count in class_dist.items():
                pct = count/len(df)*100
                console.print(f"   Class {cls}: {count} ({pct:.1f}%)")
            
            # Check class imbalance
            imbalance_ratio = class_dist.max() / class_dist.min()
            console.print(f"⚖️  Imbalance ratio: {imbalance_ratio:.1f}:1")
        
        # Check for obvious data issues
        numeric_cols = df.select_dtypes(include=[np.number]).columns
        console.print(f"🔢 Numeric columns: {len(numeric_cols)}")
        
        # Check for missing values
        missing = df.isnull().sum().sum()
        console.print(f"❓ Total missing values: {missing}")
        
        # Check for infinite values
        inf_count = 0
        for col in numeric_cols:
            if np.isinf(df[col]).any():
                inf_count += np.isinf(df[col]).sum()
        console.print(f"♾️  Infinite values: {inf_count}")
        
        # Sample data
        console.print("📋 First few rows:")
        console.print(df.head().to_string())
        
    except Exception as e:
        console.print(f"❌ Error: {str(e)}")
        import traceback
        traceback.print_exc()

if __name__ == "__main__":
    check_data_quick() 