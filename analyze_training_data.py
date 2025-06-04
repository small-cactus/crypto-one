#!/usr/bin/env python3
"""
Training Data Analysis Script

Analyzes the training dataset CSV to identify potential issues causing overfitting:
- Feature distribution analysis
- Data leakage detection
- Temporal patterns
- Class distribution analysis
- Feature correlation analysis
"""

import os
import sys
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from datetime import datetime
import warnings
warnings.filterwarnings('ignore')

import yaml
from dotenv import load_dotenv

# Configure matplotlib for better plots
plt.style.use('default')
sns.set_palette("husl")


def load_config():
    """Load configuration."""
    load_dotenv()
    with open('config.yaml', 'r') as f:
        return yaml.safe_load(f)


def analyze_feature_dataset():
    """Analyze the features CSV file."""
    config = load_config()
    features_path = config['features']['output']['features_file']
    
    print("="*60)
    print("TRAINING DATA ANALYSIS")
    print("="*60)
    
    if not os.path.exists(features_path):
        print(f"❌ Features file not found: {features_path}")
        return None
    
    # Load the data
    print(f"📁 Loading data from: {features_path}")
    df = pd.read_csv(features_path)
    
    print(f"✅ Loaded {len(df)} samples with {len(df.columns)} columns")
    
    # Basic info
    print(f"\nDataFrame Info:")
    print(f"  Shape: {df.shape}")
    print(f"  Memory usage: {df.memory_usage(deep=True).sum() / 1024**2:.1f} MB")
    
    # Show column names
    print(f"\nColumns ({len(df.columns)}):")
    for i, col in enumerate(df.columns):
        print(f"  {i+1:2d}. {col}")
    
    # Check for label column
    if 'label_3cls' in df.columns:
        print(f"\n📊 Class Distribution:")
        class_counts = df['label_3cls'].value_counts().sort_index()
        for cls, count in class_counts.items():
            pct = (count / len(df)) * 100
            print(f"  Class {cls}: {count:,} samples ({pct:.1f}%)")
        
        # Check class imbalance
        imbalance_ratio = class_counts.max() / class_counts.min()
        print(f"  Imbalance ratio: {imbalance_ratio:.2f}")
        
        if imbalance_ratio > 3:
            print("  ⚠️  HIGH CLASS IMBALANCE DETECTED!")
    
    return df


def analyze_data_quality(df):
    """Analyze data quality issues."""
    print(f"\n🔍 DATA QUALITY ANALYSIS")
    print("-" * 30)
    
    # Missing values
    missing_counts = df.isnull().sum()
    missing_features = missing_counts[missing_counts > 0]
    
    print(f"Missing Values:")
    if len(missing_features) == 0:
        print("  ✅ No missing values found")
    else:
        print(f"  ❌ {len(missing_features)} features have missing values:")
        for feat, count in missing_features.head(10).items():
            pct = (count / len(df)) * 100
            print(f"    {feat}: {count} ({pct:.1f}%)")
    
    # Constant features
    constant_features = []
    for col in df.select_dtypes(include=[np.number]).columns:
        if col != 'label_3cls' and df[col].nunique() <= 1:
            constant_features.append(col)
    
    print(f"\nConstant Features:")
    if len(constant_features) == 0:
        print("  ✅ No constant features found")
    else:
        print(f"  ❌ {len(constant_features)} constant features found:")
        for feat in constant_features[:10]:
            print(f"    {feat}")
    
    # Duplicate rows
    duplicates = df.duplicated().sum()
    print(f"\nDuplicate Rows:")
    if duplicates == 0:
        print("  ✅ No duplicate rows found")
    else:
        print(f"  ❌ {duplicates} duplicate rows found ({duplicates/len(df)*100:.1f}%)")
    
    # Infinite values
    numeric_cols = df.select_dtypes(include=[np.number]).columns
    infinite_counts = {}
    for col in numeric_cols:
        inf_count = np.isinf(df[col]).sum()
        if inf_count > 0:
            infinite_counts[col] = inf_count
    
    print(f"\nInfinite Values:")
    if len(infinite_counts) == 0:
        print("  ✅ No infinite values found")
    else:
        print(f"  ❌ {len(infinite_counts)} features have infinite values:")
        for feat, count in infinite_counts.items():
            print(f"    {feat}: {count}")


def detect_potential_leakage(df):
    """Detect potential data leakage."""
    print(f"\n🚨 DATA LEAKAGE DETECTION")
    print("-" * 30)
    
    # Look for suspicious feature names
    leakage_keywords = [
        'exit', 'sell', 'outcome', 'result', 'roi', 'pnl', 'profit', 'loss',
        'final', 'end', 'close', 'realized', 'actual'
    ]
    
    suspicious_features = []
    for col in df.columns:
        if any(keyword in col.lower() for keyword in leakage_keywords):
            suspicious_features.append(col)
    
    print(f"Suspicious Feature Names:")
    if len(suspicious_features) == 0:
        print("  ✅ No obviously suspicious feature names found")
    else:
        print(f"  ⚠️  {len(suspicious_features)} potentially leaky features:")
        for feat in suspicious_features:
            print(f"    {feat}")
    
    # Check for perfect correlations with target
    if 'label_3cls' in df.columns:
        numeric_features = df.select_dtypes(include=[np.number]).columns
        numeric_features = [col for col in numeric_features if col != 'label_3cls']
        
        high_correlations = []
        for feat in numeric_features:
            try:
                corr = abs(df[feat].corr(df['label_3cls']))
                if corr > 0.9:  # Very high correlation
                    high_correlations.append((feat, corr))
            except:
                continue
        
        print(f"\nHigh Correlations with Target (>0.9):")
        if len(high_correlations) == 0:
            print("  ✅ No suspiciously high correlations found")
        else:
            print(f"  ⚠️  {len(high_correlations)} features with very high correlation:")
            for feat, corr in sorted(high_correlations, key=lambda x: x[1], reverse=True):
                print(f"    {feat}: {corr:.4f}")


def analyze_feature_correlations(df):
    """Analyze feature correlations."""
    print(f"\n🔗 FEATURE CORRELATION ANALYSIS")
    print("-" * 30)
    
    numeric_features = df.select_dtypes(include=[np.number]).columns
    if 'label_3cls' in numeric_features:
        numeric_features = numeric_features.drop('label_3cls')
    
    if len(numeric_features) == 0:
        print("No numeric features to analyze")
        return
    
    # Calculate correlation matrix
    print(f"Analyzing {len(numeric_features)} numeric features...")
    corr_matrix = df[numeric_features].corr().abs()
    
    # Find highly correlated pairs
    high_corr_pairs = []
    for i in range(len(corr_matrix.columns)):
        for j in range(i+1, len(corr_matrix.columns)):
            corr_val = corr_matrix.iloc[i, j]
            if corr_val > 0.95:  # Very high correlation
                high_corr_pairs.append((
                    corr_matrix.columns[i],
                    corr_matrix.columns[j],
                    corr_val
                ))
    
    print(f"\nHighly Correlated Feature Pairs (>0.95):")
    if len(high_corr_pairs) == 0:
        print("  ✅ No highly correlated feature pairs found")
    else:
        print(f"  ⚠️  {len(high_corr_pairs)} highly correlated pairs:")
        for feat1, feat2, corr in sorted(high_corr_pairs, key=lambda x: x[2], reverse=True)[:10]:
            print(f"    {feat1} <-> {feat2}: {corr:.4f}")
    
    # Feature importance based on target correlation
    if 'label_3cls' in df.columns:
        print(f"\nTop 10 Features by Target Correlation:")
        feature_importance = []
        for feat in numeric_features:
            try:
                corr = abs(df[feat].corr(df['label_3cls']))
                if not np.isnan(corr):
                    feature_importance.append((feat, corr))
            except:
                continue
        
        feature_importance.sort(key=lambda x: x[1], reverse=True)
        
        for i, (feat, corr) in enumerate(feature_importance[:10], 1):
            print(f"    {i:2d}. {feat}: {corr:.4f}")


def analyze_temporal_patterns(df):
    """Analyze temporal patterns if timestamps are available."""
    print(f"\n📅 TEMPORAL ANALYSIS")
    print("-" * 30)
    
    # Look for timestamp columns
    timestamp_cols = [col for col in df.columns if 'time' in col.lower() or 'date' in col.lower()]
    
    if len(timestamp_cols) == 0:
        print("No timestamp columns found")
        return
    
    print(f"Found timestamp columns: {timestamp_cols}")
    
    for col in timestamp_cols:
        print(f"\nAnalyzing {col}:")
        try:
            # Try to parse as datetime
            timestamps = pd.to_datetime(df[col], errors='coerce')
            valid_timestamps = timestamps.dropna()
            
            if len(valid_timestamps) == 0:
                print(f"  No valid timestamps in {col}")
                continue
            
            print(f"  Valid timestamps: {len(valid_timestamps)}/{len(df)}")
            print(f"  Date range: {valid_timestamps.min()} to {valid_timestamps.max()}")
            print(f"  Time span: {(valid_timestamps.max() - valid_timestamps.min()).days} days")
            
            # Check for temporal clustering
            if len(valid_timestamps) > 1:
                time_diffs = valid_timestamps.sort_values().diff().dt.total_seconds() / 3600  # Hours
                large_gaps = (time_diffs > 24).sum()  # Gaps > 24 hours
                print(f"  Large gaps (>24h): {large_gaps}")
                
                if large_gaps > 10:
                    print("  ⚠️  Many large time gaps detected - data may be clustered")
        
        except Exception as e:
            print(f"  Error parsing {col}: {e}")


def analyze_outliers(df):
    """Analyze outliers in numeric features."""
    print(f"\n📊 OUTLIER ANALYSIS")
    print("-" * 30)
    
    numeric_features = df.select_dtypes(include=[np.number]).columns
    if 'label_3cls' in numeric_features:
        numeric_features = numeric_features.drop('label_3cls')
    
    outlier_summary = []
    
    for feat in numeric_features[:20]:  # Analyze first 20 features
        try:
            Q1 = df[feat].quantile(0.25)
            Q3 = df[feat].quantile(0.75)
            IQR = Q3 - Q1
            
            if IQR == 0:
                continue  # Skip constant features
            
            lower_bound = Q1 - 1.5 * IQR
            upper_bound = Q3 + 1.5 * IQR
            
            outliers = ((df[feat] < lower_bound) | (df[feat] > upper_bound)).sum()
            outlier_pct = (outliers / len(df)) * 100
            
            if outliers > 0:
                outlier_summary.append((feat, outliers, outlier_pct))
        
        except Exception as e:
            continue
    
    # Sort by outlier percentage
    outlier_summary.sort(key=lambda x: x[2], reverse=True)
    
    print(f"Features with Outliers (IQR method):")
    if len(outlier_summary) == 0:
        print("  ✅ No outliers detected in analyzed features")
    else:
        print(f"  Top 10 features with outliers:")
        for feat, count, pct in outlier_summary[:10]:
            print(f"    {feat}: {count} ({pct:.1f}%)")
        
        if outlier_summary[0][2] > 20:
            print("  ⚠️  Some features have >20% outliers - consider robust scaling")


def generate_summary_report(df):
    """Generate a summary report."""
    print(f"\n📋 SUMMARY REPORT")
    print("=" * 30)
    
    # Basic stats
    print(f"Dataset Size: {len(df):,} samples, {len(df.columns)} features")
    
    # Memory usage
    memory_mb = df.memory_usage(deep=True).sum() / 1024**2
    print(f"Memory Usage: {memory_mb:.1f} MB")
    
    # Feature types
    numeric_count = len(df.select_dtypes(include=[np.number]).columns)
    categorical_count = len(df.select_dtypes(include=['object', 'category']).columns)
    print(f"Feature Types: {numeric_count} numeric, {categorical_count} categorical")
    
    # Data quality score (simple heuristic)
    quality_score = 100.0
    
    # Deduct for missing values
    missing_pct = (df.isnull().sum().sum() / (len(df) * len(df.columns))) * 100
    quality_score -= missing_pct * 2
    
    # Deduct for duplicates
    duplicate_pct = (df.duplicated().sum() / len(df)) * 100
    quality_score -= duplicate_pct * 3
    
    # Deduct for constant features
    numeric_cols = df.select_dtypes(include=[np.number]).columns
    constant_count = sum(1 for col in numeric_cols if df[col].nunique() <= 1)
    constant_pct = (constant_count / len(numeric_cols)) * 100 if len(numeric_cols) > 0 else 0
    quality_score -= constant_pct * 2
    
    quality_score = max(0, quality_score)
    
    print(f"Data Quality Score: {quality_score:.1f}/100")
    
    if quality_score < 70:
        print("  ❌ Poor data quality detected")
    elif quality_score < 85:
        print("  ⚠️  Moderate data quality")
    else:
        print("  ✅ Good data quality")
    
    # Recommendations
    print(f"\n💡 RECOMMENDATIONS:")
    
    if missing_pct > 5:
        print("  • Address missing values (imputation or removal)")
    
    if duplicate_pct > 1:
        print("  • Remove duplicate rows")
    
    if constant_count > 0:
        print("  • Remove constant features")
    
    # Class balance check
    if 'label_3cls' in df.columns:
        class_counts = df['label_3cls'].value_counts()
        imbalance_ratio = class_counts.max() / class_counts.min()
        if imbalance_ratio > 3:
            print("  • Address class imbalance (weights, SMOTE, resampling)")
    
    print("  • Consider feature selection to reduce dimensionality")
    print("  • Use cross-validation for robust model evaluation")
    print("  • Apply regularization to prevent overfitting")


def create_visualizations(df):
    """Create basic visualizations."""
    print(f"\n📈 CREATING VISUALIZATIONS")
    print("-" * 30)
    
    # Create output directory
    os.makedirs('analysis_plots', exist_ok=True)
    
    try:
        # Class distribution plot
        if 'label_3cls' in df.columns:
            plt.figure(figsize=(8, 6))
            class_counts = df['label_3cls'].value_counts().sort_index()
            plt.bar(class_counts.index, class_counts.values)
            plt.title('Class Distribution')
            plt.xlabel('Class')
            plt.ylabel('Count')
            plt.xticks([0, 1, 2], ['Negative', 'Neutral', 'Positive'])
            plt.savefig('analysis_plots/class_distribution.png', dpi=300, bbox_inches='tight')
            plt.close()
            print("  ✅ Created class_distribution.png")
        
        # Feature correlation heatmap (top features)
        numeric_features = df.select_dtypes(include=[np.number]).columns
        if len(numeric_features) > 1:
            # Select top 15 features by variance
            feature_vars = df[numeric_features].var().sort_values(ascending=False)
            top_features = feature_vars.head(15).index
            
            plt.figure(figsize=(12, 10))
            corr_matrix = df[top_features].corr()
            sns.heatmap(corr_matrix, annot=False, cmap='coolwarm', center=0,
                       square=True, fmt='.2f')
            plt.title('Feature Correlation Heatmap (Top 15 by Variance)')
            plt.tight_layout()
            plt.savefig('analysis_plots/correlation_heatmap.png', dpi=300, bbox_inches='tight')
            plt.close()
            print("  ✅ Created correlation_heatmap.png")
        
        print(f"  📁 Plots saved to: analysis_plots/")
    
    except Exception as e:
        print(f"  ❌ Error creating visualizations: {e}")


def main():
    """Main analysis function."""
    try:
        # Load and analyze the dataset
        df = analyze_feature_dataset()
        if df is None:
            return
        
        # Run all analyses
        analyze_data_quality(df)
        detect_potential_leakage(df)
        analyze_feature_correlations(df)
        analyze_temporal_patterns(df)
        analyze_outliers(df)
        
        # Create visualizations
        create_visualizations(df)
        
        # Generate summary report
        generate_summary_report(df)
        
        print(f"\n✅ Analysis complete!")
        
    except Exception as e:
        print(f"❌ Analysis failed: {e}")
        import traceback
        traceback.print_exc()


if __name__ == "__main__":
    main() 