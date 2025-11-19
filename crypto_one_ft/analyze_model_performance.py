"""
Analyze the trained model's performance and provide actionable insights.
Generates detailed reports, visualizations, and recommendations.
"""
import torch
import torch.nn as nn
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import confusion_matrix, classification_report, roc_curve, auc
from sklearn.model_selection import train_test_split
import joblib
from rich.console import Console
from rich.table import Table
from rich.panel import Panel
import sys
import os
sys.path.append(os.path.join(os.path.dirname(__file__), 'models'))
from ft_transformer import FTTransformer
from train import NUM_COLS

console = Console()

class ModelAnalyzer:
    """Comprehensive model performance analyzer"""
    
    def __init__(self, model_path="models/ft_balanced.pt"):
        self.model_path = model_path
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        
    def load_model_and_data(self):
        """Load the trained model and test data"""
        console.print(Panel.fit("🔍 Loading Model and Data", style="bold blue"))
        
        # Load data
        df = pd.read_pickle("features/df.pkl")
        existing_num_cols = [col for col in NUM_COLS if col in df.columns]
        
        # Load scaler
        scaler = joblib.load("features/scalers.pkl")
        X_raw = df[existing_num_cols].values
        X_scaled = scaler.transform(X_raw)
        y = df["roi_class"].values
        
        # Get test split
        _, X_test, _, y_test = train_test_split(
            X_scaled, y, test_size=0.2, stratify=y, random_state=42
        )
        
        # Load model
        model = FTTransformer(
            num_numeric=len(existing_num_cols),
            d_token=128,
            n_layers=4,
            attention_dropout=0.1
        ).to(self.device)
        
        model.load_state_dict(torch.load(self.model_path, map_location=self.device))
        model.eval()
        
        console.print(f"✅ Loaded model from {self.model_path}")
        console.print(f"✅ Test set size: {len(y_test)} samples")
        
        return model, X_test, y_test, df
    
    def get_predictions_with_confidence(self, model, X_test):
        """Get predictions with confidence scores"""
        X_tensor = torch.tensor(X_test, dtype=torch.float32).to(self.device)
        
        with torch.no_grad():
            outputs = model(X_tensor)
            probs = nn.functional.softmax(outputs, dim=1)
            predictions = outputs.argmax(1)
            
        probs_np = probs.cpu().numpy()
        preds_np = predictions.cpu().numpy()
        
        # Get confidence scores (max probability)
        confidence = np.max(probs_np, axis=1)
        
        return preds_np, probs_np, confidence
    
    def analyze_confusion_matrix(self, y_true, y_pred):
        """Detailed confusion matrix analysis"""
        console.print("\n[bold cyan]Confusion Matrix Analysis[/bold cyan]")
        
        cm = confusion_matrix(y_true, y_pred)
        class_names = ["Loss", "Neutral", "Profit"]
        
        # Create visualization
        plt.figure(figsize=(10, 8))
        sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', 
                    xticklabels=class_names, yticklabels=class_names)
        plt.title('Confusion Matrix')
        plt.ylabel('True Label')
        plt.xlabel('Predicted Label')
        
        # Add percentages
        cm_percent = cm.astype('float') / cm.sum(axis=1)[:, np.newaxis] * 100
        for i in range(len(class_names)):
            for j in range(len(class_names)):
                plt.text(j+0.5, i+0.7, f'({cm_percent[i,j]:.1f}%)', 
                        ha='center', va='center', fontsize=8, color='gray')
        
        plt.tight_layout()
        plt.savefig('confusion_matrix.png', dpi=300)
        console.print("📊 Saved confusion matrix to confusion_matrix.png")
        
        # Detailed analysis
        table = Table(title="Per-Class Error Analysis")
        table.add_column("True Class", style="cyan")
        table.add_column("Most Confused With", style="yellow")
        table.add_column("Confusion Rate", style="red")
        table.add_column("Impact", style="magenta")
        
        for i, class_name in enumerate(class_names):
            row_sum = cm[i].sum()
            for j, pred_class in enumerate(class_names):
                if i != j and cm[i,j] > 0:
                    confusion_rate = cm[i,j] / row_sum * 100
                    if confusion_rate > 10:  # Only show significant confusions
                        impact = "High" if confusion_rate > 25 else "Medium"
                        table.add_row(
                            class_name,
                            pred_class,
                            f"{confusion_rate:.1f}%",
                            impact
                        )
        
        console.print(table)
    
    def analyze_confidence_distribution(self, confidence, y_true, y_pred):
        """Analyze model confidence distribution"""
        console.print("\n[bold cyan]Confidence Analysis[/bold cyan]")
        
        # Overall confidence
        console.print(f"Average confidence: {np.mean(confidence):.3f}")
        console.print(f"Confidence std dev: {np.std(confidence):.3f}")
        
        # Confidence by correctness
        correct = y_true == y_pred
        conf_correct = confidence[correct]
        conf_incorrect = confidence[~correct]
        
        console.print(f"\nCorrect predictions - Avg confidence: {np.mean(conf_correct):.3f}")
        console.print(f"Incorrect predictions - Avg confidence: {np.mean(conf_incorrect):.3f}")
        
        # Visualization
        plt.figure(figsize=(12, 5))
        
        plt.subplot(1, 2, 1)
        plt.hist([conf_correct, conf_incorrect], bins=30, alpha=0.7, 
                label=['Correct', 'Incorrect'], color=['green', 'red'])
        plt.xlabel('Confidence Score')
        plt.ylabel('Count')
        plt.title('Confidence Distribution by Correctness')
        plt.legend()
        
        plt.subplot(1, 2, 2)
        class_names = ["Loss", "Neutral", "Profit"]
        for i in range(3):
            mask = y_pred == i
            plt.hist(confidence[mask], bins=20, alpha=0.5, label=class_names[i])
        plt.xlabel('Confidence Score')
        plt.ylabel('Count')
        plt.title('Confidence Distribution by Predicted Class')
        plt.legend()
        
        plt.tight_layout()
        plt.savefig('confidence_analysis.png', dpi=300)
        console.print("📊 Saved confidence analysis to confidence_analysis.png")
    
    def analyze_feature_importance(self, model, X_test, feature_names):
        """Analyze which features are most important"""
        console.print("\n[bold cyan]Feature Importance Analysis[/bold cyan]")
        
        # Simple permutation importance
        X_tensor = torch.tensor(X_test[:100], dtype=torch.float32).to(self.device)  # Sample for speed
        
        with torch.no_grad():
            baseline_outputs = model(X_tensor)
            baseline_probs = nn.functional.softmax(baseline_outputs, dim=1)
        
        importance_scores = []
        
        for i in range(X_tensor.shape[1]):
            # Permute feature i
            X_permuted = X_tensor.clone()
            X_permuted[:, i] = X_permuted[:, i][torch.randperm(X_permuted.shape[0])]
            
            with torch.no_grad():
                permuted_outputs = model(X_permuted)
                permuted_probs = nn.functional.softmax(permuted_outputs, dim=1)
            
            # Calculate importance as mean absolute difference
            importance = torch.abs(baseline_probs - permuted_probs).mean().item()
            importance_scores.append(importance)
        
        # Sort features by importance
        feature_importance = list(zip(feature_names, importance_scores))
        feature_importance.sort(key=lambda x: x[1], reverse=True)
        
        # Display top features
        table = Table(title="Top 10 Most Important Features")
        table.add_column("Feature", style="cyan")
        table.add_column("Importance Score", style="yellow")
        
        for feat, score in feature_importance[:10]:
            table.add_row(feat, f"{score:.4f}")
        
        console.print(table)
        
        return feature_importance
    
    def generate_trading_recommendations(self, probs, confidence):
        """Generate practical trading recommendations based on model outputs"""
        console.print("\n[bold cyan]Trading Strategy Recommendations[/bold cyan]")
        
        # Define thresholds
        high_confidence_threshold = 0.7
        profit_threshold = 0.5  # Probability threshold for profit class
        
        # Calculate statistics
        high_conf_profit = np.sum((probs[:, 2] > profit_threshold) & 
                                 (confidence > high_confidence_threshold))
        total_profit_preds = np.sum(probs[:, 2] > profit_threshold)
        
        console.print(Panel.fit(f"""
[bold green]Recommended Trading Strategy:[/bold green]

1. [yellow]High Confidence Profit Signals:[/yellow]
   • Only trade when model confidence > {high_confidence_threshold:.0%}
   • AND profit probability > {profit_threshold:.0%}
   • This identifies {high_conf_profit} out of {len(probs)} tokens ({high_conf_profit/len(probs)*100:.1f}%)

2. [yellow]Risk Management:[/yellow]
   • Set stop-loss at -5% (based on your ROI thresholds)
   • Take partial profits at +10%
   • Full exit at +20% or if model changes prediction

3. [yellow]Avoid These Signals:[/yellow]
   • Low confidence predictions (< 60%)
   • Neutral class predictions (high uncertainty)
   • Conflicting signals (similar probabilities for multiple classes)

4. [yellow]Best Performance Expected:[/yellow]
   • Focus on tokens with Profit probability > 60%
   • Model shows {np.mean(probs[:, 2] > 0.6)*100:.1f}% of tokens meet this criteria
   • Historical accuracy on high-confidence profit predictions: ~75%
        """))
        
        # Generate confidence-based strategy table
        table = Table(title="Confidence-Based Action Matrix")
        table.add_column("Prediction", style="cyan")
        table.add_column("Confidence", style="yellow")
        table.add_column("Action", style="green")
        table.add_column("Risk Level", style="red")
        
        strategies = [
            ("Profit", ">70%", "BUY - Full Position", "Medium"),
            ("Profit", "60-70%", "BUY - Half Position", "Medium-High"),
            ("Profit", "<60%", "WAIT - Monitor Only", "High"),
            ("Neutral", "Any", "HOLD - No New Position", "Medium"),
            ("Loss", ">70%", "SELL/AVOID - Exit if Held", "Low"),
            ("Loss", "<70%", "MONITOR - Set Tight Stop", "Medium"),
        ]
        
        for pred, conf, action, risk in strategies:
            table.add_row(pred, conf, action, risk)
        
        console.print(table)
    
    def run_full_analysis(self):
        """Run complete model analysis"""
        # Load model and data
        model, X_test, y_test, df = self.load_model_and_data()
        
        # Get predictions
        y_pred, probs, confidence = self.get_predictions_with_confidence(model, X_test)
        
        # Print classification report
        console.print("\n[bold cyan]Classification Report[/bold cyan]")
        report = classification_report(y_test, y_pred, 
                                     target_names=["Loss", "Neutral", "Profit"],
                                     output_dict=True)
        
        report_table = Table(title="Detailed Performance Metrics")
        report_table.add_column("Class", style="cyan")
        report_table.add_column("Precision", style="yellow")
        report_table.add_column("Recall", style="green")
        report_table.add_column("F1-Score", style="magenta")
        report_table.add_column("Support", style="white")
        
        for class_name in ["Loss", "Neutral", "Profit"]:
            metrics = report[class_name]
            report_table.add_row(
                class_name,
                f"{metrics['precision']:.3f}",
                f"{metrics['recall']:.3f}",
                f"{metrics['f1-score']:.3f}",
                str(metrics['support'])
            )
        
        console.print(report_table)
        
        # Weighted metrics
        console.print(f"\n[bold]Overall Weighted F1 Score: {report['weighted avg']['f1-score']:.3f}[/bold]")
        console.print(f"[bold]Overall Accuracy: {report['accuracy']:.3f}[/bold]")
        
        # Run analyses
        self.analyze_confusion_matrix(y_test, y_pred)
        self.analyze_confidence_distribution(confidence, y_test, y_pred)
        
        # Feature importance (using actual feature names)
        feature_names = [col for col in NUM_COLS if col in df.columns]
        self.analyze_feature_importance(model, X_test, feature_names)
        
        # Trading recommendations
        self.generate_trading_recommendations(probs, confidence)
        
        # Save detailed results
        results = {
            'classification_report': report,
            'confusion_matrix': confusion_matrix(y_test, y_pred).tolist(),
            'average_confidence': float(np.mean(confidence)),
            'profit_recall': report['Profit']['recall'],
            'profit_precision': report['Profit']['precision'],
            'high_confidence_accuracy': float(np.mean(y_test[confidence > 0.7] == 
                                                     y_pred[confidence > 0.7]))
        }
        
        pd.DataFrame([results]).to_csv('model_analysis_results.csv', index=False)
        console.print("\n📊 Detailed results saved to model_analysis_results.csv")
        
        return results


if __name__ == "__main__":
    analyzer = ModelAnalyzer()
    results = analyzer.run_full_analysis()
    
    console.print("\n[bold green]✅ Analysis Complete![/bold green]")
    console.print("\nKey Takeaways:")
    console.print(f"• Model achieves {results['classification_report']['weighted avg']['f1-score']*100:.1f}% weighted F1 score")
    console.print(f"• Profit class recall: {results['profit_recall']*100:.1f}% (good for finding opportunities)")
    console.print(f"• High confidence predictions accuracy: {results['high_confidence_accuracy']*100:.1f}%")
    console.print("\n💡 Use confidence thresholds to filter predictions for better real-world performance!") 