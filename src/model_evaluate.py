"""
model_evaluate.py
-----------------
Evaluate trained ML models and generate comprehensive performance metrics.
"""

import pandas as pd
import numpy as np
import joblib
from pathlib import Path
from sklearn.metrics import (classification_report, confusion_matrix, 
                           roc_curve, auc, precision_recall_curve)
import matplotlib.pyplot as plt
import seaborn as sns
import json

# Configure paths
DATA_PATH = Path("data/processed/diabetes_processed.csv")
MODEL_DIR = Path("models")
REPORT_DIR = Path("reports/figures")
METRICS_DIR = Path("reports/metrics")

def setup_directories():
    """Create necessary directories"""
    for directory in [REPORT_DIR, METRICS_DIR]:
        directory.mkdir(parents=True, exist_ok=True)

def load_data_and_models():
    """Load test data and trained models"""
    print("Loading data and models...")
    
    # Load data
    df = pd.read_csv(DATA_PATH)
    X = df.drop('Outcome', axis=1)
    y = df['Outcome']
    
    # Load all trained models
    models = {}
    for model_file in MODEL_DIR.glob("*.joblib"):
        model_name = model_file.stem
        models[model_name] = joblib.load(model_file)
        print(f"Loaded model: {model_name}")
    
    return X, y, models

def evaluate_single_model(model, model_name, X, y):
    """Comprehensive evaluation for a single model"""
    print(f"\nEvaluating {model_name}...")
    
    # Predictions
    y_pred = model.predict(X)
    y_pred_proba = model.predict_proba(X)[:, 1] if hasattr(model, "predict_proba") else None
    
    # Classification report
    report = classification_report(y, y_pred, output_dict=True)
    
    # Confusion matrix
    cm = confusion_matrix(y, y_pred)
    
    # Additional metrics
    from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score
    
    metrics = {
        'accuracy': accuracy_score(y, y_pred),
        'precision': precision_score(y, y_pred),
        'recall': recall_score(y, y_pred),
        'f1_score': f1_score(y, y_pred),
    }
    
    if y_pred_proba is not None:
        metrics['roc_auc'] = roc_auc_score(y, y_pred_proba)
        fpr, tpr, _ = roc_curve(y, y_pred_proba)
        roc_auc = auc(fpr, tpr)
        precision, recall, _ = precision_recall_curve(y, y_pred_proba)
        pr_auc = auc(recall, precision)
        metrics['pr_auc'] = pr_auc
    else:
        fpr, tpr, roc_auc = None, None, None
        precision, recall, pr_auc = None, None, None
    
    return {
        'model_name': model_name,
        'predictions': y_pred,
        'probabilities': y_pred_proba,
        'classification_report': report,
        'confusion_matrix': cm,
        'metrics': metrics,
        'roc_curve': (fpr, tpr, roc_auc) if y_pred_proba is not None else None,
        'pr_curve': (precision, recall, pr_auc) if y_pred_proba is not None else None
    }

def plot_roc_curves(evaluation_results, save_path):
    """Plot ROC curves for all models"""
    plt.figure(figsize=(10, 8))
    
    for result in evaluation_results:
        if result['roc_curve'] is not None:
            fpr, tpr, roc_auc = result['roc_curve']
            plt.plot(fpr, tpr, label=f"{result['model_name']} (AUC = {roc_auc:.3f})")
    
    plt.plot([0, 1], [0, 1], 'k--', label='Random Classifier')
    plt.xlim([0.0, 1.0])
    plt.ylim([0.0, 1.05])
    plt.xlabel('False Positive Rate')
    plt.ylabel('True Positive Rate')
    plt.title('ROC Curves - Model Comparison')
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(save_path / "roc_curves.png", dpi=200)
    plt.close()

def plot_pr_curves(evaluation_results, save_path):
    """Plot Precision-Recall curves for all models"""
    plt.figure(figsize=(10, 8))
    
    for result in evaluation_results:
        if result['pr_curve'] is not None:
            precision, recall, pr_auc = result['pr_curve']
            plt.plot(recall, precision, label=f"{result['model_name']} (AUC = {pr_auc:.3f})")
    
    plt.xlabel('Recall')
    plt.ylabel('Precision')
    plt.title('Precision-Recall Curves - Model Comparison')
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(save_path / "pr_curves.png", dpi=200)
    plt.close()

def plot_confusion_matrices(evaluation_results, save_path):
    """Plot confusion matrices for all models"""
    n_models = len(evaluation_results)
    fig, axes = plt.subplots(2, 3, figsize=(15, 10))
    axes = axes.ravel()
    
    for i, result in enumerate(evaluation_results):
        if i < len(axes):
            cm = result['confusion_matrix']
            sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', ax=axes[i],
                       xticklabels=['No Diabetes', 'Diabetes'],
                       yticklabels=['No Diabetes', 'Diabetes'])
            axes[i].set_title(f'{result["model_name"]}\nAccuracy: {result["metrics"]["accuracy"]:.3f}')
            axes[i].set_xlabel('Predicted')
            axes[i].set_ylabel('Actual')
    
    # Remove empty subplots
    for i in range(n_models, len(axes)):
        fig.delaxes(axes[i])
    
    plt.tight_layout()
    plt.savefig(save_path / "confusion_matrices_comparison.png", dpi=200)
    plt.close()

def save_detailed_reports(evaluation_results, save_path):
    """Save detailed evaluation reports"""
    # Metrics comparison
    metrics_comparison = []
    
    for result in evaluation_results:
        model_metrics = {
            'model': result['model_name'],
            **result['metrics']
        }
        metrics_comparison.append(model_metrics)
    
    metrics_df = pd.DataFrame(metrics_comparison)
    metrics_df.to_csv(save_path / "detailed_metrics_comparison.csv", index=False)
    
    # Individual model reports
    for result in evaluation_results:
        model_name = result['model_name']
        
        # Save classification report
        report_df = pd.DataFrame(result['classification_report']).transpose()
        report_df.to_csv(save_path / f"classification_report_{model_name}.csv")
        
        # Save confusion matrix
        cm_df = pd.DataFrame(result['confusion_matrix'],
                           index=['Actual No', 'Actual Yes'],
                           columns=['Predicted No', 'Predicted Yes'])
        cm_df.to_csv(save_path / f"confusion_matrix_{model_name}.csv")
        
        # Save metrics as JSON
        with open(save_path / f"metrics_{model_name}.json", 'w') as f:
            json.dump(result['metrics'], f, indent=2)
    
    return metrics_df

def generate_summary_report(metrics_df, save_path):
    """Generate a summary evaluation report"""
    best_accuracy = metrics_df.loc[metrics_df['accuracy'].idxmax()]
    best_roc_auc = metrics_df.loc[metrics_df['roc_auc'].idxmax()] if 'roc_auc' in metrics_df.columns else None
    
    report_content = f"""# Model Evaluation Summary Report

## Overview
Evaluated {len(metrics_df)} trained models on the diabetes dataset.

## Best Performing Models

### Highest Accuracy
- **Model**: {best_accuracy['model']}
- **Accuracy**: {best_accuracy['accuracy']:.4f}
- **Precision**: {best_accuracy['precision']:.4f}
- **Recall**: {best_accuracy['recall']:.4f}
- **F1-Score**: {best_accuracy['f1_score']:.4f}
"""

    if best_roc_auc is not None:
        report_content += f"""
### Highest ROC AUC
- **Model**: {best_roc_auc['model']}
- **ROC AUC**: {best_roc_auc['roc_auc']:.4f}
- **PR AUC**: {best_roc_auc.get('pr_auc', 'N/A')}
"""

    report_content += f"""
## Detailed Metrics
| Model | Accuracy | Precision | Recall | F1-Score | ROC AUC |
|-------|----------|-----------|--------|----------|---------|
"""
    
    for _, row in metrics_df.iterrows():
        report_content += f"| {row['model']} | {row['accuracy']:.4f} | {row['precision']:.4f} | {row['recall']:.4f} | {row['f1_score']:.4f} | {row.get('roc_auc', 'N/A')} |\n"

    report_content += """
## Recommendations
1. Consider the trade-off between precision and recall based on use case
2. For medical diagnosis, high recall might be more important
3. Evaluate model performance on different subgroups if demographic data available

---
*Report generated automatically by model evaluation pipeline*
"""
    
    with open(save_path / "evaluation_summary_report.md", 'w') as f:
        f.write(report_content)

def main():
    """Main evaluation function"""
    print("Starting model evaluation...")
    
    # Setup
    setup_directories()
    
    # Load data and models
    X, y, models = load_data_and_models()
    
    if not models:
        print("No models found for evaluation!")
        return
    
    # Evaluate all models
    evaluation_results = []
    
    for model_name, model in models.items():
        result = evaluate_single_model(model, model_name, X, y)
        evaluation_results.append(result)
        
        # Print quick results
        print(f"  Accuracy: {result['metrics']['accuracy']:.4f}")
        if 'roc_auc' in result['metrics']:
            print(f"  ROC AUC: {result['metrics']['roc_auc']:.4f}")
    
    # Generate visualizations
    print("\nGenerating visualizations...")
    plot_roc_curves(evaluation_results, REPORT_DIR)
    plot_pr_curves(evaluation_results, REPORT_DIR)
    plot_confusion_matrices(evaluation_results, REPORT_DIR)
    
    # Save detailed reports
    print("Saving detailed reports...")
    metrics_df = save_detailed_reports(evaluation_results, METRICS_DIR)
    
    # Generate summary report
    generate_summary_report(metrics_df, METRICS_DIR)
    
    print(f"\n✅ Evaluation complete!")
    print(f"📊 Visualizations saved to: {REPORT_DIR}")
    print(f"📋 Metrics saved to: {METRICS_DIR}")
    
    # Print summary
    print(f"\n📈 Model Performance Summary:")
    print(metrics_df[['model', 'accuracy', 'precision', 'recall', 'f1_score', 'roc_auc']].round(4))

if __name__ == "__main__":
    main()