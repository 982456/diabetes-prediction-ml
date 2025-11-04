"""
model_train.py
---------------
Train multiple ML models on the processed diabetes dataset.
"""

import pandas as pd
import numpy as np
import joblib
from pathlib import Path
from sklearn.model_selection import train_test_split, cross_val_score, StratifiedKFold
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.svm import SVC
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score, confusion_matrix
import matplotlib.pyplot as plt
import seaborn as sns

# Configure paths
DATA_PATH = Path("data/processed/diabetes_processed.csv")
MODEL_DIR = Path("models")
REPORT_DIR = Path("reports/figures")
METRICS_DIR = Path("reports/metrics")

def setup_directories():
    """Create necessary directories"""
    for directory in [MODEL_DIR, REPORT_DIR, METRICS_DIR]:
        directory.mkdir(parents=True, exist_ok=True)

def load_and_split_data(test_size: float = 0.2):
    """Load processed data and split into train/test sets"""
    print("Loading processed data...")
    df = pd.read_csv(DATA_PATH)
    
    X = df.drop('Outcome', axis=1)
    y = df['Outcome']
    
    print(f"Data shape: {X.shape}")
    print(f"Class distribution:\n{y.value_counts()}")
    
    # Split data
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, 
        test_size=test_size, 
        random_state=42, 
        stratify=y
    )
    
    print(f"Training set: {X_train.shape}")
    print(f"Test set: {X_test.shape}")
    
    return X_train, X_test, y_train, y_test

def initialize_models():
    """Initialize multiple ML models"""
    models = {
        'Logistic Regression': LogisticRegression(random_state=42, max_iter=1000),
        'Random Forest': RandomForestClassifier(n_estimators=100, random_state=42),
        'Gradient Boosting': GradientBoostingClassifier(n_estimators=100, random_state=42),
        'SVM': SVC(probability=True, random_state=42),
        'K-Nearest Neighbors': KNeighborsClassifier(n_neighbors=5)
    }
    return models

def evaluate_model(model, X_train, X_test, y_train, y_test, model_name):
    """Evaluate a single model and return metrics"""
    # Train model
    model.fit(X_train, y_train)
    
    # Predictions
    y_pred = model.predict(X_test)
    y_pred_proba = model.predict_proba(X_test)[:, 1] if hasattr(model, "predict_proba") else None
    
    # Calculate metrics
    metrics = {
        'accuracy': accuracy_score(y_test, y_pred),
        'precision': precision_score(y_test, y_pred),
        'recall': recall_score(y_test, y_pred),
        'f1': f1_score(y_test, y_pred),
    }
    
    if y_pred_proba is not None:
        metrics['roc_auc'] = roc_auc_score(y_test, y_pred_proba)
    
    # Cross-validation scores
    cv_scores = cross_val_score(model, X_train, y_train, cv=StratifiedKFold(n_splits=5), scoring='roc_auc')
    metrics['cv_mean'] = cv_scores.mean()
    metrics['cv_std'] = cv_scores.std()
    
    # Confusion matrix
    cm = confusion_matrix(y_test, y_pred)
    
    return metrics, cm, model

def plot_confusion_matrix(cm, model_name, save_path):
    """Plot and save confusion matrix"""
    plt.figure(figsize=(6, 5))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', 
                xticklabels=['No Diabetes', 'Diabetes'],
                yticklabels=['No Diabetes', 'Diabetes'])
    plt.title(f'Confusion Matrix - {model_name}')
    plt.ylabel('True Label')
    plt.xlabel('Predicted Label')
    plt.tight_layout()
    plt.savefig(save_path / f"confusion_matrix_{model_name.lower().replace(' ', '_')}.png", dpi=200)
    plt.close()

def plot_model_comparison(results_df, save_path):
    """Plot model comparison"""
    metrics_to_plot = ['accuracy', 'precision', 'recall', 'f1', 'roc_auc']
    
    fig, axes = plt.subplots(2, 3, figsize=(15, 10))
    axes = axes.ravel()
    
    for i, metric in enumerate(metrics_to_plot):
        if i < len(axes):
            results_df.set_index('model')[metric].plot(kind='bar', ax=axes[i], color='skyblue')
            axes[i].set_title(f'{metric.upper()} Comparison')
            axes[i].set_ylabel(metric)
            axes[i].tick_params(axis='x', rotation=45)
    
    # Remove empty subplots
    for i in range(len(metrics_to_plot), len(axes)):
        fig.delaxes(axes[i])
    
    plt.tight_layout()
    plt.savefig(save_path / "model_comparison.png", dpi=200)
    plt.close()

def train_and_evaluate_models():
    """Main training and evaluation function"""
    print("Starting model training...")
    
    # Setup
    setup_directories()
    
    # Load data
    X_train, X_test, y_train, y_test = load_and_split_data()
    
    # Initialize models
    models = initialize_models()
    
    # Train and evaluate models
    results = []
    trained_models = {}
    
    for name, model in models.items():
        print(f"\nTraining {name}...")
        
        metrics, cm, trained_model = evaluate_model(model, X_train, X_test, y_train, y_test, name)
        
        # Store results
        results.append({
            'model': name,
            **metrics
        })
        
        # Store trained model
        trained_models[name] = trained_model
        
        # Save confusion matrix plot
        plot_confusion_matrix(cm, name, REPORT_DIR)
        
        # Save model
        model_path = MODEL_DIR / f"{name.lower().replace(' ', '_')}.joblib"
        joblib.dump(trained_model, model_path)
        print(f"Saved model: {model_path}")
        
        print(f"Performance:")
        for metric, value in metrics.items():
            if metric not in ['cv_mean', 'cv_std']:
                print(f"  {metric}: {value:.4f}")
    
    # Create results dataframe
    results_df = pd.DataFrame(results)
    results_df.to_csv(METRICS_DIR / "model_performance.csv", index=False)
    
    # Plot comparison
    plot_model_comparison(results_df, REPORT_DIR)
    
    # Find best model
    best_model_row = results_df.loc[results_df['roc_auc'].idxmax()]
    best_model_name = best_model_row['model']
    best_model = trained_models[best_model_name]
    
    print(f"\n🎯 Best Model: {best_model_name}")
    print(f"📊 ROC AUC: {best_model_row['roc_auc']:.4f}")
    print(f"🎯 Accuracy: {best_model_row['accuracy']:.4f}")
    
    # Save best model separately
    best_model_path = MODEL_DIR / "best_model.joblib"
    joblib.dump(best_model, best_model_path)
    print(f"💾 Best model saved: {best_model_path}")
    
    return results_df, trained_models

if __name__ == "__main__":
    results_df, models = train_and_evaluate_models()
    
    print("\n" + "="*50)
    print("MODEL TRAINING COMPLETE!")
    print("="*50)
    print("\nFinal Results:")
    print(results_df.round(4))