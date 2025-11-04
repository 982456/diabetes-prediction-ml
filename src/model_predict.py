"""
model_predict.py
----------------
Load trained models and make predictions on new data.
"""

import pandas as pd
import numpy as np
import joblib
from pathlib import Path
from datetime import datetime
import warnings
warnings.filterwarnings('ignore')

# Configure paths
MODEL_DIR = Path("models")
DATA_PATH = Path("data/processed/diabetes_processed.csv")  # For reference
NEW_DATA_DIR = Path("data/external")
OUTPUT_DIR = Path("data/processed/predictions")

def setup_directories():
    """Create necessary directories"""
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

def load_models():
    """Load all trained models"""
    print("Loading trained models...")
    models = {}
    
    model_files = list(MODEL_DIR.glob("*.joblib"))
    if not model_files:
        raise FileNotFoundError(f"No trained models found in {MODEL_DIR}")
    
    for model_file in model_files:
        model_name = model_file.stem
        models[model_name] = joblib.load(model_file)
        print(f"  ✅ Loaded: {model_name}")
    
    return models

def load_new_data():
    """Load new data for prediction"""
    print("Looking for new data files...")
    
    data_files = list(NEW_DATA_DIR.glob("*.csv"))
    if not data_files:
        # Create sample new data if none exists
        print("No new data found. Creating sample data for demonstration...")
        sample_data = create_sample_data()
        sample_file = NEW_DATA_DIR / "new_patients_sample.csv"
        NEW_DATA_DIR.mkdir(parents=True, exist_ok=True)
        sample_data.to_csv(sample_file, index=False)
        data_files = [sample_file]
    
    return data_files

def create_sample_data():
    """Create sample new data for prediction"""
    # Sample data based on the original dataset structure
    sample_data = pd.DataFrame({
        'Pregnancies': [2, 5, 1, 3, 0],
        'Glucose': [120, 140, 90, 200, 85],
        'BloodPressure': [70, 80, 60, 90, 65],
        'SkinThickness': [25, 35, 20, 40, 18],
        'Insulin': [100, 150, 80, 250, 70],
        'BMI': [25.5, 32.1, 22.0, 35.5, 21.0],
        'DiabetesPedigreeFunction': [0.5, 0.8, 0.3, 1.2, 0.2],
        'Age': [25, 45, 30, 50, 22],
        'Age_Group': [0, 1, 0, 2, 0],  # Encoded categories
        'BMI_Category': [1, 2, 1, 3, 1],  # Encoded categories
        'Glucose_Category': [1, 2, 0, 2, 0],  # Encoded categories
        'BMI_Age_Interaction': [637.5, 1444.5, 660.0, 1775.0, 462.0],
        'Glucose_Insulin_Ratio': [1.2, 0.93, 1.125, 0.8, 1.214]
    })
    
    return sample_data

def validate_data_structure(new_data, reference_data):
    """Validate that new data has the same structure as training data"""
    print("Validating data structure...")
    
    # Check columns
    missing_cols = set(reference_data.columns) - set(new_data.columns)
    extra_cols = set(new_data.columns) - set(reference_data.columns)
    
    if missing_cols:
        print(f"⚠️  Missing columns: {missing_cols}")
        return False
    
    if extra_cols:
        print(f"⚠️  Extra columns (will be ignored): {extra_cols}")
    
    # Reorder columns to match training data
    new_data = new_data[reference_data.columns.tolist()]
    
    return True

def make_predictions(models, new_data):
    """Make predictions using all loaded models"""
    print("Making predictions...")
    
    all_predictions = {}
    
    for model_name, model in models.items():
        try:
            # Make predictions
            predictions = model.predict(new_data)
            probabilities = model.predict_proba(new_data) if hasattr(model, "predict_proba") else None
            
            all_predictions[model_name] = {
                'predictions': predictions,
                'probabilities': probabilities
            }
            
            print(f"  ✅ {model_name}: {len(predictions)} predictions made")
            
        except Exception as e:
            print(f"  ❌ {model_name}: Prediction failed - {e}")
    
    return all_predictions

def create_prediction_report(new_data, predictions, filename):
    """Create comprehensive prediction report"""
    print("Creating prediction report...")
    
    # Start with the original data
    report_df = new_data.copy()
    
    # Add predictions from each model
    for model_name, pred_data in predictions.items():
        report_df[f'{model_name}_prediction'] = pred_data['predictions']
        
        if pred_data['probabilities'] is not None:
            report_df[f'{model_name}_probability_0'] = pred_data['probabilities'][:, 0]
            report_df[f'{model_name}_probability_1'] = pred_data['probabilities'][:, 1]
            report_df[f'{model_name}_confidence'] = np.max(pred_data['probabilities'], axis=1)
    
    # Add consensus prediction (majority vote)
    prediction_columns = [f'{model_name}_prediction' for model_name in predictions.keys()]
    if prediction_columns:
        consensus_predictions = report_df[prediction_columns].mode(axis=1)[0]
        report_df['consensus_prediction'] = consensus_predictions
        report_df['agreement_count'] = report_df[prediction_columns].apply(
            lambda x: x.value_counts().max(), axis=1
        )
        report_df['agreement_ratio'] = report_df['agreement_count'] / len(prediction_columns)
    
    # Add risk categories based on consensus
    if 'consensus_prediction' in report_df.columns:
        risk_conditions = [
            report_df['consensus_prediction'] == 0,
            report_df['consensus_prediction'] == 1
        ]
        risk_choices = ['Low Risk', 'High Risk']
        report_df['risk_category'] = np.select(risk_conditions, risk_choices, default='Unknown')
    
    # Save the report
    output_path = OUTPUT_DIR / filename
    report_df.to_csv(output_path, index=False)
    
    return report_df, output_path

def generate_prediction_summary(report_df, output_path):
    """Generate a summary of predictions"""
    print("Generating prediction summary...")
    
    if 'consensus_prediction' in report_df.columns:
        summary = {
            'total_patients': len(report_df),
            'high_risk_patients': (report_df['consensus_prediction'] == 1).sum(),
            'low_risk_patients': (report_df['consensus_prediction'] == 0).sum(),
            'high_risk_percentage': (report_df['consensus_prediction'] == 1).mean() * 100,
            'average_confidence': report_df.get('agreement_ratio', pd.Series([1] * len(report_df))).mean() * 100,
            'timestamp': datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        }
    else:
        summary = {
            'total_patients': len(report_df),
            'timestamp': datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        }
    
    # Save summary
    summary_df = pd.DataFrame([summary])
    summary_path = OUTPUT_DIR / f"prediction_summary_{datetime.now().strftime('%Y%m%d_%H%M%S')}.csv"
    summary_df.to_csv(summary_path, index=False)
    
    return summary

def main():
    """Main prediction function"""
    print("Starting prediction pipeline...")
    print("=" * 50)
    
    try:
        # Setup
        setup_directories()
        
        # Load models
        models = load_models()
        
        # Load new data
        data_files = load_new_data()
        
        # Load reference data for validation
        reference_data = pd.read_csv(DATA_PATH)
        reference_features = reference_data.drop('Outcome', axis=1) if 'Outcome' in reference_data.columns else reference_data
        
        for data_file in data_files:
            print(f"\nProcessing: {data_file.name}")
            print("-" * 30)
            
            # Load new data
            new_data = pd.read_csv(data_file)
            
            # Validate structure
            if not validate_data_structure(new_data, reference_features):
                print(f"❌ Data structure validation failed for {data_file.name}")
                continue
            
            # Ensure we're using the same features as training
            new_data = new_data[reference_features.columns]
            
            # Make predictions
            predictions = make_predictions(models, new_data)
            
            if not predictions:
                print("❌ No predictions were made successfully")
                continue
            
            # Create report
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            output_filename = f"predictions_{data_file.stem}_{timestamp}.csv"
            
            report_df, output_path = create_prediction_report(new_data, predictions, output_filename)
            
            # Generate summary
            summary = generate_prediction_summary(report_df, output_path)
            
            print(f"\n✅ Predictions completed successfully!")
            print(f"📁 Prediction report: {output_path}")
            print(f"📊 Prediction summary:")
            print(f"   - Total patients: {summary['total_patients']}")
            if 'high_risk_patients' in summary:
                print(f"   - High risk patients: {summary['high_risk_patients']} ({summary['high_risk_percentage']:.1f}%)")
                print(f"   - Model agreement: {summary['average_confidence']:.1f}%")
            
            # Show sample of predictions
            print(f"\n📋 Sample predictions:")
            sample_cols = [col for col in report_df.columns if 'prediction' in col or 'risk' in col]
            if sample_cols:
                print(report_df[sample_cols].head().to_string())
        
        print("\n" + "=" * 50)
        print("🎯 PREDICTION PIPELINE COMPLETED SUCCESSFULLY!")
        print("=" * 50)
        
    except Exception as e:
        print(f"\n❌ Prediction pipeline failed: {e}")
        raise

if __name__ == "__main__":
    main()