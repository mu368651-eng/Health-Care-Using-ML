"""
Diabetes Progression Prediction - Batch Prediction
Predict on CSV file or generate sample predictions.
"""
import joblib
import pandas as pd
import numpy as np
import sys

def load_model(target='progression'):
    """Load the trained model and preprocessors"""
    model_data = joblib.load(f'diabetes_{target}_model.pkl')
    return model_data

def preprocess_input(data, preprocessor, feature_names):
    """Preprocess input data using saved preprocessor"""
    df = pd.DataFrame(data)
    
    # Ensure all features are present
    for feat in feature_names:
        if feat not in df.columns:
            raise ValueError(f"Missing feature: {feat}")
    
    # Reorder columns to match training
    df = df[feature_names]
    
    # Transform using preprocessor
    X_transformed = preprocessor.transform(df)
    
    return X_transformed

def predict_batch(input_file=None, output_file='predictions.csv', target='progression'):
    """Make batch predictions on CSV file"""
    model_data = load_model(target)
    model = model_data['model']
    preprocessor = model_data['preprocessor']
    target_encoder = model_data['target_encoder']
    feature_names = model_data['feature_names']
    
    if input_file:
        # Load data from CSV
        df = pd.read_csv(input_file)
        print(f"Loaded {len(df)} samples from {input_file}")
    else:
        # Generate sample data for demonstration
        print("No input file provided. Generating sample predictions...")
        np.random.seed(123)
        n_samples = 10
        
        sample_data = []
        for i in range(n_samples):
            sample = {
                'age': np.random.randint(30, 80),
                'sex': np.random.choice(['M', 'F']),
                'ethnicity': np.random.choice(['White', 'Black', 'Hispanic', 'Asian', 'Other']),
                'dm_type': np.random.choice(['Type 1', 'Type 2'], p=[0.1, 0.9]),
                'dm_duration': round(np.random.exponential(8), 1),
                'hba1c_baseline': round(np.random.normal(7.8, 1.5), 1),
                'fpg_baseline': round(np.random.normal(150, 50), 1),
                'bmi': round(np.random.normal(31, 6), 1),
                'htn': np.random.choice([0, 1], p=[0.4, 0.6]),
                'dyslipidemia': np.random.choice([0, 1], p=[0.45, 0.55]),
                'ckd': np.random.choice([0, 1], p=[0.8, 0.2]),
                'cvd': np.random.choice([0, 1], p=[0.85, 0.15]),
                'obesity': np.random.choice([0, 1], p=[0.4, 0.6]),
                'metformin': np.random.choice([0, 1], p=[0.3, 0.7]),
                'sulfonylurea': np.random.choice([0, 1], p=[0.6, 0.4]),
                'insulin': np.random.choice([0, 1], p=[0.7, 0.3]),
                'sglt2': np.random.choice([0, 1], p=[0.75, 0.25]),
                'glp1': np.random.choice([0, 1], p=[0.8, 0.2]),
                'dpp4': np.random.choice([0, 1], p=[0.7, 0.3]),
                'adherence': np.random.randint(0, 101),
                'physical_activity': np.random.choice(['sedentary', 'light', 'moderate', 'vigorous']),
                'smoking': np.random.choice(['never', 'former', 'current']),
                'alcohol': np.random.choice(['none', 'light', 'moderate', 'heavy']),
                'diet_quality': np.random.choice(['poor', 'fair', 'good', 'excellent']),
                'ldl': np.random.randint(50, 200),
                'hdl': np.random.randint(25, 80),
                'triglycerides': np.random.randint(50, 400),
                'egfr': np.random.randint(30, 120),
                'uacr': round(np.random.lognormal(1.5, 1.5), 1),
                'sbp': np.random.randint(100, 180),
                'dbp': np.random.randint(60, 110),
                'followup_months': np.random.choice([6, 12, 18, 24])
            }
            sample_data.append(sample)
        
        df = pd.DataFrame(sample_data)
    
    # Preprocess
    X_transformed = preprocess_input(df, preprocessor, feature_names)
    
    # Predict
    predictions = model.predict(X_transformed)
    probabilities = model.predict_proba(X_transformed)
    
    # Decode predictions
    pred_labels = target_encoder.inverse_transform(predictions)
    
    # Create results DataFrame
    results = df.copy()
    results['prediction'] = pred_labels
    
    # Add probability columns for each class
    for i, cls in enumerate(target_encoder.classes_):
        results[f'prob_{cls}'] = probabilities[:, i]
    
    results['confidence'] = probabilities.max(axis=1)
    
    # Save results
    results.to_csv(output_file, index=False)
    print(f"Predictions saved to {output_file}")
    
    # Print summary
    print(f"\nPrediction Summary:")
    print(f"  Total samples: {len(results)}")
    for cls in target_encoder.classes_:
        count = sum(pred_labels == cls)
        avg_conf = results[results['prediction'] == cls]['confidence'].mean()
        print(f"  {cls}: {count} (avg confidence: {avg_conf:.3f})")
    
    return results

def predict_single(patient_data, target='progression'):
    """Predict for a single patient"""
    model_data = load_model(target)
    model = model_data['model']
    preprocessor = model_data['preprocessor']
    target_encoder = model_data['target_encoder']
    feature_names = model_data['feature_names']
    
    X_transformed = preprocess_input([patient_data], preprocessor, feature_names)
    prediction = model.predict(X_transformed)[0]
    probability = model.predict_proba(X_transformed)[0]
    
    pred_label = target_encoder.inverse_transform([prediction])[0]
    
    prob_dict = {cls: float(probability[i]) for i, cls in enumerate(target_encoder.classes_)}
    
    result = {
        'prediction': pred_label,
        'probabilities': prob_dict,
        'confidence': float(probability.max())
    }
    
    return result

if __name__ == "__main__":
    target = 'progression'
    if len(sys.argv) > 1 and not sys.argv[1].startswith('-'):
        # Check if first arg is target or file
        if sys.argv[1] in ['progression', 'complication']:
            target = sys.argv[1]
            file_args = sys.argv[2:]
        else:
            file_args = sys.argv[1:]
    else:
        file_args = []
    
    if file_args:
        input_file = file_args[0]
        output_file = file_args[1] if len(file_args) > 1 else 'predictions.csv'
        predict_batch(input_file, output_file, target)
    else:
        predict_batch(target=target)