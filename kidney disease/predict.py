"""
Kidney Disease Prediction - Batch Prediction
Predict on CSV file or generate sample predictions.
"""
import joblib
import pandas as pd
import numpy as np
import sys

def load_model():
    """Load the trained model and preprocessors"""
    model_data = joblib.load('kidney_disease_model.pkl')
    # Determine class indices
    classes = model_data['target_encoder'].classes_
    ckd_idx = list(classes).index('ckd')
    notckd_idx = list(classes).index('notckd')
    model_data['ckd_idx'] = ckd_idx
    model_data['notckd_idx'] = notckd_idx
    return model_data

def preprocess_input(data, label_encoders, feature_names):
    """Preprocess input data using saved encoders"""
    df = pd.DataFrame(data)
    
    # Ensure all features are present
    for feat in feature_names:
        if feat not in df.columns:
            raise ValueError(f"Missing feature: {feat}")
    
    # Reorder columns to match training
    df = df[feature_names]
    
    # Encode categorical features
    for col, encoder in label_encoders.items():
        if col in df.columns:
            # Handle unseen categories
            df[col] = df[col].astype(str).apply(
                lambda x: encoder.transform([x])[0] if x in encoder.classes_ else -1
            )
    
    return df  # Return DataFrame to preserve feature names for StandardScaler

def predict_batch(input_file=None, output_file='predictions.csv'):
    """Make batch predictions on CSV file"""
    model_data = load_model()
    model = model_data['model']
    label_encoders = model_data['label_encoders']
    target_encoder = model_data['target_encoder']
    feature_names = model_data['feature_names']
    
    if input_file:
        # Load data from CSV
        df = pd.read_csv(input_file)
        print(f"Loaded {len(df)} samples from {input_file}")
        
        # Check if target column exists (for evaluation)
        has_target = 'class' in df.columns
        if has_target:
            y_true = df['class'].values
            df = df.drop('class', axis=1)
    else:
        # Generate sample data for demonstration (balanced mix)
        print("No input file provided. Generating sample predictions...")
        np.random.seed(123)
        n_samples = 10
        
        sample_data = []
        # Generate 5 healthy and 5 CKD-like patients
        for i in range(n_samples):
            if i < 5:
                # Healthy patient
                sample = {
                    'age': np.random.randint(20, 50),
                    'bp': np.random.randint(70, 120),
                    'sg': np.random.choice([1.005, 1.010, 1.015]),
                    'al': np.random.randint(0, 1),
                    'su': np.random.randint(0, 1),
                    'rbc': 'normal',
                    'pc': 'normal',
                    'pcc': 'notpresent',
                    'ba': 'notpresent',
                    'bgr': np.random.randint(70, 120),
                    'bu': np.random.randint(10, 40),
                    'sc': round(np.random.uniform(0.5, 1.2), 1),
                    'sod': np.random.randint(135, 145),
                    'pot': round(np.random.uniform(3.5, 5.0), 1),
                    'hemo': round(np.random.uniform(12.0, 16.0), 1),
                    'pcv': np.random.randint(38, 50),
                    'wc': np.random.randint(5000, 10000),
                    'rc': round(np.random.uniform(4.0, 6.0), 1),
                    'htn': 'no',
                    'dm': 'no',
                    'cad': 'no',
                    'appet': 'good',
                    'pe': 'no',
                    'ane': 'no'
                }
            else:
                # CKD patient
                sample = {
                    'age': np.random.randint(50, 85),
                    'bp': np.random.randint(130, 180),
                    'sg': np.random.choice([1.015, 1.020, 1.025]),
                    'al': np.random.randint(2, 5),
                    'su': np.random.randint(1, 5),
                    'rbc': np.random.choice(['normal', 'abnormal']),
                    'pc': np.random.choice(['normal', 'abnormal']),
                    'pcc': np.random.choice(['notpresent', 'present']),
                    'ba': np.random.choice(['notpresent', 'present']),
                    'bgr': np.random.randint(150, 350),
                    'bu': np.random.randint(60, 200),
                    'sc': round(np.random.uniform(2.0, 8.0), 1),
                    'sod': np.random.randint(120, 140),
                    'pot': round(np.random.uniform(4.5, 6.5), 1),
                    'hemo': round(np.random.uniform(7.0, 11.0), 1),
                    'pcv': np.random.randint(20, 35),
                    'wc': np.random.randint(8000, 18000),
                    'rc': round(np.random.uniform(2.0, 4.0), 1),
                    'htn': np.random.choice(['yes', 'no']),
                    'dm': np.random.choice(['yes', 'no']),
                    'cad': np.random.choice(['yes', 'no']),
                    'appet': np.random.choice(['good', 'poor']),
                    'pe': np.random.choice(['yes', 'no']),
                    'ane': np.random.choice(['yes', 'no'])
                }
            sample_data.append(sample)
        
        df = pd.DataFrame(sample_data)
        has_target = False
    
    # Preprocess
    X_df = preprocess_input(df, label_encoders, feature_names)
    
    # Predict
    predictions = model.predict(X_df)
    if hasattr(model, 'predict_proba'):
        proba = model.predict_proba(X_df)
        # Get probability of CKD (class 'ckd')
        ckd_idx = model_data['ckd_idx']
        probabilities = proba[:, ckd_idx]
    else:
        probabilities = None
    
    # Decode predictions
    pred_labels = target_encoder.inverse_transform(predictions)
    
    # Create results DataFrame
    results = df.copy()
    results['prediction'] = pred_labels
    results['confidence'] = probabilities if probabilities is not None else [None]*len(predictions)
    
    # Save results
    results.to_csv(output_file, index=False)
    print(f"Predictions saved to {output_file}")
    
    # Print summary
    print(f"\nPrediction Summary:")
    print(f"  Total samples: {len(results)}")
    print(f"  CKD predicted: {sum(pred_labels == 'ckd')}")
    print(f"  No CKD predicted: {sum(pred_labels == 'notckd')}")
    
    if probabilities is not None:
        ckd_idx = model_data['ckd_idx']
        print(f"  Average confidence (CKD): {probabilities[predictions==ckd_idx].mean():.3f}")
        print(f"  Average confidence (No CKD): {(1-probabilities[predictions!=ckd_idx]).mean():.3f}")
    
    # If we have true labels, evaluate
    if has_target:
        from sklearn.metrics import accuracy_score, classification_report
        y_pred_encoded = target_encoder.transform(pred_labels)
        y_true_encoded = target_encoder.transform(y_true)
        acc = accuracy_score(y_true_encoded, y_pred_encoded)
        print(f"\nAccuracy on provided data: {acc:.4f}")
        print("\nClassification Report:")
        print(classification_report(y_true, pred_labels))
    
    return results

def predict_single(patient_data):
    """Predict for a single patient"""
    model_data = load_model()
    model = model_data['model']
    label_encoders = model_data['label_encoders']
    target_encoder = model_data['target_encoder']
    feature_names = model_data['feature_names']
    ckd_idx = model_data['ckd_idx']
    
    X_df = preprocess_input([patient_data], label_encoders, feature_names)
    prediction = model.predict(X_df)[0]
    if hasattr(model, 'predict_proba'):
        probability = model.predict_proba(X_df)[0][ckd_idx]
    else:
        probability = None
    
    pred_label = target_encoder.inverse_transform([prediction])[0]
    
    result = {
        'prediction': pred_label,
        'confidence': float(probability) if probability is not None else None
    }
    
    return result

if __name__ == "__main__":
    if len(sys.argv) > 1:
        input_file = sys.argv[1]
        output_file = sys.argv[2] if len(sys.argv) > 2 else 'predictions.csv'
        predict_batch(input_file, output_file)
    else:
        predict_batch()