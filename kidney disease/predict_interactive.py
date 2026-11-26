"""
Kidney Disease Prediction - Interactive CLI
Interactive command-line interface for single patient predictions.
"""
import joblib
import numpy as np
import pandas as pd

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

def get_feature_info():
    """Return feature descriptions and valid values for user guidance"""
    return {
        'age': {'type': 'int', 'range': (1, 100), 'desc': 'Age in years'},
        'bp': {'type': 'int', 'range': (40, 200), 'desc': 'Blood pressure (mmHg)'},
        'sg': {'type': 'float', 'options': [1.005, 1.010, 1.015, 1.020, 1.025], 'desc': 'Specific gravity'},
        'al': {'type': 'int', 'range': (0, 5), 'desc': 'Albumin (0-5)'},
        'su': {'type': 'int', 'range': (0, 5), 'desc': 'Sugar (0-5)'},
        'rbc': {'type': 'str', 'options': ['normal', 'abnormal'], 'desc': 'Red blood cells'},
        'pc': {'type': 'str', 'options': ['normal', 'abnormal'], 'desc': 'Pus cells'},
        'pcc': {'type': 'str', 'options': ['notpresent', 'present'], 'desc': 'Pus cell clumps'},
        'ba': {'type': 'str', 'options': ['notpresent', 'present'], 'desc': 'Bacteria'},
        'bgr': {'type': 'int', 'range': (20, 500), 'desc': 'Blood glucose random (mg/dL)'},
        'bu': {'type': 'int', 'range': (1, 400), 'desc': 'Blood urea (mg/dL)'},
        'sc': {'type': 'float', 'range': (0.3, 15.0), 'desc': 'Serum creatinine (mg/dL)'},
        'sod': {'type': 'int', 'range': (100, 165), 'desc': 'Sodium (mEq/L)'},
        'pot': {'type': 'float', 'range': (2.0, 8.0), 'desc': 'Potassium (mEq/L)'},
        'hemo': {'type': 'float', 'range': (3.0, 18.0), 'desc': 'Hemoglobin (g/dL)'},
        'pcv': {'type': 'int', 'range': (10, 60), 'desc': 'Packed cell volume (%)'},
        'wc': {'type': 'int', 'range': (2000, 25000), 'desc': 'White blood cell count (cells/mm3)'},
        'rc': {'type': 'float', 'range': (2.0, 8.0), 'desc': 'Red blood cell count (millions/mm3)'},
        'htn': {'type': 'str', 'options': ['yes', 'no'], 'desc': 'Hypertension'},
        'dm': {'type': 'str', 'options': ['yes', 'no'], 'desc': 'Diabetes mellitus'},
        'cad': {'type': 'str', 'options': ['yes', 'no'], 'desc': 'Coronary artery disease'},
        'appet': {'type': 'str', 'options': ['good', 'poor'], 'desc': 'Appetite'},
        'pe': {'type': 'str', 'options': ['yes', 'no'], 'desc': 'Pedal edema'},
        'ane': {'type': 'str', 'options': ['yes', 'no'], 'desc': 'Anemia'}
    }

def get_user_input(feature_info):
    """Get input features from user with validation"""
    print("\n" + "="*60)
    print("KIDNEY DISEASE PREDICTION - PATIENT DATA ENTRY")
    print("="*60)
    print("Enter patient details (press Enter for default/random values):\n")
    
    features = {}
    
    for feat_name, info in feature_info.items():
        while True:
            # Show prompt with info
            if 'options' in info:
                prompt = f"  {feat_name} ({info['desc']}) {info['options']}: "
            else:
                prompt = f"  {feat_name} ({info['desc']}, range {info['range']}): "
            
            user_input = input(prompt).strip()
            
            # Use default if empty
            if not user_input:
                if 'options' in info:
                    features[feat_name] = info['options'][0]
                else:
                    features[feat_name] = info['range'][0]
                break
            
            # Validate input
            try:
                if info['type'] == 'int':
                    value = int(user_input)
                    if 'range' in info and not (info['range'][0] <= value <= info['range'][1]):
                        print(f"    Value must be between {info['range'][0]} and {info['range'][1]}")
                        continue
                elif info['type'] == 'float':
                    value = float(user_input)
                    if 'range' in info and not (info['range'][0] <= value <= info['range'][1]):
                        print(f"    Value must be between {info['range'][0]} and {info['range'][1]}")
                        continue
                elif info['type'] == 'str':
                    value = user_input.lower()
                    if 'options' in info and value not in info['options']:
                        print(f"    Valid options: {info['options']}")
                        continue
                
                features[feat_name] = value
                break
            except ValueError:
                print(f"    Invalid input. Expected {info['type'].__name__}.")
    
    return features

def predict_patient(model_data, patient_data):
    """Make prediction for a single patient"""
    model = model_data['model']
    label_encoders = model_data['label_encoders']
    target_encoder = model_data['target_encoder']
    feature_names = model_data['feature_names']
    ckd_idx = model_data['ckd_idx']
    notckd_idx = model_data['notckd_idx']
    
    # Create DataFrame and preprocess
    df = pd.DataFrame([patient_data])
    
    # Encode categorical features
    for col, encoder in label_encoders.items():
        if col in df.columns:
            df[col] = df[col].astype(str).apply(
                lambda x: encoder.transform([x])[0] if x in encoder.classes_ else -1
            )
    
    # Reorder columns
    df = df[feature_names]
    X_df = df  # Keep as DataFrame to preserve feature names for StandardScaler
    
    # Predict
    prediction = model.predict(X_df)[0]
    if hasattr(model, 'predict_proba'):
        proba = model.predict_proba(X_df)[0]
        ckd_prob = proba[ckd_idx]
        notckd_prob = proba[notckd_idx]
        probabilities = [notckd_prob, ckd_prob]  # Reorder for display: [No CKD, CKD]
    else:
        probabilities = None
        ckd_prob = None
    
    pred_label = target_encoder.inverse_transform([prediction])[0]
    confidence = float(ckd_prob) if ckd_prob is not None else None
    
    return pred_label, confidence, probabilities

def display_result(pred_label, confidence, probabilities):
    """Display prediction result nicely"""
    print("\n" + "="*60)
    print("PREDICTION RESULT")
    print("="*60)
    
    if pred_label == 'ckd':
        print(f"\n  >>> PREDICTION: CHRONIC KIDNEY DISEASE (CKD) <<<")
        print(f"  >>> Confidence: {confidence:.1%}" if confidence else "  >>> Confidence: N/A")
        print("\n  [!] RECOMMENDATION: Consult a nephrologist for further evaluation.")
        print("      This prediction indicates higher risk of kidney disease.")
    else:
        print(f"\n  >>> PREDICTION: NO CHRONIC KIDNEY DISEASE <<<")
        print(f"  >>> Confidence: {(1-confidence):.1%}" if confidence else "  >>> Confidence: N/A")
        print("\n  [OK] RECOMMENDATION: Continue regular health checkups.")
        print("      This prediction indicates lower risk of kidney disease.")
    
    if probabilities is not None:
        print(f"\n  Probability Breakdown:")
        print(f"    No CKD: {probabilities[0]:.1%}")
        print(f"    CKD:    {probabilities[1]:.1%}")
    
    print("\n  Note: This is a screening tool, not a medical diagnosis.")
    print("  Always consult a healthcare professional for medical advice.")
    print("="*60)

def main():
    print("="*60)
    print("KIDNEY DISEASE PREDICTION SYSTEM")
    print("Interactive Command-Line Interface")
    print("="*60)
    
    try:
        model_data = load_model()
        print("\n[OK] Model loaded successfully!")
        print(f"  Model type: {type(model_data['model']).__name__}")
        print(f"  Features: {len(model_data['feature_names'])}")
        print(f"  Classes: {list(model_data['target_encoder'].classes_)}")
    except FileNotFoundError:
        print("\n[ERROR] Model file not found!")
        print("  Please run 'python kidney_disease_prediction.py' first to train the model.")
        return
    except Exception as e:
        print(f"\n[ERROR] Error loading model: {e}")
        return
    
    feature_info = get_feature_info()
    
    while True:
        try:
            # Get user input
            patient_data = get_user_input(feature_info)
            
            # Make prediction
            pred_label, confidence, probabilities = predict_patient(model_data, patient_data)
            
            # Display result
            display_result(pred_label, confidence, probabilities)
            
            # Ask to continue
            print()
            cont = input("Predict another patient? (y/n): ").strip().lower()
            if cont not in ['y', 'yes']:
                break
                
        except KeyboardInterrupt:
            print("\n\nExiting...")
            break
        except Exception as e:
            print(f"\n✗ Error: {e}")
            print("Please try again.\n")
    
    print("\nThank you for using Kidney Disease Prediction System!")

if __name__ == "__main__":
    main()