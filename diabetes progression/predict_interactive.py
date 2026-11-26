"""
Diabetes Progression Prediction - Interactive CLI
Interactive command-line interface for single patient predictions.
"""
import joblib
import numpy as np
import pandas as pd

def load_model(target='progression'):
    """Load the trained model and preprocessors"""
    model_data = joblib.load(f'diabetes_{target}_model.pkl')
    return model_data

def get_feature_info():
    """Return feature descriptions and valid values for user guidance"""
    return {
        'age': {'type': 'int', 'range': (18, 90), 'desc': 'Age in years'},
        'sex': {'type': 'str', 'options': ['M', 'F'], 'desc': 'Sex'},
        'ethnicity': {'type': 'str', 'options': ['White', 'Black', 'Hispanic', 'Asian', 'Other'], 'desc': 'Ethnicity'},
        'dm_type': {'type': 'str', 'options': ['Type 1', 'Type 2'], 'desc': 'Diabetes type'},
        'dm_duration': {'type': 'float', 'range': (0, 40), 'desc': 'Diabetes duration (years)'},
        'hba1c_baseline': {'type': 'float', 'range': (4.5, 14.0), 'desc': 'Baseline HbA1c (%)'},
        'fpg_baseline': {'type': 'float', 'range': (70, 400), 'desc': 'Baseline fasting plasma glucose (mg/dL)'},
        'bmi': {'type': 'float', 'range': (18, 55), 'desc': 'Body mass index (kg/m2)'},
        'htn': {'type': 'int', 'options': [0, 1], 'desc': 'Hypertension (0/1)'},
        'dyslipidemia': {'type': 'int', 'options': [0, 1], 'desc': 'Dyslipidemia (0/1)'},
        'ckd': {'type': 'int', 'options': [0, 1], 'desc': 'Chronic kidney disease (0/1)'},
        'cvd': {'type': 'int', 'options': [0, 1], 'desc': 'Cardiovascular disease (0/1)'},
        'obesity': {'type': 'int', 'options': [0, 1], 'desc': 'Obesity (0/1)'},
        'metformin': {'type': 'int', 'options': [0, 1], 'desc': 'On metformin (0/1)'},
        'sulfonylurea': {'type': 'int', 'options': [0, 1], 'desc': 'On sulfonylurea (0/1)'},
        'insulin': {'type': 'int', 'options': [0, 1], 'desc': 'On insulin (0/1)'},
        'sglt2': {'type': 'int', 'options': [0, 1], 'desc': 'On SGLT2 inhibitor (0/1)'},
        'glp1': {'type': 'int', 'options': [0, 1], 'desc': 'On GLP-1 agonist (0/1)'},
        'dpp4': {'type': 'int', 'options': [0, 1], 'desc': 'On DPP-4 inhibitor (0/1)'},
        'adherence': {'type': 'int', 'range': (0, 100), 'desc': 'Medication adherence (%)'},
        'physical_activity': {'type': 'str', 'options': ['sedentary', 'light', 'moderate', 'vigorous'], 'desc': 'Physical activity level'},
        'smoking': {'type': 'str', 'options': ['never', 'former', 'current'], 'desc': 'Smoking status'},
        'alcohol': {'type': 'str', 'options': ['none', 'light', 'moderate', 'heavy'], 'desc': 'Alcohol consumption'},
        'diet_quality': {'type': 'str', 'options': ['poor', 'fair', 'good', 'excellent'], 'desc': 'Diet quality'},
        'ldl': {'type': 'int', 'range': (30, 250), 'desc': 'LDL cholesterol (mg/dL)'},
        'hdl': {'type': 'int', 'range': (15, 100), 'desc': 'HDL cholesterol (mg/dL)'},
        'triglycerides': {'type': 'int', 'range': (40, 800), 'desc': 'Triglycerides (mg/dL)'},
        'egfr': {'type': 'int', 'range': (15, 120), 'desc': 'eGFR (mL/min/1.73m2)'},
        'uacr': {'type': 'float', 'range': (1, 5000), 'desc': 'Urine albumin-creatinine ratio (mg/g)'},
        'sbp': {'type': 'int', 'range': (90, 180), 'desc': 'Systolic blood pressure (mmHg)'},
        'dbp': {'type': 'int', 'range': (50, 110), 'desc': 'Diastolic blood pressure (mmHg)'},
        'followup_months': {'type': 'int', 'options': [6, 12, 18, 24], 'desc': 'Follow-up period (months)'}
    }

def get_user_input(feature_info):
    """Get input features from user with validation"""
    print("\n" + "="*60)
    print("DIABETES PROGRESSION PREDICTION - PATIENT DATA ENTRY")
    print("="*60)
    print("Enter patient details (press Enter for default values):\n")
    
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
                    if 'options' in info and value not in info['options']:
                        print(f"    Valid options: {info['options']}")
                        continue
                elif info['type'] == 'float':
                    value = float(user_input)
                    if 'range' in info and not (info['range'][0] <= value <= info['range'][1]):
                        print(f"    Value must be between {info['range'][0]} and {info['range'][1]}")
                        continue
                elif info['type'] == 'str':
                    value = user_input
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
    preprocessor = model_data['preprocessor']
    target_encoder = model_data['target_encoder']
    feature_names = model_data['feature_names']
    
    # Create DataFrame and preprocess
    df = pd.DataFrame([patient_data])
    df = df[feature_names]
    X_transformed = preprocessor.transform(df)
    
    # Predict
    prediction = model.predict(X_transformed)[0]
    proba = model.predict_proba(X_transformed)[0]
    
    pred_label = target_encoder.inverse_transform([prediction])[0]
    prob_dict = {cls: float(proba[i]) for i, cls in enumerate(target_encoder.classes_)}
    confidence = float(proba.max())
    
    return pred_label, confidence, prob_dict

def display_result(pred_label, confidence, prob_dict, target='progression'):
    """Display prediction result nicely"""
    print("\n" + "="*60)
    print("PREDICTION RESULT")
    print("="*60)
    
    if target == 'progression':
        if pred_label == 'improved':
            print(f"\n  >>> PREDICTION: IMPROVED GLYCEMIC CONTROL <<<")
            print(f"  >>> Confidence: {confidence:.1%}")
            print("\n  [+] GOOD PROGNOSIS: HbA1c likely to decrease by >=0.5%")
            print("      Continue current management plan.")
        elif pred_label == 'stable':
            print(f"\n  >>> PREDICTION: STABLE GLYCEMIC CONTROL <<<")
            print(f"  >>> Confidence: {confidence:.1%}")
            print("\n  [=] STABLE: HbA1c likely to remain within +/-0.5%")
            print("      Monitor and consider optimization if near targets.")
        else:  # worsened
            print(f"\n  >>> PREDICTION: WORSENING GLYCEMIC CONTROL <<<")
            print(f"  >>> Confidence: {confidence:.1%}")
            print("\n  [!] HIGH RISK: HbA1c likely to increase by >=0.5%")
            print("      Consider treatment intensification and adherence counseling.")
    else:  # complication
        if pred_label == 1:
            print(f"\n  >>> PREDICTION: HIGH COMPLICATION RISK <<<")
            print(f"  >>> Confidence: {confidence:.1%}")
            print("\n  [!] HIGH RISK: Increased risk of diabetes complications")
            print("      Intensify monitoring and risk factor management.")
        else:
            print(f"\n  >>> PREDICTION: LOW COMPLICATION RISK <<<")
            print(f"  >>> Confidence: {confidence:.1%}")
            print("\n  [+] LOW RISK: Lower risk of complications")
            print("      Continue standard monitoring.")
    
    print(f"\n  Probability Breakdown:")
    for cls, prob in prob_dict.items():
        print(f"    {cls}: {prob:.1%}")
    
    print("\n  Note: This is a screening tool, not a medical diagnosis.")
    print("  Always consult a healthcare professional for medical advice.")
    print("="*60)

def main():
    print("="*60)
    print("DIABETES PROGRESSION PREDICTION SYSTEM")
    print("Interactive Command-Line Interface")
    print("="*60)
    
    # Choose target
    print("\nSelect prediction target:")
    print("  1. HbA1c Progression (improved/stable/worsened)")
    print("  2. Complication Risk (high/low)")
    choice = input("Enter choice (1 or 2) [default: 1]: ").strip() or '1'
    target = 'progression' if choice == '1' else 'complication'
    
    try:
        model_data = load_model(target)
        print(f"\n[OK] Model loaded successfully!")
        print(f"  Model type: {type(model_data['model'].named_steps['classifier']).__name__}")
        print(f"  Features: {len(model_data['feature_names'])}")
        print(f"  Target: {target}")
        print(f"  Classes: {list(model_data['target_encoder'].classes_)}")
    except FileNotFoundError:
        print(f"\n[ERROR] Model file not found!")
        print(f"  Please run 'python diabetes_progression.py {target}' first to train the model.")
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
            pred_label, confidence, prob_dict = predict_patient(model_data, patient_data)
            
            # Display result
            display_result(pred_label, confidence, prob_dict, target)
            
            # Ask to continue
            print()
            cont = input("Predict another patient? (y/n): ").strip().lower()
            if cont not in ['y', 'yes']:
                break
                
        except KeyboardInterrupt:
            print("\n\nExiting...")
            break
        except Exception as e:
            print(f"\n[ERROR] Error: {e}")
            print("Please try again.\n")
    
    print("\nThank you for using Diabetes Progression Prediction System!")

if __name__ == "__main__":
    main()