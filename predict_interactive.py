#!/usr/bin/env python3
"""
Heart Disease Prediction - Interactive Input
"""

from heart_disease_prediction import load_model, predict_risk


def get_input(prompt, type_func, valid_range=None, default=None):
    while True:
        try:
            if default is not None:
                user_input = input(f"{prompt} [{default}]: ").strip()
                if not user_input:
                    return default
            else:
                user_input = input(f"{prompt}: ").strip()
            
            value = type_func(user_input)
            
            if valid_range and value not in valid_range:
                print(f"  Invalid. Must be one of: {valid_range}")
                continue
            
            return value
        except ValueError:
            print(f"  Invalid input. Expected {type_func.__name__}.")


def main():
    print("=" * 50)
    print("HEART DISEASE PREDICTION - INTERACTIVE MODE")
    print("=" * 50)
    print("Enter patient details (press Enter for defaults):\n")

    try:
        pipeline = load_model('heart_disease_model.pkl')
    except FileNotFoundError:
        print("Error: Model not found. Run heart_disease_prediction.py first.")
        return

    patient = {}
    patient['age'] = get_input("Age (years)", int, range(1, 120), 55)
    patient['sex'] = get_input("Sex (1=Male, 0=Female)", int, [0, 1], 1)
    patient['cp'] = get_input("Chest pain type (0-3): 0=typical angina, 1=atypical, 2=non-anginal, 3=asymptomatic", int, [0, 1, 2, 3], 2)
    patient['trestbps'] = get_input("Resting blood pressure (mm Hg)", int, range(80, 200), 130)
    patient['chol'] = get_input("Serum cholesterol (mg/dl)", int, range(100, 600), 250)
    patient['fbs'] = get_input("Fasting blood sugar >120 mg/dl (1=Yes, 0=No)", int, [0, 1], 0)
    patient['restecg'] = get_input("Resting ECG (0=normal, 1=ST-T abnormality, 2=LVH)", int, [0, 1, 2], 1)
    patient['thalach'] = get_input("Max heart rate achieved", int, range(60, 220), 150)
    patient['exang'] = get_input("Exercise induced angina (1=Yes, 0=No)", int, [0, 1], 0)
    patient['oldpeak'] = get_input("ST depression induced by exercise", float, None, 1.5)
    patient['slope'] = get_input("Slope of peak exercise ST (0=upsloping, 1=flat, 2=downsloping)", int, [0, 1, 2], 2)
    patient['ca'] = get_input("Major vessels colored by fluoroscopy (0-3)", int, [0, 1, 2, 3], 0)
    patient['thal'] = get_input("Thalassemia (1=normal, 2=fixed defect, 3=reversible)", int, [1, 2, 3], 3)

    print("\n" + "=" * 50)
    print("PREDICTING...")
    print("=" * 50)

    result = predict_risk(pipeline, patient)

    print(f"\nProbability: {result['probability']:.2%}")
    print(f"Prediction:  {'HEART DISEASE' if result['prediction'] else 'NO HEART DISEASE'}")
    print(f"Risk Level:  {result['risk_level']}")
    print("=" * 50)

    if result['risk_level'] == 'High':
        print("\n⚠️  HIGH RISK - Consult a cardiologist immediately")
    elif result['risk_level'] == 'Medium':
        print("\n⚠️  MODERATE RISK - Schedule a check-up with your doctor")
    else:
        print("\n✅ LOW RISK - Maintain healthy lifestyle")


if __name__ == '__main__':
    main()