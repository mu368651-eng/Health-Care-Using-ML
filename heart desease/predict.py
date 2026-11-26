#!/usr/bin/env python3
"""
Heart Disease Prediction - Inference Script
Usage: python predict.py [--age 60 --sex 1 --cp 3 ...]
"""

import argparse
import sys
from heart_disease_prediction import load_model, predict_risk


def main():
    parser = argparse.ArgumentParser(description='Predict heart disease risk')
    parser.add_argument('--age', type=int, required=True, help='Age in years')
    parser.add_argument('--sex', type=int, choices=[0, 1], required=True, help='Sex: 1=male, 0=female')
    parser.add_argument('--cp', type=int, choices=[0, 1, 2, 3], required=True, help='Chest pain type (0-3)')
    parser.add_argument('--trestbps', type=int, required=True, help='Resting blood pressure (mm Hg)')
    parser.add_argument('--chol', type=int, required=True, help='Serum cholesterol (mg/dl)')
    parser.add_argument('--fbs', type=int, choices=[0, 1], required=True, help='Fasting blood sugar >120 mg/dl (1/0)')
    parser.add_argument('--restecg', type=int, choices=[0, 1, 2], required=True, help='Resting ECG results (0-2)')
    parser.add_argument('--thalach', type=int, required=True, help='Max heart rate achieved')
    parser.add_argument('--exang', type=int, choices=[0, 1], required=True, help='Exercise induced angina (1/0)')
    parser.add_argument('--oldpeak', type=float, required=True, help='ST depression induced by exercise')
    parser.add_argument('--slope', type=int, choices=[0, 1, 2], required=True, help='Slope of peak exercise ST segment (0-2)')
    parser.add_argument('--ca', type=int, choices=[0, 1, 2, 3], required=True, help='Major vessels colored by fluoroscopy (0-3)')
    parser.add_argument('--thal', type=int, choices=[1, 2, 3], required=True, help='Thalassemia: 1=normal, 2=fixed defect, 3=reversible')

    args = parser.parse_args()

    try:
        pipeline = load_model('heart_disease_model.pkl')
    except FileNotFoundError:
        print("Error: Model not found. Run heart_disease_prediction.py first to train and save the model.")
        sys.exit(1)

    patient = {
        'age': args.age,
        'sex': args.sex,
        'cp': args.cp,
        'trestbps': args.trestbps,
        'chol': args.chol,
        'fbs': args.fbs,
        'restecg': args.restecg,
        'thalach': args.thalach,
        'exang': args.exang,
        'oldpeak': args.oldpeak,
        'slope': args.slope,
        'ca': args.ca,
        'thal': args.thal
    }

    result = predict_risk(pipeline, patient)

    print(f"\n{'='*40}")
    print(f"HEART DISEASE RISK PREDICTION")
    print(f"{'='*40}")
    print(f"Probability: {result['probability']:.2%}")
    print(f"Prediction:  {'HEART DISEASE' if result['prediction'] else 'NO HEART DISEASE'}")
    print(f"Risk Level:  {result['risk_level']}")
    print(f"{'='*40}")

    if result['risk_level'] == 'High':
        print("\n⚠️  HIGH RISK - Consult a cardiologist immediately")
    elif result['risk_level'] == 'Medium':
        print("\n⚠️  MODERATE RISK - Schedule a check-up with your doctor")
    else:
        print("\n✅ LOW RISK - Maintain healthy lifestyle")


if __name__ == '__main__':
    main()