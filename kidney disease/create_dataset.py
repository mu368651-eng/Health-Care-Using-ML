"""
Create synthetic kidney disease dataset based on UCI Kidney Disease dataset features.
"""
import pandas as pd
import numpy as np

np.random.seed(42)

n_samples = 400

# Generate synthetic data based on UCI Kidney Disease dataset characteristics
data = {
    'age': np.random.normal(50, 15, n_samples).clip(2, 90).astype(int),
    'bp': np.random.normal(80, 20, n_samples).clip(50, 180).astype(int),
    'sg': np.random.choice([1.005, 1.010, 1.015, 1.020, 1.025], n_samples, p=[0.1, 0.2, 0.3, 0.25, 0.15]),
    'al': np.random.choice([0, 1, 2, 3, 4, 5], n_samples, p=[0.4, 0.2, 0.15, 0.1, 0.1, 0.05]),
    'su': np.random.choice([0, 1, 2, 3, 4, 5], n_samples, p=[0.5, 0.2, 0.15, 0.1, 0.03, 0.02]),
    'rbc': np.random.choice(['normal', 'abnormal'], n_samples, p=[0.7, 0.3]),
    'pc': np.random.choice(['normal', 'abnormal'], n_samples, p=[0.75, 0.25]),
    'pcc': np.random.choice(['notpresent', 'present'], n_samples, p=[0.8, 0.2]),
    'ba': np.random.choice(['notpresent', 'present'], n_samples, p=[0.85, 0.15]),
    'bgr': np.random.normal(120, 50, n_samples).clip(20, 500).astype(int),
    'bu': np.random.normal(50, 30, n_samples).clip(5, 400).astype(int),
    'sc': np.random.normal(1.5, 1.5, n_samples).clip(0.3, 15).round(1),
    'sod': np.random.normal(140, 10, n_samples).clip(100, 165).astype(int),
    'pot': np.random.normal(4.5, 1, n_samples).clip(2, 8).round(1),
    'hemo': np.random.normal(12, 3, n_samples).clip(3, 18).round(1),
    'pcv': np.random.normal(40, 10, n_samples).clip(10, 60).astype(int),
    'wc': np.random.normal(8000, 3000, n_samples).clip(2000, 25000).astype(int),
    'rc': np.random.normal(4.5, 1, n_samples).clip(2, 8).round(1),
    'htn': np.random.choice(['yes', 'no'], n_samples, p=[0.35, 0.65]),
    'dm': np.random.choice(['yes', 'no'], n_samples, p=[0.3, 0.7]),
    'cad': np.random.choice(['yes', 'no'], n_samples, p=[0.15, 0.85]),
    'appet': np.random.choice(['good', 'poor'], n_samples, p=[0.7, 0.3]),
    'pe': np.random.choice(['yes', 'no'], n_samples, p=[0.25, 0.75]),
    'ane': np.random.choice(['yes', 'no'], n_samples, p=[0.3, 0.7]),
}

df = pd.DataFrame(data)

# Create target variable based on realistic medical rules
# Higher risk factors increase probability of CKD
risk_score = (
    (df['age'] > 60).astype(int) * 0.3 +
    (df['bp'] > 100).astype(int) * 0.3 +
    (df['al'] > 1).astype(int) * 0.4 +
    (df['su'] > 1).astype(int) * 0.3 +
    (df['rbc'] == 'abnormal').astype(int) * 0.5 +
    (df['pc'] == 'abnormal').astype(int) * 0.4 +
    (df['pcc'] == 'present').astype(int) * 0.3 +
    (df['ba'] == 'present').astype(int) * 0.3 +
    (df['bgr'] > 140).astype(int) * 0.3 +
    (df['bu'] > 60).astype(int) * 0.4 +
    (df['sc'] > 1.5).astype(int) * 0.6 +
    (df['sod'] < 135).astype(int) * 0.2 +
    (df['pot'] > 5.5).astype(int) * 0.3 +
    (df['hemo'] < 11).astype(int) * 0.4 +
    (df['pcv'] < 35).astype(int) * 0.3 +
    (df['wc'] > 11000).astype(int) * 0.2 +
    (df['rc'] < 3.5).astype(int) * 0.3 +
    (df['htn'] == 'yes').astype(int) * 0.4 +
    (df['dm'] == 'yes').astype(int) * 0.5 +
    (df['cad'] == 'yes').astype(int) * 0.4 +
    (df['appet'] == 'poor').astype(int) * 0.4 +
    (df['pe'] == 'yes').astype(int) * 0.3 +
    (df['ane'] == 'yes').astype(int) * 0.3
)

# Normalize and add noise
risk_score = (risk_score - risk_score.min()) / (risk_score.max() - risk_score.min())
risk_score = risk_score + np.random.normal(0, 0.1, n_samples)
risk_score = risk_score.clip(0, 1)

# Create binary target (ckd = 1, notckd = 0)
df['class'] = (risk_score > 0.5).astype(int)

# Map class to labels
df['class'] = df['class'].map({1: 'ckd', 0: 'notckd'})

# Save dataset
df.to_csv('kidney_disease.csv', index=False)
print(f"Dataset created with {len(df)} samples")
print(f"Class distribution:\n{df['class'].value_counts()}")
print(f"\nFeatures: {list(df.columns)}")
print(df.head())