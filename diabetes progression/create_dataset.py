"""
Create synthetic diabetes progression dataset based on clinical knowledge.
Target: HbA1c progression category (improved, stable, worsened) or complication risk.
"""
import pandas as pd
import numpy as np

np.random.seed(42)
n_samples = 1000

# Baseline demographics
age = np.random.normal(55, 12, n_samples).clip(18, 90).astype(int)
sex = np.random.choice(['M', 'F'], n_samples, p=[0.52, 0.48])
ethnicity = np.random.choice(['White', 'Black', 'Hispanic', 'Asian', 'Other'], n_samples, p=[0.55, 0.15, 0.18, 0.08, 0.04])

# Diabetes type and duration
dm_type = np.random.choice(['Type 1', 'Type 2'], n_samples, p=[0.1, 0.9])
dm_duration = np.random.exponential(8, n_samples).clip(0, 40).round(1)

# Baseline glycemic control
hba1c_baseline = np.random.normal(7.8, 1.5, n_samples).clip(4.5, 14.0).round(1)
fpg_baseline = hba1c_baseline * 28.7 - 46.7 + np.random.normal(0, 20, n_samples)  # mg/dL

# Comorbidities
htn = np.random.choice([0, 1], n_samples, p=[0.4, 0.6])
dyslipidemia = np.random.choice([0, 1], n_samples, p=[0.45, 0.55])
ckd = np.random.choice([0, 1], n_samples, p=[0.8, 0.2])
cvd = np.random.choice([0, 1], n_samples, p=[0.85, 0.15])
obesity = np.random.choice([0, 1], n_samples, p=[0.4, 0.6])

# BMI
bmi = np.random.normal(31, 6, n_samples).clip(18, 55).round(1)

# Medications (at baseline)
metformin = np.random.choice([0, 1], n_samples, p=[0.3, 0.7])
sulfonylurea = np.random.choice([0, 1], n_samples, p=[0.6, 0.4])
insulin = np.random.choice([0, 1], n_samples, p=[0.7, 0.3])
sglt2 = np.random.choice([0, 1], n_samples, p=[0.75, 0.25])
glp1 = np.random.choice([0, 1], n_samples, p=[0.8, 0.2])
dpp4 = np.random.choice([0, 1], n_samples, p=[0.7, 0.3])

# Medication adherence (self-reported 0-100%)
adherence = np.random.normal(75, 20, n_samples).clip(0, 100).astype(int)

# Lifestyle factors
physical_activity = np.random.choice(['sedentary', 'light', 'moderate', 'vigorous'], n_samples, p=[0.35, 0.3, 0.25, 0.1])
smoking = np.random.choice(['never', 'former', 'current'], n_samples, p=[0.55, 0.3, 0.15])
alcohol = np.random.choice(['none', 'light', 'moderate', 'heavy'], n_samples, p=[0.4, 0.35, 0.2, 0.05])
diet_quality = np.random.choice(['poor', 'fair', 'good', 'excellent'], n_samples, p=[0.25, 0.35, 0.3, 0.1])

# Lab values
ldl = np.random.normal(110, 35, n_samples).clip(30, 250).astype(int)
hdl = np.random.normal(45, 12, n_samples).clip(20, 100).astype(int)
triglycerides = np.random.lognormal(5.0, 0.5, n_samples).clip(40, 800).astype(int)
egfr = np.random.normal(85, 20, n_samples).clip(15, 120).astype(int)
uacr = np.random.lognormal(1.5, 1.5, n_samples).clip(1, 5000).round(1)

# Blood pressure
sbp = np.random.normal(130, 15, n_samples).clip(90, 180).astype(int)
dbp = np.random.normal(80, 10, n_samples).clip(50, 110).astype(int)

# Follow-up period (months)
followup_months = np.random.choice([6, 12, 18, 24], n_samples, p=[0.2, 0.4, 0.25, 0.15])

# Simulate HbA1c change based on clinical factors
# Better control at baseline = more room for improvement, but harder to improve further
# Good adherence, newer meds (SGLT2, GLP1), lifestyle = improvement
# Longer duration, complications, poor adherence = worsening

hba1c_change = (
    # Baseline effect: higher baseline = more likely to improve (regression to mean + treatment effect)
    (hba1c_baseline - 7.0) * -0.3 +
    # Adherence effect
    (adherence - 75) * 0.01 +
    # Medication effects (modern meds have better efficacy)
    sglt2 * -0.4 +
    glp1 * -0.5 +
    insulin * -0.2 +
    metformin * -0.15 +
    # Lifestyle
    (physical_activity == 'moderate').astype(int) * -0.2 +
    (physical_activity == 'vigorous').astype(int) * -0.35 +
    (diet_quality == 'good').astype(int) * -0.15 +
    (diet_quality == 'excellent').astype(int) * -0.25 +
    (smoking == 'current').astype(int) * 0.2 +
    # Comorbidities worsen control
    ckd * 0.3 +
    cvd * 0.15 +
    # Duration: longer = harder to control
    dm_duration * 0.01 +
    # Age: older = slightly harder
    (age - 55) * 0.005 +
    # Random variation
    np.random.normal(0, 0.4, n_samples)
)

hba1c_followup = (hba1c_baseline + hba1c_change).clip(4.0, 14.0).round(1)

# Define progression categories
# Improved: HbA1c decrease >= 0.5%
# Stable: change within +/- 0.5%
# Worsened: HbA1c increase >= 0.5%
progression = np.where(
    hba1c_change <= -0.5, 'improved',
    np.where(hba1c_change >= 0.5, 'worsened', 'stable')
)

# Also create complication risk target (binary: any complication at followup)
# Based on HbA1c trajectory, baseline complications, control
complication_risk_score = (
    (hba1c_followup > 8.0).astype(int) * 1.5 +
    (hba1c_followup > 9.0).astype(int) * 1.0 +
    ckd * 1.2 +
    cvd * 1.0 +
    htn * 0.5 +
    (egfr < 60).astype(int) * 0.8 +
    (uacr > 30).astype(int) * 0.6 +
    dm_duration * 0.05 +
    (adherence < 50).astype(int) * 0.7 +
    np.random.normal(0, 0.5, n_samples)
)
complication = (complication_risk_score > 2.0).astype(int)

# Create DataFrame
data = {
    'age': age,
    'sex': sex,
    'ethnicity': ethnicity,
    'dm_type': dm_type,
    'dm_duration': dm_duration,
    'hba1c_baseline': hba1c_baseline,
    'fpg_baseline': fpg_baseline.round(1),
    'bmi': bmi,
    'htn': htn,
    'dyslipidemia': dyslipidemia,
    'ckd': ckd,
    'cvd': cvd,
    'obesity': obesity,
    'metformin': metformin,
    'sulfonylurea': sulfonylurea,
    'insulin': insulin,
    'sglt2': sglt2,
    'glp1': glp1,
    'dpp4': dpp4,
    'adherence': adherence,
    'physical_activity': physical_activity,
    'smoking': smoking,
    'alcohol': alcohol,
    'diet_quality': diet_quality,
    'ldl': ldl,
    'hdl': hdl,
    'triglycerides': triglycerides,
    'egfr': egfr,
    'uacr': uacr,
    'sbp': sbp,
    'dbp': dbp,
    'followup_months': followup_months,
    'hba1c_followup': hba1c_followup,
    'hba1c_change': hba1c_change.round(2),
    'progression': progression,
    'complication': complication
}

df = pd.DataFrame(data)
df.to_csv('diabetes_progression.csv', index=False)

print(f"Dataset created with {len(df)} samples")
print(f"\nProgression distribution:")
print(df['progression'].value_counts())
print(f"\nComplication rate: {df['complication'].mean():.2%}")
print(f"\nFeatures: {list(df.columns)}")
print(df.head())