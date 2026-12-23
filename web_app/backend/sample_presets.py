"""
Sample Presets for One-Click Quick Fill in the Clinical Dashboard
Provides clinically realistic Healthy (Low), Moderate Risk, and High Risk profiles
calibrated against the live trained models for all 7 diseases.
"""

PRESETS = {
    "heart": {
        "healthy": {
            "title": "Low Risk / Healthy Adult",
            "description": "42-year-old active non-smoker with normal BP (115 mmHg), cholesterol (180 mg/dL), and ECG.",
            "data": {
                "age": 42, "sex": 0, "cp": 1, "trestbps": 115, "chol": 180, "fbs": 0,
                "restecg": 0, "thalach": 168, "exang": 0, "oldpeak": 0.0, "slope": 0,
                "ca": 0, "thal": 1
            }
        },
        "moderate": {
            "title": "Moderate Risk / Borderline",
            "description": "58-year-old with borderline BP (142 mmHg), cholesterol 252 mg/dL, ST depression, and 1 vessel noted.",
            "data": {
                "age": 58, "sex": 1, "cp": 2, "trestbps": 142, "chol": 252, "fbs": 0,
                "restecg": 1, "thalach": 132, "exang": 1, "oldpeak": 1.8, "slope": 1,
                "ca": 1, "thal": 2
            }
        },
        "high_risk": {
            "title": "High Risk / Acute Coronary Profile",
            "description": "67-year-old male with severe exercise angina, high cholesterol (310 mg/dL), and 2 vessels occluded.",
            "data": {
                "age": 67, "sex": 1, "cp": 3, "trestbps": 165, "chol": 310, "fbs": 1,
                "restecg": 2, "thalach": 110, "exang": 1, "oldpeak": 3.2, "slope": 2,
                "ca": 2, "thal": 3
            }
        }
    },
    "kidney": {
        "healthy": {
            "title": "Healthy Kidney Function",
            "description": "32-year-old with optimal creatinine (0.8 mg/dL), normal urinalysis, and clear renal biomarkers.",
            "data": {
                "age": 32, "bp": 75, "sg": 1.020, "al": 0, "su": 0,
                "rbc": "normal", "pc": "normal", "pcc": "notpresent", "ba": "notpresent",
                "bgr": 92, "bu": 22, "sc": 0.8, "sod": 140, "pot": 4.2,
                "hemo": 15.2, "pcv": 46, "wc": 6800, "rc": 5.1,
                "htn": "no", "dm": "no", "cad": "no", "appet": "good", "pe": "no", "ane": "no"
            }
        },
        "moderate": {
            "title": "Moderate / Early Stage CKD",
            "description": "58-year-old with mild proteinuria, creatinine 1.8 mg/dL, elevated urea (52 mg/dL), and hypertension.",
            "data": {
                "age": 58, "bp": 130, "sg": 1.015, "al": 1, "su": 0,
                "rbc": "normal", "pc": "normal", "pcc": "notpresent", "ba": "notpresent",
                "bgr": 140, "bu": 52, "sc": 1.8, "sod": 136, "pot": 4.8,
                "hemo": 11.4, "pcv": 34, "wc": 8500, "rc": 3.9,
                "htn": "yes", "dm": "no", "cad": "no", "appet": "good", "pe": "no", "ane": "no"
            }
        },
        "high_risk": {
            "title": "High Risk / Advanced CKD",
            "description": "68-year-old with elevated serum creatinine (4.2 mg/dL), severe anemia, proteinuria, and edema.",
            "data": {
                "age": 68, "bp": 160, "sg": 1.010, "al": 3, "su": 2,
                "rbc": "abnormal", "pc": "abnormal", "pcc": "present", "ba": "present",
                "bgr": 210, "bu": 115, "sc": 4.2, "sod": 128, "pot": 5.6,
                "hemo": 8.4, "pcv": 25, "wc": 12400, "rc": 3.0,
                "htn": "yes", "dm": "yes", "cad": "yes", "appet": "poor", "pe": "yes", "ane": "yes"
            }
        }
    },
    "diabetes": {
        "healthy": {
            "title": "Controlled Glycemia / Improving Trajectory",
            "description": "48-year-old with HbA1c 6.4%, high adherence (95%), vigorous activity, and optimal renal markers.",
            "data": {
                "age": 48, "sex": "F", "ethnicity": "Asian", "dm_type": "Type 2", "dm_duration": 1.5,
                "hba1c_baseline": 6.4, "fpg_baseline": 118.0, "bmi": 23.5, "htn": 0, "dyslipidemia": 0,
                "ckd": 0, "cvd": 0, "obesity": 0, "metformin": 1, "sulfonylurea": 0, "insulin": 0,
                "sglt2": 0, "glp1": 1, "dpp4": 0, "adherence": 95, "physical_activity": "vigorous",
                "smoking": "never", "alcohol": "none", "diet_quality": "excellent", "ldl": 85, "hdl": 58,
                "triglycerides": 110, "egfr": 100, "uacr": 7.0, "sbp": 118, "dbp": 76, "followup_months": 12
            }
        },
        "moderate": {
            "title": "Suboptimal Glycemia / Moderate Risk",
            "description": "59-year-old with HbA1c 7.5%, fair diet, 70% adherence, and early renal involvement.",
            "data": {
                "age": 59, "sex": "F", "ethnicity": "White", "dm_type": "Type 2", "dm_duration": 5.0,
                "hba1c_baseline": 7.5, "fpg_baseline": 152.0, "bmi": 28.4, "htn": 0, "dyslipidemia": 1,
                "ckd": 1, "cvd": 0, "obesity": 0, "metformin": 1, "sulfonylurea": 1, "insulin": 0,
                "sglt2": 0, "glp1": 0, "dpp4": 0, "adherence": 70, "physical_activity": "light",
                "smoking": "former", "alcohol": "light", "diet_quality": "fair", "ldl": 122, "hdl": 42,
                "triglycerides": 205, "egfr": 78, "uacr": 24.0, "sbp": 134, "dbp": 82, "followup_months": 12
            }
        },
        "high_risk": {
            "title": "High Complication Risk / Multi-Comorbid",
            "description": "62-year-old with 18-year diabetes history, renal/cardiac comorbidity, obesity, and low adherence (42%).",
            "data": {
                "age": 62, "sex": "M", "ethnicity": "Black", "dm_type": "Type 2", "dm_duration": 18.0,
                "hba1c_baseline": 7.2, "fpg_baseline": 175.0, "bmi": 37.5, "htn": 1, "dyslipidemia": 1,
                "ckd": 1, "cvd": 1, "obesity": 1, "metformin": 0, "sulfonylurea": 0, "insulin": 1,
                "sglt2": 0, "glp1": 0, "dpp4": 0, "adherence": 42, "physical_activity": "sedentary",
                "smoking": "current", "alcohol": "none", "diet_quality": "poor", "ldl": 170, "hdl": 36,
                "triglycerides": 280, "egfr": 48, "uacr": 95.0, "sbp": 156, "dbp": 90, "followup_months": 12
            }
        }
    },
    "liver": {
        "healthy": {
            "title": "Normal Hepatic Profile",
            "description": "35-year-old with normal bilirubin (0.9 mg/dL), low ALT/AST (20/16 IU/L), and healthy albumin (4.0 g/dL).",
            "data": {
                "age": 35, "gender": "Female", "tot_bilirubin": 0.9, "direct_bilirubin": 0.3,
                "tot_proteins": 8.0, "albumin": 4.0, "ag_ratio": 1.0, "sgpt": 20, "sgot": 16, "alkphos": 158
            }
        },
        "moderate": {
            "title": "Mild Hepatic Elevation",
            "description": "42-year-old with borderline bilirubin (1.2 mg/dL) and mildly elevated ALT/AST (52/48 IU/L).",
            "data": {
                "age": 42, "gender": "Female", "tot_bilirubin": 1.2, "direct_bilirubin": 0.4,
                "tot_proteins": 6.8, "albumin": 3.5, "ag_ratio": 1.0, "sgpt": 52, "sgot": 48, "alkphos": 220
            }
        },
        "high_risk": {
            "title": "Severe Hepatic Impairment",
            "description": "62-year-old with elevated total bilirubin (8.5 mg/dL), severe AST/ALT spikes, and low albumin (2.3 g/dL).",
            "data": {
                "age": 62, "gender": "Male", "tot_bilirubin": 8.5, "direct_bilirubin": 4.2,
                "tot_proteins": 5.4, "albumin": 2.3, "ag_ratio": 0.55, "sgpt": 180, "sgot": 210, "alkphos": 520
            }
        }
    },
    "stroke": {
        "healthy": {
            "title": "Low Neurological Risk",
            "description": "35-year-old non-smoker with no cardiovascular history, normal glucose (88 mg/dL), and healthy BMI.",
            "data": {
                "gender": "Female", "age": 35.0, "hypertension": 0, "heart_disease": 0,
                "ever_married": "Yes", "work_type": "Private", "Residence_type": "Urban",
                "avg_glucose_level": 88.0, "bmi": 22.4, "smoking_status": "never smoked"
            }
        },
        "moderate": {
            "title": "Moderate Cerebrovascular Risk",
            "description": "55-year-old former smoker with hypertension, borderline glucose (115 mg/dL), and elevated BMI (29.5).",
            "data": {
                "gender": "Male", "age": 55.0, "hypertension": 1, "heart_disease": 0,
                "ever_married": "Yes", "work_type": "Self-employed", "Residence_type": "Urban",
                "avg_glucose_level": 115.0, "bmi": 29.5, "smoking_status": "formerly smoked"
            }
        },
        "high_risk": {
            "title": "High Acute Stroke Risk",
            "description": "72-year-old smoker with hypertension, heart disease history, and elevated glucose (205 mg/dL).",
            "data": {
                "gender": "Male", "age": 72.0, "hypertension": 1, "heart_disease": 1,
                "ever_married": "Yes", "work_type": "Private", "Residence_type": "Rural",
                "avg_glucose_level": 205.0, "bmi": 29.5, "smoking_status": "smokes"
            }
        }
    },
    "hypertension": {
        "healthy": {
            "title": "Normotensive Clinical Profile",
            "description": "35-year-old with resting blood pressure 115 mmHg, normal resting ECG, and optimal cholesterol.",
            "data": {
                "age": 35.0, "gender": "Female", "chest_pain_type": "typical", "resting_bp": 115.0,
                "cholesterol": 175.0, "fasting_bs": 0.0, "resting_ecg": "normal", "max_hr": 165.0,
                "exercise_angina": "No", "oldpeak": 0.0, "st_slope": "upsloping"
            }
        },
        "moderate": {
            "title": "Stage 1 Hypertension / Borderline",
            "description": "52-year-old with resting BP 144 mmHg, borderline cholesterol (230 mg/dL), and mild ST depression.",
            "data": {
                "age": 52.0, "gender": "Male", "chest_pain_type": "atypical", "resting_bp": 144.0,
                "cholesterol": 230.0, "fasting_bs": 0.0, "resting_ecg": "normal", "max_hr": 145.0,
                "exercise_angina": "No", "oldpeak": 0.8, "st_slope": "flat"
            }
        },
        "high_risk": {
            "title": "Stage 2 Severe Hypertension",
            "description": "64-year-old male with resting BP 172 mmHg, left ventricular hypertrophy (LVH), and high cholesterol.",
            "data": {
                "age": 64.0, "gender": "Male", "chest_pain_type": "asymptomatic", "resting_bp": 172.0,
                "cholesterol": 290.0, "fasting_bs": 1.0, "resting_ecg": "LVH", "max_hr": 120.0,
                "exercise_angina": "Yes", "oldpeak": 2.4, "st_slope": "downsloping"
            }
        }
    },
    "copd": {
        "healthy": {
            "title": "Normal Spirometry / Healthy Lungs",
            "description": "38-year-old non-smoker with FEV1/FVC ratio of 0.82 and no history of exacerbations.",
            "data": {
                "age": 38.0, "pack_years": 0.0, "fev1": 3.4, "fvc": 4.1, "fev1_fvc": 0.82,
                "bmi": 23.5, "exacerbations_past_year": 0.0
            }
        },
        "moderate": {
            "title": "Moderate Airflow Obstruction (GOLD 2)",
            "description": "60-year-old former smoker (28 pack-years) with FEV1/FVC 0.62 and 1 exacerbation.",
            "data": {
                "age": 60.0, "pack_years": 28.0, "fev1": 1.8, "fvc": 2.9, "fev1_fvc": 0.62,
                "bmi": 24.0, "exacerbations_past_year": 1.0
            }
        },
        "high_risk": {
            "title": "Severe COPD / Airflow Limitation (GOLD 3/4)",
            "description": "69-year-old heavy smoker (45 pack-years) with FEV1/FVC 0.44 and frequent acute exacerbations.",
            "data": {
                "age": 69.0, "pack_years": 45.0, "fev1": 1.1, "fvc": 2.5, "fev1_fvc": 0.44,
                "bmi": 20.8, "exacerbations_past_year": 3.0
            }
        }
    }
}
