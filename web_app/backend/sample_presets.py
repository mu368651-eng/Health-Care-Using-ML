"""
Sample Presets for One-Click Quick Fill in the Clinical Dashboard
Provides clinically realistic Healthy, Moderate Risk, and High Risk profiles for all 7 diseases.
"""

PRESETS = {
    "heart": {
        "healthy": {
            "title": "Low Risk / Healthy Adult",
            "description": "42-year-old active non-smoker with normal BP, cholesterol and ECG.",
            "data": {
                "age": 42, "sex": 0, "cp": 1, "trestbps": 115, "chol": 180, "fbs": 0,
                "restecg": 0, "thalach": 168, "exang": 0, "oldpeak": 0.0, "slope": 0,
                "ca": 0, "thal": 1
            }
        },
        "moderate": {
            "title": "Moderate Risk / Borderline",
            "description": "56-year-old with borderline blood pressure and mild ST depression on exercise.",
            "data": {
                "age": 56, "sex": 1, "cp": 2, "trestbps": 138, "chol": 245, "fbs": 0,
                "restecg": 1, "thalach": 142, "exang": 0, "oldpeak": 1.4, "slope": 1,
                "ca": 1, "thal": 2
            }
        },
        "high_risk": {
            "title": "High Risk / Acute Coronary Profile",
            "description": "67-year-old male with severe exercise angina, high cholesterol, fluoroscopy vessels blocked.",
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
            "description": "32-year-old with optimal creatinine, normal urinalysis, and clear renal biomarkers.",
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
            "description": "58-year-old with mild proteinuria, elevated urea, and controlled hypertension.",
            "data": {
                "age": 58, "bp": 130, "sg": 1.015, "al": 1, "su": 0,
                "rbc": "normal", "pc": "normal", "pcc": "notpresent", "ba": "notpresent",
                "bgr": 135, "bu": 48, "sc": 1.6, "sod": 137, "pot": 4.7,
                "hemo": 12.1, "pcv": 36, "wc": 8200, "rc": 4.1,
                "htn": "yes", "dm": "no", "cad": "no", "appet": "good", "pe": "no", "ane": "no"
            }
        },
        "high_risk": {
            "title": "High Risk / Advanced CKD",
            "description": "68-year-old with elevated serum creatinine (4.2 mg/dL), severe anemia, and edema.",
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
            "title": "Controlled Glycemia / Low Complication Risk",
            "description": "50-year-old with well-managed HbA1c (6.2%), high medication adherence, active lifestyle.",
            "data": {
                "age": 50, "sex": "F", "ethnicity": "Asian", "dm_type": "Type 2", "dm_duration": 2.5,
                "hba1c_baseline": 6.2, "fpg_baseline": 110.0, "bmi": 24.2, "htn": 0, "dyslipidemia": 0,
                "ckd": 0, "cvd": 0, "obesity": 0, "metformin": 1, "sulfonylurea": 0, "insulin": 0,
                "sglt2": 0, "glp1": 0, "dpp4": 0, "adherence": 95, "physical_activity": "moderate",
                "smoking": "never", "alcohol": "none", "diet_quality": "good", "ldl": 95, "hdl": 55,
                "triglycerides": 130, "egfr": 98, "uacr": 8.0, "sbp": 120, "dbp": 78, "followup_months": 12
            }
        },
        "moderate": {
            "title": "Suboptimal Glycemia / Moderate Progression",
            "description": "59-year-old with HbA1c 7.9%, fair diet, moderate medication adherence.",
            "data": {
                "age": 59, "sex": "M", "ethnicity": "White", "dm_type": "Type 2", "dm_duration": 7.0,
                "hba1c_baseline": 7.9, "fpg_baseline": 155.0, "bmi": 29.1, "htn": 1, "dyslipidemia": 1,
                "ckd": 0, "cvd": 0, "obesity": 0, "metformin": 1, "sulfonylurea": 1, "insulin": 0,
                "sglt2": 0, "glp1": 0, "dpp4": 0, "adherence": 75, "physical_activity": "light",
                "smoking": "former", "alcohol": "light", "diet_quality": "fair", "ldl": 125, "hdl": 42,
                "triglycerides": 210, "egfr": 78, "uacr": 28.0, "sbp": 138, "dbp": 84, "followup_months": 12
            }
        },
        "high_risk": {
            "title": "Severe Dysglycemia & High Complication Risk",
            "description": "66-year-old with HbA1c 10.5%, long disease duration, renal compromise and poor adherence.",
            "data": {
                "age": 66, "sex": "M", "ethnicity": "Black", "dm_type": "Type 2", "dm_duration": 16.0,
                "hba1c_baseline": 10.5, "fpg_baseline": 230.0, "bmi": 35.8, "htn": 1, "dyslipidemia": 1,
                "ckd": 1, "cvd": 1, "obesity": 1, "metformin": 1, "sulfonylurea": 0, "insulin": 1,
                "sglt2": 1, "glp1": 0, "dpp4": 0, "adherence": 40, "physical_activity": "sedentary",
                "smoking": "current", "alcohol": "moderate", "diet_quality": "poor", "ldl": 175, "hdl": 33,
                "triglycerides": 340, "egfr": 42, "uacr": 120.0, "sbp": 165, "dbp": 96, "followup_months": 12
            }
        }
    },
    "liver": {
        "healthy": {
            "title": "Normal Hepatic Profile",
            "description": "30-year-old with normal bilirubin, standard transaminases (ALT/AST), and healthy protein levels.",
            "data": {
                "age": 30, "gender": "Female", "tot_bilirubin": 0.8, "direct_bilirubin": 0.2,
                "tot_proteins": 7.2, "albumin": 4.1, "ag_ratio": 1.2, "sgpt": 24, "sgot": 22, "alkphos": 160
            }
        },
        "moderate": {
            "title": "Mild Hepatic Elevation",
            "description": "48-year-old with mild transaminase elevation and borderline direct bilirubin.",
            "data": {
                "age": 48, "gender": "Male", "tot_bilirubin": 1.7, "direct_bilirubin": 0.6,
                "tot_proteins": 6.8, "albumin": 3.4, "ag_ratio": 0.95, "sgpt": 58, "sgot": 62, "alkphos": 240
            }
        },
        "high_risk": {
            "title": "Severe Hepatic Impairment",
            "description": "62-year-old with elevated total bilirubin (8.5 mg/dL), severe AST/ALT spikes, low albumin.",
            "data": {
                "age": 62, "gender": "Male", "tot_bilirubin": 8.5, "direct_bilirubin": 4.2,
                "tot_proteins": 5.4, "albumin": 2.3, "ag_ratio": 0.55, "sgpt": 180, "sgot": 210, "alkphos": 520
            }
        }
    },
    "stroke": {
        "healthy": {
            "title": "Low Neurological Risk",
            "description": "35-year-old with no cardiovascular history, normal fasting glucose, normal BMI.",
            "data": {
                "gender": "Female", "age": 35.0, "hypertension": 0, "heart_disease": 0,
                "ever_married": "Yes", "work_type": "Private", "Residence_type": "Urban",
                "avg_glucose_level": 88.0, "bmi": 22.4, "smoking_status": "never smoked"
            }
        },
        "moderate": {
            "title": "Moderate Cerebrovascular Risk",
            "description": "58-year-old former smoker with stage 1 hypertension and prediabetic glucose levels.",
            "data": {
                "gender": "Male", "age": 58.0, "hypertension": 1, "heart_disease": 0,
                "ever_married": "Yes", "work_type": "Private", "Residence_type": "Urban",
                "avg_glucose_level": 142.0, "bmi": 29.3, "smoking_status": "formerly smoked"
            }
        },
        "high_risk": {
            "title": "High Acute Stroke Risk",
            "description": "73-year-old smoker with chronic hypertension, heart disease history, and marked hyperglycemia.",
            "data": {
                "gender": "Male", "age": 73.0, "hypertension": 1, "heart_disease": 1,
                "ever_married": "Yes", "work_type": "Self-employed", "Residence_type": "Rural",
                "avg_glucose_level": 225.0, "bmi": 34.6, "smoking_status": "smokes"
            }
        }
    },
    "hypertension": {
        "healthy": {
            "title": "Normotensive Clinical Profile",
            "description": "35-year-old with resting blood pressure of 115 mmHg, normal resting ECG and normal cholesterol.",
            "data": {
                "age": 35.0, "gender": "Female", "chest_pain_type": "typical", "resting_bp": 115.0,
                "cholesterol": 175.0, "fasting_bs": 0.0, "resting_ecg": "normal", "max_hr": 165.0,
                "exercise_angina": "No", "oldpeak": 0.0, "st_slope": "upsloping"
            }
        },
        "moderate": {
            "title": "Stage 1 Hypertension / Borderline",
            "description": "52-year-old with resting BP 138 mmHg, borderline cholesterol and mild ST depression.",
            "data": {
                "age": 52.0, "gender": "Male", "chest_pain_type": "atypical", "resting_bp": 138.0,
                "cholesterol": 230.0, "fasting_bs": 0.0, "resting_ecg": "normal", "max_hr": 145.0,
                "exercise_angina": "No", "oldpeak": 0.8, "st_slope": "flat"
            }
        },
        "high_risk": {
            "title": "Stage 2 Severe Hypertension",
            "description": "64-year-old male with resting BP 172 mmHg, left ventricular hypertrophy (LVH), high cholesterol.",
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
            "description": "58-year-old former smoker (20 pack-years) with FEV1/FVC 0.65 and 1 exacerbation.",
            "data": {
                "age": 58.0, "pack_years": 20.0, "fev1": 2.1, "fvc": 3.2, "fev1_fvc": 0.65,
                "bmi": 25.4, "exacerbations_past_year": 1.0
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
