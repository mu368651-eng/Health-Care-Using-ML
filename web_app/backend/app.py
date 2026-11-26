"""
FastAPI Application for Clinical Disease Prediction Suite
"""

import os
import io
import csv
from typing import Dict, Any, List
import pandas as pd
from fastapi import FastAPI, HTTPException, UploadFile, File
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from fastapi.responses import HTMLResponse, StreamingResponse

from .model_service import ModelService
from .sample_presets import PRESETS

app = FastAPI(
    title="Clinical Multi-Disease Prediction Suite API",
    description="Web portal and prediction engine for 7 clinical disease models.",
    version="2.0.0"
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

service = ModelService.get_instance()

# Static frontend paths
FRONTEND_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "frontend"))
STATIC_DIR = os.path.join(FRONTEND_DIR, "static")

if os.path.exists(STATIC_DIR):
    app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")

# =============================================================================
# Disease Metadata Schema
# =============================================================================

DISEASES_METADATA = [
    {
        "id": "heart",
        "name": "Heart Disease",
        "category": "Cardiovascular",
        "icon": "heart-pulse",
        "badge": "Random Forest",
        "benchmark": "F1 0.92 | AUC 0.954",
        "description": "Evaluates cardiovascular event risk from hemodynamics, symptoms, and exercise stress testing.",
        "fields": [
            {"name": "age", "label": "Age", "type": "number", "min": 20, "max": 90, "default": 55, "unit": "years", "category": "Demographics"},
            {"name": "sex", "label": "Sex", "type": "select", "options": [{"value": 1, "label": "Male"}, {"value": 0, "label": "Female"}], "default": 1, "category": "Demographics"},
            {"name": "cp", "label": "Chest Pain Type", "type": "select", "options": [{"value": 0, "label": "Typical Angina"}, {"value": 1, "label": "Atypical Angina"}, {"value": 2, "label": "Non-anginal Pain"}, {"value": 3, "label": "Asymptomatic"}], "default": 0, "category": "Symptoms"},
            {"name": "trestbps", "label": "Resting Blood Pressure", "type": "number", "min": 80, "max": 220, "default": 130, "unit": "mmHg", "category": "Vitals"},
            {"name": "chol", "label": "Serum Cholesterol", "type": "number", "min": 100, "max": 600, "default": 240, "unit": "mg/dL", "category": "Biomarkers"},
            {"name": "fbs", "label": "Fasting Blood Sugar > 120 mg/dL", "type": "select", "options": [{"value": 1, "label": "Yes (>120)"}, {"value": 0, "label": "No (≤120)"}], "default": 0, "category": "Biomarkers"},
            {"name": "restecg", "label": "Resting ECG", "type": "select", "options": [{"value": 0, "label": "Normal"}, {"value": 1, "label": "ST-T Abnormality"}, {"value": 2, "label": "Left Ventricular Hypertrophy"}], "default": 0, "category": "Diagnostics"},
            {"name": "thalach", "label": "Max Heart Rate Achieved", "type": "number", "min": 60, "max": 220, "default": 145, "unit": "bpm", "category": "Diagnostics"},
            {"name": "exang", "label": "Exercise Induced Angina", "type": "select", "options": [{"value": 1, "label": "Yes"}, {"value": 0, "label": "No"}], "default": 0, "category": "Symptoms"},
            {"name": "oldpeak", "label": "ST Depression (Exercise)", "type": "number", "step": 0.1, "min": 0.0, "max": 6.5, "default": 1.2, "category": "Diagnostics"},
            {"name": "slope", "label": "Slope of Peak Exercise ST", "type": "select", "options": [{"value": 0, "label": "Upsloping"}, {"value": 1, "label": "Flat"}, {"value": 2, "label": "Downsloping"}], "default": 1, "category": "Diagnostics"},
            {"name": "ca", "label": "Fluoroscopy Vessels Colored", "type": "number", "min": 0, "max": 3, "default": 0, "unit": "vessels (0-3)", "category": "Diagnostics"},
            {"name": "thal", "label": "Thalassemia Test", "type": "select", "options": [{"value": 1, "label": "Normal"}, {"value": 2, "label": "Fixed Defect"}, {"value": 3, "label": "Reversible Defect"}], "default": 2, "category": "Diagnostics"}
        ]
    },
    {
        "id": "kidney",
        "name": "Kidney Disease (CKD)",
        "category": "Renal",
        "icon": "activity",
        "badge": "Logistic Regression",
        "benchmark": "F1 0.844 | Acc 82.5%",
        "description": "Screening for Chronic Kidney Disease using comprehensive blood electrolytes, urea, creatinine, and urinalysis.",
        "fields": [
            {"name": "age", "label": "Age", "type": "number", "min": 1, "max": 100, "default": 55, "unit": "years", "category": "Demographics"},
            {"name": "bp", "label": "Blood Pressure", "type": "number", "min": 40, "max": 200, "default": 80, "unit": "mmHg", "category": "Vitals"},
            {"name": "sg", "label": "Specific Gravity", "type": "select", "options": [{"value": 1.005, "label": "1.005"}, {"value": 1.010, "label": "1.010"}, {"value": 1.015, "label": "1.015"}, {"value": 1.020, "label": "1.020"}, {"value": 1.025, "label": "1.025"}], "default": 1.020, "category": "Urinalysis"},
            {"name": "al", "label": "Albumin Grade", "type": "select", "options": [{"value": 0, "label": "0 (Negative)"}, {"value": 1, "label": "1 (Trace)"}, {"value": 2, "label": "2 (Moderate)"}, {"value": 3, "label": "3 (Severe)"}, {"value": 4, "label": "4 (Very High)"}], "default": 0, "category": "Urinalysis"},
            {"name": "su", "label": "Sugar in Urine", "type": "select", "options": [{"value": 0, "label": "0 (None)"}, {"value": 1, "label": "1"}, {"value": 2, "label": "2"}, {"value": 3, "label": "3"}, {"value": 4, "label": "4"}], "default": 0, "category": "Urinalysis"},
            {"name": "sc", "label": "Serum Creatinine", "type": "number", "step": 0.1, "min": 0.3, "max": 15.0, "default": 1.1, "unit": "mg/dL", "category": "Blood Chemistry"},
            {"name": "bu", "label": "Blood Urea", "type": "number", "min": 5, "max": 350, "default": 35, "unit": "mg/dL", "category": "Blood Chemistry"},
            {"name": "bgr", "label": "Blood Glucose Random", "type": "number", "min": 50, "max": 500, "default": 115, "unit": "mg/dL", "category": "Blood Chemistry"},
            {"name": "sod", "label": "Serum Sodium", "type": "number", "min": 100, "max": 170, "default": 138, "unit": "mEq/L", "category": "Blood Chemistry"},
            {"name": "pot", "label": "Serum Potassium", "type": "number", "step": 0.1, "min": 2.0, "max": 8.0, "default": 4.4, "unit": "mEq/L", "category": "Blood Chemistry"},
            {"name": "hemo", "label": "Hemoglobin", "type": "number", "step": 0.1, "min": 3.0, "max": 19.0, "default": 14.0, "unit": "g/dL", "category": "Hematology"},
            {"name": "pcv", "label": "Packed Cell Volume (PCV)", "type": "number", "min": 15, "max": 55, "default": 42, "unit": "%", "category": "Hematology"},
            {"name": "wc", "label": "White Blood Cell Count", "type": "number", "min": 2000, "max": 25000, "default": 7500, "unit": "cells/cumm", "category": "Hematology"},
            {"name": "rc", "label": "Red Blood Cell Count", "type": "number", "step": 0.1, "min": 2.0, "max": 7.5, "default": 4.8, "unit": "m/cmm", "category": "Hematology"},
            {"name": "rbc", "label": "Red Blood Cells (Urine)", "type": "select", "options": [{"value": "normal", "label": "Normal"}, {"value": "abnormal", "label": "Abnormal"}], "default": "normal", "category": "Urinalysis"},
            {"name": "pc", "label": "Pus Cells (Urine)", "type": "select", "options": [{"value": "normal", "label": "Normal"}, {"value": "abnormal", "label": "Abnormal"}], "default": "normal", "category": "Urinalysis"},
            {"name": "pcc", "label": "Pus Cell Clumps", "type": "select", "options": [{"value": "notpresent", "label": "Not Present"}, {"value": "present", "label": "Present"}], "default": "notpresent", "category": "Urinalysis"},
            {"name": "ba", "label": "Bacteria in Urine", "type": "select", "options": [{"value": "notpresent", "label": "Not Present"}, {"value": "present", "label": "Present"}], "default": "notpresent", "category": "Urinalysis"},
            {"name": "htn", "label": "Hypertension History", "type": "select", "options": [{"value": "no", "label": "No"}, {"value": "yes", "label": "Yes"}], "default": "no", "category": "Comorbidities"},
            {"name": "dm", "label": "Diabetes Mellitus History", "type": "select", "options": [{"value": "no", "label": "No"}, {"value": "yes", "label": "Yes"}], "default": "no", "category": "Comorbidities"},
            {"name": "cad", "label": "Coronary Artery Disease", "type": "select", "options": [{"value": "no", "label": "No"}, {"value": "yes", "label": "Yes"}], "default": "no", "category": "Comorbidities"},
            {"name": "appet", "label": "Appetite", "type": "select", "options": [{"value": "good", "label": "Good"}, {"value": "poor", "label": "Poor"}], "default": "good", "category": "Symptoms"},
            {"name": "pe", "label": "Pedal Edema", "type": "select", "options": [{"value": "no", "label": "No"}, {"value": "yes", "label": "Yes"}], "default": "no", "category": "Symptoms"},
            {"name": "ane", "label": "Anemia", "type": "select", "options": [{"value": "no", "label": "No"}, {"value": "yes", "label": "Yes"}], "default": "no", "category": "Symptoms"}
        ]
    },
    {
        "id": "diabetes",
        "name": "Diabetes Trajectory",
        "category": "Endocrine",
        "icon": "shield-alert",
        "badge": "Gradient Boosting",
        "benchmark": "Macro AUC 0.855",
        "description": "Predicts multi-month HbA1c trajectory (improved / stable / worsened) and secondary complication risk.",
        "fields": [
            {"name": "age", "label": "Age", "type": "number", "min": 18, "max": 90, "default": 55, "unit": "years", "category": "Demographics"},
            {"name": "sex", "label": "Sex", "type": "select", "options": [{"value": "M", "label": "Male"}, {"value": "F", "label": "Female"}], "default": "M", "category": "Demographics"},
            {"name": "ethnicity", "label": "Ethnicity", "type": "select", "options": [{"value": "Asian", "label": "Asian"}, {"value": "White", "label": "White"}, {"value": "Black", "label": "Black"}, {"value": "Hispanic", "label": "Hispanic"}, {"value": "Other", "label": "Other"}], "default": "Asian", "category": "Demographics"},
            {"name": "dm_type", "label": "Diabetes Type", "type": "select", "options": [{"value": "Type 2", "label": "Type 2"}, {"value": "Type 1", "label": "Type 1"}], "default": "Type 2", "category": "History"},
            {"name": "dm_duration", "label": "Diabetes Duration", "type": "number", "step": 0.5, "min": 0, "max": 40, "default": 5.0, "unit": "years", "category": "History"},
            {"name": "hba1c_baseline", "label": "Baseline HbA1c", "type": "number", "step": 0.1, "min": 4.5, "max": 16.0, "default": 7.8, "unit": "%", "category": "Biomarkers"},
            {"name": "fpg_baseline", "label": "Fasting Plasma Glucose", "type": "number", "min": 60, "max": 400, "default": 145, "unit": "mg/dL", "category": "Biomarkers"},
            {"name": "bmi", "label": "Body Mass Index (BMI)", "type": "number", "step": 0.1, "min": 16, "max": 50, "default": 28.5, "unit": "kg/m²", "category": "Anthropometrics"},
            {"name": "adherence", "label": "Medication Adherence", "type": "number", "min": 0, "max": 100, "default": 85, "unit": "%", "category": "Management"},
            {"name": "physical_activity", "label": "Physical Activity Level", "type": "select", "options": [{"value": "sedentary", "label": "Sedentary"}, {"value": "light", "label": "Light"}, {"value": "moderate", "label": "Moderate"}, {"value": "vigorous", "label": "Vigorous"}], "default": "moderate", "category": "Lifestyle"},
            {"name": "diet_quality", "label": "Diet Quality", "type": "select", "options": [{"value": "poor", "label": "Poor"}, {"value": "fair", "label": "Fair"}, {"value": "good", "label": "Good"}, {"value": "excellent", "label": "Excellent"}], "default": "good", "category": "Lifestyle"},
            {"name": "egfr", "label": "eGFR (Kidney)", "type": "number", "min": 15, "max": 140, "default": 85, "unit": "mL/min", "category": "Biomarkers"},
            {"name": "uacr", "label": "Urine Albumin/Creatinine (UACR)", "type": "number", "step": 0.1, "min": 1, "max": 400, "default": 15.0, "unit": "mg/g", "category": "Biomarkers"},
            {"name": "ldl", "label": "LDL Cholesterol", "type": "number", "min": 40, "max": 260, "default": 115, "unit": "mg/dL", "category": "Lipids"},
            {"name": "hdl", "label": "HDL Cholesterol", "type": "number", "min": 20, "max": 90, "default": 48, "unit": "mg/dL", "category": "Lipids"},
            {"name": "triglycerides", "label": "Triglycerides", "type": "number", "min": 40, "max": 500, "default": 170, "unit": "mg/dL", "category": "Lipids"},
            {"name": "sbp", "label": "Systolic BP", "type": "number", "min": 90, "max": 200, "default": 130, "unit": "mmHg", "category": "Vitals"},
            {"name": "dbp", "label": "Diastolic BP", "type": "number", "min": 50, "max": 120, "default": 82, "unit": "mmHg", "category": "Vitals"},
            {"name": "smoking", "label": "Smoking Status", "type": "select", "options": [{"value": "never", "label": "Never"}, {"value": "former", "label": "Former"}, {"value": "current", "label": "Current"}], "default": "never", "category": "Lifestyle"},
            {"name": "alcohol", "label": "Alcohol Intake", "type": "select", "options": [{"value": "none", "label": "None"}, {"value": "light", "label": "Light"}, {"value": "moderate", "label": "Moderate"}, {"value": "heavy", "label": "Heavy"}], "default": "none", "category": "Lifestyle"},
            {"name": "htn", "label": "Hypertension", "type": "select", "options": [{"value": 1, "label": "Yes"}, {"value": 0, "label": "No"}], "default": 1, "category": "Comorbidities"},
            {"name": "dyslipidemia", "label": "Dyslipidemia", "type": "select", "options": [{"value": 1, "label": "Yes"}, {"value": 0, "label": "No"}], "default": 0, "category": "Comorbidities"},
            {"name": "ckd", "label": "Chronic Kidney Disease", "type": "select", "options": [{"value": 1, "label": "Yes"}, {"value": 0, "label": "No"}], "default": 0, "category": "Comorbidities"},
            {"name": "cvd", "label": "Cardiovascular Disease", "type": "select", "options": [{"value": 1, "label": "Yes"}, {"value": 0, "label": "No"}], "default": 0, "category": "Comorbidities"},
            {"name": "obesity", "label": "Clinical Obesity", "type": "select", "options": [{"value": 1, "label": "Yes"}, {"value": 0, "label": "No"}], "default": 0, "category": "Comorbidities"},
            {"name": "metformin", "label": "Taking Metformin", "type": "select", "options": [{"value": 1, "label": "Yes"}, {"value": 0, "label": "No"}], "default": 1, "category": "Medications"},
            {"name": "sulfonylurea", "label": "Taking Sulfonylurea", "type": "select", "options": [{"value": 1, "label": "Yes"}, {"value": 0, "label": "No"}], "default": 0, "category": "Medications"},
            {"name": "insulin", "label": "Taking Insulin", "type": "select", "options": [{"value": 1, "label": "Yes"}, {"value": 0, "label": "No"}], "default": 0, "category": "Medications"},
            {"name": "sglt2", "label": "Taking SGLT2 Inhibitor", "type": "select", "options": [{"value": 1, "label": "Yes"}, {"value": 0, "label": "No"}], "default": 0, "category": "Medications"},
            {"name": "glp1", "label": "Taking GLP-1 Receptor Agonist", "type": "select", "options": [{"value": 1, "label": "Yes"}, {"value": 0, "label": "No"}], "default": 0, "category": "Medications"},
            {"name": "dpp4", "label": "Taking DPP-4 Inhibitor", "type": "select", "options": [{"value": 1, "label": "Yes"}, {"value": 0, "label": "No"}], "default": 0, "category": "Medications"},
            {"name": "followup_months", "label": "Follow-up Horizon", "type": "select", "options": [{"value": 6, "label": "6 Months"}, {"value": 12, "label": "12 Months"}, {"value": 18, "label": "18 Months"}, {"value": 24, "label": "24 Months"}], "default": 12, "category": "Management"}
        ]
    },
    {
        "id": "liver",
        "name": "Liver Disease",
        "category": "Hepatic",
        "icon": "droplet",
        "badge": "LightGBM",
        "benchmark": "AUC 0.852",
        "description": "Detects hepatic dysfunction, hepatitis, and cirrhosis from bilirubin fractions, aminotransferases, and proteins.",
        "fields": [
            {"name": "age", "label": "Age", "type": "number", "min": 4, "max": 90, "default": 45, "unit": "years", "category": "Demographics"},
            {"name": "gender", "label": "Gender", "type": "select", "options": [{"value": "Male", "label": "Male"}, {"value": "Female", "label": "Female"}], "default": "Male", "category": "Demographics"},
            {"name": "tot_bilirubin", "label": "Total Bilirubin", "type": "number", "step": 0.1, "min": 0.3, "max": 30.0, "default": 1.1, "unit": "mg/dL", "category": "Bile Chemistry"},
            {"name": "direct_bilirubin", "label": "Direct (Conjugated) Bilirubin", "type": "number", "step": 0.1, "min": 0.1, "max": 15.0, "default": 0.3, "unit": "mg/dL", "category": "Bile Chemistry"},
            {"name": "alkphos", "label": "Alkaline Phosphatase (ALP)", "type": "number", "min": 50, "max": 2000, "default": 190, "unit": "IU/L", "category": "Enzymes"},
            {"name": "sgpt", "label": "ALT / SGPT (Alanine Aminotransferase)", "type": "number", "min": 5, "max": 1500, "default": 35, "unit": "IU/L", "category": "Enzymes"},
            {"name": "sgot", "label": "AST / SGOT (Aspartate Aminotransferase)", "type": "number", "min": 5, "max": 1500, "default": 38, "unit": "IU/L", "category": "Enzymes"},
            {"name": "tot_proteins", "label": "Total Proteins", "type": "number", "step": 0.1, "min": 2.5, "max": 10.0, "default": 6.8, "unit": "g/dL", "category": "Proteins"},
            {"name": "albumin", "label": "Albumin", "type": "number", "step": 0.1, "min": 1.0, "max": 5.5, "default": 3.4, "unit": "g/dL", "category": "Proteins"},
            {"name": "ag_ratio", "label": "Albumin / Globulin (A/G) Ratio", "type": "number", "step": 0.05, "min": 0.2, "max": 2.5, "default": 1.0, "category": "Proteins"}
        ]
    },
    {
        "id": "stroke",
        "name": "Stroke Prediction",
        "category": "Neurological",
        "icon": "zap",
        "badge": "XGBoost + SMOTE",
        "benchmark": "AUC 0.924",
        "description": "Calculates stroke probability based on metabolic markers, age, blood pressure, cardiac history, and lifestyle.",
        "fields": [
            {"name": "age", "label": "Age", "type": "number", "min": 1, "max": 100, "default": 60, "unit": "years", "category": "Demographics"},
            {"name": "gender", "label": "Gender", "type": "select", "options": [{"value": "Male", "label": "Male"}, {"value": "Female", "label": "Female"}], "default": "Male", "category": "Demographics"},
            {"name": "hypertension", "label": "Hypertension History", "type": "select", "options": [{"value": 1, "label": "Yes"}, {"value": 0, "label": "No"}], "default": 0, "category": "History"},
            {"name": "heart_disease", "label": "Heart Disease History", "type": "select", "options": [{"value": 1, "label": "Yes"}, {"value": 0, "label": "No"}], "default": 0, "category": "History"},
            {"name": "ever_married", "label": "Ever Married", "type": "select", "options": [{"value": "Yes", "label": "Yes"}, {"value": "No", "label": "No"}], "default": "Yes", "category": "Demographics"},
            {"name": "work_type", "label": "Work Type", "type": "select", "options": [{"value": "Private", "label": "Private Sector"}, {"value": "Self-employed", "label": "Self-employed"}, {"value": "Govt_job", "label": "Government"}, {"value": "children", "label": "Children/Student"}, {"value": "Never_worked", "label": "Never Worked"}], "default": "Private", "category": "Demographics"},
            {"name": "Residence_type", "label": "Residence Type", "type": "select", "options": [{"value": "Urban", "label": "Urban"}, {"value": "Rural", "label": "Rural"}], "default": "Urban", "category": "Demographics"},
            {"name": "avg_glucose_level", "label": "Average Glucose Level", "type": "number", "step": 0.5, "min": 50, "max": 300, "default": 105.0, "unit": "mg/dL", "category": "Biomarkers"},
            {"name": "bmi", "label": "Body Mass Index (BMI)", "type": "number", "step": 0.1, "min": 12, "max": 60, "default": 26.5, "unit": "kg/m²", "category": "Anthropometrics"},
            {"name": "smoking_status", "label": "Smoking Status", "type": "select", "options": [{"value": "never smoked", "label": "Never Smoked"}, {"value": "formerly smoked", "label": "Formerly Smoked"}, {"value": "smokes", "label": "Currently Smokes"}, {"value": "Unknown", "label": "Unknown"}], "default": "never smoked", "category": "Lifestyle"}
        ]
    },
    {
        "id": "hypertension",
        "name": "Hypertension Risk",
        "category": "Cardiovascular",
        "icon": "gauge",
        "badge": "Explainable ML / EBM",
        "benchmark": "AUC 1.000 (InterpretML)",
        "description": "High-fidelity interpretable model predicting clinical hypertension with transparent feature attributions.",
        "fields": [
            {"name": "age", "label": "Age", "type": "number", "min": 20, "max": 90, "default": 55, "unit": "years", "category": "Demographics"},
            {"name": "gender", "label": "Gender", "type": "select", "options": [{"value": "Male", "label": "Male"}, {"value": "Female", "label": "Female"}], "default": "Male", "category": "Demographics"},
            {"name": "resting_bp", "label": "Resting Blood Pressure", "type": "number", "min": 80, "max": 230, "default": 135, "unit": "mmHg", "category": "Vitals"},
            {"name": "cholesterol", "label": "Cholesterol", "type": "number", "min": 100, "max": 550, "default": 225, "unit": "mg/dL", "category": "Biomarkers"},
            {"name": "fasting_bs", "label": "Fasting Blood Sugar > 120 mg/dL", "type": "select", "options": [{"value": 1.0, "label": "Yes (>120)"}, {"value": 0.0, "label": "No (≤120)"}], "default": 0.0, "category": "Biomarkers"},
            {"name": "resting_ecg", "label": "Resting ECG", "type": "select", "options": [{"value": "normal", "label": "Normal"}, {"value": "ST-T abnormality", "label": "ST-T Abnormality"}, {"value": "LVH", "label": "Left Ventricular Hypertrophy"}], "default": "normal", "category": "Diagnostics"},
            {"name": "max_hr", "label": "Max Heart Rate", "type": "number", "min": 60, "max": 220, "default": 150, "unit": "bpm", "category": "Diagnostics"},
            {"name": "exercise_angina", "label": "Exercise Angina", "type": "select", "options": [{"value": "No", "label": "No"}, {"value": "Yes", "label": "Yes"}], "default": "No", "category": "Symptoms"},
            {"name": "oldpeak", "label": "ST Depression", "type": "number", "step": 0.1, "min": 0.0, "max": 6.5, "default": 0.8, "category": "Diagnostics"},
            {"name": "st_slope", "label": "ST Slope", "type": "select", "options": [{"value": "upsloping", "label": "Upsloping"}, {"value": "flat", "label": "Flat"}, {"value": "downsloping", "label": "Downsloping"}], "default": "upsloping", "category": "Diagnostics"},
            {"name": "chest_pain_type", "label": "Chest Pain Type", "type": "select", "options": [{"value": "typical", "label": "Typical"}, {"value": "atypical", "label": "Atypical"}, {"value": "non-anginal", "label": "Non-anginal"}, {"value": "asymptomatic", "label": "Asymptomatic"}], "default": "typical", "category": "Symptoms"}
        ]
    },
    {
        "id": "copd",
        "name": "COPD Spirometry",
        "category": "Pulmonary",
        "icon": "wind",
        "badge": "PyTorch Deep MLP",
        "benchmark": "AUC 0.867",
        "description": "Deep learning analysis of spirometric parameters (FEV1, FVC), smoking pack-years, and exacerbation history.",
        "fields": [
            {"name": "age", "label": "Age", "type": "number", "min": 30, "max": 90, "default": 60, "unit": "years", "category": "Demographics"},
            {"name": "pack_years", "label": "Smoking Pack-Years", "type": "number", "step": 0.5, "min": 0, "max": 120, "default": 15.0, "unit": "pack-years", "category": "Exposure"},
            {"name": "fev1", "label": "FEV1 (Forced Expiratory Volume 1s)", "type": "number", "step": 0.05, "min": 0.4, "max": 5.0, "default": 2.4, "unit": "Liters", "category": "Spirometry"},
            {"name": "fvc", "label": "FVC (Forced Vital Capacity)", "type": "number", "step": 0.05, "min": 1.0, "max": 6.5, "default": 3.4, "unit": "Liters", "category": "Spirometry"},
            {"name": "fev1_fvc", "label": "FEV1 / FVC Ratio", "type": "number", "step": 0.01, "min": 0.20, "max": 0.95, "default": 0.71, "unit": "ratio", "category": "Spirometry"},
            {"name": "bmi", "label": "Body Mass Index (BMI)", "type": "number", "step": 0.1, "min": 14, "max": 50, "default": 25.0, "unit": "kg/m²", "category": "Anthropometrics"},
            {"name": "exacerbations_past_year", "label": "Exacerbations in Past Year", "type": "number", "min": 0, "max": 10, "default": 0, "unit": "events", "category": "History"}
        ]
    }
]

# =============================================================================
# API Endpoints
# =============================================================================

@app.get("/")
def serve_index():
    index_file = os.path.join(FRONTEND_DIR, "index.html")
    if os.path.exists(index_file):
        with open(index_file, "r", encoding="utf-8") as f:
            return HTMLResponse(content=f.read())
    return HTMLResponse("<h1>Clinical Prediction Suite API</h1><p>Frontend file index.html is being initialized.</p>")


@app.get("/api/diseases")
def list_diseases():
    return DISEASES_METADATA


@app.get("/api/presets/{disease_id}")
def get_presets(disease_id: str):
    if disease_id not in PRESETS:
        raise HTTPException(status_code=404, detail=f"No presets for disease '{disease_id}'")
    return PRESETS[disease_id]


@app.post("/api/predict/{disease_id}")
def predict_single(disease_id: str, payload: Dict[str, Any]):
    try:
        result = service.predict(disease_id, payload)
        return result
    except Exception as e:
        logger.error(f"Prediction failed for {disease_id}: {e}", exc_info=True)
        raise HTTPException(status_code=400, detail=str(e))


@app.post("/api/predict-batch/{disease_id}")
async def predict_batch_file(disease_id: str, file: UploadFile = File(...)):
    try:
        contents = await file.read()
        df = pd.read_csv(io.StringIO(contents.decode("utf-8", errors="ignore")))
        
        if len(df) == 0:
            raise HTTPException(status_code=400, detail="Uploaded CSV file is empty.")
        
        results = service.predict_batch(disease_id, df)
        
        # Summary metrics
        total = len(results)
        high_risk_count = sum(1 for r in results if r["risk_level"] == "High")
        moderate_risk_count = sum(1 for r in results if r["risk_level"] == "Moderate")
        low_risk_count = sum(1 for r in results if r["risk_level"] == "Low")
        avg_prob = round(sum(r["probability"] for r in results) / total, 1)

        return {
            "disease_id": disease_id,
            "total_records": total,
            "high_risk_count": high_risk_count,
            "moderate_risk_count": moderate_risk_count,
            "low_risk_count": low_risk_count,
            "average_probability": avg_prob,
            "patients": results[:200]  # Return preview
        }
    except Exception as e:
        logger.error(f"Batch prediction failed: {e}", exc_info=True)
        raise HTTPException(status_code=400, detail=str(e))


@app.get("/api/download-template/{disease_id}")
def download_template(disease_id: str):
    meta = next((d for d in DISEASES_METADATA if d["id"] == disease_id), None)
    if not meta:
        raise HTTPException(status_code=404, detail="Disease not found.")
    
    presets = PRESETS.get(disease_id, {})
    field_names = [f["name"] for f in meta["fields"]]

    output = io.StringIO()
    writer = csv.DictWriter(output, fieldnames=field_names)
    writer.writeheader()

    # Add preset sample rows for reference
    for p_key, p_val in presets.items():
        row = {f: p_val["data"].get(f, "") for f in field_names}
        writer.writerow(row)

    output.seek(0)
    return StreamingResponse(
        io.BytesIO(output.getvalue().encode("utf-8")),
        media_type="text/csv",
        headers={"Content-Disposition": f"attachment; filename={disease_id}_sample_patients.csv"}
    )
