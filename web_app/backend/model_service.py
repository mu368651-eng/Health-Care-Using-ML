"""
Clinical Model Service: Unified Inference & Scoring Engine for All 7 Diseases
"""

import os
import sys
import json
import logging
from typing import Dict, Any, List, Optional
import numpy as np
import pandas as pd
import joblib
import torch
import torch.nn as nn

logger = logging.getLogger("clinical_model_service")
logging.basicConfig(level=logging.INFO)

# Base project path
PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))

# Add COPD src to path for MLP definition if not already there
copd_src = os.path.join(PROJECT_ROOT, "copd", "src")
if copd_src not in sys.path:
    sys.path.insert(0, copd_src)

from models import MLP


class ModelService:
    _instance = None

    def __init__(self):
        self.models = {}
        self.preprocessors = {}
        self.load_all_models()

    @classmethod
    def get_instance(cls):
        if cls._instance is None:
            cls._instance = ModelService()
        return cls._instance

    def load_all_models(self):
        logger.info(f"Loading clinical models from root: {PROJECT_ROOT}")

        # 1. Heart Disease
        try:
            p = os.path.join(PROJECT_ROOT, "heart desease", "heart_disease_model.pkl")
            self.models["heart"] = joblib.load(p)
            logger.info("Heart Disease model loaded.")
        except Exception as e:
            logger.error(f"Failed to load Heart Disease model: {e}")

        # 2. Kidney Disease
        try:
            p = os.path.join(PROJECT_ROOT, "kidney disease", "kidney_disease_model.pkl")
            self.models["kidney"] = joblib.load(p)
            logger.info("Kidney Disease model bundle loaded.")
        except Exception as e:
            logger.error(f"Failed to load Kidney Disease model: {e}")

        # 3. Diabetes Progression & Complication
        try:
            prog_p = os.path.join(PROJECT_ROOT, "diabetes progression", "diabetes_progression_model.pkl")
            comp_p = os.path.join(PROJECT_ROOT, "diabetes progression", "diabetes_complication_model.pkl")
            self.models["diabetes_prog"] = joblib.load(prog_p)
            self.models["diabetes_comp"] = joblib.load(comp_p)
            logger.info("Diabetes models loaded.")
        except Exception as e:
            logger.error(f"Failed to load Diabetes models: {e}")

        # 4. Liver Disease
        try:
            liver_dir = os.path.join(PROJECT_ROOT, "liver_disease", "models")
            self.models["liver"] = joblib.load(os.path.join(liver_dir, "best_model.pkl"))
            self.preprocessors["liver_scaler"] = joblib.load(os.path.join(liver_dir, "preprocessors", "scaler.pkl"))
            self.preprocessors["liver_imputer"] = joblib.load(os.path.join(liver_dir, "preprocessors", "imputer.pkl"))
            self.preprocessors["liver_encoders"] = joblib.load(os.path.join(liver_dir, "preprocessors", "encoders.pkl"))
            logger.info("Liver Disease model & preprocessors loaded.")
        except Exception as e:
            logger.error(f"Failed to load Liver Disease model: {e}")

        # 5. Stroke Prediction
        try:
            stroke_dir = os.path.join(PROJECT_ROOT, "stroke_prediction", "models")
            self.models["stroke"] = joblib.load(os.path.join(stroke_dir, "best_model.pkl"))
            self.preprocessors["stroke_prep"] = joblib.load(os.path.join(stroke_dir, "preprocessors", "preprocessor.pkl"))
            logger.info("Stroke Prediction model & preprocessor loaded.")
        except Exception as e:
            logger.error(f"Failed to load Stroke Prediction model: {e}")

        # 6. Hypertension
        try:
            htn_dir = os.path.join(PROJECT_ROOT, "hypertension", "models")
            self.models["hypertension"] = joblib.load(os.path.join(htn_dir, "best_model.pkl"))
            self.preprocessors["hypertension_prep"] = joblib.load(os.path.join(htn_dir, "preprocessors", "preprocessor.pkl"))
            logger.info("Hypertension model & preprocessor loaded.")
        except Exception as e:
            logger.error(f"Failed to load Hypertension model: {e}")

        # 7. COPD (PyTorch MLP)
        try:
            copd_dir = os.path.join(PROJECT_ROOT, "copd", "models")
            self.preprocessors["copd_scaler"] = joblib.load(os.path.join(copd_dir, "preprocessors", "scaler.pkl"))
            self.preprocessors["copd_imputer"] = joblib.load(os.path.join(copd_dir, "preprocessors", "imputer.pkl"))
            
            with open(os.path.join(copd_dir, "best_model_info.json")) as f:
                copd_info = json.load(f)
            
            raw_state = torch.load(os.path.join(copd_dir, "best_model.pt"), map_location="cpu")
            cleaned_state = {k.replace("model.", ""): v for k, v in raw_state.items()}
            mlp = MLP(input_dim=7, hidden_dims=copd_info["params"]["hidden_dims"])
            mlp.load_state_dict(cleaned_state)
            mlp.eval()
            self.models["copd"] = mlp
            logger.info("COPD PyTorch MLP loaded.")
        except Exception as e:
            logger.error(f"Failed to load COPD model: {e}")

    # =========================================================================
    # Prediction Methods for Each Disease
    # =========================================================================

    def predict_heart(self, data: Dict[str, Any]) -> Dict[str, Any]:
        pipeline = self.models["heart"]
        df = pd.DataFrame([{
            "age": int(data.get("age", 55)),
            "sex": int(data.get("sex", 1)),
            "cp": int(data.get("cp", 0)),
            "trestbps": float(data.get("trestbps", 130)),
            "chol": float(data.get("chol", 220)),
            "fbs": int(data.get("fbs", 0)),
            "restecg": int(data.get("restecg", 0)),
            "thalach": float(data.get("thalach", 150)),
            "exang": int(data.get("exang", 0)),
            "oldpeak": float(data.get("oldpeak", 0.0)),
            "slope": int(data.get("slope", 1)),
            "ca": int(data.get("ca", 0)),
            "thal": int(data.get("thal", 2))
        }])
        
        prob = float(pipeline.predict_proba(df)[0, 1])
        prediction = int(prob >= 0.5)
        
        if prob > 0.70:
            risk_level = "High"
            risk_color = "red"
            advice = "High cardiovascular risk. Prompt cardiology evaluation and stress imaging recommended."
        elif prob > 0.30:
            risk_level = "Moderate"
            risk_color = "amber"
            advice = "Moderate risk. Lifestyle modification, blood pressure monitoring, and lipid optimization indicated."
        else:
            risk_level = "Low"
            risk_color = "green"
            advice = "Low cardiovascular disease probability. Maintain current heart-healthy regimen and annual screening."

        key_indicators = []
        if df["trestbps"].iloc[0] >= 140:
            key_indicators.append(f"Elevated resting BP ({df['trestbps'].iloc[0]} mmHg)")
        if df["chol"].iloc[0] >= 240:
            key_indicators.append(f"High serum cholesterol ({df['chol'].iloc[0]} mg/dL)")
        if df["oldpeak"].iloc[0] >= 1.5:
            key_indicators.append(f"ST depression on exertion ({df['oldpeak'].iloc[0]})")
        if df["exang"].iloc[0] == 1:
            key_indicators.append("Exercise-induced angina present")
        if df["ca"].iloc[0] > 0:
            key_indicators.append(f"{df['ca'].iloc[0]} major vessel(s) occluded on fluoroscopy")

        return {
            "disease": "Heart Disease",
            "model_type": "Random Forest / Tuned Ensemble",
            "probability": round(prob, 4),
            "percentage": round(prob * 100, 1),
            "prediction": prediction,
            "prediction_label": "Heart Disease Indicated" if prediction == 1 else "No Significant Disease",
            "risk_level": risk_level,
            "risk_color": risk_color,
            "confidence": round(max(prob, 1 - prob) * 100, 1),
            "advice": advice,
            "key_indicators": key_indicators if key_indicators else ["All monitored cardiac biomarkers within normal limits"],
            "breakdown": {
                "Heart Disease Probability": round(prob, 4),
                "Absence Probability": round(1 - prob, 4)
            }
        }

    def predict_kidney(self, data: Dict[str, Any]) -> Dict[str, Any]:
        bundle = self.models["kidney"]
        model = bundle["model"]
        encoders = bundle["label_encoders"]
        features = bundle["feature_names"]
        scaler = bundle.get("scaler")
        target_encoder = bundle["target_encoder"]

        # Default clinical fields
        defaults = {
            "age": 55, "bp": 80, "sg": 1.020, "al": 0, "su": 0,
            "rbc": "normal", "pc": "normal", "pcc": "notpresent", "ba": "notpresent",
            "bgr": 110, "bu": 30, "sc": 1.0, "sod": 138, "pot": 4.4,
            "hemo": 14.5, "pcv": 42, "wc": 7500, "rc": 4.8,
            "htn": "no", "dm": "no", "cad": "no", "appet": "good", "pe": "no", "ane": "no"
        }
        patient = {feat: data.get(feat, defaults.get(feat)) for feat in features}
        df = pd.DataFrame([patient])[features].copy()

        for col, enc in encoders.items():
            if col in df.columns:
                df[col] = df[col].astype(str).apply(lambda x: enc.transform([x])[0] if x in enc.classes_ else -1)

        X = scaler.transform(df) if scaler else df.values
        probs = model.predict_proba(X)[0]
        classes = list(target_encoder.classes_)
        ckd_idx = classes.index("ckd")
        ckd_prob = float(probs[ckd_idx])

        if ckd_prob > 0.65:
            risk_level = "High"
            risk_color = "red"
            advice = "High Chronic Kidney Disease risk. Nephrology consult advised; perform repeat eGFR and 24hr urine protein."
        elif ckd_prob > 0.35:
            risk_level = "Moderate"
            risk_color = "amber"
            advice = "Borderline renal impairment. Monitor blood pressure, hydration, and renal panel in 3 months."
        else:
            risk_level = "Low"
            risk_color = "green"
            advice = "Normal renal parameters. Maintain hydration and regular routine health screenings."

        key_indicators = []
        sc = float(data.get("sc", 1.0))
        if sc >= 1.5:
            key_indicators.append(f"Elevated serum creatinine ({sc} mg/dL)")
        bu = float(data.get("bu", 30))
        if bu >= 50:
            key_indicators.append(f"High blood urea ({bu} mg/dL)")
        hemo = float(data.get("hemo", 14.0))
        if hemo < 11.5:
            key_indicators.append(f"Renal anemia risk (Hemoglobin {hemo} g/dL)")
        al = int(data.get("al", 0))
        if al >= 2:
            key_indicators.append(f"Significant proteinuria (Albumin grade {al})")
        if data.get("htn") == "yes":
            key_indicators.append("Hypertension comorbidity")
        if data.get("dm") == "yes":
            key_indicators.append("Diabetes comorbidity")

        return {
            "disease": "Chronic Kidney Disease",
            "model_type": "Logistic Regression / Scaled Pipeline",
            "probability": round(ckd_prob, 4),
            "percentage": round(ckd_prob * 100, 1),
            "prediction": int(ckd_prob >= 0.5),
            "prediction_label": "Chronic Kidney Disease (CKD)" if ckd_prob >= 0.5 else "Normal Kidney Function",
            "risk_level": risk_level,
            "risk_color": risk_color,
            "confidence": round(max(ckd_prob, 1 - ckd_prob) * 100, 1),
            "advice": advice,
            "key_indicators": key_indicators if key_indicators else ["Renal biomarkers within reference intervals"],
            "breakdown": {
                "CKD Probability": round(ckd_prob, 4),
                "Normal Probability": round(1 - ckd_prob, 4)
            }
        }

    def predict_diabetes(self, data: Dict[str, Any]) -> Dict[str, Any]:
        prog_bundle = self.models["diabetes_prog"]
        comp_bundle = self.models["diabetes_comp"]

        # Default clinical fields for diabetes progression
        defaults = {
            "age": 55, "sex": "M", "ethnicity": "Asian", "dm_type": "Type 2", "dm_duration": 5.0,
            "hba1c_baseline": 7.5, "fpg_baseline": 140.0, "bmi": 27.5, "htn": 1, "dyslipidemia": 0,
            "ckd": 0, "cvd": 0, "obesity": 0, "metformin": 1, "sulfonylurea": 0, "insulin": 0,
            "sglt2": 0, "glp1": 0, "dpp4": 0, "adherence": 80, "physical_activity": "moderate",
            "smoking": "never", "alcohol": "none", "diet_quality": "good", "ldl": 110, "hdl": 48,
            "triglycerides": 170, "egfr": 90, "uacr": 15.0, "sbp": 130, "dbp": 82, "followup_months": 12
        }
        features = prog_bundle["feature_names"]
        patient = {feat: data.get(feat, defaults.get(feat)) for feat in features}
        df = pd.DataFrame([patient])[features]

        # 1. Progression Model (3-class)
        X_prog = prog_bundle["preprocessor"].transform(df)
        prog_probs = prog_bundle["model"].predict_proba(X_prog)[0]
        prog_classes = list(prog_bundle["target_encoder"].classes_)
        prog_dict = {cls_name: round(float(p), 4) for cls_name, p in zip(prog_classes, prog_probs)}
        top_prog_class = prog_classes[np.argmax(prog_probs)]

        # 2. Complication Model (Binary)
        X_comp = comp_bundle["preprocessor"].transform(df)
        comp_probs = comp_bundle["model"].predict_proba(X_comp)[0]
        comp_prob = float(comp_probs[1]) if len(comp_probs) > 1 else float(comp_probs[0])

        if comp_prob > 0.60 or top_prog_class == "worsened":
            risk_level = "High"
            risk_color = "red"
            advice = "High complication risk with anticipated glycemic deterioration. Intensify pharmacotherapy and review dietary/adherence plan."
        elif comp_prob > 0.30 or top_prog_class == "stable":
            risk_level = "Moderate"
            risk_color = "amber"
            advice = "Moderate risk. Stable trajectory expected; reinforce lifestyle interventions and monitor quarterly HbA1c."
        else:
            risk_level = "Low"
            risk_color = "green"
            advice = "Favorable trajectory predicted (likely HbA1c improvement). Maintain current management strategy."

        key_indicators = []
        hba1c = float(data.get("hba1c_baseline", 7.5))
        if hba1c >= 8.5:
            key_indicators.append(f"High baseline HbA1c ({hba1c}%)")
        adherence = float(data.get("adherence", 80))
        if adherence < 60:
            key_indicators.append(f"Suboptimal medication adherence ({adherence}%)")
        egfr = float(data.get("egfr", 90))
        if egfr < 60:
            key_indicators.append(f"Reduced renal filtration (eGFR {egfr} mL/min)")
        uacr = float(data.get("uacr", 15.0))
        if uacr > 30.0:
            key_indicators.append(f"Microalbuminuria detected (UACR {uacr} mg/g)")

        return {
            "disease": "Diabetes Trajectory & Complication Risk",
            "model_type": "Dual Gradient Boosting & Logistic Ensemble",
            "probability": round(comp_prob, 4),
            "percentage": round(comp_prob * 100, 1),
            "prediction": 1 if comp_prob >= 0.5 else 0,
            "prediction_label": f"Progression: {top_prog_class.upper()} | Complication: {'HIGH RISK' if comp_prob >= 0.5 else 'LOW RISK'}",
            "risk_level": risk_level,
            "risk_color": risk_color,
            "confidence": round(float(np.max(prog_probs)) * 100, 1),
            "advice": advice,
            "key_indicators": key_indicators if key_indicators else ["Glycemic and metabolic biomarkers controlled"],
            "breakdown": {
                "Complication Probability": round(comp_prob, 4),
                "Progression - Improved": prog_dict.get("improved", 0.0),
                "Progression - Stable": prog_dict.get("stable", 0.0),
                "Progression - Worsened": prog_dict.get("worsened", 0.0)
            }
        }

    def predict_liver(self, data: Dict[str, Any]) -> Dict[str, Any]:
        model = self.models["liver"]
        scaler = self.preprocessors["liver_scaler"]
        imputer = self.preprocessors["liver_imputer"]
        encoders = self.preprocessors["liver_encoders"]

        num_cols = ["age", "tot_bilirubin", "direct_bilirubin", "alkphos", "sgpt", "sgot", "tot_proteins", "albumin", "ag_ratio"]
        cat_cols = ["gender"]
        cols_in_order = ["gender", "age", "tot_bilirubin", "direct_bilirubin", "tot_proteins", "albumin", "ag_ratio", "sgpt", "sgot", "alkphos"]

        df = pd.DataFrame([{
            "gender": str(data.get("gender", "Male")),
            "age": float(data.get("age", 45)),
            "tot_bilirubin": float(data.get("tot_bilirubin", 1.0)),
            "direct_bilirubin": float(data.get("direct_bilirubin", 0.3)),
            "tot_proteins": float(data.get("tot_proteins", 6.8)),
            "albumin": float(data.get("albumin", 3.4)),
            "ag_ratio": float(data.get("ag_ratio", 1.0)),
            "sgpt": float(data.get("sgpt", 35)),
            "sgot": float(data.get("sgot", 35)),
            "alkphos": float(data.get("alkphos", 180))
        }]).copy()

        df[num_cols] = imputer.transform(df[num_cols])
        for c in cat_cols:
            df[c] = encoders[c].transform(df[c].astype(str))
        df[num_cols] = scaler.transform(df[num_cols])

        prob = float(model.predict_proba(df[cols_in_order])[0, 1])
        prediction = int(prob >= 0.5)

        if prob > 0.65:
            risk_level = "High"
            risk_color = "red"
            advice = "High probability of hepatic pathology. Liver function panel, abdominal ultrasound, and hepatology referral recommended."
        elif prob > 0.35:
            risk_level = "Moderate"
            risk_color = "amber"
            advice = "Moderate liver enzyme elevation. Avoid hepatotoxic agents/alcohol, repeat LFTs in 6 weeks."
        else:
            risk_level = "Low"
            risk_color = "green"
            advice = "Normal hepatic biomarkers. Continue healthy dietary habits and routine surveillance."

        key_indicators = []
        tb = float(data.get("tot_bilirubin", 1.0))
        if tb > 1.2:
            key_indicators.append(f"Elevated total bilirubin ({tb} mg/dL)")
        sgpt = float(data.get("sgpt", 35))
        if sgpt > 45:
            key_indicators.append(f"Elevated ALT/SGPT ({sgpt} IU/L)")
        sgot = float(data.get("sgot", 35))
        if sgot > 45:
            key_indicators.append(f"Elevated AST/SGOT ({sgot} IU/L)")
        alk = float(data.get("alkphos", 180))
        if alk > 250:
            key_indicators.append(f"High alkaline phosphatase ({alk} IU/L)")
        ag = float(data.get("ag_ratio", 1.0))
        if ag < 0.8:
            key_indicators.append(f"Low A/G ratio ({ag})")

        return {
            "disease": "Liver Disease",
            "model_type": "LightGBM Gradient Boosting",
            "probability": round(prob, 4),
            "percentage": round(prob * 100, 1),
            "prediction": prediction,
            "prediction_label": "Liver Disease Indicated" if prediction == 1 else "Normal Liver Biomarkers",
            "risk_level": risk_level,
            "risk_color": risk_color,
            "confidence": round(max(prob, 1 - prob) * 100, 1),
            "advice": advice,
            "key_indicators": key_indicators if key_indicators else ["All hepatic enzymes and proteins within reference limits"],
            "breakdown": {
                "Hepatic Disease Probability": round(prob, 4),
                "Healthy Probability": round(1 - prob, 4)
            }
        }

    def predict_stroke(self, data: Dict[str, Any]) -> Dict[str, Any]:
        model = self.models["stroke"]
        preprocessor = self.preprocessors["stroke_prep"]

        df = pd.DataFrame([{
            "gender": str(data.get("gender", "Male")),
            "age": float(data.get("age", 60.0)),
            "hypertension": int(data.get("hypertension", 0)),
            "heart_disease": int(data.get("heart_disease", 0)),
            "ever_married": str(data.get("ever_married", "Yes")),
            "work_type": str(data.get("work_type", "Private")),
            "Residence_type": str(data.get("Residence_type", "Urban")),
            "avg_glucose_level": float(data.get("avg_glucose_level", 100.0)),
            "bmi": float(data.get("bmi", 26.0)),
            "smoking_status": str(data.get("smoking_status", "never smoked"))
        }])

        X_transformed = preprocessor.transform(df)
        prob = float(model.predict_proba(X_transformed)[0, 1])
        prediction = int(prob >= 0.5)

        if prob > 0.60:
            risk_level = "High"
            risk_color = "red"
            advice = "High acute cerebrovascular event risk. Urgent vascular assessment, carotid Doppler, and strict BP/glucose control recommended."
        elif prob > 0.25:
            risk_level = "Moderate"
            risk_color = "amber"
            advice = "Moderate stroke risk. Address modifiable risks: smoking cessation, blood pressure titration, and glycemic management."
        else:
            risk_level = "Low"
            risk_color = "green"
            advice = "Low stroke risk profile. Encourage regular aerobic exercise, balanced nutrition, and annual cardiovascular checkups."

        key_indicators = []
        age = float(data.get("age", 60.0))
        if age >= 65:
            key_indicators.append(f"Advanced age ({int(age)} years)")
        if int(data.get("hypertension", 0)) == 1:
            key_indicators.append("Documented hypertension")
        if int(data.get("heart_disease", 0)) == 1:
            key_indicators.append("Pre-existing cardiac condition")
        glucose = float(data.get("avg_glucose_level", 100.0))
        if glucose > 140:
            key_indicators.append(f"Hyperglycemia ({glucose} mg/dL)")
        smoking = str(data.get("smoking_status", "never smoked"))
        if "smoke" in smoking and "never" not in smoking:
            key_indicators.append(f"Smoking history ({smoking})")

        return {
            "disease": "Stroke Risk Assessment",
            "model_type": "XGBoost Classifier + SMOTE",
            "probability": round(prob, 4),
            "percentage": round(prob * 100, 1),
            "prediction": prediction,
            "prediction_label": "High Stroke Risk" if prediction == 1 else "Low Stroke Risk",
            "risk_level": risk_level,
            "risk_color": risk_color,
            "confidence": round(max(prob, 1 - prob) * 100, 1),
            "advice": advice,
            "key_indicators": key_indicators if key_indicators else ["No major neurological or vascular risk red flags"],
            "breakdown": {
                "Stroke Probability": round(prob, 4),
                "Normal Cerebrovascular": round(1 - prob, 4)
            }
        }

    def predict_hypertension(self, data: Dict[str, Any]) -> Dict[str, Any]:
        model = self.models["hypertension"]
        preprocessor = self.preprocessors["hypertension_prep"]

        df = pd.DataFrame([{
            "age": float(data.get("age", 55.0)),
            "gender": str(data.get("gender", "Male")),
            "chest_pain_type": str(data.get("chest_pain_type", "typical")),
            "resting_bp": float(data.get("resting_bp", 130.0)),
            "cholesterol": float(data.get("cholesterol", 220.0)),
            "fasting_bs": float(data.get("fasting_bs", 0.0)),
            "resting_ecg": str(data.get("resting_ecg", "normal")),
            "max_hr": float(data.get("max_hr", 150.0)),
            "exercise_angina": str(data.get("exercise_angina", "No")),
            "oldpeak": float(data.get("oldpeak", 0.0)),
            "st_slope": str(data.get("st_slope", "upsloping"))
        }])

        X_transformed = preprocessor.transform(df)
        prob = float(model.predict_proba(X_transformed)[0, 1])
        prediction = int(prob >= 0.5)

        if prob > 0.65:
            risk_level = "High"
            risk_color = "red"
            advice = "Stage 2 Hypertension detected or indicated. Initiate or adjust antihypertensive therapy and ambulatory BP monitoring."
        elif prob > 0.35:
            risk_level = "Moderate"
            risk_color = "amber"
            advice = "Stage 1 / Pre-hypertension. Implement dietary sodium reduction (DASH diet), physical activity, and weekly home BP logging."
        else:
            risk_level = "Low"
            risk_color = "green"
            advice = "Normotensive profile. Continue heart-healthy lifestyle and periodic blood pressure checks."

        key_indicators = []
        bp = float(data.get("resting_bp", 130.0))
        if bp >= 140:
            key_indicators.append(f"Elevated resting BP ({bp} mmHg)")
        chol = float(data.get("cholesterol", 220.0))
        if chol >= 240:
            key_indicators.append(f"Hypercholesterolemia ({chol} mg/dL)")
        ecg = str(data.get("resting_ecg", "normal"))
        if ecg != "normal":
            key_indicators.append(f"Abnormal ECG pattern ({ecg})")

        return {
            "disease": "Hypertension Prediction",
            "model_type": "Interpretable Logistic Regression / EBM",
            "probability": round(prob, 4),
            "percentage": round(prob * 100, 1),
            "prediction": prediction,
            "prediction_label": "Hypertensive (BP > 140 mmHg)" if prediction == 1 else "Normotensive",
            "risk_level": risk_level,
            "risk_color": risk_color,
            "confidence": round(max(prob, 1 - prob) * 100, 1),
            "advice": advice,
            "key_indicators": key_indicators if key_indicators else ["Blood pressure parameters within standard target limits"],
            "breakdown": {
                "Hypertension Probability": round(prob, 4),
                "Normotensive Probability": round(1 - prob, 4)
            }
        }

    def predict_copd(self, data: Dict[str, Any]) -> Dict[str, Any]:
        mlp = self.models["copd"]
        imputer = self.preprocessors["copd_imputer"]
        scaler = self.preprocessors["copd_scaler"]

        num_cols = ["age", "pack_years", "fev1", "fvc", "fev1_fvc", "bmi", "exacerbations_past_year"]
        fev1 = float(data.get("fev1", 2.5))
        fvc = float(data.get("fvc", 3.2))
        derived_ratio = round(fev1 / fvc, 2) if fvc > 0 else 0.75
        fev1_fvc = float(data.get("fev1_fvc", derived_ratio))

        df = pd.DataFrame([{
            "age": float(data.get("age", 60.0)),
            "pack_years": float(data.get("pack_years", 10.0)),
            "fev1": fev1,
            "fvc": fvc,
            "fev1_fvc": fev1_fvc,
            "bmi": float(data.get("bmi", 25.0)),
            "exacerbations_past_year": float(data.get("exacerbations_past_year", 0.0))
        }])[num_cols]

        imp = imputer.transform(df)
        scaled = scaler.transform(imp)

        with torch.no_grad():
            tensor_x = torch.FloatTensor(scaled)
            out = mlp(tensor_x)
            prob = float(torch.sigmoid(out).item()) if out.ndim == 0 or len(out) == 1 else float(torch.sigmoid(out)[0].item())

        prediction = int(prob >= 0.5)

        if prob > 0.65:
            risk_level = "High"
            risk_color = "red"
            advice = "High COPD likelihood with airflow obstruction. Comprehensive post-bronchodilator spirometry and pulmonology consult indicated."
        elif prob > 0.35:
            risk_level = "Moderate"
            risk_color = "amber"
            advice = "Borderline pulmonary symptoms. Smoking cessation counseling and follow-up spirometry recommended."
        else:
            risk_level = "Low"
            risk_color = "green"
            advice = "Spirometry and risk indices within normal parameters. Avoid inhalational irritants."

        key_indicators = []
        if fev1_fvc < 0.70:
            key_indicators.append(f"Obstructive ratio: FEV1/FVC < 0.70 ({fev1_fvc})")
        py = float(data.get("pack_years", 10.0))
        if py >= 20.0:
            key_indicators.append(f"Significant tobacco exposure ({py} pack-years)")
        exac = float(data.get("exacerbations_past_year", 0.0))
        if exac >= 2:
            key_indicators.append(f"Frequent acute exacerbations ({int(exac)} in past year)")
        if fev1 < 1.5:
            key_indicators.append(f"Severe FEV1 impairment ({fev1} L)")

        return {
            "disease": "Chronic Obstructive Pulmonary Disease (COPD)",
            "model_type": "PyTorch Deep MLP Neural Network",
            "probability": round(prob, 4),
            "percentage": round(prob * 100, 1),
            "prediction": prediction,
            "prediction_label": "COPD / Airflow Limitation Indicated" if prediction == 1 else "Normal Pulmonary Mechanics",
            "risk_level": risk_level,
            "risk_color": risk_color,
            "confidence": round(max(prob, 1 - prob) * 100, 1),
            "advice": advice,
            "key_indicators": key_indicators if key_indicators else ["Airflow dynamics and pulmonary markers preserved"],
            "breakdown": {
                "COPD Probability": round(prob, 4),
                "Normal Function Probability": round(1 - prob, 4)
            }
        }

    # =========================================================================
    # Master Dispatcher
    # =========================================================================

    def predict(self, disease_id: str, data: Dict[str, Any]) -> Dict[str, Any]:
        disease_map = {
            "heart": self.predict_heart,
            "kidney": self.predict_kidney,
            "diabetes": self.predict_diabetes,
            "liver": self.predict_liver,
            "stroke": self.predict_stroke,
            "hypertension": self.predict_hypertension,
            "copd": self.predict_copd
        }
        if disease_id not in disease_map:
            raise ValueError(f"Unknown disease ID '{disease_id}'. Available: {list(disease_map.keys())}")
        return disease_map[disease_id](data)

    def predict_batch(self, disease_id: str, df: pd.DataFrame) -> List[Dict[str, Any]]:
        results = []
        for idx, row in df.iterrows():
            row_dict = row.to_dict()
            pred = self.predict(disease_id, row_dict)
            results.append({
                "row_index": int(idx) + 1,
                "probability": pred["percentage"],
                "prediction_label": pred["prediction_label"],
                "risk_level": pred["risk_level"],
                "risk_color": pred["risk_color"],
                "advice": pred["advice"],
                "original_data": row_dict
            })
        return results
