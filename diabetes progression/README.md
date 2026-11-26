# Diabetes Progression Prediction System

A machine learning system for predicting diabetes progression (HbA1c trajectory) and complication risk based on clinical parameters.

## Project Structure

```
diabetes progression/
├── diabetes_progression.csv        # Synthetic dataset (1000 samples)
├── diabetes_progression.py         # Training pipeline with evaluation
├── predict.py                      # Batch prediction script
├── predict_interactive.py          # Interactive CLI for single predictions
├── diabetes_progression_model.pkl  # Trained progression model + preprocessors
├── diabetes_complication_model.pkl # Trained complication model + preprocessors
├── evaluation_plots_progression.png # Model evaluation visualizations
├── evaluation_plots_complication.png # Model evaluation visualizations
├── requirements.txt                # Python dependencies
└── README.md                       # This file
```

## Features

- **29 clinical features** including demographics, labs, medications, comorbidities, lifestyle
- **Dual prediction targets**:
  - **HbA1c Progression**: 3-class (improved / stable / worsened)
  - **Complication Risk**: Binary (high / low)
- **Multiple model comparison** (Random Forest, Gradient Boosting, HistGradientBoosting, Logistic Regression, SVM)
- **Hyperparameter tuning** with GridSearchCV
- **Comprehensive evaluation** (accuracy, precision, recall, F1, AUC-ROC)
- **Visualization** (ROC curves, confusion matrix, prediction distribution, feature importance)
- **Batch prediction** from CSV files
- **Interactive CLI** for single patient predictions

## Clinical Features

| Category | Features |
|----------|----------|
| Demographics | age, sex, ethnicity |
| Diabetes History | dm_type, dm_duration, hba1c_baseline, fpg_baseline |
| Anthropometrics | bmi, obesity |
| Comorbidities | htn, dyslipidemia, ckd, cvd |
| Medications | metformin, sulfonylurea, insulin, sglt2, glp1, dpp4 |
| Adherence | adherence (%) |
| Lifestyle | physical_activity, smoking, alcohol, diet_quality |
| Lipids | ldl, hdl, triglycerides |
| Renal | egfr, uacr |
| Blood Pressure | sbp, dbp |
| Follow-up | followup_months |

## Setup

```bash
pip install -r requirements.txt
```

Required packages:
- pandas >= 1.5.0
- numpy >= 1.21.0
- scikit-learn >= 1.1.0
- joblib >= 1.1.0
- matplotlib >= 3.5.0
- seaborn >= 0.11.0

## Usage

### 1. Generate Dataset (First Time)

```bash
python create_dataset.py
```

Creates `diabetes_progression.csv` with 1000 synthetic patients.

### 2. Train Models

```bash
# Train HbA1c progression model (3-class)
python diabetes_progression.py progression

# Train complication risk model (binary)
python diabetes_progression.py complication
```

Each will:
- Load/generate the dataset
- Preprocess data (encode categorical variables, scale numerical)
- Train 5 models with hyperparameter tuning
- Select best model by macro F1-score
- Generate evaluation plots
- Save model to `.pkl` file

### 3. Interactive Prediction (Single Patient)

```bash
python predict_interactive.py
```

Select target (progression or complication), enter patient details when prompted. The system will display:
- Prediction (improved/stable/worsened OR high/low risk)
- Confidence score
- Probability breakdown
- Clinical recommendation

### 4. Batch Prediction (CSV File)

```bash
# Progression prediction
python predict.py input_patients.csv predictions.csv progression

# Complication prediction
python predict.py input_patients.csv predictions.csv complication
```

Input CSV must contain the 29 feature columns (no target needed).

Output includes predictions, confidence scores, and probabilities for each class.

### 5. Demo Batch Prediction (No Input File)

```bash
python predict.py
```

Generates 10 random sample predictions and saves to `predictions.csv`.

## Model Performance (Typical)

### HbA1c Progression (3-class)
| Metric | Score |
|--------|-------|
| Accuracy | ~75-80% |
| Macro F1 | ~70-75% |
| Macro AUC | ~80-85% |

### Complication Risk (Binary)
| Metric | Score |
|--------|-------|
| Accuracy | ~80-85% |
| F1 | ~75-80% |
| AUC | ~85-90% |

*Performance varies with random seed; synthetic dataset has inherent noise.*

## Top Predictive Features (Typical)

**Progression:**
1. Baseline HbA1c
2. Medication adherence
3. SGLT2/GLP-1 use
4. Diabetes duration
5. Physical activity
6. Diet quality
7. CKD status

**Complication Risk:**
1. Follow-up HbA1c (derived)
2. eGFR / UACR
3. Baseline complications (CKD, CVD)
4. Diabetes duration
5. Blood pressure control
6. Lipid levels

## Example Interactive Session

```
DIABETES PROGRESSION PREDICTION SYSTEM
Interactive Command-Line Interface

Select prediction target:
  1. HbA1c Progression (improved/stable/worsened)
  2. Complication Risk (high/low)
Enter choice (1 or 2) [default: 1]: 1

[OK] Model loaded successfully!
  Model type: HistGradientBoostingClassifier
  Features: 29
  Target: progression
  Classes: ['improved', 'stable', 'worsened']

DIABETES PROGRESSION PREDICTION - PATIENT DATA ENTRY

Enter patient details (press Enter for default values):

  age (Age in years, range (18, 90)): 58
  sex (Sex) ['M', 'F']: M
  ...
  followup_months (Follow-up period (months)) [6, 12, 18, 24]: 12

PREDICTION RESULT

  >>> PREDICTION: STABLE GLYCEMIC CONTROL <<<
  >>> Confidence: 68.2%

  [=] STABLE: HbA1c likely to remain within +/-0.5%
      Monitor and consider optimization if near targets.

  Probability Breakdown:
    improved: 18.5%
    stable: 68.2%
    worsened: 13.3%

  Note: This is a screening tool, not a medical diagnosis.
  Always consult a healthcare professional for medical advice.
```

## Important Disclaimer

**This system is for educational and screening purposes only.** It is not a substitute for professional medical diagnosis. Clinical decisions should always be made by qualified healthcare providers considering the full clinical context.

## Dataset

The synthetic dataset is generated based on clinical knowledge of diabetes progression factors:
- 1000 patients with realistic feature distributions
- HbA1c change simulated based on treatment effects, adherence, lifestyle, comorbidities
- Progression categories: improved (≥0.5% decrease), stable (±0.5%), worsened (≥0.5% increase)
- Complication risk based on glycemic control, renal function, cardiovascular status

For production use, replace with real clinical data (e.g., from EHR systems).

## License

Educational use only.