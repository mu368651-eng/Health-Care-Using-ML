# Kidney Disease Prediction System

A complete machine learning system for predicting Chronic Kidney Disease (CKD) based on clinical parameters.

## Project Structure

```
kidney disease/
├── kidney_disease.csv              # Synthetic dataset (400 samples)
├── kidney_disease_prediction.py    # Training pipeline with evaluation
├── predict.py                      # Batch prediction script
├── predict_interactive.py          # Interactive CLI for single predictions
├── kidney_disease_model.pkl        # Trained model + preprocessors
├── evaluation_plots.png            # Model evaluation visualizations
├── requirements.txt                # Python dependencies
└── README.md                       # This file
```

## Features

- **24 clinical features** including demographics, lab results, and comorbidities
- **Multiple model comparison** (Random Forest, Gradient Boosting, Logistic Regression, SVM)
- **Hyperparameter tuning** with GridSearchCV
- **Comprehensive evaluation** (accuracy, precision, recall, F1, AUC-ROC)
- **Visualization** (ROC curve, feature importance, confusion matrix, prediction distribution)
- **Batch prediction** from CSV files
- **Interactive CLI** for single patient predictions

## Clinical Features

| Category | Features |
|----------|----------|
| Demographics | age, bp (blood pressure) |
| Urinalysis | sg (specific gravity), al (albumin), su (sugar), rbc, pc, pcc, ba |
| Blood Tests | bgr (glucose), bu (urea), sc (creatinine), sod (sodium), pot (potassium), hemo (hemoglobin), pcv, wc, rc |
| Comorbidities | htn (hypertension), dm (diabetes), cad (coronary artery disease) |
| Symptoms | appet (appetite), pe (pedal edema), ane (anemia) |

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

### 1. Train the Model

```bash
python kidney_disease_prediction.py
```

This will:
- Load/generate the dataset
- Preprocess data (encode categorical variables)
- Train 4 models with hyperparameter tuning
- Select best model (Logistic Regression achieved 82.5% accuracy, 84.4% F1)
- Generate evaluation plots
- Save model to `kidney_disease_model.pkl`

### 2. Interactive Prediction (Single Patient)

```bash
python predict_interactive.py
```

Enter patient details when prompted. The system will display:
- Prediction (CKD / No CKD)
- Confidence score
- Probability breakdown
- Medical recommendation

### 3. Batch Prediction (CSV File)

Prepare a CSV file with the 24 feature columns (no target column needed):

```bash
python predict.py input_patients.csv predictions.csv
```

Output includes predictions, confidence scores, and original features.

### 4. Demo Batch Prediction (No Input File)

```bash
python predict.py
```

Generates 10 random sample predictions and saves to `predictions.csv`.

## Model Performance (Test Set)

| Metric | Score |
|--------|-------|
| Accuracy | 82.5% |
| Precision | 80.9% |
| Recall | 88.4% |
| F1 Score | 84.4% |
| AUC-ROC | 85.7% |

**Confusion Matrix:**
```
                 Predicted
              No CKD   CKD
Actual No CKD   28      9
Actual CKD       5     38
```

## Top Predictive Features

1. **Serum Creatinine (sc)** - Strongest predictor
2. **Blood Urea (bu)** - Kidney function marker
3. **Hemoglobin (hemo)** - Anemia indicator
4. **Packed Cell Volume (pcv)** - Related to anemia
5. **Diabetes Mellitus (dm)** - Major risk factor
6. **Hypertension (htn)** - Major risk factor
7. **Age** - Risk increases with age
8. **Albumin (al)** - Proteinuria indicator

## Example Interactive Session

```
KIDNEY DISEASE PREDICTION SYSTEM
Interactive Command-Line Interface

✓ Model loaded successfully!
  Model type: LogisticRegression
  Features: 24
  Classes: ['ckd' 'notckd']

KIDNEY DISEASE PREDICTION - PATIENT DATA ENTRY

Enter patient details (press Enter for default/random values):

  age (Age in years, range (1, 100)): 65
  bp (Blood pressure (mmHg), range (40, 200)): 140
  sg (Specific gravity [1.005, 1.01, 1.015, 1.02, 1.025]): 1.020
  al (Albumin (0-5), range (0, 5)): 3
  ...
  ane (Anemia [yes, no]): yes

PREDICTION RESULT

  >>> PREDICTION: CHRONIC KIDNEY DISEASE (CKD) <<<
  >>> Confidence: 87.3%

  ⚠  RECOMMENDATION: Consult a nephrologist for further evaluation.
      This prediction indicates higher risk of kidney disease.

  Probability Breakdown:
    No CKD: 12.7%
    CKD:    87.3%

  Note: This is a screening tool, not a medical diagnosis.
  Always consult a healthcare professional for medical advice.
```

## Important Disclaimer

**This system is for educational and screening purposes only.** It is not a substitute for professional medical diagnosis. Always consult a qualified healthcare provider for medical decisions.

## Dataset

The synthetic dataset is generated based on the UCI Kidney Disease dataset characteristics with 400 samples (185 CKD, 215 non-CKD). For production use, replace with real clinical data.

## License

Educational use only.