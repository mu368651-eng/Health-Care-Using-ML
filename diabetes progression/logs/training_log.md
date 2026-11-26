# Diabetes Progression Prediction - Training Log

## Project Overview
- **Dataset**: diabetes_progression.csv (1000 samples, 36 features)
- **Two Targets**: 
  1. Progression (3-class: improved, stable, worsened)
  2. Complication (binary: 0, 1)
- **Class Distribution (Progression)**: improved: 554, stable: 377, worsened: 69
- **Complication Rate**: 34.90%

---

## Traditional ML Training - Progression (diabetes_progression.py progression)
**Date**: 2026-11-05  
**Script**: diabetes_progression.py  
**Target**: progression (3-class)  
**Status**: ✅ Completed

### Pipeline Steps
1. **Data Loading**: Loaded CSV, checked distributions
2. **Preprocessing**:
   - Target: progression (dropped progression, complication, hba1c_followup, hba1c_change)
   - Categorical features (7): sex, ethnicity, dm_type, physical_activity, smoking, alcohol, diet_quality
   - Numerical features (24): age, dm_duration, hba1c_baseline, fpg_baseline, bmi, htn, dyslipidemia, ckd, cvd, obesity, metformin, sulfonylurea, insulin, sglt2, glp1, dpp4, adherence, ldl, hdl, triglycerides, egfr, uacr, sbp, dbp, followup_months
   - ColumnTransformer: SimpleImputer + StandardScaler (numeric), SimpleImputer + OrdinalEncoder (categorical)
   - Train/test split (80/20, stratified)
3. **Models Trained** (GridSearchCV, 5-fold StratifiedKFold, F1 macro):
   - Random Forest
   - Gradient Boosting
   - Hist Gradient Boosting
   - Logistic Regression
   - SVM

### Hyperparameter Grids
- **Random Forest**: n_estimators=[100,200,300], max_depth=[10,20,None], min_samples_split=[2,5,10]
- **Gradient Boosting**: n_estimators=[100,200], learning_rate=[0.05,0.1,0.2], max_depth=[3,5,7]
- **Hist Gradient Boosting**: max_iter=[100,200], learning_rate=[0.05,0.1], max_depth=[3,5,None]
- **Logistic Regression**: C=[0.1,1,10,100], solver=[lbfgs,liblinear]
- **SVM**: C=[0.1,1,10], kernel=[rbf,linear]

### Results
| Model | Best Params | CV F1 (macro) | Test Acc | Test Prec (macro) | Test Rec (macro) | Test F1 (macro) | Test AUC (macro) |
|-------|-------------|---------------|----------|-------------------|------------------|-----------------|------------------|
| Random Forest | max_depth=20, min_samples_split=2, n_estimators=200 | 0.4892 | 0.6750 | 0.4364 | 0.4674 | 0.4510 | 0.8154 |
| Gradient Boosting | learning_rate=0.2, max_depth=5, n_estimators=200 | 0.5535 | 0.6700 | 0.5829 | 0.5282 | 0.5435 | 0.7923 |
| Hist Gradient Boosting | learning_rate=0.1, max_depth=None, max_iter=200 | 0.5364 | 0.6750 | 0.6402 | 0.5327 | 0.5557 | 0.8300 |
| **Logistic Regression** ⭐ | **C=100, solver=lbfgs** | **0.6169** | **0.7300** | **0.6374** | **0.6131** | **0.6233** | **0.8553** |
| SVM | C=10, kernel=linear | 0.5888 | 0.7000 | 0.5888 | 0.5506 | 0.5622 | 0.8462 |

### Best Model: Logistic Regression (F1 macro = 0.6233)
- **Classification Report**:
  - improved: precision=0.82, recall=0.83, f1=0.83 (support=111)
  - stable: precision=0.64, recall=0.65, f1=0.64 (support=75)
  - worsened: precision=0.45, recall=0.36, f1=0.40 (support=14)
- **Confusion Matrix**: [[92,19,0], [20,49,6], [0,9,5]]
- **Key Issue**: Severe class imbalance (worsened only 69 samples = 6.9%)

### Artifacts Created
- diabetes_progression_model.pkl
- evaluation_plots_progression.png

---

## Traditional ML Training - Complication (diabetes_progression.py complication)
**Date**: 2026-11-05  
**Script**: diabetes_progression.py  
**Target**: complication (binary)  
**Status**: ✅ Completed

### Pipeline Steps
Same preprocessing as progression, but target = complication (binary 0/1)

### Results
| Model | Best Params | CV F1 (macro) | Test Acc | Test Prec (macro) | Test Rec (macro) | Test F1 (macro) |
|-------|-------------|---------------|----------|-------------------|------------------|-----------------|
| Random Forest | max_depth=10, min_samples_split=10, n_estimators=300 | 0.7602 | 0.7800 | 0.7676 | 0.7319 | 0.7429 |
| **Gradient Boosting** ⭐ | **learning_rate=0.05, max_depth=3, n_estimators=100** | **0.7832** | **0.8350** | **0.8219** | **0.8104** | **0.8155** |
| Hist Gradient Boosting | learning_rate=0.05, max_depth=3, max_iter=100 | 0.7631 | 0.8200 | 0.8074 | 0.7890 | 0.7965 |
| Logistic Regression | C=1, solver=lbfgs | 0.7749 | 0.7950 | 0.7755 | 0.7698 | 0.7724 |
| SVM | C=0.1, kernel=linear | 0.7737 | 0.8000 | 0.7826 | 0.7703 | 0.7756 |

### Best Model: Gradient Boosting (F1 macro = 0.8155)
- **Classification Report**:
  - 0 (No Complication): precision=0.86, recall=0.89, f1=0.88 (support=130)
  - 1 (Complication): precision=0.78, recall=0.73, f1=0.76 (support=70)
- **Confusion Matrix**: [[116, 14], [19, 51]]
- **AUC Issue**: AUC returned 0.0000 due to multiclass handling bug in evaluation code

### Artifacts Created
- diabetes_complication_model.pkl
- evaluation_plots_complication.png

---

## Deep Learning Training - Progression (diabetes_progression_deep_learning.py progression)
**Date**: 2026-11-05  
**Script**: diabetes_progression_deep_learning.py  
**Target**: progression (3-class)  
**Status**: ✅ Completed  
**Framework**: PyTorch 2.14.0 (CPU)

### Pipeline Steps
1. **Same preprocessing** as traditional ML (ColumnTransformer)
2. **Train/Val/Test Split**: 64%/16%/20% (stratified)
3. **Architectures Tested**:
   - Deep Net (256-128-64)
   - Deep Net (512-256-128)
   - Wide Net (1024-512)
   - Shallow Net (128-64)
4. **Training Config**:
   - Optimizer: Adam (lr=0.001, weight_decay=1e-4)
   - Loss: CrossEntropyLoss
   - Scheduler: ReduceLROnPlateau (patience=15, factor=0.5)
   - Early Stopping: patience=25
   - Max Epochs: 150
   - Batch Size: 64

### Results
| Architecture | Test Acc | Test Prec (macro) | Test Rec (macro) | Test F1 (macro) | Test AUC (macro) | Epochs |
|--------------|----------|-------------------|------------------|-----------------|------------------|--------|
| Deep Net (256-128-64) | 0.6850 | 0.5454 | 0.5387 | 0.5416 | 0.8083 | 34 |
| Deep Net (512-256-128) | 0.6900 | 0.5636 | 0.5460 | 0.5521 | 0.8237 | 54 |
| **Wide Net (1024-512)** ⭐ | **0.6700** | **0.5811** | **0.5534** | **0.5631** | **0.8167** | 51 |
| Shallow Net (128-64) | 0.6850 | 0.5454 | 0.5387 | 0.5416 | 0.8140 | 56 |

### Best Model: Wide Net (1024-512) (F1 macro = 0.5631)
- **Classification Report**:
  - improved: precision=0.79, recall=0.75, f1=0.77 (support=111)
  - stable: precision=0.55, recall=0.63, f1=0.59 (support=75)
  - worsened: precision=0.40, recall=0.29, f1=0.33 (support=14)
- **Confusion Matrix**: [[83,28,0], [22,47,6], [0,10,4]]

### Comparison: Traditional ML vs Deep Learning (Progression)
| Metric | Logistic Regression (Traditional) | Wide Net (1024-512) (DL) |
|--------|----------------------------------|--------------------------|
| Accuracy | 0.7300 | 0.6700 |
| Precision (macro) | 0.6374 | 0.5811 |
| Recall (macro) | 0.6131 | 0.5534 |
| **F1 (macro)** | **0.6233** | **0.5631** |
| AUC (macro) | 0.8553 | 0.8167 |

**Conclusion**: Traditional ML significantly outperforms DL on progression task (class imbalance + small sample size for minority class)

---

## Deep Learning Training - Complication (diabetes_progression_deep_learning.py complication)
**Date**: 2026-11-05  
**Script**: diabetes_progression_deep_learning.py  
**Target**: complication (binary)  
**Status**: ✅ Completed

### Results
| Architecture | Test Acc | Test Prec (macro) | Test Rec (macro) | Test F1 (macro) | Epochs |
|--------------|----------|-------------------|------------------|-----------------|--------|
| Deep Net (256-128-64) | 0.7700 | 0.7474 | 0.7505 | 0.7489 | 27 |
| Deep Net (512-256-128) | 0.7850 | 0.7637 | 0.7687 | 0.7660 | 42 |
| Wide Net (1024-512) | 0.7900 | 0.7692 | 0.7758 | 0.7721 | 30 |
| **Shallow Net (128-64)** ⭐ | **0.7950** | **0.7751** | **0.7863** | **0.7795** | 30 |

### Best Model: Shallow Net (128-64) (F1 macro = 0.7795)
- **Classification Report**:
  - 0: precision=0.86, recall=0.82, f1=0.84 (support=130)
  - 1: precision=0.69, recall=0.76, f1=0.72 (support=70)
- **Confusion Matrix**: [[106, 24], [17, 53]]

### Comparison: Traditional ML vs Deep Learning (Complication)
| Metric | Gradient Boosting (Traditional) | Shallow Net (128-64) (DL) |
|--------|--------------------------------|---------------------------|
| Accuracy | 0.8350 | 0.7950 |
| Precision (macro) | 0.8219 | 0.7751 |
| Recall (macro) | 0.8104 | 0.7863 |
| **F1 (macro)** | **0.8155** | **0.7795** |

**Conclusion**: Traditional ML (Gradient Boosting) outperforms DL on complication task as well.

---

## Artifacts Created (Deep Learning)
- diabetes_dl_progression_wide_net_(1024-512).pkl
- evaluation_plots_dl_progression_wide_net_(1024-512).png
- training_curves_dl_progression_wide_net_(1024-512).png
- diabetes_dl_complication_shallow_net_(128-64).pkl
- evaluation_plots_dl_complication_shallow_net_(128-64).png
- training_curves_dl_complication_shallow_net_(128-64).png

---

## Issues Noted
1. **Class Imbalance**: Severe for progression (worsened only 6.9%)
2. **AUC Bug**: Traditional ML evaluation returned 0.0000 for AUC due to multiclass handling
3. **DL Underperformance**: Both targets show traditional ML outperforming DL
4. **Interactive Scripts**: Unicode encoding errors on Windows