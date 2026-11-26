# Kidney Disease Prediction - Training Log

## Project Overview
- **Dataset**: kidney_disease.csv (400 samples, 25 features)
- **Target**: Binary classification (CKD vs No CKD)
- **Class Distribution**: notckd: 215, ckd: 185

---

## Traditional ML Training (kidney_disease_prediction.py)
**Date**: 2026-11-05  
**Script**: kidney_disease_prediction.py  
**Status**: ✅ Completed

### Pipeline Steps
1. **Data Loading**: Loaded CSV, checked class distribution
2. **Preprocessing**: 
   - Label encoding for target (ckd=0, notckd=1)
   - Label encoding for 5 categorical features: rbc, pc, pcc, ba, htn, dm, cad, appet, pe, ane
   - Train/test split (80/20, stratified)
3. **Models Trained** (with GridSearchCV, 5-fold CV, F1 scoring):
   - Random Forest
   - Gradient Boosting
   - Logistic Regression (with StandardScaler pipeline)
   - SVM (with StandardScaler pipeline)

### Hyperparameter Grids
- **Random Forest**: n_estimators=[100,200], max_depth=[10,20,None], min_samples_split=[2,5]
- **Gradient Boosting**: n_estimators=[100,200], learning_rate=[0.05,0.1], max_depth=[3,5]
- **Logistic Regression**: C=[0.1,1,10], solver=[lbfgs,liblinear]
- **SVM**: C=[0.1,1,10], kernel=[rbf,linear]

### Results
| Model | Best Params | CV F1 | Test Acc | Test Prec | Test Rec | Test F1 | Test AUC |
|-------|-------------|-------|----------|-----------|----------|---------|----------|
| Random Forest | max_depth=10, min_samples_split=5, n_estimators=200 | 0.8079 | 0.7875 | 0.7955 | 0.8140 | 0.8046 | 0.8655 |
| Gradient Boosting | learning_rate=0.05, max_depth=3, n_estimators=200 | 0.7754 | 0.7500 | 0.7170 | 0.8837 | 0.7917 | 0.8378 |
| **Logistic Regression** ⭐ | **C=0.1, solver=lbfgs** | **0.8247** | **0.8250** | **0.8085** | **0.8837** | **0.8444** | **0.8573** |
| SVM | C=10, kernel=rbf | 0.8144 | 0.7500 | 0.7674 | 0.7674 | 0.7674 | 0.8272 |

### Best Model: Logistic Regression (F1 = 0.8444)
- **Classification Report**:
  - ckd: precision=0.85, recall=0.76, f1=0.80 (support=37)
  - notckd: precision=0.81, recall=0.88, f1=0.84 (support=43)
- **Confusion Matrix**: [[28, 9], [5, 38]]

### Artifacts Created
- kidney_disease_model.pkl (model + preprocessors)
- evaluation_plots.png (ROC, feature importance, confusion matrix, prediction distribution)
- predictions.csv (sample predictions)

---

## Deep Learning Training (kidney_disease_deep_learning.py)
**Date**: 2026-11-05  
**Script**: kidney_disease_deep_learning.py  
**Status**: ✅ Completed  
**Framework**: PyTorch 2.14.0 (CPU)

### Pipeline Steps
1. **Data Loading & Preprocessing**: Same as traditional ML
2. **Train/Val/Test Split**: 64%/16%/20% (stratified)
3. **StandardScaler** applied to all features
4. **Architectures Tested**:
   - Deep Net (128-64-32)
   - Deep Net (256-128-64)
   - Wide Net (512-256)
   - Shallow Net (64-32)
5. **Training Config**:
   - Optimizer: Adam (lr=0.001, weight_decay=1e-4)
   - Loss: BCELoss
   - Scheduler: ReduceLROnPlateau (patience=10, factor=0.5)
   - Early Stopping: patience=20
   - Max Epochs: 150
   - Batch Size: 64

### Results
| Architecture | Test Acc | Test Prec | Test Rec | Test F1 | Test AUC | Epochs |
|--------------|----------|-----------|----------|---------|----------|--------|
| **Deep Net (128-64-32)** ⭐ | **0.8125** | **0.7800** | **0.9070** | **0.8387** | **0.8554** | 41 |
| Deep Net (256-128-64) | 0.7750 | 0.7907 | 0.7907 | 0.7907 | 0.8316 | 59 |
| Wide Net (512-256) | 0.7875 | 0.8095 | 0.7907 | 0.8000 | 0.8448 | 48 |
| Shallow Net (64-32) | 0.7875 | 0.7600 | 0.8837 | 0.8172 | 0.8309 | 95 |

### Best Model: Deep Net (128-64-32) (F1 = 0.8387)
- **Classification Report**:
  - ckd: precision=0.87, recall=0.70, f1=0.78 (support=37)
  - notckd: precision=0.78, recall=0.91, f1=0.84 (support=43)
- **Confusion Matrix**: [[26, 11], [4, 39]]

### Comparison: Traditional ML vs Deep Learning
| Metric | Logistic Regression (Traditional) | Deep Net (128-64-32) (DL) |
|--------|----------------------------------|---------------------------|
| Accuracy | 0.8250 | 0.8125 |
| Precision | 0.8085 | 0.7800 |
| Recall | 0.8837 | 0.9070 |
| **F1** | **0.8444** | **0.8387** |
| AUC | 0.8573 | 0.8554 |

**Conclusion**: Traditional ML (Logistic Regression) slightly outperforms DL on this small dataset (400 samples). DL achieves comparable results.

### Artifacts Created
- kidney_disease_dl_deep_net_(128-64-32).pkl (model state + preprocessors)
- evaluation_plots_dl_deep_net_(128-64-32).png
- training_curves_deep_net_(128-64-32).png

---

## Batch Prediction Test (predict.py)
**Date**: 2026-11-05  
**Test File**: test_patients.csv (4 samples)  
**Results**: 2 CKD, 2 No CKD predictions with high confidence (>0.97)

---

## Issues Noted
1. **Interactive Prediction Scripts**: Unicode encoding errors on Windows (emoji characters in print statements)
2. **Small Dataset**: 400 samples limits deep learning potential
3. **Class Imbalance**: Slight (215 vs 185), handled by stratified splitting