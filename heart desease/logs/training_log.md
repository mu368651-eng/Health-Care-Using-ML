# Heart Disease Prediction - Training Log

## Project Overview
- **Dataset**: heart_disease.csv (303 samples, 13 features + target)
- **Source**: UCI Cleveland Heart Disease Dataset
- **Target**: Binary classification (0=No Disease, 1=Disease) - converted from multi-class (0-4)
- **Class Distribution (Original)**: 0: 164, 1: 55, 2: 36, 3: 35, 4: 13
- **Class Distribution (Binary)**: 0: 164, 1: 139 (combined 1,2,3,4)

---

## Traditional ML Training (heart_disease_prediction.py)
**Date**: 2026-11-05  
**Script**: heart_disease_prediction.py  
**Status**: ✅ Completed

### Pipeline Steps
1. **Data Loading**: Loaded local CSV (fallback to UCI URL)
2. **Preprocessing**:
   - Target binarization: target > 0 → 1 (disease), else 0
   - Categorical features (4): cp, restecg, slope, thal
   - Numerical features (9): age, trestbps, chol, fbs, thalach, exang, oldpeak, ca, sex
   - ColumnTransformer: SimpleImputer + StandardScaler (numeric), SimpleImputer + OrdinalEncoder (categorical)
   - Train/test split (80/20, stratified)
3. **Baseline Models** (3-fold CV, ROC-AUC scoring):
   - Logistic Regression
   - Random Forest
   - XGBoost
   - LightGBM
4. **Hyperparameter Tuning** (GridSearchCV, 3-fold CV, ROC-AUC):
   - Each model with specific param grids
5. **Final Evaluation** on held-out test set

### Baseline Results (CV AUC)
| Model | CV AUC (mean ± std) | Test AUC | Test Acc |
|-------|---------------------|----------|----------|
| Logistic Regression | 0.8974 ± 0.0172 | 0.9535 | 0.8689 |
| Random Forest | 0.8909 ± 0.0139 | 0.9508 | 0.9180 |
| XGBoost | 0.8548 ± 0.0190 | 0.9297 | 0.8525 |
| LightGBM | 0.8706 ± 0.0297 | 0.9578 | 0.8852 |

### Hyperparameter Grids
- **Logistic Regression**: C=[0.1,1,10], solver=[lbfgs]
- **Random Forest**: n_estimators=[100,200], max_depth=[None,10,20], min_samples_split=[2,5]
- **XGBoost**: n_estimators=[100,200], learning_rate=[0.1,0.2], max_depth=[3,5]
- **LightGBM**: n_estimators=[100,200], learning_rate=[0.1,0.2], max_depth=[3,5,-1], num_leaves=[31,63]

### Tuned Results (CV AUC)
| Model | Best CV AUC | Best Params |
|-------|-------------|-------------|
| Logistic Regression | 0.9027 | C=0.1, solver=lbfgs |
| Random Forest | 0.8922 | n_estimators=100, max_depth=10, min_samples_split=2 |
| XGBoost | 0.8606 | n_estimators=100, learning_rate=0.1, max_depth=5 |
| LightGBM | 0.8749 | n_estimators=100, learning_rate=0.1, max_depth=3, num_leaves=31 |

### Final Test Evaluation (Best Models)
| Model | Test AUC | Test Acc | Confusion Matrix | Precision | Recall | F1 |
|-------|----------|----------|------------------|-----------|--------|-----|
| **Logistic Regression** ⭐ (by CV) | 0.9589 | 0.8525 | [[27,6],[3,25]] | 0.85/0.81 | 0.82/0.89 | 0.86/0.85 |
| **Random Forest** (best Test Acc) | 0.9540 | **0.9180** | [[29,4],[1,27]] | 0.97/0.87 | 0.88/0.96 | 0.92/0.92 |
| XGBoost | 0.9275 | 0.8689 | [[27,6],[2,26]] | 0.93/0.81 | 0.82/0.93 | 0.87/0.87 |
| LightGBM | 0.9589 | 0.8689 | [[27,6],[2,26]] | 0.93/0.81 | 0.82/0.93 | 0.87/0.87 |

### Model Selection Note
- **Selected by CV AUC**: Logistic Regression (0.9027)
- **Best Test Performance**: Random Forest (Acc=0.9180, F1=0.92)
- The script selects based on CV AUC, but Random Forest performs better on test set

### Artifacts Created
- heart_disease_model.pkl (Logistic Regression pipeline - selected by CV)

---

## Deep Learning Training (heart_disease_deep_learning.py)
**Date**: 2026-11-05  
**Script**: heart_disease_deep_learning.py  
**Status**: ✅ Completed  
**Framework**: PyTorch 2.14.0 (CPU)

### Pipeline Steps
1. **Data Loading & Preprocessing**: Same as traditional ML
2. **Train/Val/Test Split**: 64%/16%/20% (stratified) → Train: 193, Val: 49, Test: 61
3. **Input Dimension**: 13 features (after preprocessing)
4. **Architectures Tested**:
   - Deep Net (128-64-32)
   - Deep Net (256-128-64)
   - Wide Net (512-256)
   - Shallow Net (64-32)
5. **Training Config**:
   - Optimizer: Adam (lr=0.001, weight_decay=1e-4)
   - Loss: BCELoss
   - Scheduler: ReduceLROnPlateau (patience=15, factor=0.5)
   - Early Stopping: patience=25
   - Max Epochs: 150
   - Batch Size: 32 (with drop_last=True to avoid BatchNorm error)

### Results
| Architecture | Test Acc | Test Prec | Test Rec | Test F1 | Test AUC | Epochs |
|--------------|----------|-----------|----------|---------|----------|--------|
| Deep Net (128-64-32) | 0.8361 | 0.7500 | 0.9643 | 0.8438 | 0.9524 | 48 |
| **Deep Net (256-128-64)** ⭐ | **0.9016** | **0.8438** | **0.9643** | **0.9000** | **0.9448** | 30 |
| Wide Net (512-256) | 0.8689 | 0.8125 | 0.9286 | 0.8667 | 0.9426 | 34 |
| Shallow Net (64-32) | 0.8689 | 0.7941 | 0.9643 | 0.8710 | 0.9437 | 37 |

### Best Model: Deep Net (256-128-64) (F1 = 0.9000)
- **Classification Report**:
  - 0 (No Disease): precision=0.97, recall=0.85, f1=0.90 (support=33)
  - 1 (Disease): precision=0.84, recall=0.96, f1=0.90 (support=28)
- **Confusion Matrix**: [[28, 5], [1, 27]]
- **Example Prediction**: 55yo male, cp=2, trestbps=130, chol=250 → Prob=0.3089, Risk=Medium

### Comparison: Traditional ML vs Deep Learning
| Metric | Random Forest (Traditional - Best Test) | Logistic Regression (Traditional - CV Best) | Deep Net (256-128-64) (DL) |
|--------|----------------------------------------|--------------------------------------------|---------------------------|
| Accuracy | **0.9180** | 0.8525 | 0.9016 |
| Precision (Disease) | 0.87 | 0.81 | 0.84 |
| Recall (Disease) | **0.96** | 0.89 | **0.96** |
| **F1 (Disease)** | **0.92** | 0.85 | 0.90 |
| **F1 (macro)** | **0.92** | 0.85 | 0.90 |
| AUC | 0.9540 | 0.9589 | 0.9448 |

**Conclusion**: 
- Random Forest (traditional) achieves best overall performance
- Deep Learning is competitive, matching Random Forest on recall but slightly lower on precision/F1
- Logistic Regression (selected by CV) underperforms on test set compared to RF and DL

### Artifacts Created
- heart_disease_dl_deep_net_(256-128-64).pkl
- evaluation_plots_dl_deep_net_(256-128-64).png
- training_curves_dl_deep_net_(256-128-64).png

---

## CLI Prediction Test (predict.py)
**Date**: 2026-11-05  
**Command**: `python predict.py --age 55 --sex 1 --cp 2 --trestbps 130 --chol 250 --fbs 0 --restecg 1 --thalach 150 --exang 0 --oldpeak 1.5 --slope 2 --ca 0 --thal 3`

### Result
- **Probability**: 21.58%
- **Prediction**: NO HEART DISEASE
- **Risk Level**: Low
- **Note**: Script crashed after output due to Unicode emoji encoding error (✅ character)

---

## Issues Noted
1. **Model Selection Discrepancy**: CV-selected model (Logistic Regression) ≠ Best test model (Random Forest)
2. **Unicode Encoding Errors**: Emoji characters (✅, ⚠️, ❌) cause crashes on Windows CP1252 encoding
3. **Small Dataset**: 303 samples limits statistical significance
4. **BatchNorm Error**: Fixed by adding `drop_last=True` to DataLoader (batch size 32 with 193 train samples → last batch size 1)
5. **Target Binarization**: Original 5-class target converted to binary, losing granularity
6. **Feature Engineering**: No feature engineering beyond preprocessing (could add interactions, polynomial features)