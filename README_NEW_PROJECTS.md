# Disease Prediction Suite - Modern ML Projects

Four disease prediction projects, each showcasing a different ML approach:

## Projects

| Disease | Approach | Key Technologies |
|---------|----------|------------------|
| **Liver Disease** | Gradient Boosting Ensemble | XGBoost, LightGBM, CatBoost + Optuna + MLflow + SHAP |
| **Stroke Prediction** | Survival Analysis + Classification | Cox PH, Random Survival Forest + SMOTE + Concordance Index |
| **Hypertension** | Interpretable ML | Explainable Boosting Machine (EBM), Logistic Regression, Decision Trees + InterpretML |
| **COPD** | Deep Learning | MLP, TabNet, FT-Transformer + PyTorch Lightning + Captum |

## Common Stack
- **Config-driven**: YAML configuration for all hyperparameters
- **Experiment tracking**: MLflow
- **Hyperparameter optimization**: Optuna
- **Modern structure**: `src/`, `configs/`, `scripts/`, `tests/`, `models/`, `data/`, `notebooks/`
- **Reproducibility**: Preprocessor serialization, random seeds

## Quick Start (Any Project)

```bash
cd liver_disease          # or stroke_prediction, hypertension, copd
pip install -r requirements.txt
python scripts/train.py
```

## Directory Structure (Each Project)
```
project_name/
├── configs/config.yaml       # All hyperparameters & settings
├── data/                     # Raw & processed data (gitignored)
├── models/                   # Trained models & preprocessors (gitignored)
├── notebooks/                # Jupyter exploration notebooks
├── scripts/
│   └── train.py              # Main training entry point
├── src/
│   ├── __init__.py
│   ├── data_loader.py        # Data loading & preprocessing
│   └── trainer.py            # Model training & optimization
├── tests/                    # Unit tests
├── requirements.txt
├── README.md
└── .gitignore
```

## Adding Data
Place your CSV file at `data/raw/<disease>.csv` with the target column matching the config.

## MLflow UI
```bash
mlflow ui --backend-store-uri file:./mlruns
```