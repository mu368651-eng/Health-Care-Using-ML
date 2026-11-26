# Liver Disease Prediction

Modern ML pipeline with config-driven training, MLflow tracking, Optuna optimization.

## Structure
```
liver_disease/
├── configs/          # YAML configuration files
├── data/             # Raw and processed data
├── models/           # Trained models and preprocessors
├── notebooks/        # Jupyter notebooks for exploration
├── scripts/          # Training/evaluation scripts
├── src/              # Source code package
│   ├── data_loader.py
│   └── trainer.py
├── tests/            # Unit tests
├── requirements.txt
└── README.md
```

## Quick Start
```bash
pip install -r requirements.txt
python scripts/train.py
python scripts/evaluate.py
```

## Features
- Config-driven (YAML)
- MLflow experiment tracking
- Optuna hyperparameter optimization
- Multiple models: XGBoost, LightGBM, CatBoost
- SHAP explanations
- Preprocessor serialization