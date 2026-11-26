# Stroke Prediction

Survival analysis + classification with imbalanced data handling.

## Structure
```
stroke_prediction/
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
```

## Features
- Config-driven (YAML)
- MLflow experiment tracking
- Optuna hyperparameter optimization
- **Dual approach**: Classification + Survival Analysis
- Models: XGBoost, LightGBM, Cox PH, Random Survival Forest
- SMOTE for imbalanced data
- Concordance index evaluation