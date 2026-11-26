# Hypertension Prediction

Interpretable ML focus: EBM, Logistic Regression, Decision Trees with global/local explanations.

## Structure
```
hypertension/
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
- **Interpretable models**: Explainable Boosting Machine (EBM), Logistic Regression, Decision Trees
- Also includes: Random Forest, XGBoost for comparison
- Global & local explanations via InterpretML
- SHAP support
- Preprocessor serialization