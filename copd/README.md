# COPD Prediction

Deep Learning focus: MLP, TabNet, FT-Transformer with PyTorch Lightning.

## Structure
```
copd/
├── configs/          # YAML configuration files
├── data/             # Raw and processed data
├── models/           # Trained models and preprocessors
├── notebooks/        # Jupyter notebooks for exploration
├── scripts/          # Training/evaluation scripts
├── src/              # Source code package
│   ├── data_loader.py
│   ├── models.py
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
- **Deep Learning models**: MLP, TabNet, FT-Transformer
- PyTorch Lightning for training
- Mixed precision training (16-bit)
- Early stopping & learning rate scheduling
- Categorical embeddings + numerical features
- Captum for interpretability
- Preprocessor serialization