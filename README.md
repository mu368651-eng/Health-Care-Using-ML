# Health Care Using ML

An end-to-end clinical disease prediction suite combining traditional machine learning, explainable ML, ensemble models, and PyTorch deep learning behind a single web dashboard.

> Educational and screening software only. It is not a medical diagnosis tool and must not replace advice from qualified healthcare professionals.

## Interface

The local FastAPI dashboard provides a single-patient form, preset profiles, risk scoring, clinical indicators, recommendations, and batch CSV support across seven disease areas.

### Latest dashboard views

![Latest MedPredict AI dashboard](docs/interface-dashboard-latest.png)

![Diabetes trajectory clinical form](docs/interface-diabetes-latest.png)

![Batch CSV upload page](docs/interface-batch-latest.png)

The original interface capture is also preserved at [docs/interface-screenshot.png](docs/interface-screenshot.png).

## Models

| Clinical area | Main approach | Dashboard status |
|---|---|---|
| Heart disease | Random Forest and deep-learning experiments | Online |
| Kidney disease / CKD | Logistic regression and deep-learning experiments | Online |
| Diabetes trajectory and complications | Gradient Boosting plus progression/complication models | Online |
| Liver disease | LightGBM / ensemble pipeline | Online |
| Stroke prediction | XGBoost with SMOTE | Online |
| Hypertension risk | Explainable Boosting Machine and interpretable models | Online |
| COPD spirometry | PyTorch deep MLP | Online |

## Repository structure

```text
.
├── copd/                 # Config-driven PyTorch COPD project
├── diabetes progression/ # Diabetes progression and complication models
├── heart desease/        # Heart disease models and experiments
├── hypertension/         # Interpretable hypertension project
├── kidney disease/       # CKD prediction project
├── liver_disease/        # Liver disease ensemble project
├── stroke_prediction/    # Stroke classification project
├── web_app/              # FastAPI backend and frontend dashboard
├── run_web_app.py        # Dashboard launcher
└── logs/                 # Training summaries
```

## Run the dashboard

Requirements are maintained in the individual project folders. A Python 3.14 environment was used for the current workspace.

```powershell
python -m pip install -r "diabetes progression/requirements.txt"
python -m pip install fastapi uvicorn pandas numpy joblib torch scikit-learn
python run_web_app.py
```

Then open:

```text
http://127.0.0.1:8000
```

The launcher is [run_web_app.py](run_web_app.py). It loads all seven model families through [web_app/backend/model_service.py](web_app/backend/model_service.py).

## Evaluation plots and confusion matrices

The following evaluation images include confusion matrices alongside ROC curves, prediction-confidence distributions, and other model diagnostics.

### Diabetes

![Diabetes progression evaluation](diabetes%20progression/evaluation_plots_progression.png)

![Diabetes complication evaluation](diabetes%20progression/evaluation_plots_complication.png)

![Diabetes progression deep-learning evaluation](diabetes%20progression/evaluation_plots_dl_progression_wide_net_%281024-512%29.png)

![Diabetes complication deep-learning evaluation](diabetes%20progression/evaluation_plots_dl_complication_shallow_net_%28128-64%29.png)

### Heart disease

![Heart disease deep-learning evaluation](heart%20desease/evaluation_plots_dl_deep_net_%28256-128-64%29.png)

### Kidney disease

![Kidney disease evaluation](kidney%20disease/evaluation_plots.png)

![Kidney disease deep-learning evaluation](kidney%20disease/evaluation_plots_dl_deep_net_%28128-64-32%29.png)

Training-curve images for the experiments are stored beside these evaluation plots in the relevant disease folders.

## Diabetes example

The diabetes project uses a synthetic dataset with 1,000 patient records and predicts:

- HbA1c trajectory: improved, stable, or worsened
- Binary complication risk: low or high

The saved models include their preprocessing pipelines, feature definitions, and target encoders. See [diabetes progression/README.md](diabetes%20progression/README.md) for command-line training and batch-prediction instructions.

## API and frontend

- Backend: FastAPI in [web_app/backend/app.py](web_app/backend/app.py)
- Model loading and inference: [web_app/backend/model_service.py](web_app/backend/model_service.py)
- Preset patient profiles: [web_app/backend/sample_presets.py](web_app/backend/sample_presets.py)
- Frontend: [web_app/frontend/index.html](web_app/frontend/index.html), CSS, and JavaScript assets

## Notes

- Several datasets are synthetic or benchmark datasets and are intended for demonstration.
- Model probabilities should be treated as estimates, not clinical certainty.
- For production use, add authentication, input auditing, model monitoring, clinical validation, and protection for patient data.
