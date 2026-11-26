# Heart Disease Prediction

A machine-learning project that predicts the probability of heart disease from
classic clinical measurements (age, blood pressure, cholesterol, ECG results,
exercise stress-test data, etc.).

## Disclaimer

**Educational project only.** The model is trained on ~300 historical records
from the UCI Cleveland heart-disease dataset and is **not a medical device**.
Its output must never be used for real diagnosis or treatment decisions.

## Dataset

[UCI Cleveland Heart Disease dataset](https://archive.ics.uci.edu/ml/machine-learning-databases/heart-disease/processed.cleveland.data)
(303 records, 13 features). Downloaded automatically at training time; you can
also pass a local CSV path to `load_data()`.

## How it works

1. **Preprocessing** - median imputation + scaling for numeric columns,
   most-frequent imputation + ordinal encoding for categorical columns, wrapped
   in a `ColumnTransformer` so it is applied consistently inside the pipeline.
2. **Model comparison** - Logistic Regression, Random Forest, XGBoost and
   LightGBM are scored with stratified 3-fold cross-validation (ROC-AUC).
3. **Tuning** - each model is tuned with `GridSearchCV` on the same CV split.
4. **Selection** - the best model is chosen by cross-validated AUC on the
   training folds; test-set metrics are reported as held-out results only.
5. The winning pipeline is serialized to `heart_disease_model.pkl`.

## Requirements

Python 3.9+ and the packages in `requirements.txt`:

```bash
pip install -r requirements.txt
```

## Usage

**Train and evaluate** (downloads the dataset, prints CV/test metrics, saves
the model):

```bash
python -m heart_disease_prediction
```

**Predict from the command line:**

```bash
python predict.py --age 60 --sex 1 --cp 3 --trestbps 140 --chol 250 \
    --fbs 0 --restecg 1 --thalach 120 --exang 1 --oldpeak 2.0 \
    --slope 2 --ca 1 --thal 3
```

Each flag maps to one clinical feature; run `python predict.py --help` for the
full list with descriptions and valid ranges.

**Predict interactively** (prompts for each value with sensible defaults):

```bash
python predict_interactive.py
```

Output is a probability, a binary prediction, and a risk level:

| Probability | Risk level |
|-------------|------------|
| > 0.70      | High       |
| 0.30 - 0.70 | Medium     |
| <= 0.30     | Low        |

Thresholds are defined in `predict_risk()` in `heart_disease_prediction.py`.

## Project layout

```
heart_disease_prediction.py   training, evaluation, tuning, save/load
predict.py                    command-line inference
predict_interactive.py        interactive inference
heart_disease_model.pkl       trained model (generated, not committed)
requirements.txt              dependencies
```

## License

MIT - see [LICENSE](LICENSE).
