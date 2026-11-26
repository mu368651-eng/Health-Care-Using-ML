import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split, cross_val_score, GridSearchCV, StratifiedKFold
from sklearn.preprocessing import StandardScaler, OrdinalEncoder
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.metrics import (
    classification_report, confusion_matrix, roc_auc_score,
    roc_curve, precision_recall_curve, accuracy_score
)
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
import xgboost as xgb
import lightgbm as lgb
import joblib
import warnings
warnings.filterwarnings('ignore')

RANDOM_STATE = 42
TEST_SIZE = 0.2
CV_FOLDS = 3


def load_data(filepath=None):
    if filepath:
        df = pd.read_csv(filepath)
    else:
        url = "https://archive.ics.uci.edu/ml/machine-learning-databases/heart-disease/processed.cleveland.data"
        columns = [
            'age', 'sex', 'cp', 'trestbps', 'chol', 'fbs', 'restecg',
            'thalach', 'exang', 'oldpeak', 'slope', 'ca', 'thal', 'target'
        ]
        df = pd.read_csv(url, names=columns, na_values='?')
    return df


def preprocess_data(df):
    df = df.copy()
    df['target'] = (df['target'] > 0).astype(int)
    
    categorical_cols = ['cp', 'restecg', 'slope', 'thal']
    numerical_cols = ['age', 'trestbps', 'chol', 'fbs', 'thalach', 'exang', 'oldpeak', 'ca', 'sex']
    
    for col in categorical_cols:
        if col in df.columns:
            df[col] = pd.Categorical(df[col])
    
    return df, numerical_cols, categorical_cols


def create_preprocessor(numerical_cols, categorical_cols):
    numeric_transformer = Pipeline(steps=[
        ('imputer', SimpleImputer(strategy='median')),
        ('scaler', StandardScaler())
    ])
    
    categorical_transformer = Pipeline(steps=[
        ('imputer', SimpleImputer(strategy='most_frequent')),
        ('encoder', OrdinalEncoder(handle_unknown='use_encoded_value', unknown_value=-1))
    ])
    
    preprocessor = ColumnTransformer(
        transformers=[
            ('num', numeric_transformer, numerical_cols),
            ('cat', categorical_transformer, categorical_cols)
        ])
    
    return preprocessor


def get_models():
    return {
        'Logistic Regression': LogisticRegression(max_iter=1000, random_state=RANDOM_STATE),
        'Random Forest': RandomForestClassifier(random_state=RANDOM_STATE, n_jobs=-1),
        'XGBoost': xgb.XGBClassifier(random_state=RANDOM_STATE, n_jobs=-1, eval_metric='logloss'),
        'LightGBM': lgb.LGBMClassifier(random_state=RANDOM_STATE, n_jobs=-1, verbose=-1)
    }


def get_param_grids():
    return {
        'Logistic Regression': {
            'classifier__C': [0.1, 1, 10],
            'classifier__solver': ['lbfgs']
        },
        'Random Forest': {
            'classifier__n_estimators': [100, 200],
            'classifier__max_depth': [None, 10, 20],
            'classifier__min_samples_split': [2, 5]
        },
        'XGBoost': {
            'classifier__n_estimators': [100, 200],
            'classifier__learning_rate': [0.1, 0.2],
            'classifier__max_depth': [3, 5]
        },
        'LightGBM': {
            'classifier__n_estimators': [100, 200],
            'classifier__learning_rate': [0.1, 0.2],
            'classifier__max_depth': [3, 5, -1],
            'classifier__num_leaves': [31, 63]
        }
    }


def train_and_evaluate(models, X_train, y_train, X_test, y_test, preprocessor):
    results = {}
    
    for name, model in models.items():
        print(f"\nTraining {name}...")
        
        pipeline = Pipeline([
            ('preprocessor', preprocessor),
            ('classifier', model)
        ])
        
        cv = StratifiedKFold(n_splits=CV_FOLDS, shuffle=True, random_state=RANDOM_STATE)
        cv_scores = cross_val_score(pipeline, X_train, y_train, cv=cv, scoring='roc_auc', n_jobs=-1)
        
        pipeline.fit(X_train, y_train)
        
        y_pred = pipeline.predict(X_test)
        y_prob = pipeline.predict_proba(X_test)[:, 1]
        
        test_auc = roc_auc_score(y_test, y_prob)
        test_acc = accuracy_score(y_test, y_pred)
        
        results[name] = {
            'pipeline': pipeline,
            'cv_auc_mean': cv_scores.mean(),
            'cv_auc_std': cv_scores.std(),
            'test_auc': test_auc,
            'test_acc': test_acc,
            'y_pred': y_pred,
            'y_prob': y_prob
        }
        
        print(f"  CV AUC: {cv_scores.mean():.4f} (+/- {cv_scores.std():.4f})")
        print(f"  Test AUC: {test_auc:.4f}")
        print(f"  Test Acc: {test_acc:.4f}")
    
    return results


def hyperparameter_tuning(models, param_grids, X_train, y_train, preprocessor):
    best_models = {}
    
    for name, model in models.items():
        if name not in param_grids:
            continue
            
        print(f"\nTuning {name}...")
        
        pipeline = Pipeline([
            ('preprocessor', preprocessor),
            ('classifier', model)
        ])
        
        grid_search = GridSearchCV(
            pipeline,
            param_grids[name],
            cv=StratifiedKFold(n_splits=CV_FOLDS, shuffle=True, random_state=RANDOM_STATE),
            scoring='roc_auc',
            n_jobs=-1,
            verbose=0
        )
        
        grid_search.fit(X_train, y_train)
        
        best_models[name] = {
            'pipeline': grid_search.best_estimator_,
            'best_params': grid_search.best_params_,
            'best_score': grid_search.best_score_
        }
        
        print(f"  Best CV AUC: {grid_search.best_score_:.4f}")
        print(f"  Best Params: {grid_search.best_params_}")
    
    return best_models


def evaluate_best_model(best_models, X_test, y_test):
    print("\n" + "="*60)
    print("FINAL MODEL EVALUATION")
    print("="*60)
    
    for name, result in best_models.items():
        pipeline = result['pipeline']
        y_pred = pipeline.predict(X_test)
        y_prob = pipeline.predict_proba(X_test)[:, 1]
        
        test_auc = roc_auc_score(y_test, y_prob)
        test_acc = accuracy_score(y_test, y_pred)
        
        print(f"\n{name}:")
        print(f"  Test AUC: {test_auc:.4f}")
        print(f"  Test Acc: {test_acc:.4f}")
        print(f"  Confusion Matrix:\n{confusion_matrix(y_test, y_pred)}")
        print(f"  Classification Report:\n{classification_report(y_test, y_pred)}")
    
    # Selected on cross-validated training AUC; the test metrics printed above are held-out only.
    best_name = max(best_models.keys(), key=lambda k: best_models[k]['best_score'])
    print(f"\nBest Model (by CV AUC): {best_name}")
    
    return best_models[best_name]['pipeline']


def save_model(pipeline, filepath='heart_disease_model.pkl'):
    joblib.dump(pipeline, filepath)
    print(f"\nModel saved to {filepath}")


def load_model(filepath='heart_disease_model.pkl'):
    return joblib.load(filepath)


def predict_risk(pipeline, patient_data):
    """
    Predict heart disease risk for a single patient.
    
    patient_data: dict with keys matching feature columns
    Returns: probability of heart disease (0-1)
    """
    df = pd.DataFrame([patient_data])
    prob = pipeline.predict_proba(df)[0, 1]
    prediction = pipeline.predict(df)[0]
    return {
        'probability': prob,
        'prediction': int(prediction),
        'risk_level': 'High' if prob > 0.7 else 'Medium' if prob > 0.3 else 'Low'
    }


def main():
    print("Loading data...")
    df = load_data()
    print(f"Dataset shape: {df.shape}")
    print(f"Target distribution:\n{df['target'].value_counts()}")
    
    df, numerical_cols, categorical_cols = preprocess_data(df)
    
    X = df.drop('target', axis=1)
    y = df['target']
    
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=TEST_SIZE, random_state=RANDOM_STATE, stratify=y
    )
    
    preprocessor = create_preprocessor(numerical_cols, categorical_cols)
    
    models = get_models()
    param_grids = get_param_grids()
    
    print("\n" + "="*60)
    print("BASELINE MODEL COMPARISON")
    print("="*60)
    results = train_and_evaluate(models, X_train, y_train, X_test, y_test, preprocessor)
    
    print("\n" + "="*60)
    print("HYPERPARAMETER TUNING")
    print("="*60)
    best_models = hyperparameter_tuning(models, param_grids, X_train, y_train, preprocessor)
    
    best_pipeline = evaluate_best_model(best_models, X_test, y_test)
    
    save_model(best_pipeline)
    
    print("\n" + "="*60)
    print("EXAMPLE PREDICTION")
    print("="*60)
    
    sample_patient = {
        'age': 55,
        'sex': 1,
        'cp': 2,
        'trestbps': 130,
        'chol': 250,
        'fbs': 0,
        'restecg': 1,
        'thalach': 150,
        'exang': 0,
        'oldpeak': 1.5,
        'slope': 2,
        'ca': 0,
        'thal': 3
    }
    
    result = predict_risk(best_pipeline, sample_patient)
    print(f"Patient: {sample_patient}")
    print(f"Prediction: {result['prediction']} (1=Heart Disease, 0=No Disease)")
    print(f"Probability: {result['probability']:.4f}")
    print(f"Risk Level: {result['risk_level']}")


if __name__ == '__main__':
    main()