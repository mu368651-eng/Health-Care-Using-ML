import mlflow
import mlflow.sklearn
import optuna
import yaml
import numpy as np
import pandas as pd
from pathlib import Path
from typing import Dict, Any, Tuple
from sklearn.metrics import roc_auc_score, accuracy_score, f1_score, precision_score, recall_score
from sklearn.model_selection import cross_val_score, StratifiedKFold
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
import xgboost as xgb
from interpret.glassbox import ExplainableBoostingClassifier
import joblib
import json
import matplotlib.pyplot as plt

class HypertensionTrainer:
    def __init__(self, config_path: str = "configs/config.yaml"):
        with open(config_path) as f:
            self.config = yaml.safe_load(f)
        self.models_cfg = self.config["models"]
        self.train_cfg = self.config["training"]
        self.explain_cfg = self.config.get("explainability", {})
        self.mlflow_cfg = self.config["mlflow"]
        self.optuna_cfg = self.config.get("optuna", {})
        self.best_model = None
        self.best_params = None
        self.best_score = 0
        self.best_model_name = None
        self.feature_names = None

    def get_model(self, name: str, params: Dict = None):
        if name == "logistic_regression":
            return LogisticRegression(**(params or {}))
        elif name == "decision_tree":
            return DecisionTreeClassifier(**(params or {}))
        elif name == "explainable_boosting":
            return ExplainableBoostingClassifier(**(params or {}))
        elif name == "random_forest":
            return RandomForestClassifier(**(params or {}))
        elif name == "xgboost":
            return xgb.XGBClassifier(**(params or {}), eval_metric="logloss", use_label_encoder=False)
        raise ValueError(f"Unknown model: {name}")

    def objective(self, trial: optuna.Trial, X_train, y_train, X_val, y_val, model_name: str) -> float:
        if model_name == "logistic_regression":
            params = {
                "C": trial.suggest_float("C", 0.01, 10, log=True),
                "penalty": trial.suggest_categorical("penalty", ["l1", "l2"]),
                "solver": "liblinear",
                "max_iter": 1000,
                "random_state": 42,
            }
        elif model_name == "decision_tree":
            params = {
                "max_depth": trial.suggest_int("max_depth", 3, 10),
                "min_samples_split": trial.suggest_int("min_samples_split", 5, 50),
                "min_samples_leaf": trial.suggest_int("min_samples_leaf", 2, 20),
                "random_state": 42,
            }
        elif model_name == "explainable_boosting":
            params = {
                "max_bins": trial.suggest_int("max_bins", 64, 512),
                "max_interaction_bins": trial.suggest_int("max_interaction_bins", 8, 64),
                "interactions": trial.suggest_int("interactions", 0, 20),
                "outer_bags": trial.suggest_int("outer_bags", 4, 16),
                "learning_rate": trial.suggest_float("learning_rate", 0.005, 0.1, log=True),
                "random_state": 42,
            }
        elif model_name == "random_forest":
            params = {
                "n_estimators": trial.suggest_int("n_estimators", 100, 500),
                "max_depth": trial.suggest_int("max_depth", 5, 15),
                "min_samples_split": trial.suggest_int("min_samples_split", 5, 20),
                "min_samples_leaf": trial.suggest_int("min_samples_leaf", 2, 10),
                "random_state": 42,
            }
        elif model_name == "xgboost":
            params = {
                "n_estimators": trial.suggest_int("n_estimators", 100, 500),
                "max_depth": trial.suggest_int("max_depth", 3, 8),
                "learning_rate": trial.suggest_float("learning_rate", 0.01, 0.3, log=True),
                "subsample": trial.suggest_float("subsample", 0.6, 1.0),
                "colsample_bytree": trial.suggest_float("colsample_bytree", 0.6, 1.0),
                "random_state": 42,
            }
        else:
            return 0

        model = self.get_model(model_name, params)
        model.fit(X_train, y_train)
        y_pred = model.predict_proba(X_val)[:, 1]
        return roc_auc_score(y_val, y_pred)

    def optimize_hyperparams(self, X_train, y_train, X_val, y_val, model_name: str) -> Dict:
        study = optuna.create_study(direction=self.optuna_cfg.get("direction", "maximize"))
        study.optimize(
            lambda t: self.objective(t, X_train, y_train, X_val, y_val, model_name),
            n_trials=self.optuna_cfg.get("n_trials", 30),
            timeout=self.optuna_cfg.get("timeout", 1800),
        )
        return study.best_params

    def train_model(self, model_name: str, params: Dict, X_train, y_train, X_val, y_val) -> Tuple[Any, Dict]:
        model = self.get_model(model_name, params)
        
        mlflow.set_experiment(self.mlflow_cfg["experiment_name"])
        with mlflow.start_run(run_name=f"{model_name}_training") as run:
            mlflow.log_params(params)
            mlflow.log_param("model_name", model_name)
            
            model.fit(X_train, y_train)
            
            y_pred_proba = model.predict_proba(X_val)[:, 1]
            y_pred = model.predict(X_val)
            
            metrics = {
                "val_roc_auc": roc_auc_score(y_val, y_pred_proba),
                "val_accuracy": accuracy_score(y_val, y_pred),
                "val_f1": f1_score(y_val, y_pred),
                "val_precision": precision_score(y_val, y_pred),
                "val_recall": recall_score(y_val, y_pred),
            }
            mlflow.log_metrics(metrics)
            
            cv = StratifiedKFold(n_splits=self.train_cfg["cv_folds"], shuffle=True, random_state=42)
            cv_scores = cross_val_score(model, X_train, y_train, cv=cv, scoring=self.train_cfg["scoring"])
            mlflow.log_metric("cv_mean", cv_scores.mean())
            mlflow.log_metric("cv_std", cv_scores.std())
            
            if self.mlflow_cfg.get("log_model", False):
                mlflow.sklearn.log_model(model, "model")
            
            if self.explain_cfg.get("generate_global", False):
                self._log_global_explanations(model, model_name, X_train)
            
            if self.explain_cfg.get("generate_local", False):
                self._log_local_explanations(model, model_name, X_val, self.explain_cfg.get("n_local_samples", 100))
            
            return model, metrics

    def _log_global_explanations(self, model, model_name: str, X_train):
        try:
            if hasattr(model, 'explain_global'):
                global_explanation = model.explain_global()
                
                import plotly.graph_objects as go
                fig = global_explanation.visualize()
                fig.write_html(f"mlruns/global_explanation_{model_name}.html")
                mlflow.log_artifact(f"mlruns/global_explanation_{model_name}.html")
                
                feature_importance = dict(zip(
                    global_explanation.data()['names'],
                    global_explanation.data()['scores']
                ))
                mlflow.log_dict(feature_importance, f"global_importance_{model_name}.json")
        except Exception as e:
            print(f"Could not generate global explanations for {model_name}: {e}")

    def _log_local_explanations(self, model, model_name: str, X_val, n_samples: int):
        try:
            if hasattr(model, 'explain_local'):
                idx = np.random.choice(len(X_val), min(n_samples, len(X_val)), replace=False)
                local_explanation = model.explain_local(X_val[idx], y=None)
                
                fig = local_explanation.visualize(0)
                fig.write_html(f"mlruns/local_explanation_{model_name}.html")
                mlflow.log_artifact(f"mlruns/local_explanation_{model_name}.html")
        except Exception as e:
            print(f"Could not generate local explanations for {model_name}: {e}")

    def train_all(self, X_train, y_train, X_val, y_val, feature_names=None) -> Dict[str, Dict]:
        self.feature_names = feature_names
        results = {}
        
        for model_cfg in self.models_cfg:
            name = model_cfg["name"]
            base_params = model_cfg.get("params", {})
            
            print(f"\nOptimizing {name}...")
            best_params = self.optimize_hyperparams(X_train, y_train, X_val, y_val, name)
            final_params = {**base_params, **best_params}
            
            print(f"Training {name}...")
            model, metrics = self.train_model(name, final_params, X_train, y_train, X_val, y_val)
            
            results[name] = {"model": model, "params": final_params, "metrics": metrics}
            
            if metrics[self.train_cfg["optimize_metric"]] > self.best_score:
                self.best_score = metrics[self.train_cfg["optimize_metric"]]
                self.best_model = model
                self.best_params = final_params
                self.best_model_name = name
        
        return results

    def save_best_model(self, path: str):
        Path(path).mkdir(parents=True, exist_ok=True)
        joblib.dump(self.best_model, Path(path) / "best_model.pkl")
        joblib.dump(self.best_params, Path(path) / "best_params.pkl")
        with open(Path(path) / "best_model_info.json", "w") as f:
            json.dump({
                "model_name": self.best_model_name,
                "best_score": float(self.best_score),
                "params": self.best_params
            }, f, indent=2)