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
import xgboost as xgb
import lightgbm as lgb
import joblib
import json

class StrokeTrainer:
    def __init__(self, config_path: str = "configs/config.yaml"):
        with open(config_path) as f:
            self.config = yaml.safe_load(f)
        self.models_cfg = self.config["models"]
        self.train_cfg = self.config["training"]
        self.mlflow_cfg = self.config["mlflow"]
        self.optuna_cfg = self.config.get("optuna", {})
        self.best_model = None
        self.best_params = None
        self.best_score = 0
        self.best_model_name = None

    def get_model(self, name: str, params: Dict = None):
        if name == "xgboost_classifier":
            return xgb.XGBClassifier(**(params or {}), eval_metric="logloss", use_label_encoder=False)
        elif name == "lightgbm_classifier":
            return lgb.LGBMClassifier(**(params or {}), verbose=-1)
        raise ValueError(f"Unknown model: {name}")

    def objective_classification(self, trial: optuna.Trial, X_train, y_train, X_val, y_val, model_name: str) -> float:
        if model_name == "xgboost_classifier":
            params = {
                "n_estimators": trial.suggest_int("n_estimators", 100, 500),
                "max_depth": trial.suggest_int("max_depth", 3, 8),
                "learning_rate": trial.suggest_float("learning_rate", 0.01, 0.2, log=True),
                "subsample": trial.suggest_float("subsample", 0.6, 1.0),
                "colsample_bytree": trial.suggest_float("colsample_bytree", 0.6, 1.0),
                "scale_pos_weight": trial.suggest_float("scale_pos_weight", 1, 50),
                "random_state": 42,
            }
        elif model_name == "lightgbm_classifier":
            params = {
                "n_estimators": trial.suggest_int("n_estimators", 100, 500),
                "max_depth": trial.suggest_int("max_depth", 3, 8),
                "learning_rate": trial.suggest_float("learning_rate", 0.01, 0.2, log=True),
                "num_leaves": trial.suggest_int("num_leaves", 10, 100),
                "min_child_samples": trial.suggest_int("min_child_samples", 5, 50),
                "class_weight": "balanced",
                "random_state": 42,
            }
        else:
            return 0

        model = self.get_model(model_name, params)
        if model_name == "lightgbm_classifier":
            model.fit(X_train, y_train, eval_set=[(X_val, y_val)])
        else:
            model.fit(X_train, y_train, eval_set=[(X_val, y_val)], verbose=False)
        y_pred = model.predict_proba(X_val)[:, 1]
        return roc_auc_score(y_val, y_pred)

    def optimize_hyperparams(self, X_train, y_train, X_val, y_val, model_name: str) -> Dict:
        study = optuna.create_study(direction=self.optuna_cfg.get("direction", "maximize"))
        study.optimize(
            lambda t: self.objective_classification(t, X_train, y_train, X_val, y_val, model_name),
            n_trials=self.optuna_cfg.get("n_trials", 30),
            timeout=self.optuna_cfg.get("timeout", 1800),
        )
        return study.best_params

    def train_classification(self, model_name: str, params: Dict, X_train, y_train, X_val, y_val) -> Tuple[Any, Dict]:
        model = self.get_model(model_name, params)
        
        mlflow.set_experiment(self.mlflow_cfg["experiment_name"])
        with mlflow.start_run(run_name=f"{model_name}_clf") as run:
            mlflow.log_params(params)
            mlflow.log_param("model_type", "classification")
            
            if model_name == "lightgbm_classifier":
                model.fit(X_train, y_train, eval_set=[(X_val, y_val)])
            else:
                model.fit(X_train, y_train, eval_set=[(X_val, y_val)], verbose=False)
            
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
            cv_scores = cross_val_score(model, X_train, y_train, cv=cv, scoring=self.train_cfg["scoring_classification"])
            mlflow.log_metric("cv_mean", cv_scores.mean())
            mlflow.log_metric("cv_std", cv_scores.std())
            
            if self.mlflow_cfg.get("log_model", False):
                mlflow.sklearn.log_model(model, "model")
            return model, metrics

    def train_all(self, X_train, y_train, X_val, y_val) -> Dict[str, Dict]:
        results = {}
        
        for model_cfg in self.models_cfg:
            name = model_cfg["name"]
            base_params = model_cfg.get("params", {})
            
            print(f"\nOptimizing {name}...")
            best_params = self.optimize_hyperparams(X_train, y_train, X_val, y_val, name)
            final_params = {**base_params, **best_params}
            
            print(f"Training {name}...")
            model, metrics = self.train_classification(name, final_params, X_train, y_train, X_val, y_val)
            
            results[name] = {"model": model, "params": final_params, "metrics": metrics, "type": "classification"}
            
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