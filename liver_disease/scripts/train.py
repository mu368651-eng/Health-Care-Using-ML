#!/usr/bin/env python
"""Train liver disease models with MLflow tracking and Optuna optimization."""
import sys
sys.path.append("src")

import mlflow
import yaml
from src.data_loader import DataLoader
from src.trainer import ModelTrainer

def main():
    mlflow.set_tracking_uri("file:./mlruns")
    
    print("Loading data...")
    loader = DataLoader()
    df = loader.load_raw()
    print(f"Raw data shape: {df.shape}")
    
    print("Preprocessing...")
    df = loader.preprocess(df, fit=True)
    
    print("Splitting...")
    X_train, X_val, X_test, y_train, y_val, y_test = loader.split(df)
    print(f"Train: {X_train.shape}, Val: {X_val.shape}, Test: {X_test.shape}")
    
    loader.save_preprocessors("models/preprocessors")
    
    print("Training models...")
    trainer = ModelTrainer()
    results = trainer.train_all(X_train, y_train, X_val, y_val)
    
    print("\n=== Results ===")
    for name, res in results.items():
        print(f"{name}: AUC={res['metrics']['val_roc_auc']:.4f}, "
              f"Acc={res['metrics']['val_accuracy']:.4f}, "
              f"F1={res['metrics']['val_f1']:.4f}")
    
    print(f"\nBest model: {trainer.best_model_name} (AUC: {trainer.best_score:.4f})")
    trainer.save_best_model("models")
    
    print("Done!")

if __name__ == "__main__":
    main()