#!/usr/bin/env python
"""Train hypertension models with interpretability focus (EBM, Logistic, Decision Trees)."""
import sys
sys.path.append("../src")

import mlflow
from src.data_loader import HypertensionDataLoader
from src.trainer import HypertensionTrainer

def main():
    mlflow.set_tracking_uri("file:./mlruns")
    
    print("Loading data...")
    loader = HypertensionDataLoader()
    df = loader.load_raw()
    print(f"Raw data shape: {df.shape}")
    print(f"Hypertension rate: {df['hypertension'].mean():.2%}")
    
    print("Preprocessing...")
    X, y = loader.preprocess(df, fit=True)
    
    print("Splitting...")
    X_train, X_val, X_test, y_train, y_val, y_test = loader.split(X, y)
    print(f"Train: {X_train.shape}, Val: {X_val.shape}, Test: {X_test.shape}")
    
    feature_names = loader.get_feature_names()
    loader.save("models/preprocessors")
    
    print("Training interpretable models...")
    trainer = HypertensionTrainer()
    results = trainer.train_all(X_train, y_train, X_val, y_val, feature_names)
    
    print("\n=== Results ===")
    for name, res in results.items():
        m = res['metrics']
        print(f"{name}: AUC={m['val_roc_auc']:.4f}, Acc={m['val_accuracy']:.4f}, F1={m['val_f1']:.4f}")
    
    print(f"\nBest model: {trainer.best_model_name} (AUC: {trainer.best_score:.4f})")
    trainer.save_best_model("models")
    
    print("Done!")

if __name__ == "__main__":
    main()