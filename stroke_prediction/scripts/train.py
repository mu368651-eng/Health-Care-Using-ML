#!/usr/bin/env python
"""Train stroke prediction models (classification + survival analysis)."""
import sys
sys.path.append("src")

import mlflow
from src.data_loader import StrokeDataLoader
from src.trainer import StrokeTrainer

def main():
    mlflow.set_tracking_uri("file:./mlruns")
    
    print("Loading data...")
    loader = StrokeDataLoader()
    df = loader.load_raw()
    print(f"Raw data shape: {df.shape}")
    print(f"Stroke rate: {df['stroke'].mean():.2%}")
    
    print("Preprocessing (with SMOTE)...")
    X, y = loader.preprocess(df, fit=True, apply_smote=True)
    print(f"After SMOTE: {X.shape}, stroke rate: {y.mean():.2%}")
    
    print("Splitting...")
    X_train, X_val, X_test, y_train, y_val, y_test = loader.split(X, y)
    print(f"Train: {X_train.shape}, Val: {X_val.shape}, Test: {X_test.shape}")
    
    loader.save("models/preprocessors")
    
    print("Training models (classification + survival)...")
    trainer = StrokeTrainer()
    results = trainer.train_all(X_train, y_train, X_val, y_val)
    
    print("\n=== Results ===")
    for name, res in results.items():
        metrics = res['metrics']
        if res['type'] == 'classification':
            print(f"{name}: AUC={metrics['val_roc_auc']:.4f}, "
                  f"Acc={metrics['val_accuracy']:.4f}, F1={metrics['val_f1']:.4f}")
        else:
            print(f"{name}: C-index={metrics['val_c_index']:.4f}")
    
    print(f"\nBest model: {trainer.best_model_name} (score: {trainer.best_score:.4f})")
    trainer.save_best_model("models")
    
    print("Done!")

if __name__ == "__main__":
    main()