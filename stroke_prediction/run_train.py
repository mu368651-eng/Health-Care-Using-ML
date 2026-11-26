import sys
sys.path.insert(0, 'src')

import os
os.environ['MLFLOW_ALLOW_FILE_STORE'] = 'true'

import mlflow
from data_loader import StrokeDataLoader
from trainer import StrokeTrainer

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

print("Training models (classification)...")
trainer = StrokeTrainer()
results = trainer.train_all(X_train, y_train, X_val, y_val)

print("\n=== Results ===")
for name, res in results.items():
    metrics = res['metrics']
    print(f"{name}: AUC={metrics['val_roc_auc']:.4f}, "
          f"Acc={metrics['val_accuracy']:.4f}, F1={metrics['val_f1']:.4f}")

print(f"\nBest model: {trainer.best_model_name} (score: {trainer.best_score:.4f})")
trainer.save_best_model("models")

print("Done!")