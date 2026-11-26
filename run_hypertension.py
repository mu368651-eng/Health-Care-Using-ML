import sys
sys.path.insert(0, 'hypertension/src')
import os
os.chdir('hypertension')
os.environ['MLFLOW_ALLOW_FILE_STORE'] = 'true'

import mlflow
from data_loader import HypertensionDataLoader
from trainer import HypertensionTrainer

mlflow.set_tracking_uri('file:./hypertension/mlruns')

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
loader.save("hypertension/models/preprocessors")

print("Training interpretable models...")
trainer = HypertensionTrainer()
results = trainer.train_all(X_train, y_train, X_val, y_val, feature_names)

print("\n=== Results ===")
for name, res in results.items():
    m = res['metrics']
    print(f"{name}: AUC={m['val_roc_auc']:.4f}, Acc={m['val_accuracy']:.4f}, F1={m['val_f1']:.4f}")

print(f"\nBest model: {trainer.best_model_name} (AUC: {trainer.best_score:.4f})")
trainer.save_best_model("hypertension/models")

print("Done!")