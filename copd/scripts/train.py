#!/usr/bin/env python
"""Train COPD models with PyTorch Lightning (MLP, TabNet, FT-Transformer)."""
import sys
sys.path.append("../src")

import mlflow
from src.data_loader import COPDDataLoader
from src.trainer import COPDTrainer

def main():
    mlflow.set_tracking_uri("file:./mlruns")
    
    print("Loading data...")
    loader = COPDDataLoader()
    df = loader.load_raw()
    print(f"Raw data shape: {df.shape}")
    print(f"COPD rate: {df['copd'].mean():.2%}")
    
    print("Preprocessing & creating dataloaders...")
    train_loader, val_loader, test_loader = loader.get_dataloaders(batch_size=64)
    feature_info = loader.get_feature_info()
    print(f"Features: {feature_info['num_features']} numerical, {len(feature_info['cat_dims'])} categorical")
    
    loader.save("models/preprocessors")
    
    print("Training deep learning models...")
    trainer = COPDTrainer()
    results = trainer.train_all(train_loader, val_loader, feature_info)
    
    print("\n=== Results ===")
    for name, res in results.items():
        print(f"{name}: AUC={res['metrics']['val_roc_auc']:.4f}")
    
    print(f"\nBest model: {trainer.best_model_name} (AUC: {trainer.best_score:.4f})")
    trainer.save_best_model("models")
    
    print("Done!")

if __name__ == "__main__":
    main()