#!/usr/bin/env python
"""Evaluate trained model on test set with detailed metrics and SHAP explanations."""
import sys
sys.path.append("src")

import yaml
import joblib
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path
from sklearn.metrics import (roc_auc_score, accuracy_score, f1_score, 
                             precision_score, recall_score, confusion_matrix,
                             classification_report, roc_curve, precision_recall_curve)
import shap
import json

def evaluate():
    loader = joblib.load("models/preprocessors/imputer.pkl")
    
    import importlib.util
    spec = importlib.util.spec_from_file_location("data_loader", "src/data_loader.py")
    dl_module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(dl_module)
    DataLoader = dl_module.DataLoader
    
    loader = DataLoader()
    loader.load_preprocessors("models/preprocessors")
    
    df = loader.load_raw()
    df = loader.preprocess(df, fit=False)
    _, _, X_test, _, _, y_test = loader.split(df)
    
    model = joblib.load("models/best_model.pkl")
    with open("models/best_model_info.json") as f:
        info = json.load(f)
    
    print(f"Evaluating {info['model_name']} on test set...")
    
    y_pred_proba = model.predict_proba(X_test)[:, 1]
    y_pred = model.predict(X_test)
    
    metrics = {
        "test_roc_auc": roc_auc_score(y_test, y_pred_proba),
        "test_accuracy": accuracy_score(y_test, y_pred),
        "test_precision": precision_score(y_test, y_pred),
        "test_recall": recall_score(y_test, y_pred),
        "test_f1": f1_score(y_test, y_pred),
    }
    
    print("\n=== Test Metrics ===")
    for k, v in metrics.items():
        print(f"{k}: {v:.4f}")
    
    print("\n=== Classification Report ===")
    print(classification_report(y_test, y_pred))
    
    Path("reports").mkdir(exist_ok=True)
    
    # Confusion Matrix
    cm = confusion_matrix(y_test, y_pred)
    plt.figure(figsize=(6, 5))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues')
    plt.title(f'Confusion Matrix - {info["model_name"]}')
    plt.ylabel('True Label')
    plt.xlabel('Predicted Label')
    plt.savefig("reports/confusion_matrix.png", dpi=150, bbox_inches='tight')
    plt.close()
    
    # ROC Curve
    fpr, tpr, _ = roc_curve(y_test, y_pred_proba)
    plt.figure(figsize=(6, 5))
    plt.plot(fpr, tpr, label=f'AUC = {metrics["test_roc_auc"]:.3f}')
    plt.plot([0, 1], [0, 1], 'k--')
    plt.xlabel('False Positive Rate')
    plt.ylabel('True Positive Rate')
    plt.title('ROC Curve')
    plt.legend()
    plt.savefig("reports/roc_curve.png", dpi=150, bbox_inches='tight')
    plt.close()
    
    # Precision-Recall Curve
    precision, recall, _ = precision_recall_curve(y_test, y_pred_proba)
    plt.figure(figsize=(6, 5))
    plt.plot(recall, precision)
    plt.xlabel('Recall')
    plt.ylabel('Precision')
    plt.title('Precision-Recall Curve')
    plt.savefig("reports/pr_curve.png", dpi=150, bbox_inches='tight')
    plt.close()
    
    # SHAP explanations
    print("\nGenerating SHAP explanations...")
    explainer = shap.TreeExplainer(model)
    shap_values = explainer.shap_values(X_test)
    
    plt.figure(figsize=(10, 6))
    shap.summary_plot(shap_values, X_test, show=False)
    plt.savefig("reports/shap_summary.png", dpi=150, bbox_inches='tight')
    plt.close()
    
    plt.figure(figsize=(10, 6))
    shap.summary_plot(shap_values, X_test, plot_type="bar", show=False)
    plt.savefig("reports/shap_importance.png", dpi=150, bbox_inches='tight')
    plt.close()
    
    with open("reports/test_metrics.json", "w") as f:
        json.dump(metrics, f, indent=2)
    
    print("\nReports saved to reports/")

if __name__ == "__main__":
    evaluate()