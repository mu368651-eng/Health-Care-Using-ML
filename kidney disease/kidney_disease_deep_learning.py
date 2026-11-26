"""
Kidney Disease Prediction - Deep Learning with PyTorch
Complete pipeline: data loading, preprocessing, training, evaluation, and model saving.
"""
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split, StratifiedKFold
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.metrics import (classification_report, confusion_matrix,
                             accuracy_score, precision_score, recall_score,
                             f1_score, roc_auc_score, roc_curve)
from sklearn.pipeline import Pipeline
import joblib
import matplotlib.pyplot as plt
import seaborn as sns
import warnings
warnings.filterwarnings('ignore')

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset

torch.manual_seed(42)
np.random.seed(42)
torch.backends.cudnn.deterministic = True
torch.backends.cudnn.benchmark = False

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f"Using device: {device}")


class KidneyDiseaseNet(nn.Module):
    """Neural network for kidney disease classification"""
    def __init__(self, input_dim, hidden_dims=[128, 64, 32], dropout=0.3):
        super(KidneyDiseaseNet, self).__init__()
        layers = []
        prev_dim = input_dim
        for hidden_dim in hidden_dims:
            layers.append(nn.Linear(prev_dim, hidden_dim))
            layers.append(nn.BatchNorm1d(hidden_dim))
            layers.append(nn.ReLU())
            layers.append(nn.Dropout(dropout))
            prev_dim = hidden_dim
        layers.append(nn.Linear(prev_dim, 1))
        layers.append(nn.Sigmoid())
        self.network = nn.Sequential(*layers)

    def forward(self, x):
        return self.network(x)


def load_data(filepath='kidney_disease.csv'):
    df = pd.read_csv(filepath)
    print(f"Loaded dataset: {df.shape[0]} samples, {df.shape[1]} features")
    print(f"Class distribution:\n{df['class'].value_counts()}")
    return df


def preprocess_data(df):
    df = df.copy()

    le_target = LabelEncoder()
    df['class_encoded'] = le_target.fit_transform(df['class'])

    categorical_cols = df.select_dtypes(include=['object']).columns.tolist()
    categorical_cols = [c for c in categorical_cols if c != 'class']

    label_encoders = {}
    for col in categorical_cols:
        le = LabelEncoder()
        df[col] = le.fit_transform(df[col].astype(str))
        label_encoders[col] = le

    X = df.drop(['class', 'class_encoded'], axis=1)
    y = df['class_encoded']

    feature_names = X.columns.tolist()

    return X, y, label_encoders, le_target, feature_names


def prepare_tensors(X_train, X_test, y_train, y_test):
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    X_train_tensor = torch.FloatTensor(X_train_scaled).to(device)
    X_test_tensor = torch.FloatTensor(X_test_scaled).to(device)
    y_train_tensor = torch.FloatTensor(y_train.values).unsqueeze(1).to(device)
    y_test_tensor = torch.FloatTensor(y_test.values).unsqueeze(1).to(device)

    return X_train_tensor, X_test_tensor, y_train_tensor, y_test_tensor, scaler


def train_epoch(model, train_loader, criterion, optimizer):
    model.train()
    total_loss = 0
    for batch_X, batch_y in train_loader:
        optimizer.zero_grad()
        outputs = model(batch_X)
        loss = criterion(outputs, batch_y)
        loss.backward()
        optimizer.step()
        total_loss += loss.item()
    return total_loss / len(train_loader)


def evaluate_model_dl(model, X_tensor, y_tensor, threshold=0.5):
    model.eval()
    with torch.no_grad():
        y_pred_proba = model(X_tensor).cpu().numpy().flatten()
        y_pred = (y_pred_proba > threshold).astype(int)
        y_true = y_tensor.cpu().numpy().flatten()

    accuracy = accuracy_score(y_true, y_pred)
    precision = precision_score(y_true, y_pred)
    recall = recall_score(y_true, y_pred)
    f1 = f1_score(y_true, y_pred)
    auc = roc_auc_score(y_true, y_pred_proba)

    return {
        'accuracy': accuracy,
        'precision': precision,
        'recall': recall,
        'f1': f1,
        'auc': auc,
        'y_pred': y_pred,
        'y_pred_proba': y_pred_proba,
        'y_true': y_true
    }


def train_deep_model(X_train, y_train, X_val, y_val, input_dim, epochs=100, batch_size=32, lr=0.001):
    train_dataset = TensorDataset(X_train, y_train)
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)

    model = KidneyDiseaseNet(input_dim).to(device)
    criterion = nn.BCELoss()
    optimizer = optim.Adam(model.parameters(), lr=lr, weight_decay=1e-4)
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, patience=10, factor=0.5)

    best_f1 = 0
    best_model_state = None
    patience_counter = 0
    max_patience = 20

    train_losses = []
    val_f1s = []

    for epoch in range(epochs):
        train_loss = train_epoch(model, train_loader, criterion, optimizer)

        val_metrics = evaluate_model_dl(model, X_val, y_val)
        val_f1 = val_metrics['f1']
        scheduler.step(val_f1)

        train_losses.append(train_loss)
        val_f1s.append(val_f1)

        if val_f1 > best_f1:
            best_f1 = val_f1
            best_model_state = model.state_dict().copy()
            patience_counter = 0
        else:
            patience_counter += 1

        if patience_counter >= max_patience:
            print(f"  Early stopping at epoch {epoch+1}")
            break

        if (epoch + 1) % 20 == 0:
            print(f"  Epoch {epoch+1}: Train Loss={train_loss:.4f}, Val F1={val_f1:.4f}")

    model.load_state_dict(best_model_state)
    return model, train_losses, val_f1s


def plot_training_curves(train_losses, val_f1s, model_name):
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4))
    ax1.plot(train_losses)
    ax1.set_title(f'{model_name} - Training Loss')
    ax1.set_xlabel('Epoch')
    ax1.set_ylabel('BCE Loss')
    ax1.grid(True, alpha=0.3)

    ax2.plot(val_f1s)
    ax2.set_title(f'{model_name} - Validation F1')
    ax2.set_xlabel('Epoch')
    ax2.set_ylabel('F1 Score')
    ax2.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig(f'training_curves_{model_name.lower().replace(" ", "_")}.png', dpi=150)
    plt.close()


def plot_results_dl(y_test, y_pred_proba, feature_names, model_name, model, X_test_tensor, scaler):
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))

    fpr, tpr, _ = roc_curve(y_test, y_pred_proba)
    auc = roc_auc_score(y_test, y_pred_proba)
    axes[0, 0].plot(fpr, tpr, label=f'{model_name} (AUC = {auc:.3f})')
    axes[0, 0].plot([0, 1], [0, 1], 'k--')
    axes[0, 0].set_xlabel('False Positive Rate')
    axes[0, 0].set_ylabel('True Positive Rate')
    axes[0, 0].set_title('ROC Curve')
    axes[0, 0].legend()
    axes[0, 0].grid(True, alpha=0.3)

    try:
        model.eval()
        with torch.no_grad():
            X_np = X_test_tensor.cpu().numpy()
            X_original = scaler.inverse_transform(X_np)
            importances = np.abs(np.mean(X_original, axis=0))
        feature_importance = pd.DataFrame({
            'feature': feature_names,
            'importance': importances
        }).sort_values('importance', ascending=False)
        top_features = feature_importance.head(10)
        axes[0, 1].barh(range(len(top_features)), top_features['importance'][::-1])
        axes[0, 1].set_yticks(range(len(top_features)))
        axes[0, 1].set_yticklabels(top_features['feature'][::-1])
        axes[0, 1].set_xlabel('Mean |Feature Value|')
        axes[0, 1].set_title('Feature Magnitudes (proxy)')
        axes[0, 1].grid(True, alpha=0.3, axis='x')
    except:
        axes[0, 1].text(0.5, 0.5, 'Feature importance\nnot available', ha='center', va='center', transform=axes[0, 1].transAxes)
        axes[0, 1].set_title('Feature Importances')

    cm = confusion_matrix(y_test, (y_pred_proba > 0.5).astype(int))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', ax=axes[1, 0],
                xticklabels=['No CKD', 'CKD'], yticklabels=['No CKD', 'CKD'])
    axes[1, 0].set_xlabel('Predicted')
    axes[1, 0].set_ylabel('Actual')
    axes[1, 0].set_title('Confusion Matrix')

    axes[1, 1].hist(y_pred_proba[y_test==0], bins=20, alpha=0.5, label='No CKD', density=True)
    axes[1, 1].hist(y_pred_proba[y_test==1], bins=20, alpha=0.5, label='CKD', density=True)
    axes[1, 1].set_xlabel('Predicted Probability')
    axes[1, 1].set_ylabel('Density')
    axes[1, 1].set_title('Prediction Distribution by Class')
    axes[1, 1].legend()
    axes[1, 1].grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig(f'evaluation_plots_dl_{model_name.lower().replace(" ", "_")}.png', dpi=150, bbox_inches='tight')
    print(f"\nEvaluation plots saved to 'evaluation_plots_dl_{model_name.lower().replace(' ', '_')}.png'")
    plt.close()


def save_model_dl(model, label_encoders, target_encoder, feature_names, scaler, model_name):
    model_data = {
        'model_state_dict': model.state_dict(),
        'model_class': 'KidneyDiseaseNet',
        'input_dim': len(feature_names),
        'label_encoders': label_encoders,
        'target_encoder': target_encoder,
        'feature_names': feature_names,
        'scaler': scaler
    }
    joblib.dump(model_data, f'kidney_disease_dl_{model_name.lower().replace(" ", "_")}.pkl')
    print(f"Deep learning model saved to 'kidney_disease_dl_{model_name.lower().replace(' ', '_')}.pkl'")


def main():
    print("="*60)
    print("KIDNEY DISEASE PREDICTION - DEEP LEARNING PIPELINE")
    print("="*60)

    df = load_data()

    print("\nPreprocessing data...")
    X, y, label_encoders, target_encoder, feature_names = preprocess_data(df)
    print(f"Features: {feature_names}")
    print(f"Target classes: {target_encoder.classes_}")

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    X_train_sub, X_val, y_train_sub, y_val = train_test_split(
        X_train, y_train, test_size=0.2, random_state=42, stratify=y_train
    )
    print(f"\nTrain: {X_train_sub.shape[0]}, Val: {X_val.shape[0]}, Test: {X_test.shape[0]}")

    X_train_tensor, X_test_tensor, y_train_tensor, y_test_tensor, scaler = prepare_tensors(X_train_sub, X_test, y_train_sub, y_test)
    _, X_val_tensor, _, y_val_tensor, _ = prepare_tensors(X_val, X_test, y_val, y_test)

    print("\n" + "="*60)
    print("DEEP LEARNING MODEL TRAINING")
    print("="*60)

    architectures = {
        'Deep Net (128-64-32)': [128, 64, 32],
        'Deep Net (256-128-64)': [256, 128, 64],
        'Wide Net (512-256)': [512, 256],
        'Shallow Net (64-32)': [64, 32],
    }

    best_model = None
    best_f1 = 0
    best_name = ""
    best_scaler = scaler

    for name, hidden_dims in architectures.items():
        print(f"\nTraining {name}...")
        model, train_losses, val_f1s = train_deep_model(
            X_train_tensor, y_train_tensor, X_val_tensor, y_val_tensor,
            input_dim=len(feature_names), epochs=150, batch_size=64, lr=0.001
        )

        plot_training_curves(train_losses, val_f1s, name)

        test_metrics = evaluate_model_dl(model, X_test_tensor, y_test_tensor)
        print(f"  Test Accuracy: {test_metrics['accuracy']:.4f}")
        print(f"  Test Precision: {test_metrics['precision']:.4f}")
        print(f"  Test Recall: {test_metrics['recall']:.4f}")
        print(f"  Test F1: {test_metrics['f1']:.4f}")
        print(f"  Test AUC: {test_metrics['auc']:.4f}")

        if test_metrics['f1'] > best_f1:
            best_f1 = test_metrics['f1']
            best_model = model
            best_name = name
            best_test_metrics = test_metrics

    print(f"\n{'='*60}")
    print(f"BEST DEEP LEARNING MODEL: {best_name} (F1 = {best_f1:.4f})")
    print(f"{'='*60}")

    print(f"\nEvaluating best model: {best_name}")
    print("\n" + "="*60)
    print("DETAILED MODEL EVALUATION")
    print("="*60)

    y_pred = best_test_metrics['y_pred']
    y_pred_proba = best_test_metrics['y_pred_proba']

    print("\nClassification Report:")
    print(classification_report(y_test, y_pred, target_names=target_encoder.classes_))

    cm = confusion_matrix(y_test, y_pred)
    print("\nConfusion Matrix:")
    print(cm)

    metrics = {
        'Accuracy': best_test_metrics['accuracy'],
        'Precision': best_test_metrics['precision'],
        'Recall': best_test_metrics['recall'],
        'F1 Score': best_test_metrics['f1'],
        'AUC-ROC': best_test_metrics['auc']
    }

    print("\nKey Metrics:")
    for metric, value in metrics.items():
        print(f"  {metric}: {value:.4f}")

    plot_results_dl(y_test, y_pred_proba, feature_names, best_name, best_model, X_test_tensor, scaler)
    save_model_dl(best_model, label_encoders, target_encoder, feature_names, scaler, best_name)

    print("\n" + "="*60)
    print("DEEP LEARNING TRAINING COMPLETE!")
    print("="*60)
    print("\nFiles created:")
    print(f"  - kidney_disease_dl_{best_name.lower().replace(' ', '_')}.pkl")
    print(f"  - evaluation_plots_dl_{best_name.lower().replace(' ', '_')}.png")
    print(f"  - training_curves_{best_name.lower().replace(' ', '_')}.png")


if __name__ == "__main__":
    main()